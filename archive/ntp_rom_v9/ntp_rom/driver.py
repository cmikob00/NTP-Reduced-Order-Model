"""
NTP ROM driver (v9) — shared solve path for historic and prediction modes
========================================================================
Historic mode: DesignSpec from Finseth card → run_engine → residuals vs card
Prediction mode: DesignSpec from design JSON / CLI → run_engine → FoMs only

The physics path (spec_to_engine_inputs → solve_core → nozzle/bleed) is identical.
Finseth-only logic (auto-bypass from T_exit gap, residual attachment) is gated
on mode == "historic" and the presence of observations.

CLI examples
------------
  python run_ntp_rom.py historic pewee-1
  python run_ntp_rom.py historic all
  python run_ntp_rom.py predict designs/haleu_demo.json
  python run_ntp_rom.py predict --demo-haleu
"""
from __future__ import annotations
import argparse, sys, os, dataclasses
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import numpy as np

try:
    from .thermofluid import ChannelGeometry, OperatingPoint, ChannelResult
    from .nozzle import (ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult,
                         compare_flow_models, G0)
    from .turbopump import balance_hot_bleed, CycleResult
    from .mass import estimate_mass, MassBreakdown
    from .test_cards import (TestCard, load_card, load_by_name, CARD_LOADERS,
                             predictive_readiness)
    from .fuel import FuelCellParams, cell_area_per_channel
    from .neutronics import NeutronicsParams
    from .coupled import EngineSetup, StructuralPath, ParallelStream, solve_core, CoreSolution
    from .historic import isp_equiv_ideal
    from .gasprops import gas_state
    from .design_spec import DesignSpec, StreamSpec, design_spec_from_card, example_haleu_spec
    from . import diagnostics as dg
    from . import reporting
except ImportError:                                   # run as a script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ntp_rom.thermofluid import ChannelGeometry, OperatingPoint, ChannelResult
    from ntp_rom.nozzle import (ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult,
                                compare_flow_models, G0)
    from ntp_rom.turbopump import balance_hot_bleed, CycleResult
    from ntp_rom.mass import estimate_mass, MassBreakdown
    from ntp_rom.test_cards import (TestCard, load_card, load_by_name, CARD_LOADERS,
                                    predictive_readiness)
    from ntp_rom.fuel import FuelCellParams, cell_area_per_channel
    from ntp_rom.neutronics import NeutronicsParams
    from ntp_rom.coupled import EngineSetup, StructuralPath, ParallelStream, solve_core, CoreSolution
    from ntp_rom.historic import isp_equiv_ideal
    from ntp_rom.gasprops import gas_state
    from ntp_rom.design_spec import DesignSpec, StreamSpec, design_spec_from_card, example_haleu_spec
    from ntp_rom import diagnostics as dg
    from ntp_rom import reporting


# Approximate core volumes [m³] for the parametric mass model.
# These are order-of-magnitude only; they do not affect thermo/neutronics.
_CORE_VOL = {
    "pewee-1":    0.12,
    "nrx-a6":     0.35,
    "nrx-a5":     0.35,
    "nrx-a3":     0.35,
    "nrx-a2":     0.35,
    "nrx-est":    0.35,
    "phoebus-1a": 0.40,
    "phoebus-1b": 0.40,
    "phoebus-2a": 1.40,
    "xe-prime":   0.35,
    "kiwi-b4e":   0.30,
    "kiwi-b4d":   0.30,
    "nf-1":       0.05,   # 49-cell fuels test bed, not a propulsion core
    "rd-0410":    0.16,   # ~0.5 m diam x 0.8 m
}


@dataclass
class EngineResult:
    card: Optional[TestCard]
    channel: ChannelResult
    nozzle: NozzleResult
    cycle: CycleResult
    mass: MassBreakdown
    diag: dg.DiagnosticsReport
    core: CoreSolution
    power_MW: float = 0.0
    thrust_kN: float = 0.0
    Isp_equiv_s: float = 0.0           # Finseth convention: 17.17 sqrt(T_fuel_exit)
    Isp_delivered_s: float = 0.0       # thrust / total flow / g0 of the MIXED chamber state
    T_fuel_exit_K: float = 0.0         # core stream total T
    T_chamber_K: float = 0.0           # mixed chamber total T
    T_exit_peak_K: float = 0.0         # hot-channel exit gas
    P_chamber_Pa: float = 0.0
    engine_dry_kg: float = 0.0
    thrust_to_weight: float = 0.0
    T_fuel_max_K: float = 0.0          # peak solid fuel (hot channel if radial_peaking > 1)
    T_fuel_avg_channel_K: float = 0.0
    Tw_max_K: float = 0.0
    T_fuel_profile: Optional[np.ndarray] = None
    fuel_cell_source: str = ""
    flow_model_Isp: Dict[str, float] = field(default_factory=dict)
    residuals: Dict[str, float] = field(default_factory=dict)
    inputs_used: Dict[str, Any] = field(default_factory=dict)
    closure: Dict[str, float] = field(default_factory=dict)
    tag: str = "run"


# ---------------------------------------------------------------------------
def _dataclass_from_dict(cls, d: dict, base=None):
    names = {f.name for f in dataclasses.fields(cls)}
    obj = base if base is not None else cls()
    return dataclasses.replace(obj, **{k: v for k, v in (d or {}).items() if k in names})


def _infer_default_bypass(op_card, mdot_total: float, Tb_in: float,
                          bypass_fraction: Optional[float],
                          power_W: float, p_ref_Pa: float,
                          upstream_heating_fraction: float = 0.04):
    """
    When a card has no tabulated parallel streams, the listed mdot is total
    flow while some fraction typically bypassed the fuel (tie rods, periphery,
    leakage).  Putting 100 % of mdot through the fuel under-predicts fuel-exit
    temperature and Finseth Isp.

    Minimal reduced-order correction (0-D energy split only, no new PDE physics):

      If bypass_fraction is given, use it.
      Else if card T_exit is known, choose the cool-stream fraction so that the
      core-stream energy balance lands on the card fuel-exit temperature:

          mdot_core * (h(T_exit) - h(T_in)) ≈ P_reactor * (1 - upstream)

      with mdot_core = (1 - f) * mdot_total  (bypass assumed lightly heated).

      Clipped to [0.02, 0.25].  If the energy balance already overshoots T_exit
      with f=0, no bypass is added.

    The cool stream exits at a mild temperature so it carries little enthalpy.
    """
    if bypass_fraction is not None and bypass_fraction <= 0.0:
        return []

    T_exit = getattr(op_card.T_exit_gas_K, "value", None) if op_card.T_exit_gas_K else None
    T_ch = getattr(op_card.T_chamber_K, "value", None) if op_card.T_chamber_K else None

    if bypass_fraction is not None:
        f = float(np.clip(bypass_fraction, 0.0, 0.40))
        if f <= 0.0:
            return []
    else:
        if T_exit is None or mdot_total <= 0.0 or power_W <= 0.0:
            return []
        try:
            h_in = gas_state(Tb_in, p_ref_Pa).h
            h_ex = gas_state(float(T_exit), p_ref_Pa).h
        except Exception:
            return []
        dh = h_ex - h_in
        if dh <= 1e3:
            return []
        P_core = power_W * (1.0 - upstream_heating_fraction)
        # (1-f) * mdot * dh = P_core  =>  f = 1 - P_core/(mdot*dh)
        one_minus_f = P_core / (mdot_total * dh)
        if one_minus_f >= 0.98:
            # Energy balance already reaches T_exit with little or no bypass
            return []
        f = float(np.clip(1.0 - one_minus_f, 0.02, 0.25))

    mdot_b = f * mdot_total
    if T_ch is not None:
        T_out = float(np.clip(0.20 * T_ch + 0.80 * Tb_in, Tb_in + 20.0, max(T_ch, Tb_in + 21.0)))
    else:
        T_out = Tb_in + 120.0
    return [ParallelStream("default-bypass", mdot_b, Tb_in, T_out)]


def card_to_engine_inputs(
    card: TestCard, op_index: int = 0, peaking: float = 1.25,
    h_mult: float = 1.0, f_mult: float = 1.0, q_prime_scale: float = 1.0,
    ht_exponent: float = 0.55, mdot_override: Optional[float] = None,
    shape_model: str = "diffusion", structural: Optional[StructuralPath] = None,
    neut_overrides: Optional[dict] = None, radial_peaking: Optional[float] = None,
    hot_flow_factor: Optional[float] = None, chamber_mixing: bool = True,
    upstream_heating_fraction: float = 0.04, k_inlet: float = 0.0,
    roughness: Optional[float] = None,
    bypass_fraction: Optional[float] = None,
):
    """Return (geom, op, setup) for one operating point of a card."""
    op_card = card.operating_points[op_index]
    g = card.geometry
    power_W = op_card.power_MW.value * 1e6 * q_prime_scale

    L = g.heated_length_m or g.core_length_m or 0.89
    Dh = g.channel_Dh_m or 0.0025
    n_per = g.n_channels_per_element or 19
    n_channels = int(g.n_channels_total or (g.n_fuel_elements or 1000) * n_per)

    def _uval(u, default=None):
        """Return Uncertainty.value if present and not None, else default."""
        if u is None:
            return default
        v = getattr(u, "value", u)
        return default if v is None else v

    mdot_total = (mdot_override if mdot_override is not None else
                  _uval(op_card.mdot_kg_s, power_W / (15000.0 * 2000.0)))
    p_in = _uval(op_card.core_inlet_pressure_Pa)
    if p_in is None:
        p_ch = _uval(op_card.chamber_pressure_Pa)
        p_in = p_ch * 1.25 if p_ch is not None else 5.5e6
    Tb_in = _uval(op_card.T_core_inlet_K, 128.0)

    geom = ChannelGeometry(L=L, Dh=Dh, n_channels=n_channels)
    if roughness is not None:
        geom = dataclasses.replace(geom, roughness=roughness)
    op = OperatingPoint(
        mdot_total=mdot_total, Tb_in=Tb_in, p_in=p_in,
        q_prime_avg=power_W / (n_channels * L), power_peaking=peaking,
        h_mult=h_mult, f_mult=f_mult, ht_exponent=ht_exponent, use_dissociation=True,
        K_inlet=k_inlet)

    nparams = NeutronicsParams()
    if g.core_diameter_m:
        nparams = dataclasses.replace(nparams, core_radius_m=0.5 * g.core_diameter_m)
    nparams = _dataclass_from_dict(NeutronicsParams, card.extras.get("neutronics", {}), nparams)
    nparams = _dataclass_from_dict(NeutronicsParams, neut_overrides or {}, nparams)
    loading = None
    if "axial_loading" in card.extras:
        tab = np.array(card.extras["axial_loading"], float)
        loading = lambda xi, t=tab: np.interp(xi, t[:, 0], t[:, 1])

    streams = [ParallelStream(s.name, s.mdot_kg_s, s.T_in_K, s.T_out_K) for s in op_card.streams]
    if mdot_override is not None and op_card.mdot_kg_s is not None and streams:
        k = mdot_override / op_card.mdot_kg_s.value           # keep stream fractions
        streams = [dataclasses.replace(s, mdot=s.mdot * k) for s in streams]
    # Infer cool bypass from fuel-exit energy balance when the card omitted
    # stream breakdown.  Does nothing if streams already exist or bypass_fraction=0.
    if not streams:
        streams = _infer_default_bypass(
            op_card, mdot_total, Tb_in, bypass_fraction,
            power_W=power_W, p_ref_Pa=p_in,
            upstream_heating_fraction=upstream_heating_fraction)
    Fr = radial_peaking if radial_peaking is not None else card.extras.get("radial_peaking", 1.0)
    plenum = np.pi * g.core_diameter_m ** 2 / 4.0 if g.core_diameter_m else None
    setup = EngineSetup(power_W=power_W, mdot_total=mdot_total, streams=streams,
                        structural=structural, upstream_heating_fraction=upstream_heating_fraction,
                        shape_model=shape_model, neutronics=nparams, loading=loading,
                        chamber_mixing=chamber_mixing, plenum_area_m2=plenum,
                        radial_peaking=float(Fr), hot_flow_factor=hot_flow_factor)
    return geom, op, setup


def spec_to_engine_inputs(
    spec: DesignSpec,
    peaking: Optional[float] = None,
    h_mult: Optional[float] = None,
    f_mult: Optional[float] = None,
    q_prime_scale: float = 1.0,
    ht_exponent: Optional[float] = None,
    mdot_override: Optional[float] = None,
    shape_model: Optional[str] = None,
    structural: Optional[StructuralPath] = None,
    neut_overrides: Optional[dict] = None,
    radial_peaking: Optional[float] = None,
    hot_flow_factor: Optional[float] = None,
    chamber_mixing: Optional[bool] = None,
    upstream_heating_fraction: Optional[float] = None,
    k_inlet: Optional[float] = None,
    roughness: Optional[float] = None,
    bypass_fraction: Optional[float] = None,
    mode: str = "prediction",
    op_card_for_bypass=None,
):
    """
    Build (geom, op, setup) from a DesignSpec.

    mode="historic": may auto-infer cool bypass when streams empty and
                     allow_auto_bypass is True (Finseth cards without streams).
    mode="prediction": never auto-infers bypass; streams must be explicit or empty.
    """
    power_W = spec.power_W * q_prime_scale
    mdot_total = mdot_override if mdot_override is not None else spec.mdot_total_kg_s
    Tb_in = spec.T_in_K
    p_in = spec.p_in_Pa
    L = spec.heated_length_m
    Dh = spec.channel_Dh_m
    n_channels = int(spec.n_channels)
    upstream = (upstream_heating_fraction if upstream_heating_fraction is not None
                else spec.upstream_heating_fraction)
    peaking = peaking if peaking is not None else spec.power_peaking
    h_mult = h_mult if h_mult is not None else spec.h_mult
    f_mult = f_mult if f_mult is not None else spec.f_mult
    ht_exponent = ht_exponent if ht_exponent is not None else spec.ht_exponent
    shape_model = shape_model if shape_model is not None else spec.shape_model
    chamber_mixing = (chamber_mixing if chamber_mixing is not None
                      else spec.chamber_mixing)
    k_inlet = k_inlet if k_inlet is not None else spec.K_inlet
    roughness = roughness if roughness is not None else spec.roughness_m

    geom = ChannelGeometry(L=L, Dh=Dh, n_channels=n_channels)
    if roughness is not None:
        geom = dataclasses.replace(geom, roughness=roughness)
    op = OperatingPoint(
        mdot_total=mdot_total, Tb_in=Tb_in, p_in=p_in,
        q_prime_avg=power_W / max(n_channels * L, 1e-12), power_peaking=peaking,
        h_mult=h_mult, f_mult=f_mult, ht_exponent=ht_exponent, use_dissociation=True,
        K_inlet=k_inlet)

    nparams = NeutronicsParams()
    if spec.core_diameter_m:
        nparams = dataclasses.replace(nparams, core_radius_m=0.5 * spec.core_diameter_m)
    # Optional kinetics fields stored in extras for downstream tools
    neut_extra = {}
    if spec.Lambda_s is not None:
        neut_extra["Lambda"] = spec.Lambda_s
    if spec.beta_total is not None:
        neut_extra["beta_total"] = spec.beta_total
    if spec.f238 is not None:
        neut_extra["f238"] = spec.f238
    if spec.alpha_T_per_K is not None:
        neut_extra["alpha_T"] = spec.alpha_T_per_K
    if spec.enrichment_wt_pct is not None:
        neut_extra["enrichment_wt_pct"] = spec.enrichment_wt_pct
    nparams = _dataclass_from_dict(NeutronicsParams, neut_extra, nparams)
    nparams = _dataclass_from_dict(NeutronicsParams, neut_overrides or {}, nparams)

    loading = None
    if spec.axial_loading:
        tab = np.array(spec.axial_loading, float)
        loading = lambda xi, t=tab: np.interp(xi, t[:, 0], t[:, 1])

    streams = [ParallelStream(s.name, s.mdot_kg_s, s.T_in_K, s.T_out_K)
               for s in spec.streams]
    if mdot_override is not None and spec.mdot_total_kg_s > 0 and streams:
        k = mdot_override / spec.mdot_total_kg_s
        streams = [dataclasses.replace(s, mdot=s.mdot * k) for s in streams]

    # Auto-bypass ONLY in historic mode when allowed and streams empty
    if (not streams and mode == "historic" and spec.allow_auto_bypass
            and op_card_for_bypass is not None):
        streams = _infer_default_bypass(
            op_card_for_bypass, mdot_total, Tb_in, bypass_fraction,
            power_W=power_W, p_ref_Pa=p_in,
            upstream_heating_fraction=upstream)
    elif not streams and bypass_fraction is not None and bypass_fraction > 0:
        # Explicit CLI override in either mode
        streams = _infer_default_bypass(
            op_card_for_bypass, mdot_total, Tb_in, bypass_fraction,
            power_W=power_W, p_ref_Pa=p_in,
            upstream_heating_fraction=upstream) if op_card_for_bypass is not None else []

    Fr = radial_peaking if radial_peaking is not None else spec.radial_peaking
    plenum = (np.pi * spec.core_diameter_m ** 2 / 4.0
              if spec.core_diameter_m else None)
    setup = EngineSetup(
        power_W=power_W, mdot_total=mdot_total, streams=streams,
        structural=structural, upstream_heating_fraction=upstream,
        shape_model=shape_model, neutronics=nparams, loading=loading,
        chamber_mixing=chamber_mixing, plenum_area_m2=plenum,
        radial_peaking=float(Fr), hot_flow_factor=hot_flow_factor)
    return geom, op, setup


def _fuel_cell(geom, card, fuel):

    g = card.geometry if card else None
    return cell_area_per_channel(
        geom.n_channels, g.n_channels_per_element if g else None,
        g.element_flat_to_flat_m if g else None, g.core_diameter_m if g else None, fuel)


def close_pressure(geom, op, setup, fuel, card, p_target, param="roughness", tol_Pa=2.0e3):
    """
    Data reduction: infer ONE hydraulic parameter that reproduces the card's chamber
    pressure.  param: 'roughness' (absolute channel roughness [m], log-space, <= 0.25 Dh),
    'K_inlet' (inlet orifice-jet loss coefficient) or 'f_mult' (friction multiplier).
    A single pressure datum cannot separate these (see the report); multi-power data
    (XE-Prime holds) can.  Returns (value, achieved p_chamber).
    """
    from scipy.optimize import brentq
    A_cell, _ = _fuel_cell(geom, card, fuel)

    def p_of(v):
        g2, o2 = geom, op
        if param == "roughness":
            g2 = dataclasses.replace(geom, roughness=10.0 ** v)
        elif param == "K_inlet":
            o2 = dataclasses.replace(op, K_inlet=v)
        else:
            o2 = dataclasses.replace(op, f_mult=v)
        try:
            return solve_core(g2, o2, setup, fuel, A_cell).p_chamber
        except (RuntimeError, ValueError):          # choked / non-physical: treat as very low p
            return 0.0

    lo, hi = {"roughness": (-7.0, float(np.log10(0.25 * geom.Dh))),
              "K_inlet": (0.0, 3000.0), "f_mult": (0.2, 8.0)}[param]
    f_lo, f_hi = p_of(lo) - p_target, p_of(hi) - p_target
    if f_lo * f_hi > 0:
        raise RuntimeError(f"chamber pressure {p_target/1e6:.3f} MPa not reachable by {param} "
                           f"(range gives {p_of(lo)/1e6:.3f}..{p_of(hi)/1e6:.3f} MPa)")
    v = brentq(lambda t: p_of(t) - p_target, lo, hi, xtol=1e-4, rtol=1e-8)
    return (10.0 ** v if param == "roughness" else v), p_of(v)


# ---------------------------------------------------------------------------
def run_engine(
    geom: ChannelGeometry, op: OperatingPoint, setup: EngineSetup,
    nozzle_eps: float = 100.0, nozzle_eta: float = 0.96,
    core_volume: float = 0.20, card: Optional[TestCard] = None, tag: str = "run",
    flow_model: str = "equilibrium", fuel: Optional[FuelCellParams] = None,
    closure: Optional[Dict[str, float]] = None, op_index: int = 0, bleed: bool = True,
) -> EngineResult:
    fuel = fuel or FuelCellParams()
    mdot_total = setup.mdot_total
    A_cell, src = _fuel_cell(geom, card, fuel)

    sol = solve_core(geom, op, setup, fuel, A_cell)
    ch = sol.channel
    T0, p0 = sol.T_chamber, sol.p_chamber

    cycle = balance_hot_bleed(
        mdot_total=mdot_total, Pc=p0, Tc=T0,
        p_pump_in=0.3e6, p_pump_out=op.p_in * 1.05, rho_pump_in=70.0)
    mdot_bleed = min(cycle.mdot_bleed, 0.5 * mdot_total) if (bleed and cycle.success) else 0.0
    mdot_noz = max(mdot_total - mdot_bleed, 1e-6)

    noz = evaluate_nozzle(ChamberState(Tc=T0, Pc=p0, mdot=mdot_noz),
                          NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta),
                          flow_model=flow_model)
    flow_cmp = compare_flow_models(ChamberState(Tc=T0, Pc=p0),
                                   NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta))
    thrust = noz.thrust + mdot_bleed * cycle.Isp_bleed_vac * G0
    Isp_del = thrust / (mdot_total * G0)
    power_MW = setup.power_W / 1e6
    mass = estimate_mass(core_volume, power_MW, max(thrust / 1e3, 1.0), p0)
    tw = thrust / (mass.engine_dry * G0) if mass.engine_dry > 0 else 0.0

    Tf_avg = sol.Tf_peak
    Tf_hot = sol.Tf_peak_hot if sol.Tf_peak_hot is not None else Tf_avg
    Tw_max = float(sol.hot.Tw_max) if sol.hot is not None else float(ch.Tw_max)
    Isp_equiv = isp_equiv_ideal(sol.T_core_exit)

    rep = dg.channel_diagnostics(geom, op, ch)
    dg.coupled_diagnostics(sol, geom, setup.power_W, mdot_total, op.p_in, rep)
    dg.nozzle_diagnostics(noz, rep)
    dg.cycle_diagnostics(cycle, rep)
    op_card = card.operating_points[op_index] if card and card.operating_points else None
    dg.closure_from_card(op_card, setup.power_W, mdot_total, op.Tb_in, op.p_in, rep)
    rep.ledger["Tw_max_at_x_m"] = float(ch.x[int(np.argmax(ch.Tw))])
    rep.ledger["Tfuel_max_at_x_m"] = float(ch.x[int(np.argmax(Tf_avg))])
    rep.ledger["power_thermal_MW"] = power_MW
    rep.ledger["jet_kinetic_power_MW"] = 0.5 * mdot_noz * noz.ue ** 2 / 1e6
    rep.ledger["thermal_to_jet_eff"] = 0.5 * mdot_noz * noz.ue ** 2 / setup.power_W
    rep.ledger["pump_power_MW"] = cycle.pump_power / 1e6
    rep.ledger["pump_over_thermal"] = cycle.pump_power / setup.power_W
    rep.ledger["Isp_frozen_minus_equil_s"] = flow_cmp["frozen"] - flow_cmp["equilibrium"]
    rep.ledger["Isp_bleed_debit_s"] = noz.Isp_delivered - Isp_del
    rep.ledger["Isp_mixing_debit_vs_fuel_exit_s"] = Isp_equiv - noz.Isp_ideal_vac

    residuals = {}
    if op_card is not None:
        def put(key, model, card_u, scale=1.0):
            if card_u is not None:
                residuals[key] = (model - card_u.value) * scale
        put("T_exit_K", sol.T_core_exit, op_card.T_exit_gas_K)
        put("T_chamber_K", T0, op_card.T_chamber_K)
        put("T_exit_peak_K", sol.T_exit_peak, op_card.T_exit_peak_K)
        put("Isp_s", Isp_equiv, op_card.Isp_s)
        put("P_chamber_Pa", p0, op_card.chamber_pressure_Pa)
        put("T_fuel_max_K", float(np.max(Tf_hot)), op_card.T_fuel_max_K)
        put("thrust_N", thrust, op_card.thrust_N)

    nz, sp = setup.neutronics, setup.structural
    mdot_bypass = sum(s.mdot for s in setup.streams)
    inputs_used = {
        "n_channels": geom.n_channels, "L_m": geom.L, "Dh_m": geom.Dh,
        "mdot_total_kg_s": mdot_total, "mdot_core_kg_s": sol.mdot_core,
        "mdot_bypass_kg_s": mdot_bypass,
        "bypass_fraction": (mdot_bypass / mdot_total) if mdot_total > 0 else 0.0,
        "power_total_MW": power_MW,
        "upstream_heating_fraction": setup.upstream_heating_fraction,
        "n_prescribed_streams": len(setup.streams),
        "Tb_in_K": op.Tb_in, "p_in_Pa": op.p_in, "shape_model": setup.shape_model,
        "hydraulic_structural_stream": sol.mdot_struct > 0,
        "h_mult": op.h_mult, "f_mult": op.f_mult, "ht_exponent": op.ht_exponent,
        "K_inlet": op.K_inlet, "roughness_m": geom.roughness,
        "k_fuel_W_mK": fuel.k_fuel, "k_exponent": fuel.k_exponent,
        "fuel_cell_area_source": src, "radial_peaking": setup.radial_peaking,
        "hot_flow_factor": setup.hot_flow_factor, "chamber_mixing": setup.chamber_mixing,
        "bleed_cycle": bleed, "nozzle_eps": nozzle_eps, "eta_noz": nozzle_eta,
        "flow_model": flow_model,
    }
    if setup.shape_model == "cosine":
        inputs_used["power_peaking"] = op.power_peaking
    if sp is not None and sol.mdot_struct > 0:
        inputs_used.update(struct_heat_fraction=sp.heat_fraction,
                           struct_area_ratio=sp.area_ratio, struct_loss_coeff=sp.loss_coeff)
    if setup.shape_model == "diffusion":
        for k in ("k_inf_ref", "M2_m2", "alpha_T", "b_rho", "delta_inlet_m", "delta_outlet_m",
                  "core_radius_m", "delta_radial_m", "loading_exponent"):
            inputs_used[f"neut_{k}"] = getattr(nz, k)
    return EngineResult(
        card=card, channel=ch, nozzle=noz, cycle=cycle, mass=mass, diag=rep, core=sol,
        power_MW=power_MW, thrust_kN=thrust / 1e3, Isp_equiv_s=Isp_equiv,
        Isp_delivered_s=Isp_del, T_fuel_exit_K=sol.T_core_exit, T_chamber_K=T0,
        T_exit_peak_K=sol.T_exit_peak, P_chamber_Pa=p0, engine_dry_kg=mass.engine_dry,
        thrust_to_weight=tw, T_fuel_max_K=float(np.max(Tf_hot)),
        T_fuel_avg_channel_K=float(np.max(Tf_avg)), Tw_max_K=Tw_max, T_fuel_profile=Tf_avg,
        fuel_cell_source=src, flow_model_Isp=flow_cmp, residuals=residuals,
        inputs_used=inputs_used, closure=closure or {}, tag=tag)


# ---------------------------------------------------------------------------
def _resolve_cards(card_arg: str, card_files: List[str]
                   ) -> List[Tuple[Optional[TestCard], float]]:
    """Map CLI card name(s) to (TestCard, core_volume) pairs."""
    if card_files:
        return [(load_card(p), 0.20) for p in card_files]

    key = card_arg.lower().strip()

    if key == "synthetic":
        return [(None, 0.25)]

    if key == "both":
        # Legacy: Pewee + NRX-A6
        return [(load_by_name("pewee-1"), _CORE_VOL["pewee-1"]),
                (load_by_name("nrx-a6"),  _CORE_VOL["nrx-a6"])]

    if key == "all":
        # Every unique historical card (one loader per id)
        seen = set()
        out = []
        for name, loader in CARD_LOADERS.items():
            # Prefer the canonical id form
            if name in ("pewee-1", "nrx-a6", "nrx-a5", "nrx-a3", "nrx-a2", "nrx-est",
                        "phoebus-1a", "phoebus-1b", "phoebus-2a",
                        "xe-prime", "kiwi-b4e", "kiwi-b4d", "nf-1",
                        "rd-0410"):
                if name not in seen:
                    seen.add(name)
                    out.append((loader(), _CORE_VOL.get(name, 0.25)))
        return out

    # Single card by any alias
    card = load_by_name(key)
    vol = _CORE_VOL.get(card.id, 0.25)
    return [(card, vol)]


def main(argv=None):
    # Build the full set of accepted --card values from the registry + specials
    card_choices = sorted(set(list(CARD_LOADERS.keys()) +
                              ["synthetic", "both", "all"]))

    ap = argparse.ArgumentParser(
        description="NTP ROM v9 — historic (Finseth cards) and prediction (design specs)")
    ap.add_argument("mode", nargs="?", default=None,
                    choices=["historic", "predict", "prediction"],
                    help="historic = Finseth cards + residuals; predict = design JSON / demo")
    ap.add_argument("target", nargs="?", default=None,
                    help="card name/all/both (historic) or design JSON path (predict)")
    ap.add_argument("--card", choices=card_choices, default=None,
                    help="historical test card (legacy; prefer: historic <name>)")
    ap.add_argument("--design-file", type=str, default=None,
                    help="DesignSpec JSON for prediction mode")
    ap.add_argument("--demo-haleu", action="store_true",
                    help="run illustrative HALEU design point (prediction mode)")
    ap.add_argument("--card-file", action="append", default=[], help="JSON test card (repeatable)")
    ap.add_argument("--list-cards", action="store_true", help="print available card names and exit")
    ap.add_argument("--op", default="0", help="operating-point index or 'all'")
    ap.add_argument("--h-mult", type=float, default=1.0)
    ap.add_argument("--f-mult", type=float, default=1.0)
    ap.add_argument("--k-inlet", type=float, default=0.0, help="inlet orifice-jet loss coefficient")
    ap.add_argument("--roughness", type=float, default=None, help="channel roughness [m]")
    ap.add_argument("--ht-exp", type=float, default=0.55, help="(Tw/Tb)^-n exponent")
    ap.add_argument("--q-scale", type=float, default=1.0, help="scale TOTAL reactor power")
    ap.add_argument("--peaking", type=float, default=1.25, help="cosine shape only: 1+(p-1)cos")
    ap.add_argument("--shape", choices=["diffusion", "cosine"], default="diffusion")
    ap.add_argument("--mdot", type=float, default=None, help="override total flow [kg/s]")
    ap.add_argument("--upstream-heating", type=float, default=0.04)
    ap.add_argument("--bypass-fraction", type=float, default=None,
                    help="cool-stream mass fraction when card has no tabulated streams. "
                         "Default: auto-infer from T_exit-T_chamber gap (None). "
                         "Set 0 to disable. Typical NRX/Phoebus values ~0.05-0.12.")
    ap.add_argument("--close-pressure", choices=["roughness", "K_inlet", "f_mult"], default=None,
                    help="infer this hydraulic parameter from the card's chamber pressure")
    ap.add_argument("--radial-peaking", type=float, default=None)
    ap.add_argument("--hot-flow-factor", type=float, default=None)
    ap.add_argument("--no-chamber-mixing", action="store_true")
    ap.add_argument("--no-bleed", action="store_true", help="skip the hot-bleed turbopump debit")
    ap.add_argument("--stream", action="append", default=[], metavar="NAME:KG_S:TIN_K:TOUT_K",
                    help="add a prescribed parallel stream (tie-rod style), repeatable; e.g. tie:3.9:28:260")
    ap.add_argument("--bypass-area-ratio", type=float, default=0.0,
                    help="extra hydraulically-determined stream: flow area / core flow area")
    ap.add_argument("--bypass-loss-k", type=float, default=2.0)
    ap.add_argument("--nonfuel-heating", type=float, default=0.04)
    ap.add_argument("--nparam", action="append", default=[], metavar="KEY=VAL")
    ap.add_argument("--k-fuel", type=float, default=35.0)
    ap.add_argument("--k-exp", type=float, default=0.0, help="fuel k ~ (T/2000K)^n")
    ap.add_argument("--flow-model", choices=["equilibrium", "frozen"], default="equilibrium")
    ap.add_argument("--eps", type=float, default=100.0)
    ap.add_argument("--eta-noz", type=float, default=0.96)
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--notes", action="store_true")
    args = ap.parse_args(argv)

    if args.notes:
        print(__doc__); return 0

    if args.list_cards:
        print("Available cards (aliases → canonical id):")
        for alias in sorted(CARD_LOADERS):
            try:
                c = CARD_LOADERS[alias]()
                print(f"  {alias:14s} → {c.id}  ({c.name})")
            except Exception as e:
                print(f"  {alias:14s} → (load error: {e})")
        print("  synthetic       → no card (design point)")
        print("  both            → pewee-1 + nrx-a6")
        print("  all             → every historical card")
        return 0

    out_dir = Path(args.out_dir)

    # Resolve mode: positional "historic"|"predict" or legacy --card / --design-file
    mode = (args.mode or "").lower()
    if mode == "prediction":
        mode = "predict"
    target = args.target

    jobs = []  # list of (DesignSpec, optional TestCard, core_vol, tag_suffix)

    if mode == "predict" or args.demo_haleu or args.design_file:
        mode = "predict"
        if args.demo_haleu:
            spec = example_haleu_spec()
            jobs.append((spec, None, 0.25, spec.name))
        elif args.design_file or (target and str(target).endswith(".json")):
            path = args.design_file or target
            spec = DesignSpec.from_json(path)
            jobs.append((spec, None, 0.25, Path(path).stem))
        elif target == "synthetic" or args.card == "synthetic":
            spec = DesignSpec(name="synthetic", mode_hint="prediction",
                              power_W=470e6 * args.q_scale,
                              mdot_total_kg_s=args.mdot or 13.0)
            jobs.append((spec, None, 0.25, "synthetic"))
        else:
            print("predict mode needs --design-file, --demo-haleu, or a design JSON path")
            return 2
        print(f"[v9] mode=prediction  jobs={len(jobs)}")
    else:
        # Historic (default)
        mode = "historic"
        card_key = target or args.card or "all"  # bare "historic" → every Finseth card
        cards = _resolve_cards(card_key, args.card_file)
        for card, core_vol in cards:
            if card is None:
                spec = DesignSpec(name="synthetic", mode_hint="prediction",
                                  power_W=470e6 * args.q_scale,
                                  mdot_total_kg_s=args.mdot or 13.0)
                jobs.append((spec, None, core_vol, "synthetic"))
                continue
            miss = predictive_readiness(card)
            if miss:
                print(f"[{card.id}] card lacks / assumes: " + "; ".join(miss))
            idxs = (range(len(card.operating_points)) if args.op == "all"
                    else [int(args.op)])
            for oi in idxs:
                spec = design_spec_from_card(card, oi)
                # Apply CLI overrides onto the spec
                if args.mdot is not None:
                    spec.mdot_total_kg_s = args.mdot
                if args.upstream_heating is not None:
                    spec.upstream_heating_fraction = args.upstream_heating
                tag = (card.id if len(card.operating_points) == 1 or args.op != "all"
                       else f"{card.id}-op{oi}")
                jobs.append((spec, card, core_vol, tag))
        print(f"[v9] mode=historic  jobs={len(jobs)}")

    fuel = FuelCellParams(k_fuel=args.k_fuel, k_exponent=args.k_exp)
    neut_over = {k.strip(): float(v) for k, v in (kv.split("=") for kv in args.nparam)}
    struct = (StructuralPath(args.nonfuel_heating, args.bypass_area_ratio, args.bypass_loss_k)
              if args.bypass_area_ratio > 0 else None)
    results = []
    for spec, card, core_vol, tag in jobs:
        oi = 0
        if card is not None and "-op" in tag:
            try:
                oi = int(tag.split("-op")[-1])
            except ValueError:
                oi = 0
        op_card = card.operating_points[oi] if card and card.operating_points else None
        geom, op, setup = spec_to_engine_inputs(
            spec, peaking=args.peaking, h_mult=args.h_mult, f_mult=args.f_mult,
            q_prime_scale=args.q_scale, ht_exponent=args.ht_exp, mdot_override=args.mdot,
            shape_model=args.shape, structural=struct, neut_overrides=neut_over,
            radial_peaking=args.radial_peaking, hot_flow_factor=args.hot_flow_factor,
            chamber_mixing=not args.no_chamber_mixing,
            upstream_heating_fraction=args.upstream_heating, k_inlet=args.k_inlet,
            roughness=args.roughness, bypass_fraction=args.bypass_fraction,
            mode=mode, op_card_for_bypass=op_card)
        for sspec in args.stream:
            nm, m_, ti, to = sspec.split(":")
            setup = dataclasses.replace(setup, streams=setup.streams + [
                ParallelStream(nm, float(m_), float(ti), float(to))])
        closure = {}
        opc = card.operating_points[oi] if card else None
        if args.close_pressure:
            if opc is None or opc.chamber_pressure_Pa is None:
                print(f"[{tag}] --close-pressure needs a card chamber pressure; skipped")
            else:
                val, _ = close_pressure(geom, op, setup, fuel, card, opc.chamber_pressure_Pa.value,
                                        param=args.close_pressure)
                if args.close_pressure == "roughness":
                    geom = dataclasses.replace(geom, roughness=val)
                    closure["roughness_m_closed"] = val
                    closure["roughness_over_Dh_closed"] = val / geom.Dh
                elif args.close_pressure == "K_inlet":
                    op = dataclasses.replace(op, K_inlet=val)
                    closure["K_inlet_closed"] = val
                else:
                    op = dataclasses.replace(op, f_mult=val)
                    closure["f_mult_closed"] = val
        res = run_engine(geom, op, setup, nozzle_eps=args.eps, nozzle_eta=args.eta_noz,
                         core_volume=core_vol, card=card, tag=tag, flow_model=args.flow_model,
                         fuel=fuel, closure=closure, op_index=oi, bleed=not args.no_bleed)
        reporting.print_report(res)
        results.append(res)
        print(f"\n--- Writing diagnostics to {out_dir}/ ---")
        reporting.write_csv(res, out_dir)
        if not args.no_plot:
            reporting.make_plots(res, out_dir)
            reporting.make_comparison_plot(res, out_dir)
    # Batch outputs (always write master CSV; plot when not suppressed)
    if results:
        print(f"\n--- Batch summary ({len(results)} runs) → {out_dir}/ ---")
        reporting.write_all_results_csv(results, out_dir)
        if not args.no_plot:
            reporting.make_thrust_isp_plot(results, out_dir)
            reporting.make_observables_parity_plot(results, out_dir)
            if len(results) > 1:
                reporting.make_combined_comparison(results, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
