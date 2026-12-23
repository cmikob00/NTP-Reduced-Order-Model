"""
NTP ROM driver (v10.2) — one solve path for historic and prediction modes
======================================================================
    historic : DesignSpec from a Finseth card (+ fleet defaults) -> run_engine -> residuals
    predict  : DesignSpec from a design JSON                     -> run_engine -> FoMs
    compare  : HEU vs HALEU twins of a design (same core, enrichment swapped)
    selfcheck: verification suite (selfcheck.py)

The physics path is identical in every mode.  No input is derived from an observable.

CLI examples
  python run_ntp_rom.py historic all
  python run_ntp_rom.py historic nrx-a6 --kinetics
  python run_ntp_rom.py predict designs/haleu_demo_540MW.json --kinetics
  python run_ntp_rom.py compare designs/haleu_demo_540MW.json
  python run_ntp_rom.py selfcheck
"""
from __future__ import annotations
import argparse, sys, os, dataclasses, json
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    __package__ = "ntp_rom"

from .thermofluid import ChannelGeometry, OperatingPoint, ChannelResult, solve_channel
from .nozzle import ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult, compare_flow_models, G0
from .turbopump import balance_hot_bleed, CycleResult
from .mass import estimate_mass, MassBreakdown
from .test_cards import TestCard, load_card, load_by_name, CARD_LOADERS, predictive_readiness
from .fuel import FuelCellParams, cell_area_per_channel
from .neutronics import NeutronicsParams
from .nuclear_data import DataUncertainty
from .materials import CoreLayout, FuelSystem
from .coupled import EngineSetup, BypassPath, ParallelStream, solve_core, CoreSolution
from .historic import isp_equiv_ideal
from .gasprops import gas_state
from .design_spec import DesignSpec, design_spec_from_card, example_haleu_spec, choose_calibration_op
from . import diagnostics as dg
from . import reporting

VERSION = "10.2.1"

CANONICAL_CARDS = ["pewee-1", "nrx-a6", "nrx-a5", "nrx-a3", "nrx-a2", "nrx-est", "phoebus-1a",
                   "phoebus-1b", "phoebus-2a", "xe-prime", "kiwi-b4e", "kiwi-b4d", "nf-1", "rd-0410"]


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
    Isp_equiv_s: float = 0.0
    Isp_delivered_s: float = 0.0
    T_fuel_exit_K: float = 0.0
    T_chamber_K: float = 0.0
    T_exit_peak_K: float = 0.0
    P_chamber_Pa: float = 0.0
    engine_dry_kg: float = 0.0
    thrust_to_weight: float = 0.0
    T_fuel_max_K: float = 0.0
    T_fuel_avg_channel_K: float = 0.0
    Tw_max_K: float = 0.0
    T_fuel_profile: Optional[np.ndarray] = None
    fuel_cell_source: str = ""
    flow_model_Isp: Dict[str, float] = field(default_factory=dict)
    residuals: Dict[str, float] = field(default_factory=dict)
    inputs_used: Dict[str, Any] = field(default_factory=dict)
    closure: Dict[str, float] = field(default_factory=dict)
    lumped: Dict[str, float] = field(default_factory=dict)
    layout: Optional[CoreLayout] = None
    spec: Optional[DesignSpec] = None
    op_index: int = 0
    tag: str = "run"


# ---------------------------------------------------------------------------
def build_layout(spec: DesignSpec) -> CoreLayout:
    """Core layout (volume fractions, compositions) from a DesignSpec."""
    fuel = FuelSystem(kind=spec.fuel_system, enrichment_wt_pct=spec.enrichment_wt_pct or 93.0,
                      U_density_g_cc=spec.U_density_g_cc, UO2_vol_frac=spec.UO2_vol_frac,
                      coat_material=spec.coat_material, coat_thickness_m=spec.coat_thickness_m)
    kw = dict(core_radius_m=spec.core_radius_m, length_m=spec.heated_length_m,
              n_channels=int(spec.n_channels), Dh_m=spec.flow_Dh_m, fuel=fuel,
              n_fuel_elements=spec.n_fuel_elements, flat_to_flat_m=spec.element_flat_to_flat_m,
              fe_area_fraction_default=spec.fe_area_fraction,
              moderator_material=spec.moderator_material,
              moderator_vol_frac=spec.moderator_vol_frac or 0.0,
              support_material=spec.support_material, support_solid_frac=spec.support_solid_frac,
              reflector_material=spec.reflector_material,
              reflector_thickness_m=spec.reflector_thickness_m,
              T_moderator_K=spec.T_moderator_K)
    lay = CoreLayout(**kw)
    if spec.U_mass_kg:
        V_fuel_cc = lay.frac["fuel"] * lay.volume_m3 * 1e6
        fuel = dataclasses.replace(fuel, U_density_g_cc=spec.U_mass_kg * 1e3 / V_fuel_cc)
        lay = CoreLayout(**{**kw, "fuel": fuel})
        lay.provenance["U_density"] = f"DERIVED from U mass {spec.U_mass_kg} kg"
    return lay


def _neut_params(spec: DesignSpec, overrides: Optional[dict] = None) -> NeutronicsParams:
    zon = {"radial_zones": int(getattr(spec, "radial_zones", 0) or 0)}
    if getattr(spec, "zoning_step_ratio", None):
        zon["zoning_step_ratio"] = spec.zoning_step_ratio
    if getattr(spec, "zoning_max_multiplier", None):
        zon["zoning_max_multiplier"] = spec.zoning_max_multiplier
    ov = {**zon, **(spec.neutronics_overrides or {}), **(overrides or {})}
    if "radial_zones" in ov:
        ov["radial_zones"] = int(ov["radial_zones"])
    unc_fields = {f.name for f in dataclasses.fields(DataUncertainty)}
    np_fields = {f.name for f in dataclasses.fields(NeutronicsParams)}
    unc = DataUncertainty(**{k: v for k, v in ov.items() if k in unc_fields})
    return NeutronicsParams(unc=unc, **{k: v for k, v in ov.items() if k in np_fields and k != "unc"})


def spec_to_engine_inputs(spec: DesignSpec, *, h_mult=None, f_mult=None, k_inlet=None,
                          roughness=None, mdot_override=None, power_scale=1.0,
                          bypass_area_ratio="spec", upstream_heating_fraction="spec",
                          shape_model=None, radial_peaking="spec", hot_flow_factor=None,
                          chamber_mixing=None, neut_overrides=None, p_in_override=None,
                          want_kinetics=False):
    """Build (geom, op, setup) from a DesignSpec.  Keyword overrides are for calibration / CLI."""
    power_W = spec.power_W * power_scale
    mdot_total = mdot_override if mdot_override is not None else spec.mdot_total_kg_s
    p_in = p_in_override if p_in_override is not None else spec.p_in_Pa
    L, Dh, n = spec.heated_length_m, spec.flow_Dh_m, int(spec.n_channels)
    geom = ChannelGeometry(L=L, Dh=Dh, n_channels=n)
    rough = roughness if roughness is not None else spec.roughness_m
    if rough is not None:
        geom = dataclasses.replace(geom, roughness=rough)
    op = OperatingPoint(
        mdot_total=mdot_total, Tb_in=spec.T_in_K, p_in=p_in,
        q_prime_avg=power_W / max(n * L, 1e-12), power_peaking=spec.power_peaking,
        h_mult=spec.h_mult if h_mult is None else h_mult,
        f_mult=spec.f_mult if f_mult is None else f_mult,
        ht_exponent=spec.ht_exponent, use_dissociation=True,
        K_inlet=spec.K_inlet if k_inlet is None else k_inlet)
    lay = build_layout(spec)
    loading = None
    if spec.axial_loading:
        tab = np.array(spec.axial_loading, float)
        loading = lambda xi, t=tab: np.interp(xi, t[:, 0], t[:, 1])
    streams = [ParallelStream(s.name, s.mdot_kg_s, s.T_in_K, s.T_out_K) for s in spec.streams]
    if mdot_override is not None and spec.mdot_total_kg_s > 0 and streams:
        kf = mdot_override / spec.mdot_total_kg_s
        streams = [dataclasses.replace(s, mdot=s.mdot * kf) for s in streams]
    ar = spec.bypass_area_ratio if bypass_area_ratio == "spec" else bypass_area_ratio
    bypass = BypassPath(area_ratio=ar, K_minor=spec.bypass_K_minor) if (ar and not streams) else None
    shp = shape_model or spec.shape_model
    if shp == "diffusion":                       # v9 name
        shp = "multigroup"
    setup = EngineSetup(
        power_W=power_W, mdot_total=mdot_total, layout=lay, streams=streams, bypass=bypass,
        upstream_heating_fraction=(spec.upstream_heating_fraction
                                   if upstream_heating_fraction == "spec" else upstream_heating_fraction),
        moderator_cooling=spec.moderator_cooling, T_pump_exit_K=spec.T_pump_exit_K,
        support_cooling=getattr(spec, "support_cooling", "with_bypass"),
        shape_model=shp, neutronics=_neut_params(spec, neut_overrides), loading=loading,
        chamber_mixing=spec.chamber_mixing if chamber_mixing is None else chamber_mixing,
        plenum_area_m2=np.pi * lay.core_radius_m ** 2,
        radial_peaking=spec.radial_peaking if radial_peaking == "spec" else radial_peaking,
        hot_flow_factor=hot_flow_factor, want_kinetics=want_kinetics,
        power_basis=getattr(spec, "power_basis", "thermal"),
        orificing=getattr(spec, "orificing", "uniform_exit_T"),
        element_channel_peaking=float(getattr(spec, "element_channel_peaking", 1.0)))
    return geom, op, setup


def _fuel_cell(geom, spec: Optional[DesignSpec], fuel):
    if spec is None:
        return cell_area_per_channel(geom.n_channels, None, None, None, fuel)
    return cell_area_per_channel(geom.n_channels, spec.n_channels_per_element,
                                 spec.element_flat_to_flat_m, spec.core_diameter_m, fuel)


def _close_throat(geom, op, setup, fuel, A_cell, A_t, eps, eta, flow_model):
    """Solve p_in so the choked throat passes the nozzle flow (pressure closure)."""
    from scipy.optimize import brentq

    def mismatch(lp):
        o2 = dataclasses.replace(op, p_in=float(np.exp(lp)))
        sol = solve_core(geom, o2, setup, fuel, A_cell)
        noz = evaluate_nozzle(ChamberState(Tc=sol.T_chamber, Pc=sol.p_chamber),
                              NozzleGeometry(epsilon=eps, eta_noz=eta), flow_model=flow_model)
        return sol.p_chamber * A_t / noz.cstar - setup.mdot_total
    lp = brentq(mismatch, np.log(1.0e6), np.log(2.0e7), xtol=1e-5)
    return float(np.exp(lp))


def run_engine(geom, op, setup, *, spec: Optional[DesignSpec] = None, card: Optional[TestCard] = None,
               fuel: Optional[FuelCellParams] = None, tag: str = "run", op_index: int = 0,
               core_volume: Optional[float] = None, bleed: bool = True,
               closure: Optional[Dict[str, float]] = None) -> EngineResult:
    nozzle_eps = spec.nozzle_eps if spec else 100.0
    nozzle_eta = spec.nozzle_eta if spec else 0.96
    flow_model = spec.flow_model if spec else "equilibrium"
    if fuel is None:
        k0 = (spec.k_fuel_W_mK if spec and spec.k_fuel_W_mK else
              (setup.layout.fuel.k_default() if setup.layout else 35.0))
        fuel = FuelCellParams(k_fuel=k0, k_exponent=spec.k_fuel_exp if spec else 0.0)
    mdot_total = setup.mdot_total
    A_cell, src = _fuel_cell(geom, spec, fuel)
    closure = dict(closure or {})
    if spec is not None and spec.throat_area_m2:
        p_in = _close_throat(geom, op, setup, fuel, A_cell, spec.throat_area_m2,
                             nozzle_eps, nozzle_eta, flow_model)
        op = dataclasses.replace(op, p_in=p_in)
        closure["p_in_from_throat_MPa"] = p_in / 1e6

    sol = solve_core(geom, op, setup, fuel, A_cell)
    ch = sol.channel
    T0, p0 = sol.T_chamber, sol.p_chamber
    cycle = balance_hot_bleed(mdot_total=mdot_total, Pc=p0, Tc=T0, p_pump_in=0.3e6,
                              p_pump_out=op.p_in * 1.05, rho_pump_in=70.0)
    mdot_bleed = min(cycle.mdot_bleed, 0.5 * mdot_total) if (bleed and cycle.success) else 0.0
    mdot_noz = max(mdot_total - mdot_bleed, 1e-6)
    noz = evaluate_nozzle(ChamberState(Tc=T0, Pc=p0, mdot=mdot_noz),
                          NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta), flow_model=flow_model)
    flow_cmp = compare_flow_models(ChamberState(Tc=T0, Pc=p0),
                                   NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta))
    thrust = noz.thrust + mdot_bleed * cycle.Isp_bleed_vac * G0
    Isp_del = thrust / (mdot_total * G0)
    power_MW = setup.power_W / 1e6
    lay = setup.layout
    vol = core_volume or (lay.volume_m3 if lay else 0.25)
    mass = estimate_mass(vol, power_MW, max(thrust / 1e3, 1.0), p0)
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
    dg.closure_from_card(op_card, setup.power_W, mdot_total, sol.Tb_in_used, op.p_in, rep)
    rep.ledger["power_thermal_MW"] = power_MW
    rep.ledger["jet_kinetic_power_MW"] = 0.5 * mdot_noz * noz.ue ** 2 / 1e6
    rep.ledger["thermal_to_jet_eff"] = 0.5 * mdot_noz * noz.ue ** 2 / setup.power_W
    rep.ledger["pump_power_MW"] = cycle.pump_power / 1e6
    rep.ledger["pump_over_thermal"] = cycle.pump_power / setup.power_W
    rep.ledger["Isp_frozen_minus_equil_s"] = flow_cmp["frozen"] - flow_cmp["equilibrium"]
    rep.ledger["Isp_bleed_debit_s"] = noz.Isp_delivered - Isp_del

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

    nr = sol.neut
    mdot_bypass = sum(s.mdot for s in setup.streams) + sol.mdot_struct
    inputs_used = {
        "n_channels": geom.n_channels, "L_m": geom.L, "Dh_m": geom.Dh,
        "mdot_total_kg_s": mdot_total, "mdot_core_kg_s": sol.mdot_core,
        "mdot_bypass_kg_s": mdot_bypass, "bypass_fraction": mdot_bypass / mdot_total,
        "bypass_area_ratio": sol.area_ratio_used, "power_total_MW": power_MW,
        "upstream_heating_fraction": sol.upstream_fraction,
        "upstream_heating_source": sol.upstream_source,
        "n_prescribed_streams": len(setup.streams),
        "Tb_in_K": sol.Tb_in_used, "p_in_Pa": op.p_in,
        "p_in_source": spec.p_in_source if spec else "cli",
        "shape_model": setup.shape_model,
        "h_mult": op.h_mult, "f_mult": op.f_mult, "ht_exponent": op.ht_exponent,
        "K_inlet": op.K_inlet, "roughness_m": geom.roughness,
        "k_fuel_W_mK": fuel.k_fuel, "k_exponent": fuel.k_exponent,
        "fuel_cell_area_source": src, "radial_peaking": sol.radial_peaking,
        "radial_peaking_source": "neutronics" if setup.radial_peaking is None else "input",
        "hot_flow_factor": setup.hot_flow_factor, "chamber_mixing": setup.chamber_mixing,
        "orificing": setup.orificing, "dp_orifice_Pa": sol.dp_orifice_Pa,
        "channel_D_basis": spec.channel_D_basis, "flow_Dh_m": spec.flow_Dh_m,
        "radial_zones": int(getattr(spec, "radial_zones", 0) or 0),
        "element_channel_peaking": setup.element_channel_peaking,
        "F_r_core": sol.radial_peaking / setup.element_channel_peaking,
        "power_basis": setup.power_basis, "lost_fraction": sol.lost_fraction,
        "bleed_cycle": bleed, "nozzle_eps": nozzle_eps, "eta_noz": nozzle_eta,
        "flow_model": flow_model,
    }
    if lay is not None:
        inputs_used.update({
            "fuel_system": lay.fuel.kind, "enrichment_wt_pct": lay.fuel.enrichment_wt_pct,
            "U_density_g_cc": (lay.fuel.composition().get("U235", 0.0) * 235.04
                               + lay.fuel.composition().get("U238", 0.0) * 238.05) * 1e24 / 6.02214076e23,
            "core_radius_m": lay.core_radius_m, "reflector": f"{lay.reflector_material} {lay.reflector_thickness_m:.2f} m",
            "moderator": f"{lay.moderator_material or 'none'} {lay.moderator_vol_frac:.2f}",
            **{f"vfrac_{k}": v for k, v in lay.frac.items()}})
    lumped = {}
    if setup.want_kinetics and nr is not None and nr.kinetics is not None:
        lumped = _lumped(geom, op, setup, sol, fuel, A_cell)
    res = EngineResult(
        card=card, channel=ch, nozzle=noz, cycle=cycle, mass=mass, diag=rep, core=sol,
        power_MW=power_MW, thrust_kN=thrust / 1e3, Isp_equiv_s=Isp_equiv,
        Isp_delivered_s=Isp_del, T_fuel_exit_K=sol.T_core_exit, T_chamber_K=T0,
        T_exit_peak_K=sol.T_exit_peak, P_chamber_Pa=p0, engine_dry_kg=mass.engine_dry,
        thrust_to_weight=tw, T_fuel_max_K=float(np.max(Tf_hot)),
        T_fuel_avg_channel_K=float(np.max(Tf_avg)), Tw_max_K=Tw_max, T_fuel_profile=Tf_avg,
        fuel_cell_source=src, flow_model_Isp=flow_cmp, residuals=residuals,
        inputs_used=inputs_used, closure=closure, lumped=lumped, layout=lay, spec=spec,
        op_index=op_index, tag=tag)
    return res


def _lumped(geom, op, setup, sol, fuel, A_cell) -> Dict[str, float]:
    """Lumped thermal parameters for kinetics / stability, all from the steady solution."""
    lay = setup.layout
    ch = sol.channel
    V = lay.volume_m3
    q0 = sol.P_core_W / V
    Tf = float(np.mean(sol.Tf_mean))
    Tb = float(np.mean(ch.Tb))
    A_f = (Tf - Tb) / q0
    caps = lay.heat_capacity(Tf)
    C_f = caps["fuel"]
    out = dict(q0_W_m3=q0, T_fuel_mean_K=Tf, T_bulk_mean_K=Tb, A_f_K_m3_W=A_f,
               C_fuel_J_m3K=C_f, tau_f_s=C_f * A_f, C_fuel_J_K=C_f * V,
               H_fuel_coolant_W_K=sol.P_core_W / (Tf - Tb))
    e = sol.energy
    if lay.moderator_material and lay.moderator_vol_frac > 0 and e is not None and e.moderator > 0:
        A_m = (lay.T_moderator_K - sol.Tb_in_used) / q0
        out.update(A_m_K_m3_W=A_m, C_mod_J_m3K=caps["moderator"],
                   tau_m_s=caps["moderator"] * A_m / max(e.moderator * setup.power_W / sol.P_core_W, 1e-9))
    # propellant density response to power at fixed flow (+/-2 %)
    xs = ch.x
    qp = ch.q_prime.copy()
    rho = []
    for f in (1.02, 0.98):
        cf = solve_channel(geom, dataclasses.replace(op, mdot_total=sol.mdot_core, Tb_in=sol.Tb_in_used),
                           n_points=len(xs), power_shape=lambda x, f=f: f * float(np.interp(x, xs, qp)))
        rho.append(float(np.mean(cf.rho)))
    out["B_p_kgm3_per_Wm3"] = -(rho[0] - rho[1]) / (0.04 * q0)
    out["rho_H2_mean_kg_m3"] = float(np.mean(ch.rho))
    out["tau_p_s"] = float(np.mean(ch.rho)) * geom.n_channels * geom.Ac * geom.L / sol.mdot_core
    return out


# ---------------------------------------------------------------------------
def run_spec(spec: DesignSpec, card: Optional[TestCard] = None, op_index: int = 0,
             tag: Optional[str] = None, want_kinetics: bool = False, **overrides) -> EngineResult:
    geom, op, setup = spec_to_engine_inputs(spec, want_kinetics=want_kinetics, **overrides)
    return run_engine(geom, op, setup, spec=spec, card=card, tag=tag or spec.name,
                      op_index=op_index, bleed=spec.hot_bleed)


def run_card(card_id: str, op_index: Optional[int] = None, want_kinetics=False, **overrides):
    card = load_by_name(card_id)
    oi = choose_calibration_op(card) if op_index is None else op_index
    spec = design_spec_from_card(card, oi)
    return run_spec(spec, card, oi, tag=card.id if len(card.operating_points) == 1 else f"{card.id}-op{oi}",
                    want_kinetics=want_kinetics, **overrides)


def heu_haleu_twins(spec: DesignSpec) -> Tuple[DesignSpec, DesignSpec]:
    """Same core with enrichment 93 % and 19.75 % (everything else identical)."""
    heu = dataclasses.replace(spec, name=spec.name + "_HEU93", enrichment_wt_pct=93.0)
    hal = dataclasses.replace(spec, name=spec.name + "_HALEU19.75", enrichment_wt_pct=19.75)
    return heu, hal


# ---------------------------------------------------------------------------
def _kinetics_outputs(results: List[EngineResult], out_dir: Path, plot=True):
    from . import kinetics as kin, stability as stab
    cores, cases, rows = [], [], []
    colors = ["tab:blue", "tab:red", "tab:green", "tab:purple", "tab:orange"]
    for i, r in enumerate(results):
        if r.core.neut is None or r.core.neut.kinetics is None:
            continue
        c = kin.core_from_rom(r)
        cores.append(c)
        sc = stab.case_from_rom(r, color=colors[i % len(colors)])
        cases.append(sc)
        d = stab.diagnose(sc)
        print("\n" + stab.format_diagnosis(d))
        summ = kin.summary(c)
        print("  kinetics: " + ", ".join(f"{k}={v:.4g}" for k, v in summ.items()))
        rows.append({"tag": r.tag, **summ, **{f"tf_{k}": v for k, v in d.items()
                                              if isinstance(v, (int, float))}, "verdict": d["verdict"]})
    if rows:
        out_dir.mkdir(parents=True, exist_ok=True)
        import csv
        with open(out_dir / "kinetics_stability.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for row in rows:
                w.writerow(row)
        if plot:
            kin.plot_period(cores, out_dir / "period_vs_reactivity.png")
            stab.bode_overlay(cases, out_dir / "bode_overlay.png")
        print(f"  wrote {out_dir/'kinetics_stability.csv'}" + (" + period/Bode plots" if plot else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(description=f"NTP ROM v{VERSION}")
    ap.add_argument("mode", nargs="?", default="historic",
                    choices=["historic", "predict", "prediction", "compare", "selfcheck", "list"])
    ap.add_argument("target", nargs="?", default=None,
                    help="card name/all (historic) or design JSON (predict/compare); 'demo' = HALEU demo")
    ap.add_argument("--op", default="cal", help="operating-point index, 'all', or 'cal' (calibration OP)")
    ap.add_argument("--kinetics", action="store_true", help="kinetics parameters, period and Bode outputs")
    ap.add_argument("--h-mult", type=float, default=None)
    ap.add_argument("--f-mult", type=float, default=None)
    ap.add_argument("--bypass-area-ratio", type=float, default=None,
                    help="override the hydraulic bypass flow-area ratio (0 disables)")
    ap.add_argument("--p-in", type=float, default=None, help="override core-inlet pressure [Pa]")
    ap.add_argument("--upstream-heating", type=float, default=None,
                    help="override the deposition-derived upstream heating fraction")
    ap.add_argument("--shape", choices=["multigroup", "cosine"], default=None)
    ap.add_argument("--nparam", action="append", default=[], metavar="KEY=VAL",
                    help="neutronics / nuclear-data overrides, e.g. RI238=1.1, mu_gamma_scale=0.9")
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if args.mode == "selfcheck":
        from . import selfcheck
        return selfcheck.main()
    if args.mode == "list":
        for c in CANONICAL_CARDS:
            card = load_by_name(c)
            print(f"  {c:12s} {card.name:14s} OPs: " + "; ".join(o.name for o in card.operating_points))
        return 0
    ov = {}
    if args.h_mult is not None: ov["h_mult"] = args.h_mult
    if args.f_mult is not None: ov["f_mult"] = args.f_mult
    if args.bypass_area_ratio is not None: ov["bypass_area_ratio"] = args.bypass_area_ratio
    if args.p_in is not None: ov["p_in_override"] = args.p_in
    if args.upstream_heating is not None: ov["upstream_heating_fraction"] = args.upstream_heating
    if args.shape: ov["shape_model"] = args.shape
    if args.nparam:
        ov["neut_overrides"] = {k.strip(): float(v) for k, v in (kv.split("=") for kv in args.nparam)}

    jobs = []
    mode = "predict" if args.mode == "prediction" else args.mode
    if mode in ("predict", "compare"):
        if args.target in (None, "demo"):
            spec = example_haleu_spec()
        else:
            spec = DesignSpec.from_json(args.target)
        specs = list(heu_haleu_twins(spec)) if mode == "compare" else [spec]
        for s in specs:
            jobs.append((s, None, 0, s.name))
    else:
        keys = CANONICAL_CARDS if args.target in (None, "all") else [args.target]
        for key in keys:
            card = load_by_name(key)
            if args.op == "all":
                idxs = range(len(card.operating_points))
            elif args.op == "cal":
                idxs = [choose_calibration_op(card)]
            else:
                idxs = [int(args.op)]
            for oi in idxs:
                spec = design_spec_from_card(card, oi)
                tag = card.id if len(card.operating_points) == 1 else f"{card.id}-op{oi}"
                jobs.append((spec, card, oi, tag))
    print(f"[v{VERSION}] mode={mode} jobs={len(jobs)}")
    results = []
    for spec, card, oi, tag in jobs:
        try:
            res = run_spec(spec, card, oi, tag=tag, want_kinetics=args.kinetics, **ov)
        except Exception as e:
            print(f"[{tag}] FAILED: {e}")
            continue
        reporting.print_report(res)
        reporting.write_csv(res, out_dir)
        if not args.no_plot:
            reporting.make_plots(res, out_dir)
            reporting.make_comparison_plot(res, out_dir)
        results.append(res)
    if results:
        reporting.write_all_results_csv(results, out_dir)
        if not args.no_plot and mode == "historic":
            reporting.make_thrust_isp_plot(results, out_dir)
            reporting.make_observables_parity_plot(results, out_dir)
            if len(results) > 1:
                reporting.make_combined_comparison(results, out_dir)
        if args.kinetics:
            _kinetics_outputs(results, out_dir, plot=not args.no_plot)
        if mode == "compare" and len(results) == 2:
            reporting.print_compare(results)
            reporting.write_compare_csv(results, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
