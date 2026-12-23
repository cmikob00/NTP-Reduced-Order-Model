"""
DesignSpec — mode-agnostic engine inputs for the NTP ROM  (v10.1)
==============================================================
Historic mode and prediction mode share ONE solve path:

    DesignSpec  ->  spec_to_engine_inputs  ->  run_engine  ->  EngineResult

v10 changes
-----------
* A DesignSpec now describes the CORE (fuel system, enrichment, loading,
  moderator, reflector, support structure), so the neutronics can be built
  from composition.  HEU vs HALEU is a change of `enrichment_wt_pct` (and
  usually of loading), not of hand-entered kinetics coefficients.
* f238, beta_total, Lambda_s, alpha_T_per_K are OUTPUTS now (computed by the
  neutronics).  If you set them they are reported next to the computed values
  for comparison only.
* design_spec_from_card() no longer uses ANY observable to build inputs:
    - inlet pressure: reported value, else the fleet nominal (p_in_source is
      recorded; in calibration it is a latent per-card parameter)
    - no auto-inferred bypass; cards without tabulated streams get a hydraulic
      bypass path with a nominal flow-area ratio (latent in calibration)
* upstream_heating_fraction / radial_peaking default to None = computed.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import json
from pathlib import Path
import numpy as np

from .fleet_defaults import defaults_for, CARD_OVERRIDES
from .materials import fuel_system_from_text


@dataclass
class StreamSpec:
    name: str
    mdot_kg_s: float
    T_in_K: float
    T_out_K: float
    notes: str = ""


@dataclass
class DesignSpec:
    name: str = "unnamed"
    mode_hint: str = "prediction"   # "historic" | "prediction" (informational)

    # --- Power / flow / inlet ---
    power_W: float = 500e6
    mdot_total_kg_s: float = 15.0
    T_in_K: float = 128.0                       # core-inlet temperature (after upstream heating)
    T_pump_exit_K: Optional[float] = None       # if set, core-inlet T is computed from upstream heat
    p_in_Pa: float = 5.5e6                      # core-inlet (plenum) pressure
    p_in_source: str = "design"                 # reported | design | fleet-nominal (ASSUMED)
    throat_area_m2: Optional[float] = None      # if set, p_in is solved so the choked throat passes mdot
    upstream_heating_fraction: Optional[float] = None   # None -> energy deposition
    orificing: str = "uniform_exit_T"           # v10.1: uniform_exit_T (orificed, Rover practice) | none
    radial_zones: int = 0                       # v10.2: equal-area loading rings designed for flat
                                                # radial power (0 = uniform loading)
    zoning_step_ratio: Optional[float] = None   # v10.2: discrete loadings this ratio apart
    zoning_max_multiplier: Optional[float] = None  # v10.2: peak/mean loading limit
    element_channel_peaking: float = 1.0        # v10.2: hottest channel / element-average power
                                                # (in-element heterogeneity, not resolved by the ROM)
    power_basis: str = "thermal"                # v10.1: thermal (fission power rating) |
                                                # calorimetric (enthalpy-balance power: Rover/NERVA)

    # --- Geometry ---
    heated_length_m: float = 0.89
    channel_Dh_m: float = 0.0025
    channel_D_basis: str = "flow"               # v10.2: 'flow' (bore the gas sees) | 'drilled'
                                                # (hole before coating: flow bore = D - 2 t_coat)
    n_channels: int = 19000
    n_channels_per_element: Optional[int] = 19
    n_fuel_elements: Optional[int] = None
    core_diameter_m: Optional[float] = None
    core_length_m: Optional[float] = None
    element_flat_to_flat_m: Optional[float] = None
    roughness_m: Optional[float] = None
    fe_area_fraction: float = 0.80              # fuel-element share of core area if no element count

    # --- Flow paths ---
    streams: List[StreamSpec] = field(default_factory=list)
    bypass_area_ratio: Optional[float] = None   # hydraulic non-fuel path (None = no such path)
    bypass_K_minor: float = 1.5
    allow_auto_bypass: bool = False             # v9 field, IGNORED in v10 (kept so old JSON loads)

    # --- Fuel ---
    fuel_system: str = "graphite_composite"     # graphite_composite | cercer_ZrC_UO2 | cermet_W_UO2 | carbide_ZrNbC
    enrichment_wt_pct: Optional[float] = 93.0
    U_density_g_cc: Optional[float] = None      # g U per cc of fuel-bearing solid
    U_mass_kg: Optional[float] = None           # alternative: total U mass (overrides density)
    UO2_vol_frac: Optional[float] = None
    coat_material: str = "NbC"
    coat_thickness_m: float = 75e-6
    k_fuel_W_mK: Optional[float] = None         # None -> fuel-system default
    k_fuel_exp: float = 0.0

    # --- Moderator / support / reflector ---
    moderator_material: Optional[str] = None    # e.g. ZrH1.85
    moderator_vol_frac: float = 0.0
    T_moderator_K: float = 600.0
    moderator_cooling: str = "two_pass"         # two_pass (upstream) | parallel (bypass/streams)
    support_cooling: str = "with_bypass"        # v10.1: with_bypass | two_pass (support heat upstream)
    support_material: str = "graphite_ref"
    support_solid_frac: float = 0.80
    reflector_material: str = "Be"
    reflector_thickness_m: float = 0.20

    # --- Neutronics options ---
    shape_model: str = "multigroup"             # multigroup | cosine
    axial_loading: Optional[List[List[float]]] = None
    radial_peaking: Optional[float] = None      # None -> neutronics F_r
    power_peaking: float = 1.25                 # cosine shape only
    neutronics_overrides: Dict[str, Any] = field(default_factory=dict)

    # --- reference kinetics values (comparison only; computed values are used) ---
    f238: Optional[float] = None
    beta_total: Optional[float] = None
    Lambda_s: Optional[float] = None
    alpha_T_per_K: Optional[float] = None

    # --- Correlation multipliers (calibration targets; 1 = textbook correlation) ---
    h_mult: float = 1.0
    f_mult: float = 1.0
    K_inlet: float = 0.0
    ht_exponent: float = 0.55

    # --- Nozzle / cycle ---
    nozzle_eps: float = 100.0
    nozzle_eta: float = 0.96
    chamber_mixing: bool = True
    hot_bleed: bool = True
    flow_model: str = "equilibrium"

    observation_card_id: Optional[str] = None
    notes: str = ""
    provenance: Dict[str, str] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=float))

    @classmethod
    def from_dict(cls, d: dict) -> "DesignSpec":
        streams = [StreamSpec(**s) if isinstance(s, dict) else s for s in d.get("streams", [])]
        known = set(cls.__dataclass_fields__)
        kwargs = {k: v for k, v in d.items() if k in known and k != "streams"}
        kwargs["streams"] = streams
        ignored = sorted(set(d) - known)
        spec = cls(**kwargs)
        if ignored:
            spec.notes = (spec.notes + f" [ignored v9 fields: {ignored}]").strip()
        return spec

    @classmethod
    def from_json(cls, path) -> "DesignSpec":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @property
    def flow_Dh_m(self) -> float:
        """v10.2: bore the gas sees.  Finseth gives HOLE sizes (0.100 / 0.110 in); the NbC
        coating was deposited inside them, so the flow bore is D - 2 t_coat."""
        if self.channel_D_basis == "drilled":
            return float(self.channel_Dh_m - 2.0 * (self.coat_thickness_m or 0.0))
        return float(self.channel_Dh_m)

    @property
    def core_radius_m(self) -> float:
        if self.core_diameter_m:
            return 0.5 * self.core_diameter_m
        if self.n_fuel_elements and self.element_flat_to_flat_m:
            A = self.n_fuel_elements * 0.5 * np.sqrt(3) * self.element_flat_to_flat_m ** 2 \
                / self.fe_area_fraction
            return float(np.sqrt(A / np.pi))
        # from the channel count with an assumed coolant fraction of 0.25
        A = self.n_channels * np.pi * (0.5 * self.channel_Dh_m) ** 2 / 0.25
        return float(np.sqrt(A / np.pi))


def calibration_ops(card) -> List[int]:
    """v10.1: operating points flagged extras['calibrate'] (time-consistent measured points);
    otherwise the single point chosen by choose_calibration_op."""
    idx = [i for i, op in enumerate(card.operating_points) if (op.extras or {}).get("calibrate")]
    return idx or [_legacy_choice(card)]


def _legacy_choice(card) -> int:
    for i, op in enumerate(card.operating_points):
        nm = op.name.lower()
        if "table c-1" in nm or "achieved" in nm:
            return i
    return 0


def choose_calibration_op(card) -> int:
    """Default historic point: the highest-power calibration point (v10.1), else the
    Table C-1 / achieved average over design state points."""
    idx = [i for i, op in enumerate(card.operating_points) if (op.extras or {}).get("calibrate")]
    if idx:
        return max(idx, key=lambda i: card.operating_points[i].power_MW.value)
    return _legacy_choice(card)


def design_spec_from_card(card, op_index: Optional[int] = None) -> DesignSpec:
    """Historic DesignSpec from a card + fleet defaults.  Uses NO observable."""
    if op_index is None:
        op_index = choose_calibration_op(card)
    op = card.operating_points[op_index]
    g = card.geometry
    fd = defaults_for(card.id)
    dv, prov = fd["values"], dict(fd["provenance"])

    def _v(u, default=None):
        if u is None:
            return default
        v = getattr(u, "value", u)
        return default if v is None else v

    power_W = _v(op.power_MW, 500.0) * 1e6
    mdot = _v(op.mdot_kg_s, power_W / (15000.0 * 2000.0))
    p_in = _v(op.core_inlet_pressure_Pa)
    if p_in is not None:
        p_src = "reported"
    else:
        p_in, p_src = dv["p_in_nominal_Pa"], "fleet-nominal (ASSUMED; not derived from chamber pressure)"
    Tb_in = _v(op.T_core_inlet_K, 128.0)
    L = g.heated_length_m or g.core_length_m or 0.89
    Dh = g.channel_Dh_m or 0.0025
    n_per = g.n_channels_per_element or 19
    nFE = g.n_fuel_elements or dv.get("n_fuel_elements")
    if g.n_fuel_elements is None and "n_fuel_elements" in dv:
        prov["n_fuel_elements"] = prov.get("n_fuel_elements", "ASSUMED")
    n_ch = int(g.n_channels_total or (nFE or 1000) * n_per)
    streams = [StreamSpec(s.name, s.mdot_kg_s, s.T_in_K, s.T_out_K, getattr(s, "notes", ""))
               for s in (op.streams or [])]
    if "fuel_system" in CARD_OVERRIDES.get(card.id, {}):
        fuel_sys = dv["fuel_system"]
    else:
        fuel_sys = fuel_system_from_text(card.materials.fuel_form, card.materials.moderator)
    extras = dict(getattr(card, "extras", {}) or {})
    spec = DesignSpec(
        name=f"{card.id}-op{op_index}", mode_hint="historic",
        power_W=power_W, power_basis="calorimetric", mdot_total_kg_s=mdot, T_in_K=Tb_in, p_in_Pa=p_in, p_in_source=p_src,
        heated_length_m=L, channel_Dh_m=Dh, channel_D_basis="drilled",
        n_channels=n_ch, n_channels_per_element=n_per,
        n_fuel_elements=nFE, core_diameter_m=g.core_diameter_m, core_length_m=g.core_length_m,
        element_flat_to_flat_m=g.element_flat_to_flat_m or 0.01905,
        fe_area_fraction=dv["fe_area_fraction"],
        streams=streams,
        bypass_area_ratio=None if streams else dv["bypass_area_ratio"],
        fuel_system=fuel_sys,
        enrichment_wt_pct=card.materials.enrichment_wt_pct or 93.0,
        U_density_g_cc=dv.get("U_density_g_cc"), U_mass_kg=dv.get("U_mass_kg"),
        coat_material=dv["coat_material"], coat_thickness_m=dv["coat_thickness_m"],
        k_fuel_W_mK=dv["k_fuel_W_mK"],
        moderator_material=dv.get("moderator_material"),
        moderator_vol_frac=dv.get("moderator_vol_frac", 0.0),
        T_moderator_K=dv["T_moderator_K"], moderator_cooling=dv["moderator_cooling"],
        support_cooling=dv.get("support_cooling", "with_bypass"),
        radial_zones=int(dv.get("radial_zones", 0) or 0),
        zoning_step_ratio=dv.get("zoning_step_ratio"),
        zoning_max_multiplier=dv.get("zoning_max_multiplier"),
        element_channel_peaking=float(dv.get("element_channel_peaking", 1.0)),
        support_material=dv["support_material"], support_solid_frac=dv["support_solid_frac"],
        reflector_material=dv["reflector_material"], reflector_thickness_m=dv["reflector_thickness_m"],
        axial_loading=extras.get("axial_loading"),
        observation_card_id=card.id,
        notes=f"from card {card.id} / {getattr(card, 'name', '')}, op {op_index} ({op.name})",
        provenance={**prov, "p_in": p_src}, extras=extras)
    return spec


def example_haleu_spec(enrichment_wt_pct: float = 19.75, name: Optional[str] = None,
                       power_MW: float = 540.0, mdot_kg_s: float = 13.0) -> DesignSpec:
    """
    Illustrative ZrH-moderated ZrC-UO2 cercer core (ANL/NSE-20/55-like class,
    540 MWth).  NOT the ANL design: geometry and loading are illustrative, chosen
    so the HALEU core has k_eff ~ 1.13 with drums out (controllable by drums).
    The HEU twin (enrichment 93 %) is the same core with only the enrichment changed.
    """
    tag = "haleu" if enrichment_wt_pct < 20 else "heu"
    return DesignSpec(
        name=name or f"{tag}_demo_540MW", mode_hint="prediction",
        power_W=power_MW * 1e6, mdot_total_kg_s=mdot_kg_s,
        T_in_K=300.0, p_in_Pa=6.0e6, p_in_source="design",
        heated_length_m=0.89, channel_Dh_m=0.0025, n_channels=12000,
        core_diameter_m=0.60, fe_area_fraction=0.60,
        streams=[], bypass_area_ratio=None,
        fuel_system="cercer_ZrC_UO2", enrichment_wt_pct=enrichment_wt_pct,
        UO2_vol_frac=0.10, coat_material="ZrC", coat_thickness_m=0.0, k_fuel_W_mK=15.0,
        moderator_material="ZrH1.85", moderator_vol_frac=0.10, T_moderator_K=600.0,
        moderator_cooling="two_pass",
        support_material="graphite_ref", support_solid_frac=0.5,
        reflector_material="Be", reflector_thickness_m=0.15,
        radial_zones=10, element_channel_peaking=1.095,      # v10.2 design choice / ASSUMED
        notes="Illustrative design point; not a flight design.",
        provenance={"all": "ASSUMED illustrative design"})
