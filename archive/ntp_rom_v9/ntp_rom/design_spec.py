"""
DesignSpec — mode-agnostic engine inputs for the NTP ROM (v9)
=============================================================
Historic mode and prediction mode share ONE solve path:

    DesignSpec  →  spec_to_engine_inputs  →  run_engine  →  EngineResult
                         (same code)
                            │
                 ┌──────────┴──────────┐
            historic                 prediction
            (optional card           (no card,
             residuals)               FoMs only)

A DesignSpec carries everything the solver needs.  A TestCard may still
supply observations for residual comparison, but the card is no longer
required to run the physics.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Callable
import json
from pathlib import Path
import numpy as np


@dataclass
class StreamSpec:
    name: str
    mdot_kg_s: float
    T_in_K: float
    T_out_K: float
    notes: str = ""


@dataclass
class DesignSpec:
    """
    Complete specification of an NTP design point for the thermofluid ROM.

    Required for either mode:
      name, power_W, mdot_total_kg_s, geometry essentials, fuel_system tag.

    Predictive HEU/HALEU fields (optional but recommended for prediction):
      enrichment_wt_pct, f238, beta_total, Lambda_s, alpha_T_per_K,
      fuel_system ('graphite_composite' | 'cermet_W_UO2' | 'cermet_Mo_UO2' | ...).

    Historic-only convenience:
      observation_card_id — if set, residuals may be computed against that card.
    """
    name: str = "unnamed"
    mode_hint: str = "prediction"   # "historic" | "prediction" (informational)

    # --- Power / flow ---
    power_W: float = 500e6
    mdot_total_kg_s: float = 15.0
    T_in_K: float = 128.0
    p_in_Pa: float = 5.5e6
    upstream_heating_fraction: float = 0.04

    # --- Geometry ---
    heated_length_m: float = 0.89
    channel_Dh_m: float = 0.0025
    n_channels: int = 19000
    n_channels_per_element: Optional[int] = 19
    n_fuel_elements: Optional[int] = None
    core_diameter_m: Optional[float] = None
    core_length_m: Optional[float] = None
    element_flat_to_flat_m: Optional[float] = None
    roughness_m: Optional[float] = None

    # --- Streams (explicit design splits; empty = all flow through fuel) ---
    streams: List[StreamSpec] = field(default_factory=list)
    # If True and streams empty and historic observations exist, driver may
    # auto-infer a cool bypass.  Prediction mode should leave this False.
    allow_auto_bypass: bool = False

    # --- Materials / fuel ---
    fuel_system: str = "graphite_composite"   # or cermet_W_UO2, cermet_Mo_UO2, ...
    k_fuel_W_mK: float = 35.0
    k_fuel_exp: float = 0.0                   # k ~ (T/2000)^n

    # --- Neutronics / kinetics (predictive HEU vs HALEU) ---
    enrichment_wt_pct: Optional[float] = None  # e.g. 93.0 HEU, 19.75 HALEU
    f238: Optional[float] = None               # fission-neutron fraction from U-238
    beta_total: Optional[float] = None
    Lambda_s: Optional[float] = None           # generation time
    alpha_T_per_K: Optional[float] = None      # Doppler-type temp coeff
    radial_peaking: float = 1.0
    power_peaking: float = 1.25
    shape_model: str = "diffusion"
    axial_loading: Optional[List[List[float]]] = None  # [[xi, factor], ...]

    # --- Hydraulic knobs ---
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

    # --- Optional link to historic observation ---
    observation_card_id: Optional[str] = None
    notes: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def from_dict(cls, d: dict) -> "DesignSpec":
        streams = [StreamSpec(**s) if isinstance(s, dict) else s
                   for s in d.get("streams", [])]
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore
        kwargs = {k: v for k, v in d.items() if k in known and k != "streams"}
        kwargs["streams"] = streams
        return cls(**kwargs)

    @classmethod
    def from_json(cls, path: str | Path) -> "DesignSpec":
        with open(path) as fh:
            return cls.from_dict(json.load(fh))


def design_spec_from_card(card, op_index: int = 0) -> DesignSpec:
    """
    Build a DesignSpec from a historic TestCard operating point.
    Enables the shared solve path for historic mode.
    """
    op = card.operating_points[op_index]
    g = card.geometry

    def _v(u, default=None):
        if u is None:
            return default
        v = getattr(u, "value", u)
        return default if v is None else v

    power_W = _v(op.power_MW, 500.0) * 1e6
    mdot = _v(op.mdot_kg_s, power_W / (15000.0 * 2000.0))
    p_in = _v(op.core_inlet_pressure_Pa)
    if p_in is None:
        p_ch = _v(op.chamber_pressure_Pa)
        p_in = p_ch * 1.25 if p_ch is not None else 5.5e6
    Tb_in = _v(op.T_core_inlet_K, 128.0)

    L = g.heated_length_m or g.core_length_m or 0.89
    Dh = g.channel_Dh_m or 0.0025
    n_per = g.n_channels_per_element or 19
    n_ch = int(g.n_channels_total or (g.n_fuel_elements or 1000) * n_per)

    streams = [
        StreamSpec(s.name, s.mdot_kg_s, s.T_in_K, s.T_out_K, getattr(s, "notes", ""))
        for s in (op.streams or [])
    ]

    extras = dict(getattr(card, "extras", {}) or {})
    neut = extras.get("neutronics", {}) or {}

    return DesignSpec(
        name=f"{card.id}-op{op_index}",
        mode_hint="historic",
        power_W=power_W,
        mdot_total_kg_s=mdot,
        T_in_K=Tb_in,
        p_in_Pa=p_in,
        heated_length_m=L,
        channel_Dh_m=Dh,
        n_channels=n_ch,
        n_channels_per_element=g.n_channels_per_element,
        n_fuel_elements=g.n_fuel_elements,
        core_diameter_m=g.core_diameter_m,
        core_length_m=g.core_length_m,
        element_flat_to_flat_m=getattr(g, "element_flat_to_flat_m", None),
        streams=streams,
        allow_auto_bypass=(len(streams) == 0),  # historic may infer
        fuel_system=extras.get("fuel_system", "graphite_composite"),
        enrichment_wt_pct=extras.get("enrichment_wt_pct"),
        f238=neut.get("f238"),
        beta_total=neut.get("beta_total"),
        Lambda_s=neut.get("Lambda_s") or neut.get("Lambda"),
        alpha_T_per_K=neut.get("alpha_T_per_K") or neut.get("alpha_T"),
        radial_peaking=float(extras.get("radial_peaking", 1.0)),
        axial_loading=extras.get("axial_loading"),
        observation_card_id=card.id,
        notes=f"from card {card.id} / {getattr(card, 'name', '')}",
        extras=extras,
    )


# Example predictive HALEU stub (ANL/NSE-20/55-inspired numbers for kinetics only)
def example_haleu_spec(
    power_MW: float = 540.0,
    mdot_kg_s: float = 12.0,
    T_exit_target_K: float = 2700.0,
) -> DesignSpec:
    """
    Minimal HALEU design stub for prediction-mode demos.
    Geometry is illustrative — replace with your actual design.
    Kinetics defaults from ANL/NSE-20/55 (f238, alpha_T style).
    """
    return DesignSpec(
        name="haleu_demo_540MW",
        mode_hint="prediction",
        power_W=power_MW * 1e6,
        mdot_total_kg_s=mdot_kg_s,
        T_in_K=300.0,
        p_in_Pa=6.0e6,
        heated_length_m=0.89,
        channel_Dh_m=0.0025,
        n_channels=12000,
        core_diameter_m=0.55,
        streams=[],
        allow_auto_bypass=False,
        fuel_system="cermet_W_UO2",
        k_fuel_W_mK=50.0,
        enrichment_wt_pct=19.75,
        f238=0.08,
        beta_total=0.00716,
        Lambda_s=5.0e-5,
        alpha_T_per_K=-3.17e-5,
        radial_peaking=1.15,
        notes="Illustrative HALEU design point; not a flight design.",
    )
