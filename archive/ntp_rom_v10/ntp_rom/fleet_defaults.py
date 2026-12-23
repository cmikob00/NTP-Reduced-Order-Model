"""
Fleet defaults for historic cards  (new in v10)
==============================================
The Finseth cards are treated as truth and are NOT edited.  Inputs the cards do
not carry (fuel loading, reflector, support composition, missing diameters,
inlet pressure when unreported) are filled here, each with a provenance tag.

RULE: nothing in this file may be computed from an OBSERVABLE used in the
calibration likelihood (T_exit, T_chamber, chamber pressure, Isp).
"""
from __future__ import annotations
from typing import Any, Dict

# Applied to every Rover/NERVA graphite card unless overridden below.
ROVER_DEFAULTS: Dict[str, Any] = {
    "fuel_system": "graphite_composite",
    "U_density_g_cc": 0.40,          # [ASSUMED] within the 0.3-0.65 g/cm3 tested range (Lyon 1973, via Youinou INL 2025)
    "coat_material": "NbC",
    "coat_thickness_m": 75e-6,       # [ASSUMED] Rover NbC channel coating ~50-100 um
    "reflector_material": "Be",
    "reflector_thickness_m": 0.20,   # [ASSUMED] Rover/NERVA Be reflector ~15-20 cm
    "support_material": "graphite_ref",
    "support_solid_frac": 0.80,      # [ASSUMED]
    "fe_area_fraction": 0.80,        # [ASSUMED] mean of NRX-A2/A3, Phoebus-1A/1B (element count x hex area / core area)
    "T_moderator_K": 600.0,          # [ASSUMED] support-element temperature
    "moderator_cooling": "parallel",
    "support_cooling": "with_bypass",   # v10.1: support heat goes to the hydraulic bypass path
    "bypass_population": "single_pass",
    "bypass_area_ratio": 0.05,       # [ASSUMED] nominal; calibrated per card (latent)
    "p_in_nominal_Pa": 5.0e6,        # [ASSUMED] fleet nominal core-inlet pressure when unreported; latent in calibration
    "k_fuel_W_mK": 35.0,             # v9 default
}

PROVENANCE = {k: "ASSUMED (fleet default)" for k in ROVER_DEFAULTS}

# Card-specific overrides (each value: (value, provenance))
CARD_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "pewee-1": {
        "U_mass_kg": (36.4, "reported (Finseth notes: critical mass 36.4 kg U)"),
        "moderator_material": ("ZrH1.85", "reported: ZrH sleeves around tie rods"),
        "moderator_vol_frac": (0.10, "ASSUMED share of core volume"),
        "moderator_cooling": ("parallel", "reported: tie-rod stream discharges into chamber"),
    },
    "phoebus-2a": {
        "moderator_cooling": ("two_pass", "reported: regenerative two-pass tie-tube cooling (Finseth)"),
        "support_cooling": ("two_pass", "reported: tie-tube (support) heat returned upstream, "
                            "not discharged to the chamber"),
        "bypass_population": ("regenerative", "v10.1: only periphery leakage reaches the chamber, so "
                              "its bypass is not a member of the single-pass population; "
                              "prior ln a ~ N(ln 0.005, 1.0) [ASSUMED]"),
    },
    "kiwi-b4e": {
        "n_fuel_elements": (1542, "ASSUMED equal to KIWI-B4D"),
    },
    "xe-prime": {
        "n_fuel_elements": (1584, "ASSUMED equal to NRX-A5 (card: 'NRX-A5 type')"),
    },
    "rd-0410": {
        "fuel_system": ("carbide_ZrNbC", "reported: ternary carbide twisted ribbon"),
        "U_density_g_cc": (1.3, "ASSUMED"),
        "coat_thickness_m": (0.0, "no coating (carbide)"),
        "moderator_material": ("ZrH1.85", "reported: ZrH moderator"),
        "moderator_vol_frac": (0.40, "ASSUMED"),
        "moderator_cooling": ("two_pass", "reported: propellant-cooled moderator"),
        "fe_area_fraction": (0.45, "ASSUMED"),
        "T_moderator_K": (600.0, "ASSUMED"),
    },
    "nf-1": {
        "moderator_material": ("H2O", "reported: water moderator between cells"),
        "moderator_vol_frac": (0.30, "ASSUMED"),
        "moderator_cooling": ("two_pass", "water loop removes moderator heat outside the H2 flow; "
                              "equivalent to upstream removal when T_in is given"),
        "T_moderator_K": (350.0, "ASSUMED"),
        "U_density_g_cc": (0.60, "ASSUMED"),
    },
}


def defaults_for(card_id: str) -> Dict[str, Any]:
    """Merged defaults + overrides for one card, and a provenance dict."""
    d = dict(ROVER_DEFAULTS)
    prov = dict(PROVENANCE)
    for k, (v, src) in CARD_OVERRIDES.get(card_id, {}).items():
        d[k] = v
        prov[k] = src
    return {"values": d, "provenance": prov}
