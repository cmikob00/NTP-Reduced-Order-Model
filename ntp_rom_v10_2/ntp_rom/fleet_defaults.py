"""
Fleet defaults for historic cards  (new in v10)
==============================================
The Finseth cards hold the reported data (v10.1 corrected transcription errors
against Table C-1, see tools/update_cards_v10_1.py).  Inputs the cards do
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
    # v10.2 radial fuel-loading zoning.  Every Rover graphite core from KIWI-B4A on varied the
    # uranium loading radially to flatten the radial power (Finseth 1991 pp. 43, 49-50, 61, 99;
    # LANL 2021).  Reported counts: KIWI-B4A 5, KIWI-B4E 10, NRX-A6 14 zones, KIWI-B4D 18,
    # Phoebus-1A 27.  Where a card's count is not reported the median (14) is used [ASSUMED].
    "radial_zones": 14,
    # hottest channel / element-average power inside a 19-hole hex graphite element:
    # 9-10 % from the explicit-unit-cell MCNP model of NP-TIM-92 (FY1992 NASA/DOE study)
    # [LITERATURE]; the ROM's homogenised diffusion model cannot resolve it.
    "element_channel_peaking": 1.095,
}

PROVENANCE = {k: "ASSUMED (fleet default)" for k in ROVER_DEFAULTS}

# Card-specific overrides (each value: (value, provenance))
CARD_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "kiwi-b4d": {
        "radial_zones": (18, "reported: 12 oxide + 6 beaded-particle loadings (Finseth p. 49)"),
    },
    "nrx-a6": {
        "radial_zones": (14, "reported: fourteen loading zones, eleven loadings, 23.9-132.4 g/element "
                         "(Finseth p. 99)"),
    },
    "phoebus-1a": {
        "radial_zones": (27, "reported: twenty-seven UC2 loadings (Finseth p. 61)"),
    },
    "pewee-1": {
        "U_mass_kg": (36.4, "reported (Finseth notes: critical mass 36.4 kg U)"),
        "moderator_material": ("ZrH1.85", "reported: ZrH sleeves around tie rods"),
        "moderator_vol_frac": (0.10, "ASSUMED share of core volume"),
        "moderator_cooling": ("parallel", "reported: tie-rod stream discharges into chamber"),
    },
    "phoebus-2a": {
        "bypass_area_ratio": (0.005, "v10.2: historic-mode value = median of its leakage-only "
                              "calibration prior (v10.1 left the single-pass 0.05 here)"),
        "moderator_cooling": ("two_pass", "reported: regenerative two-pass tie-tube cooling (Finseth)"),
        "support_cooling": ("two_pass", "reported: tie-tube (support) heat returned upstream, "
                            "not discharged to the chamber"),
        "bypass_population": ("regenerative", "v10.1: only periphery leakage reaches the chamber, so "
                              "its bypass is not a member of the single-pass population; "
                              "prior ln a ~ N(ln 0.005, 1.0) [ASSUMED]"),
    },
    "kiwi-b4e": {
        "n_fuel_elements": (1542, "ASSUMED equal to KIWI-B4D"),
        "coat_thickness_m": (50.8e-6, "reported: NbC 0.00508 cm (0.002 in) (Finseth p. 50)"),
        "radial_zones": (10, "reported: ten loadings flattening 'in a rough way' (Finseth p. 50)"),
        "zoning_step_ratio": (1.12, "reported: adjacent loadings ~12 % apart (Finseth p. 50)"),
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
        "radial_zones": (0, "not a Rover core; no loading zoning reported -> uniform"),
        "element_channel_peaking": (1.0, "the NERVA 19-hole element value does not apply "
                                    "(twisted-ribbon fuel); not computed"),
    },
    "nf-1": {
        "radial_zones": (0, "Nuclear Furnace cells: no loading zoning reported -> uniform"),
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
