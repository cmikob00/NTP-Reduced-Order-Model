"""
Materials and core homogenization  (new in v10)
==============================================
Turns geometry + fuel system + enrichment into region volume fractions and
number densities for the neutronics, and into heat capacities for kinetics /
stability.  The volume fractions come from GEOMETRY (element count, flat-to-flat,
channel count and diameter, core radius); nothing is fitted.

Regions inside the fueled core (fractions of core volume):
    fuel     fuel-bearing solid (matrix + fuel particles / UO2)
    coat     channel-wall coating (NbC/ZrC) -- thickness t_coat
    coolant  hydrogen in the fuel channels (density from the thermal solution)
    moder    separate moderator elements (ZrH, graphite, ...) if any
    support  non-fuel structure (Rover support / filler elements, tie tubes)
    void     remaining open area (gaps, unfueled periphery)

Provenance tags as in nuclear_data.py.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np

from .nuclear_data import N_A, NUCLIDES

# ---------------------------------------------------------------------------
# Pure materials: formula (atoms per formula unit) and density [g/cc]
# ---------------------------------------------------------------------------
MATERIALS = {
    #  name           formula                        rho    cp_model     k [W/m/K] notes
    "graphite":    (dict(C=1.0),                     1.80, "graphite",   35.0, "fuel-matrix graphite (composite ~1.8-1.9) [ASSUMED]"),
    "graphite_ref": (dict(C=1.0),                    1.70, "graphite",   80.0, "reflector / support graphite [ASSUMED]"),
    "ZrC":         (dict(Zr=1.0, C=1.0),             6.73, "ZrC",        25.0, "[LITERATURE]"),
    "NbC":         (dict(Nb=1.0, C=1.0),             7.82, "ZrC",        14.0, "[LITERATURE]"),
    "W":           (dict(W=1.0),                    19.30, "W",          110.0, "[LITERATURE]"),
    "UO2":         (dict(U=1.0, O=2.0),             10.96, "UO2",        3.0,  "[LITERATURE]"),
    "ZrH1.85":     (dict(Zr=1.0, H=1.85),            5.60, "ZrH",        18.0, "[LITERATURE-APPROX]"),
    "Be":          (dict(Be=1.0),                    1.85, "Be",         100.0, "[LITERATURE]"),
    "H2O":         (dict(H=2.0, O=1.0),              1.00, "H2O",        0.6,  "NF-1 moderator"),
}


def cp_J_kgK(model: str, T: float) -> float:
    """Specific heat [J/kg/K]  [APPROX fits; adequate for lumped time constants]."""
    T = max(float(T), 50.0)
    if model == "graphite":
        return 2050.0 * (1.0 - np.exp(-T / 600.0))
    if model == "ZrC":
        return 480.0 + 0.05 * min(T, 3000.0)
    if model == "W":
        return 130.0 + 0.012 * min(T, 3000.0)
    if model == "UO2":
        return 300.0 + 0.03 * min(T, 3000.0)
    if model == "ZrH":
        return 420.0 + 0.25 * min(T, 900.0)
    if model == "Be":
        return 1820.0 + 0.6 * min(T, 1200.0)
    if model == "H2O":
        return 4180.0
    return 1000.0


def number_densities(material: str, rho_scale: float = 1.0) -> Dict[str, float]:
    """Atoms/(b cm) of each element for a pure material at its density."""
    formula, rho, *_ = MATERIALS[material]
    M = sum(n * _elem_A(el) for el, n in formula.items())
    mol_per_cc = rho * rho_scale / M
    return {el: n * mol_per_cc * N_A * 1e-24 for el, n in formula.items()}


def _elem_A(el: str) -> float:
    if el == "U":
        return 238.0
    return NUCLIDES[el].A


def uranium_split(N_U: float, enrichment_wt_pct: float) -> Dict[str, float]:
    """Split a uranium atom density into U-235 / U-238 by weight enrichment."""
    w = enrichment_wt_pct / 100.0
    a5 = (w / 235.044) / (w / 235.044 + (1 - w) / 238.051)
    return {"U235": N_U * a5, "U238": N_U * (1 - a5)}


def _add(acc: Dict[str, float], d: Dict[str, float], f: float = 1.0):
    for k, v in d.items():
        acc[k] = acc.get(k, 0.0) + f * v


# ---------------------------------------------------------------------------
# Fuel systems
# ---------------------------------------------------------------------------
@dataclass
class FuelSystem:
    """Fuel-bearing solid: matrix + uranium."""
    kind: str = "graphite_composite"   # graphite_composite | cercer_ZrC_UO2 | cermet_W_UO2 | carbide_ZrNbC
    enrichment_wt_pct: float = 93.0
    U_density_g_cc: Optional[float] = None   # g U per cc of fuel-bearing solid
    UO2_vol_frac: Optional[float] = None     # for cercer / cermet
    coat_material: str = "NbC"
    coat_thickness_m: float = 75e-6          # Rover NbC channel coating ~50-100 um [ASSUMED]

    def composition(self) -> Dict[str, float]:
        """Number densities of the fuel-bearing solid [atoms/(b cm)]."""
        comp: Dict[str, float] = {}
        if self.kind == "graphite_composite":
            rhoU = 0.40 if self.U_density_g_cc is None else self.U_density_g_cc
            _add(comp, number_densities("graphite"))
            N_U = rhoU / 238.0 * N_A * 1e-24
            # UC2 carbon is part of the matrix carbon budget (density held) [ASSUMED]
        elif self.kind in ("cercer_ZrC_UO2", "cermet_W_UO2", "carbide_ZrNbC"):
            matrix = {"cercer_ZrC_UO2": "ZrC", "cermet_W_UO2": "W",
                      "carbide_ZrNbC": "ZrC"}[self.kind]
            v = self.UO2_vol_frac
            if v is None:
                v = {"cercer_ZrC_UO2": 0.35, "cermet_W_UO2": 0.60,
                     "carbide_ZrNbC": 0.10}[self.kind]          # [ASSUMED] defaults
            _add(comp, number_densities(matrix), 1.0 - v)
            uo2 = number_densities("UO2")
            N_U = uo2["U"] * v
            comp["O"] = comp.get("O", 0.0) + uo2["O"] * v
            if self.U_density_g_cc is not None:                 # explicit loading wins
                N_U = self.U_density_g_cc / 238.0 * N_A * 1e-24
        else:
            raise ValueError(f"unknown fuel system {self.kind}")
        _add(comp, uranium_split(N_U, self.enrichment_wt_pct))
        return comp

    def rho_cp(self, T: float) -> float:
        """Volumetric heat capacity of the fuel-bearing solid [J/m^3/K]."""
        if self.kind == "graphite_composite":
            rhoU = 0.40 if self.U_density_g_cc is None else self.U_density_g_cc
            return (MATERIALS["graphite"][1] * cp_J_kgK("graphite", T)
                    + rhoU * 1.1 * cp_J_kgK("UO2", T)) * 1e3
        matrix = {"cercer_ZrC_UO2": "ZrC", "cermet_W_UO2": "W", "carbide_ZrNbC": "ZrC"}[self.kind]
        v = self.UO2_vol_frac or {"cercer_ZrC_UO2": 0.35, "cermet_W_UO2": 0.60,
                                  "carbide_ZrNbC": 0.10}[self.kind]
        rm, cm = MATERIALS[matrix][1], MATERIALS[matrix][2]
        return ((1 - v) * rm * cp_J_kgK(cm, T) + v * 10.96 * cp_J_kgK("UO2", T)) * 1e3

    def k_default(self) -> float:
        return {"graphite_composite": 35.0, "cercer_ZrC_UO2": 15.0,
                "cermet_W_UO2": 50.0, "carbide_ZrNbC": 20.0}[self.kind]


def fuel_system_from_text(fuel_form: str, moderator: str = "") -> str:
    t = (fuel_form or "").lower()
    if "cermet" in t or "w-uo2" in t:
        return "cermet_W_UO2"
    if "ternary" in t or "ribbon" in t:
        return "carbide_ZrNbC"
    if "cercer" in t or ("zrc" in t and "uo2" in t):
        return "cercer_ZrC_UO2"
    return "graphite_composite"


# ---------------------------------------------------------------------------
# Core homogenization
# ---------------------------------------------------------------------------
@dataclass
class CoreLayout:
    core_radius_m: float
    length_m: float
    n_channels: int
    Dh_m: float
    fuel: FuelSystem
    n_fuel_elements: Optional[int] = None
    flat_to_flat_m: Optional[float] = None
    fe_area_fraction_default: float = 0.80   # fuel-element share of core area when no element count [ASSUMED, Rover mean of NRX-A2/A3, Phoebus-1A/1B]
    moderator_material: Optional[str] = None # e.g. "ZrH1.85" (separate moderator elements)
    moderator_vol_frac: float = 0.0          # of core volume
    support_material: str = "graphite_ref"
    support_solid_frac: float = 0.80         # solid share of the support/filler area [ASSUMED]
    reflector_material: str = "Be"
    reflector_thickness_m: float = 0.20      # [ASSUMED] Rover/NERVA ~ 15-20 cm Be
    T_moderator_K: float = 600.0             # separate moderator / support temperature [ASSUMED]
    # derived
    frac: Dict[str, float] = field(default_factory=dict)
    provenance: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        A_core = np.pi * self.core_radius_m ** 2
        A_ch = self.n_channels * np.pi * (0.5 * self.Dh_m) ** 2
        A_coat = self.n_channels * np.pi * self.Dh_m * self.fuel.coat_thickness_m
        if self.n_fuel_elements and self.flat_to_flat_m:
            A_FE = self.n_fuel_elements * 0.5 * np.sqrt(3.0) * self.flat_to_flat_m ** 2
            src = "element count x hex area (card)"
        else:
            A_FE = self.fe_area_fraction_default * (1.0 - self.moderator_vol_frac) * A_core
            src = f"ASSUMED fuel-element area fraction {self.fe_area_fraction_default}"
        A_FE = min(A_FE, A_core * (1.0 - self.moderator_vol_frac))
        f_FE = A_FE / A_core
        f_cool = A_ch / A_core
        f_coat = A_coat / A_core
        f_fuel = max(f_FE - f_cool - f_coat, 1e-3)
        f_rest = max(1.0 - f_FE - self.moderator_vol_frac, 0.0)
        self.frac = dict(fuel=f_fuel, coat=f_coat, coolant=f_cool,
                         moder=self.moderator_vol_frac,
                         support=f_rest * self.support_solid_frac,
                         void=f_rest * (1.0 - self.support_solid_frac))
        self.provenance["fuel_element_area"] = src

    @property
    def volume_m3(self) -> float:
        return np.pi * self.core_radius_m ** 2 * self.length_m

    def solid_compositions(self) -> Dict[str, Dict[str, float]]:
        out = {"fuel": self.fuel.composition(),
               "coat": number_densities(self.fuel.coat_material),
               "support": number_densities(self.support_material)}
        if self.moderator_material and self.moderator_vol_frac > 0:
            out["moder"] = number_densities(self.moderator_material)
        return out

    def homogenized(self, rho_H2_kg_m3: float, T_fuel: float, T_gas: float,
                    T_mod: Optional[float] = None) -> Dict:
        """
        Homogenized composition at one axial state plus the temperatures the
        cross-section builder needs.  Returns dict(comp, resonance_comp, T_fuel, T_mod_eff).
        """
        sc = self.solid_compositions()
        comp: Dict[str, float] = {}
        for reg in ("fuel", "coat", "support", "moder"):
            if reg in sc and self.frac.get(reg, 0.0) > 0.0:
                _add(comp, sc[reg], self.frac[reg])
        N_H_gas = rho_H2_kg_m3 * 1e-3 / 1.008 * N_A * 1e-24        # atoms/(b cm)
        comp["H"] = comp.get("H", 0.0) + N_H_gas * self.frac["coolant"]
        # resonance absorbers see the fuel element (solid + coolant + coat), homogeneous within it
        rc: Dict[str, float] = {}
        fe = self.frac["fuel"] + self.frac["coat"] + self.frac["coolant"]
        _add(rc, sc["fuel"], self.frac["fuel"] / fe)
        _add(rc, sc["coat"], self.frac["coat"] / fe)
        rc["H"] = rc.get("H", 0.0) + N_H_gas * self.frac["coolant"] / fe
        # moderating-medium temperature: xi*Sigma_s-weighted over the regions
        T_mod = self.T_moderator_K if T_mod is None else T_mod
        w = {}
        for reg, T in (("fuel", T_fuel), ("coat", T_fuel), ("support", T_mod), ("moder", T_mod)):
            if reg in sc and self.frac.get(reg, 0.0) > 0:
                w[reg] = (self.frac[reg] * _xi_ss(sc[reg]), T)
        w["coolant"] = (self.frac["coolant"] * N_H_gas * NUCLIDES["H"].sig_s_th, T_gas)
        tot = sum(v[0] for v in w.values())
        T_eff = sum(v[0] * v[1] for v in w.values()) / max(tot, 1e-30)
        return dict(comp=comp, resonance_comp=rc, T_fuel=T_fuel, T_mod_eff=T_eff)

    def reflector_composition(self) -> Dict[str, float]:
        return number_densities(self.reflector_material)

    def heat_capacity(self, T_fuel: float, T_mod: Optional[float] = None) -> Dict[str, float]:
        """Volumetric heat capacities per CORE volume [J/m^3/K] by node."""
        T_mod = self.T_moderator_K if T_mod is None else T_mod
        C_f = self.frac["fuel"] * self.fuel.rho_cp(T_fuel)
        C_m = 0.0
        if self.moderator_material and self.moderator_vol_frac > 0:
            _, rho, cpm, *_ = MATERIALS[self.moderator_material]
            C_m = self.frac["moder"] * rho * 1e3 * cp_J_kgK(cpm, T_mod)
        _, rho_s, cps, *_ = MATERIALS[self.support_material]
        C_s = self.frac["support"] * rho_s * 1e3 * cp_J_kgK(cps, T_mod)
        return dict(fuel=C_f, moderator=C_m, support=C_s)


def _xi_ss(comp: Dict[str, float]) -> float:
    from .nuclear_data import xi_of_A
    return sum(N * xi_of_A(NUCLIDES[k].A) * NUCLIDES[k].sig_s_th for k, N in comp.items())
