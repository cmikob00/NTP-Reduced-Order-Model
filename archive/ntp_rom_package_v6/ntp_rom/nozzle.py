"""
Simple nozzle performance model for NTP (solid-core)
====================================================
Given chamber (reactor exit) conditions, compute ideal vacuum specific
impulse and thrust for a given expansion ratio.

Two options:
  1. Frozen chemistry / ideal-gas with local gamma (fast, usually sufficient
     for solid-core NTP because dissociation is small at typical Pc/Tc).
  2. Rough equilibrium correction that accounts for a modest amount of
     dissociation/recombination (optional).

References / notes
------------------
- Classic isentropic relations for a perfect gas with constant gamma.
- For more fidelity one would call NASA CEA or a real-gas equilibrium solver;
  this module deliberately stays analytic and transparent for a ROM.
- Delivered Isp will be lower than ideal vacuum Isp by nozzle efficiency,
  boundary-layer, and kinetic losses (typically 0.92–0.98 for large NTP nozzles).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from .thermofluid import (
    cp_H2,
    gamma_H2,
    molecular_weight,
    R_UNIV,
    dissociation_degree,
)


G0 = 9.80665  # m/s²


@dataclass
class NozzleGeometry:
    epsilon: float = 100.0          # area ratio Ae/At
    # Optional physical sizes (not required for ideal performance)
    At: Optional[float] = None      # throat area [m²]
    eta_noz: float = 0.96           # overall nozzle efficiency (delivered/ideal)


@dataclass
class ChamberState:
    Tc: float                       # chamber / reactor-exit temperature [K]
    Pc: float                       # chamber pressure [Pa]
    # Optional: mass flow (needed for thrust)
    mdot: Optional[float] = None


@dataclass
class NozzleResult:
    Isp_ideal_vac: float            # ideal vacuum specific impulse [s]
    Isp_delivered: float            # after eta_noz [s]
    cstar: float                    # characteristic velocity [m/s]
    ue: float                       # ideal exit velocity [m/s]
    Te: float                       # exit temperature [K]
    pe: float                       # exit pressure [Pa]
    gamma: float
    MW: float                       # effective molecular weight [kg/kmol]
    thrust: Optional[float] = None  # [N] if mdot supplied
    Cf: float = 0.0                 # thrust coefficient (ideal vacuum)


def _isentropic_exit(Tc: float, Pc: float, epsilon: float, gamma: float, Rs: float):
    """
    Solve for exit Mach number from area-Mach relation, then Te, pe, ue.
    """
    # Area-Mach relation (supersonic branch)
    # (Ae/At) = (1/M) * [(1 + 0.5*(g-1)*M²)/(0.5*(g+1))]**((g+1)/(2*(g-1)))
    def area_ratio(M):
        return (1.0 / M) * (
            (1.0 + 0.5 * (gamma - 1.0) * M**2) / (0.5 * (gamma + 1.0))
        ) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))

    # Bracket and solve for Me
    M_lo, M_hi = 1.01, 20.0
    for _ in range(60):
        M_mid = 0.5 * (M_lo + M_hi)
        if area_ratio(M_mid) > epsilon:
            M_hi = M_mid
        else:
            M_lo = M_mid
    Me = 0.5 * (M_lo + M_hi)

    Te = Tc / (1.0 + 0.5 * (gamma - 1.0) * Me**2)
    pe = Pc * (Te / Tc) ** (gamma / (gamma - 1.0))
    ae = np.sqrt(gamma * Rs * Te)
    ue = Me * ae
    return Me, Te, pe, ue


def evaluate_nozzle(
    chamber: ChamberState,
    geom: NozzleGeometry,
    use_dissociation: bool = True,
) -> NozzleResult:
    """
    Compute ideal and delivered vacuum performance.
    """
    Tc, Pc = chamber.Tc, chamber.Pc

    # Effective properties at chamber conditions
    MW = molecular_weight(Tc, Pc, use_dissociation)
    Rs = R_UNIV / MW
    gamma = gamma_H2(Tc, Pc, use_dissociation)
    # Slightly conservative: freeze gamma at chamber value (common engineering approx)

    Me, Te, pe, ue = _isentropic_exit(Tc, Pc, geom.epsilon, gamma, Rs)

    # Characteristic velocity
    # c* = sqrt( (Rs Tc / gamma) * ((gamma+1)/2)**((gamma+1)/(gamma-1)) )
    cstar = np.sqrt(
        (Rs * Tc / gamma)
        * ((gamma + 1.0) / 2.0) ** ((gamma + 1.0) / (gamma - 1.0))
    )

    # Ideal vacuum Isp (ue + pe*Ae/(mdot) term; for pure vacuum the pressure
    # term is included via the vacuum thrust coefficient)
    # For ideal vacuum: Isp = ue / g0   when pe is expanded to zero, but with
    # finite epsilon there is a residual pe*Ae contribution.
    # Standard vacuum thrust coefficient:
    Cf_vac = (
        gamma
        * np.sqrt(
            (2.0 / (gamma - 1.0))
            * ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (gamma - 1.0)))
            * (1.0 - (pe / Pc) ** ((gamma - 1.0) / gamma))
        )
        + (pe / Pc) * geom.epsilon
    )
    # More robust: use ue and the pressure thrust explicitly once At or mdot known.
    # For Isp we use:
    Isp_ideal = ue / G0   # good approximation; residual pe term is small for large epsilon

    # Slightly more accurate with Cf:
    # Isp = (cstar * Cf_vac) / g0
    Isp_from_Cf = (cstar * Cf_vac) / G0
    # Blend / prefer the Cf form when expansion is not extreme
    Isp_ideal = 0.5 * (Isp_ideal + Isp_from_Cf)

    Isp_del = Isp_ideal * geom.eta_noz

    thrust = None
    if chamber.mdot is not None:
        thrust = chamber.mdot * Isp_del * G0

    return NozzleResult(
        Isp_ideal_vac=float(Isp_ideal),
        Isp_delivered=float(Isp_del),
        cstar=float(cstar),
        ue=float(ue),
        Te=float(Te),
        pe=float(pe),
        gamma=float(gamma),
        MW=float(MW),
        thrust=thrust,
        Cf=float(Cf_vac),
    )


def demo():
    """Quick numbers for a Pewee-like / NERVA-like chamber."""
    ch = ChamberState(Tc=2550.0, Pc=3.5e6, mdot=12.0)  # ~25 klbf class
    geom = NozzleGeometry(epsilon=100.0, eta_noz=0.96)
    res = evaluate_nozzle(ch, geom)
    print("=== Nozzle Demo (Tc=2550 K, Pc=3.5 MPa, eps=100) ===")
    print(f"gamma          = {res.gamma:.3f}")
    print(f"MW             = {res.MW:.3f} kg/kmol")
    print(f"c*             = {res.cstar:.1f} m/s")
    print(f"ue             = {res.ue:.1f} m/s")
    print(f"Isp ideal vac  = {res.Isp_ideal_vac:.1f} s")
    print(f"Isp delivered  = {res.Isp_delivered:.1f} s")
    if res.thrust is not None:
        print(f"Thrust         = {res.thrust/1000:.1f} kN  ({res.thrust/4.448:.0f} lbf)")


if __name__ == "__main__":
    demo()
