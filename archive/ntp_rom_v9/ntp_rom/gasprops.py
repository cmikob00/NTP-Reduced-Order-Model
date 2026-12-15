"""
Equilibrium hydrogen thermodynamics (H2 <-> 2H) for the NTP ROM
================================================================
Replaces the ad-hoc polynomial / tanh dissociation fits with a
thermodynamically self-consistent ideal-gas mixture model:

  * NASA 7-coefficient polynomials (GRI-Mech 3.0 thermo set) for H2 and H
    -> species cp(T), h(T) (including heat of formation), s0(T)
  * Equilibrium constant from the Gibbs energy of the same polynomials
    (Kp = exp(-dG0/RT)), so h, s, cp, composition share ONE data source
  * Analytic equilibrium cp, (dh/dp)_T, d(alpha)/dT, d(alpha)/dp
  * Exact equilibrium sound speed from thermodynamic identities
  * "Frozen" option: composition held at a given alpha (nozzle studies)

Because h, s and rho derive from the same model, energy conservation and
second-law checks in diagnostics.py are meaningful (they test the solver,
not inconsistent property fits).

Assumptions (stated, not hidden):
  - Ideal-gas mixture of H2 and H (Z=1). At NTP conditions (>128 K, <7 MPa)
    the compressibility error is a few percent in density at the cold inlet
    and negligible when hot.
  - Equilibrium composition applies in the core (fast kinetics at >2000 K,
    ms residence times; dissociation is <1 % anyway).
  - H2 is "normal" hydrogen; below 200 K the NASA fit is an extrapolation
    (h error ~0.2 % of total core enthalpy rise).
  - Above 3500 K the high-T polynomial is extrapolated (flagged by
    `in_fit_range`).

alpha = moles of H2 dissociated per mole of original H2
        (mole fraction H = 2a/(1+a)).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import numpy as np

R_UNIV = 8314.462618            # J/(kmol K)
M_H2 = 2.01588                  # kg/kmol
M_H = 1.00794
P0 = 101325.0                   # standard-state pressure of the polynomials [Pa]
T_FIT_LO, T_FIT_HI = 200.0, 3500.0

# NASA-7 coefficients (GRI-Mech 3.0), [low 200-1000 K], [high 1000-3500 K]
_H2 = (
    (2.34433112e+00, 7.98052075e-03, -1.94781510e-05, 2.01572094e-08,
     -7.37611761e-12, -9.17935173e+02, 6.83010238e-01),
    (3.33727920e+00, -4.94024731e-05, 4.99456778e-07, -1.79566394e-10,
     2.00255376e-14, -9.50158922e+02, -3.20502331e+00),
)
_H = (
    (2.50000000e+00, 7.05332819e-13, -1.99591964e-15, 2.30081632e-18,
     -9.27732332e-22, 2.54736599e+04, -4.46682853e-01),
    (2.50000001e+00, -2.30842973e-11, 1.61561948e-14, -4.73515235e-18,
     4.98197357e-22, 2.54736599e+04, -4.46682914e-01),
)


def _coef(sp, T):
    return sp[0] if T < 1000.0 else sp[1]


def _cp_R(sp, T):
    a = _coef(sp, T)
    return a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])))


def _h_RT(sp, T):
    a = _coef(sp, T)
    return (a[0] + T * (a[1] / 2 + T * (a[2] / 3 + T * (a[3] / 4 + T * a[4] / 5)))
            + a[5] / T)


def _s0_R(sp, T):
    a = _coef(sp, T)
    return (a[0] * np.log(T) + T * (a[1] + T * (a[2] / 2 + T * (a[3] / 3 + T * a[4] / 4)))
            + a[6])


def _g_RT(sp, T):
    return _h_RT(sp, T) - _s0_R(sp, T)


def kp_dissociation(T: float) -> float:
    """Kp [atm] of H2 <-> 2H from the species Gibbs energies."""
    dG_RT = 2.0 * _g_RT(_H, T) - _g_RT(_H2, T)
    return float(np.exp(np.clip(-dG_RT, -700.0, 700.0)))


def alpha_equilibrium(T: float, p: float) -> float:
    """Equilibrium degree of dissociation alpha."""
    K = kp_dissociation(T)
    P = p / P0
    return float(np.sqrt(K / (K + 4.0 * P)))


@dataclass
class GasState:
    T: float
    p: float
    alpha: float            # H2 dissociated per mole of original H2
    Rs: float               # mixture gas constant [J/kg/K]
    rho: float
    h: float                # specific enthalpy incl. formation [J/kg]
    s: float                # specific entropy [J/kg/K] (p0 = 1 atm reference)
    cp: float               # equilibrium (or frozen) cp [J/kg/K]
    cp_frozen: float
    h_p: float              # (dh/dp)_T [J/kg/Pa]
    alpha_T: float          # d alpha / dT at const p (0 if frozen)
    alpha_p: float          # d alpha / dp at const T (0 if frozen)
    a_sound: float          # sound speed [m/s]
    gamma_s: float          # isentropic exponent rho a^2 / p
    mw: float               # mean molecular weight [kg/kmol]
    in_fit_range: bool = True


def gas_state(T: float, p: float, alpha_fixed: Optional[float] = None) -> GasState:
    """Full thermodynamic state. alpha_fixed=None -> equilibrium, else frozen."""
    T = float(T)
    p = float(p)
    frozen = alpha_fixed is not None
    a = float(alpha_fixed) if frozen else alpha_equilibrium(T, p)

    hH2 = R_UNIV * T * _h_RT(_H2, T)
    hH = R_UNIV * T * _h_RT(_H, T)
    cpH2 = R_UNIV * _cp_R(_H2, T)
    cpH = R_UNIV * _cp_R(_H, T)
    sH2 = R_UNIV * _s0_R(_H2, T)
    sH = R_UNIV * _s0_R(_H, T)

    n = 1.0 + a                              # moles per mole original H2
    xH2 = (1.0 - a) / n
    xH = 2.0 * a / n
    P = p / P0

    def xlnx(x):
        return 0.0 if x <= 1e-300 else x * np.log(x)

    # entropy per mole of original H2 [J/kmol/K]
    s_mol = ((1.0 - a) * (sH2 - R_UNIV * np.log(max(xH2 * P, 1e-300)))
             + 2.0 * a * (sH - R_UNIV * np.log(max(xH * P, 1e-300))))
    h_mol = (1.0 - a) * hH2 + 2.0 * a * hH
    cp_fr_mol = (1.0 - a) * cpH2 + 2.0 * a * cpH
    dH = 2.0 * hH - hH2                      # reaction enthalpy [J/kmol]

    if frozen or a < 1e-150:
        aT = ap = 0.0
    else:
        K = kp_dissociation(T)
        dadK = (1.0 / (2.0 * a)) * 4.0 * P / (K + 4.0 * P) ** 2
        dKdT = K * dH / (R_UNIV * T * T)
        aT = dadK * dKdT
        ap = -a * (1.0 - a * a) / (2.0 * p)

    cp_mol = cp_fr_mol + dH * aT
    h_p_mol = dH * ap

    Rs = R_UNIV / M_H2 * n
    rho = p / (Rs * T)
    cp = cp_mol / M_H2
    cp_fr = cp_fr_mol / M_H2

    # density derivatives (log form)
    rho_p = rho * (1.0 / p - ap / n)
    rho_T = rho * (-1.0 / T - aT / n)
    # (d rho/dp)_s = rho_p - T rho_T^2 /(rho^2 cp)
    drho_dp_s = rho_p - T * rho_T ** 2 / (rho ** 2 * cp)
    a2 = 1.0 / drho_dp_s
    return GasState(
        T=T, p=p, alpha=a, Rs=Rs, rho=rho, h=h_mol / M_H2, s=s_mol / M_H2,
        cp=cp, cp_frozen=cp_fr, h_p=h_p_mol / M_H2, alpha_T=aT, alpha_p=ap,
        a_sound=float(np.sqrt(a2)), gamma_s=float(rho * a2 / p),
        mw=M_H2 / n, in_fit_range=(T_FIT_LO * 0.5 <= T <= T_FIT_HI * 1.2),
    )


def T_from_entropy(s_target: float, p: float, alpha_fixed: Optional[float] = None,
                   T_lo: float = 20.0, T_hi: float = 8000.0) -> float:
    """Temperature on the isobar p with specific entropy s_target."""
    from scipy.optimize import brentq
    f = lambda T: gas_state(T, p, alpha_fixed).s - s_target
    return float(brentq(f, T_lo, T_hi, xtol=1e-6, rtol=1e-12))


def T_from_enthalpy(h_target: float, p: float, alpha_fixed: Optional[float] = None,
                    T_lo: float = 20.0, T_hi: float = 8000.0) -> float:
    from scipy.optimize import brentq
    f = lambda T: gas_state(T, p, alpha_fixed).h - h_target
    return float(brentq(f, T_lo, T_hi, xtol=1e-6, rtol=1e-12))


def stagnation_state(T: float, p: float, u: float,
                     alpha_fixed: Optional[float] = None) -> GasState:
    """
    Isentropic stagnation state of a flow with static (T, p) and speed u.
    Conserves h0 = h + u^2/2 and entropy.
    """
    from scipy.optimize import brentq
    st = gas_state(T, p, alpha_fixed)
    if u <= 1e-9:
        return st
    h0 = st.h + 0.5 * u * u

    def resid(p0):
        T0 = T_from_entropy(st.s, p0, alpha_fixed, T_lo=T * 0.9, T_hi=T * 1.5)
        return gas_state(T0, p0, alpha_fixed).h - h0

    M2 = u * u / st.a_sound ** 2
    p_hi = p * (1.0 + 0.5 * st.gamma_s * M2) ** (st.gamma_s / max(st.gamma_s - 1, 0.05)) * 1.5
    p0 = brentq(resid, p, p_hi, xtol=1.0, rtol=1e-12)
    T0 = T_from_entropy(st.s, p0, alpha_fixed, T_lo=T * 0.9, T_hi=T * 1.5)
    return gas_state(T0, p0, alpha_fixed)

