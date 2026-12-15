"""
Equilibrium hydrogen thermodynamics (H2 <-> 2H) for the NTP ROM  (v6)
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

v6 changes (physics unchanged, algorithms faster)
  * scalar path uses `math` (no numpy-scalar overhead): ~4x faster gas_state
  * T_from_enthalpy / T_from_entropy: safeguarded Newton with the analytic cp
    (dh/dT = cp, ds/dT|p = cp/T) instead of nested Brent searches
  * stagnation_state: Newton on p0 along the isentrope (dh/dp|s = 1/rho)
  * gas_arrays(): vectorised equilibrium/frozen state for profile post-processing

alpha = moles of H2 dissociated per mole of original H2
        (mole fraction H = 2a/(1+a)).
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import math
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


def _sel(sp, T):
    return sp[0] if T < 1000.0 else sp[1]


def _poly(sp, T):
    """(cp/R, h/RT, s0/R) of one species in a single pass."""
    a = _sel(sp, T)
    cp = a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])))
    h = a[0] + T * (a[1] / 2 + T * (a[2] / 3 + T * (a[3] / 4 + T * a[4] / 5))) + a[5] / T
    s = a[0] * math.log(T) + T * (a[1] + T * (a[2] / 2 + T * (a[3] / 3 + T * a[4] / 4))) + a[6]
    return cp, h, s


def kp_dissociation(T: float) -> float:
    """Kp [atm] of H2 <-> 2H from the species Gibbs energies."""
    _, h2, s2 = _poly(_H2, T)
    _, h1, s1 = _poly(_H, T)
    dG_RT = 2.0 * (h1 - s1) - (h2 - s2)
    return math.exp(min(max(-dG_RT, -700.0), 700.0))


def alpha_equilibrium(T: float, p: float) -> float:
    """Equilibrium degree of dissociation alpha."""
    K = kp_dissociation(T)
    return math.sqrt(K / (K + 4.0 * p / P0))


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
    cpH2, hH2_, sH2_ = _poly(_H2, T)
    cpH, hH_, sH_ = _poly(_H, T)
    P = p / P0
    if frozen:
        a = float(alpha_fixed)
    else:
        dG_RT = 2.0 * (hH_ - sH_) - (hH2_ - sH2_)
        K = math.exp(min(max(-dG_RT, -700.0), 700.0))
        a = math.sqrt(K / (K + 4.0 * P))

    RT = R_UNIV * T
    hH2, hH = RT * hH2_, RT * hH_
    n = 1.0 + a
    xH2 = (1.0 - a) / n
    xH = 2.0 * a / n
    s_mol = ((1.0 - a) * (R_UNIV * (sH2_ - math.log(max(xH2 * P, 1e-300))))
             + 2.0 * a * (R_UNIV * (sH_ - math.log(max(xH * P, 1e-300)))))
    h_mol = (1.0 - a) * hH2 + 2.0 * a * hH
    cp_fr_mol = R_UNIV * ((1.0 - a) * cpH2 + 2.0 * a * cpH)
    dH = 2.0 * hH - hH2                      # reaction enthalpy [J/kmol]

    if frozen or a < 1e-150:
        aT = ap = 0.0
    else:
        dadK = (1.0 / (2.0 * a)) * 4.0 * P / (K + 4.0 * P) ** 2
        aT = dadK * K * dH / (RT * T)
        ap = -a * (1.0 - a * a) / (2.0 * p)

    cp_mol = cp_fr_mol + dH * aT
    Rs = R_UNIV / M_H2 * n
    rho = p / (Rs * T)
    cp = cp_mol / M_H2
    rho_p = rho * (1.0 / p - ap / n)
    rho_T = rho * (-1.0 / T - aT / n)
    drho_dp_s = rho_p - T * rho_T ** 2 / (rho ** 2 * cp)
    a2 = 1.0 / drho_dp_s
    return GasState(
        T=T, p=p, alpha=a, Rs=Rs, rho=rho, h=h_mol / M_H2, s=s_mol / M_H2,
        cp=cp, cp_frozen=cp_fr_mol / M_H2, h_p=dH * ap / M_H2, alpha_T=aT, alpha_p=ap,
        a_sound=math.sqrt(a2), gamma_s=rho * a2 / p, mw=M_H2 / n,
        in_fit_range=(T_FIT_LO * 0.5 <= T <= T_FIT_HI * 1.2),
    )


# ---------------------------------------------------------------------------
# Vectorised state (profiles).  Same equations as gas_state.
# ---------------------------------------------------------------------------
@dataclass
class GasArrays:
    T: np.ndarray
    p: np.ndarray
    alpha: np.ndarray
    rho: np.ndarray
    h: np.ndarray
    s: np.ndarray
    cp: np.ndarray
    cp_frozen: np.ndarray
    a_sound: np.ndarray
    mw: np.ndarray


def _poly_v(sp, T):
    lo, hi = sp
    sel = lambda i: np.where(T < 1000.0, lo[i], hi[i])
    a = [sel(i) for i in range(7)]
    cp = a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])))
    h = a[0] + T * (a[1] / 2 + T * (a[2] / 3 + T * (a[3] / 4 + T * a[4] / 5))) + a[5] / T
    s = a[0] * np.log(T) + T * (a[1] + T * (a[2] / 2 + T * (a[3] / 3 + T * a[4] / 4))) + a[6]
    return cp, h, s


def gas_arrays(T, p, alpha_fixed: Optional[float] = None) -> GasArrays:
    T = np.atleast_1d(np.asarray(T, float))
    p = np.broadcast_to(np.asarray(p, float), T.shape).copy()
    cpH2, hH2_, sH2_ = _poly_v(_H2, T)
    cpH, hH_, sH_ = _poly_v(_H, T)
    P = p / P0
    dG_RT = 2.0 * (hH_ - sH_) - (hH2_ - sH2_)
    K = np.exp(np.clip(-dG_RT, -700.0, 700.0))
    if alpha_fixed is None:
        a = np.sqrt(K / (K + 4.0 * P))
    else:
        a = np.full_like(T, float(alpha_fixed))
    RT = R_UNIV * T
    hH2, hH = RT * hH2_, RT * hH_
    n = 1.0 + a
    xH2, xH = (1.0 - a) / n, 2.0 * a / n
    lg = lambda x: np.log(np.maximum(x * P, 1e-300))
    s_mol = (1.0 - a) * R_UNIV * (sH2_ - lg(xH2)) + 2.0 * a * R_UNIV * (sH_ - lg(xH))
    h_mol = (1.0 - a) * hH2 + 2.0 * a * hH
    cp_fr = R_UNIV * ((1.0 - a) * cpH2 + 2.0 * a * cpH)
    dH = 2.0 * hH - hH2
    if alpha_fixed is None:
        asafe = np.maximum(a, 1e-150)
        aT = (1.0 / (2.0 * asafe)) * 4.0 * P / (K + 4.0 * P) ** 2 * K * dH / (RT * T)
        ap = -a * (1.0 - a * a) / (2.0 * p)
    else:
        aT = np.zeros_like(T)
        ap = np.zeros_like(T)
    cp = (cp_fr + dH * aT) / M_H2
    Rs = R_UNIV / M_H2 * n
    rho = p / (Rs * T)
    rho_p = rho * (1.0 / p - ap / n)
    rho_T = rho * (-1.0 / T - aT / n)
    a2 = 1.0 / (rho_p - T * rho_T ** 2 / (rho ** 2 * cp))
    return GasArrays(T=T, p=p, alpha=a, rho=rho, h=h_mol / M_H2, s=s_mol / M_H2, cp=cp,
                     cp_frozen=cp_fr / M_H2, a_sound=np.sqrt(a2), mw=M_H2 / n)


# ---------------------------------------------------------------------------
# Inversions: safeguarded Newton (cp is the exact derivative)
# ---------------------------------------------------------------------------
def _newton_T(fun, target, p, alpha_fixed, T_lo, T_hi, T_guess, deriv):
    """Solve fun(state) = target for T on the isobar p; fun monotone increasing in T."""
    lo, hi = T_lo, T_hi
    T = min(max(T_guess if T_guess else 1000.0, lo), hi)
    for _ in range(60):
        st = gas_state(T, p, alpha_fixed)
        r = fun(st) - target
        if r > 0.0:
            hi = T
        else:
            lo = T
        dT = -r / deriv(st)
        Tn = T + dT
        if not (lo < Tn < hi):                     # safeguard: bisect
            Tn = 0.5 * (lo + hi)
        if abs(Tn - T) < 1e-10 * T:
            return float(Tn)
        T = Tn
    if hi - lo > 1e-6 * T:
        raise ValueError("temperature inversion did not converge")
    return float(T)


def _check_bracket(f_lo, f_hi, what):
    if f_lo > 0.0 or f_hi < 0.0:
        raise ValueError(f"{what}: target outside [{what} at T_lo, {what} at T_hi]")


def T_from_entropy(s_target: float, p: float, alpha_fixed: Optional[float] = None,
                   T_lo: float = 20.0, T_hi: float = 8000.0,
                   T_guess: Optional[float] = None) -> float:
    """Temperature on the isobar p with specific entropy s_target."""
    _check_bracket(gas_state(T_lo, p, alpha_fixed).s - s_target,
                   gas_state(T_hi, p, alpha_fixed).s - s_target, "entropy")
    return _newton_T(lambda st: st.s, s_target, p, alpha_fixed, T_lo, T_hi, T_guess,
                     lambda st: st.cp / st.T)


def T_from_enthalpy(h_target: float, p: float, alpha_fixed: Optional[float] = None,
                    T_lo: float = 20.0, T_hi: float = 8000.0,
                    T_guess: Optional[float] = None) -> float:
    _check_bracket(gas_state(T_lo, p, alpha_fixed).h - h_target,
                   gas_state(T_hi, p, alpha_fixed).h - h_target, "enthalpy")
    return _newton_T(lambda st: st.h, h_target, p, alpha_fixed, T_lo, T_hi, T_guess,
                     lambda st: st.cp)


def stagnation_state(T: float, p: float, u: float,
                     alpha_fixed: Optional[float] = None) -> GasState:
    """
    Isentropic stagnation state of a flow with static (T, p) and speed u.
    Conserves h0 = h + u^2/2 and entropy.  Newton on p0 along the isentrope,
    where dh/dp|_s = 1/rho.
    """
    st = gas_state(T, p, alpha_fixed)
    if u <= 1e-9:
        return st
    h0 = st.h + 0.5 * u * u
    M2 = u * u / st.a_sound ** 2
    g = st.gamma_s
    p0 = p * (1.0 + 0.5 * (g - 1.0) * M2) ** (g / max(g - 1.0, 0.05))
    T0 = T * (p0 / p) ** ((g - 1.0) / g)
    for _ in range(30):
        T0 = T_from_entropy(st.s, p0, alpha_fixed, T_lo=T * 0.9, T_hi=T * 3.0, T_guess=T0)
        s0 = gas_state(T0, p0, alpha_fixed)
        r = s0.h - h0
        if abs(r) < 1e-9 * abs(h0):
            return s0
        p0 = max(p0 - r * s0.rho, p * 1.0000001)
    return gas_state(T0, p0, alpha_fixed)
