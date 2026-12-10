"""
1-D thermofluid model for an NTR core channel  (v6)
===================================================
Emrich-style equivalent-channel analysis with a thermodynamically
consistent equilibrium-hydrogen property model (see gasprops.py).

Changes relative to v1
----------------------
  * Properties: NASA-polynomial H2/H equilibrium mixture (h, s, cp, rho,
    sound speed all from one model) instead of an ad-hoc cp polynomial +
    tanh dissociation fit.  (v1 cp was ~10-15 % high at 2500-3000 K.)
  * Governing equations: continuity, momentum, and *total-enthalpy*
    energy equation  d(h + u^2/2)/dx = q'/mdot  solved as a 3x3 linear
    system for (dT, dp, du).  Includes the kinetic-energy term, the
    dissociation (dh/dp)_T term and the exact equilibrium Mach number.
    No ad-hoc Rayleigh/Fanno algebra; choking appears as a singular matrix
    and is detected with a terminal event.
  * Wall temperature solved to convergence (v1 did a single pass), with a
    Taylor-type property-ratio exponent exposed as a calibration parameter.
  * Stagnation (total) exit state returned for the nozzle.
  * np.trapezoid fallback for older NumPy.

v6 changes (same equations, ~10x faster, exact energy bookkeeping)
----------------------------------------------------------------
  * The 3x3 system is eliminated in closed form to ONE scalar equation for du/dx
    (no linear-algebra call); thermal choking is the sign change of its
    coefficient, so it is detected analytically instead of by an event search.
  * Fixed-step RK4 (n_steps, default 48) on the precomputed heat-rate profile with
    cubic-Hermite output on the requested grid; replaces adaptive RK45 + events.
  * Profile post-processing (properties, Re, Pr, h, T_wall) is vectorised;
    the wall-temperature root uses a safeguarded vector Newton.
  * Reports the acceleration parameter Kv = (nu/u^2) du/dx (laminarisation /
    heat-transfer-degradation indicator for strongly heated gas flow).

Limitations (intentional for a fast ROM)
  - Single equivalent channel, steady state, ideal-gas mixture.
  - Dittus-Boelter-type Nu with bulk properties; no entrance-length,
    acceleration/laminarisation, or reactive-conduction enhancement.
  - Heat is deposited in the channel wall/coolant interface as specified
    q'(x); fuel conduction is handled separately in fuel.py.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .gasprops import (
    R_UNIV, M_H2, gas_state, gas_arrays, alpha_equilibrium, stagnation_state,
    T_from_enthalpy,
)

Rs_H2 = R_UNIV / M_H2
_trapz = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# Back-compatible scalar property helpers (used by nozzle/turbopump/driver)
# ---------------------------------------------------------------------------
def _afix(use_dissociation: bool):
    return None if use_dissociation else 0.0


def dissociation_degree(T: float, p: float) -> float:
    """Equilibrium mole fraction of atomic H, x_H = 2a/(1+a)."""
    a = alpha_equilibrium(T, p)
    return 2.0 * a / (1.0 + a)


def molecular_weight(T: float, p: float, use_dissociation: bool = True) -> float:
    return gas_state(T, p, _afix(use_dissociation)).mw


def cp_H2(T: float, p: float = 5e6, use_dissociation: bool = True) -> float:
    return gas_state(T, p, _afix(use_dissociation)).cp


def gamma_H2(T: float, p: float = 5e6, use_dissociation: bool = True) -> float:
    s = gas_state(T, p, _afix(use_dissociation))
    return s.cp / max(s.cp - s.Rs, 1.0)


def mu_H2(T: float) -> float:
    """Dynamic viscosity [Pa s] (power law, ~3.7e-5 at 2500 K)."""
    return 8.76e-6 * (T / 300.0) ** 0.68


def k_H2(T: float) -> float:
    """Thermal conductivity [W/(m K)] (molecular; no reactive part)."""
    return 0.182 * (T / 300.0) ** 0.72


def Pr_H2(T: float, p: float = 5e6, use_dissociation: bool = True) -> float:
    """Prandtl number from the FROZEN cp (reactive conduction not modelled)."""
    s = gas_state(T, p, _afix(use_dissociation))
    return mu_H2(T) * s.cp_frozen / k_H2(T)


# ---------------------------------------------------------------------------
# Friction and heat transfer
# ---------------------------------------------------------------------------
def friction_factor(Re: float, Dh: float, eps: float, f_mult: float = 1.0) -> float:
    """Darcy friction factor: laminar 64/Re, Haaland (Colebrook) turbulent."""
    if Re < 1.0:
        return 0.0
    if Re < 2300.0:
        f = 64.0 / Re
    else:
        inv_sqrt_f = -1.8 * np.log10((eps / Dh / 3.7) ** 1.11 + 6.9 / Re)
        f = 1.0 / inv_sqrt_f ** 2
    return f * f_mult


def h_bulk_ref(Re: float, Pr: float, k: float, Dh: float, h_mult: float = 1.0) -> float:
    """Dittus-Boelter coefficient with NO property-ratio correction."""
    Nu = 0.023 * Re ** 0.8 * Pr ** 0.4
    return Nu * k / Dh * h_mult


def _soft_cap(x, cap: float, m: float = 6.0):
    """Smooth min(x, cap): (x^-m + cap^-m)^(-1/m)  (removes the derivative kink
    a hard cap would put in the wall-temperature profile).  Array-safe."""
    return (x ** (-m) + cap ** (-m)) ** (-1.0 / m)


def solve_wall_temperature_vec(Tb, q_flux, h0, n_exp: float, ratio_cap: float = 3.0):
    """
    Vectorised self-consistent wall temperature with  h = h0 (Tw/Tb)^(-n):
        (Tw - Tb) = q'' / h   ->   g(x) = x - 1 - c S(x)^n = 0,
        x = Tw/Tb,  c = q''/(h0 Tb),  S = soft-capped x (correlation supported
        only for Tw/Tb <~ ratio_cap; the correction is frozen beyond it).
    g(1) < 0 and g -> +inf (n < 1): bracket [1, hi] then safeguarded Newton
    (bisection fallback), converged to ~1e-12.  Returns (Tw, h_actual) arrays.
    """
    Tb = np.atleast_1d(np.asarray(Tb, float))
    q = np.broadcast_to(np.asarray(q_flux, float), Tb.shape)
    h0 = np.broadcast_to(np.asarray(h0, float), Tb.shape)
    m = 6.0
    c = np.where(q > 0.0, q / (np.maximum(h0, 1e-6) * Tb), 0.0)

    def g(x):
        return x - 1.0 - c * _soft_cap(x, ratio_cap, m) ** n_exp

    lo = np.ones_like(Tb)
    hi = 1.0 + c
    for _ in range(60):
        bad = g(hi) < 0.0
        if not bad.any():
            break
        hi = np.where(bad, hi * 2.0, hi)
    x = 0.5 * (lo + hi)
    for _ in range(80):
        S = _soft_cap(x, ratio_cap, m)
        gx = x - 1.0 - c * S ** n_exp
        lo = np.where(gx < 0.0, x, lo)
        hi = np.where(gx >= 0.0, x, hi)
        dS = S ** (m + 1.0) * x ** (-m - 1.0)
        dg = 1.0 - c * n_exp * S ** (n_exp - 1.0) * dS
        xn = x - gx / dg
        xn = np.where((xn > lo) & (xn < hi), xn, 0.5 * (lo + hi))
        done = np.all(np.abs(xn - x) < 1e-13 * x)
        x = xn
        if done:
            break
    x = np.where(c > 0.0, x, 1.0)
    S = _soft_cap(x, ratio_cap, m)
    return Tb * x, h0 * S ** (-n_exp)


def solve_wall_temperature(Tb: float, q_flux: float, h0: float, n_exp: float,
                           ratio_cap: float = 3.0):
    """Scalar wrapper (kept for compatibility).  Returns (Tw, h_actual)."""
    if q_flux <= 0.0:
        return Tb, h0
    Tw, h = solve_wall_temperature_vec(Tb, q_flux, h0, n_exp, ratio_cap)
    return float(Tw[0]), float(h[0])


def heat_transfer_coeff(Re, Pr, k, Dh, Tw_Tb, h_mult=1.0, n_exp=0.55):
    """Kept for compatibility: Dittus-Boelter with (Tw/Tb)^-n correction."""
    Tw_Tb = max(Tw_Tb, 1.0)
    return h_bulk_ref(Re, Pr, k, Dh, h_mult) * Tw_Tb ** (-n_exp)


# ---------------------------------------------------------------------------
# Input / output data classes
# ---------------------------------------------------------------------------
@dataclass
class ChannelGeometry:
    L: float = 0.89                 # heated length [m]
    Dh: float = 0.0025              # hydraulic diameter [m]
    Ac: Optional[float] = None      # flow area [m^2]; default = pi (Dh/2)^2
    Ph: Optional[float] = None      # heated perimeter [m]; default = pi * Dh
    roughness: float = 5.0e-6       # absolute roughness [m]
    n_channels: int = 1             # number of identical parallel channels

    def __post_init__(self):
        if self.Ac is None:
            self.Ac = np.pi * (self.Dh / 2.0) ** 2
        if self.Ph is None:
            self.Ph = np.pi * self.Dh


@dataclass
class OperatingPoint:
    mdot_total: float               # mass flow through the CORE channels [kg/s]
    Tb_in: float = 300.0            # inlet bulk temperature [K]
    p_in: float = 6.0e6             # inlet (static) pressure [Pa]
    q_prime_avg: float = 1.2e5      # average linear heat rate per channel [W/m]
    power_peaking: float = 1.3      # cosine-shape amplitude: q' ~ 1 + (peaking-1) cos  (NOT max/mean;
                                    # peaking=1.25 gives max/mean ~ 1.08). Used by the cosine shape only.
    # Calibration multipliers (Bayesian targets)
    h_mult: float = 1.0
    f_mult: float = 1.0
    ht_exponent: float = 0.55       # (Tw/Tb)^-n property-ratio exponent
    ht_ratio_cap: float = 3.0       # Tw/Tb beyond which the correction is frozen
    K_inlet: float = 0.0            # inlet orifice-jet loss: dp = K rho u^2/2 at the channel inlet
                                    # (Rover/NERVA channels had inlet orifice-jets; Finseth)
    use_dissociation: bool = True


@dataclass
class ChannelResult:
    x: np.ndarray                   # axial stations [m]
    Tb: np.ndarray                  # static bulk temperature [K]
    Tw: np.ndarray                  # wall temperature [K]
    p: np.ndarray                   # static pressure [Pa]
    u: np.ndarray                   # velocity [m/s]
    rho: np.ndarray                 # density [kg/m^3]
    M: np.ndarray                   # equilibrium Mach number
    q_prime: np.ndarray             # local linear heat rate [W/m]
    # Additional profiles
    h: np.ndarray = None            # static specific enthalpy [J/kg]
    h_t: np.ndarray = None          # total specific enthalpy [J/kg]
    s: np.ndarray = None            # specific entropy [J/kg/K]
    alpha: np.ndarray = None        # dissociation degree
    Re: np.ndarray = None
    htc: np.ndarray = None          # heat-transfer coefficient [W/m^2/K]
    # Derived scalars
    T_exit: float = 0.0             # static
    T0_exit: float = 0.0            # stagnation (chamber) temperature
    p0_exit: float = 0.0            # stagnation (chamber) pressure
    Tw_max: float = 0.0
    p_drop: float = 0.0             # integrated channel drop (excludes the inlet orifice)
    p_inlet_loss: float = 0.0       # inlet orifice-jet loss [Pa]
    M_exit: float = 0.0
    rho_avg: float = 0.0
    power_channel: float = 0.0
    power_total: float = 0.0
    mdot_channel: float = 0.0
    choked: bool = False
    success: bool = True
    message: str = ""
    Kv: np.ndarray = None           # acceleration parameter (nu/u^2) du/dx
    Kv_max: float = 0.0
    n_rhs: int = 0                  # number of right-hand-side evaluations used


# ---------------------------------------------------------------------------
# Power shape
# ---------------------------------------------------------------------------
def cosine_power_shape(x: float, L: float, q_avg: float, peaking: float) -> float:
    """
    Legacy prescribed shape: q' ~ 1 + (peaking-1) cos(pi (x/L - 1/2)), normalised so
    the average over [0,L] is exactly q_avg.  NOTE `peaking` is the amplitude
    factor, not max/mean (peaking=1.25 -> max/mean ~ 1.08, much flatter than a
    real core).  Superseded by the neutronics-predicted shape in coupled.py.
    """
    a = peaking - 1.0
    mean = 1.0 + a * (2.0 / np.pi)
    return q_avg * (1.0 + a * np.cos(np.pi * (x / L - 0.5))) / mean


# ---------------------------------------------------------------------------
# Governing equations
# ---------------------------------------------------------------------------
def _local(T, p, op):
    return gas_state(T, p, _afix(op.use_dissociation))


def _array_call(fun, x):
    """Evaluate a heat-rate callable on an array (falls back to a Python loop)."""
    try:
        y = np.asarray(fun(x), float)
        if y.shape == x.shape:
            return y
    except Exception:
        pass
    return np.array([float(fun(float(xi))) for xi in x])


def _rhs(T, p, u, qp, mdot_ch, geom, op):
    """
    d(T,p,u)/dx.  Elimination of the 3x3 system
      continuity: -(1/T+bT) dT + (1/p-bp) dp + du/u = 0
      momentum  : dp + rho u du = F,   F = -f rho u^2/(2 Dh)
      energy    : cp dT + h_p dp + u du = q'/mdot
    gives  C du = R  with  C -> 0  at thermal choking (M -> 1).
    Returns (dT, dp, du, st, C) or None if the state is non-physical.
    """
    if T <= 0.0 or p <= 0.0 or u <= 0.0:
        return None
    st = gas_state(T, p, _afix(op.use_dissociation))
    rho = st.rho
    n = 1.0 + st.alpha
    bT = st.alpha_T / n
    bp = st.alpha_p / n
    Re = rho * u * geom.Dh / mu_H2(T)
    F = -friction_factor(Re, geom.Dh, geom.roughness, op.f_mult) * rho * u * u / (2.0 * geom.Dh)
    Q = qp / mdot_ch
    a_ = 1.0 / T + bT                       # dT coefficient (continuity)
    b_ = 1.0 / p - bp                       # dp coefficient (continuity)
    C = st.cp / a_ * (1.0 / u - b_ * rho * u) - st.h_p * rho * u + u
    R = Q - st.cp * b_ * F / a_ - st.h_p * F
    if C <= 1e-9 * abs(st.cp / a_ / u):
        return None
    du = R / C
    dp = F - rho * u * du
    dT = (b_ * dp + du / u) / a_
    return dT, dp, du, st, C


def solve_channel(
    geom: ChannelGeometry,
    op: OperatingPoint,
    n_points: int = 201,
    power_shape: Optional[Callable] = None,
    n_steps: int = 48,
) -> ChannelResult:
    """Integrate the channel from x=0 to x=L and return profiles + scalars.
    n_steps: RK4 steps (smooth heat-rate profiles: 48 gives ~3e-6 energy accuracy)."""
    mdot_ch = op.mdot_total / max(geom.n_channels, 1)
    st_in = _local(op.Tb_in, op.p_in, op)
    u_up = mdot_ch / (st_in.rho * geom.Ac)
    # inlet orifice-jet: isenthalpic throttle (total enthalpy conserved)
    p_start = op.p_in - op.K_inlet * 0.5 * st_in.rho * u_up ** 2
    T_start, u_in = op.Tb_in, u_up
    if op.K_inlet > 0.0:
        h_tot = st_in.h + 0.5 * u_up ** 2
        for _ in range(4):
            st_s = _local(T_start, p_start, op)
            u_in = mdot_ch / (st_s.rho * geom.Ac)
            T_start = T_from_enthalpy(h_tot - 0.5 * u_in ** 2, p_start,
                                      _afix(op.use_dissociation))
        st_in = _local(T_start, p_start, op)
        u_in = mdot_ch / (st_in.rho * geom.Ac)

    q_func = power_shape or (lambda x: cosine_power_shape(
        x, geom.L, op.q_prime_avg, op.power_peaking))

    def _fail(msg, choked=False):
        z = np.array([0.0])
        return ChannelResult(
            x=z, Tb=np.array([T_start]), Tw=np.array([T_start]),
            p=np.array([p_start]), u=np.array([u_in]),
            rho=np.array([st_in.rho]), M=z, q_prime=z,
            choked=choked, success=False, message=msg)

    # ---- fixed-step RK4 on nodes + midpoints of the (precomputed) heat rate ----
    N = max(int(n_steps), 8)
    hs = geom.L / N
    x2 = np.linspace(0.0, geom.L, 2 * N + 1)
    q2 = _array_call(q_func, x2)
    Y = np.empty((N + 1, 3))
    dY = np.empty((N + 1, 3))
    Y[0] = (T_start, p_start, u_in)
    n_rhs = 0
    for i in range(N):
        y = Y[i]
        k1 = _rhs(y[0], y[1], y[2], q2[2 * i], mdot_ch, geom, op); n_rhs += 1
        if k1 is None:
            return _fail("Channel thermally choked (M->1) before the exit", True)
        dY[i] = k1[:3]
        k1 = np.array(k1[:3])
        stages = []
        for frac, qi, kprev in ((0.5, q2[2 * i + 1], k1), (0.5, q2[2 * i + 1], None),
                                (1.0, q2[2 * i + 2], None)):
            if stages:
                kprev = stages[-1]
            yy = y + frac * hs * kprev
            r = _rhs(yy[0], yy[1], yy[2], qi, mdot_ch, geom, op); n_rhs += 1
            if r is None:
                return _fail("Channel thermally choked (M->1) before the exit", True)
            stages.append(np.array(r[:3]))
        k2, k3, k4 = stages
        Y[i + 1] = y + hs / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        stN = _local(Y[i + 1, 0], Y[i + 1, 1], op)
        if Y[i + 1, 2] / stN.a_sound > 0.995 or not np.all(np.isfinite(Y[i + 1])):
            return _fail("Channel thermally choked (M->1) before the exit", True)
    rN = _rhs(Y[N, 0], Y[N, 1], Y[N, 2], q2[2 * N], mdot_ch, geom, op); n_rhs += 1
    if rN is None:
        return _fail("Channel thermally choked (M->1) before the exit", True)
    dY[N] = rN[:3]

    xn = np.linspace(0.0, geom.L, N + 1)
    x = np.linspace(0.0, geom.L, n_points)
    herm = CubicHermiteSpline(xn, Y, dY, axis=0)
    Tb, p, u = herm(x).T
    dudx = herm(x, 1)[:, 2]
    q_prime = _array_call(q_func, x)

    # ---- vectorised post-processing ----
    g = gas_arrays(Tb, p, _afix(op.use_dissociation))
    rho = g.rho
    M = u / g.a_sound
    mu = 8.76e-6 * (Tb / 300.0) ** 0.68
    kth = 0.182 * (Tb / 300.0) ** 0.72
    Pr = mu * g.cp_frozen / kth
    Re = rho * u * geom.Dh / mu
    h0c = 0.023 * Re ** 0.8 * Pr ** 0.4 * kth / geom.Dh * op.h_mult
    Tw, htc = solve_wall_temperature_vec(Tb, q_prime / geom.Ph, h0c, op.ht_exponent,
                                         op.ht_ratio_cap)
    Kv = (mu / rho) / u ** 2 * dudx

    h_t = g.h + 0.5 * u ** 2
    power_ch = float(_trapz(q_prime, x))
    stag = stagnation_state(Tb[-1], p[-1], u[-1], _afix(op.use_dissociation))
    return ChannelResult(
        x=x, Tb=Tb, Tw=Tw, p=p, u=u, rho=rho, M=M, q_prime=q_prime,
        h=g.h, h_t=h_t, s=g.s, alpha=g.alpha, Re=Re, htc=htc,
        T_exit=float(Tb[-1]), T0_exit=float(stag.T), p0_exit=float(stag.p),
        Tw_max=float(np.max(Tw)), p_drop=float(p[0] - p[-1]), p_inlet_loss=float(op.p_in - p_start),
        M_exit=float(M[-1]), rho_avg=float(np.mean(rho)),
        power_channel=power_ch, power_total=power_ch * geom.n_channels,
        mdot_channel=mdot_ch, success=True, message="ok",
        Kv=Kv, Kv_max=float(np.max(Kv)), n_rhs=n_rhs,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def demo_run(save_plot: bool = False):
    geom = ChannelGeometry(L=0.89, Dh=0.0025, n_channels=1)
    op = OperatingPoint(mdot_total=0.0015, Tb_in=300.0, p_in=6.0e6,
                        q_prime_avg=1.2e5, power_peaking=1.3)
    res = solve_channel(geom, op)
    print("=== Channel demo ===")
    print(f"Success                 : {res.success}  ({res.message})")
    print(f"Exit static / stag T    : {res.T_exit:8.1f} / {res.T0_exit:8.1f} K")
    print(f"Max wall temperature    : {res.Tw_max:8.1f} K")
    print(f"Exit static / stag p    : {res.p[-1]/1e6:6.3f} / {res.p0_exit/1e6:6.3f} MPa")
    print(f"Exit Mach               : {res.M_exit:8.3f}")
    return res


if __name__ == "__main__":
    demo_run()
