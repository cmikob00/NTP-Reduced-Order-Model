"""
Improved 1-D thermofluid model for an NTR core channel
======================================================
(Emrich-style equivalent-channel analysis, cleaned up)

Key improvements over the original thermofluid_solver.py:
  - Proper 1-D compressible duct equations with heat addition + friction
    (energy, momentum, continuity) instead of the approximate du/dx ~ u dT/T.
  - Temperature-dependent hydrogen properties with a simple equilibrium
    dissociation correction (optional; small at typical solid-core pressures).
  - Clear dataclass interfaces for geometry, operating conditions, and results.
  - Heat-transfer and friction multipliers exposed as calibration parameters.
  - Outputs useful for multiphysics coupling (average density, max wall T,
    pressure drop, exit state for nozzle, etc.).

Limitations still present (intentional for a fast ROM):
  - Ideal-gas + simple dissociation; no full real-gas tables or non-eq chemistry.
  - Single equivalent channel (or parallel identical channels).
  - Steady-state only.
  - Constant roughness / simple Nu correlation (multipliers can be calibrated).

Author: adapted for C.J. Miko / UND Space Studies NTP ROM work
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple
import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
R_UNIV = 8314.462618          # J/(kmol·K)
M_H2 = 2.01588                # kg/kmol (molecular)
Rs_H2 = R_UNIV / M_H2         # ~4124.2 J/(kg·K)


# ---------------------------------------------------------------------------
# Hydrogen property models (simple, transparent, good enough for ROM)
# ---------------------------------------------------------------------------
def dissociation_degree(T: float, p: float) -> float:
    """
    Approximate equilibrium mole fraction of atomic hydrogen (x_H).
    Very rough fit for illustration; real codes use JANAF / NASA CEA tables.
    At solid-core NTP conditions (p ~ 3-7 MPa, T ~ 2500-2800 K) x_H is
    typically < 0.5-1 %. Dissociation becomes large only at low p / high T.
    """
    # Approximate equilibrium constant form (order-of-magnitude)
    # Kp ~ exp(-D0/RT + ...) ; we use a simple logistic-like expression
    # calibrated roughly to literature values around 2500-3000 K.
    if T < 1500.0:
        return 0.0
    # Pressure in atm for rough scaling
    p_atm = p / 101325.0
    # Simple expression that keeps x_H small at high p
    theta = (T - 2000.0) / 800.0
    x = 0.5 * (1.0 + np.tanh(theta)) * (0.15 / (1.0 + 0.3 * p_atm))
    return float(np.clip(x, 0.0, 0.95))


def molecular_weight(T: float, p: float, use_dissociation: bool = True) -> float:
    """Effective molecular weight (kg/kmol) accounting for dissociation."""
    if not use_dissociation:
        return M_H2
    x_H = dissociation_degree(T, p)
    # H2 -> 2H : M_eff = M_H2 / (1 + x_H)   (x_H = mole fraction atomic)
    return M_H2 / (1.0 + x_H)


def cp_H2(T: float, p: float = 5e6, use_dissociation: bool = True) -> float:
    """
    Specific heat at constant pressure [J/(kg·K)].
    Base polynomial for molecular H2 + dissociation contribution.
    """
    # Rough polynomial for undissociated H2 (300-3000 K)
    cp_mol = 14000.0 + 1.8 * (T - 300.0) + 3e-4 * (T - 300.0)**2
    if not use_dissociation or T < 1600.0:
        return cp_mol
    # Dissociation adds a large effective cp near the dissociation temperature
    x_H = dissociation_degree(T, p)
    # Crude enthalpy-of-dissociation contribution (order-of-magnitude)
    # Real treatment uses d(alpha*h_diss)/dT
    cp_diss = 1.2e5 * x_H * (1.0 - x_H)   # very approximate peak
    return cp_mol + cp_diss


def gamma_H2(T: float, p: float = 5e6, use_dissociation: bool = True) -> float:
    cp = cp_H2(T, p, use_dissociation)
    Rs = R_UNIV / molecular_weight(T, p, use_dissociation)
    cv = cp - Rs
    return cp / max(cv, 1.0)


def mu_H2(T: float) -> float:
    """Dynamic viscosity [Pa·s] – power-law / Sutherland-like."""
    return 8.76e-6 * (T / 300.0)**0.68


def k_H2(T: float) -> float:
    """Thermal conductivity [W/(m·K)]."""
    return 0.182 * (T / 300.0)**0.72


def Pr_H2(T: float, p: float = 5e6, use_dissociation: bool = True) -> float:
    return mu_H2(T) * cp_H2(T, p, use_dissociation) / k_H2(T)


# ---------------------------------------------------------------------------
# Friction and heat transfer (with calibration multipliers)
# ---------------------------------------------------------------------------
def friction_factor(Re: float, Dh: float, eps: float, f_mult: float = 1.0) -> float:
    """Haaland explicit approximation of Colebrook + multiplier."""
    if Re < 1.0:
        return 0.0
    if Re < 2300.0:
        f = 64.0 / Re
    else:
        inv_sqrt_f = -1.8 * np.log10((eps / Dh / 3.7)**1.11 + 6.9 / Re)
        f = 1.0 / inv_sqrt_f**2
    return f * f_mult


def heat_transfer_coeff(
    Re: float,
    Pr: float,
    k: float,
    Dh: float,
    Tw_Tb: float,
    h_mult: float = 1.0,
) -> float:
    """
    Dittus–Boelter with property-ratio correction + multiplier.
    h_mult is the primary calibration parameter for conjugate HT.
    """
    Tw_Tb = max(Tw_Tb, 1.01)
    Nu = 0.023 * Re**0.8 * Pr**0.4 * (Tw_Tb)**(-0.5)
    return (Nu * k / Dh) * h_mult


# ---------------------------------------------------------------------------
# Input / output data classes
# ---------------------------------------------------------------------------
@dataclass
class ChannelGeometry:
    L: float = 0.89                 # heated length [m]
    Dh: float = 0.0025              # hydraulic diameter [m]
    Ac: Optional[float] = None      # flow area [m²]; default = pi (Dh/2)^2
    Ph: Optional[float] = None      # heated perimeter [m]; default = pi * Dh
    roughness: float = 5.0e-6       # absolute roughness [m]
    n_channels: int = 1             # number of identical parallel channels

    def __post_init__(self):
        if self.Ac is None:
            self.Ac = np.pi * (self.Dh / 2.0)**2
        if self.Ph is None:
            self.Ph = np.pi * self.Dh


@dataclass
class OperatingPoint:
    mdot_total: float               # total engine mass flow [kg/s]
    Tb_in: float = 300.0            # inlet bulk temperature [K]
    p_in: float = 6.0e6             # inlet pressure [Pa]
    q_prime_avg: float = 1.2e5      # average linear heat rate per channel [W/m]
    power_peaking: float = 1.3      # max/avg axial power factor
    # Calibration multipliers (Bayesian targets)
    h_mult: float = 1.0
    f_mult: float = 1.0
    use_dissociation: bool = True


@dataclass
class ChannelResult:
    x: np.ndarray                   # axial stations [m]
    Tb: np.ndarray                  # bulk temperature [K]
    Tw: np.ndarray                  # wall temperature [K]
    p: np.ndarray                   # pressure [Pa]
    u: np.ndarray                   # velocity [m/s]
    rho: np.ndarray                 # density [kg/m³]
    M: np.ndarray                   # Mach number
    q_prime: np.ndarray             # local linear heat rate [W/m]
    # Derived scalars useful for coupling / performance
    T_exit: float = 0.0
    Tw_max: float = 0.0
    p_drop: float = 0.0
    M_exit: float = 0.0
    rho_avg: float = 0.0            # mass-weighted or arithmetic average density
    power_channel: float = 0.0      # integrated power per channel [W]
    power_total: float = 0.0
    mdot_channel: float = 0.0
    success: bool = True
    message: str = ""


# ---------------------------------------------------------------------------
# Power shape
# ---------------------------------------------------------------------------
def cosine_power_shape(x: float, L: float, q_avg: float, peaking: float) -> float:
    """Cosine peaking normalized so average over [0,L] is exactly 1.0."""
    a = peaking - 1.0
    mean = 1.0 + a * (2.0 / np.pi)
    return q_avg * (1.0 + a * np.cos(np.pi * (x / L - 0.5))) / mean


# ---------------------------------------------------------------------------
# Core ODE right-hand side (proper 1-D duct equations)
# ---------------------------------------------------------------------------
def _channel_odes(x, y, geom: ChannelGeometry, op: OperatingPoint, q_func: Callable):
    """
    State: y = [Tb, p, u]
    Continuity, momentum, and energy for steady 1-D flow with heat & friction.
    """
    Tb, p, u = y
    mdot_ch = op.mdot_total / max(geom.n_channels, 1)
    Ac = geom.Ac
    Dh = geom.Dh
    Ph = geom.Ph
    eps = geom.roughness

    # Properties
    Rs = R_UNIV / molecular_weight(Tb, p, op.use_dissociation)
    rho = p / (Rs * Tb)
    cp = cp_H2(Tb, p, op.use_dissociation)
    gamma = gamma_H2(Tb, p, op.use_dissociation)
    mu = mu_H2(Tb)
    k = k_H2(Tb)
    Pr = Pr_H2(Tb, p, op.use_dissociation)

    Re = rho * u * Dh / max(mu, 1e-12)
    q_prime = q_func(x)                     # W/m
    q_flux = q_prime / Ph                   # W/m²

    # Heat-transfer coefficient (one iteration for Tw)
    h0 = heat_transfer_coeff(Re, Pr, k, Dh, 1.0, op.h_mult)
    Tw_guess = Tb + q_flux / max(h0, 1.0)
    Tw_Tb = max(Tw_guess / Tb, 1.01)
    h = heat_transfer_coeff(Re, Pr, k, Dh, Tw_Tb, op.h_mult)
    Tw = Tb + q_flux / max(h, 1.0)

    f = friction_factor(Re, Dh, eps, op.f_mult)

    # Energy: mdot * cp * dTb/dx = q'
    dTb_dx = q_prime / (mdot_ch * cp)

    # Momentum + continuity (standard form for d(p)/dx and du/dx)
    # From continuity: d(rho u)/dx = 0  =>  du/u = - drho/rho
    # Ideal-gas: drho/rho = dp/p - dT/T
    # Momentum:  dp + rho u du + (f/Dh)(rho u²/2) dx = 0
    # Solving the linear system yields:
    M2 = (u**2) / (gamma * Rs * Tb)
    # Prevent division by zero / choking singularity in the integrator
    denom = 1.0 - M2
    if abs(denom) < 1e-4:
        # Near sonic – return large derivatives to let the solver stop
        return [1e3, -1e8, 1e3]

    # Heat and friction source terms
    # Standard Rayleigh + Fanno combined:
    dTb_over_Tb = dTb_dx / Tb
    # Approximate (exact algebraic solution of the two equations):
    du_dx = u * (dTb_over_Tb + (f / Dh) * (gamma * M2) / 2.0) / denom
    dp_dx = -rho * u * du_dx - (f / Dh) * (rho * u**2) / 2.0

    return [dTb_dx, dp_dx, du_dx]


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------
def solve_channel(
    geom: ChannelGeometry,
    op: OperatingPoint,
    n_points: int = 201,
    power_shape: Optional[Callable] = None,
) -> ChannelResult:
    """
    Integrate the channel from x=0 to x=L.
    Returns a ChannelResult with profiles and summary scalars.
    """
    mdot_ch = op.mdot_total / max(geom.n_channels, 1)
    Rs_in = R_UNIV / molecular_weight(op.Tb_in, op.p_in, op.use_dissociation)
    rho_in = op.p_in / (Rs_in * op.Tb_in)
    u_in = mdot_ch / (rho_in * geom.Ac)

    if power_shape is None:
        q_func = lambda x: cosine_power_shape(
            x, geom.L, op.q_prime_avg, op.power_peaking
        )
    else:
        q_func = power_shape

    y0 = [op.Tb_in, op.p_in, u_in]
    sol = solve_ivp(
        lambda x, y: _channel_odes(x, y, geom, op, q_func),
        (0.0, geom.L),
        y0,
        dense_output=True,
        rtol=1e-5,
        atol=1e-7,
        method="RK45",
        max_step=geom.L / 50.0,
    )

    if not sol.success:
        return ChannelResult(
            x=np.array([0.0]),
            Tb=np.array([op.Tb_in]),
            Tw=np.array([op.Tb_in]),
            p=np.array([op.p_in]),
            u=np.array([u_in]),
            rho=np.array([rho_in]),
            M=np.array([0.0]),
            q_prime=np.array([0.0]),
            success=False,
            message=sol.message,
        )

    x = np.linspace(0.0, geom.L, n_points)
    Tb, p, u = sol.sol(x)

    # Reconstruct derived fields
    rho = np.zeros_like(Tb)
    M = np.zeros_like(Tb)
    Tw = np.zeros_like(Tb)
    q_prime = np.array([q_func(xi) for xi in x])

    for i in range(len(x)):
        Rs = R_UNIV / molecular_weight(Tb[i], p[i], op.use_dissociation)
        rho[i] = p[i] / (Rs * Tb[i])
        a = np.sqrt(gamma_H2(Tb[i], p[i], op.use_dissociation) * Rs * Tb[i])
        M[i] = u[i] / max(a, 1.0)

        mu = mu_H2(Tb[i])
        k = k_H2(Tb[i])
        Pr = Pr_H2(Tb[i], p[i], op.use_dissociation)
        Re = rho[i] * u[i] * geom.Dh / max(mu, 1e-12)
        q_flux = q_prime[i] / geom.Ph
        h0 = heat_transfer_coeff(Re, Pr, k, geom.Dh, 1.0, op.h_mult)
        Tw_guess = Tb[i] + q_flux / max(h0, 1.0)
        Tw_Tb = max(Tw_guess / Tb[i], 1.01)
        h = heat_transfer_coeff(Re, Pr, k, geom.Dh, Tw_Tb, op.h_mult)
        Tw[i] = Tb[i] + q_flux / max(h, 1.0)

    power_ch = float(np.trapezoid(q_prime, x))
    return ChannelResult(
        x=x,
        Tb=Tb,
        Tw=Tw,
        p=p,
        u=u,
        rho=rho,
        M=M,
        q_prime=q_prime,
        T_exit=float(Tb[-1]),
        Tw_max=float(np.max(Tw)),
        p_drop=float(p[0] - p[-1]),
        M_exit=float(M[-1]),
        rho_avg=float(np.mean(rho)),
        power_channel=power_ch,
        power_total=power_ch * geom.n_channels,
        mdot_channel=mdot_ch,
        success=True,
        message="ok",
    )


# ---------------------------------------------------------------------------
# Convenience runner + plot (mirrors original script behaviour)
# ---------------------------------------------------------------------------
def demo_run(save_plot: bool = True):
    """Quick demonstration with NERVA-ish numbers."""
    geom = ChannelGeometry(
        L=0.89,
        Dh=0.0025,
        n_channels=1,          # single channel for the demo
    )
    # Roughly Pewee / NRX-scale per-channel numbers
    op = OperatingPoint(
        mdot_total=0.0015,
        Tb_in=300.0,
        p_in=6.0e6,
        q_prime_avg=1.2e5,
        power_peaking=1.3,
        h_mult=1.0,
        f_mult=1.0,
        use_dissociation=True,
    )

    res = solve_channel(geom, op)

    print("=== Improved Channel Results ===")
    print(f"Success                 : {res.success}  ({res.message})")
    print(f"Exit bulk temperature   : {res.T_exit:8.1f} K")
    print(f"Max wall temperature    : {res.Tw_max:8.1f} K")
    print(f"Exit pressure           : {res.p[-1]/1e6:8.2f} MPa")
    print(f"Pressure drop           : {res.p_drop/1e6:8.2f} MPa")
    print(f"Exit Mach number        : {res.M_exit:8.3f}")
    print(f"Exit velocity           : {res.u[-1]:8.1f} m/s")
    print(f"Average density         : {res.rho_avg:8.3f} kg/m³")
    print(f"Channel power           : {res.power_channel/1e3:8.1f} kW")

    if res.M_exit > 0.4:
        print("\n*** NOTE: Exit Mach is elevated – watch for thermal choking ***")

    if save_plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        fig.suptitle("NTR Core Channel – Improved 1-D Thermofluid Model", fontsize=14)

        ax = axes[0, 0]
        ax.plot(res.x * 100, res.Tb, "b-", lw=2, label="Bulk $T_b$")
        ax.plot(res.x * 100, res.Tw, "r--", lw=2, label="Wall $T_w$")
        ax.set_xlabel("Axial distance [cm]")
        ax.set_ylabel("Temperature [K]")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title("Temperature Profiles")

        ax = axes[0, 1]
        ax.plot(res.x * 100, res.p / 1e6, "g-", lw=2)
        ax.set_xlabel("Axial distance [cm]")
        ax.set_ylabel("Pressure [MPa]")
        ax.grid(True, alpha=0.3)
        ax.set_title("Pressure Drop")

        ax = axes[1, 0]
        ax.plot(res.x * 100, res.M, "m-", lw=2)
        ax.axhline(1.0, color="k", ls="--", alpha=0.5, label="Sonic")
        ax.set_xlabel("Axial distance [cm]")
        ax.set_ylabel("Mach number")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_title("Mach Number")

        ax = axes[1, 1]
        ax.plot(res.x * 100, res.rho, "c-", lw=2, label="Density")
        ax.set_xlabel("Axial distance [cm]")
        ax.set_ylabel("Density [kg/m³]", color="c")
        ax.tick_params(axis="y", labelcolor="c")
        ax.grid(True, alpha=0.3)
        ax2 = ax.twinx()
        ax2.plot(res.x * 100, res.u, "y-", lw=2, label="Velocity")
        ax2.set_ylabel("Velocity [m/s]", color="y")
        ax2.tick_params(axis="y", labelcolor="y")
        ax.set_title("Density & Velocity")

        plt.tight_layout()
        plt.savefig("ntr_channel_results_improved.png", dpi=150, bbox_inches="tight")
        print("\nPlot saved as 'ntr_channel_results_improved.png'")
        plt.close()

    return res


if __name__ == "__main__":
    demo_run()
