"""
Neutronics interface stub for the NTP ROM
=========================================
Shows the minimal contract that a neutronics module (rxr.py diffusion,
a few-group nodal solver, or even a table lookup) must satisfy so that
it can supply a power shape to the channel solver and accept temperature
/ density feedback.

In the full pipeline the channel solver calls:

    q_prime = power_shape_func(x)          # W/m per channel

and later the reactivity feedback module calls:

    rho_fb = reactivity_feedback(T_fuel, rho_propellant, ...)

This file provides pure-Python callables that can be swapped for the
real rxr.py solver without touching the rest of the ROM.
"""

from __future__ import annotations

from typing import Callable, Optional
import numpy as np

from .thermofluid import cosine_power_shape


def make_cosine_shape(
    L: float,
    q_avg: float,
    peaking: float = 1.3,
) -> Callable[[float], float]:
    """Return a q'(x) callable that the channel solver can use."""
    def q_prime(x: float) -> float:
        return cosine_power_shape(x, L, q_avg, peaking)
    return q_prime


def make_diffusion_shape_stub(
    L: float,
    q_avg: float,
    buckling_factor: float = 1.0,
) -> Callable[[float], float]:
    """
    Placeholder that mimics a diffusion-theory axial shape (flatter than a
    pure cosine).  Replace the body with a call to rxr.py or a nodal solver
    that returns the actual fission-power distribution.

    v2: the shape is normalised NUMERICALLY so that the integral of q' over
    [0, L] is exactly q_avg * L (v1 used a hard-coded 0.85 that did not
    conserve power -- a silent energy-conservation error).
    `buckling_factor` is applied AFTER normalisation, so it deliberately
    breaks power conservation if != 1 (use it only for sensitivity tests).
    """
    def raw(xi):
        return np.cos(np.pi * (xi - 0.5) * 0.9) ** 1.2

    xg, wg = np.polynomial.legendre.leggauss(64)
    xi_g = 0.5 * (xg + 1.0)
    mean_raw = float(np.sum(0.5 * wg * raw(xi_g)))     # integral over [0,1]

    def q_prime(x: float) -> float:
        return q_avg * raw(x / L) / mean_raw * buckling_factor
    return q_prime


def reactivity_feedback_stub(
    T_fuel: float,
    T_ref: float = 300.0,
    rho_prop: float = 1.0,
    rho_ref: float = 1.0,
    alpha_T: float = -2.0e-5,       # 1/K  (Doppler + densification)
    b_p: float = 100.0,             # cm³/g  (propellant density coeff)
) -> float:
    """
    Extremely simple linear feedback model.
    Returns reactivity ρ (absolute, not dollars).
    Real implementation would use the temperature coefficients and
    propellant-density coefficient already present in ntp_stability_2.py
    / period_solver.py.
    """
    dT = T_fuel - T_ref
    drho = rho_prop - rho_ref
    return alpha_T * dT + b_p * 1e-3 * drho   # rough unit fix-up


# ---------------------------------------------------------------------------
# Example of how the channel solver would be called with a neutronics shape
# ---------------------------------------------------------------------------
def example_coupled_call():
    from .thermofluid import ChannelGeometry, OperatingPoint, solve_channel

    geom = ChannelGeometry(L=0.89, Dh=0.0025, n_channels=1000)
    op = OperatingPoint(
        mdot_total=2.5,           # kg/s through 1000 channels (sane per-channel flux)
        q_prime_avg=1.0e5,
        power_peaking=1.0,          # peaking is now inside the shape function
    )

    # Level-0 (current driver): pure cosine
    q_cosine = make_cosine_shape(geom.L, op.q_prime_avg, peaking=1.3)

    # Level-1 (next step): diffusion-like shape
    q_diff = make_diffusion_shape_stub(geom.L, op.q_prime_avg)

    res0 = solve_channel(geom, op, power_shape=q_cosine)
    res1 = solve_channel(geom, op, power_shape=q_diff)

    print("Cosine  T0_exit = {:.1f} K   power = {:.2f} kW".format(
        res0.T0_exit, res0.power_channel / 1e3))
    print("Diffus. T0_exit = {:.1f} K   power = {:.2f} kW".format(
        res1.T0_exit, res1.power_channel / 1e3))
    print("Feedback reactivity (stub) = {:.2e}".format(
        reactivity_feedback_stub(res1.T0_exit, rho_prop=res1.rho_avg)
    ))


if __name__ == "__main__":
    example_coupled_call()
