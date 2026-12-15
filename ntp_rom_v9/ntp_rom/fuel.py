"""
Fuel-web conduction model (radial, per channel)  (v4: temperature-dependent k)
==============================================================================
Gives a peak *fuel* temperature from the coolant-wall temperature, so the
ROM can address the design constraint that matters (peak fuel temperature
margin) and compare against card T_fuel_max / peak_fuel_T_K.

Model: each coolant channel (radius r_i) is surrounded by an equivalent
annulus of fuel (outer radius r_o, adiabatic outer boundary = symmetry
between neighbouring channels) with uniform volumetric heating
qv = q'/A_fuel.

v4: conductivity may depend on temperature, k(T) = k_fuel (T/k_T_ref_K)^k_exponent
(graphite composites fall with T, k_exponent ~ -0.5..-1; W-based CERMET is
nearly flat).  The radial problem is solved EXACTLY with the Kirchhoff transform
theta(T) = integral of k dT, so no extra assumption is needed beyond the k(T) law:

    theta(T_max) - theta(T_wall) = qv/2 * [ r_o^2 ln(r_o/r_i) - (r_o^2 - r_i^2)/2 ]

For constant k this is  T_max - T_wall = qv/(2k) * [ ... ].
Default k_exponent = 0 reproduces the constant-k v2/v3 numbers.

Assumptions that must be checked / calibrated:
  * k_fuel at k_T_ref_K (graphite-matrix composite: ~25-50 W/m/K)  <- parameter
  * cell area: from element flat-to-flat if known (hex, 19 channels), else from
    core diameter x pack_fraction, else a Rover/NERVA standard 0.75 in hex.
  * coating thickness / interface resistance neglected; no axial conduction.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

STD_ROVER_HEX_FLAT_TO_FLAT_M = 0.01905      # 0.75 in -- verify vs Finseth


@dataclass
class FuelCellParams:
    k_fuel: float = 35.0                     # W/(m K) at k_T_ref_K
    k_exponent: float = 0.0                  # k ~ (T/k_T_ref_K)^n  (0 = constant)
    k_T_ref_K: float = 2000.0
    pack_fraction: float = 0.55              # fuel-element area / core area
    default_flat_to_flat_m: float = STD_ROVER_HEX_FLAT_TO_FLAT_M


def cell_area_per_channel(
    n_channels_total: int,
    n_channels_per_element: Optional[int],
    flat_to_flat_m: Optional[float],
    core_diameter_m: Optional[float],
    params: FuelCellParams,
) -> Tuple[float, str]:
    """Total (fuel + channel) cross-section per channel [m^2] and its provenance."""
    if flat_to_flat_m and n_channels_per_element:
        return 0.5 * np.sqrt(3.0) * flat_to_flat_m ** 2 / n_channels_per_element, \
            "hex element flat-to-flat (card)"
    if core_diameter_m and n_channels_total:
        return params.pack_fraction * np.pi * core_diameter_m ** 2 / 4.0 / n_channels_total, \
            f"core diameter x pack_fraction={params.pack_fraction}"
    npe = n_channels_per_element or 19
    return 0.5 * np.sqrt(3.0) * params.default_flat_to_flat_m ** 2 / npe, \
        "ASSUMED standard 0.75 in hex element"


def _theta(T, k0, Tref, n):
    """Kirchhoff potential for k = k0 (T/Tref)^n (log form at n = -1)."""
    T = np.asarray(T, float)
    if abs(n + 1.0) < 1e-9:
        return k0 * Tref * np.log(T / Tref)
    return k0 * Tref / (n + 1.0) * (T / Tref) ** (n + 1.0)


def _theta_inv(th, k0, Tref, n):
    if abs(n + 1.0) < 1e-9:
        return Tref * np.exp(th / (k0 * Tref))
    return Tref * (th * (n + 1.0) / (k0 * Tref)) ** (1.0 / (n + 1.0))


def fuel_peak_temperature(Tw: np.ndarray, q_prime: np.ndarray, Dh: float,
                          A_cell: float, k_fuel, k_exponent: float = 0.0,
                          k_T_ref_K: float = 2000.0):
    """
    Return (T_fuel_max profile [K], delta_T_conduction profile [K], r_o [m]).
    `k_fuel` may be a FuelCellParams (then k_exponent / k_T_ref_K are taken from
    it) or a plain conductivity [W/m/K].
    """
    if isinstance(k_fuel, FuelCellParams):
        k_exponent, k_T_ref_K, k_fuel = k_fuel.k_exponent, k_fuel.k_T_ref_K, k_fuel.k_fuel
    r_i = 0.5 * Dh
    A_ch = np.pi * r_i ** 2
    A_fuel = max(A_cell - A_ch, 1e-12)
    r_o = np.sqrt(A_cell / np.pi)
    qv = q_prime / A_fuel
    dTheta = qv / 2.0 * (r_o ** 2 * np.log(r_o / r_i) - 0.5 * (r_o ** 2 - r_i ** 2))
    Tw = np.asarray(Tw, float)
    if abs(k_exponent) < 1e-12:
        dT = dTheta / k_fuel
        return Tw + dT, dT, float(r_o)
    Tmax = _theta_inv(_theta(Tw, k_fuel, k_T_ref_K, k_exponent) + dTheta,
                      k_fuel, k_T_ref_K, k_exponent)
    return Tmax, Tmax - Tw, float(r_o)
