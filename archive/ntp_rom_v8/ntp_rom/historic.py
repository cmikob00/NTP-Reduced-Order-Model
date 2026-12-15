"""
Finseth (1991) Table C-1: the 19-test Rover/NERVA macro summary  (new in v5)
===========================================================================
Zero-dimensional data for every reactor test (power, full-power time, chamber and
fuel-exit temperature, chamber pressure, flow, "ideal vacuum" Isp), transcribed
from the table image.  Finseth warns the table is approximate ("gross errors"
exist in circulating tables); rows keep their printed precision.  '>' entries
(lower bounds) are stored as None.

Two things this table is used for here:

1. ISP CONVENTION.  "Ideal vacuum specific impulse" is NOT a nozzle calculation;
   every row satisfies  Isp = ISP_COEF * sqrt(T_fuel_exit)  to +/-0.1 %
   (ISP_COEF ~ 17.17 s/sqrt(K)).  It carries no information beyond the fuel-exit
   temperature and ignores chamber pressure, mixing with cooler streams, and
   dissociation.  (Delivered Isp of the mixed chamber state is far lower for
   engines with single-pass tie-rod cooling, e.g. Pewee.)

2. ENERGY CLOSURE ACROSS 11 REACTORS.  mdot*(h(T_chamber) - h(T_in)) / P_reported
   comes out 0.96 +/- 0.03 (NRX/EST is a 1.16 outlier): the table is
   energy-consistent when the MIXED chamber temperature is used, and the missing
   ~4 % is power not available as enthalpy rise above the core inlet (reflector /
   shield / vessel heating taken up upstream; losses).  That is the empirical basis
   of EngineSetup.upstream_heating_fraction.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional
import numpy as np

from .gasprops import gas_state


@dataclass
class TableRow:
    date: str
    name: str
    starts: int
    P_MW: float
    P_peak_MW: Optional[float]
    t_full_s: Optional[float]
    T_chamber_K: Optional[float]
    T_chamber_peak_K: Optional[float]
    T_fuel_exit_K: Optional[float]
    T_fuel_exit_peak_K: Optional[float]
    p_chamber_kPa: Optional[float]
    mdot_kg_s: float
    Isp_s: Optional[float]
    Isp_peak_s: Optional[float] = None
    note: str = ""


TABLE_C1: List[TableRow] = [
    TableRow("7/1959", "KIWI A", 1, 70, None, 300, None, None, 1778, None, None, 3.2, 724),
    TableRow("7/1960", "KIWI A'", 1, 88, None, 307, None, None, 2206, None, 1125, 3.0, 807),
    TableRow("10/1960", "KIWI A3", 1, 112.5, None, 259, None, None, 2172, None, 1415, 3.8, 800),
    TableRow("12/1961", "KIWI B1A", 1, 225, None, 36, None, None, 1972, None, 974, 9.1, 763),
    TableRow("9/1962", "KIWI B1B", 1, 880, None, None, None, None, None, None, 2413, 34.5, None,
             note="fuel exit > 2278 K, Isp > 820 s"),
    TableRow("11/1962", "KIWI B4A", 1, 450, None, None, None, None, 1556, None, 1814, 19.0, 677),
    TableRow("5/1964", "KIWI B4D", 1, 915, 990, 64, 2006, 2156, 2378, 2539, 3606, 31.1, 837, 865),
    TableRow("8/1964", "KIWI B4E", 2, 937, None, 480, 1972, None, 2356, None, 3427, 31.0, 834),
    TableRow("6/1965", "PHOEBUS 1A", 1, 1090, None, 630, 2278, None, 2444, None, 3772, 31.4, 849),
    TableRow("2/1967", "PHOEBUS 1B", 2, 1290, 1450, 1800, 2094, 2244, 2306, 2456, 5075, 38.1, 825, 851),
    TableRow("6-7/1968", "PHOEBUS 2A", 4, 4082, None, 744, 2256, None, 2283, None, 3827, 119.0, 821),
    TableRow("11-12/1968", "PEWEE 1", 3, 503, None, 2400, 1803, None, 2539, 2750, 4344, 18.8, 865, 901),
    TableRow("6/1972", "NF-1", 5, 44, None, 6528, None, None, 2444, None, None, 1.7, 849,
             note="Isp printed in parentheses"),
    TableRow("9-10/1964", "NRX A2", 2, 1096, None, 40, 2119, None, 2229, None, 4006, 34.3, 811),
    TableRow("4-5/1965", "NRX A3", 3, 1093, None, 990, 2189, None, None, None, 3930, 33.3, None,
             note="fuel exit > 2400 K"),
    TableRow("2-3/1966", "NRX/EST", 11, 1144, None, 830, 2292, None, None, None, 4047, 39.3, None,
             note="fuel exit > 2400 K; energy-closure outlier"),
    TableRow("6/1966", "NRX A5", 2, 1120, None, 580, 2287, None, None, None, 4047, 32.6, None,
             note="fuel exit > 2400 K"),
    TableRow("11-12/1967", "NRX A6", 2, 1199, None, 3623, 2406, None, 2558, None, 4151, 32.7, 869),
    TableRow("3/1969", "XE-PRIME", 28, 1137, None, 1680, 2267, None, None, None, 3806, 32.8, None,
             note="fuel exit > 2400 K"),
]

ISP_COEF_DEFAULT = 17.17


def isp_equiv_ideal(T_fuel_exit_K: float, coef: float = ISP_COEF_DEFAULT) -> float:
    """Finseth's 'ideal vacuum specific impulse' convention: coef * sqrt(T_fuel_exit)."""
    return coef * float(np.sqrt(T_fuel_exit_K))


def isp_coefficient_fit():
    """(mean, std, n) of Isp/sqrt(T_fuel_exit) over all rows (incl. peak entries)."""
    v = []
    for r in TABLE_C1:
        if r.Isp_s and r.T_fuel_exit_K:
            v.append(r.Isp_s / np.sqrt(r.T_fuel_exit_K))
        if r.Isp_peak_s and r.T_fuel_exit_peak_K:
            v.append(r.Isp_peak_s / np.sqrt(r.T_fuel_exit_peak_K))
    v = np.array(v)
    return float(v.mean()), float(v.std()), len(v)


def energy_closure_table(T_in_K: float = 128.0, p_in_Pa: float = 5.0e6):
    """Per-row mdot*(h(T_chamber) - h(T_in))/P (rows with chamber T)."""
    out = []
    for r in TABLE_C1:
        if r.T_chamber_K is None:
            continue
        p = (r.p_chamber_kPa or 4000.0) * 1e3
        dh = gas_state(r.T_chamber_K, p).h - gas_state(T_in_K, p_in_Pa).h
        out.append((r.name, r.P_MW, r.mdot_kg_s * dh / 1e6, r.mdot_kg_s * dh / 1e6 / r.P_MW))
    return out


def energy_closure_summary(**kw):
    """Mean/std of the closure ratio excluding the flagged NRX/EST outlier."""
    rows = [x for x in energy_closure_table(**kw) if x[0] != "NRX/EST"]
    ratios = np.array([x[3] for x in rows])
    return float(ratios.mean()), float(ratios.std()), len(ratios)


def main():
    m, s, n = isp_coefficient_fit()
    print(f"Isp convention: Isp = {m:.3f} +/- {s:.3f} * sqrt(T_fuel_exit)   (n={n} entries)")
    print("\nChamber-enthalpy energy closure (T_in = 128 K):")
    for name, P, Q, ratio in energy_closure_table():
        print(f"  {name:11s} P={P:7.0f} MW  mdot*dh={Q:8.1f} MW  ratio={ratio:5.3f}")
    m, s, n = energy_closure_summary()
    print(f"\n  mean ratio (excl. NRX/EST) = {m:.3f} +/- {s:.3f}  (n={n})"
          f"  ->  upstream_heating_fraction ~ {1 - m:.3f}")


if __name__ == "__main__":
    main()
