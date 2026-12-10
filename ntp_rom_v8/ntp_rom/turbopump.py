"""
Simple turbopump / engine-cycle power balance for NTP  (v6)
=====================================================
Models a classic hot-bleed (tap-off) cycle of the NERVA type.

At steady state the turbine must supply exactly the power required by the
pump (plus mechanical losses).  We solve for fraction of chamber gas that
must be bled, diluted, and expanded through the turbine.

v6: the turbine expansion and the bleed exhaust use the same equilibrium-hydrogen
property model as the core (gasprops): isentropic drop from the real isentrope,
actual exit state from the real enthalpy, exhaust energy from the real enthalpy
difference to a full vacuum expansion.  The constant-cp / constant-gamma formulas
of v1-v5 are gone; only the stated efficiencies and the turbine-inlet dilution
fractions remain as assumptions.

This is deliberately low-fidelity: constant efficiencies, ideal-gas enthalpy
drop, no detailed component maps.  It is good enough to close a system-level
power balance and to expose the bleed fraction as a performance debit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from .gasprops import gas_state, T_from_entropy, T_from_enthalpy


@dataclass
class TurbopumpParams:
    eta_pump: float = 0.68          # typical NERVA-era values
    eta_turb: float = 0.52
    eta_mech: float = 0.98          # shaft / gearbox
    # Bleed gas is mixed with cooler diluent; effective turbine inlet T is lower
    # than chamber T.  A simple multiplier or absolute temperature can be used.
    T_turb_in_frac: float = 0.55    # T_turb ≈ frac * Tc  (very rough)
    p_turb_in_frac: float = 0.7     # after pressure losses
    p_turb_exit: float = 0.15e6     # ~1.5 bar collector / dump pressure
    exhaust_isp_eff: float = 0.85   # bleed-exhaust ideal-vacuum efficiency (ASSUMED)


@dataclass
class CycleResult:
    pump_power: float               # W
    turb_power_available: float     # W (for the chosen bleed)
    bleed_fraction: float           # mdot_bleed / mdot_total
    mdot_bleed: float               # kg/s
    T_turb_in: float
    success: bool
    message: str = ""
    T_turb_out: float = 0.0         # K, actual turbine exit temperature
    turb_dh_actual: float = 0.0     # J/kg
    Isp_bleed_vac: float = 0.0      # s, bleed exhaust expanded to vacuum
    power_residual: float = 0.0     # (turbine - pump shaft)/pump shaft


def pump_power(
    mdot: float,
    dp: float,
    rho_in: float,
    eta_pump: float,
) -> float:
    """Hydraulic power / eta_pump  [W]."""
    return (mdot * dp) / (rho_in * max(eta_pump, 0.01))


def turbine_enthalpy_drop(
    T_in: float,
    p_in: float,
    p_out: float,
    gamma: float = None,
    cp: float = None,
) -> float:
    """Ideal (isentropic) real-gas enthalpy drop [J/kg].  gamma/cp are ignored
    (kept in the signature for backward compatibility)."""
    if p_out >= p_in:
        return 0.0
    st = gas_state(T_in, p_in)
    T_s = T_from_entropy(st.s, p_out, T_guess=T_in * 0.7)
    return st.h - gas_state(T_s, p_out).h


def balance_hot_bleed(
    mdot_total: float,
    Pc: float,
    Tc: float,
    p_pump_in: float,
    p_pump_out: float,
    rho_pump_in: float,
    params: Optional[TurbopumpParams] = None,
) -> CycleResult:
    """
    Solve for the bleed fraction that makes turbine power = pump power.
    """
    if params is None:
        params = TurbopumpParams()

    # Pump side
    dp_pump = p_pump_out - p_pump_in
    P_pump = pump_power(mdot_total, dp_pump, rho_pump_in, params.eta_pump)
    P_shaft_required = P_pump / params.eta_mech

    # Turbine inlet state (rough)
    T_turb = params.T_turb_in_frac * Tc
    p_turb = params.p_turb_in_frac * Pc

    dh_ideal = turbine_enthalpy_drop(T_turb, p_turb, params.p_turb_exit)
    dh_actual = params.eta_turb * dh_ideal

    if dh_actual <= 0.0:
        return CycleResult(
            pump_power=P_pump,
            turb_power_available=0.0,
            bleed_fraction=1.0,
            mdot_bleed=mdot_total,
            T_turb_in=T_turb,
            success=False,
            message="No positive turbine enthalpy drop",
        )

    # Required bleed mass flow
    mdot_bleed = P_shaft_required / dh_actual
    f_bleed = mdot_bleed / mdot_total

    if f_bleed > 0.25:
        msg = f"Bleed fraction high ({f_bleed:.2%}) – check assumptions"
    else:
        msg = "ok"

    # Turbine exit state (real gas) and bleed-exhaust performance (a real Isp debit):
    # the exit gas is expanded isentropically to (near) vacuum; the ideal jet energy
    # is the real enthalpy difference, reduced by the exhaust efficiency.
    st_in = gas_state(T_turb, p_turb)
    h_out = st_in.h - dh_actual
    T_out = T_from_enthalpy(h_out, params.p_turb_exit, T_guess=T_turb * 0.7)
    st_out = gas_state(T_out, params.p_turb_exit)
    p_vac = 1.0                                   # Pa: effectively vacuum
    T_vac = T_from_entropy(st_out.s, p_vac, T_lo=3.0, T_guess=20.0)
    dh_jet = max(h_out - gas_state(T_vac, p_vac).h, 0.0)
    Isp_bleed = params.exhaust_isp_eff * np.sqrt(2.0 * dh_jet) / 9.80665
    turb_avail = mdot_bleed * dh_actual

    return CycleResult(
        pump_power=P_pump,
        turb_power_available=turb_avail,
        bleed_fraction=float(f_bleed),
        mdot_bleed=float(mdot_bleed),
        T_turb_in=T_turb,
        success=True,
        message=msg,
        T_turb_out=float(T_out),
        turb_dh_actual=float(dh_actual),
        Isp_bleed_vac=float(Isp_bleed),
        power_residual=float((turb_avail - P_shaft_required) / P_shaft_required),
    )


def demo():
    # Rough NERVA 75 klbf numbers
    res = balance_hot_bleed(
        mdot_total=35.0,          # kg/s
        Pc=3.1e6,
        Tc=2500.0,
        p_pump_in=0.3e6,
        p_pump_out=4.0e6,
        rho_pump_in=70.0,         # LH2 density order-of-magnitude
    )
    print("=== Hot-bleed power balance demo ===")
    print(f"Pump power          : {res.pump_power/1e6:.2f} MW")
    print(f"Bleed fraction      : {res.bleed_fraction:.3%}")
    print(f"Turbine inlet T     : {res.T_turb_in:.0f} K")
    print(f"Turbine exit T      : {res.T_turb_out:.0f} K")
    print(f"Bleed exhaust Isp   : {res.Isp_bleed_vac:.0f} s")
    print(f"Status              : {res.message}")


if __name__ == "__main__":
    demo()
