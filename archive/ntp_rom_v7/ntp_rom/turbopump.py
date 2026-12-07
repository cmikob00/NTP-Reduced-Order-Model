"""
Simple turbopump / engine-cycle power balance for NTP
=====================================================
Models a classic hot-bleed (tap-off) cycle of the NERVA type.

At steady state the turbine must supply exactly the power required by the
pump (plus mechanical losses).  We solve for fraction of chamber gas that
must be bled, diluted, and expanded through the turbine.

This is deliberately low-fidelity: constant efficiencies, ideal-gas enthalpy
drop, no detailed component maps.  It is good enough to close a system-level
power balance and to expose the bleed fraction as a performance debit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np

from .thermofluid import cp_H2, R_UNIV, molecular_weight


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
    gamma: float,
    cp: float,
) -> float:
    """Ideal isentropic enthalpy drop [J/kg], then multiplied by eta_turb later."""
    if p_out >= p_in:
        return 0.0
    pr = p_out / p_in
    return cp * T_in * (1.0 - pr ** ((gamma - 1.0) / gamma))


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

    MW = molecular_weight(T_turb, p_turb, use_dissociation=False)
    Rs = R_UNIV / MW
    cp = cp_H2(T_turb, p_turb, use_dissociation=False)
    gamma = cp / (cp - Rs)

    dh_ideal = turbine_enthalpy_drop(
        T_turb, p_turb, params.p_turb_exit, gamma, cp
    )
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

    # Turbine exit state and bleed-exhaust performance (a real Isp debit):
    # remaining enthalpy is expanded to vacuum with a fixed efficiency.
    T_out = T_turb - dh_actual / cp
    h_exh = cp * max(T_out, 0.0)
    Isp_bleed = params.exhaust_isp_eff * np.sqrt(2.0 * h_exh) / 9.80665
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
