#!/usr/bin/env python3
"""
End-to-end NTP Reduced-Order Model driver
=========================================
Philosophy
----------
This is a *predictive* ROM.  Geometry, mass-flow, inlet state and a heat
source (power or average linear power density) are inputs.  The model
returns exit temperature, pressure drop, Isp, thrust, etc.

When a historic test card is supplied we *use* the reported power (and
mdot, Tin, Pin) as the operating point, then compare the *predicted*
T_exit, Isp, ΔP against the measured values.  Power itself is not forced
to match by any post-hoc scaling; any residual appears in the thermal-
hydraulic outputs.  That residual is exactly what a later Bayesian
calibration (with an explicit discrepancy term) will absorb.

Usage
-----
    python run_ntp_rom.py pewee
    python run_ntp_rom.py nrx
    python run_ntp_rom.py synthetic
"""

from __future__ import annotations
import argparse, sys, os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
import numpy as np

try:
    from .thermofluid import (
        ChannelGeometry, OperatingPoint, ChannelResult, solve_channel,
        cosine_power_shape,
    )
    from .nozzle import ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult
    from .turbopump import balance_hot_bleed, CycleResult
    from .mass import estimate_mass, MassBreakdown
    from .test_cards import TestCard, example_pewee_1, example_nrx_a6
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ntp_rom.thermofluid import (
        ChannelGeometry, OperatingPoint, ChannelResult, solve_channel,
        cosine_power_shape,
    )
    from ntp_rom.nozzle import ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult
    from ntp_rom.turbopump import balance_hot_bleed, CycleResult
    from ntp_rom.mass import estimate_mass, MassBreakdown
    from ntp_rom.test_cards import TestCard, example_pewee_1, example_nrx_a6


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class EngineResult:
    card: Optional[TestCard]
    channel: ChannelResult
    nozzle: NozzleResult
    cycle: CycleResult
    mass: MassBreakdown
    # Convenient scalars
    power_MW: float = 0.0
    thrust_kN: float = 0.0
    Isp_s: float = 0.0
    T_exit_K: float = 0.0
    engine_dry_kg: float = 0.0
    thrust_to_weight: float = 0.0
    # Residual vector vs. historic card (empty if synthetic)
    residuals: Dict[str, float] = field(default_factory=dict)
    # Inputs that were actually used (for transparency / later calibration)
    inputs_used: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Card → ROM inputs  (no forced post-hoc power matching)
# ---------------------------------------------------------------------------
def card_to_channel_inputs(
    card: TestCard,
    op_index: int = 0,
    peaking: float = 1.25,
    h_mult: float = 1.0,
    f_mult: float = 1.0,
    heated_frac: Optional[float] = None,
    q_prime_scale: float = 1.0,
):
    """
    Build ChannelGeometry + OperatingPoint from a test card.

    Power is taken from the card and turned into an average linear heat
    rate q'.  That heat rate is an *input* to the channel; the resulting
    T_exit, ΔP, etc. are pure predictions.  No later scaling is applied
    to force power agreement.

    Parameters
    ----------
    heated_frac : fraction of total mdot that flows through the hot fuel
        channels (rest is periphery / tie-tube / structural).  If None,
        a reactor-specific default is used.
    q_prime_scale : multiplicative factor on the heat source (useful for
        sensitivity studies or for treating power as uncertain).
    """
    op_card = card.operating_points[op_index]
    power_W = op_card.power_MW.value * 1e6

    # Geometry
    L = (card.geometry.heated_length_m
         or card.geometry.core_length_m
         or 0.89)
    Dh = card.geometry.channel_Dh_m or 0.0025
    n_fe = card.geometry.n_fuel_elements or 1000
    n_ch_per = card.geometry.n_channels_per_element or 19
    n_channels = int(n_fe * n_ch_per)

    # Total mass flow (reported)
    if op_card.mdot_kg_s is not None:
        mdot_total = op_card.mdot_kg_s.value
    else:
        # only if the card is missing mdot – rough energy balance
        mdot_total = power_W / (15000.0 * 2000.0)

    # Heated-flow fraction
    if heated_frac is None:
        if card.id.startswith("pewee"):
            heated_frac = 0.65
        elif card.id.startswith("nrx"):
            heated_frac = 0.85
        else:
            heated_frac = 0.75
    mdot_heated = mdot_total * heated_frac

    # Inlet state
    if op_card.core_inlet_pressure_Pa is not None:
        p_in = op_card.core_inlet_pressure_Pa.value
    elif op_card.chamber_pressure_Pa is not None:
        p_in = op_card.chamber_pressure_Pa.value * 1.25
    else:
        p_in = 5.5e6

    if op_card.T_core_inlet_K is not None:
        Tb_in = op_card.T_core_inlet_K.value
    else:
        Tb_in = 128.0

    # Heat source – taken from the card, then scaled if requested.
    # This is an *input*, not a quantity we force to match after the solve.
    q_prime_avg = (power_W / (n_channels * L)) * q_prime_scale

    geom = ChannelGeometry(L=L, Dh=Dh, n_channels=n_channels)
    op = OperatingPoint(
        mdot_total=mdot_heated,
        Tb_in=Tb_in,
        p_in=p_in,
        q_prime_avg=q_prime_avg,
        power_peaking=peaking,
        h_mult=h_mult,
        f_mult=f_mult,
        use_dissociation=True,
    )
    # stash for later reporting / nozzle mdot restoration
    op._heated_frac = heated_frac
    op._mdot_total_reported = mdot_total
    op._power_target_W = power_W

    return geom, op


# ---------------------------------------------------------------------------
# Single engine evaluation
# ---------------------------------------------------------------------------
def run_engine(
    geom: ChannelGeometry,
    op: OperatingPoint,
    nozzle_eps: float = 100.0,
    nozzle_eta: float = 0.96,
    core_volume: float = 0.20,
    card: Optional[TestCard] = None,
) -> EngineResult:
    ch_res = solve_channel(geom, op)
    if not ch_res.success:
        raise RuntimeError(f"Channel solve failed: {ch_res.message}")

    # Restore total (reported) mass flow for thrust calculation
    heated_frac = getattr(op, "_heated_frac", 0.75)
    mdot_total = getattr(op, "_mdot_total_reported", op.mdot_total / max(heated_frac, 0.1))

    chamber = ChamberState(Tc=ch_res.T_exit, Pc=ch_res.p[-1], mdot=mdot_total)
    noz_res = evaluate_nozzle(
        chamber, NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta)
    )

    cycle = balance_hot_bleed(
        mdot_total=op.mdot_total,
        Pc=ch_res.p[-1],
        Tc=ch_res.T_exit,
        p_pump_in=0.3e6,
        p_pump_out=op.p_in * 1.05,
        rho_pump_in=70.0,
    )

    power_MW = ch_res.power_total / 1e6
    thrust_kN = (noz_res.thrust or 0.0) / 1000.0
    mass = estimate_mass(core_volume, power_MW, max(thrust_kN, 1.0), ch_res.p[-1])
    tw = (noz_res.thrust / (mass.engine_dry * 9.80665)
          if (mass.engine_dry > 0 and noz_res.thrust) else 0.0)

    # Residual vector against the historic card (honest comparison)
    residuals = {}
    if card is not None and card.operating_points:
        op_card = card.operating_points[0]
        if op_card.T_exit_gas_K is not None:
            residuals["T_exit_K"] = ch_res.T_exit - op_card.T_exit_gas_K.value
        if op_card.power_MW is not None:
            # power residual is essentially zero by construction of q',
            # but we still report it for transparency
            residuals["power_MW"] = power_MW - op_card.power_MW.value
        if op_card.Isp_s is not None:
            residuals["Isp_s"] = noz_res.Isp_delivered - op_card.Isp_s.value
        if op_card.chamber_pressure_Pa is not None:
            residuals["P_exit_Pa"] = ch_res.p[-1] - op_card.chamber_pressure_Pa.value

    inputs_used = {
        "n_channels": geom.n_channels,
        "L_m": geom.L,
        "Dh_m": geom.Dh,
        "mdot_heated_kg_s": op.mdot_total,
        "mdot_total_kg_s": mdot_total,
        "heated_frac": heated_frac,
        "Tb_in_K": op.Tb_in,
        "p_in_Pa": op.p_in,
        "q_prime_avg_W_per_m": op.q_prime_avg,
        "power_peaking": op.power_peaking,
        "h_mult": op.h_mult,
        "f_mult": op.f_mult,
    }

    return EngineResult(
        card=card,
        channel=ch_res,
        nozzle=noz_res,
        cycle=cycle,
        mass=mass,
        power_MW=power_MW,
        thrust_kN=thrust_kN,
        Isp_s=noz_res.Isp_delivered,
        T_exit_K=ch_res.T_exit,
        engine_dry_kg=mass.engine_dry,
        thrust_to_weight=tw,
        residuals=residuals,
        inputs_used=inputs_used,
    )


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------
def print_report(res: EngineResult):
    print("=" * 72)
    if res.card:
        print(f"TEST CARD : {res.card.name}  ({res.card.id})")
        print(f"Reference : {res.card.reference}")
    else:
        print("SYNTHETIC / DESIGN POINT")
    print("=" * 72)

    print("\n--- Inputs used by the ROM ---")
    for k, v in res.inputs_used.items():
        if isinstance(v, float):
            print(f"  {k:24s}: {v:12.4g}")
        else:
            print(f"  {k:24s}: {v}")

    ch = res.channel
    print("\n--- Channel (thermofluids) – pure prediction ---")
    print(f"  Power (integrated)     : {res.power_MW:8.1f} MW")
    print(f"  Exit bulk temperature  : {ch.T_exit:8.1f} K")
    print(f"  Max wall temperature   : {ch.Tw_max:8.1f} K")
    print(f"  Pressure drop          : {ch.p_drop/1e6:8.3f} MPa")
    print(f"  Exit Mach              : {ch.M_exit:8.3f}")

    print("\n--- Nozzle ---")
    print(f"  Isp (delivered)        : {res.Isp_s:8.1f} s")
    print(f"  Thrust                 : {res.thrust_kN:8.1f} kN  "
          f"({res.thrust_kN*1000/4.448:.0f} lbf)")

    print("\n--- Hot-bleed cycle ---")
    print(f"  Pump power             : {res.cycle.pump_power/1e6:8.2f} MW")
    print(f"  Bleed fraction         : {res.cycle.bleed_fraction:8.2%}")

    print("\n--- Mass (parametric) ---")
    print(f"  Engine dry mass        : {res.engine_dry_kg:8.0f} kg")
    print(f"  Thrust / weight        : {res.thrust_to_weight:8.2f}")

    if res.residuals:
        print("\n--- Residuals (model − historic card) ---")
        print("  (These are the quantities a Bayesian discrepancy term will absorb)")
        for k, v in res.residuals.items():
            if "K" in k:
                print(f"  {k:20s}: {v:+8.1f} K")
            elif "MW" in k:
                print(f"  {k:20s}: {v:+8.2f} MW")
            elif "Isp" in k:
                print(f"  {k:20s}: {v:+8.1f} s")
            elif "Pa" in k:
                print(f"  {k:20s}: {v/1e6:+8.3f} MPa")
            else:
                print(f"  {k:20s}: {v:+8.3g}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="NTP ROM – predictive evaluation against historic cards"
    )
    parser.add_argument("--card", choices=["pewee", "nrx", "synthetic"],
                        default="pewee")
    parser.add_argument("--h-mult", type=float, default=1.0,
                        help="Heat-transfer multiplier (calibration parameter)")
    parser.add_argument("--f-mult", type=float, default=1.0,
                        help="Friction multiplier (calibration parameter)")
    parser.add_argument("--heated-frac", type=float, default=None,
                        help="Override heated-flow fraction")
    parser.add_argument("--q-scale", type=float, default=1.0,
                        help="Scale factor on the heat source (sensitivity)")
    parser.add_argument("--notes", action="store_true")
    args = parser.parse_args(argv)

    if args.notes:
        print(__doc__)
        return 0

    if args.card == "pewee":
        card = example_pewee_1()
        core_vol = 0.12
    elif args.card == "nrx":
        card = example_nrx_a6()
        core_vol = 0.35
    else:
        card = None
        core_vol = 0.25

    if card is not None:
        geom, op = card_to_channel_inputs(
            card,
            h_mult=args.h_mult,
            f_mult=args.f_mult,
            heated_frac=args.heated_frac,
            q_prime_scale=args.q_scale,
        )
    else:
        geom = ChannelGeometry(L=0.89, Dh=0.0025, n_channels=1200)
        op = OperatingPoint(
            mdot_total=25.0, Tb_in=128.0, p_in=5.5e6,
            q_prime_avg=1.0e5, power_peaking=1.25,
            h_mult=args.h_mult, f_mult=args.f_mult,
        )
        op._heated_frac = 0.75
        op._mdot_total_reported = 30.0

    res = run_engine(geom, op, core_volume=core_vol, card=card)
    print_report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
