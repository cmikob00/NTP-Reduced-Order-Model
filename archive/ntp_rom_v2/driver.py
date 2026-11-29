#!/usr/bin/env python3
"""
End-to-end NTP reduced-order model driver
=========================================
Pipeline demonstrated here:

  1. Load (or construct) a historic test card
  2. Map card geometry / power / flow → channel operating point
  3. Solve 1-D thermofluid channel(s)
  4. Feed reactor-exit state into the nozzle model → Isp, thrust
  5. Close a simple hot-bleed turbopump power balance
  6. Estimate engine dry mass
  7. (Optional) Compare key outputs against the test-card measurements

Neutronics enters the pipeline in two places (see discussion at bottom
and the stub in neutronics_stub.py):
  - Steady-state: supplies the axial (and radial) power shape that drives
    the channel heat source, and the criticality / excess-reactivity state.
  - Feedback: temperatures and propellant density from the channel solution
    produce Doppler and density reactivity that must be balanced by control
    drums or by adjusting power.

This driver currently uses a simple cosine power shape.  The next natural
upgrade is to replace that shape with one coming from the diffusion solver
(rxr.py) or from a few-group nodal model.

Usage
-----
    python -m ntp_rom.driver
    python -m ntp_rom.driver --card pewee
"""

from __future__ import annotations

import argparse
import sys
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Allow both "python -m ntp_rom.driver" and "python ntp_rom/driver.py"
try:
    from .thermofluid import (
        ChannelGeometry,
        OperatingPoint,
        ChannelResult,
        solve_channel,
        cosine_power_shape,
    )
    from .nozzle import ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult
    from .turbopump import TurbopumpParams, balance_hot_bleed, CycleResult
    from .mass import MassModelParams, estimate_mass, MassBreakdown
    from .test_cards import TestCard, example_pewee_1, example_nrx_a6, Uncertainty
except ImportError:
    # Running as a plain script
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ntp_rom.thermofluid import (
        ChannelGeometry,
        OperatingPoint,
        ChannelResult,
        solve_channel,
        cosine_power_shape,
    )
    from ntp_rom.nozzle import ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult
    from ntp_rom.turbopump import TurbopumpParams, balance_hot_bleed, CycleResult
    from ntp_rom.mass import MassModelParams, estimate_mass, MassBreakdown
    from ntp_rom.test_cards import TestCard, example_pewee_1, example_nrx_a6, Uncertainty


# ---------------------------------------------------------------------------
# Result container for the whole engine evaluation
# ---------------------------------------------------------------------------
@dataclass
class EngineResult:
    card: Optional[TestCard]
    channel: ChannelResult
    nozzle: NozzleResult
    cycle: CycleResult
    mass: MassBreakdown
    # Convenience scalars
    power_MW: float = 0.0
    thrust_kN: float = 0.0
    Isp_s: float = 0.0
    T_exit_K: float = 0.0
    engine_dry_kg: float = 0.0
    thrust_to_weight: float = 0.0


# ---------------------------------------------------------------------------
# Mapping from a test card (or synthetic inputs) to ROM inputs
# ---------------------------------------------------------------------------
def card_to_channel_inputs(
    card: TestCard,
    op_index: int = 0,
    n_channels: int = 1000,          # typical order for a full core
    Dh: float = 0.0025,
    L: float = 0.89,
    peaking: float = 1.3,
    h_mult: float = 1.0,
    f_mult: float = 1.0,
) -> tuple[ChannelGeometry, OperatingPoint]:
    """
    Translate a TestCard operating point into ChannelGeometry + OperatingPoint.
    Many historic cards lack detailed channel dimensions; sensible defaults
    are supplied and can be overridden.
    """
    op_card = card.operating_points[op_index]
    power_W = op_card.power_MW.value * 1e6

    # Prefer card geometry when present
    L = card.geometry.heated_length_m or card.geometry.core_length_m or L
    Dh = card.geometry.channel_Dh_m or Dh
    if card.geometry.n_fuel_elements and card.geometry.n_channels_per_element:
        n_channels = (
            card.geometry.n_fuel_elements * card.geometry.n_channels_per_element
        )

    # Mass-flow: use card value if present, otherwise estimate from power
    # and a target ΔT (rough)
    if op_card.mdot_kg_s is not None:
        mdot = op_card.mdot_kg_s.value
    else:
        # Very rough: assume ~2000 K rise, cp ~ 15 kJ/kg-K → mdot ≈ P / (cp ΔT)
        mdot = power_W / (15000.0 * 2000.0)

    # Average linear heat rate per channel
    q_prime_avg = power_W / (n_channels * L)

    # Inlet pressure: card or default 6 MPa
    p_in = 6.0e6
    if op_card.chamber_pressure_Pa is not None:
        # Chamber pressure is at the exit; inlet is higher by the core Δp.
        # For a first guess we just set p_in a bit above chamber.
        p_in = op_card.chamber_pressure_Pa.value * 1.3

    geom = ChannelGeometry(L=L, Dh=Dh, n_channels=n_channels)
    op = OperatingPoint(
        mdot_total=mdot,
        Tb_in=300.0,
        p_in=p_in,
        q_prime_avg=q_prime_avg,
        power_peaking=peaking,
        h_mult=h_mult,
        f_mult=f_mult,
        use_dissociation=True,
    )
    return geom, op


def run_engine(
    geom: ChannelGeometry,
    op: OperatingPoint,
    nozzle_eps: float = 100.0,
    nozzle_eta: float = 0.96,
    core_volume: float = 0.15,
    card: Optional[TestCard] = None,
) -> EngineResult:
    """Full steady-state evaluation: channel → nozzle → cycle → mass."""
    # 1. Thermofluids
    ch_res = solve_channel(geom, op)
    if not ch_res.success:
        raise RuntimeError(f"Channel solve failed: {ch_res.message}")

    # 2. Nozzle (use channel exit as chamber state)
    chamber = ChamberState(
        Tc=ch_res.T_exit,
        Pc=ch_res.p[-1],
        mdot=op.mdot_total,
    )
    noz_geom = NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta)
    noz_res = evaluate_nozzle(chamber, noz_geom)

    # 3. Turbopump / hot-bleed balance (rough numbers)
    # Pump inlet ~ tank head; pump outlet a bit above core inlet
    cycle = balance_hot_bleed(
        mdot_total=op.mdot_total,
        Pc=ch_res.p[-1],
        Tc=ch_res.T_exit,
        p_pump_in=0.3e6,
        p_pump_out=op.p_in * 1.05,
        rho_pump_in=70.0,          # LH2 order-of-magnitude
    )

    # 4. Mass
    power_MW = ch_res.power_total / 1e6
    thrust_kN = (noz_res.thrust or 0.0) / 1000.0
    mass = estimate_mass(
        core_volume=core_volume,
        power_MW=power_MW,
        thrust_kN=max(thrust_kN, 1.0),
        chamber_pressure=ch_res.p[-1],
    )

    tw = 0.0
    if mass.engine_dry > 0 and noz_res.thrust:
        tw = noz_res.thrust / (mass.engine_dry * 9.80665)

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
    )


def print_report(res: EngineResult):
    """Human-readable summary."""
    print("=" * 72)
    if res.card:
        print(f"TEST CARD : {res.card.name}  ({res.card.id})")
        print(f"Reference : {res.card.reference}")
    else:
        print("SYNTHETIC / MANUAL OPERATING POINT")
    print("=" * 72)

    ch = res.channel
    print("\n--- Channel (thermofluids) ---")
    print(f"  Power (total)          : {res.power_MW:8.1f} MW")
    print(f"  Exit bulk temperature  : {ch.T_exit:8.1f} K")
    print(f"  Max wall temperature   : {ch.Tw_max:8.1f} K")
    print(f"  Pressure drop          : {ch.p_drop/1e6:8.3f} MPa")
    print(f"  Exit Mach              : {ch.M_exit:8.3f}")
    print(f"  Average density        : {ch.rho_avg:8.3f} kg/m³")

    print("\n--- Nozzle ---")
    print(f"  Isp (delivered)        : {res.Isp_s:8.1f} s")
    print(f"  Thrust                 : {res.thrust_kN:8.1f} kN"
          f"  ({res.thrust_kN*1000/4.448:.0f} lbf)")
    print(f"  c*                     : {res.nozzle.cstar:8.1f} m/s")

    print("\n--- Hot-bleed cycle ---")
    print(f"  Pump power             : {res.cycle.pump_power/1e6:8.2f} MW")
    print(f"  Bleed fraction         : {res.cycle.bleed_fraction:8.2%}")
    print(f"  Status                 : {res.cycle.message}")

    print("\n--- Mass ---")
    print(f"  Engine dry mass        : {res.engine_dry_kg:8.0f} kg")
    print(f"  Thrust / weight        : {res.thrust_to_weight:8.2f}")
    mb = res.mass
    print(f"    fuel                 : {mb.fuel:8.0f} kg")
    print(f"    moderator            : {mb.moderator:8.0f} kg")
    print(f"    pressure vessel      : {mb.pressure_vessel:8.0f} kg")
    print(f"    nozzle + TP + shield : {mb.nozzle + mb.turbopump + mb.shield:8.0f} kg")

    # Comparison against card (if measurements exist)
    if res.card and res.card.operating_points:
        op = res.card.operating_points[0]
        print("\n--- Comparison with test-card measurements ---")
        if op.T_exit_gas_K is not None:
            meas = op.T_exit_gas_K.value
            err = res.T_exit_K - meas
            print(f"  T_exit  model={res.T_exit_K:.0f} K   card={meas:.0f} K   "
                  f"Δ={err:+.0f} K")
        if op.power_MW is not None:
            print(f"  Power   model={res.power_MW:.1f} MW  card={op.power_MW.value:.1f} MW")
        if op.Isp_s is not None:
            print(f"  Isp     model={res.Isp_s:.0f} s    card={op.Isp_s.value:.0f} s")

    print("=" * 72)


# ---------------------------------------------------------------------------
# Neutronics integration notes (see also neutronics_stub.py)
# ---------------------------------------------------------------------------
NEUTRONICS_NOTES = """
How neutronics fits into the simulation pipeline
================================================

Current driver (level 0 – no neutronics yet)
--------------------------------------------
  power shape = prescribed cosine
  criticality = assumed (we simply impose the desired power)
  feedback   = none

Level 1 – steady-state power shape from diffusion (rxr.py or similar)
--------------------------------------------------------------------
  1. Run a fast 1-D / 2-D diffusion or nodal solve at the current
     temperature and density field → axial (and radial) power shape q'(x).
  2. Feed that shape into the channel solver instead of the cosine.
  3. Optionally iterate a few times until power shape and temperature
     field are consistent (Picard or loosely coupled).

Level 2 – reactivity feedback + criticality control
---------------------------------------------------
  From the channel solution compute:
      ρ_Doppler  ≈ α_T * (T_fuel_avg - T_ref)
      ρ_density  ≈ b_p * (ρ_avg - ρ_ref)          # already in ntp_stability_2
  Total feedback reactivity must be cancelled by control drums (or by
  a small power adjustment) to keep the reactor critical.
  The point-kinetics / inhour machinery in period_solver.py and the
  closed-loop transfer function in ntp_stability_2.py already implement
  the dynamic side of this.

Level 3 – full multiphysics ROM for Bayesian calibration
-------------------------------------------------------
  Uncertain parameters (heat-transfer multiplier, α_T, b_p, diffusion
  coefficients, …) are drawn from priors.
  For each historic test card the ROM is run and the likelihood of the
  observed T_exit, Δp, power, etc. is evaluated, including an explicit
  model-discrepancy term (Kennedy–O’Hagan).
  Posterior samples then drive rapid LEU/HALEU design exploration.

Practical recommendation
------------------------
  Keep the diffusion solver (rxr.py) as a separate, optional module that
  returns a power-shape callable.  The channel and nozzle stay exactly
  as they are; only the q_prime_func argument changes.  That preserves
  the clean separation needed for later Bayesian work.
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description="NTP ROM end-to-end driver")
    parser.add_argument(
        "--card",
        choices=["pewee", "nrx", "synthetic"],
        default="pewee",
        help="Which example card (or pure synthetic) to run",
    )
    parser.add_argument(
        "--notes",
        action="store_true",
        help="Print the neutronics integration notes and exit",
    )
    args = parser.parse_args(argv)

    if args.notes:
        print(NEUTRONICS_NOTES)
        return 0

    if args.card == "pewee":
        card = example_pewee_1()
        geom, op = card_to_channel_inputs(card, n_channels=402 * 19, L=0.89)
        # Pewee-scale power is already in the card; the mapping uses it.
        core_vol = 0.12
    elif args.card == "nrx":
        card = example_nrx_a6()
        geom, op = card_to_channel_inputs(card, n_channels=1500, L=0.89)
        core_vol = 0.25
    else:
        card = None
        geom = ChannelGeometry(L=0.89, Dh=0.0025, n_channels=1200)
        op = OperatingPoint(
            mdot_total=30.0,
            Tb_in=300.0,
            p_in=6.0e6,
            q_prime_avg=1.1e5,          # ~ 1.1e5 W/m * 1200 * 0.89 ≈ 120 MW
            power_peaking=1.25,
        )
        core_vol = 0.20

    res = run_engine(geom, op, core_volume=core_vol, card=card)
    print_report(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())
