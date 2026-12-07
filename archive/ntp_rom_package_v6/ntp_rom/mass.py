"""
Parametric NTP engine dry-mass model
====================================
Keeps track of the major mass contributors so that specific power,
thrust-to-weight, and vehicle-level trades can be performed.

This is *not* a detailed CAD-derived mass statement.  It is a transparent
scaling model driven by a few physical parameters (power, thrust class,
core size, enrichment-driven fuel loading, etc.).  All coefficients are
exposed so they can be adjusted or calibrated later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np


@dataclass
class MassBreakdown:
    fuel: float = 0.0
    moderator: float = 0.0
    reflector_control: float = 0.0
    support_structure: float = 0.0
    pressure_vessel: float = 0.0
    nozzle: float = 0.0
    turbopump: float = 0.0
    shield: float = 0.0          # internal / shadow shield (engine-mounted)
    misc: float = 0.0            # piping, valves, instrumentation, residual
    # Totals
    reactor: float = 0.0         # fuel+mod+refl+support
    engine_dry: float = 0.0      # everything above

    def as_dict(self) -> Dict[str, float]:
        return {
            "fuel": self.fuel,
            "moderator": self.moderator,
            "reflector_control": self.reflector_control,
            "support_structure": self.support_structure,
            "pressure_vessel": self.pressure_vessel,
            "nozzle": self.nozzle,
            "turbopump": self.turbopump,
            "shield": self.shield,
            "misc": self.misc,
            "reactor": self.reactor,
            "engine_dry": self.engine_dry,
        }


@dataclass
class MassModelParams:
    # Fuel / core
    fuel_density: float = 6000.0          # kg/m³ (CERMET / carbide order)
    fuel_volume_fraction: float = 0.35    # of core volume
    # Moderator (for moderated concepts; set low for pure fast)
    moderator_density: float = 1800.0     # kg/m³ (graphite / ZrH approx)
    moderator_volume_fraction: float = 0.40
    # Scaling exponents / coefficients (very approximate)
    pv_coeff: float = 0.015               # pressure vessel mass ~ coeff * P * V
    nozzle_mass_per_kN: float = 0.8       # kg per kN of thrust (large expansion)
    tp_mass_per_MW: float = 25.0          # turbopump kg per MW shaft power
    shield_mass_frac: float = 0.12        # of reactor mass (internal shield)
    misc_frac: float = 0.08               # of everything else
    # Structural overhead on core
    support_frac: float = 0.25            # relative to fuel+moderator


def estimate_mass(
    core_volume: float,                   # m³
    power_MW: float,
    thrust_kN: float,
    chamber_pressure: float,              # Pa
    params: Optional[MassModelParams] = None,
    overrides: Optional[Dict[str, float]] = None,
) -> MassBreakdown:
    """
    Return a MassBreakdown.  Any key in `overrides` replaces the computed value.
    """
    if params is None:
        params = MassModelParams()

    fuel = core_volume * params.fuel_volume_fraction * params.fuel_density
    mod = core_volume * params.moderator_volume_fraction * params.moderator_density
    support = (fuel + mod) * params.support_frac
    reflector = 0.35 * (fuel + mod)       # rough

    reactor = fuel + mod + support + reflector

    # Pressure vessel: crude P*V scaling
    pv = params.pv_coeff * (chamber_pressure / 1e6) * core_volume * 1000.0

    nozzle = params.nozzle_mass_per_kN * thrust_kN
    # Shaft power roughly 3–6 % of thermal for hot-bleed; use 4 % as placeholder
    shaft_MW = 0.04 * power_MW
    turbopump = params.tp_mass_per_MW * shaft_MW

    shield = params.shield_mass_frac * reactor
    subtotal = reactor + pv + nozzle + turbopump + shield
    misc = params.misc_frac * subtotal

    engine = subtotal + misc

    mb = MassBreakdown(
        fuel=fuel,
        moderator=mod,
        reflector_control=reflector,
        support_structure=support,
        pressure_vessel=pv,
        nozzle=nozzle,
        turbopump=turbopump,
        shield=shield,
        misc=misc,
        reactor=reactor,
        engine_dry=engine,
    )

    if overrides:
        for k, v in overrides.items():
            if hasattr(mb, k):
                setattr(mb, k, float(v))
        # recompute totals
        mb.reactor = mb.fuel + mb.moderator + mb.reflector_control + mb.support_structure
        mb.engine_dry = (
            mb.reactor + mb.pressure_vessel + mb.nozzle
            + mb.turbopump + mb.shield + mb.misc
        )

    return mb


def demo():
    # Rough 500 MWth / 25 klbf class (Pewee-ish)
    mb = estimate_mass(
        core_volume=0.15,          # m³
        power_MW=500.0,
        thrust_kN=110.0,           # ~25 klbf
        chamber_pressure=3.5e6,
    )
    print("=== Mass estimate demo (500 MWth class) ===")
    for k, v in mb.as_dict().items():
        print(f"  {k:20s}: {v:8.1f} kg")


if __name__ == "__main__":
    demo()
