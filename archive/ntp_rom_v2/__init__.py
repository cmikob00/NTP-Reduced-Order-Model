"""
NTP Reduced-Order Model package (work in progress)
=================================================
Modules:
  thermofluid       – improved 1-D channel model
  nozzle            – ideal + delivered Isp / thrust
  turbopump         – hot-bleed power balance
  mass              – parametric dry-mass breakdown
  test_cards        – Rover/NERVA historic data schema
  driver            – end-to-end steady-state evaluation
  neutronics_stub   – interface for power-shape & reactivity feedback
"""

from .thermofluid import (
    ChannelGeometry,
    OperatingPoint,
    ChannelResult,
    solve_channel,
)
from .nozzle import ChamberState, NozzleGeometry, evaluate_nozzle
from .turbopump import TurbopumpParams, balance_hot_bleed
from .mass import MassModelParams, estimate_mass
from .test_cards import TestCard, example_pewee_1, example_nrx_a6
from .driver import run_engine, print_report, card_to_channel_inputs

__all__ = [
    "ChannelGeometry",
    "OperatingPoint",
    "ChannelResult",
    "solve_channel",
    "ChamberState",
    "NozzleGeometry",
    "evaluate_nozzle",
    "TurbopumpParams",
    "balance_hot_bleed",
    "MassModelParams",
    "estimate_mass",
    "TestCard",
    "example_pewee_1",
    "example_nrx_a6",
    "run_engine",
    "print_report",
    "card_to_channel_inputs",
]
