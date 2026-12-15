#!/usr/bin/env python3
"""Simple launcher:  python run_ntp_rom.py <card> [driver options]
                    python run_ntp_rom.py notes
                    python run_ntp_rom.py list

Any extra arguments (e.g. --no-plot, --out-dir, --flow-model frozen) are passed
through to the driver.

Supported <card> values (aliases in parentheses):
  pewee-1   (pewee)
  nrx-a6    (nrx)
  nrx-a5
  nrx-a3
  nrx-a2
  phoebus-2a (phoebus2a)
  phoebus-1b (phoebus1b)
  xe-prime  (xeprime, xe)
  kiwi-b4e  (kiwi)
  kiwi-b4d
  nf-1      (nf1, nuclear-furnace)
  synthetic
  both          # pewee + nrx-a6 (legacy)
  all           # every historical card

Batch outputs (written to --out-dir, default results/):
  all_results.csv      one row per run (ROM + card values + residuals + test_class)
  thrust_vs_isp.png    thrust vs Isp — dual ROM Isp values (overview; kept for context)
                       Large markers = ROM *delivered* Isp (F/mdot/g0, first-principles)
                       + markers     = ROM *Finseth* Isp (17.17√T_exit)
                       Grey squares  = card Finseth Isp (dashed = Finseth residual)
  observables_parity.png   PRIMARY fidelity figure for calibration
                       Parity panels (ROM vs card, 1:1 line):
                         T_exit, T_chamber, P_chamber, power, mdot
                       (Finseth Isp ≡ T_exit information — not a separate panel)
  combined_comparison.png   (when >1 card) temperature residual bars
  <tag>_summary.csv / _profiles.csv / _profiles.png / _comparison.png  per run
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from ntp_rom.driver import main

# Short names accepted as the first positional argument
KNOWN = {
    "pewee", "pewee-1",
    "nrx", "nrx-a6", "nrx-a5", "nrx-a3", "nrx-a2", "nrx-est", "nrx/est",
    "phoebus-2a", "phoebus2a", "phoebus-1b", "phoebus1b",
    "phoebus-1a", "phoebus1a",
    "xe-prime", "xeprime", "xe",
    "kiwi-b4e", "kiwi-b4d", "kiwi",
    "nf-1", "nf1", "nuclear-furnace",
    "rd-0410", "rd0410", "11b91",
    "synthetic", "both", "all", "notes", "list",
}

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = ["--card", "pewee"]
    elif args[0] in KNOWN:
        first = args[0]
        rest = args[1:]
        if first == "notes":
            args = ["--notes"] + rest
        elif first == "list":
            args = ["--list-cards"] + rest
        elif first == "both":
            args = ["--card", "both"] + rest
        elif first == "all":
            args = ["--card", "all"] + rest
        else:
            args = ["--card", first] + rest
    # else: pass through unchanged (user already used --card ...)
    sys.exit(main(args))
