#!/usr/bin/env python3
"""
NTP ROM v9 — CLI entry point

Historic mode (Finseth cards → residuals):
  python run_ntp_rom.py historic          # all Finseth cards
  python run_ntp_rom.py historic pewee-1
  python run_ntp_rom.py historic all
  python run_ntp_rom.py historic both

Prediction mode (DesignSpec → FoMs only):
  python run_ntp_rom.py predict --demo-haleu
  python run_ntp_rom.py predict path/to/design.json
  python run_ntp_rom.py predict --design-file path/to/design.json

Legacy (still works):
  python run_ntp_rom.py --card pewee-1

Batch outputs (written to --out-dir, default results/):
  all_results.csv
  thrust_vs_isp.png
  observables_parity.png   PRIMARY fidelity figure for calibration
  combined_comparison.png
  per-run CSV / profile plots

The physics path is identical in both modes (DesignSpec → solve_core → nozzle).

Historic aliases: pewee, pewee-1, nrx-a2..a6, nrx-est, phoebus-1a/1b/2a,
  xe-prime, kiwi-b4d/e, nf-1, rd-0410, both, all, synthetic
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ntp_rom.driver import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
