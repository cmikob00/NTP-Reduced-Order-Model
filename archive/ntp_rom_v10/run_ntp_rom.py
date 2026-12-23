#!/usr/bin/env python3
"""
NTP ROM v10.1 — CLI entry point

  python run_ntp_rom.py selfcheck                     verification suite
  python run_ntp_rom.py list                          cards and operating points
  python run_ntp_rom.py historic all                  every Finseth card (blind, uncalibrated)
  python run_ntp_rom.py historic nrx-a6 --kinetics    one card + kinetics / period / Bode
  python run_ntp_rom.py historic pewee-1 --op all     every operating point of a card
  python run_ntp_rom.py predict designs/haleu_demo_540MW.json --kinetics
  python run_ntp_rom.py compare designs/haleu_demo_540MW.json --kinetics   (HEU vs HALEU twins)

Options: --h-mult --f-mult --bypass-area-ratio --p-in --upstream-heating --shape
         --nparam KEY=VAL (e.g. RI238=1.1, mu_gamma_scale=0.9, control=uniform)
         --out-dir results --no-plot
"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ntp_rom.driver import main

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
