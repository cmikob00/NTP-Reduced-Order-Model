#!/usr/bin/env python3
"""
Simple launcher for the NTP Reduced-Order Model
===============================================
Just run:

    python run_ntp_rom.py
    python run_ntp_rom.py pewee
    python run_ntp_rom.py nrx
    python run_ntp_rom.py synthetic
    python run_ntp_rom.py notes

No package installation or PYTHONPATH tricks required.
"""

from __future__ import annotations
import sys
import os

# Make sure the local ntp_rom package is importable
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ntp_rom.driver import main

if __name__ == "__main__":
    # Pass any command-line arguments straight through
    # Default to "pewee" if nothing is given
    args = sys.argv[1:]
    if not args:
        args = ["--card", "pewee"]
    elif args[0] in ("pewee", "nrx", "synthetic", "notes"):
        # Allow the short form: python run_ntp_rom.py pewee
        if args[0] == "notes":
            args = ["--notes"]
        else:
            args = ["--card", args[0]]
    sys.exit(main(args))
