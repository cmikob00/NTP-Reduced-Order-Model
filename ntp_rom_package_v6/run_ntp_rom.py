#!/usr/bin/env python3
"""Simple launcher:  python run_ntp_rom.py pewee|nrx|both|synthetic"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from ntp_rom.driver import main
if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = ["--card", "pewee"]
    elif args[0] in ("pewee", "nrx", "synthetic", "both", "notes"):
        args = ["--notes"] if args[0] == "notes" else ["--card", args[0]]
    sys.exit(main(args))
