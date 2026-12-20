#!/usr/bin/env python3
"""
Bayesian calibration CLI for the NTP ROM v9.

Examples
--------
  # Fast approximate posterior (MAP + Laplace) — recommended first step
  python run_calibration.py --map

  # Full MCMC (slow: each step runs the ROM on every card)
  python run_calibration.py --walkers 24 --burn 100 --steps 250

  # Primary cards only
  python run_calibration.py --map --primary-only

Outputs (default calibration_results/)
--------------------------------------
  posterior_samples.npz / posterior_physical.csv
  calibration_summary.json   medians, CIs, sensitivity ranks
  predictive_historic.json   re-predictions of Finseth cards
  predictive_haleu.json      output distributions for example HALEU design
"""
from __future__ import annotations
import argparse
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser(description="NTP ROM Bayesian calibration")
    ap.add_argument("--map", action="store_true",
                    help="MAP + Laplace approximation (fast; good first pass)")
    ap.add_argument("--walkers", type=int, default=24)
    ap.add_argument("--burn", type=int, default=80)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--thin", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=str, default="calibration_results")
    ap.add_argument("--primary-only", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="tiny MCMC smoke test (not a real posterior)")
    args = ap.parse_args(argv)

    from ntp_rom.calibration import CalibrationConfig, run_calibration, run_map_laplace

    if args.map:
        cfg = CalibrationConfig(seed=args.seed, out_dir=args.out_dir,
                                include_secondary_cards=not args.primary_only)
        result = run_map_laplace(cfg, include_secondary=not args.primary_only)
    elif args.quick:
        cfg = CalibrationConfig(
            n_walkers=16, n_burn=4, n_steps=6, thin=1, seed=args.seed,
            out_dir=args.out_dir, include_secondary_cards=False,
        )
        print("[cal] QUICK MCMC — smoke only")
        result = run_calibration(cfg)
    else:
        cfg = CalibrationConfig(
            n_walkers=args.walkers, n_burn=args.burn, n_steps=args.steps,
            thin=args.thin, seed=args.seed, out_dir=args.out_dir,
            include_secondary_cards=not args.primary_only,
        )
        result = run_calibration(cfg)

    print("\n=== Calibration complete ===")
    print(f"Posterior draws: {len(result.samples_phys)}")
    print(f"Output dir:      {args.out_dir}")
    print("\nFor HALEU design trade space:")
    print("  • calibration_summary.json  → posterior on each input + Spearman sensitivity")
    print("  • predictive_haleu.json     → Isp_delivered, thrust, T_exit distributions")
    print("  • predictive_historic.json  → how well posterior re-fits Finseth cards")
    return 0


if __name__ == "__main__":
    sys.exit(main())
