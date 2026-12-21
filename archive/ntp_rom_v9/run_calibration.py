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

  Plots (always written when results exist):
  posterior_marginals.png    1-D histograms of calibrated parameters
  predictive_historic.png    posterior vs Finseth (T_exit, T_ch, p_c)
  predictive_haleu.png       HALEU FoM distributions under posterior
  sensitivity_heatmap.png    Spearman ρ: inputs → Isp, thrust, T_exit, p_c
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
    ap.add_argument("--no-plot", action="store_true",
                    help="skip figure generation")
    ap.add_argument("--plot-only", type=str, default=None, metavar="DIR",
                    help="regenerate plots from an existing results directory")
    args = ap.parse_args(argv)

    from ntp_rom.calibration import (
        CalibrationConfig, run_calibration, run_map_laplace,
        load_calibration_result, make_all_calibration_plots,
    )

    if args.plot_only:
        # Rebuild a minimal result-like object from saved files for plotting
        from pathlib import Path
        import json
        import numpy as np
        from types import SimpleNamespace
        d = Path(args.plot_only)
        meta = load_calibration_result(str(d))
        # physical samples from CSV if present
        samples_phys = []
        csv_path = d / "posterior_physical.csv"
        if csv_path.exists():
            import csv
            with open(csv_path) as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    samples_phys.append({k: float(v) for k, v in row.items()})
        pred_h, pred_u = [], []
        if (d / "predictive_historic.json").exists():
            pred_h = json.loads((d / "predictive_historic.json").read_text())
        if (d / "predictive_haleu.json").exists():
            pred_u = json.loads((d / "predictive_haleu.json").read_text())
        sens = meta.get("sensitivity", {})
        # Fake observation list from card ids in meta
        obs = [SimpleNamespace(
            card_id=c, T_exit_K=None, T_chamber_K=None, P_chamber_MPa=None
        ) for c in meta.get("cards", [])]
        # Fill obs from historic predictive medians if needed — plot uses obs for x-axis;
        # better to reload cards
        try:
            from ntp_rom.calibration.forward import build_observation_set
            obs = build_observation_set(include_secondary=True)
            # filter to cards that were in the run
            used = set(meta.get("cards", []))
            if used:
                obs = [o for o in obs if o.card_id in used]
        except Exception:
            pass
        result = SimpleNamespace(
            samples_phys=samples_phys,
            predictive_historic=pred_h,
            predictive_haleu=pred_u,
            sensitivity=sens,
            observations=obs,
            config=SimpleNamespace(out_dir=str(d)),
        )
        make_all_calibration_plots(result, d)
        print(f"Plots refreshed in {d}/")
        return 0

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

    if args.no_plot:
        print("[cal] --no-plot set; figures not generated (re-run with --plot-only DIR)")
    # else: plots already triggered inside result.save()

    print("\n=== Calibration complete ===")
    print(f"Posterior draws: {len(result.samples_phys)}")
    print(f"Output dir:      {args.out_dir}")
    print("\nFigures:")
    print("  posterior_marginals.png   parameter histograms")
    print("  predictive_historic.png   posterior vs Finseth")
    print("  predictive_haleu.png      HALEU FoM distributions")
    print("  sensitivity_heatmap.png   which inputs drive which outputs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
