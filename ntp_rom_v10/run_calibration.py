#!/usr/bin/env python3
"""
Bayesian calibration CLI for the NTP ROM v10.1.

  python run_calibration.py                 # full run (~30 min on 2 cores)
  python run_calibration.py --quick         # smoke test (~3 min): pipeline check, not a posterior
  python run_calibration.py --design designs/haleu_demo_540MW.json
  python run_calibration.py --workers 8     # more processes if you have the cores

Outputs (calibration_results/):
  calibration_summary.json  posterior summaries, history, per-card latents, PPC, LOO,
                            design propagation, Sobol indices, linearisations
  posterior_samples.csv     MCMC samples of the 10 global / hyper / discrepancy parameters
  posterior_vs_prior.png, predictive_parity.png, loo_zscores.png,
  linearisation_check.png, design_heu_vs_haleu.png, sobol_haleu.png
"""
from __future__ import annotations
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser(description="NTP ROM v10.1 hierarchical Bayesian calibration")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--outer", type=int, default=None, help="Gauss-Newton re-linearisations")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--design", type=str, default=None, help="DesignSpec JSON to propagate")
    ap.add_argument("--sobol-n", type=int, default=None, help="Sobol base sample size (power of 2)")
    ap.add_argument("--no-design", action="store_true")
    ap.add_argument("--no-sobol", action="store_true")
    ap.add_argument("--out-dir", default="calibration_results")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)
    from ntp_rom.calibration import CalibrationConfig, run_calibration
    kw = dict(out_dir=a.out_dir, seed=a.seed, design_file=a.design,
              skip_design=a.no_design, skip_sobol=a.no_sobol)
    if a.workers:
        kw["workers"] = a.workers
    cfg = CalibrationConfig.quick(**kw) if a.quick else CalibrationConfig(**kw)
    if a.outer:
        cfg.n_outer = a.outer
    if a.steps:
        cfg.n_steps = a.steps
    if a.sobol_n:
        cfg.sobol_N = a.sobol_n
    run_calibration(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
