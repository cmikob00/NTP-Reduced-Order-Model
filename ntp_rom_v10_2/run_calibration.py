#!/usr/bin/env python3
"""
Bayesian calibration CLI for the NTP ROM v10.2.

  python run_calibration.py                 # full run incl. figures (~40 min on 2 cores)
  python run_calibration.py --quick         # smoke test (~6 min): pipeline check, not a posterior
  python run_calibration.py --figures-only  # rebuild figures from an existing run (~6 min)
  python run_calibration.py --design designs/haleu_demo_540MW.json
  python run_calibration.py --workers 8     # more processes if you have the cores

Outputs (calibration_results/):
  figures/                  the interpretable figure set F01-F10 + FIGURES.md (captions):
                            the model, what the calibration learned, where it succeeds,
                            where it falls short.  Start here.
  diagnostics/              statistical diagnostics: posterior_vs_prior, predictive_parity,
                            loo_zscores, linearisation_check, design_heu_vs_haleu, sobol_haleu
  calibration_summary.json  posterior summaries, history, per-card latents, PPC, LOO,
                            design propagation, Sobol indices, linearisations
  posterior_samples.csv     MCMC samples of the 10 global / hyper / discrepancy parameters
"""
from __future__ import annotations
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def main(argv=None):
    ap = argparse.ArgumentParser(description="NTP ROM v10.2 hierarchical Bayesian calibration")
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
    ap.add_argument("--no-figures", action="store_true", help="skip the interpretable figure set")
    ap.add_argument("--figures-only", action="store_true",
                    help="rebuild figures/ from an existing calibration_summary.json in --out-dir")
    a = ap.parse_args(argv)
    if a.figures_only:
        from ntp_rom.calibration.figures import make_figures
        make_figures(a.out_dir, workers=a.workers or 2)
        return 0
    from ntp_rom.calibration import CalibrationConfig, run_calibration
    kw = dict(out_dir=a.out_dir, seed=a.seed, design_file=a.design,
              skip_design=a.no_design, skip_sobol=a.no_sobol, skip_figures=a.no_figures)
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
