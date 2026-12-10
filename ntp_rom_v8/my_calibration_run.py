#!/usr/bin/env python3
"""
my_calibration_run.py -- example driver for ntp_rom.calibration
===============================================================
Place this file in the project root (the folder that CONTAINS ntp_rom/), next to
run_ntp_rom.py, and run it from there:

    python my_calibration_run.py                              # Pewee-1 + NRX-A6, defaults
    python my_calibration_run.py --cards pewee-1 nrx-a6 phoebus-1b --weights 1 1 0.5
    python my_calibration_run.py --card-file mycard.json --sens-only
    python my_calibration_run.py --params f_mult upstream_heating_fraction hot_flow_factor \
                                 --radial-peaking 1.08 --iters 6000 --disc 0.02

Steps
  1. Build one ROMCase per (card, operating point), with a relevance weight.
  2. Identifiability check: normalised sensitivities + Fisher eigenvalues.
     Parameters the data cannot constrain are reported (and left out of sampling
     unless you pass --keep-unidentifiable).
  3. Adaptive-Metropolis sampling of the posterior.
  4. Posterior summary, posterior-predictive check against the card values,
     and saved chain / plots in --out-dir.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from ntp_rom import calibration as cb
from ntp_rom.test_cards import load_by_name, load_card

# Default prior ranges (edit freely).  name -> (lo, hi, prior, nominal)
PRIORS = {
    "h_mult":                    (0.6, 1.6, "loguniform", 1.0),
    "f_mult":                    (0.6, 2.5, "loguniform", 1.0),
    "K_inlet":                   (0.0, 30.0, "uniform", 2.0),
    "ht_exponent":               (0.3, 0.8, "uniform", 0.55),
    "upstream_heating_fraction": (0.0, 0.12, "uniform", 0.04),
    "radial_peaking":            (1.0, 1.3, "uniform", 1.08),
    "hot_flow_factor":           (0.95, 1.3, "uniform", 1.05),
    "k_fuel":                    (15.0, 80.0, "loguniform", 35.0),
    "alpha_T":                   (-8e-5, 0.0, "uniform", -3e-5),
}


def build_cases(args):
    cards = []
    if args.card_file:
        cards += [load_card(p) for p in args.card_file]
    else:
        cards += [load_by_name(n) for n in args.cards]
    weights = args.weights or [1.0] * len(cards)
    if len(weights) != len(cards):
        sys.exit("--weights must have one value per card")
    kw = {}
    if args.radial_peaking is not None:
        kw["radial_peaking"] = args.radial_peaking
    cases = []
    for card, w in zip(cards, weights):
        ops = range(len(card.operating_points)) if args.all_ops else [0]
        for oi in ops:
            case = cb.ROMCase(card, oi, w, base_kwargs=dict(kw))
            if len(case.names) == 0:
                print(f"  skip {card.id} op{oi}: no usable observables on the card")
                continue
            print(f"  case {card.id} op{oi}  weight {w:g}  observables: {', '.join(case.names)}")
            cases.append(case)
    if not cases:
        sys.exit("no usable cases")
    return cases


def identifiability(cal, tol_sens=1e-3):
    """Print the sensitivity table; return names of parameters with a usable signal."""
    rows, S, eig, _ = cb.local_sensitivities(cal)
    pn = [p.name for p in cal.params]
    print("\nNormalised sensitivities  (dY/Y)/(dtheta/theta)")
    print(f"  {'case:observable':32s}" + "".join(f"{n[:14]:>16s}" for n in pn))
    for (ci, obs), r in zip(rows, S):
        label = f"{cal.cases[ci].card.id}:{obs}"
        print(f"  {label:32s}" + "".join(f"{v:16.4f}" for v in r))
    # a parameter is 'seen' if some observable moves by more than tol_sens per unit relative change,
    # measured in units of that observable's error
    seen = []
    for j, n in enumerate(pn):
        rel_sig = [c.sigma[k] / abs(c.y[k]) for c in cal.cases for k in range(len(c.names))]
        z = np.max(np.abs(S[:, j]) / np.array(rel_sig))
        ok = z > 0.5 and np.max(np.abs(S[:, j])) > tol_sens
        seen.append(ok)
        print(f"  {n:28s} max |S|/rel.sigma = {z:9.3g}   -> {'identifiable' if ok else 'NOT constrained by these data'}")
    print("  Fisher eigenvalues (sigma units):", " ".join(f"{e:.3g}" for e in eig))
    return [n for n, ok in zip(pn, seen) if ok]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cards", nargs="+", default=["pewee-1", "nrx-a6"], help="card aliases")
    ap.add_argument("--card-file", nargs="+", default=[], help="JSON card files (override --cards)")
    ap.add_argument("--weights", nargs="+", type=float, default=None, help="relevance weight per card")
    ap.add_argument("--all-ops", action="store_true", help="use every operating point of each card")
    ap.add_argument("--params", nargs="+", default=["f_mult", "upstream_heating_fraction"],
                    help=f"parameters to infer; choose from: {', '.join(PRIORS)}")
    ap.add_argument("--radial-peaking", type=float, default=None, help="fixed hot-channel radial peaking")
    ap.add_argument("--disc", type=float, default=0.0,
                    help="discrepancy: HalfNormal scale as a fraction of each observable (0 = none)")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--burn", type=float, default=0.3, help="burn-in fraction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sens-only", action="store_true", help="stop after the identifiability report")
    ap.add_argument("--keep-unidentifiable", action="store_true")
    ap.add_argument("--out-dir", default="calibration_results")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    print("Building cases:")
    cases = build_cases(args)

    unknown = [n for n in args.params if n not in PRIORS]
    if unknown:
        sys.exit(f"unknown parameter(s) {unknown}; choose from {list(PRIORS)}")
    params = [cb.Param(n, *PRIORS[n][:3], PRIORS[n][3]) for n in args.params]

    disc = None
    if args.disc > 0:
        obs = sorted({n for c in cases for n in c.names})
        ref = {n: np.mean([c.y[c.names.index(n)] for c in cases if n in c.names]) for n in obs}
        disc = {n: args.disc * abs(ref[n]) for n in obs}

    cal = cb.Calibrator(cases, params, discrepancy_scale=disc)
    ok = identifiability(cal)
    if args.sens_only:
        return 0

    if not args.keep_unidentifiable and len(ok) < len(params):
        dropped = [p.name for p in params if p.name not in ok]
        print(f"\nHolding at nominal (not sampled): {dropped}")
        fixed = {p.name: p.x0() for p in params if p.name in dropped}
        params = [p for p in params if p.name in ok]
        if not params:
            sys.exit("no identifiable parameters with these data/observables")
        cal = _with_fixed(cb.Calibrator(cases, params, discrepancy_scale=disc), fixed)

    x0 = cal.x0()
    lp0 = cal.log_posterior(x0)
    if not np.isfinite(lp0):
        sys.exit("log-posterior is -inf at the nominal point (check priors / card data)")
    cov0 = np.diag([(0.05 * max(abs(v), 1e-3)) ** 2 for v in x0])
    print(f"\nSampling {len(x0)} parameters {cal.names} for {args.iters} iterations ...")
    chain, lp, acc = cb.adaptive_metropolis(cal.log_posterior, x0, n_iter=args.iters,
                                            adapt_start=max(100, args.iters // 10), cov0=cov0,
                                            seed=args.seed)
    nb = int(args.burn * args.iters)
    post = chain[nb:]
    print(f"acceptance {acc:.2f}   failed solves {cal.n_fail}")

    print("\nPosterior summary (after burn-in)")
    print(f"  {'parameter':28s}{'mean':>12s}{'sd':>12s}{'5%':>12s}{'50%':>12s}{'95%':>12s}")
    for j, n in enumerate(cal.names):
        q = np.percentile(post[:, j], [5, 50, 95])
        print(f"  {n:28s}{post[:, j].mean():12.4g}{post[:, j].std():12.3g}{q[0]:12.4g}{q[1]:12.4g}{q[2]:12.4g}")
    if post.shape[1] > 1:
        print("  correlation matrix:\n", np.array2string(np.corrcoef(post.T), precision=2, prefix="    "))

    # posterior predictive at the posterior mean vs card values
    pred = cal.predict(post.mean(0))
    print("\nPosterior-mean prediction vs card")
    for c, m in zip(cal.cases, pred):
        for n, y, s in zip(c.names, c.y, c.sigma):
            print(f"  {c.card.id[:15]:16s}{n:15s} card {y:12.5g}   model {m[n]:12.5g}   ({(m[n] - y) / s:+6.2f} sigma)")

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(os.path.join(args.out_dir, "chain.npz"), chain=chain, logp=lp, names=np.array(cal.names),
             burn=nb)
    np.savetxt(os.path.join(args.out_dir, "chain.csv"), chain, delimiter=",",
               header=",".join(cal.names), comments="")
    print(f"\nsaved chain to {args.out_dir}/chain.npz and chain.csv")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            d = len(cal.names)
            fig, ax = plt.subplots(d, 2, figsize=(10, 2.4 * d), squeeze=False)
            for j, n in enumerate(cal.names):
                ax[j, 0].plot(chain[:, j], lw=0.6)
                ax[j, 0].axvline(nb, color="r", ls="--", lw=0.8)
                ax[j, 0].set_ylabel(n)
                ax[j, 1].hist(post[:, j], bins=40, color="C0", alpha=0.8)
            ax[0, 0].set_title("trace (red = burn-in end)")
            ax[0, 1].set_title("posterior")
            fig.tight_layout()
            fig.savefig(os.path.join(args.out_dir, "posterior.png"), dpi=130)
            print(f"saved {args.out_dir}/posterior.png")
        except Exception as e:                                  # plotting is optional
            print("plot skipped:", e)
    return 0


def _with_fixed(cal, fixed):
    """Hold un-sampled parameters at nominal values inside every ROM evaluation."""
    for c in cal.cases:
        orig = c.evaluate
        def ev(theta, fuel=None, _o=orig, _f=dict(fixed)):
            return _o({**_f, **theta}, fuel)
        c.evaluate = ev
    return cal


if __name__ == "__main__":
    sys.exit(main())
