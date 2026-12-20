"""
Calibration diagnostics plots for the NTP ROM Bayesian pipeline.

Figures written to the calibration output directory:
  1. posterior_marginals.png   — 1-D histograms of physical parameters
  2. predictive_historic.png   — ROM posterior vs Finseth (T_exit, T_ch, p_c)
  3. predictive_haleu.png      — HALEU FoM distributions under posterior
  4. sensitivity_heatmap.png   — Spearman rank |ρ| inputs → outputs
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _savefig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
# 1. Posterior marginals
# ---------------------------------------------------------------------------
def plot_posterior_marginals(
    samples_phys: List[Dict[str, float]],
    out_dir: Path,
    keys: Optional[List[str]] = None,
    filename: str = "posterior_marginals.png",
):
    if not samples_phys:
        return
    keys = keys or [
        "upstream_heating", "h_mult", "f_mult", "K_inlet", "bypass_scale",
        "sigma_T_exit", "sigma_T_ch", "sigma_P_MPa",
    ]
    keys = [k for k in keys if k in samples_phys[0]]
    n = len(keys)
    if n == 0:
        return
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.4 * ncols, 2.8 * nrows),
                             constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, k in zip(axes, keys):
        vals = np.array([s[k] for s in samples_phys if np.isfinite(s.get(k, np.nan))])
        if len(vals) < 2:
            ax.set_visible(False)
            continue
        ax.hist(vals, bins=min(30, max(8, len(vals) // 3)), color="#4C72B0",
                edgecolor="k", alpha=0.85)
        ax.axvline(np.median(vals), color="crimson", lw=1.5, label=f"median={np.median(vals):.3g}")
        ax.set_title(k, fontsize=10)
        ax.set_xlabel("value")
        ax.legend(fontsize=7, loc="best")
        ax.grid(True, alpha=0.3)
    for ax in axes[len(keys):]:
        ax.set_visible(False)
    fig.suptitle("Posterior marginals (physical parameters)", fontsize=12)
    _savefig(fig, out_dir / filename)


# ---------------------------------------------------------------------------
# 2. Historic predictive vs observed
# ---------------------------------------------------------------------------
def plot_predictive_historic(
    predictive_historic: List[Dict],
    observations: List[Any],
    out_dir: Path,
    filename: str = "predictive_historic.png",
):
    """
    For each observable, scatter posterior predictive median (± spread) vs card.
    """
    if not predictive_historic or not observations:
        return

    # Index observations by card_id
    obs_map = {}
    for o in observations:
        cid = getattr(o, "card_id", None) or (o.get("card_id") if isinstance(o, dict) else None)
        if cid:
            obs_map[cid] = o

    panels = [
        ("T_exit_K", "T_exit_K", "Fuel-exit T (K)"),
        ("T_chamber_K", "T_chamber_K", "Chamber T (K)"),
        ("P_chamber_MPa", "P_chamber_MPa", "Chamber P (MPa)"),
    ]

    # Aggregate draws per card
    by_card: Dict[str, List[Dict]] = {}
    for rec in predictive_historic:
        if rec.get("error"):
            continue
        cid = rec.get("card_id")
        if not cid:
            continue
        by_card.setdefault(cid, []).append(rec)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), constrained_layout=True)
    for ax, (obs_attr, pred_key, title) in zip(axes, panels):
        xs, ys, ylo, yhi, labels = [], [], [], [], []
        for cid, draws in sorted(by_card.items()):
            ob = obs_map.get(cid)
            if ob is None:
                continue
            if hasattr(ob, obs_attr):
                x = getattr(ob, obs_attr)
            else:
                x = ob.get(obs_attr) if isinstance(ob, dict) else None
            if x is None:
                continue
            vals = np.array([d[pred_key] for d in draws
                             if pred_key in d and np.isfinite(d[pred_key])], float)
            if len(vals) == 0:
                continue
            xs.append(float(x))
            ys.append(float(np.median(vals)))
            ylo.append(float(np.percentile(vals, 5)))
            yhi.append(float(np.percentile(vals, 95)))
            labels.append(cid)

        if not xs:
            ax.set_title(title + " (no data)")
            continue
        xs, ys, ylo, yhi = map(np.array, (xs, ys, ylo, yhi))
        yerr = np.vstack([ys - ylo, yhi - ys])
        ax.errorbar(xs, ys, yerr=yerr, fmt="o", color="#2ca02c", ecolor="#555",
                    capsize=3, ms=6, label="posterior median ± 90%")
        lo = min(xs.min(), ys.min())
        hi = max(xs.max(), ys.max())
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, "k--", lw=1, alpha=0.7, label="1:1")
        for x, y, lab in zip(xs, ys, labels):
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 3),
                        fontsize=6.5)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Card (Finseth)")
        ax.set_ylabel("ROM posterior predictive")
        ax.set_title(title)
        ax.grid(True, alpha=0.35)
        ax.legend(fontsize=7, loc="best")

    fig.suptitle("Posterior predictive vs Finseth observations", fontsize=12)
    _savefig(fig, out_dir / filename)


# ---------------------------------------------------------------------------
# 3. HALEU predictive distributions
# ---------------------------------------------------------------------------
def plot_predictive_haleu(
    predictive_haleu: List[Dict],
    out_dir: Path,
    filename: str = "predictive_haleu.png",
):
    ok = [r for r in predictive_haleu if "error" not in r]
    if not ok:
        return
    keys = [
        ("Isp_delivered_s", "Delivered Isp (s)"),
        ("thrust_kN", "Vacuum thrust (kN)"),
        ("T_exit_K", "Fuel-exit T (K)"),
        ("P_chamber_MPa", "Chamber P (MPa)"),
    ]
    keys = [(k, lab) for k, lab in keys if any(k in r and np.isfinite(r[k]) for r in ok)]
    if not keys:
        return
    n = len(keys)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.6), constrained_layout=True)
    if n == 1:
        axes = [axes]
    for ax, (k, lab) in zip(axes, keys):
        vals = np.array([r[k] for r in ok if np.isfinite(r.get(k, np.nan))], float)
        ax.hist(vals, bins=min(25, max(6, len(vals) // 2)), color="#dd8452",
                edgecolor="k", alpha=0.9)
        med = np.median(vals)
        p05, p95 = np.percentile(vals, [5, 95])
        ax.axvline(med, color="k", lw=1.6, label=f"median={med:.1f}")
        ax.axvline(p05, color="#555", ls="--", lw=1, label=f"90% [{p05:.1f}, {p95:.1f}]")
        ax.axvline(p95, color="#555", ls="--", lw=1)
        ax.set_xlabel(lab)
        ax.set_ylabel("counts")
        ax.set_title(lab)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    fig.suptitle("HALEU design — posterior predictive FoMs", fontsize=12)
    _savefig(fig, out_dir / filename)


# ---------------------------------------------------------------------------
# 4. Sensitivity heatmap
# ---------------------------------------------------------------------------
def plot_sensitivity(
    sensitivity: Dict[str, Dict[str, float]],
    out_dir: Path,
    filename: str = "sensitivity_heatmap.png",
):
    if not sensitivity:
        return
    outputs = list(sensitivity.keys())
    inputs = list(next(iter(sensitivity.values())).keys()) if outputs else []
    if not outputs or not inputs:
        return
    mat = np.array([[sensitivity[o].get(i, np.nan) for i in inputs] for o in outputs],
                   dtype=float)
    fig, ax = plt.subplots(figsize=(1.4 * len(inputs) + 2.5, 1.1 * len(outputs) + 2.0),
                           constrained_layout=True)
    vmax = np.nanmax(np.abs(mat)) if np.any(np.isfinite(mat)) else 1.0
    vmax = max(vmax, 0.1)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(inputs)))
    ax.set_yticks(range(len(outputs)))
    ax.set_xticklabels(inputs, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(outputs, fontsize=9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8,
                        color="k" if abs(v) < 0.6 * vmax else "w")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Spearman ρ")
    ax.set_title("Input → output sensitivity (HALEU posterior draws)")
    _savefig(fig, out_dir / filename)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def make_all_calibration_plots(result, out_dir: Optional[Path] = None):
    """
    Generate the full calibration figure set from a CalibrationResult
    (or any object with the same attribute names).
    """
    out = Path(out_dir or getattr(result.config, "out_dir", "calibration_results"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"[cal] Writing plots → {out}/")
    plot_posterior_marginals(result.samples_phys, out)
    plot_predictive_historic(
        result.predictive_historic, result.observations, out)
    plot_predictive_haleu(result.predictive_haleu, out)
    plot_sensitivity(result.sensitivity, out)
