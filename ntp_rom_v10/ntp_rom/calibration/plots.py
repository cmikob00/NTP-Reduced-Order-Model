"""
Calibration figures  (v10)
=========================
  posterior_vs_prior.png       marginal posterior (histogram) over the prior (line)
  predictive_parity.png        observed vs ROM posterior predictive (90 % bars),
                               fitted / screened / hold-out cards distinguished
  loo_zscores.png              leave-one-card-out standardised residuals
  linearisation_check.png      nonlinear ROM mean vs linearised mean
  design_heu_vs_haleu.png      posterior predictive of the HALEU design and HEU twin
  sobol_haleu.png              first-order and total Sobol indices (HALEU design)
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .parameters import SAMPLED

ROLE_STYLE = {"fit": ("o", "#1f4e79"), "screened": ("s", "#c0392b"), "hold-out": ("D", "#e67e22")}
OBS_UNITS = {"T_exit_K": "K", "T_chamber_K": "K", "P_chamber_MPa": "MPa"}


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def plot_posterior_vs_prior(chain, out):
    n = len(SAMPLED)
    ncol = 4
    fig, axes = plt.subplots(int(np.ceil(n / ncol)), ncol, figsize=(15, 9), constrained_layout=True)
    for ax in axes.ravel()[n:]:
        ax.set_visible(False)
    for ax, j, p in zip(axes.ravel(), range(n), SAMPLED):
        x = chain[:, j]
        if p.transform == "logistic":
            phys = (lambda v: 1.0 / (1.0 + np.exp(-v)))
        else:
            phys = (lambda v: np.exp(v)) if p.transform == "exp" else (lambda v: v)
        ax.hist(phys(x), bins=40, density=True, color="#4C72B0", alpha=0.8, label="posterior")
        grid = np.linspace(p.mean - 3.5 * p.sd, p.mean + 3.5 * p.sd, 300)
        pdf = np.exp(-0.5 * ((grid - p.mean) / p.sd) ** 2) / (p.sd * np.sqrt(2 * np.pi))
        if p.transform == "exp":
            ax.plot(np.exp(grid), pdf / np.exp(grid), "k--", lw=1.2, label="prior")
            ax.set_xlim(np.exp(p.mean - 3 * p.sd), np.exp(p.mean + 3 * p.sd))
        elif p.transform == "logistic":
            q = 1.0 / (1.0 + np.exp(-grid))
            ax.plot(q, pdf / (q * (1 - q)), "k--", lw=1.2, label="prior")
            ax.set_xlim(0, 1)
        else:
            ax.plot(grid, pdf, "k--", lw=1.2, label="prior")
        name = p.name.replace("ln_", "") if p.transform == "exp" else \
            ("rho_disc" if p.transform == "logistic" else p.name)
        ax.set_title(f"{name}\nsd ratio post/prior = {np.std(x)/p.sd:.2f}", fontsize=9)
        ax.legend(fontsize=7)
    fig.suptitle("Posterior (bars) vs prior (dashed); sd ratio < 1 means the data are informative")
    _save(fig, out / "posterior_vs_prior.png")


def plot_parity(ppc, out):
    tab = ppc["table"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    for ax, nm in zip(axes, OBS_UNITS):
        rows = [r for r in tab if r["observable"] == nm]
        if not rows:
            ax.set_visible(False)
            continue
        lo = min(min(r["observed"], r["pred_p05"]) for r in rows)
        hi = max(max(r["observed"], r["pred_p95"]) for r in rows)
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k:", lw=1)
        for role, (mk, c) in ROLE_STYLE.items():
            rr = [r for r in rows if r["role"] == role]
            if not rr:
                continue
            for cens in (False, True):
                r2 = [r for r in rr if bool(r.get("censored", False)) == cens]
                if not r2:
                    continue
                x = np.array([r["observed"] for r in r2]); y = np.array([r["rom_mean"] for r in r2])
                yl = np.clip(y - np.array([r["pred_p05"] for r in r2]), 0, None)
                yh = np.clip(np.array([r["pred_p95"] for r in r2]) - y, 0, None)
                ax.errorbar(x, y, yerr=[yl, yh], fmt=(">" if cens else mk), color=c, ms=6, capsize=3,
                            mfc=("none" if cens else c),
                            label=role + (" (censored: obs is a lower bound)" if cens else ""))
            seen = set()
            for r in rr:
                lab = r["card_id"]
                if lab in seen and r["role"] == "fit":
                    continue
                seen.add(lab)
                ax.annotate(lab, (r["observed"], r["rom_mean"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        cov = np.mean([r["inside_90"] for r in rows if r["role"] == "fit"]) if any(
            r["role"] == "fit" for r in rows) else float("nan")
        ax.set(xlabel=f"observed {nm} [{OBS_UNITS[nm]}]", ylabel="ROM posterior predictive",
               title=f"{nm}: 90 % coverage (fit) = {cov:.0%}")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    _save(fig, out / "predictive_parity.png")


def plot_loo(loo, out):
    fig, ax = plt.subplots(figsize=(16, 5), constrained_layout=True)
    labels, zs, cols = [], [], []
    cmap = {"T_exit_K": "#1f77b4", "T_chamber_K": "#2ca02c", "P_chamber_MPa": "#9467bd"}
    for r in loo:
        keys = r.get("keys", [r["card_id"]] * len(r["names"]))
        for nm, z, key in zip(r["names"], r["z"], keys):
            if z is None or not np.isfinite(z):
                continue                                   # censored value
            labels.append(f"{key}\n{nm.split('_')[0]}{'_'+nm.split('_')[1] if nm.startswith('T_') else ''}")
            zs.append(z); cols.append(cmap[nm])
    ax.bar(range(len(zs)), zs, color=cols)
    for y in (-2, 2):
        ax.axhline(y, color="k", ls=":", lw=1)
    ax.set_xticks(range(len(zs)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_ylabel("LOO z = (obs - pred) / sd")
    ax.set_title("Leave-one-REACTOR-out predictive check (|z| < 2 expected for ~95 %)")
    _save(fig, out / "loo_zscores.png")


def plot_linearisation(ppc, out):
    rows = [r for r in ppc["table"] if r["role"] == "fit" and np.isfinite(r["linearised_mean"])]
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for ax, nm in zip(axes, OBS_UNITS):
        rr = [r for r in rows if r["observable"] == nm]
        if not rr:
            ax.set_visible(False); continue
        x = np.array([r["linearised_mean"] for r in rr]); y = np.array([r["rom_mean"] for r in rr])
        ax.plot(x, y, "o", color="#1f4e79")
        lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([lo, hi], [lo, hi], "k:")
        ax.set(xlabel=f"linearised (conditional) mean {nm}", ylabel="nonlinear ROM posterior mean",
               title=f"max |diff| = {np.max(np.abs(x-y)):.3g} {OBS_UNITS[nm]}")
        ax.grid(alpha=0.3)
    _save(fig, out / "linearisation_check.png")


def plot_design(design, out):
    keys = ["Isp_delivered_s", "thrust_kN", "T_fuel_max_K", "T_chamber_K", "k_eff0",
            "alpha_fuel_pcm_K", "alpha_H2_pcm_per_kgm3", "f238", "upstream_fraction"]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), constrained_layout=True)
    colors = ["#c0392b", "#1f4e79"]
    for ax, k in zip(axes.ravel(), keys):
        for (nm, d), c in zip(design.items(), colors):
            v = np.array([s.get(k, np.nan) for s in d["samples"]], float)
            v = v[np.isfinite(v)]
            if len(v):
                ax.hist(v, bins=15, alpha=0.6, color=c, label=f"{nm.split('_')[-1]}: {np.mean(v):.4g}±{np.std(v):.2g}")
        ax.set_title(k, fontsize=9); ax.legend(fontsize=7)
    fig.suptitle("Posterior predictive of the design point: HALEU vs HEU twin (same core)")
    _save(fig, out / "design_heu_vs_haleu.png")


def plot_sobol(sob, out):
    idx = sob["indices"]
    outs = list(idx)
    names = sob["inputs"]
    fig, axes = plt.subplots(1, len(outs), figsize=(3.6 * len(outs), 4.5), constrained_layout=True,
                             sharey=True)
    for ax, o in zip(np.atleast_1d(axes), outs):
        S1 = [max(idx[o]["S1"][n], 0) for n in names]
        ST = [max(idx[o]["ST"][n], 0) for n in names]
        y = np.arange(len(names))
        ax.barh(y + 0.2, ST, 0.4, color="#9ecae1", label="total S_T")
        ax.barh(y - 0.2, S1, 0.4, color="#08519c", label="first-order S_1")
        ax.set_yticks(y); ax.set_yticklabels([n.replace("ln_", "") for n in names], fontsize=8)
        ax.set_title(f"{o}\nsd = {idx[o]['sd']:.3g}", fontsize=9); ax.set_xlim(0, 1.05)
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle(f"Sobol indices, HALEU design (N = {sob['N']}, {sob['n_runs']} ROM runs)")
    _save(fig, out / "sobol_haleu.png")


def make_all(result, chain, out: Path):
    out = Path(out)
    plot_posterior_vs_prior(chain, out)
    plot_parity(result["ppc"], out)
    plot_loo(result["loo"], out)
    plot_linearisation(result["ppc"], out)
    if "design" in result:
        plot_design(result["design"], out)
    if "sobol" in result:
        plot_sobol(result["sobol"], out)
