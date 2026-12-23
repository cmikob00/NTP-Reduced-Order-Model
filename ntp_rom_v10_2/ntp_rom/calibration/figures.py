"""
Interpretable figures of a calibration run  (v10.2.1)
=====================================================
Produced by run_calibration.py at the end of every run (calibration_results/figures/),
or from an existing run with   python run_calibration.py --figures-only

The set tells one story for a broad technical audience, in physical units:

  The model
    F01_model_overview          Model structure and calibration workflow
    F02_model_solution          A full ROM solution (NRX-A6, posterior median)
  What the calibration learned
    F03_parameter_learning      Posterior vs. prior for the ten calibrated quantities
    F04_measurement_sensitivity Response of the measured values to each uncertain input
  Where it succeeds
    F05_fit_by_test             Prediction minus measurement, every test value
    F06_power_sweeps            Pewee-1 and XE-Prime across their power range
    F07_leave_one_out           Prediction of each reactor with it withheld
  Where it falls short
    F08_heat_transfer           Why heat transfer is not identifiable from these data
    F09_u238_sensitivity        U-238 nuclear data: HEU core vs. HEU and HALEU designs
    F10_haleu_uncertainty       HALEU design prediction and variance attribution

FIGURES.md in the same folder lists every figure with a caption ready for a report.
Statistical diagnostics (trace-level checks) are in calibration_results/diagnostics/.

Conventions: grey = prior / uncalibrated / reference; blue = calibrated result.
Intervals are 90 % (5th-95th percentile) unless stated.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np

BLUE = "#257de0"
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
GREY = "#9a9a9a"
LIGHT = "#cfcfcf"

NAMES = {"pewee-1": "Pewee-1", "nrx-a6": "NRX-A6", "nrx-a5": "NRX-A5", "nrx-a3": "NRX-A3",
         "nrx-a2": "NRX-A2", "phoebus-1a": "Phoebus-1A", "phoebus-1b": "Phoebus-1B",
         "phoebus-2a": "Phoebus-2A", "xe-prime": "XE-Prime", "kiwi-b4e": "KIWI-B4E",
         "kiwi-b4d": "KIWI-B4D", "nrx-est": "NRX/EST", "rd-0410": "RD-0410", "nf-1": "NF-1"}
OBS = {"T_exit_K": ("Fuel-exit gas temperature", "K", 1.0),
       "T_chamber_K": ("Chamber temperature", "K", 1.0),
       "P_chamber_MPa": ("Chamber pressure", "MPa", 1.0)}
PARAM_LABEL = {
    "ln_h_mult": ("Heat-transfer coefficient", "x Dittus-Boelter-type correlation"),
    "ln_f_mult": ("Wall friction", "x smooth-tube friction factor"),
    "ln_K_inlet": ("Channel inlet loss", "x inlet loss coefficient"),
    "ln_mu_gamma": ("Gamma attenuation", "x energy-absorption coefficient"),
    "mu_ln_a": ("Typical bypass flow area", "bypass / fuel-channel flow-area ratio"),
    "ln_sd_ln_a": ("Reactor-to-reactor bypass spread", "sd of ln(area ratio)"),
    "ln_sd_T_exit": ("Model error, fuel-exit T", "K (1 sd)"),
    "ln_sd_T_ch": ("Model error, chamber T", "K (1 sd)"),
    "ln_sd_Pc": ("Model error, chamber p", "MPa (1 sd)"),
    "z_rho_disc": ("Same-reactor error correlation", "0 = independent, 1 = identical"),
}
SOBOL_LABEL = {"ln_h_mult": "Heat-transfer coefficient", "ln_f_mult": "Wall friction",
               "ln_K_inlet": "Channel inlet loss", "ln_mu_gamma": "Gamma attenuation",
               "ln_RI238": "U-238 resonance integral", "ln_sigf1_238": "U-238 fast fission",
               "ln_sigs1": "Fast scattering cross section", "ln_k_fuel": "Fuel thermal conductivity"}


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": GREY,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 150,
        "savefig.dpi": 200, "savefig.bbox": "tight", "axes.grid": False})
    return plt


def _title(fig, main, sub=None):
    fig.text(0.01, 0.995, main, ha="left", va="top", fontsize=12, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.955, sub, ha="left", va="top", fontsize=9, color=INK2)


def _op_label(card_id: str, op_name: str) -> str:
    import re
    m = re.search(r"\((\d+) MW\)", op_name)
    base = NAMES.get(card_id, card_id)
    if m:
        return f"{base} {m.group(1)} MW"
    if "PEAK" in op_name:
        return f"{base} peak"
    if "AVERAGE" in op_name:
        return f"{base} average"
    if "one instant" in op_name:
        return f"{base} (trace)"
    return base


# ---------------------------------------------------------------------------- blind runs
def _blind_one(key):
    from ..driver import run_card
    cid, _, oi = key.partition("@")
    try:
        r = run_card(cid, int(oi))
        return key, {"T_exit_K": float(r.T_fuel_exit_K), "T_chamber_K": float(r.T_chamber_K),
                     "P_chamber_MPa": float(r.P_chamber_Pa) / 1e6}
    except Exception:
        return key, {}


def blind_predictions(keys: List[str], workers: int = 2) -> Dict[str, Dict[str, float]]:
    """ROM at its default (uncalibrated) inputs for each operating point."""
    from multiprocessing import Pool
    with Pool(workers) as p:
        return dict(p.map(_blind_one, keys))


# ---------------------------------------------------------------------------- E1
def _verdict(ratio):
    if ratio < 0.6:
        return "constrained", BLUE, True
    if ratio < 0.85:
        return "partly constrained", BLUE, False
    return "unconstrained", INK2, False


def fig_learned(res, out, plt):
    from matplotlib.ticker import FuncFormatter, NullFormatter, FixedLocator
    from .parameters import SAMPLED
    rows = list(SAMPLED)
    n = len(rows)
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 0.66 * n + 1.1))
    _title(fig, "Friction and bypass flow are constrained by the data; heat transfer and gamma heating are not",
           "90 % intervals of the prior (grey) and posterior (blue; grey where the data are uninformative), "
           "26 operating points on 12 reactors.  Percentage: posterior / prior standard deviation.")
    for ax, p in zip(axes, rows):
        s = res["summary"][p.name]
        ph = dict(s["physical"])
        tf = (lambda v: float(np.exp(v))) if p.name == "mu_ln_a" else p.physical
        if p.name == "mu_ln_a":
            ls = s["log_space"]
            ph = {k: float(np.exp(ls[k])) for k in ("p05", "p50", "p95")}
        lo_p, hi_p = tf(p.mean - 1.645 * p.sd), tf(p.mean + 1.645 * p.sd)
        med_p = tf(p.mean)
        ratio = s["shrinkage_sd_ratio"]
        word, colr, strong = _verdict(ratio)
        multiplier = p.name in ("ln_h_mult", "ln_f_mult", "ln_K_inlet", "ln_mu_gamma", "mu_ln_a")
        ax.plot([lo_p, hi_p], [1, 1], color=LIGHT, lw=7, solid_capstyle="butt")
        ax.plot([med_p], [1], "|", color=GREY, ms=10, mew=1.5)
        bar = BLUE if colr == BLUE else GREY
        ax.plot([ph["p05"], ph["p95"]], [0, 0], color=bar, lw=7, solid_capstyle="butt",
                alpha=1.0 if strong or colr != BLUE else 0.6)
        ax.plot([ph["p50"]], [0], "o", color="white", mec=bar, ms=5, mew=1.5)
        lo = min(lo_p, ph["p05"]); hi = max(hi_p, ph["p95"])
        if multiplier:
            ax.set_xscale("log")
            ax.set_xlim(lo / 1.12, hi * 1.12)
            cand = [0.02, 0.03, 0.05, 0.1, 0.2, 0.25, 0.5, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2, 3, 4, 5, 8]
            ticks = [t for t in cand if lo / 1.12 <= t <= hi * 1.12]
            if len(ticks) > 6:
                ticks = ticks[::2] if 1.0 not in ticks[::2] else ticks[::2]
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        else:
            pad = 0.08 * (hi - lo)
            ax.set_xlim(lo - pad, hi + pad)
        ax.minorticks_off() if not multiplier else None
        ax.set_ylim(-0.9, 1.9)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        lab, unit = PARAM_LABEL.get(p.name, (p.name, ""))
        ax.text(-0.02, 0.55, lab, transform=ax.transAxes, ha="right", va="center", fontsize=9, color=INK)
        ax.text(-0.02, 0.05, unit, transform=ax.transAxes, ha="right", va="center", fontsize=7.5, color=INK2)
        ax.text(1.02, 0.55, f"{word} ({round(100 * ratio)} %)", transform=ax.transAxes, ha="left",
                va="center", fontsize=8, color=colr, fontweight="bold" if colr == BLUE else "normal")
        ax.text(1.02, 0.1, f"median {ph['p50']:.3g}", transform=ax.transAxes, ha="left", va="center",
                fontsize=7.5, color=INK2)
        ax.tick_params(axis="x", labelsize=7.5, length=2)
    fig.subplots_adjust(left=0.33, right=0.74, top=0.89, hspace=1.0)
    fig.savefig(out / "F03_parameter_learning.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- E2
def _ordered_keys(res):
    seen, order = set(), []
    for o in res["observations"]:
        if o["key"] not in seen:
            seen.add(o["key"]); order.append(o)
    return order


def fig_fit(res, blind, out, plt):
    obs = _ordered_keys(res)
    ppc = {(t["key"], t["observable"]): t for t in res["ppc"]["table"]}
    labels = [_op_label(o["card_id"], o["op_name"]) + ("  (hold-out)" if o["role"] == "hold-out" else "")
              for o in obs]
    n = len(obs)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 0.215 * n + 1.6), sharey=True)
    rms = {}
    for t in res["ppc"]["table"]:
        if t["role"] == "fit" and not t["censored"]:
            rms.setdefault(t["observable"], []).append(t["rom_mean"] - t["observed"])
    r = {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in rms.items()}
    _title(fig, f"Calibrated predictions vs. measurement: RMS error {r['T_exit_K']:.0f} K (exit gas), "
                f"{r['T_chamber_K']:.0f} K (chamber), {r['P_chamber_MPa']:.3f} MPa (chamber pressure)",
           "Residual = prediction - measurement.  Grey band: measurement uncertainty (1\u03c3).  Open circles: "
           "uncalibrated ROM.  Blue: posterior predictive mean and 90 % interval.  Black: hold-out reactors.")
    y = np.arange(n)[::-1]
    for ax, (nm, (lab, unit, _)) in zip(axes, OBS.items()):
        ax.axvline(0, color=INK2, lw=0.8)
        for yi, o in zip(y, obs):
            if nm not in o["names"]:
                continue
            j = o["names"].index(nm)
            yo, sm = o["y"][j], o["sd_meas"][j]
            cens = bool(o["censored"][j])
            ax.add_patch(plt.Rectangle((-sm, yi - 0.35), 2 * sm, 0.7, color="#efefef", lw=0, zorder=0))
            b = blind.get(o["key"], {}).get(nm)
            if b is not None:
                ax.plot(b - yo, yi, "o", mfc="white", mec=GREY, ms=4.2, mew=1.0, zorder=2)
            t = ppc.get((o["key"], nm))
            if t:
                col = BLUE if t["role"] == "fit" else INK
                ax.plot([t["pred_p05"] - yo, t["pred_p95"] - yo], [yi, yi], color=col, lw=1.6, zorder=3)
                ax.plot(t["rom_mean"] - yo, yi, "o", color=col, ms=3.6, zorder=4)
                if cens:
                    ax.plot(0, yi, ">", color=INK2, ms=6, zorder=5)
        ax.set_title(f"{lab}\nresidual ({unit})", fontsize=8.5, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=7.5)
        if unit == "K":
            ax.set_xlim(-450, 450)
        else:
            ax.set_xlim(-0.9, 0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=7.2)
    axes[0].tick_params(axis="y", length=0)
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    # reactor separators
    prev = None
    for yi, o in zip(y, obs):
        if prev is not None and o["card_id"] != prev:
            for ax in axes:
                ax.axhline(yi + 0.5, color=GRID, lw=0.6)
        prev = o["card_id"]
    fig.text(0.01, 0.003, "\u25b6 censored measurement (reported as > 2400 K): positive residuals are consistent "
             "with it.  Intervals beyond the axis are truncated.", fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.2, right=0.99, bottom=0.035, top=1 - 1.25 / (0.215 * n + 1.6), wspace=0.08)
    fig.savefig(out / "F05_fit_by_test.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- E3
def fig_sweeps(res, blind, out, plt):
    import re
    ppc = {(t["key"], t["observable"]): t for t in res["ppc"]["table"]}
    obs = [o for o in _ordered_keys(res) if o["card_id"] in ("pewee-1", "xe-prime") and o["role"] == "fit"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    _title(fig, "Power sweeps: chamber temperature is predicted a priori; chamber pressure requires calibration",
           "Pewee-1 (Table D-1) and XE-Prime (hold points).  Squares: measured \u00b11\u03c3.  Open circles: "
           "uncalibrated ROM.  Blue: posterior predictive mean and 90 % interval.")
    for col, cid in enumerate(("pewee-1", "xe-prime")):
        pts = [o for o in obs if o["card_id"] == cid]
        P = [float(re.search(r"\((\d+) MW\)", o["op_name"]).group(1)) for o in pts]
        for row, nm in enumerate(("T_chamber_K", "P_chamber_MPa")):
            ax = axes[row, col]
            for Pi, o in zip(P, pts):
                if nm not in o["names"]:
                    continue
                j = o["names"].index(nm)
                t = ppc.get((o["key"], nm))
                b = blind.get(o["key"], {}).get(nm)
                if b is not None:
                    ax.plot(Pi + 8, b, "o", mfc="white", mec=GREY, ms=4.5, mew=1)
                if t:
                    ax.plot([Pi - 8, Pi - 8], [t["pred_p05"], t["pred_p95"]], color=BLUE, lw=1.6)
                    ax.plot(Pi - 8, t["rom_mean"], "o", color=BLUE, ms=3.6)
                ax.errorbar(Pi, o["y"][j], yerr=o["sd_meas"][j], fmt="s", color=INK, ms=3.5,
                            elinewidth=0.8, capsize=0)
            lab, unit, _ = OBS[nm]
            ax.set_title(f"{NAMES[cid]}: {lab.lower()}", loc="left", fontsize=9)
            ax.set_ylabel(unit)
            ax.grid(color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            if row == 1:
                ax.set_xlabel("reactor power (MW)")
    fig.text(0.01, 0.0, "Core-inlet pressure was not reported for Pewee's part-power points; the uncalibrated ROM "
             "uses the full-power design value, and the calibration infers it as a latent input.",
             fontsize=7, color=INK2)
    fig.subplots_adjust(top=0.86, bottom=0.12, hspace=0.45, wspace=0.28)
    fig.savefig(out / "F06_power_sweeps.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- E4
def fig_unseen(res, out, plt):
    rows = []
    opname = {o["key"]: o["op_name"] for o in res["observations"]}
    for b in res["loo"]:
        for nm, key, mu, sd, yo, c in zip(b["names"], b["keys"], b["loo_mean"], b["loo_sd"],
                                          b["observed"], b["censored"]):
            if c:
                continue
            rows.append((b["card_id"], key, nm, mu - yo, sd, b["ess"]))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 4.6))
    _title(fig, "Leave-one-reactor-out prediction: within 90 % intervals except Phoebus-1B chamber temperature",
           "Each reactor is withheld, the model is calibrated on the rest (importance-sampling approximation), "
           "and the withheld reactor is predicted.  Bars: 90 % intervals.")
    cards = list(dict.fromkeys(r[0] for r in rows))
    ymap = {c: i for i, c in enumerate(cards[::-1])}
    for ax, (nm, (lab, unit, _)) in zip(axes, OBS.items()):
        ax.axvline(0, color=INK2, lw=0.8)
        sub = [r for r in rows if r[2] == nm]
        for r in sub:
            cid, key, _, d, sd, ess = r
            same = [s for s in sub if s[0] == cid]
            jit = 0.0 if len(same) == 1 else (same.index(r) / (len(same) - 1) - 0.5) * 0.7
            yi = ymap[cid] + jit
            inside = abs(d) <= 1.645 * sd
            col = BLUE if inside else "#ec4647"
            ax.plot([d - 1.645 * sd, d + 1.645 * sd], [yi, yi], color=col, lw=0.8, alpha=0.55)
            ax.plot(d, yi, "o", color=col, ms=3)
        ax.set_title(f"{lab}\nresidual ({unit})", fontsize=8.5, loc="left")
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=7.5)
    axes[0].set_yticks(list(ymap.values()))
    axes[0].set_yticklabels([NAMES.get(c, c) + (" *" if any(r[0] == c and r[5] < 100 for r in rows) else "")
                             for c in ymap], fontsize=7.5)
    for ax in axes[1:]:
        ax.set_yticks(list(ymap.values())); ax.set_yticklabels([])
    for ax in axes:
        ax.tick_params(axis="y", length=0)
    fig.text(0.01, 0.005, "Red: measurement outside the 90 % interval.  * Approximation unreliable for XE-Prime "
             "(16 of 68 values; low effective sample size).",
             fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.83, bottom=0.1, wspace=0.1)
    fig.savefig(out / "F07_leave_one_out.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- E5
def fig_budget(res, out, plt):
    from .parameters import SAMPLED
    learned = {p.name for p in SAMPLED if res["summary"][p.name]["shrinkage_sd_ratio"] < 0.7}
    in_cal = {p.name for p in SAMPLED}
    key = next(k for k in res["design"] if "HALEU" in k)
    smp = res["design"][key]["samples"]
    fig = plt.figure(figsize=(7.2, 4.4))
    _title(fig, "HALEU design (540 MW): the dominant uncertainties are not constrained by the historic data",
           "Left: posterior predictive draws and 90 % interval.  Right: Sobol total-effect indices (normalized), "
           "shaded by evidence source.")
    outs = [("T_fuel_max_K", "Peak fuel temperature", "K"), ("k_eff0", "k_eff with drums out", ""),
            ("Isp_delivered_s", "Specific impulse", "s")]
    gs = fig.add_gridspec(3, 2, width_ratios=[1.0, 1.25], left=0.04, right=0.98, top=0.83, bottom=0.12,
                          hspace=0.9, wspace=0.35)
    so = res["sobol"]["indices"]
    for i, (nm, lab, unit) in enumerate(outs):
        ax = fig.add_subplot(gs[i, 0])
        v = np.array([s[nm] for s in smp if nm in s and np.isfinite(s[nm])])
        p5, p50, p95 = np.percentile(v, [5, 50, 95])
        rng = np.random.default_rng(1)
        ax.plot(v, rng.uniform(-0.25, 0.25, v.size), "o", color=BLUE, alpha=0.35, ms=3)
        ax.plot([p5, p95], [-0.55, -0.55], color=BLUE, lw=3, solid_capstyle="butt")
        ax.plot([p50], [-0.55], "|", color=INK, ms=9, mew=1.5)
        ax.set_ylim(-0.9, 0.5); ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        fmt = (lambda x: f"{x:.3f}") if nm == "k_eff0" else (lambda x: f"{x:.0f}")
        ax.set_title(f"{lab}: {fmt(p50)} {unit}  (90 %: {fmt(p5)} to {fmt(p95)})", loc="left", fontsize=8.5)
        ax.tick_params(axis="x", labelsize=7.5)
        # budget
        bx = fig.add_subplot(gs[i, 1])
        st = so[nm]["ST"]
        tot = sum(max(x, 0) for x in st.values()) or 1.0
        items = sorted(((k, max(x, 0) / tot) for k, x in st.items()), key=lambda t: -t[1])
        items = [t for t in items if t[1] >= 0.02][:4]
        for j, (k, f) in enumerate(items):
            colr = BLUE if k in learned else (GREY if k in in_cal else LIGHT)
            bx.barh(j, f, color=colr, height=0.62)
            bx.text(f + 0.02, j, f"{SOBOL_LABEL.get(k, k)}  {100 * f:.0f} %", va="center", fontsize=7.5,
                    color=INK)
        bx.set_xlim(0, 1.6); bx.set_ylim(len(items) - 0.4, -0.6)
        bx.set_yticks([]); bx.set_xticks([])
        bx.spines["left"].set_visible(False); bx.spines["bottom"].set_visible(False)
        bx.set_title(f"variance attribution  (prediction \u03c3 = {so[nm]['sd']:.3g} {unit})", loc="left",
                     fontsize=8, color=INK2, fontweight="normal")
    import matplotlib.patches as mp
    fig.legend(handles=[mp.Patch(color=BLUE, label="constrained by historic data"),
                        mp.Patch(color=GREY, label="calibrated, but unconstrained by the data"),
                        mp.Patch(color=LIGHT, label="not observable in the historic data (prior only)")],
               loc="lower center", ncol=3, frameon=False, fontsize=7.5)
    fig.savefig(out / "F10_haleu_uncertainty.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- E6
PRIOR_ONLY_KNOBS = ("ln_RI238", "ln_sigf1_238", "ln_sigs1", "ln_k_fuel")


def _po_one(args):
    key, knob, sign, g, z = args
    from .forward import _card_spec, _overrides
    from ..driver import run_spec
    from .parameters import PRIOR_ONLY
    sd = next(p.sd for p in PRIOR_ONLY if p.name == knob)
    card, oi, spec = _card_spec(key)
    spec2, ov = _overrides(g, spec, z, prior_only={knob: sign * 1.645 * sd})
    try:
        r = run_spec(spec2, card, oi, tag="x", **ov)
        return (key, knob, sign, {"T_exit_K": float(r.T_fuel_exit_K), "T_chamber_K": float(r.T_chamber_K),
                                  "P_chamber_MPa": float(r.P_chamber_Pa) / 1e6})
    except Exception:
        return (key, knob, sign, {})


def knob_responses(res, workers=2):
    """Prediction swing of every fitted value across each knob's prior 90 % range.
    Calibrated knobs: from the stored linearisation (Jacobian x range).  Prior-only
    knobs: two full ROM runs per value at the posterior-median state."""
    from multiprocessing import Pool
    from .parameters import GLOBAL
    from .likelihood import G_NAMES
    med = {k: v["log_space"]["p50"] for k, v in res["summary"].items()}
    g = {n: med[n] for n in G_NAMES}
    out = {}
    fit = [o for o in res["observations"] if o["role"] == "fit"]
    from .parameters import HYPER
    sd_a = next(p.sd for p in HYPER if p.name == "mu_ln_a")
    for o in fit:
        L = res["linearisation"][o["key"]]
        Jg = np.array(L["Jg"])
        for j, p in enumerate(GLOBAL):
            for i, nm in enumerate(L["names"]):
                out.setdefault(p.name, {})[f"{o['key']}|{nm}"] = float(Jg[i, j] * 2 * 1.645 * p.sd)
        zn = L["z_names"]
        for a in ("ln_a", "ln_a_regen"):
            if a in zn:
                Jz = np.array(L["Jz"])
                for i, nm in enumerate(L["names"]):
                    out.setdefault("mu_ln_a", {})[f"{o['key']}|{nm}"] = float(Jz[i, zn.index(a)] * 2 * 1.645 * sd_a)
    tasks = []
    for o in fit:
        z = res["latents_at_median"].get(o["key"], {}).get("mean", {})
        for knob in PRIOR_ONLY_KNOBS:
            for sgn in (-1.0, 1.0):
                tasks.append((o["key"], knob, sgn, g, z))
    with Pool(workers) as pool:
        runs = pool.map(_po_one, tasks)
    tab = {}
    for key, knob, sgn, r in runs:
        tab[(key, knob, sgn)] = r
    for o in fit:
        for knob in PRIOR_ONLY_KNOBS:
            lo, hi = tab.get((o["key"], knob, -1.0), {}), tab.get((o["key"], knob, 1.0), {})
            for nm in o["names"]:
                if nm in lo and nm in hi:
                    out.setdefault(knob, {})[f"{o['key']}|{nm}"] = hi[nm] - lo[nm]
    return out


def fig_why(res, resp, out, plt):
    from .parameters import SAMPLED
    disc = {"T_exit_K": res["summary"]["ln_sd_T_exit"]["physical"]["p50"],
            "T_chamber_K": res["summary"]["ln_sd_T_ch"]["physical"]["p50"],
            "P_chamber_MPa": res["summary"]["ln_sd_Pc"]["physical"]["p50"]}
    noise = {}
    for o in res["observations"]:
        if o["role"] != "fit":
            continue
        for nm, sm, c in zip(o["names"], o["sd_meas"], o["censored"]):
            noise[f"{o['key']}|{nm}"] = (float(np.hypot(sm, disc[nm])), bool(c))
    ratio = {p.name: res["summary"][p.name]["shrinkage_sd_ratio"] for p in SAMPLED}
    rows = []
    for knob, d in resp.items():
        snr2 = {"T_exit_K": 0.0, "T_chamber_K": 0.0, "P_chamber_MPa": 0.0}
        for k, delta in d.items():
            if k not in noise or noise[k][1]:
                continue
            nm = k.split("|")[1]
            snr2[nm] += (delta / noise[k][0]) ** 2
        tot = float(np.sqrt(sum(snr2.values())))
        main = max(snr2, key=snr2.get)
        rows.append((knob, tot, main, snr2))
    rows.sort(key=lambda r: -r[1])
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _title(fig, "Only bypass flow and wall friction produce a measurable response in the historic data",
           "Combined signal-to-noise ratio \u221a\u03a3(\u0394y\u1d62/\u03c3\u1d62)\u00b2 of the 66 uncensored "
           "measurements for a sweep of each input across its prior 90 % interval;\n\u03c3\u1d62 combines "
           "measurement and model-discrepancy uncertainty.  Log scale.")
    y = np.arange(len(rows))[::-1]
    short = {"T_exit_K": "fuel-exit T", "T_chamber_K": "chamber T", "P_chamber_MPa": "chamber p"}
    lab_of = dict(SOBOL_LABEL, mu_ln_a="Bypass flow area")
    ax.axvspan(1e-3, 1.0, color="#f4f4f4", zorder=0)
    ax.axvline(1, color=INK2, lw=0.6, ls=":")
    for yi, (knob, tot, main, snr2) in zip(y, rows):
        in_cal = knob in ratio
        learned = in_cal and ratio[knob] < 0.6
        colr = BLUE if learned else (GREY if in_cal else LIGHT)
        v = max(tot, 0.011)
        ax.plot([0.01, v], [yi, yi], color=colr, lw=1.2)
        ax.plot(v, yi, "o", color=colr, ms=7, mec="white" if not in_cal else colr)
        ax.text(0.0085, yi, lab_of.get(knob, knob), ha="right", va="center", fontsize=8.5, color=INK)
        detail = f"{tot:.1f} \u03c3" if tot >= 0.05 else "< 0.05 \u03c3"
        if tot > 1:
            detail += f", via {short[main]}"
        ax.text(v * 1.25, yi, detail, va="center", fontsize=7.5, color=INK2)
        verdict = (f"posterior/prior \u03c3: {100 * ratio[knob]:.0f} %" if in_cal else "not calibrated (prior only)")
        ax.text(1.03, yi, verdict, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7.5,
                color=BLUE if learned else INK2, fontweight="bold" if learned else "normal")
    ax.set_xscale("log")
    ax.set_xlim(0.01, 3000)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.set_xlabel("signal-to-noise ratio of the measured response")
    ax.text(0.95, y.max() + 0.6, "< 1\u03c3: indistinguishable from noise", ha="right", fontsize=7, color=INK2)
    ax.text(1.03, y.max() + 0.6, "calibration result", transform=ax.get_yaxis_transform(), fontsize=7.5,
            color=INK, fontweight="bold")
    ax.set_ylim(-0.6, y.max() + 1.0)
    fig.text(0.01, 0.0, "Sensitivity is necessary but not sufficient for identifiability: an effect an uncertain test "
             "input can reproduce (e.g. gamma heating vs. power-measurement bias) stays unconstrained.",
             fontsize=7, color=INK2)
    fig.subplots_adjust(left=0.27, right=0.78, top=0.80, bottom=0.17)
    fig.savefig(out / "F04_measurement_sensitivity.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- E7
def fig_heat_transfer(out, plt):
    from ..test_cards import load_by_name
    from ..design_spec import design_spec_from_card, choose_calibration_op
    from ..driver import run_spec
    card = load_by_name("nrx-a6")
    oi = choose_calibration_op(card)
    spec = design_spec_from_card(card, oi)
    op = card.operating_points[oi]
    hs = [float(np.exp(-1.645 * 0.15)), 1.0, float(np.exp(1.645 * 0.15))]
    runs = [(h, run_spec(spec, card, oi, tag="x", h_mult=h)) for h in hs]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True)
    Tch = [r.T_chamber_K for _, r in runs]
    Tf = [r.T_fuel_max_K for _, r in runs]
    Tex = [r.T_fuel_exit_K for _, r in runs]
    _title(fig, f"Heat-transfer coefficient changes peak fuel temperature by {max(Tf) - min(Tf):.0f} K but the "
                f"exit gas temperature by < {max(max(Tch) - min(Tch), max(Tex) - min(Tex), 1):.0f} K (NRX-A6)",
           "Heat-transfer multiplier at the 5th, 50th and 95th percentiles of its prior (0.78, 1.00, 1.28); "
           "Table C-1 operating point, uncalibrated inputs.")
    alphas = [0.35, 0.65, 1.0]
    for (h, r), a in zip(runs, alphas):
        ch = r.core.channel
        x = ch.x / ch.x[-1]
        axes[0].plot(x, ch.Tb, color=BLUE, alpha=a, lw=1.6, label=f"x{h:.2f}")
        tf = r.core.Tf_peak_hot if r.core.Tf_peak_hot is not None else r.core.Tf_peak
        xh = (r.core.hot.x / r.core.hot.x[-1]) if r.core.hot is not None else x
        axes[1].plot(xh, tf, color=BLUE, alpha=a, lw=1.6, label=f"x{h:.2f}")
    if op.T_exit_gas_K and op.T_exit_gas_K.value:
        axes[0].plot(1.03, op.T_exit_gas_K.value, "s", color=INK, ms=5, clip_on=False)
        axes[0].annotate("measured fuel-exit\ngas temperature", (1.03, op.T_exit_gas_K.value), xytext=(-75, -38),
                         textcoords="offset points", fontsize=7, color=INK,
                         arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    axes[0].set_title("Coolant bulk temperature (measured at exit)", loc="left", fontsize=8.5)
    axes[1].set_title("Hot-channel peak fuel temperature (not measured)", loc="left", fontsize=8.5)
    for ax in axes:
        ax.set_xlabel("axial position, z/L")
        ax.set_ylabel("K")
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[1].legend(title="heat-transfer multiplier", fontsize=7, title_fontsize=7, frameon=False, loc="lower right")
    fig.text(0.01, 0.0, "The exit gas temperature follows from the energy balance; the heat-transfer coefficient sets "
             "only the fuel-to-coolant temperature difference, which the dataset does not measure.",
             fontsize=7, color=INK2)
    fig.subplots_adjust(top=0.78, bottom=0.2, wspace=0.28)
    fig.savefig(out / "F08_heat_transfer.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- E8
def fig_heu_haleu(out, plt):
    from ..test_cards import load_by_name
    from ..design_spec import design_spec_from_card, choose_calibration_op, DesignSpec
    from ..driver import run_spec
    root = Path(__file__).resolve().parents[2] / "designs"
    card = load_by_name("nrx-a6")
    oi = choose_calibration_op(card)
    cases = [("NRX-A6\n(historic HEU test)", design_spec_from_card(card, oi), card, oi),
             ("540 MW design,\nHEU (93 %)", DesignSpec.from_json(root / "heu_twin_540MW.json"), None, 0),
             ("540 MW design,\nHALEU (19.75 %)", DesignSpec.from_json(root / "haleu_demo_540MW.json"), None, 0)]
    f238, dk = [], []
    span = 1.645 * 0.10
    for lab, spec, c, o in cases:
        base = run_spec(spec, c, o, tag="x", want_kinetics=True)
        kin = base.core.neut.kinetics
        f238.append(100 * (kin.f238 if kin else float("nan")))
        ks = [run_spec(spec, c, o, tag="x", neut_overrides={"RI238": float(np.exp(sg * span))}).core.neut.k_eff0
              for sg in (-1, 1)]
        dk.append(1e5 * abs(ks[1] - ks[0]))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3))
    _title(fig, f"U-238 resonance-integral sensitivity of k_eff is {dk[2] / max(dk[0], 1e-9):.1f}\u00d7 larger "
                f"in the HALEU design than in NRX-A6",
           "Left: fraction of fission neutrons from U-238.  Right: \u0394k_eff between the 5th and 95th "
           "percentiles of the resonance-integral prior (\u00b116 %).")
    labs = [c[0] for c in cases]
    cols = [GREY, GREY, BLUE]
    for ax, vals, unit, fmt in ((axes[0], f238, "% of fission neutrons", "{:.2f} %"),
                                (axes[1], dk, "pcm (10\u207b\u2075 \u0394k)", "{:.0f} pcm")):
        b = ax.bar(range(3), vals, color=cols, width=0.6)
        for i, v in enumerate(vals):
            ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labs, fontsize=7.5)
        ax.set_ylabel(unit)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.tick_params(axis="x", length=0)
    fig.text(0.01, 0.0, "The historic k_eff is also sensitive (~1,200 pcm).  The U-238 data are unconstrained here "
             "because the dataset contains no neutronics observable\n(measured k_eff or critical drum position); "
             "such records would inform them.", fontsize=7, color=INK2)
    fig.subplots_adjust(top=0.78, bottom=0.24, wspace=0.3)
    fig.savefig(out / "F09_u238_sensitivity.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- F01
def fig_overview(res, out, plt):
    from matplotlib.patches import FancyBboxPatch
    nobs = sum(len(o["y"]) for o in res["observations"] if o["role"] == "fit")
    nop = len({o["key"] for o in res["observations"] if o["role"] == "fit"})
    nre = len({o["card_id"] for o in res["observations"] if o["role"] == "fit"})
    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0, 0, 1, 0.9])
    ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
    _title(fig, "Reduced-order NTP model and its Bayesian calibration",
           "Top: the forward model (about 2 s per design).  Bottom: how historic tests update it and how the "
           "result is carried to a new design.")

    def box(x, y, w, h, head, body, accent=False, fill="#f6f6f6"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=("#eaf2fc" if accent else fill), ec=(BLUE if accent else LIGHT), lw=1.0))
        ax.text(x + 1.2, y + h - 1.6, head, fontsize=8.5, fontweight="bold", color=INK, va="top")
        ax.text(x + 1.2, y + h - 5.0, body, fontsize=7.2, color=INK2, va="top", linespacing=1.35)

    def arrow(x0, y0, x1, y1, txt=None, col=INK2):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.0,
                                                             shrinkA=2, shrinkB=2))
        if txt:
            ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 1.0, txt, fontsize=6.8, color=INK2, ha="center")
    ax.text(1, 60, "FORWARD MODEL", fontsize=7.5, color=INK2, fontweight="bold")
    box(1, 38, 18, 20, "Design inputs", "core geometry\nfuel form, enrichment,\n  U loading, coating\n"
        "power, flow\ninlet p and T")
    box(24, 38, 22, 20, "Neutronics", "3-group diffusion (r-z)\nradial loading zoning\ndrum criticality search\n"
        "energy deposition\npoint kinetics, stability")
    box(57, 38, 22, 20, "Thermal hydraulics", "1-D compressible channels\npara-H2 real fluid (cold)\n"
        "orificed core, bypass\nfuel conduction\nchamber mixing, nozzle")
    box(84, 38, 15, 20, "Outputs", "exit / chamber T\nchamber p\npeak fuel T\nk_eff, reactivity\nIsp, thrust")
    arrow(19.5, 48, 23.5, 48)
    arrow(47, 51, 56, 51)
    ax.text(51.5, 52.5, "power shape", fontsize=6.6, color=INK2, ha="center")
    arrow(56, 45, 47, 45)
    ax.text(51.5, 41.2, "T, H\u2082 density", fontsize=6.6, color=INK2, ha="center")
    arrow(79.5, 48, 83.5, 48)
    ax.text(1, 33.5, "CALIBRATION AND PREDICTION", fontsize=7.5, color=INK2, fontweight="bold")
    box(1, 8, 19.5, 23, "Historic tests", f"{nre} Rover/NERVA reactors\n{nop} operating points\n{nobs} measured "
        "values\n(exit T, chamber T, p)\n+2 hold-out reactors")
    box(25, 8, 21, 23, "Prior knowledge", "4 physics multipliers\n  (heat transfer, friction,\n  inlet loss, "
        "gamma)\nnuclear-data uncertainty\nunknown test inputs")
    box(57, 8, 22, 23, "Bayesian calibration", "y = ROM + \u03b4 + \u03b5\nhierarchical bypass model\n"
        "latents integrated out\nMCMC posterior\npredictive checks, LOO", accent=True)
    box(84, 8, 15, 23, "New design", "prediction with\nuncertainty;\ninputs the data\ndid / did not\nconstrain",
        accent=True)
    ax.plot([10, 10, 68, 68], [7.6, 3.5, 3.5, 7.2], color=INK2, lw=1.0)
    ax.annotate("", (68, 7.6), (68, 6.0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))
    ax.text(39, 1.0, "measurements and their uncertainties", fontsize=6.6, color=INK2, ha="center")
    arrow(46.5, 20, 56.5, 20)
    arrow(79.5, 20, 83.5, 20)
    ax.text(81.5, 16.5, "posterior", fontsize=6.6, color=INK2, ha="center")
    arrow(68, 37.5, 68, 31.5, col=BLUE)
    ax.text(69.2, 34.2, "ROM evaluations", fontsize=6.6, color=BLUE)
    fig.savefig(out / "F01_model_overview.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- F02
def fig_solution(res, out, plt):
    from .forward import _card_spec, _overrides
    from ..driver import run_spec
    from .likelihood import G_NAMES
    key = next((o["key"] for o in res["observations"] if o["card_id"] == "nrx-a6"), "nrx-a6@1")
    med = {k: v["log_space"]["p50"] for k, v in res["summary"].items()}
    g = {n: med[n] for n in G_NAMES}
    z = res["latents_at_median"].get(key, {}).get("mean", {})
    card, oi, spec = _card_spec(key)
    spec2, ov = _overrides(g, spec, z)
    r = run_spec(spec2, card, oi, tag="x", **ov)
    co, nr = r.core, r.core.neut
    op = card.operating_points[oi]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
    _title(fig, "ROM solution for NRX-A6 at its Table C-1 operating point (posterior median inputs)",
           f"Predicted chamber T {r.T_chamber_K:.0f} K, chamber p {r.P_chamber_Pa / 1e6:.2f} MPa, peak fuel T "
           f"{r.T_fuel_max_K:.0f} K; core F_r {nr.radial_peaking:.3f}; drum-out k_eff {nr.k_eff0:.3f}.")
    ch = co.channel
    x = ch.x / ch.x[-1]
    a = axes[0, 0]
    a.plot(nr.xc / nr.xc.max(), nr.shape, color=BLUE, lw=1.8)
    a.set_title("Axial fission-power shape (mean = 1)", loc="left", fontsize=8.5)
    a.set_ylim(0, max(nr.shape) * 1.15)
    a = axes[0, 1]
    tf = co.Tf_peak_hot if co.Tf_peak_hot is not None else co.Tf_peak
    xh = (co.hot.x / co.hot.x[-1]) if co.hot is not None else x
    a.plot(xh, tf, color=INK, lw=1.4, label="hot-channel peak fuel")
    a.plot(x, ch.Tw, color=GREY, lw=1.4, label="mean-channel wall")
    a.plot(x, ch.Tb, color=BLUE, lw=1.8, label="mean-channel coolant")
    if op.T_exit_gas_K and op.T_exit_gas_K.value:
        a.plot(1.03, op.T_exit_gas_K.value, "s", color=INK, ms=4.5, clip_on=False)
        a.annotate("measured exit gas", (1.03, op.T_exit_gas_K.value), xytext=(-70, -58),
                   textcoords="offset points", fontsize=6.8, color=INK,
                   arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6))
    a.set_title("Temperatures (K)", loc="left", fontsize=8.5)
    a.legend(fontsize=6.8, frameon=False, loc="lower right")
    a = axes[1, 0]
    a.plot(x, ch.p / 1e6, color=BLUE, lw=1.8)
    a.set_title("Coolant static pressure (MPa)", loc="left", fontsize=8.5)
    for aa in (axes[0, 0], axes[0, 1], axes[1, 0]):
        aa.set_xlabel("axial position, z/L")
        aa.grid(color=GRID, lw=0.6)
        aa.set_axisbelow(True)
    a = axes[1, 1]
    rc = nr.r_c / nr.r_c.max()
    a.plot(rc, nr.radial_shape, color=BLUE, lw=1.8, label="fission density (mean = 1)")
    if nr.zone_multipliers is not None and len(nr.zone_multipliers) > 1:
        ze = nr.zone_edges_m / nr.zone_edges_m[-1]
        for i, m in enumerate(nr.zone_multipliers):
            a.plot([ze[i], ze[i + 1]], [m, m], color=GREY, lw=1.6, label="U loading / mean" if i == 0 else None)
    a.set_title(f"Radial distribution ({len(nr.zone_multipliers)} loading zones)", loc="left", fontsize=8.5)
    a.text(0.02, 0.04, "sawtooth: flux gradient within each discrete loading zone", transform=a.transAxes,
           fontsize=6.6, color=INK2)
    a.set_xlabel("radius, r/R")
    a.legend(fontsize=6.8, frameon=False, loc="upper left")
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    fig.subplots_adjust(top=0.86, hspace=0.55, wspace=0.28)
    fig.savefig(out / "F02_model_solution.png")
    plt.close(fig)


# ---------------------------------------------------------------------------- captions
CAPTIONS = {
    "F01_model_overview": "Structure of the reduced-order model (top) and of the calibration and prediction "
                          "workflow (bottom).",
    "F02_model_solution": "Example ROM solution for NRX-A6 at its Table C-1 operating point, using posterior-median "
                          "inputs: axial power shape, coolant, wall and peak fuel temperatures, coolant pressure, "
                          "and the radial loading and fission-density distributions.",
    "F03_parameter_learning": "Prior and posterior 90 % intervals of the ten calibrated quantities. The ratio of "
                              "posterior to prior standard deviation measures how much the historic data "
                              "constrain each quantity.",
    "F04_measurement_sensitivity": "Combined signal-to-noise response of the 66 uncensored measurements when each "
                                   "uncertain input is swept across its prior 90 % interval, compared with the "
                                   "calibration outcome. Only inputs with a response well above 1 are constrained.",
    "F05_fit_by_test": "Prediction minus measurement for every value used, before calibration (open circles) and "
                       "after (posterior predictive mean and 90 % interval). Hold-out reactors in black.",
    "F06_power_sweeps": "Chamber temperature and pressure against power for Pewee-1 and XE-Prime: measured, "
                        "uncalibrated and calibrated.",
    "F07_leave_one_out": "Leave-one-reactor-out predictions minus measurement with 90 % intervals; red marks values "
                         "outside the interval.",
    "F08_heat_transfer": "Effect of the heat-transfer multiplier (prior 5th, 50th, 95th percentiles) on the NRX-A6 "
                         "coolant and hot-channel peak fuel temperature profiles.",
    "F09_u238_sensitivity": "U-238 share of fission and k_eff sensitivity to the U-238 resonance integral for "
                            "NRX-A6, a 540 MW HEU design and its HALEU counterpart.",
    "F10_haleu_uncertainty": "Posterior predictions for the 540 MW HALEU design and Sobol total-effect variance "
                             "attribution, shaded by whether the historic data constrain each input.",
}
SECTIONS = [("The model", ["F01_model_overview", "F02_model_solution"]),
            ("What the calibration learned", ["F03_parameter_learning", "F04_measurement_sensitivity"]),
            ("Where it succeeds", ["F05_fit_by_test", "F06_power_sweeps", "F07_leave_one_out"]),
            ("Where it falls short", ["F08_heat_transfer", "F09_u238_sensitivity", "F10_haleu_uncertainty"])]


def _write_index(out, made):
    lines = ["# Calibration figures", "",
             "Generated by `run_calibration.py`. Grey = prior / uncalibrated / reference; blue = calibrated. "
             "Intervals are 90 % unless stated.", ""]
    for head, names in SECTIONS:
        lines += [f"## {head}", ""]
        for n in names:
            if n in made:
                lines += [f"**{n}.png** \u2014 {CAPTIONS[n]}", "", f"![{n}]({n}.png)", ""]
    (out / "FIGURES.md").write_text("\n".join(lines))


# ---------------------------------------------------------------------------- driver
def make_figures(result_or_dir, out_dir=None, workers=2, fast=False):
    """Build the figure set.  fast=True skips the extra ROM runs that the sensitivity
    figure needs for the prior-only inputs (used by --quick)."""
    plt = _style()
    if isinstance(result_or_dir, (str, Path)):
        rd = Path(result_or_dir)
        res = json.loads((rd / "calibration_summary.json").read_text())
    else:
        res = result_or_dir
        rd = Path(out_dir or res["config"]["out_dir"])
    out = rd / "figures"
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "_cache"
    cache.mkdir(exist_ok=True)
    made = set()

    def run(name, f, *a):
        try:
            f(*a)
            made.add(name)
        except Exception as e:                      # one failed figure must not stop the rest
            print(f"[figures] {name} failed: {e}")
    bf = cache / "uncalibrated_predictions.json"
    if bf.exists():
        bl = json.loads(bf.read_text())
    else:
        bl = blind_predictions(list(dict.fromkeys(o["key"] for o in res["observations"])), workers)
        bf.write_text(json.dumps(bl, indent=1))
    rf = cache / ("input_responses_fast.json" if fast else "input_responses.json")
    if rf.exists():
        resp = json.loads(rf.read_text())
    else:
        if fast:
            global PRIOR_ONLY_KNOBS
            keep, PRIOR_ONLY_KNOBS = PRIOR_ONLY_KNOBS, ()
            resp = knob_responses(res, workers)
            PRIOR_ONLY_KNOBS = keep
        else:
            resp = knob_responses(res, workers)
        rf.write_text(json.dumps(resp, indent=1))
    run("F01_model_overview", fig_overview, res, out, plt)
    run("F02_model_solution", fig_solution, res, out, plt)
    run("F03_parameter_learning", fig_learned, res, out, plt)
    run("F04_measurement_sensitivity", fig_why, res, resp, out, plt)
    run("F05_fit_by_test", fig_fit, res, bl, out, plt)
    run("F06_power_sweeps", fig_sweeps, res, bl, out, plt)
    run("F07_leave_one_out", fig_unseen, res, out, plt)
    run("F08_heat_transfer", fig_heat_transfer, out, plt)
    run("F09_u238_sensitivity", fig_heu_haleu, out, plt)
    if res.get("design") and res.get("sobol"):
        run("F10_haleu_uncertainty", fig_budget, res, out, plt)
    _write_index(out, made)
    print(f"[figures] {len(made)} figures + FIGURES.md -> {out}/")
    return out
