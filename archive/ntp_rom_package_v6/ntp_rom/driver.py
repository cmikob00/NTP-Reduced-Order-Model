#!/usr/bin/env python3
"""
End-to-end NTP Reduced-Order Model driver
=========================================
Predictive ROM: geometry, mdot, inlet state and heat source are inputs.
The model predicts T_exit, ΔP, Isp, thrust, etc. Residuals against
historic cards are reported honestly for later Bayesian calibration.

Outputs
-------
- Console report
- CSV summary + axial profiles  (results/<card_id>_summary.csv, _profiles.csv)
- PNG plots of axial profiles   (results/<card_id>_profiles.png)

Usage
-----
    python run_ntp_rom.py pewee
    python run_ntp_rom.py nrx
    python run_ntp_rom.py synthetic
"""

from __future__ import annotations
import argparse, sys, os, csv
from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from pathlib import Path
import numpy as np

try:
    from .thermofluid import (
        ChannelGeometry, OperatingPoint, ChannelResult, solve_channel,
    )
    from .nozzle import ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult
    from .turbopump import balance_hot_bleed, CycleResult
    from .mass import estimate_mass, MassBreakdown
    from .test_cards import TestCard, example_pewee_1, example_nrx_a6
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ntp_rom.thermofluid import (
        ChannelGeometry, OperatingPoint, ChannelResult, solve_channel,
    )
    from ntp_rom.nozzle import ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult
    from ntp_rom.turbopump import balance_hot_bleed, CycleResult
    from ntp_rom.mass import estimate_mass, MassBreakdown
    from ntp_rom.test_cards import TestCard, example_pewee_1, example_nrx_a6


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------
@dataclass
class EngineResult:
    card: Optional[TestCard]
    channel: ChannelResult
    nozzle: NozzleResult
    cycle: CycleResult
    mass: MassBreakdown
    power_MW: float = 0.0
    thrust_kN: float = 0.0
    Isp_s: float = 0.0
    T_exit_K: float = 0.0
    engine_dry_kg: float = 0.0
    thrust_to_weight: float = 0.0
    residuals: Dict[str, float] = field(default_factory=dict)
    inputs_used: Dict[str, Any] = field(default_factory=dict)
    tag: str = "run"          # used for file names


# ---------------------------------------------------------------------------
# Card → ROM inputs
# ---------------------------------------------------------------------------
def card_to_channel_inputs(
    card: TestCard,
    op_index: int = 0,
    peaking: float = 1.25,
    h_mult: float = 1.0,
    f_mult: float = 1.0,
    heated_frac: Optional[float] = None,
    q_prime_scale: float = 1.0,
):
    op_card = card.operating_points[op_index]
    power_W = op_card.power_MW.value * 1e6

    L = (card.geometry.heated_length_m
         or card.geometry.core_length_m
         or 0.89)
    Dh = card.geometry.channel_Dh_m or 0.0025
    n_fe = card.geometry.n_fuel_elements or 1000
    n_ch_per = card.geometry.n_channels_per_element or 19
    n_channels = int(n_fe * n_ch_per)

    if op_card.mdot_kg_s is not None:
        mdot_total = op_card.mdot_kg_s.value
    else:
        mdot_total = power_W / (15000.0 * 2000.0)

    if heated_frac is None:
        if card.id.startswith("pewee"):
            heated_frac = 0.65
        elif card.id.startswith("nrx"):
            heated_frac = 0.85
        else:
            heated_frac = 0.75
    mdot_heated = mdot_total * heated_frac

    if op_card.core_inlet_pressure_Pa is not None:
        p_in = op_card.core_inlet_pressure_Pa.value
    elif op_card.chamber_pressure_Pa is not None:
        p_in = op_card.chamber_pressure_Pa.value * 1.25
    else:
        p_in = 5.5e6

    if op_card.T_core_inlet_K is not None:
        Tb_in = op_card.T_core_inlet_K.value
    else:
        Tb_in = 128.0

    q_prime_avg = (power_W / (n_channels * L)) * q_prime_scale

    geom = ChannelGeometry(L=L, Dh=Dh, n_channels=n_channels)
    op = OperatingPoint(
        mdot_total=mdot_heated,
        Tb_in=Tb_in,
        p_in=p_in,
        q_prime_avg=q_prime_avg,
        power_peaking=peaking,
        h_mult=h_mult,
        f_mult=f_mult,
        use_dissociation=True,
    )
    op._heated_frac = heated_frac
    op._mdot_total_reported = mdot_total
    op._power_target_W = power_W
    return geom, op


# ---------------------------------------------------------------------------
# Engine evaluation
# ---------------------------------------------------------------------------
def run_engine(
    geom: ChannelGeometry,
    op: OperatingPoint,
    nozzle_eps: float = 100.0,
    nozzle_eta: float = 0.96,
    core_volume: float = 0.20,
    card: Optional[TestCard] = None,
    tag: str = "run",
) -> EngineResult:
    ch_res = solve_channel(geom, op)
    if not ch_res.success:
        raise RuntimeError(f"Channel solve failed: {ch_res.message}")

    heated_frac = getattr(op, "_heated_frac", 0.75)
    mdot_total = getattr(op, "_mdot_total_reported",
                         op.mdot_total / max(heated_frac, 0.1))

    chamber = ChamberState(Tc=ch_res.T_exit, Pc=ch_res.p[-1], mdot=mdot_total)
    noz_res = evaluate_nozzle(
        chamber, NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta)
    )

    cycle = balance_hot_bleed(
        mdot_total=op.mdot_total,
        Pc=ch_res.p[-1],
        Tc=ch_res.T_exit,
        p_pump_in=0.3e6,
        p_pump_out=op.p_in * 1.05,
        rho_pump_in=70.0,
    )

    power_MW = ch_res.power_total / 1e6
    thrust_kN = (noz_res.thrust or 0.0) / 1000.0
    mass = estimate_mass(core_volume, power_MW, max(thrust_kN, 1.0), ch_res.p[-1])
    tw = (noz_res.thrust / (mass.engine_dry * 9.80665)
          if (mass.engine_dry > 0 and noz_res.thrust) else 0.0)

    residuals = {}
    if card is not None and card.operating_points:
        op_card = card.operating_points[0]
        if op_card.T_exit_gas_K is not None:
            residuals["T_exit_K"] = ch_res.T_exit - op_card.T_exit_gas_K.value
        if op_card.power_MW is not None:
            residuals["power_MW"] = power_MW - op_card.power_MW.value
        if op_card.Isp_s is not None:
            residuals["Isp_s"] = noz_res.Isp_delivered - op_card.Isp_s.value
        if op_card.chamber_pressure_Pa is not None:
            residuals["P_exit_Pa"] = ch_res.p[-1] - op_card.chamber_pressure_Pa.value

    inputs_used = {
        "n_channels": geom.n_channels,
        "L_m": geom.L,
        "Dh_m": geom.Dh,
        "mdot_heated_kg_s": op.mdot_total,
        "mdot_total_kg_s": mdot_total,
        "heated_frac": heated_frac,
        "Tb_in_K": op.Tb_in,
        "p_in_Pa": op.p_in,
        "q_prime_avg_W_per_m": op.q_prime_avg,
        "power_peaking": op.power_peaking,
        "h_mult": op.h_mult,
        "f_mult": op.f_mult,
    }

    return EngineResult(
        card=card, channel=ch_res, nozzle=noz_res, cycle=cycle, mass=mass,
        power_MW=power_MW, thrust_kN=thrust_kN, Isp_s=noz_res.Isp_delivered,
        T_exit_K=ch_res.T_exit, engine_dry_kg=mass.engine_dry,
        thrust_to_weight=tw, residuals=residuals, inputs_used=inputs_used,
        tag=tag,
    )


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------
def write_csv(res: EngineResult, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = res.tag

    # --- summary (single row) ---
    summary_path = out_dir / f"{tag}_summary.csv"
    summary = {
        "tag": tag,
        "card_id": res.card.id if res.card else "synthetic",
        "card_name": res.card.name if res.card else "synthetic",
        "power_MW": res.power_MW,
        "T_exit_K": res.T_exit_K,
        "Tw_max_K": res.channel.Tw_max,
        "p_drop_MPa": res.channel.p_drop / 1e6,
        "M_exit": res.channel.M_exit,
        "Isp_s": res.Isp_s,
        "thrust_kN": res.thrust_kN,
        "bleed_fraction": res.cycle.bleed_fraction,
        "engine_dry_kg": res.engine_dry_kg,
        "thrust_to_weight": res.thrust_to_weight,
        "residual_T_exit_K": res.residuals.get("T_exit_K", ""),
        "residual_Isp_s": res.residuals.get("Isp_s", ""),
        "residual_power_MW": res.residuals.get("power_MW", ""),
        "residual_P_exit_MPa": res.residuals.get("P_exit_Pa", 0.0) / 1e6
            if "P_exit_Pa" in res.residuals else "",
    }
    # add inputs
    for k, v in res.inputs_used.items():
        summary[f"input_{k}"] = v

    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader()
        w.writerow(summary)
    print(f"  wrote {summary_path}")

    # --- axial profiles ---
    prof_path = out_dir / f"{tag}_profiles.csv"
    ch = res.channel
    with open(prof_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "x_m", "Tb_K", "Tw_K", "p_Pa", "p_MPa",
            "u_m_s", "rho_kg_m3", "Mach", "q_prime_W_m",
        ])
        for i in range(len(ch.x)):
            w.writerow([
                f"{ch.x[i]:.6f}",
                f"{ch.Tb[i]:.2f}",
                f"{ch.Tw[i]:.2f}",
                f"{ch.p[i]:.1f}",
                f"{ch.p[i]/1e6:.4f}",
                f"{ch.u[i]:.2f}",
                f"{ch.rho[i]:.4f}",
                f"{ch.M[i]:.4f}",
                f"{ch.q_prime[i]:.1f}",
            ])
    print(f"  wrote {prof_path}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(res: EngineResult, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available – skipping plots")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    ch = res.channel
    tag = res.tag
    x_cm = ch.x * 100.0   # plot in cm for readability

    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), constrained_layout=True)
    fig.suptitle(
        f"NTP ROM axial profiles – {res.card.name if res.card else tag}",
        fontsize=13,
    )

    # Temperature
    ax = axes[0, 0]
    ax.plot(x_cm, ch.Tb, "b-", lw=1.8, label="Bulk gas $T_b$")
    ax.plot(x_cm, ch.Tw, "r--", lw=1.5, label="Wall $T_w$")
    if res.card and res.card.operating_points:
        T_card = res.card.operating_points[0].T_exit_gas_K
        if T_card is not None:
            ax.axhline(T_card.value, color="k", ls=":", lw=1.2,
                       label=f"Card $T_{{exit}}$ = {T_card.value:.0f} K")
    ax.set_xlabel("Axial location (cm)")
    ax.set_ylabel("Temperature (K)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("Temperature")

    # Pressure
    ax = axes[0, 1]
    ax.plot(x_cm, ch.p / 1e6, "g-", lw=1.8)
    ax.set_xlabel("Axial location (cm)")
    ax.set_ylabel("Pressure (MPa)")
    ax.grid(True, alpha=0.3)
    ax.set_title("Pressure")

    # Mach + velocity
    ax = axes[1, 0]
    ax.plot(x_cm, ch.M, "m-", lw=1.8, label="Mach")
    ax.set_xlabel("Axial location (cm)")
    ax.set_ylabel("Mach number", color="m")
    ax.grid(True, alpha=0.3)
    ax.set_title("Mach number")
    ax2 = ax.twinx()
    ax2.plot(x_cm, ch.u, "c--", lw=1.2, alpha=0.7, label="Velocity")
    ax2.set_ylabel("Velocity (m/s)", color="c")

    # Linear heat rate
    ax = axes[1, 1]
    ax.plot(x_cm, ch.q_prime / 1e3, "k-", lw=1.8)
    ax.set_xlabel("Axial location (cm)")
    ax.set_ylabel("$q'$ (kW/m)")
    ax.grid(True, alpha=0.3)
    ax.set_title("Linear heat rate")

    png_path = out_dir / f"{tag}_profiles.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {png_path}")


def make_comparison_plot(res: EngineResult, out_dir: Path):
    """Bar-chart comparison of ROM vs historic card for key metrics."""
    if res.card is None or not res.card.operating_points:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  matplotlib not available – skipping comparison plot")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    op = res.card.operating_points[0]
    tag = res.tag

    # Collect pairs (label, model, card, unit)
    pairs = []
    if op.power_MW is not None:
        pairs.append(("Power\n(MW)", res.power_MW, op.power_MW.value, "MW"))
    if op.T_exit_gas_K is not None:
        pairs.append(("T_exit\n(K)", res.T_exit_K, op.T_exit_gas_K.value, "K"))
    if op.Isp_s is not None:
        pairs.append(("Isp\n(s)", res.Isp_s, op.Isp_s.value, "s"))
    if op.chamber_pressure_Pa is not None:
        pairs.append(("P_exit\n(MPa)", res.channel.p[-1]/1e6,
                      op.chamber_pressure_Pa.value/1e6, "MPa"))
    if op.mdot_kg_s is not None:
        mdot_model = res.inputs_used.get("mdot_total_kg_s", float("nan"))
        pairs.append(("mdot\n(kg/s)", mdot_model, op.mdot_kg_s.value, "kg/s"))

    if not pairs:
        return

    labels = [p[0] for p in pairs]
    model_vals = [p[1] for p in pairs]
    card_vals = [p[2] for p in pairs]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    bars1 = ax.bar(x - width/2, card_vals, width, label="Historic card",
                   color="#4C72B0", edgecolor="k", linewidth=0.6)
    bars2 = ax.bar(x + width/2, model_vals, width, label="ROM prediction",
                   color="#DD8452", edgecolor="k", linewidth=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Value")
    ax.set_title(f"ROM vs Historic Data – {res.card.name}")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)

    # Annotate bars with values
    def _annotate(bars):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.0f}" if h > 10 else f"{h:.2f}",
                        xy=(b.get_x() + b.get_width()/2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
    _annotate(bars1)
    _annotate(bars2)

    # Residual text box
    res_lines = []
    for k, v in res.residuals.items():
        if "K" in k:
            res_lines.append(f"{k}: {v:+.0f} K")
        elif "Isp" in k:
            res_lines.append(f"{k}: {v:+.0f} s")
        elif "MW" in k:
            res_lines.append(f"{k}: {v:+.2f} MW")
        elif "Pa" in k:
            res_lines.append(f"{k}: {v/1e6:+.2f} MPa")
    if res_lines:
        text = "Residuals (model − card)\n" + "\n".join(res_lines)
        ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=8,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))

    png_path = out_dir / f"{tag}_comparison.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {png_path}")


def make_combined_comparison(results: list, out_dir: Path):
    """Side-by-side comparison for multiple reactors (e.g. Pewee + NRX)."""
    if not results:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    # Metrics to compare: T_exit and Isp (most interesting residuals)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    fig.suptitle("ROM vs Historic NTP Data – Summary Comparison", fontsize=13)

    # --- T_exit ---
    ax = axes[0]
    names, model_T, card_T = [], [], []
    for res in results:
        if res.card is None:
            continue
        op = res.card.operating_points[0]
        if op.T_exit_gas_K is None:
            continue
        names.append(res.card.name)
        model_T.append(res.T_exit_K)
        card_T.append(op.T_exit_gas_K.value)
    if names:
        x = np.arange(len(names))
        w = 0.35
        ax.bar(x - w/2, card_T, w, label="Historic card", color="#4C72B0", edgecolor="k")
        ax.bar(x + w/2, model_T, w, label="ROM", color="#DD8452", edgecolor="k")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Exit gas temperature (K)")
        ax.set_title("T_exit")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        for i, (c, m) in enumerate(zip(card_T, model_T)):
            ax.annotate(f"{m-c:+.0f} K", xy=(i + w/2, m), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=8, color="darkred")

    # --- Isp ---
    ax = axes[1]
    names, model_I, card_I = [], [], []
    for res in results:
        if res.card is None:
            continue
        op = res.card.operating_points[0]
        names.append(res.card.name)
        model_I.append(res.Isp_s)
        card_I.append(op.Isp_s.value if op.Isp_s is not None else float("nan"))
    if names:
        x = np.arange(len(names))
        w = 0.35
        # only plot card bars where data exist
        card_plot = [c if c == c else 0 for c in card_I]  # nan -> 0
        bars_c = ax.bar(x - w/2, card_plot, w, label="Historic card", color="#4C72B0", edgecolor="k")
        bars_m = ax.bar(x + w/2, model_I, w, label="ROM", color="#DD8452", edgecolor="k")
        # hide card bars that were nan
        for b, c in zip(bars_c, card_I):
            if c != c:  # nan
                b.set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylabel("Delivered Isp (s)")
        ax.set_title("Specific impulse")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        for i, (c, m) in enumerate(zip(card_I, model_I)):
            if c == c:  # not nan
                ax.annotate(f"{m-c:+.0f} s", xy=(i + w/2, m), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=8, color="darkred")

    png_path = out_dir / "combined_comparison.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"  wrote {png_path}")


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------
def print_report(res: EngineResult):
    print("=" * 72)
    if res.card:
        print(f"TEST CARD : {res.card.name}  ({res.card.id})")
        print(f"Reference : {res.card.reference}")
    else:
        print("SYNTHETIC / DESIGN POINT")
    print("=" * 72)

    print("\n--- Inputs used by the ROM ---")
    for k, v in res.inputs_used.items():
        if isinstance(v, float):
            print(f"  {k:24s}: {v:12.4g}")
        else:
            print(f"  {k:24s}: {v}")

    ch = res.channel
    print("\n--- Channel (thermofluids) – pure prediction ---")
    print(f"  Power (integrated)     : {res.power_MW:8.1f} MW")
    print(f"  Exit bulk temperature  : {ch.T_exit:8.1f} K")
    print(f"  Max wall temperature   : {ch.Tw_max:8.1f} K")
    print(f"  Pressure drop          : {ch.p_drop/1e6:8.3f} MPa")
    print(f"  Exit Mach              : {ch.M_exit:8.3f}")

    print("\n--- Nozzle ---")
    print(f"  Isp (delivered)        : {res.Isp_s:8.1f} s")
    print(f"  Thrust                 : {res.thrust_kN:8.1f} kN  "
          f"({res.thrust_kN*1000/4.448:.0f} lbf)")

    print("\n--- Hot-bleed cycle ---")
    print(f"  Pump power             : {res.cycle.pump_power/1e6:8.2f} MW")
    print(f"  Bleed fraction         : {res.cycle.bleed_fraction:8.2%}")

    print("\n--- Mass (parametric) ---")
    print(f"  Engine dry mass        : {res.engine_dry_kg:8.0f} kg")
    print(f"  Thrust / weight        : {res.thrust_to_weight:8.2f}")

    if res.residuals:
        print("\n--- Residuals (model − historic card) ---")
        print("  (Quantities a Bayesian discrepancy term will absorb)")
        for k, v in res.residuals.items():
            if "K" in k:
                print(f"  {k:20s}: {v:+8.1f} K")
            elif "MW" in k:
                print(f"  {k:20s}: {v:+8.2f} MW")
            elif "Isp" in k:
                print(f"  {k:20s}: {v:+8.1f} s")
            elif "Pa" in k:
                print(f"  {k:20s}: {v/1e6:+8.3f} MPa")
            else:
                print(f"  {k:20s}: {v:+8.3g}")
    print("=" * 72)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="NTP ROM – predictive evaluation with CSV + plots"
    )
    parser.add_argument("--card", choices=["pewee", "nrx", "synthetic", "both"],
                        default="pewee")
    parser.add_argument("--h-mult", type=float, default=1.0)
    parser.add_argument("--f-mult", type=float, default=1.0)
    parser.add_argument("--heated-frac", type=float, default=None)
    parser.add_argument("--q-scale", type=float, default=1.0)
    parser.add_argument("--out-dir", type=str, default="results",
                        help="Directory for CSV and PNG outputs")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip PNG generation")
    parser.add_argument("--notes", action="store_true")
    args = parser.parse_args(argv)

    if args.notes:
        print(__doc__)
        return 0

    out_dir = Path(args.out_dir)
    cards_to_run = []
    if args.card == "both":
        cards_to_run = [
            (example_pewee_1(), 0.12, "pewee-1"),
            (example_nrx_a6(), 0.35, "nrx-a6"),
        ]
    elif args.card == "pewee":
        cards_to_run = [(example_pewee_1(), 0.12, "pewee-1")]
    elif args.card == "nrx":
        cards_to_run = [(example_nrx_a6(), 0.35, "nrx-a6")]
    else:
        cards_to_run = [(None, 0.25, "synthetic")]

    all_results = []
    for card, core_vol, tag in cards_to_run:
        if card is not None:
            geom, op = card_to_channel_inputs(
                card,
                h_mult=args.h_mult,
                f_mult=args.f_mult,
                heated_frac=args.heated_frac,
                q_prime_scale=args.q_scale,
            )
        else:
            geom = ChannelGeometry(L=0.89, Dh=0.0025, n_channels=1200)
            op = OperatingPoint(
                mdot_total=25.0, Tb_in=128.0, p_in=5.5e6,
                q_prime_avg=1.0e5, power_peaking=1.25,
                h_mult=args.h_mult, f_mult=args.f_mult,
            )
            op._heated_frac = 0.75
            op._mdot_total_reported = 30.0

        res = run_engine(geom, op, core_volume=core_vol, card=card, tag=tag)
        print_report(res)
        all_results.append(res)

        print(f"\n--- Writing diagnostics to {out_dir}/ ---")
        write_csv(res, out_dir)
        if not args.no_plot:
            make_plots(res, out_dir)
            make_comparison_plot(res, out_dir)

    # Combined comparison when more than one historic card was run
    if not args.no_plot and len(all_results) > 1:
        make_combined_comparison(all_results, out_dir)

    return 0


if __name__ == "__main__":
    sys.exit(main())
