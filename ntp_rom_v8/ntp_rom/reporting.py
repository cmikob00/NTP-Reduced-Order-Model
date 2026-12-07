"""Console report, CSV and plot output for ROM runs (split out of the driver in v5)."""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

from . import diagnostics as dg


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------
def _fmt_residual(k, v):
    if k.endswith("_K"):
        return f"{v:+8.1f} K"
    if k == "Isp_s":
        return f"{v:+8.1f} s"
    if k.endswith("_Pa"):
        return f"{v/1e6:+8.3f} MPa"
    if k.endswith("_N"):
        return f"{v/1e3:+8.1f} kN"
    return f"{v:+8.3g}"


def print_report(res):
    co, ch, n = res.core, res.channel, res.nozzle
    print("=" * 78)
    if res.card:
        print(f"TEST CARD : {res.card.name}  ({res.card.id})")
        print(f"Reference : {res.card.reference}")
    else:
        print("SYNTHETIC / DESIGN POINT")
    print("=" * 78)
    print("\n--- Inputs used by the ROM ---")
    for k, v in res.inputs_used.items():
        print(f"  {k:28s}: {v:12.4g}" if isinstance(v, float) else f"  {k:28s}: {v}")

    print("\n--- Flow streams (energy-conserving; all join the chamber) ---")
    print(f"  {'stream':44s} {'kg/s':>7s} {'T_in K':>8s} {'T_out K':>8s} {'Q MW':>8s}")
    print(f"  {'fuel-element channels (solved)':44s} {co.mdot_core:7.3f} "
          f"{res.inputs_used['Tb_in_K']:8.1f} {co.T_core_exit:8.1f} {co.P_core_W/1e6:8.1f}")
    for r in co.stream_table:
        print(f"  {r['name'][:44]:44s} {r['mdot']:7.3f} {r['T_in']:8.1f} {r['T_out']:8.1f} {r['Q']/1e6:8.1f}")
    if co.mdot_struct > 0:
        print(f"  {'hydraulic structural stream (solved)':44s} {co.mdot_struct:7.3f} "
              f"{res.inputs_used['Tb_in_K']:8.1f} {co.T_struct_exit:8.1f} {co.Q_struct_W/1e6:8.1f}")
    print(f"  reactor {res.power_MW:.1f} MW -> downstream of core inlet {co.P_downstream_W/1e6:.1f} MW "
          f"(upstream heating {res.inputs_used['upstream_heating_fraction']:.1%})")

    print("\n--- Core and chamber ---")
    print(f"  Fuel-exit gas T0 (core stream) : {res.T_fuel_exit_K:8.1f} K   (static {ch.T_exit:.1f} K)")
    hot_tag = (f"hot channel Fr={res.inputs_used['radial_peaking']:.2f}"
               if co.hot is not None else "average channel")
    print(f"  Peak fuel-exit gas T0          : {res.T_exit_peak_K:8.1f} K   ({hot_tag})")
    print(f"  Mixed chamber T0               : {res.T_chamber_K:8.1f} K   <- nozzle inlet")
    print(f"  Chamber p0                     : {res.P_chamber_Pa/1e6:8.3f} MPa  (core-exit isentropic p0 "
          f"{co.p_core_stag/1e6:.3f}, static {ch.p[-1]/1e6:.3f}; plenum loss "
          f"{(co.p_core_stag-co.p_chamber)/1e6:.3f})")
    print(f"  Core pressure drop             : {(ch.p_drop+ch.p_inlet_loss)/1e6:8.3f} MPa  (channel {ch.p_drop/1e6:.3f} + inlet orifice {ch.p_inlet_loss/1e6:.3f})   exit Mach {ch.M_exit:.3f}")
    print(f"  Max wall temperature           : {res.Tw_max_K:8.1f} K   ({hot_tag})")
    print(f"  Peak solid-fuel temperature    : {res.T_fuel_max_K:8.1f} K   (avg channel "
          f"{res.T_fuel_avg_channel_K:.0f} K) [{res.fuel_cell_source}]")
    nr = co.neut
    if nr is not None:
        print(f"  Axial shape                    : predicted, peak {nr.peaking:.3f} at x = {nr.x_peak:.3f} m "
              f"({len(co.shape_history)} it., converged={co.shape_converged}); "
              f"k_eff(no poison) {nr.k_eff0:.3f} UNCALIBRATED")
    else:
        print(f"  Axial shape                    : prescribed ({co.shape_model})")

    print(f"\n--- Nozzle / performance ({n.flow_model}) ---")
    print(f"  Isp, Finseth convention        : {res.Isp_equiv_s:8.1f} s   (17.17*sqrt(T_fuel_exit); a fuel-exit metric)")
    print(f"  Isp, ideal vac, mixed chamber  : {n.Isp_ideal_vac:8.1f} s")
    print(f"  Isp, delivered (incl. bleed)   : {res.Isp_delivered_s:8.1f} s   <- what the engine delivers")
    print(f"  c*                             : {n.cstar:8.0f} m/s")
    print(f"  Thrust (vacuum)                : {res.thrust_kN:8.1f} kN  ({res.thrust_kN*1000/4.448:.0f} lbf)")
    print(f"  Isp eq/frozen/pure-H2 (ideal)  : " + " / ".join(f"{v:.1f}" for v in res.flow_model_Isp.values()) + " s")
    print(f"  Hot-bleed: pump {res.cycle.pump_power/1e6:.2f} MW, bleed {res.cycle.bleed_fraction:.2%}")
    print(f"  Engine dry mass (parametric)   : {res.engine_dry_kg:8.0f} kg   T/W {res.thrust_to_weight:.2f}")

    if res.closure:
        print("\n--- Closure inference (data reduction; NOT predictions) ---")
        for k, v in res.closure.items():
            print(f"  {k:34s}: {v:12.5g}")
    print("\n" + dg.format_report(res.diag))
    L = res.diag.ledger
    print("\n--- Energy ledger ---")
    print(f"  Thermal power {L['power_thermal_MW']:.1f} MW -> jet kinetic {L['jet_kinetic_power_MW']:.1f} MW "
          f"(eta {L['thermal_to_jet_eff']:.1%}); pump {L['pump_power_MW']:.2f} MW ({L['pump_over_thermal']:.2%})")
    if res.residuals:
        print("\n--- Residuals (model - card) ---")
        for k, v in res.residuals.items():
            print(f"  {k:20s}: {_fmt_residual(k, v)}")
    print("=" * 78)


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def write_csv(res, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    tag, ch, co = res.tag, res.channel, res.core
    summary = {
        "tag": tag, "card_id": res.card.id if res.card else "synthetic",
        "power_MW": res.power_MW,
        "T_fuel_exit_K": res.T_fuel_exit_K, "T_exit_peak_K": res.T_exit_peak_K,
        "T_chamber_K": res.T_chamber_K, "P_chamber_MPa": res.P_chamber_Pa / 1e6,
        "Tw_max_K": res.Tw_max_K, "T_fuel_max_K": res.T_fuel_max_K,
        "T_fuel_avg_channel_K": res.T_fuel_avg_channel_K,
        "p_drop_core_MPa": ch.p_drop / 1e6, "M_exit": ch.M_exit,
        "Isp_finseth_equiv_s": res.Isp_equiv_s, "Isp_delivered_s": res.Isp_delivered_s,
        "Isp_ideal_vac_mixed_s": res.nozzle.Isp_ideal_vac, "cstar_m_s": res.nozzle.cstar,
        "thrust_kN": res.thrust_kN, "mdot_core_kg_s": co.mdot_core,
        "mdot_prescribed_kg_s": co.mdot_prescribed, "mdot_struct_kg_s": co.mdot_struct,
        "bleed_fraction": res.cycle.bleed_fraction,
        "engine_dry_kg": res.engine_dry_kg, "thrust_to_weight": res.thrust_to_weight,
    }
    summary.update({f"residual_{k}": v for k, v in res.residuals.items()})
    summary.update({f"input_{k}": v for k, v in res.inputs_used.items()})
    summary.update({f"closed_{k}": v for k, v in res.closure.items()})
    summary.update(res.diag.flat())
    with open(out_dir / f"{tag}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader(); w.writerow(summary)
    print(f"  wrote {out_dir / f'{tag}_summary.csv'}")

    d = res.diag
    with open(out_dir / f"{tag}_profiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "Tb_K", "Tw_K", "Tfuel_max_K", "shape_rel", "p_Pa", "u_m_s", "rho_kg_m3",
                    "Mach", "q_prime_W_m", "h_total_J_kg", "alpha_H", "Re", "htc_W_m2K",
                    "Q_cum_W_per_ch", "H_cum_W_per_ch"])
        for i in range(len(ch.x)):
            w.writerow([f"{ch.x[i]:.6f}", f"{ch.Tb[i]:.2f}", f"{ch.Tw[i]:.2f}",
                        f"{res.T_fuel_profile[i]:.2f}", f"{ch.q_prime[i]/np.mean(ch.q_prime):.4f}",
                        f"{ch.p[i]:.1f}", f"{ch.u[i]:.2f}", f"{ch.rho[i]:.4f}", f"{ch.M[i]:.4f}",
                        f"{ch.q_prime[i]:.1f}", f"{ch.h_t[i]:.1f}", f"{ch.alpha[i]:.3e}",
                        f"{ch.Re[i]:.0f}", f"{ch.htc[i]:.1f}",
                        f"{d.cumulative_Q[i]:.3f}", f"{d.cumulative_H[i]:.3f}"])
    print(f"  wrote {out_dir / f'{tag}_profiles.csv'}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("  matplotlib not available - skipping plots")
        return None


def make_plots(res, out_dir: Path):
    plt = _plt()
    if plt is None:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    ch, d, co = res.channel, res.diag, res.core
    x_cm = ch.x * 100.0
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
    fig.suptitle(f"NTP ROM axial profiles - {res.card.name if res.card else res.tag} ({res.tag})", fontsize=13)

    ax = axes[0, 0]
    ax.plot(x_cm, ch.Tb, "b-", lw=1.8, label="Bulk gas $T_b$")
    ax.plot(x_cm, ch.Tw, "r--", lw=1.5, label="Wall $T_w$")
    ax.plot(x_cm, res.T_fuel_profile, "m-.", lw=1.5, label="Peak fuel $T$ (avg channel)")
    if co.Tf_peak_hot is not None:
        ax.plot(x_cm, co.Tf_peak_hot, "m:", lw=1.8, label="Peak fuel $T$ (hot channel)")
    opc = None
    if res.card and res.card.operating_points:
        opc = res.card.operating_points[min(len(res.card.operating_points) - 1,
                                            0 if "-op" not in res.tag else int(res.tag.split("-op")[1]))]
    if opc is not None and opc.T_exit_gas_K is not None:
        ax.axhline(opc.T_exit_gas_K.value, color="k", ls=":", lw=1.2,
                   label=f"Card fuel-exit gas {opc.T_exit_gas_K.value:.0f} K")
    ax.axhline(res.T_chamber_K, color="g", ls=":", lw=1.2, label=f"Mixed chamber {res.T_chamber_K:.0f} K")
    ax.set(xlabel="Axial location (cm)", ylabel="Temperature (K)", title="Temperature")
    ax.legend(fontsize=6.5); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(x_cm, ch.p / 1e6, "g-", lw=1.8)
    ax.set(xlabel="Axial location (cm)", ylabel="Static pressure (MPa)", title="Pressure")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 2]
    ax.plot(x_cm, ch.M, "m-", lw=1.8)
    ax.set(xlabel="Axial location (cm)", ylabel="Mach (equilibrium)", title="Mach / velocity")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx(); ax2.plot(x_cm, ch.u, "c--", lw=1.2, alpha=0.7)
    ax2.set_ylabel("Velocity (m/s)", color="c")

    ax = axes[1, 0]
    sh = ch.q_prime / np.mean(ch.q_prime)
    ax.plot(x_cm, sh, "k-", lw=2, label=f"{co.shape_model} shape (peak {sh.max():.2f})")
    cosref = np.cos(np.pi * (ch.x / ch.x[-1] - 0.5)); cosref = cosref / np.mean(cosref)
    ax.plot(x_cm, cosref, "0.6", ls="--", lw=1.2, label="pure cosine (reference)")
    ax.set(xlabel="Axial location (cm)", ylabel="Relative power", title="Axial power shape (inlet at left)")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(x_cm, d.cumulative_Q / 1e3, "k-", lw=2, label="int q' dx")
    ax.plot(x_cm, d.cumulative_H / 1e3, "r--", lw=1.5, label="mdot (h_t - h_t,0)")
    ax.set(xlabel="Axial location (cm)", ylabel="Per-channel energy (kW)",
           title="Energy conservation (should overlay)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    nr = co.neut
    if nr is not None:
        ax.plot(nr.xc * 100, nr.dk_T * 100, "r-", lw=1.6, label="fuel-T feedback")
        ax.plot(nr.xc * 100, nr.dk_rho * 100, "b-", lw=1.6, label="propellant-density feedback")
        ax.set(xlabel="Axial location (cm)", ylabel="dk_inf / k_inf (%)", title="Local feedback driving the shape")
        ax.legend(fontsize=7)
    else:
        ax.semilogy(x_cm, np.maximum(ch.alpha, 1e-12), "b-", lw=1.8)
        ax.set(xlabel="Axial location (cm)", ylabel="Dissociation alpha", title="Equilibrium dissociation")
    ax.grid(True, alpha=0.3, which="both")
    fig.savefig(out_dir / f"{res.tag}_profiles.png", dpi=150); plt.close(fig)
    print(f"  wrote {out_dir / f'{res.tag}_profiles.png'}")


def _comparison_pairs(res, opc):
    pairs = [("Power\n(MW)", res.power_MW, opc.power_MW.value)]
    if opc.T_exit_gas_K is not None:
        pairs.append(("Fuel-exit T\n(K)", res.T_fuel_exit_K, opc.T_exit_gas_K.value))
    if opc.T_chamber_K is not None:
        pairs.append(("Chamber T\n(K)", res.T_chamber_K, opc.T_chamber_K.value))
    if opc.T_exit_peak_K is not None:
        pairs.append(("Peak exit T\n(K)", res.T_exit_peak_K, opc.T_exit_peak_K.value))
    if opc.Isp_s is not None:
        pairs.append(("Isp (Finseth)\n(s)", res.Isp_equiv_s, opc.Isp_s.value))
    if opc.chamber_pressure_Pa is not None:
        pairs.append(("P_chamber\n(MPa)", res.P_chamber_Pa / 1e6, opc.chamber_pressure_Pa.value / 1e6))
    if opc.mdot_kg_s is not None:
        pairs.append(("mdot\n(kg/s)", res.inputs_used["mdot_total_kg_s"], opc.mdot_kg_s.value))
    return pairs


def make_comparison_plot(res, out_dir: Path):
    if res.card is None or not res.card.operating_points:
        return
    plt = _plt()
    if plt is None:
        return
    oi = int(res.tag.split("-op")[1]) if "-op" in res.tag else 0
    pairs = _comparison_pairs(res, res.card.operating_points[oi])
    out_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(pairs)); w = 0.35
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    b1 = ax.bar(x - w / 2, [p[2] for p in pairs], w, label="Finseth card", color="#4C72B0", edgecolor="k")
    b2 = ax.bar(x + w / 2, [p[1] for p in pairs], w, label="ROM", color="#DD8452", edgecolor="k")
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in pairs], fontsize=8)
    ax.set_title(f"ROM vs Finseth - {res.card.name}: {res.card.operating_points[oi].name}")
    ax.legend(fontsize=9); ax.grid(True, axis="y", alpha=0.3); ax.set_yscale("log")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.0f}" if h > 10 else f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    lines = [f"{k}: {_fmt_residual(k, v).strip()}" for k, v in res.residuals.items()]
    if lines:
        ax.text(0.02, 0.98, "Residuals (model - card)\n" + "\n".join(lines), transform=ax.transAxes,
                fontsize=8, va="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    fig.savefig(out_dir / f"{res.tag}_comparison.png", dpi=150); plt.close(fig)
    print(f"  wrote {out_dir / f'{res.tag}_comparison.png'}")


def make_combined_comparison(results, out_dir: Path):
    plt = _plt()
    if plt is None or not results:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    fig.suptitle("ROM vs Finseth - summary", fontsize=13)
    specs = [("Fuel-exit T (K)", lambda r: r.T_fuel_exit_K, lambda o: o.T_exit_gas_K),
             ("Mixed chamber T (K)", lambda r: r.T_chamber_K, lambda o: o.T_chamber_K)]
    for ax, (title, getm, getc) in zip(axes, specs):
        names, mv, cv = [], [], []
        for r in results:
            if r.card is None:
                continue
            oi = int(r.tag.split("-op")[1]) if "-op" in r.tag else 0
            c = getc(r.card.operating_points[oi])
            if c is None:
                continue
            names.append(r.tag); mv.append(getm(r)); cv.append(c.value)
        if not names:
            continue
        x = np.arange(len(names)); w = 0.35
        ax.bar(x - w / 2, cv, w, label="Finseth", color="#4C72B0", edgecolor="k")
        ax.bar(x + w / 2, mv, w, label="ROM", color="#DD8452", edgecolor="k")
        for i, (c, m) in enumerate(zip(cv, mv)):
            ax.annotate(f"{m-c:+.0f}", (i + w / 2, m), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=8, color="darkred")
        ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_title(title)
        ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(out_dir / "combined_comparison.png", dpi=150); plt.close(fig)
    print(f"  wrote {out_dir / 'combined_comparison.png'}")
