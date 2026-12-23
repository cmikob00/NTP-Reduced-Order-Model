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
        print(f"  {'hydraulic bypass (solved, pressure balance)':44s} {co.mdot_struct:7.3f} "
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
        print(f"  Axial shape                    : 3-group diffusion, peak {nr.peaking:.3f} at x = {nr.x_peak:.3f} m "
              f"({len(co.shape_history)} it., converged={co.shape_converged})")
        print("\n--- Neutronics (3-group, composition-built cross sections) ---")
        print(f"  k_eff control out / solved      : {nr.k_eff0:.4f} / {nr.k_eff:.6f}   excess {nr.rho_excess*1e5:,.0f} pcm"
              f"   control: {nr.control_mode} (Sigma = {nr.control_sigma:.3g} /cm)")
        print(f"  radial peaking F_r              : {nr.radial_peaking:.3f}   neutron temperature {nr.T_n_K:.0f} K   "
              f"flux fractions fast/epi/th = {nr.spectrum[0]:.3f}/{nr.spectrum[1]:.3f}/{nr.spectrum[2]:.3f}")
        if nr.zone_multipliers is not None and len(nr.zone_multipliers) > 1:
            m = nr.zone_multipliers
            print(f"  radial loading zoning (v10.2)   : {len(m)} equal-area rings designed for flat power; "
                  f"U loading {m.min():.2f}-{m.max():.2f} x mean (outer/inner {m[-1]/m[0]:.2f}); "
                  f"zone power at this state {nr.zone_power.min():.3f}-{nr.zone_power.max():.3f}")
        else:
            print("  radial loading zoning           : none (uniform U loading)")
        ecp = res.inputs_used.get("element_channel_peaking", 1.0)
        print(f"  hot-channel factor              : F_r(core) {nr.radial_peaking:.3f} x in-element "
              f"{ecp:.3f} = {nr.radial_peaking * ecp:.3f}")
        for fl in nr.flags:
            print(f"  FLAG: {fl}")
        e = co.energy
        if e is not None:
            print(f"  energy deposition               : fuel {e.fuel:.3%}, coolant gas {e.coolant:.3%}, moderator "
                  f"{e.moderator:.3%}, support {e.support:.3%}, upstream {e.upstream:.3%}")
            print(f"                                    gamma escape P = {e.gamma_escape_prob:.3f}, neutron leakage "
                  f"{e.neutron_leak_frac:.3f} per born neutron, {e.detail.get('MeV_per_fission', 0):.1f} MeV/fission")
        kp = nr.kinetics
        if kp is not None:
            print(f"  kinetics                        : f238 = {kp.f238:.4f}, beta = {kp.beta_total:.5f}, "
                  f"Lambda = {kp.Lambda_s:.3e} s")
            print(f"  reactivity coefficients         : fuel {kp.alpha_fuel_per_K*1e5:+.3f} pcm/K, moderator "
                  f"{kp.alpha_mod_per_K*1e5:+.3f} pcm/K, H2 {kp.alpha_H2_per_kgm3*1e5:+.1f} pcm per kg/m^3")
            sp = res.spec
            if sp is not None and any(v is not None for v in (sp.f238, sp.beta_total, sp.alpha_T_per_K)):
                print(f"  reference values in spec       : f238={sp.f238} beta={sp.beta_total} "
                      f"Lambda={sp.Lambda_s} alpha_T={sp.alpha_T_per_K} (comparison only)")
    else:
        print(f"  Axial shape                    : prescribed ({co.shape_model})")

    print(f"\n--- Nozzle / performance ({n.flow_model}) ---")
    print(f"  Isp, delivered (ROM)           : {res.Isp_delivered_s:8.1f} s   <- first-principles: F/(mdot g0), mixed chamber + bleed")
    print(f"  Isp, ideal vac, mixed chamber  : {n.Isp_ideal_vac:8.1f} s   <- nozzle ideal from mixed T0, p0")
    print(f"  Isp, Finseth (ROM T_exit)      : {res.Isp_equiv_s:8.1f} s   <- 17.17*sqrt(T_fuel_exit); card-comparison metric only")
    if res.card and res.card.operating_points:
        oi = res.op_index
        oi = min(oi, len(res.card.operating_points) - 1)
        opc = res.card.operating_points[oi]
        if opc.Isp_s is not None:
            dF = res.Isp_equiv_s - opc.Isp_s.value
            print(f"  Isp, Finseth (card)            : {opc.Isp_s.value:8.1f} s   <- residual Finseth (ROM-card) = {dF:+.1f} s")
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
        "Isp_delivered_s": res.Isp_delivered_s,          # ROM first-principles F/(mdot g0)
        "Isp_finseth_equiv_s": res.Isp_equiv_s,          # 17.17√T_exit (card-comparison metric)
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
                                            res.op_index)]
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
        for g, (nm, c) in enumerate((("fast", "r"), ("epithermal", "g"), ("thermal", "b"))):
            ax.plot(nr.xc * 100, nr.phi[g] / nr.phi[g].max(), c + "-", lw=1.6, label=f"{nm} flux")
        ax.plot(nr.xc * 100, nr.shape / nr.shape.max(), "k--", lw=1.4, label="fission power")
        ax.set(xlabel="Axial location (cm)", ylabel="relative", title="3-group axial flux / power")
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
        # Card Isp is Finseth convention — residual only against ROM Finseth.
        pairs.append(("Isp Finseth\n(s)", res.Isp_equiv_s, opc.Isp_s.value))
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
    oi = res.op_index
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
            oi = r.op_index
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


# ---------------------------------------------------------------------------
# Master results table + Thrust vs Isp summary
# ---------------------------------------------------------------------------
def _op_for_result(res):
    """Return the operating-point card object used for this result, or None."""
    if res.card is None or not res.card.operating_points:
        return None
    oi = res.op_index
    oi = min(oi, len(res.card.operating_points) - 1)
    return res.card.operating_points[oi]


def write_all_results_csv(results, out_dir: Path, filename: str = "all_results.csv"):
    """Write one row per run to a single CSV (ideal for batch / Bayesian prep)."""
    if not results:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for res in results:
        opc = _op_for_result(res)
        has_measured_isp = bool(opc is not None and opc.Isp_s is not None)
        has_measured_thrust = bool(opc is not None and opc.thrust_N is not None)
        row = {
            "tag": res.tag,
            "card_id": res.card.id if res.card else "synthetic",
            "card_name": res.card.name if res.card else "synthetic",
            "program": getattr(res.card, "program", "") if res.card else "",
            "test_class": _test_class(res.card),  # reactor | engine | soviet | synthetic
            "test_date": getattr(res.card, "test_date", "") if res.card else "",
            "data_quality": getattr(res.card, "data_quality", "") if res.card else "",
            "power_MW": res.power_MW,
            "T_fuel_exit_K": res.T_fuel_exit_K,
            "T_exit_peak_K": res.T_exit_peak_K,
            "T_chamber_K": res.T_chamber_K,
            "P_chamber_MPa": res.P_chamber_Pa / 1e6,
            "Tw_max_K": res.Tw_max_K,
            "T_fuel_max_K": res.T_fuel_max_K,
            "Isp_delivered_s": res.Isp_delivered_s,          # ROM first-principles F/(mdot g0)
            "Isp_finseth_equiv_s": res.Isp_equiv_s,          # 17.17√T_exit (card-comparison metric)
            "Isp_ideal_vac_mixed_s": res.nozzle.Isp_ideal_vac,
            "thrust_kN": res.thrust_kN,
            "mdot_total_kg_s": res.inputs_used.get("mdot_total_kg_s"),
            "mdot_core_kg_s": res.core.mdot_core,
            "bleed_fraction": res.cycle.bleed_fraction,
            "engine_dry_kg": res.engine_dry_kg,
            "thrust_to_weight": res.thrust_to_weight,
            "has_measured_Isp": has_measured_isp,
            "has_measured_thrust": has_measured_thrust,
            "card_Isp_s": opc.Isp_s.value if has_measured_isp else None,
            "card_thrust_kN": (opc.thrust_N.value / 1e3) if has_measured_thrust else None,
            "card_T_exit_gas_K": opc.T_exit_gas_K.value if (opc and opc.T_exit_gas_K) else None,
            "card_T_chamber_K": opc.T_chamber_K.value if (opc and opc.T_chamber_K) else None,
            "card_power_MW": opc.power_MW.value if (opc and opc.power_MW) else None,
            "card_mdot_kg_s": opc.mdot_kg_s.value if (opc and opc.mdot_kg_s) else None,
        }
        for k, v in (res.residuals or {}).items():
            row[f"residual_{k}"] = v
        rows.append(row)

    # Union of all keys (first row's order, then any extra residual_* from later cards)
    fieldnames = list(rows[0].keys())
    seen = set(fieldnames)
    for row in rows[1:]:
        for k in row:
            if k not in seen:
                fieldnames.append(k)
                seen.add(k)

    path = out_dir / filename
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path}  ({len(rows)} rows)")


# Engine / NTR system tests (breadboard or flight-like) vs pure reactor tests.
_ENGINE_SYSTEM_IDS = frozenset({"nrx-est", "xe-prime"})


def _test_class(card) -> str:
    """Classify a card as reactor, engine-system, or other (e.g. Soviet NRE)."""
    if card is None:
        return "synthetic"
    cid = (card.id or "").lower()
    prog = (getattr(card, "program", "") or "").lower()
    if cid in _ENGINE_SYSTEM_IDS:
        return "engine"
    if "soviet" in prog or cid.startswith("rd-"):
        return "soviet"
    return "reactor"


def make_thrust_isp_plot(results, out_dir: Path, filename: str = "thrust_vs_isp.png"):
    """
    Thrust vs specific impulse — dual Isp representation.

    Two ROM Isp values are always distinct:

      1. ROM delivered Isp  = F / (mdot g0) from the mixed chamber + nozzle + bleed
         → first-principles code output (primary design metric)
      2. ROM Finseth Isp    = 17.17 √T_fuel_exit
         → same convention as the cards (used only for residual vs Finseth)

    Plot elements
    -------------
    Large markers     ROM *delivered* Isp vs ROM thrust
                      shape = test class (○ reactor, ◇ engine/NTR, ★ Soviet)
    Small + crosses   ROM *Finseth* Isp at the same thrust (card-comparison metric)
    Grey open squares card Finseth Isp at ROM thrust
    Dashed line       ΔIsp Finseth (ROM Finseth − card Finseth)
    Blue triangles    card-reported thrust + Isp when both exist
    """
    plt = _plt()
    if plt is None or not results:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    markers = {"reactor": "o", "engine": "D", "soviet": "*", "synthetic": "s"}
    colors = {"reactor": "#2ca02c", "engine": "#17becf", "soviet": "#d62728",
              "synthetic": "#7f7f7f"}
    class_label = {"reactor": "reactor test", "engine": "engine/NTR system",
                   "soviet": "Soviet NRE", "synthetic": "synthetic"}

    records = []
    for res in results:
        opc = _op_for_result(res)
        tclass = _test_class(res.card)
        has_isp = bool(opc is not None and opc.Isp_s is not None)
        has_thrust = bool(opc is not None and opc.thrust_N is not None)
        records.append({
            "tag": res.tag,
            "tclass": tclass,
            "isp_delivered": res.Isp_delivered_s,   # pure ROM output
            "isp_finseth": res.Isp_equiv_s,         # 17.17√T_exit for card residual
            "thrust_rom": res.thrust_kN,
            "isp_card": opc.Isp_s.value if has_isp else None,
            "thrust_card": (opc.thrust_N.value / 1e3) if has_thrust else None,
            "has_isp": has_isp,
            "has_thrust": has_thrust,
        })

    fig, ax = plt.subplots(figsize=(11.5, 7.5), constrained_layout=True)
    legend_seen = set()

    def _leg(key, handle):
        if key not in legend_seen:
            legend_seen.add(key)
            handle.set_label(key)

    # --- Primary: ROM delivered Isp (first-principles) ---
    by_class = {}
    for r in records:
        by_class.setdefault(r["tclass"], []).append(r)

    for tc, pts in by_class.items():
        mk = markers.get(tc, "o")
        c = colors.get(tc, "#333")
        filled_pts = [p for p in pts if p["has_thrust"]]
        open_pts = [p for p in pts if not p["has_thrust"]]
        if filled_pts:
            h = ax.scatter([p["isp_delivered"] for p in filled_pts],
                           [p["thrust_rom"] for p in filled_pts],
                           s=120 if mk != "*" else 170, c=c, marker=mk,
                           edgecolors="k", linewidths=0.9, zorder=3)
            _leg(f"ROM delivered Isp · {class_label.get(tc, tc)} (card had thrust)", h)
        if open_pts:
            h = ax.scatter([p["isp_delivered"] for p in open_pts],
                           [p["thrust_rom"] for p in open_pts],
                           s=120 if mk != "*" else 170, marker=mk,
                           facecolors="none", edgecolors=c, linewidths=1.7, zorder=3)
            _leg(f"ROM delivered Isp · {class_label.get(tc, tc)}", h)
        for p in pts:
            ax.annotate(p["tag"], (p["isp_delivered"], p["thrust_rom"]),
                        textcoords="offset points", xytext=(6, 5),
                        fontsize=7, color=c, fontweight="medium")

    # --- Secondary: ROM Finseth Isp (same thrust) — small + markers ---
    first_finseth_rom = True
    for r in records:
        h = ax.scatter([r["isp_finseth"]], [r["thrust_rom"]],
                       s=55, marker="+", c="#444444", linewidths=1.4, zorder=4)
        if first_finseth_rom:
            h.set_label("ROM Finseth Isp (17.17√T_exit)  ·  card-comparison metric")
            first_finseth_rom = False

    # --- Card Finseth Isp residual (horizontal dashed, Finseth-to-Finseth) ---
    first_isp_only = True
    for r in records:
        if r["isp_card"] is not None and r["thrust_card"] is None:
            ax.plot([r["isp_finseth"], r["isp_card"]],
                    [r["thrust_rom"], r["thrust_rom"]],
                    color="#555555", linewidth=0.9, linestyle="--", alpha=0.75, zorder=2)
            h = ax.scatter([r["isp_card"]], [r["thrust_rom"]],
                           s=45, marker="s", facecolors="none",
                           edgecolors="#555555", linewidths=1.2, zorder=4)
            if first_isp_only:
                h.set_label("Card Finseth Isp  ·  dashed = ΔIsp (Finseth ROM − card)")
                first_isp_only = False

    # --- Card reported thrust + Isp ---
    first_both = True
    for r in records:
        if r["isp_card"] is not None and r["thrust_card"] is not None:
            ax.plot([r["isp_card"], r["isp_delivered"]],
                    [r["thrust_card"], r["thrust_rom"]],
                    color="#1f77b4", linewidth=1.2, linestyle="-", alpha=0.8, zorder=2)
            h = ax.scatter([r["isp_card"]], [r["thrust_card"]],
                           s=70, c="#1f77b4", marker="^",
                           edgecolors="k", linewidths=0.7, zorder=5)
            if first_both:
                h.set_label("Card reported (thrust + Isp)  ·  line → ROM delivered")
                first_both = False
            ax.annotate(r["tag"] + " (card)", (r["isp_card"], r["thrust_card"]),
                        textcoords="offset points", xytext=(5, -12),
                        fontsize=6.5, color="#1f77b4")

    ax.set_xlabel("Specific impulse (s)", fontsize=11)
    ax.set_ylabel("Vacuum thrust (kN)", fontsize=11)
    ax.set_title(
        "NTP ROM – Thrust vs Specific Impulse\n"
        "Large markers = ROM *delivered* Isp (F/mdot/g0)   + = ROM Finseth Isp (17.17√T_exit)\n"
        "Grey squares = card Finseth Isp; dashed = Finseth residual   "
        "Blue △ = card thrust+Isp",
        fontsize=10.5,
    )
    ax.grid(True, alpha=0.35)
    ax.legend(fontsize=7.5, loc="best", framealpha=0.92)

    all_isp, all_th = [], []
    for r in records:
        all_isp.extend([r["isp_delivered"], r["isp_finseth"]])
        all_th.append(r["thrust_rom"])
        if r["isp_card"] is not None:
            all_isp.append(r["isp_card"])
        if r["thrust_card"] is not None:
            all_th.append(r["thrust_card"])
    if all_isp and all_th:
        ax.set_xlim(min(all_isp) - 25, max(all_isp) + 45)
        lo, hi = min(all_th), max(all_th)
        ax.set_ylim(lo * 0.85 if lo > 0 else lo - 5, hi * 1.15)

    path = out_dir / filename
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"  wrote {path}")


def make_observables_parity_plot(results, out_dir: Path,
                                 filename: str = "observables_parity.png"):
    """
    Parity plots for the quantities the cards actually constrain:

      * Fuel-exit gas temperature  T_exit   (Finseth Isp is the same information)
      * Chamber / mixed temperature when reported
      * Chamber pressure
      * Power and mdot  (energy / mass balance)

    Each panel: ROM vs card with 1:1 line.  Points colored by test class.
    Thrust-vs-Isp remains a separate overview figure; this one is for
    calibration fidelity.
    """
    plt = _plt()
    if plt is None or not results:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    colors = {"reactor": "#2ca02c", "engine": "#17becf", "soviet": "#d62728",
              "synthetic": "#7f7f7f"}
    markers = {"reactor": "o", "engine": "D", "soviet": "*", "synthetic": "s"}

    # Collect (card, rom, tag, tclass) for each observable
    series = {
        "T_exit_K": [],
        "T_chamber_K": [],
        "P_chamber_MPa": [],
        "power_MW": [],
        "mdot_kg_s": [],
    }
    for res in results:
        opc = _op_for_result(res)
        if opc is None:
            continue
        tc = _test_class(res.card)
        tag = res.tag

        def _add(key, rom_val, card_u):
            if card_u is None:
                return
            cv = getattr(card_u, "value", card_u)
            if cv is None:
                return
            series[key].append((float(cv), float(rom_val), tag, tc))

        _add("T_exit_K", res.T_fuel_exit_K, opc.T_exit_gas_K)
        _add("T_chamber_K", res.T_chamber_K, opc.T_chamber_K)
        if opc.chamber_pressure_Pa is not None and opc.chamber_pressure_Pa.value is not None:
            series["P_chamber_MPa"].append(
                (opc.chamber_pressure_Pa.value / 1e6, res.P_chamber_Pa / 1e6, tag, tc))
        _add("power_MW", res.power_MW, opc.power_MW)
        mdot_rom = res.inputs_used.get("mdot_total_kg_s")
        if mdot_rom is not None:
            _add("mdot_kg_s", mdot_rom, opc.mdot_kg_s)

    panels = [
        ("T_exit_K", "Fuel-exit gas T (K)", "Primary thermo constraint"),
        ("T_chamber_K", "Chamber / mixed T (K)", "Mixing + energy closure"),
        ("P_chamber_MPa", "Chamber pressure (MPa)", "Hydraulic constraint"),
        ("power_MW", "Reactor power (MW)", "Energy input"),
        ("mdot_kg_s", r"Mass flow $\dot{m}$ (kg/s)", "Mass balance"),
    ]
    # Drop empty panels
    panels = [(k, title, note) for k, title, note in panels if series[k]]
    if not panels:
        print("  (no card observables available for parity plot)")
        return

    n = len(panels)
    ncols = 3 if n > 3 else n
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4.0 * nrows),
                             constrained_layout=True)
    if n == 1:
        axes = [axes]
    else:
        axes = list(np.array(axes).ravel())

    legend_handles = {}
    for ax, (key, title, note) in zip(axes, panels):
        pts = series[key]
        by_tc = {}
        for cv, rv, tag, tc in pts:
            by_tc.setdefault(tc, []).append((cv, rv, tag))

        all_c, all_r = [], []
        for tc, group in by_tc.items():
            xs = [g[0] for g in group]
            ys = [g[1] for g in group]
            labs = [g[2] for g in group]
            all_c.extend(xs)
            all_r.extend(ys)
            h = ax.scatter(xs, ys, s=70 if markers.get(tc) != "*" else 110,
                           c=colors.get(tc, "#333"), marker=markers.get(tc, "o"),
                           edgecolors="k", linewidths=0.6, zorder=3)
            if tc not in legend_handles:
                legend_handles[tc] = h
            for x, y, lab in zip(xs, ys, labs):
                ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 3),
                            fontsize=6.5, color=colors.get(tc, "#333"))

        lo = min(all_c + all_r)
        hi = max(all_c + all_r)
        pad = 0.05 * (hi - lo) if hi > lo else 1.0
        lim = (lo - pad, hi + pad)
        ax.plot(lim, lim, "k--", lw=1.0, alpha=0.7, zorder=1, label="1:1")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Card (Finseth)", fontsize=9)
        ax.set_ylabel("ROM", fontsize=9)
        ax.set_title(f"{title}\n{note}", fontsize=10)
        ax.grid(True, alpha=0.35)

        # Mean residual annotation
        resids = [rv - cv for cv, rv, _, _ in pts]
        mean_r = float(np.mean(resids))
        rms_r = float(np.sqrt(np.mean(np.square(resids))))
        ax.text(0.03, 0.97, f"n={len(pts)}\nmean Δ={mean_r:+.1f}\nRMS={rms_r:.1f}",
                transform=ax.transAxes, fontsize=8, va="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85))

    for ax in axes[len(panels):]:
        ax.set_visible(False)

    class_names = {"reactor": "reactor test", "engine": "engine/NTR system",
                   "soviet": "Soviet NRE", "synthetic": "synthetic"}
    handles = [legend_handles[tc] for tc in legend_handles]
    labels = [class_names.get(tc, tc) for tc in legend_handles]
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(4, len(handles)),
                   fontsize=9, framealpha=0.92,
                   bbox_to_anchor=(0.5, -0.02) if nrows > 1 else (0.5, -0.05))

    fig.suptitle(
        "ROM vs Finseth — primary calibration observables\n"
        "(parity plots; dashed = 1:1 · Finseth Isp ≡ T_exit information)",
        fontsize=12,
    )
    path = out_dir / filename
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


# ---------------------------------------------------------------------------
# HEU vs HALEU comparison
# ---------------------------------------------------------------------------
_CMP_KEYS = [
    ("k_eff, control out", lambda r: r.core.neut.k_eff0 if r.core.neut else float("nan"), "{:.4f}"),
    ("excess reactivity (pcm)", lambda r: r.core.neut.rho_excess * 1e5 if r.core.neut else float("nan"), "{:,.0f}"),
    ("control mode", lambda r: r.core.neut.control_mode if r.core.neut else "-", "{}"),
    ("U-235 mass (kg)", lambda r: _u_mass(r, "U235"), "{:.1f}"),
    ("U-238 mass (kg)", lambda r: _u_mass(r, "U238"), "{:.1f}"),
    ("f238 (fission neutrons from U-238)", lambda r: _kp(r, "f238"), "{:.4f}"),
    ("beta_total", lambda r: _kp(r, "beta_total"), "{:.5f}"),
    ("Lambda (s)", lambda r: _kp(r, "Lambda_s"), "{:.3e}"),
    ("alpha_fuel (pcm/K)", lambda r: _kp(r, "alpha_fuel_per_K", 1e5), "{:+.3f}"),
    ("alpha_moderator (pcm/K)", lambda r: _kp(r, "alpha_mod_per_K", 1e5), "{:+.3f}"),
    ("alpha_H2 (pcm per kg/m3)", lambda r: _kp(r, "alpha_H2_per_kgm3", 1e5), "{:+.1f}"),
    ("radial peaking F_r", lambda r: r.core.radial_peaking, "{:.3f}"),
    ("axial peaking", lambda r: r.core.neut.peaking if r.core.neut else float("nan"), "{:.3f}"),
    ("upstream heating", lambda r: r.core.upstream_fraction, "{:.3%}"),
    ("T fuel exit (K)", lambda r: r.T_fuel_exit_K, "{:.1f}"),
    ("T chamber (K)", lambda r: r.T_chamber_K, "{:.1f}"),
    ("peak fuel T (K)", lambda r: r.T_fuel_max_K, "{:.1f}"),
    ("Isp delivered (s)", lambda r: r.Isp_delivered_s, "{:.1f}"),
    ("thrust (kN)", lambda r: r.thrust_kN, "{:.1f}"),
]


def _kp(r, k, scale=1.0):
    n = r.core.neut
    if n is None or n.kinetics is None:
        return float("nan")
    return getattr(n.kinetics, k) * scale


def _u_mass(r, nuc):
    lay = r.layout
    if lay is None:
        return float("nan")
    N = lay.fuel.composition().get(nuc, 0.0)            # atoms/(b cm)
    A = 235.044 if nuc == "U235" else 238.051
    return N * 1e24 * A / 6.02214076e23 * lay.frac["fuel"] * lay.volume_m3 * 1e6 / 1e3


def print_compare(results):
    print("\n" + "=" * 78)
    print("HEU vs HALEU — same core, enrichment swapped")
    print("=" * 78)
    print(f"  {'quantity':36s}" + "".join(f"{r.tag[-12:]:>20s}" for r in results))
    for nm, fn, fmt in _CMP_KEYS:
        vals = []
        for r in results:
            try:
                vals.append(fmt.format(fn(r)))
            except Exception:
                vals.append("n/a")
        print(f"  {nm:36s}" + "".join(f"{v:>20s}" for v in vals))


def write_compare_csv(results, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "heu_vs_haleu.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity"] + [r.tag for r in results])
        for nm, fn, _ in _CMP_KEYS:
            row = [nm]
            for r in results:
                try:
                    row.append(fn(r))
                except Exception:
                    row.append("")
            w.writerow(row)
    print(f"  wrote {out_dir / 'heu_vs_haleu.csv'}")
