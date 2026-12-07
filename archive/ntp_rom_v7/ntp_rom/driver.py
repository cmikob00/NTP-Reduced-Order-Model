#!/usr/bin/env python3
"""
End-to-end NTP Reduced-Order Model driver  (v2)
===============================================
Predictive ROM: geometry, mdot, inlet state and heat source are inputs.
The model predicts T0_exit, dP, Isp, thrust, peak fuel T, etc.  Residuals
against historic cards are reported for later Bayesian calibration, together
with conservation diagnostics (see diagnostics.py).

Outputs
-------
- Console report (incl. conservation / closure diagnostics)
- CSV summary + axial profiles  (results/<tag>_summary.csv, _profiles.csv)
- PNG plots                      (results/<tag>_profiles.png, _comparison.png)

Usage
-----
    python run_ntp_rom.py pewee | nrx | both | synthetic
    python -m ntp_rom.driver --card-file mycard.json [--card-file other.json]
    options: --nozzle-flow heated|total  --flow-model equilibrium|frozen
             --k-fuel 35  --ht-exp 0.55  --eps 100  --eta-noz 0.96

Flow bookkeeping
----------------
A card's reported mdot may exceed the flow actually heated by the core
(heated_frac < 1 is the legacy knob).  By default the nozzle/thrust use the
HEATED flow (energy-consistent); --nozzle-flow total reproduces v1 (all
reported flow expanded at the heated-stream Isp, which over-predicts thrust).
The energy-closure diagnostics report the heated fraction that card data imply.
"""
from __future__ import annotations
import argparse, sys, os, csv
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from pathlib import Path
import numpy as np

try:
    from .thermofluid import ChannelGeometry, OperatingPoint, ChannelResult, solve_channel
    from .nozzle import (ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult,
                         compare_flow_models, G0)
    from .turbopump import balance_hot_bleed, CycleResult
    from .mass import estimate_mass, MassBreakdown
    from .test_cards import (TestCard, example_pewee_1, example_nrx_a6, load_card,
                             predictive_readiness)
    from .fuel import FuelCellParams, cell_area_per_channel, fuel_peak_temperature
    from . import diagnostics as dg
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ntp_rom.thermofluid import ChannelGeometry, OperatingPoint, ChannelResult, solve_channel
    from ntp_rom.nozzle import (ChamberState, NozzleGeometry, evaluate_nozzle, NozzleResult,
                                compare_flow_models, G0)
    from ntp_rom.turbopump import balance_hot_bleed, CycleResult
    from ntp_rom.mass import estimate_mass, MassBreakdown
    from ntp_rom.test_cards import (TestCard, example_pewee_1, example_nrx_a6, load_card,
                                    predictive_readiness)
    from ntp_rom.fuel import FuelCellParams, cell_area_per_channel, fuel_peak_temperature
    from ntp_rom import diagnostics as dg


# ---------------------------------------------------------------------------
@dataclass
class EngineResult:
    card: Optional[TestCard]
    channel: ChannelResult
    nozzle: NozzleResult
    cycle: CycleResult
    mass: MassBreakdown
    diag: dg.DiagnosticsReport
    power_MW: float = 0.0
    thrust_kN: float = 0.0
    Isp_s: float = 0.0                 # NET Isp (thrust / propulsive flow / g0)
    T_exit_K: float = 0.0              # chamber (stagnation) temperature
    P_chamber_Pa: float = 0.0          # chamber (stagnation) pressure
    engine_dry_kg: float = 0.0
    thrust_to_weight: float = 0.0
    T_fuel_max_K: float = 0.0
    T_fuel_profile: Optional[np.ndarray] = None
    fuel_cell_source: str = ""
    flow_model_Isp: Dict[str, float] = field(default_factory=dict)
    residuals: Dict[str, float] = field(default_factory=dict)
    inputs_used: Dict[str, Any] = field(default_factory=dict)
    tag: str = "run"


# ---------------------------------------------------------------------------
# Card -> ROM inputs
# ---------------------------------------------------------------------------
def _legacy_heated_frac(card_id: str) -> float:
    if card_id.startswith("pewee"):
        return 0.65
    if card_id.startswith("nrx"):
        return 0.85
    return 0.75


def card_to_channel_inputs(
    card: TestCard, op_index: int = 0, peaking: float = 1.25,
    h_mult: float = 1.0, f_mult: float = 1.0,
    heated_frac: Optional[float] = None, q_prime_scale: float = 1.0,
    ht_exponent: float = 0.55,
):
    op_card = card.operating_points[op_index]
    power_W = op_card.power_MW.value * 1e6

    L = (card.geometry.heated_length_m or card.geometry.core_length_m or 0.89)
    Dh = card.geometry.channel_Dh_m or 0.0025
    n_fe = card.geometry.n_fuel_elements or 1000
    n_ch_per = card.geometry.n_channels_per_element or 19
    n_channels = int(n_fe * n_ch_per)

    if op_card.mdot_kg_s is not None:
        mdot_total = op_card.mdot_kg_s.value
    else:
        mdot_total = power_W / (15000.0 * 2000.0)

    # heated-flow fraction: CLI > card extras > legacy per-reactor default
    if heated_frac is None:
        heated_frac = op_card.extras.get("heated_flow_fraction", _legacy_heated_frac(card.id))
    mdot_heated = mdot_total * heated_frac

    if op_card.core_inlet_pressure_Pa is not None:
        p_in = op_card.core_inlet_pressure_Pa.value
    elif op_card.chamber_pressure_Pa is not None:
        p_in = op_card.chamber_pressure_Pa.value * 1.25
    else:
        p_in = 5.5e6
    Tb_in = op_card.T_core_inlet_K.value if op_card.T_core_inlet_K is not None else 128.0
    q_prime_avg = (power_W / (n_channels * L)) * q_prime_scale

    geom = ChannelGeometry(L=L, Dh=Dh, n_channels=n_channels)
    op = OperatingPoint(
        mdot_total=mdot_heated, Tb_in=Tb_in, p_in=p_in, q_prime_avg=q_prime_avg,
        power_peaking=peaking, h_mult=h_mult, f_mult=f_mult, ht_exponent=ht_exponent,
        use_dissociation=True, heated_frac=heated_frac,
        mdot_total_reported=mdot_total, power_target_W=power_W,
    )
    return geom, op


# ---------------------------------------------------------------------------
# Engine evaluation
# ---------------------------------------------------------------------------
def run_engine(
    geom: ChannelGeometry, op: OperatingPoint,
    nozzle_eps: float = 100.0, nozzle_eta: float = 0.96,
    core_volume: float = 0.20, card: Optional[TestCard] = None, tag: str = "run",
    nozzle_flow: str = "heated", flow_model: str = "equilibrium",
    fuel: Optional[FuelCellParams] = None,
) -> EngineResult:
    fuel = fuel or FuelCellParams()
    ch = solve_channel(geom, op)
    if not ch.success:
        raise RuntimeError(f"Channel solve failed: {ch.message}")

    mdot_heated = op.mdot_total
    mdot_reported = op.mdot_total_reported or mdot_heated / max(op.heated_frac, 0.1)
    T0, p0 = ch.T0_exit, ch.p0_exit

    # --- hot-bleed cycle sized on the TOTAL pumped flow (v1 used heated flow) ---
    cycle = balance_hot_bleed(
        mdot_total=mdot_reported, Pc=p0, Tc=T0,
        p_pump_in=0.3e6, p_pump_out=op.p_in * 1.05, rho_pump_in=70.0)
    mdot_bleed = cycle.mdot_bleed if cycle.success else 0.0

    mdot_pool = mdot_heated if nozzle_flow == "heated" else mdot_reported
    mdot_noz = max(mdot_pool - mdot_bleed, 1e-6)

    noz = evaluate_nozzle(
        ChamberState(Tc=T0, Pc=p0, mdot=mdot_noz),
        NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta),
        flow_model=flow_model)
    flow_cmp = compare_flow_models(
        ChamberState(Tc=T0, Pc=p0), NozzleGeometry(epsilon=nozzle_eps, eta_noz=nozzle_eta))

    thrust = noz.thrust + mdot_bleed * cycle.Isp_bleed_vac * G0
    Isp_net = thrust / ((mdot_noz + mdot_bleed) * G0)
    thrust_kN = thrust / 1e3
    power_MW = ch.power_total / 1e6
    mass = estimate_mass(core_volume, power_MW, max(thrust_kN, 1.0), p0)
    tw = thrust / (mass.engine_dry * G0) if mass.engine_dry > 0 else 0.0

    # --- fuel temperature ---
    g = card.geometry if card else None
    A_cell, src = cell_area_per_channel(
        geom.n_channels,
        g.n_channels_per_element if g else None,
        g.element_flat_to_flat_m if g else None,
        g.core_diameter_m if g else None, fuel)
    Tf, dTf, r_o = fuel_peak_temperature(ch.Tw, ch.q_prime, geom.Dh, A_cell, fuel.k_fuel)

    # --- diagnostics ---
    rep = dg.channel_diagnostics(geom, op, ch)
    dg.nozzle_diagnostics(noz, rep)
    dg.cycle_diagnostics(cycle, rep)
    op_card = card.operating_points[0] if card and card.operating_points else None
    dg.closure_from_card(
        power_W=ch.power_total, mdot_reported=mdot_reported, mdot_heated_used=mdot_heated,
        Tb_in=op.Tb_in, p_in=op.p_in,
        T_exit_card=op_card.T_exit_gas_K.value if op_card and op_card.T_exit_gas_K else None,
        p_chamber_card=(op_card.chamber_pressure_Pa.value
                        if op_card and op_card.chamber_pressure_Pa else None),
        rep=rep)
    rep.ledger["Tw_max_at_x_m"] = float(ch.x[int(np.argmax(ch.Tw))])
    rep.ledger["Tfuel_max_at_x_m"] = float(ch.x[int(np.argmax(Tf))])
    rep.ledger["power_thermal_MW"] = power_MW
    rep.ledger["jet_kinetic_power_MW"] = 0.5 * mdot_noz * noz.ue ** 2 / 1e6
    rep.ledger["thermal_to_jet_eff"] = 0.5 * mdot_noz * noz.ue ** 2 / ch.power_total
    rep.ledger["pump_power_MW"] = cycle.pump_power / 1e6
    rep.ledger["pump_over_thermal"] = cycle.pump_power / ch.power_total
    rep.ledger["flow_unheated_kg_s"] = mdot_reported - mdot_heated
    rep.ledger["Isp_frozen_minus_equil_s"] = flow_cmp["frozen"] - flow_cmp["equilibrium"]
    rep.ledger["Isp_bleed_debit_s"] = noz.Isp_delivered - Isp_net

    # --- residuals vs card ---
    residuals = {}
    if op_card is not None:
        if op_card.T_exit_gas_K is not None:
            residuals["T_exit_K"] = T0 - op_card.T_exit_gas_K.value
        if op_card.power_MW is not None:
            residuals["power_MW"] = power_MW - op_card.power_MW.value
        if op_card.Isp_s is not None:
            residuals["Isp_s"] = Isp_net - op_card.Isp_s.value
        if op_card.chamber_pressure_Pa is not None:
            residuals["P_chamber_Pa"] = p0 - op_card.chamber_pressure_Pa.value
        Tf_card = (op_card.T_fuel_max_K.value if op_card.T_fuel_max_K is not None
                   else op_card.extras.get("peak_fuel_T_K"))
        if Tf_card is not None:
            residuals["T_fuel_max_K"] = float(np.max(Tf)) - float(Tf_card)
        if op_card.thrust_N is not None:
            residuals["thrust_N"] = thrust - op_card.thrust_N.value

    inputs_used = {
        "n_channels": geom.n_channels, "L_m": geom.L, "Dh_m": geom.Dh,
        "mdot_heated_kg_s": mdot_heated, "mdot_total_kg_s": mdot_reported,
        "heated_frac": op.heated_frac, "nozzle_flow": nozzle_flow,
        "flow_model": flow_model, "Tb_in_K": op.Tb_in, "p_in_Pa": op.p_in,
        "q_prime_avg_W_per_m": op.q_prime_avg, "power_peaking": op.power_peaking,
        "h_mult": op.h_mult, "f_mult": op.f_mult, "ht_exponent": op.ht_exponent,
        "k_fuel_W_mK": fuel.k_fuel, "fuel_cell_area_source": src,
        "nozzle_eps": nozzle_eps, "eta_noz": nozzle_eta,
    }
    return EngineResult(
        card=card, channel=ch, nozzle=noz, cycle=cycle, mass=mass, diag=rep,
        power_MW=power_MW, thrust_kN=thrust_kN, Isp_s=Isp_net, T_exit_K=T0,
        P_chamber_Pa=p0, engine_dry_kg=mass.engine_dry, thrust_to_weight=tw,
        T_fuel_max_K=float(np.max(Tf)), T_fuel_profile=Tf, fuel_cell_source=src,
        flow_model_Isp=flow_cmp, residuals=residuals, inputs_used=inputs_used, tag=tag)


# ---------------------------------------------------------------------------
# CSV writers
# ---------------------------------------------------------------------------
def write_csv(res: EngineResult, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = res.tag
    ch = res.channel
    summary = {
        "tag": tag,
        "card_id": res.card.id if res.card else "synthetic",
        "card_name": res.card.name if res.card else "synthetic",
        "power_MW": res.power_MW,
        "T0_exit_K": res.T_exit_K, "T_exit_static_K": ch.T_exit,
        "Tw_max_K": ch.Tw_max, "T_fuel_max_K": res.T_fuel_max_K,
        "P_chamber_MPa": res.P_chamber_Pa / 1e6,
        "p_drop_MPa": ch.p_drop / 1e6, "M_exit": ch.M_exit,
        "Isp_net_s": res.Isp_s, "Isp_nozzle_delivered_s": res.nozzle.Isp_delivered,
        "Isp_ideal_vac_s": res.nozzle.Isp_ideal_vac, "cstar_m_s": res.nozzle.cstar,
        "thrust_kN": res.thrust_kN, "bleed_fraction": res.cycle.bleed_fraction,
        "engine_dry_kg": res.engine_dry_kg, "thrust_to_weight": res.thrust_to_weight,
    }
    for k, v in res.residuals.items():
        summary[f"residual_{k}"] = v
    for k, v in res.inputs_used.items():
        summary[f"input_{k}"] = v
    summary.update(res.diag.flat())
    with open(out_dir / f"{tag}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary.keys()))
        w.writeheader(); w.writerow(summary)
    print(f"  wrote {out_dir / f'{tag}_summary.csv'}")

    with open(out_dir / f"{tag}_profiles.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x_m", "Tb_K", "Tw_K", "Tfuel_max_K", "p_Pa", "u_m_s", "rho_kg_m3",
                    "Mach", "q_prime_W_m", "h_total_J_kg", "alpha_H", "Re", "htc_W_m2K",
                    "Q_cum_W_per_ch", "H_cum_W_per_ch"])
        d = res.diag
        for i in range(len(ch.x)):
            w.writerow([f"{ch.x[i]:.6f}", f"{ch.Tb[i]:.2f}", f"{ch.Tw[i]:.2f}",
                        f"{res.T_fuel_profile[i]:.2f}", f"{ch.p[i]:.1f}", f"{ch.u[i]:.2f}",
                        f"{ch.rho[i]:.4f}", f"{ch.M[i]:.4f}", f"{ch.q_prime[i]:.1f}",
                        f"{ch.h_t[i]:.1f}", f"{ch.alpha[i]:.3e}", f"{ch.Re[i]:.0f}",
                        f"{ch.htc[i]:.1f}", f"{d.cumulative_Q[i]:.3f}", f"{d.cumulative_H[i]:.3f}"])
    print(f"  wrote {out_dir / f'{tag}_profiles.csv'}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def make_plots(res: EngineResult, out_dir: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available – skipping plots"); return
    out_dir.mkdir(parents=True, exist_ok=True)
    ch, d = res.channel, res.diag
    x_cm = ch.x * 100.0
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), constrained_layout=True)
    fig.suptitle(f"NTP ROM axial profiles – {res.card.name if res.card else res.tag}", fontsize=13)

    ax = axes[0, 0]
    ax.plot(x_cm, ch.Tb, "b-", lw=1.8, label="Bulk gas $T_b$")
    ax.plot(x_cm, ch.Tw, "r--", lw=1.5, label="Wall $T_w$")
    ax.plot(x_cm, res.T_fuel_profile, "m-.", lw=1.5, label="Peak fuel $T$")
    if res.card and res.card.operating_points:
        T_card = res.card.operating_points[0].T_exit_gas_K
        if T_card is not None:
            ax.axhline(T_card.value, color="k", ls=":", lw=1.2,
                       label=f"Card $T_{{exit}}$ = {T_card.value:.0f} K")
    ax.set(xlabel="Axial location (cm)", ylabel="Temperature (K)", title="Temperature")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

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
    ax.plot(x_cm, ch.q_prime / 1e3, "k-", lw=1.8)
    ax.set(xlabel="Axial location (cm)", ylabel="$q'$ (kW/m)", title="Linear heat rate")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.plot(x_cm, d.cumulative_Q / 1e3, "k-", lw=2, label="∫q' dx")
    ax.plot(x_cm, d.cumulative_H / 1e3, "r--", lw=1.5, label="ṁ(h$_t$−h$_{t,0}$)")
    ax.set(xlabel="Axial location (cm)", ylabel="Per-channel energy (kW)",
           title="Energy conservation (should overlay)")
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    ax = axes[1, 2]
    ax.semilogy(x_cm, np.maximum(ch.alpha, 1e-12), "b-", lw=1.8)
    ax.set(xlabel="Axial location (cm)", ylabel="Dissociation α (H2→2H)",
           title="Equilibrium dissociation")
    ax.grid(True, alpha=0.3, which="both")

    fig.savefig(out_dir / f"{res.tag}_profiles.png", dpi=150); plt.close(fig)
    print(f"  wrote {out_dir / f'{res.tag}_profiles.png'}")


def make_comparison_plot(res: EngineResult, out_dir: Path):
    if res.card is None or not res.card.operating_points:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    op = res.card.operating_points[0]
    pairs = []
    if op.power_MW is not None:
        pairs.append(("Power\n(MW)", res.power_MW, op.power_MW.value))
    if op.T_exit_gas_K is not None:
        pairs.append(("T_exit\n(K)", res.T_exit_K, op.T_exit_gas_K.value))
    if op.Isp_s is not None:
        pairs.append(("Isp net\n(s)", res.Isp_s, op.Isp_s.value))
    if op.chamber_pressure_Pa is not None:
        pairs.append(("P_chamber\n(MPa)", res.P_chamber_Pa / 1e6, op.chamber_pressure_Pa.value / 1e6))
    if op.mdot_kg_s is not None:
        pairs.append(("mdot\n(kg/s)", res.inputs_used["mdot_total_kg_s"], op.mdot_kg_s.value))
    Tf_card = (op.T_fuel_max_K.value if op.T_fuel_max_K is not None else op.extras.get("peak_fuel_T_K"))
    if Tf_card is not None:
        pairs.append(("T_fuel,max\n(K)", res.T_fuel_max_K, Tf_card))
    if not pairs:
        return
    x = np.arange(len(pairs)); w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    b1 = ax.bar(x - w / 2, [p[2] for p in pairs], w, label="Historic card", color="#4C72B0", edgecolor="k")
    b2 = ax.bar(x + w / 2, [p[1] for p in pairs], w, label="ROM prediction", color="#DD8452", edgecolor="k")
    ax.set_xticks(x); ax.set_xticklabels([p[0] for p in pairs])
    ax.set_title(f"ROM vs Historic Data – {res.card.name}")
    ax.legend(loc="upper right", fontsize=9); ax.grid(True, axis="y", alpha=0.3)
    ax.set_yscale("log")
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.0f}" if h > 10 else f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    lines = []
    for k, v in res.residuals.items():
        if k.endswith("_K"): lines.append(f"{k}: {v:+.0f} K")
        elif "Isp" in k: lines.append(f"{k}: {v:+.0f} s")
        elif "MW" in k: lines.append(f"{k}: {v:+.2f} MW")
        elif k.endswith("_Pa"): lines.append(f"{k}: {v/1e6:+.2f} MPa")
        elif k.endswith("_N"): lines.append(f"{k}: {v/1e3:+.1f} kN")
    if lines:
        ax.text(0.02, 0.98, "Residuals (model − card)\n" + "\n".join(lines), transform=ax.transAxes,
                fontsize=8, va="top", bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8))
    fig.savefig(out_dir / f"{res.tag}_comparison.png", dpi=150); plt.close(fig)
    print(f"  wrote {out_dir / f'{res.tag}_comparison.png'}")


def make_combined_comparison(results: list, out_dir: Path):
    if not results:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    fig.suptitle("ROM vs Historic NTP Data – Summary Comparison", fontsize=13)
    for ax, (title, getm, getc, unit) in zip(axes, [
        ("T_exit", lambda r: r.T_exit_K, lambda o: o.T_exit_gas_K, "K"),
        ("Isp (net)", lambda r: r.Isp_s, lambda o: o.Isp_s, "s")]):
        names, mv, cv = [], [], []
        for r in results:
            if r.card is None: continue
            c = getc(r.card.operating_points[0])
            names.append(r.card.name); mv.append(getm(r))
            cv.append(c.value if c is not None else float("nan"))
        if not names: continue
        x = np.arange(len(names)); w = 0.35
        bc = ax.bar(x - w / 2, [0 if c != c else c for c in cv], w, label="Historic card", color="#4C72B0", edgecolor="k")
        ax.bar(x + w / 2, mv, w, label="ROM", color="#DD8452", edgecolor="k")
        for b, c in zip(bc, cv):
            if c != c: b.set_visible(False)
        for i, (c, m) in enumerate(zip(cv, mv)):
            if c == c:
                ax.annotate(f"{m-c:+.0f} {unit}", (i + w / 2, m), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=8, color="darkred")
        ax.set_xticks(x); ax.set_xticklabels(names); ax.set_title(title)
        ax.set_ylabel(unit); ax.legend(fontsize=8); ax.grid(True, axis="y", alpha=0.3)
    fig.savefig(out_dir / "combined_comparison.png", dpi=150); plt.close(fig)
    print(f"  wrote {out_dir / 'combined_comparison.png'}")


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------
def print_report(res: EngineResult):
    print("=" * 76)
    if res.card:
        print(f"TEST CARD : {res.card.name}  ({res.card.id})")
        print(f"Reference : {res.card.reference}")
    else:
        print("SYNTHETIC / DESIGN POINT")
    print("=" * 76)
    print("\n--- Inputs used by the ROM ---")
    for k, v in res.inputs_used.items():
        print(f"  {k:24s}: {v:12.4g}" if isinstance(v, float) else f"  {k:24s}: {v}")

    ch = res.channel
    print("\n--- Channel (thermofluids) – pure prediction ---")
    print(f"  Power (integrated)     : {res.power_MW:8.1f} MW   (input, conserved)")
    print(f"  Chamber T0 (stag.)     : {res.T_exit_K:8.1f} K   (static exit {ch.T_exit:.1f} K)")
    print(f"  Chamber p0 (stag.)     : {res.P_chamber_Pa/1e6:8.3f} MPa (static exit {ch.p[-1]/1e6:.3f})")
    print(f"  Max wall temperature   : {ch.Tw_max:8.1f} K")
    print(f"  Peak fuel temperature  : {res.T_fuel_max_K:8.1f} K   [{res.fuel_cell_source}]")
    print(f"  Pressure drop          : {ch.p_drop/1e6:8.3f} MPa")
    print(f"  Exit Mach              : {ch.M_exit:8.3f}")
    print(f"  Dissociation α (exit)  : {ch.alpha[-1]:8.2e}")

    n = res.nozzle
    print("\n--- Nozzle (isentropic, " + n.flow_model + ") ---")
    print(f"  Isp ideal vac / deliv. : {n.Isp_ideal_vac:7.1f} / {n.Isp_delivered:7.1f} s")
    print(f"  Isp net (incl. bleed)  : {res.Isp_s:8.1f} s")
    print(f"  c*                     : {n.cstar:8.0f} m/s")
    print(f"  Thrust (vacuum)        : {res.thrust_kN:8.1f} kN  ({res.thrust_kN*1000/4.448:.0f} lbf)")
    print(f"  Isp eq/frozen/pure-H2  : " + " / ".join(f"{v:.1f}" for v in res.flow_model_Isp.values()) + " s")

    print("\n--- Hot-bleed cycle ---")
    print(f"  Pump power             : {res.cycle.pump_power/1e6:8.2f} MW")
    print(f"  Bleed fraction         : {res.cycle.bleed_fraction:8.2%}   exhaust Isp {res.cycle.Isp_bleed_vac:.0f} s")

    print("\n--- Mass (parametric) ---")
    print(f"  Engine dry mass        : {res.engine_dry_kg:8.0f} kg")
    print(f"  Thrust / weight        : {res.thrust_to_weight:8.2f}")

    print("\n" + dg.format_report(res.diag))
    L = res.diag.ledger
    print("\n--- Energy ledger ---")
    print(f"  Thermal power          : {L['power_thermal_MW']:8.1f} MW")
    print(f"  Jet kinetic power      : {L['jet_kinetic_power_MW']:8.1f} MW  (η_thermal→jet = {L['thermal_to_jet_eff']:.1%})")
    print(f"  Pump power             : {L['pump_power_MW']:8.2f} MW  ({L['pump_over_thermal']:.2%} of thermal)")
    print(f"  Unheated flow          : {L['flow_unheated_kg_s']:8.2f} kg/s (reported − heated)")

    if res.residuals:
        print("\n--- Residuals (model − historic card) ---")
        print("  (Quantities a Bayesian discrepancy term will absorb)")
        for k, v in res.residuals.items():
            if k.endswith("_K"): print(f"  {k:20s}: {v:+8.1f} K")
            elif "MW" in k: print(f"  {k:20s}: {v:+8.2f} MW")
            elif "Isp" in k: print(f"  {k:20s}: {v:+8.1f} s")
            elif k.endswith("_Pa"): print(f"  {k:20s}: {v/1e6:+8.3f} MPa")
            elif k.endswith("_N"): print(f"  {k:20s}: {v/1e3:+8.1f} kN")
            else: print(f"  {k:20s}: {v:+8.3g}")
    print("=" * 76)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description="NTP ROM – predictive evaluation with diagnostics")
    ap.add_argument("--card", choices=["pewee", "nrx", "synthetic", "both"], default="pewee")
    ap.add_argument("--card-file", action="append", default=[],
                    help="JSON test card (repeatable); overrides --card")
    ap.add_argument("--h-mult", type=float, default=1.0)
    ap.add_argument("--f-mult", type=float, default=1.0)
    ap.add_argument("--ht-exp", type=float, default=0.55, help="(Tw/Tb)^-n exponent")
    ap.add_argument("--heated-frac", type=float, default=None)
    ap.add_argument("--q-scale", type=float, default=1.0)
    ap.add_argument("--peaking", type=float, default=1.25)
    ap.add_argument("--eps", type=float, default=100.0, help="nozzle area ratio")
    ap.add_argument("--eta-noz", type=float, default=0.96)
    ap.add_argument("--nozzle-flow", choices=["heated", "total"], default="heated")
    ap.add_argument("--flow-model", choices=["equilibrium", "frozen"], default="equilibrium")
    ap.add_argument("--k-fuel", type=float, default=35.0, help="fuel conductivity W/m/K")
    ap.add_argument("--out-dir", type=str, default="results")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--notes", action="store_true")
    args = ap.parse_args(argv)

    if args.notes:
        print(__doc__); return 0

    out_dir = Path(args.out_dir)
    if args.card_file:
        cards = []
        for pth in args.card_file:
            c = load_card(pth)
            miss = predictive_readiness(c)
            if miss:
                print(f"[{c.id}] card lacks for predictive run: " + "; ".join(miss))
            cards.append((c, 0.20, c.id))
    elif args.card == "both":
        cards = [(example_pewee_1(), 0.12, "pewee-1"), (example_nrx_a6(), 0.35, "nrx-a6")]
    elif args.card == "pewee":
        cards = [(example_pewee_1(), 0.12, "pewee-1")]
    elif args.card == "nrx":
        cards = [(example_nrx_a6(), 0.35, "nrx-a6")]
    else:
        cards = [(None, 0.25, "synthetic")]

    fuel = FuelCellParams(k_fuel=args.k_fuel)
    all_results = []
    for card, core_vol, tag in cards:
        if card is not None:
            geom, op = card_to_channel_inputs(
                card, peaking=args.peaking, h_mult=args.h_mult, f_mult=args.f_mult,
                heated_frac=args.heated_frac, q_prime_scale=args.q_scale,
                ht_exponent=args.ht_exp)
        else:
            geom = ChannelGeometry(L=0.89, Dh=0.0025, n_channels=7600)
            op = OperatingPoint(
                mdot_total=12.0, Tb_in=128.0, p_in=5.5e6, q_prime_avg=7.0e4,
                power_peaking=args.peaking, h_mult=args.h_mult, f_mult=args.f_mult,
                ht_exponent=args.ht_exp, heated_frac=0.67, mdot_total_reported=18.0)
        res = run_engine(geom, op, nozzle_eps=args.eps, nozzle_eta=args.eta_noz,
                         core_volume=core_vol, card=card, tag=tag,
                         nozzle_flow=args.nozzle_flow, flow_model=args.flow_model, fuel=fuel)
        print_report(res)
        all_results.append(res)
        print(f"\n--- Writing diagnostics to {out_dir}/ ---")
        write_csv(res, out_dir)
        if not args.no_plot:
            make_plots(res, out_dir)
            make_comparison_plot(res, out_dir)
    if not args.no_plot and len(all_results) > 1:
        make_combined_comparison(all_results, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
