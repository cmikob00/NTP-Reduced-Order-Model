"""
Conservation and consistency diagnostics for the NTP ROM  (v6: + acceleration parameter Kv)
========================================================
Two families of checks:

  BALANCE checks (hard):  test that the *solver* honours conservation laws.
    - channel energy:  mdot*(h_t,out - h_t,in) = integral q' dx
    - channel mass:    rho*u*Ac = mdot  everywhere
    - channel momentum: p_in - p_out = G*du + int f G u/(2 Dh) dx
    - second law:      mdot*(s_out - s_in) >= int q'/Tw dx
    - engine energy:   sum(mdot_i h_out,i) - sum(mdot_i h_in,i) = P_downstream (all streams)
    - engine mass / pressure: sum of stream flows = mdot_tot; equal chamber p
    - power shape:     integral q' dx * N = P_core;  k_eff = 1 after control poison
    - nozzle energy:   h0 - h_e = ue^2/2
    - cycle:           turbine power = pump shaft power
    A failure here means a bug / integration error, not a modelling choice.

  CLOSURE diagnostics (informative):  test whether the *card data* are
  mutually consistent with energy conservation, independent of the ROM's
  heat transfer.  Given reported power, flow, inlet state and exit gas
  temperature, how much flow does the energy balance say was heated, and
  what exit temperature would the full reported flow have reached?
  These are the numbers a Bayesian discrepancy / flow-partition parameter
  has to explain.

  VALIDITY flags (soft): correlation / property-fit ranges.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
from scipy.integrate import simpson

from .gasprops import gas_state, T_FIT_HI
from .thermofluid import ChannelGeometry, OperatingPoint, ChannelResult, friction_factor

_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class Check:
    name: str
    value: float
    tol: float
    kind: str = "balance"           # 'balance' | 'validity'
    passed: bool = True
    note: str = ""


@dataclass
class DiagnosticsReport:
    checks: List[Check] = field(default_factory=list)
    closure: Dict[str, float] = field(default_factory=dict)
    ledger: Dict[str, float] = field(default_factory=dict)
    cumulative_x: Optional[np.ndarray] = None
    cumulative_Q: Optional[np.ndarray] = None      # W per channel
    cumulative_H: Optional[np.ndarray] = None      # W per channel
    notes: List[str] = field(default_factory=list)

    @property
    def all_balance_ok(self) -> bool:
        return all(c.passed for c in self.checks if c.kind == "balance")

    def flat(self) -> Dict[str, float]:
        d = {f"diag_{c.name}": c.value for c in self.checks}
        d.update({f"closure_{k}": v for k, v in self.closure.items()})
        d.update({f"ledger_{k}": v for k, v in self.ledger.items()})
        d["diag_all_balance_ok"] = int(self.all_balance_ok)
        return d


def _add(rep, name, value, tol, kind="balance", note="", lower_is_bad=False, abs_val=True):
    v = abs(value) if abs_val else value
    ok = (v >= tol) if lower_is_bad else (v <= tol)
    rep.checks.append(Check(name, float(value), tol, kind, bool(ok), note))


# ---------------------------------------------------------------------------
def channel_diagnostics(geom: ChannelGeometry, op: OperatingPoint,
                        ch: ChannelResult, rep: Optional[DiagnosticsReport] = None
                        ) -> DiagnosticsReport:
    rep = rep or DiagnosticsReport()
    x = ch.x
    mdot = ch.mdot_channel

    # cumulative energy: heat added vs total-enthalpy flux gained
    Qc = np.concatenate([[0.0], np.cumsum(0.5 * (ch.q_prime[1:] + ch.q_prime[:-1]) * np.diff(x))])
    Hc = mdot * (ch.h_t - ch.h_t[0])
    rep.cumulative_x, rep.cumulative_Q, rep.cumulative_H = x, Qc, Hc
    Qtot = float(simpson(ch.q_prime, x=x))      # Simpson: trapezoid quadrature error is ~6e-5
    _add(rep, "channel_energy_rel_err", (Hc[-1] - Qtot) / Qtot, 1e-3,
         note="(mdot*dh_t - Q)/Q over the channel")
    _add(rep, "channel_energy_max_local_rel_err",
         float(np.max(np.abs(Hc[1:] - Qc[1:]) / np.maximum(Qc[1:], 1e-9))), 2e-3,
         note="worst local cumulative residual")

    # mass
    m_loc = ch.rho * ch.u * geom.Ac / mdot - 1.0
    _add(rep, "channel_mass_max_rel_err", float(np.max(np.abs(m_loc))), 1e-4)

    # momentum
    G = mdot / geom.Ac
    fr = np.array([friction_factor(ch.Re[i], geom.Dh, geom.roughness, op.f_mult)
                   for i in range(len(x))])
    fric = _trapz(fr * G * ch.u / (2.0 * geom.Dh), x)
    dp_pred = G * (ch.u[-1] - ch.u[0]) + fric
    dp_act = ch.p[0] - ch.p[-1]
    _add(rep, "channel_momentum_rel_err", (dp_pred - dp_act) / dp_act, 2e-3,
         note="Dp vs acceleration + friction integral")
    rep.ledger["dp_acceleration_Pa"] = float(G * (ch.u[-1] - ch.u[0]))
    rep.ledger["dp_friction_Pa"] = float(fric)

    # second law
    S_out = mdot * (ch.s[-1] - ch.s[0])
    S_heat = float(_trapz(ch.q_prime / ch.Tw, x))
    S_heat_bulk = float(_trapz(ch.q_prime / ch.Tb, x))
    Sgen = S_out - S_heat
    _add(rep, "channel_entropy_gen_frac", Sgen / S_out, 0.0, lower_is_bad=True,
         abs_val=False, note="(mdot ds - int q'/Tw)/(mdot ds) must be >= 0")
    rep.ledger["entropy_gen_total_W_K"] = float(Sgen * geom.n_channels)
    rep.ledger["entropy_gen_friction_W_K"] = float((S_out - S_heat_bulk) * geom.n_channels)

    # validity flags
    _add(rep, "T_max_vs_fit_range", float(np.max(ch.Tb)), T_FIT_HI, kind="validity",
         note="max bulk T vs NASA-fit upper limit (K)")
    _add(rep, "Re_min", float(np.min(ch.Re)), 1.0e4, kind="validity",
         lower_is_bad=True, note="turbulent-correlation validity")
    ratio = ch.Tw / ch.Tb
    _add(rep, "Tw_over_Tb_max", float(np.max(ratio)), 3.5, kind="validity",
         note="property-ratio correlation extrapolation (cold inlet end)")
    _add(rep, "Mach_exit", float(ch.M_exit), 0.5, kind="validity",
         note="margin to thermal choking")
    if getattr(ch, "Kv", None) is not None:
        _add(rep, "accel_param_Kv_max", float(ch.Kv_max), 2.5e-6, kind="validity",
             note="Kv=(nu/u^2)du/dx > ~2.5e-6: laminarisation risk, Dittus-Boelter "
                  "over-predicts h in the hot, accelerating end")
        rep.ledger["Kv_max_at_x_m"] = float(x[int(np.argmax(ch.Kv))])
    rep.ledger["alpha_exit"] = float(ch.alpha[-1])
    rep.ledger["Tw_over_Tb_max"] = float(np.max(ratio))
    rep.ledger["Tw_over_Tb_at_x_m"] = float(x[int(np.argmax(ratio))])
    return rep


# ---------------------------------------------------------------------------
def coupled_diagnostics(sol, geom, power_W: float, mdot_total: float,
                        p_in: float, rep: DiagnosticsReport) -> DiagnosticsReport:
    """Engine-level energy / mass / pressure closure and power-shape checks."""
    ch = sol.channel
    # engine energy: total enthalpy flux out of ALL streams vs in + downstream heat
    H_out = (sol.mdot_core * ch.h_t[-1] + sol.mdot_struct * sol.h_struct_exit
             + sum(r["mdot"] * r["h_out"] for r in sol.stream_table))
    H_in = ((sol.mdot_core + sol.mdot_struct) * sol.h_in_total
            + sum(r["mdot"] * r["h_in"] for r in sol.stream_table))
    _add(rep, "engine_energy_rel_err", (H_out - H_in - sol.P_downstream_W) / sol.P_downstream_W, 1e-5,
         note="sum(mdot h_out) - sum(mdot h_in) - P_downstream, relative")
    from .gasprops import gas_state
    h_chk = gas_state(sol.T_chamber, sol.p_chamber).h
    _add(rep, "chamber_state_rel_err", (h_chk - sol.h_chamber) / max(sol.h_chamber, 1.0), 1e-8,
         note="T_chamber inversion of the mixed enthalpy")
    _add(rep, "engine_mass_rel_err",
         (sol.mdot_core + sol.mdot_struct + sol.mdot_prescribed - mdot_total) / mdot_total, 1e-9)

    # sudden expansion into the plenum (Borda-Carnot): re-verify the conservation laws
    m = sol.mix
    if m is not None:
        mass = m["rho2"] * m["u2"] * m["A2"] / m["mdot"] - 1.0
        mom = ((m["p2"] * m["A2"] + m["mdot"] * m["u2"]) -
               (m["p1"] * m["A2"] + m["mdot"] * m["u1"])) / (m["p1"] * m["A2"])
        h2 = gas_state(m["T2"], m["p2"]).h + 0.5 * m["u2"] ** 2
        en = (h2 - m["h0"]) / m["h0"]
        _add(rep, "chamber_mix_mass_rel_err", mass, 1e-8)
        _add(rep, "chamber_mix_momentum_rel_err", mom, 1e-8)
        _add(rep, "chamber_mix_energy_rel_err", en, 1e-8)
        _add(rep, "chamber_mix_entropy_gen", (m["s2"] - m["s1"]) / abs(m["s1"]), 0.0,
             lower_is_bad=True, abs_val=False, note="mixing must not destroy entropy")
        rep.ledger["chamber_mix_total_pressure_loss_MPa"] = (sol.p_core_stag - sol.p_chamber) / 1e6
        rep.ledger["chamber_mix_Mach"] = m["M2"]
        rep.ledger["sigma_flow_over_plenum"] = m["A1"] / m["A2"]

    if sol.mdot_struct > 0.0:
        _add(rep, "chamber_pressure_mismatch_rel",
             (p_in - sol.dp_struct_Pa - sol.p_chamber) / sol.p_chamber, 1e-4,
             note="core vs structural-stream total pressure at the chamber")
        _add(rep, "T_struct_exit_K", sol.T_struct_exit, 3500.0, kind="validity",
             note="structural-stream exit T (fit range)")
        rep.ledger["struct_area_ratio"] = sol.area_ratio_used
    # power shape conservation
    P_chk = float(simpson(ch.q_prime, x=ch.x)) * geom.n_channels
    _add(rep, "shape_power_rel_err", (P_chk - sol.P_core_W) / sol.P_core_W, 1e-4,
         note="integral q' * N vs P_core")
    if sol.neut is not None:
        _add(rep, "neutronics_keff_minus_1", sol.neut.k_eff - 1.0, 1e-8,
             note="criticality after control poison")
        _add(rep, "neutronics_critical_solved", float(sol.neut.solved_critical), 0.5,
             kind="validity", lower_is_bad=True, note="poison root bracketed")
        last = sol.shape_history[-1] if sol.shape_history else 0.0
        _add(rep, "shape_iteration_residual", last, 2.5e-3, kind="validity",
             note="last max |delta shape| of the fixed-point loop")
        _add(rep, "shape_converged", float(sol.shape_converged), 0.5,
             kind="validity", lower_is_bad=True)
        _add(rep, "k_eff_no_poison_dev", sol.neut.k_eff0 - 1.0, 0.3, kind="validity",
             note="placeholder neutronics far from critical: shape sensitivities "
                  "still valid, but coefficients need calibration")
        rep.ledger["shape_peaking"] = sol.neut.peaking
        rep.ledger["shape_x_peak_m"] = sol.neut.x_peak
        rep.ledger["k_eff_no_poison_UNCALIBRATED"] = sol.neut.k_eff0
        rep.ledger["control_poison_UNCALIBRATED"] = sol.neut.poison
        rep.ledger["shape_iterations"] = float(len(sol.shape_history))
    rep.ledger["flow_core_kg_s"] = sol.mdot_core
    rep.ledger["flow_struct_kg_s"] = sol.mdot_struct
    rep.ledger["flow_core_frac"] = sol.mdot_core / mdot_total
    rep.ledger["flow_prescribed_kg_s"] = sol.mdot_prescribed
    rep.ledger["Q_prescribed_MW"] = sol.Q_prescribed_W / 1e6
    rep.ledger["P_downstream_MW"] = sol.P_downstream_W / 1e6
    rep.ledger["T_core_exit_K"] = sol.T_core_exit
    rep.ledger["T_chamber_K"] = sol.T_chamber
    rep.ledger["P_core_MW"] = sol.P_core_W / 1e6
    rep.ledger["Q_struct_MW"] = sol.Q_struct_W / 1e6
    return rep


# ---------------------------------------------------------------------------
def nozzle_diagnostics(noz, rep: DiagnosticsReport) -> DiagnosticsReport:
    _add(rep, "nozzle_energy_rel_err", noz.energy_residual, 1e-6,
         note="(h0-he-ue^2/2)/h0")
    return rep


def cycle_diagnostics(cycle, rep: DiagnosticsReport) -> DiagnosticsReport:
    if cycle.success:
        _add(rep, "cycle_power_rel_err", cycle.power_residual, 1e-9,
             note="turbine power vs pump shaft power")
    return rep


# ---------------------------------------------------------------------------
def closure_from_card(op_card, power_W: float, mdot_total: float, Tb_in: float, p_in: float,
                      rep: DiagnosticsReport, upstream_heating_fraction: float = 0.04,
                      streams=None) -> DiagnosticsReport:
    """
    Card-level energy diagnostics (no heat transfer, no flow network):
      * chamber_enthalpy_over_power : mdot (h(T_chamber) - h(T_in)) / P   (Table C-1 style;
        ~0.96 +/- 0.03 across 11 reactors, see historic.py)
      * hot_channel_enthalpy_rise_ratio_implied : (h(T_peak)-h_in)/(h(T_exit)-h_in) = F_r/F_f
      * cool_stream_frac_at_*K      : if the fuel-exit gas (T_exit) must mix down to the
        chamber T by a cool stream at the stated temperature, the flow fraction required
    """
    if op_card is None:
        return rep
    pc = op_card.chamber_pressure_Pa.value if op_card.chamber_pressure_Pa else p_in * 0.8
    h_in = gas_state(Tb_in, p_in).h
    c = rep.closure
    if op_card.T_chamber_K is not None:
        c["chamber_enthalpy_over_power"] = (
            mdot_total * (gas_state(op_card.T_chamber_K.value, pc).h - h_in) / power_W)
    if op_card.T_exit_gas_K is not None and op_card.T_exit_peak_K is not None:
        hi = gas_state(Tb_in, p_in).h
        c["hot_channel_enthalpy_rise_ratio_implied"] = (
            (gas_state(op_card.T_exit_peak_K.value, pc).h - hi)
            / (gas_state(op_card.T_exit_gas_K.value, pc).h - hi))
    # ---- flow-partition closure (v6) -------------------------------------------------
    # The fuel-exit temperature is set by the heat per unit CORE flow.  If the card's
    # fuel-exit enthalpy flux for ALL flow exceeds the power deposited downstream of the
    # core inlet (ratio > 1), a fraction phi of the flow must bypass the fuel:
    #     (1-phi) m (h_ex - h_in) = P_down - phi m (h_b - h_in)
    #  -> phi = [m (h_ex - h_in) - P_down] / [m (h_ex - h_b)],  h_b = bypass exit enthalpy.
    # A ROM run with no prescribed streams (or with streams that do not carry this
    # flow) CANNOT reproduce T_exit and hence Finseth's Isp = 17.17 sqrt(T_exit).
    if op_card.T_exit_gas_K is not None:
        P_down = power_W * (1.0 - upstream_heating_fraction)
        h_ex = gas_state(op_card.T_exit_gas_K.value, pc).h
        m_unc = mdot_total - sum(s.mdot_kg_s for s in (streams if streams is not None
                                                      else op_card.streams))
        P_unc = P_down - sum(s.mdot_kg_s * (gas_state(s.T_out_K, pc).h - gas_state(s.T_in_K, p_in).h)
                             for s in (streams if streams is not None else op_card.streams))
        for Tb in (300.0, 500.0):
            h_b = gas_state(Tb, pc).h
            phi = (m_unc * (h_ex - h_in) - P_unc) / (m_unc * (h_ex - h_b))
            c[f"implied_unlisted_bypass_frac_at_{Tb:.0f}K"] = max(float(phi), 0.0)
        if op_card.T_chamber_K is not None:      # independent estimate from the mixing balance
            h_c = gas_state(op_card.T_chamber_K.value, pc).h
            h_b = gas_state(500.0, pc).h
            c["implied_bypass_frac_from_chamber_T_500K"] = float((h_ex - h_c) / (h_ex - h_b)
                                                                  if not op_card.streams else float("nan"))
        rep.notes.append("flow partition: 'implied_unlisted_bypass_frac' > ~0.03 means the "
                         "card lacks (or under-specifies) fuel-bypass streams; the ROM will "
                         "under-predict T_exit / Isp until a bypass stream is prescribed or "
                         "calibrated (bypass_area_ratio).") if c.get("implied_unlisted_bypass_frac_at_500K", 0) > 0.03 else None
    if op_card.T_exit_gas_K is not None:
        c["fuel_exit_enthalpy_over_power_if_all_flow"] = (
            mdot_total * (gas_state(op_card.T_exit_gas_K.value, pc).h - h_in) / power_W)
        if op_card.T_chamber_K is not None and not op_card.streams:
            h_e = gas_state(op_card.T_exit_gas_K.value, pc).h
            h_c = gas_state(op_card.T_chamber_K.value, pc).h
            for Tcool in (260.0, 500.0):
                h_k = gas_state(Tcool, pc).h
                c[f"cool_stream_frac_at_{Tcool:.0f}K"] = (h_e - h_c) / (h_e - h_k)
    return rep


def format_report(rep: DiagnosticsReport) -> str:
    L = ["--- Diagnostics: conservation & consistency ---"]
    for c in rep.checks:
        tag = ("OK  " if c.passed else ("FAIL" if c.kind == "balance" else "WARN"))
        L.append(f"  [{tag}] {c.name:34s} {c.value:+12.4e}   ({c.kind}; limit {c.tol:g})"
                 + (f"  {c.note}" if c.note and not c.passed else ""))
    if rep.closure:
        L.append("  Energy closure from card data:")
        for k, v in rep.closure.items():
            L.append(f"    {k:34s} {v:12.4g}")
    for n in rep.notes:
        L.append(f"  NOTE: {n}")
    L.append("  Balance checks: " + ("ALL PASS" if rep.all_balance_ok else "*** FAILURES ***"))
    return "\n".join(L)
