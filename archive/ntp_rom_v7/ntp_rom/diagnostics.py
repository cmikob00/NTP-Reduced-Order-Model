"""
Conservation and consistency diagnostics for the NTP ROM
========================================================
Two families of checks:

  BALANCE checks (hard):  test that the *solver* honours conservation laws.
    - channel energy:  mdot*(h_t,out - h_t,in) = integral q' dx
    - channel mass:    rho*u*Ac = mdot  everywhere
    - channel momentum: p_in - p_out = G*du + int f G u/(2 Dh) dx
    - second law:      mdot*(s_out - s_in) >= int q'/Tw dx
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
from scipy.optimize import brentq

from .gasprops import gas_state, T_from_enthalpy, T_FIT_HI
from .thermofluid import ChannelGeometry, OperatingPoint, ChannelResult, mu_H2, friction_factor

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
    Qtot = Qc[-1]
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
    rep.ledger["alpha_exit"] = float(ch.alpha[-1])
    rep.ledger["Tw_over_Tb_max"] = float(np.max(ratio))
    rep.ledger["Tw_over_Tb_at_x_m"] = float(x[int(np.argmax(ratio))])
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
def closure_from_card(
    power_W: float, mdot_reported: float, mdot_heated_used: float,
    Tb_in: float, p_in: float, T_exit_card: Optional[float],
    p_chamber_card: Optional[float], rep: DiagnosticsReport,
) -> DiagnosticsReport:
    """
    Energy-closure diagnostics from card quantities ONLY (no heat transfer).
    """
    pc = p_chamber_card or p_in * 0.8
    h_in = gas_state(Tb_in, p_in).h
    c = rep.closure

    # (a) exit temperature if the whole reported flow were heated
    h_all = h_in + power_W / mdot_reported
    try:
        c["T_exit_if_all_flow_heated_K"] = T_from_enthalpy(h_all, pc)
    except ValueError:
        c["T_exit_if_all_flow_heated_K"] = float("nan")

    # (b) exit temperature for the flow fraction the ROM actually heated
    h_used = h_in + power_W / mdot_heated_used
    try:
        c["T_exit_energy_balance_K"] = T_from_enthalpy(h_used, pc)
    except ValueError:
        c["T_exit_energy_balance_K"] = float("nan")

    # (c) heated flow implied by the reported exit temperature
    if T_exit_card:
        dh = gas_state(T_exit_card, pc).h - h_in
        c["mdot_heated_implied_kg_s"] = power_W / dh
        c["heated_frac_implied"] = power_W / dh / mdot_reported
        c["power_implied_by_Texit_MW"] = mdot_reported * dh / 1e6
        c["specific_enthalpy_rise_MJ_kg"] = dh / 1e6
        if c["heated_frac_implied"] < 0.95:
            rep.notes.append(
                f"Energy closure: reported power/flow/T_exit are consistent only if "
                f"~{c['heated_frac_implied']:.0%} of the reported flow is heated by the "
                f"core (or part of the power/flow is accounted elsewhere). All flow heated "
                f"would give T_exit ~ {c['T_exit_if_all_flow_heated_K']:.0f} K."
            )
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
