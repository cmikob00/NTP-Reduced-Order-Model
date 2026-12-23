"""
Closed-loop reactor transfer function and Bode diagnostics  (v10)
================================================================
Ported from ntp_stability.py (REVISION 5, C.J. Miko; SPST-513 "Reactor
stability model").  Two ways to fill the model:

  1. CLASS mode  (unchanged from ntp_stability.py)
     PHYS dict -> derive_thermal_params -> tau_f, tau_m, tau_p, A_f, A_m, B_p.
     check_against_pdf() reproduces the class Bode plot and is part of
     selfcheck.py.

  2. ROM mode  (new)
     Every gain, time constant and coefficient comes from the steady ROM solution:
        q0        P_core / V_core
        A_f       (T_fuel,mean - T_bulk,mean) / q0                   [DERIVED]
        tau_f     C_fuel A_f  (fuel-solid rho*cp per core volume)    [DERIVED]
        A_m,tau_m separate moderator heated DIRECTLY by gamma/neutron deposition:
                  A_m = (T_mod - T_in)/q0,  tau_m = C_mod A_m / f_mod   [DERIVED; T_mod is a design input]
        B_p       -d(rho_H2,mean)/d q0 from a +/-2 % power perturbation of the
                  channel solution at fixed flow                     [DERIVED]
        tau_p     core hydrogen inventory / core mass flow (transit) [DERIVED]
        alpha_f, alpha_m, beta_p   from the 3-group neutronics (neutronics.py)
        beta_i, lambda_i, Lambda   12-group mix from f238 (kinetics.py)
     ROM topology (fuel and moderator heated in parallel, propellant lagged by
     the fuel):
        F(s) = -a_f A_f/(1+s t_f) - a_m A_m/(1+s t_m) + b_p B_p/((1+s t_f)(1+s t_p))
     CLASS topology (cascade fuel -> moderator -> propellant) is kept for the PDF check.

  Closed loop:  K G(s) = 1 / ( D_kin(s)/q0 + F(s) ),
      D_kin(s) = s Lambda + sum_i s beta_i/(s + lambda_i)
  Units follow the class convention: q0 in W/cm^3, A in cm^3 K/W, so the gain
  is in dB re 1 (W/cm^3) per unit reactivity.

Stability verdict (from ntp_stability.py rev 5): D0 = a_f A_f + a_m A_m - b_p B_p
must be negative (self-regulating) and the resonant peak modest.  Open-loop
margins do not apply to this closed-loop function.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np

from .kinetics import build_groups

W_MIN, W_MAX = 6.0e-4, 6.4e3

# ---------------------------------------------------------------------------
# CLASS model (verbatim physics from ntp_stability.py)
# ---------------------------------------------------------------------------
PHYS = dict(q0=3750.0, Lambda=1.00e-4, Sfm=3.5, rf=0.025, kf=0.23, Cpf=0.15, pf=13.5,
            alphaf=-2.00e-5, Smp=8.3, rm=0.2, km=0.31, Cpm=1.9, pm=1.7, alpham=-4.50e-5,
            Cpp=16.8, hc=0.5, P=7.0, T=1500.0, R=4.2, mdot=0.083, bp=100.0)


def derive_thermal_params(phys: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    p = dict(PHYS if phys is None else phys)
    Ufm = p["kf"] * p["Sfm"] / p["rf"]
    Ump = p["Smp"] / (p["rm"] / p["km"] + 1.0 / p["hc"])
    tau_f = p["pf"] * p["Cpf"] / Ufm
    tau_m = (p["pm"] * p["Cpm"]) / (Ufm + Ump)
    tau_p = (p["P"] * p["Cpp"]) / (p["R"] * p["T"] * (Ump + 2.0 * p["mdot"] * p["Cpp"]))
    A_f = 1.0 / Ufm
    A_m = 1.0 / (Ufm + Ump)
    B_p = (Ump * p["P"]) / (p["R"] * p["T"] ** 2 * (Ufm + Ump) * (Ump + 2.0 * p["mdot"] * p["Cpp"]))
    D0 = p["alphaf"] * A_f + p["alpham"] * A_m - p["bp"] * B_p
    return dict(q0=p["q0"], Lambda=p["Lambda"], tau_f=tau_f, A_f=A_f, alpha_f=p["alphaf"],
                tau_m=tau_m, A_m=A_m, alpha_m=p["alpham"], tau_p=tau_p, B_p=B_p,
                beta_p=p["bp"], Ufm=Ufm, Ump=Ump, D0=D0, mdot=p["mdot"], topology="class")


@dataclass
class StabilityCase:
    name: str
    params: Dict[str, float]
    f238: float = 0.0
    color: str = "tab:blue"


def transfer_function(omega, case: StabilityCase):
    p = case.params
    beta, lam = _groups(case.f238)
    w = np.atleast_1d(np.asarray(omega, float))
    s = 1j * w
    D_kin = s * p["Lambda"] + np.sum(s[:, None] * beta[None, :] / (s[:, None] + lam[None, :]), axis=1)
    kin = D_kin / p["q0"]
    lag_f = 1.0 + s * p["tau_f"]
    lag_m = 1.0 + s * p["tau_m"]
    lag_p = 1.0 + s * p["tau_p"]
    fuel = -p["alpha_f"] * p["A_f"] / lag_f
    if p.get("topology", "class") == "class":
        mod = -p["alpha_m"] * p["A_m"] / (lag_f * lag_m)
        prop = +p["beta_p"] * p["B_p"] / (lag_f * lag_m * lag_p)
    else:
        mod = -p["alpha_m"] * p["A_m"] / lag_m
        prop = +p["beta_p"] * p["B_p"] / (lag_f * lag_p)
    return 1.0 / (kin + fuel + mod + prop)


def _groups(f238):
    """12 groups in ntp_stability.py order (beta, lam), unsorted is fine for sums."""
    lam, bi = build_groups(f238)
    return bi, lam


def gain_phase(omega, case):
    tf = transfer_function(omega, case)
    return 20.0 * np.log10(np.abs(tf)), np.degrees(np.unwrap(np.angle(tf)))


def diagnose(case: StabilityCase, n_points: int = 2000) -> Dict:
    omega = np.logspace(math.log10(W_MIN), math.log10(W_MAX), n_points)
    g, ph = gain_phase(omega, case)
    p = case.params
    D0 = p.get("alpha_f", 0) * p.get("A_f", 0) + p.get("alpha_m", 0) * p.get("A_m", 0) \
        - p.get("beta_p", 0) * p.get("B_p", 0)
    g_dc = 20.0 * math.log10(1.0 / abs(D0)) if D0 != 0 else float("nan")
    i_g, i_ph = int(np.argmax(g)), int(np.argmax(ph))
    peaking = float(g[i_g] - g[0])
    if D0 >= 0:
        verdict = "UNSTABLE / not self-regulating (D0 >= 0)"
    elif peaking > 15.0:
        verdict = "MARGINALLY STABLE / lightly damped (large resonant peak)"
    else:
        verdict = "STABLE (self-regulating, D0 < 0, modest resonance)"
    return dict(case_name=case.name, total_beta=float(_groups(case.f238)[0].sum()),
                D0=D0, g_lo=float(g[0]), ph_lo=float(ph[0]), g_dc_expected=g_dc,
                g_peak=float(g[i_g]), w_gpeak=float(omega[i_g]), peaking_db=peaking,
                ph_peak=float(ph[i_ph]), w_phpeak=float(omega[i_ph]), g_hi=float(g[-1]),
                ph_hi=float(ph[-1]), verdict=verdict,
                **{k: p[k] for k in ("tau_f", "tau_m", "tau_p", "A_f", "A_m", "B_p",
                                     "alpha_f", "alpha_m", "beta_p", "q0", "Lambda") if k in p})


def check_against_pdf():
    """ntp_stability.py rev 5 self-check: f238 = 0, PHYS defaults -> class PDF plot."""
    ref = StabilityCase("check", derive_thermal_params(), 0.0)
    w = np.logspace(math.log10(W_MIN), math.log10(W_MAX), 4000)
    g, ph = gain_phase(w, ref)
    i, j = int(np.argmax(g)), int(np.argmax(ph))
    assert abs(g[0] - 110.5) < 1.5 and abs(ph[0]) < 10.0, "low-frequency gain/phase off"
    assert abs(g[i] - 115.5) < 2.0 and 15.0 < w[i] < 40.0, "gain peak off"
    assert abs(ph[j] - 28.0) < 5.0 and 5.0 < w[j] < 20.0, "phase peak off"
    assert abs(g[-1] - 76.0) < 3.0 and abs(ph[-1] + 90.0) < 5.0, "high-frequency end off"
    return dict(g_lo=float(g[0]), g_peak=float(g[i]), w_peak=float(w[i]),
                ph_peak=float(ph[j]), g_hi=float(g[-1]))


# ---------------------------------------------------------------------------
# ROM mode
# ---------------------------------------------------------------------------
def params_from_rom(res) -> Dict[str, float]:
    """Class-unit transfer-function parameters from an EngineResult (needs kinetics)."""
    L = res.lumped
    kp = res.core.neut.kinetics
    q0 = L["q0_W_m3"]
    A_f = L["A_f_K_m3_W"]
    A_m = L.get("A_m_K_m3_W", 0.0)
    return dict(
        q0=q0 * 1e-6, Lambda=kp.Lambda_s,
        tau_f=L["tau_f_s"], A_f=A_f * 1e6, alpha_f=kp.alpha_fuel_per_K,
        tau_m=max(L.get("tau_m_s", 1.0), 1e-6), A_m=A_m * 1e6, alpha_m=kp.alpha_mod_per_K,
        tau_p=L["tau_p_s"], B_p=L["B_p_kgm3_per_Wm3"] * 1e3,
        beta_p=kp.alpha_H2_per_kgm3 * 1e3, topology="rom")


def case_from_rom(res, name=None, color="tab:blue") -> StabilityCase:
    return StabilityCase(name or res.tag, params_from_rom(res),
                         res.core.neut.kinetics.f238, color)


def bode_overlay(cases, out_png, title="Closed-loop transfer function (ROM-derived)"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    w = np.logspace(math.log10(W_MIN), math.log10(W_MAX), 800)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for c in cases:
        g, ph = gain_phase(w, c)
        a1.semilogx(w, g, color=c.color, lw=2, label=c.name)
        a2.semilogx(w, ph, color=c.color, lw=2, label=c.name)
    a1.set_ylabel("Gain (dB re W/cm³ per unit ρ)"); a2.set_ylabel("Phase (deg)")
    a2.set_xlabel("Perturbation frequency ω (rad/s)"); a1.set_title(title)
    for a in (a1, a2):
        a.grid(True, which="both", ls="--", alpha=0.5); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)


def format_diagnosis(d: Dict) -> str:
    lines = [f"STABILITY — {d['case_name']}",
             f"  beta = {d['total_beta']:.5f}   Lambda = {d.get('Lambda', float('nan')):.3e} s",
             f"  tau_f = {d.get('tau_f', float('nan')):.3e} s  tau_m = {d.get('tau_m', float('nan')):.3e} s"
             f"  tau_p = {d.get('tau_p', float('nan')):.3e} s",
             f"  alpha_f = {d.get('alpha_f', 0)*1e5:+.3f} pcm/K  alpha_m = {d.get('alpha_m', 0)*1e5:+.3f} pcm/K"
             f"  beta_p = {d.get('beta_p', 0):.3g} cm^3/g",
             f"  D0 = {d['D0']:.4e}  -> expected DC gain {d['g_dc_expected']:.2f} dB (computed {d['g_lo']:.2f})",
             f"  gain peak {d['g_peak']:.2f} dB @ {d['w_gpeak']:.3g} rad/s; resonance {d['peaking_db']:.2f} dB",
             f"  VERDICT: {d['verdict']}"]
    return "\n".join(lines)
