"""
Point kinetics for ROM design points  (v10; ported from period_solver.py, C.J. Miko)
==================================================================================
Ported unchanged from period_solver.py (REVISION 3):
  * 12-group isotope-resolved delayed neutrons (Keepin 1957): U-235 thermal +
    U-238 fast, weighted by f238 = fraction of fission NEUTRONS born in U-238
  * inhour equation, ALL roots, bracketed between the poles (no polynomial)
  * analytic step response from the residues
  * point-kinetics ODE with ramp reactivity and lumped thermal feedback, with the
    equilibrium initial condition (theta measured above the idle steady state)
  * self-checks (root residuals, amplitudes sum to 1, ODE vs analytic, no idle drift)

New in v10: the core parameters come FROM THE ROM instead of from presets.
    f238, Lambda, alpha_fuel   <- neutronics.CoreNeutronics (composition-built XS)
    C_th, H_cool               <- materials heat capacity x core volume and the
                                  steady-state fuel-to-coolant temperature rise
  core_from_rom(result) builds a Core; ANL/NSE-20/55 presets are kept as HEU_ANL and
  HALEU_ANL for comparison with period_solver.py.

Conventions as in period_solver.py: rho = (k-1)/k, 1 pcm = 1e-5, $1 = beta_total.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


@dataclass(frozen=True)
class DelayedData:
    name: str
    lam: np.ndarray
    a: np.ndarray
    beta: float
    status: str
    source: str


U235_THERMAL = DelayedData(
    "U-235 thermal", np.array([0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01]),
    np.array([0.033, 0.219, 0.196, 0.395, 0.115, 0.042]), 0.0065, "LITERATURE",
    "Keepin, Wimett & Zeigler, Phys. Rev. 107, 1044 (1957); Hetrick (1971/1993)")
U238_FAST = DelayedData(
    "U-238 fast", np.array([0.0132, 0.0321, 0.139, 0.358, 1.41, 4.02]),
    np.array([0.013, 0.137, 0.162, 0.388, 0.225, 0.075]), 0.0148, "LITERATURE",
    "Keepin, Wimett & Zeigler, Phys. Rev. 107, 1044 (1957)")


def build_groups(f238: float):
    """(lam, beta_i) for the 12 isotope-resolved groups, sorted by lambda."""
    lam = [U235_THERMAL.lam]
    bi = [(1.0 - f238) * U235_THERMAL.beta * U235_THERMAL.a]
    if f238 > 0.0:
        lam.append(U238_FAST.lam)
        bi.append(f238 * U238_FAST.beta * U238_FAST.a)
    lam, bi = np.concatenate(lam), np.concatenate(bi)
    o = np.argsort(lam)
    return lam[o], bi[o]


@dataclass
class Core:
    name: str
    f238: float
    Lam: float
    alpha_T: float              # d rho / d T_fuel [1/K]
    c_th: float                 # lumped fuel heat capacity [J/K]
    H_cool: float               # fuel-to-coolant conductance [W/K]
    P_init: float = 1.0e6       # idle power for transients [W]
    provenance: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self.lam, self.beta_i = build_groups(self.f238)
        self.beta = float(self.beta_i.sum())


# period_solver.py presets (ANL/NSE-20/55), kept for comparison
HEU_ANL = Core("HEU (ANL preset)", 0.01, 5.0e-5, -1.20e-5, 1469.5 * 550.0, 540e6 / 2400.0,
               provenance={"source": "period_solver.py REVISION 3 / ANL/NSE-20/55"})
HALEU_ANL = Core("HALEU (ANL preset)", 0.08, 5.0e-5, -3.17e-5, 1576.4 * 550.0, 540e6 / 2400.0,
                 provenance={"source": "period_solver.py REVISION 3 / ANL/NSE-20/55"})


def core_from_rom(res, name: Optional[str] = None) -> Core:
    """Build a kinetics Core from an EngineResult whose neutronics carried kinetics."""
    kp = res.core.neut.kinetics
    lump = res.lumped
    return Core(name or res.tag, kp.f238, kp.Lambda_s, kp.alpha_fuel_per_K,
                c_th=lump["C_fuel_J_K"], H_cool=lump["H_fuel_coolant_W_K"],
                provenance={"f238": "DERIVED: neutronics fission-neutron split",
                            "Lambda": "DERIVED: 3-group <1/v> flux / nu-fission (no adjoint)",
                            "alpha_T": "DERIVED: uniform +/-50 K fuel perturbation, control fixed",
                            "c_th": "DERIVED: fuel-solid rho*cp x volume",
                            "H_cool": "DERIVED: P_core / (T_fuel,mean - T_bulk,mean)"})


# ---------------------------------------------------------------------------
def _f(w, rho, Lam, lam, bi):
    return rho - Lam * w - np.sum(bi * w / (w + lam))


def inhour_roots(rho, Lam, lam, bi):
    """All N+1 real inhour roots, descending (bracketed between poles)."""
    if rho == 0.0:
        raise ValueError("rho = 0 has the trivial root omega = 0")
    poles = np.sort(-lam)[::-1]
    args = (rho, Lam, lam, bi)
    roots = []
    lo = poles[0] + 1e-9 * abs(poles[0] - poles[1])
    hi = max(rho / Lam, 0.0) * (1.0 + 1e-9) + 1e-12
    roots.append(brentq(_f, lo, hi, args=args, xtol=1e-14, rtol=1e-13))
    for p_hi, p_lo in zip(poles[:-1], poles[1:]):
        gap = p_hi - p_lo
        roots.append(brentq(_f, p_lo + 1e-9 * gap, p_hi - 1e-9 * gap, args=args,
                            xtol=1e-14, rtol=1e-13))
    hi = poles[-1] - 1e-9 * abs(poles[-1])
    lo = hi - 1.0
    while _f(lo, *args) < 0.0:
        lo = hi - 2.0 * (hi - lo)
    roots.append(brentq(_f, lo, hi, args=args, xtol=1e-12, rtol=1e-13))
    return np.array(sorted(roots, reverse=True))


def asymptotic_period(rho, core: Core, Lam=None):
    Lam = core.Lam if Lam is None else Lam
    return 1.0 / inhour_roots(rho, Lam, core.lam, core.beta_i)[0]


def step_response(t, rho, core: Core):
    w = inhour_roots(rho, core.Lam, core.lam, core.beta_i)
    num = core.Lam + np.array([np.sum(core.beta_i / (wj + core.lam)) for wj in w])
    den = core.Lam + np.array([np.sum(core.beta_i * core.lam / (wj + core.lam) ** 2) for wj in w])
    A = num / den
    t = np.atleast_1d(t)
    return (A[None, :] * np.exp(np.outer(t, w))).sum(axis=1), A


def run_transient(core: Core, ramp_dollars_per_s, rho_final_dollars, t_end, feedback=True,
                  n_cap=2.0e3):
    """State [n, c_1..c_N, theta]; theta = fuel T rise above idle (equilibrium IC)."""
    lam, bi, Lam, beta = core.lam, core.beta_i, core.Lam, core.beta
    rho_f, rate = rho_final_dollars * beta, ramp_dollars_per_s * beta

    def rhs(t, y):
        n, c, th = y[0], y[1:-1], y[-1]
        rho = min(rate * t, rho_f) + (core.alpha_T * th if feedback else 0.0)
        dn = (rho - beta) / Lam * n + np.dot(lam, c)
        dc = bi * n / Lam - lam * c
        dth = (core.P_init * (n - 1.0) - core.H_cool * th) / core.c_th
        return np.concatenate(([dn], dc, [dth]))

    def runaway(t, y):
        return y[0] - n_cap
    runaway.terminal = True
    y0 = np.concatenate(([1.0], bi / (lam * Lam), [0.0]))
    return solve_ivp(rhs, (0.0, t_end), y0, method="Radau", rtol=1e-8, atol=1e-10,
                     events=runaway, t_eval=np.linspace(0.0, t_end, 2000))


def self_checks(cores=(HEU_ANL, HALEU_ANL), verbose=True):
    """period_solver.py self-checks, applied to any list of cores."""
    out = []
    for core in cores:
        for rho in (0.3 * core.beta, 0.9 * core.beta, 1.2 * core.beta, -0.5 * core.beta):
            w = inhour_roots(rho, core.Lam, core.lam, core.beta_i)
            res = max(abs(_f(wj, rho, core.Lam, core.lam, core.beta_i)) for wj in w)
            assert res < 1e-9, f"{core.name}: inhour residual {res:.2e}"
        _, A = step_response(0.0, 0.3 * core.beta, core)
        assert abs(A.sum() - 1.0) < 1e-8, "amplitudes do not sum to 1"
        sol = run_transient(core, 1e9, 0.3, 30.0, feedback=False)
        n_an, _ = step_response(sol.t, 0.3 * core.beta, core)
        m = sol.t > 0.05
        err = float(np.max(np.abs(sol.y[0][m] / n_an[m] - 1.0)))
        assert err < 5e-3, f"{core.name}: ODE vs analytic mismatch {err:.2e}"
        s0 = run_transient(core, 0.0, 0.0, 60.0, feedback=True)
        drift = abs(s0.y[0][-1] - 1.0)
        assert drift < 1e-6, f"{core.name}: idle drift {drift:.2e}"
        out.append((core.name, err))
        if verbose:
            print(f"[kinetics check] {core.name}: roots, amplitudes, ODE-vs-analytic "
                  f"(err {err:.1e}), idle stability OK; beta = {core.beta:.5f}")
    return out


def summary(core: Core) -> Dict[str, float]:
    return {
        "beta_total": core.beta, "dollar_pcm": core.beta * 1e5, "f238": core.f238,
        "Lambda_s": core.Lam, "alpha_T_pcm_per_K": core.alpha_T * 1e5,
        "period_at_+0.5$_s": asymptotic_period(0.5 * core.beta, core),
        "period_at_+300pcm_s": asymptotic_period(300e-5, core),
        "decay_time_at_-1$_s": abs(asymptotic_period(-core.beta, core)),
        "fuel_time_constant_s": core.c_th / core.H_cool,
    }


def plot_period(cores, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rho = np.linspace(3.0e-4, 2.0e-2, 250)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5))
    for c, col in zip(cores, ["tab:blue", "tab:red", "tab:green", "tab:purple"]):
        T = np.array([asymptotic_period(r, c) for r in rho])
        a1.semilogy(rho * 1e5, T, color=col, lw=2, label=f"{c.name} (β={c.beta:.5f}, Λ={c.Lam:.1e} s)")
        a2.semilogy(rho / c.beta, T, color=col, lw=2, label=c.name)
        a1.axvline(c.beta * 1e5, color=col, ls=":", label=f"{c.name} prompt critical {c.beta*1e5:.0f} pcm")
    a2.axvline(1.0, color="k", ls=":")
    a1.set(xlabel="Reactivity (pcm)", ylabel="Stable period (s)", xlim=(0, 900), ylim=(1e-2, 1e3))
    a2.set(xlabel="Reactivity ($)", ylabel="Stable period (s)", xlim=(0, 1.1), ylim=(1e-2, 1e3))
    for a in (a1, a2):
        a.grid(True, which="both", alpha=0.3); a.legend(fontsize=7)
    fig.suptitle("Asymptotic period from ROM-derived kinetics parameters")
    fig.tight_layout(); fig.savefig(out_png, dpi=140); plt.close(fig)
