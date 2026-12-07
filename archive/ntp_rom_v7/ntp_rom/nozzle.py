"""
Nozzle performance model for NTP (solid-core)  (v2)
===================================================
1-D isentropic expansion from the *stagnation* chamber state, using the
same equilibrium-hydrogen property model as the core channel.

Changes relative to v1
----------------------
  * Real isentrope (s = const) with h, rho from gasprops; the throat is
    found as the maximum of the mass flux G = rho*u, and the exit as the
    pressure where G*/G_e = epsilon.  No constant-gamma area-Mach inversion.
  * Equilibrium (shifting) or frozen composition, selectable.  Both are
    reported by compare_flow_models() as a bracket on chemistry effects.
  * Vacuum thrust is exact for 1-D flow:  F = mdot*ue + pe*Ae, so
        Isp_vac = ue/g0 + pe/(G_e*g0)
    The v1 "blend of two Isp estimates" is removed.
  * Energy audit: h0 - h_e - ue^2/2 (should be ~0) is returned.

Delivered Isp = eta_noz * ideal (kinetic / boundary-layer / divergence
losses; typically 0.92-0.98).  eta_noz is a calibration parameter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .gasprops import gas_state, T_from_entropy, alpha_equilibrium

G0 = 9.80665  # m/s^2


@dataclass
class NozzleGeometry:
    epsilon: float = 100.0          # area ratio Ae/At
    At: Optional[float] = None      # throat area [m^2] (optional)
    eta_noz: float = 0.96           # delivered/ideal Isp


@dataclass
class ChamberState:
    Tc: float                       # chamber STAGNATION temperature [K]
    Pc: float                       # chamber STAGNATION pressure [Pa]
    mdot: Optional[float] = None    # mass flow through the nozzle [kg/s]


@dataclass
class NozzleResult:
    Isp_ideal_vac: float
    Isp_delivered: float
    cstar: float
    ue: float
    Te: float
    pe: float
    gamma: float                    # isentropic exponent at the chamber
    MW: float                       # chamber molecular weight [kg/kmol]
    thrust: Optional[float] = None  # delivered vacuum thrust [N]
    Cf: float = 0.0                 # ideal vacuum thrust coefficient
    Me: float = 0.0
    p_throat: float = 0.0
    T_throat: float = 0.0
    alpha_chamber: float = 0.0
    alpha_exit: float = 0.0
    h0: float = 0.0
    h_exit: float = 0.0
    energy_residual: float = 0.0    # (h0 - he - ue^2/2)/h0, ~0 by construction
    flow_model: str = "equilibrium"


def _expand(s0, p, alpha_fixed):
    T = T_from_entropy(s0, p, alpha_fixed, T_lo=3.0, T_hi=9000.0)
    return gas_state(T, p, alpha_fixed)


def evaluate_nozzle(
    chamber: ChamberState,
    geom: NozzleGeometry,
    use_dissociation: bool = True,
    flow_model: str = "equilibrium",
) -> NozzleResult:
    """
    flow_model: 'equilibrium' (shifting equilibrium) or 'frozen'
    (composition frozen at the chamber value).  use_dissociation=False
    forces pure H2 (alpha = 0, frozen).
    """
    Tc, Pc = chamber.Tc, chamber.Pc
    if not use_dissociation:
        a_fix = 0.0; flow_model = "frozen"
    elif flow_model == "frozen":
        a_fix = alpha_equilibrium(Tc, Pc)
    else:
        a_fix = None

    st0 = gas_state(Tc, Pc, a_fix)
    s0, h0 = st0.s, st0.h

    def G_of(p):
        st = _expand(s0, p, a_fix)
        dh = h0 - st.h
        return st.rho * np.sqrt(max(2.0 * dh, 0.0)), st

    # throat = maximum mass flux
    r = minimize_scalar(lambda lp: -G_of(Pc * np.exp(lp))[0],
                        bounds=(np.log(0.3), np.log(0.95)), method="bounded",
                        options={"xatol": 1e-8})
    p_t = Pc * float(np.exp(r.x))
    G_t, st_t = G_of(p_t)

    # exit: G*/G_e = epsilon on the supersonic branch
    f = lambda lp: G_t / G_of(Pc * np.exp(lp))[0] - geom.epsilon
    lp_e = brentq(f, np.log(1e-7), np.log(p_t) - np.log(Pc) - 1e-9, xtol=1e-12)
    pe = Pc * float(np.exp(lp_e))
    G_e, st_e = G_of(pe)
    ue = G_e / st_e.rho
    Me = ue / st_e.a_sound

    Isp_ideal = ue / G0 + pe / (G_e * G0)
    cstar = Pc / G_t
    Cf = G_t * ue / Pc + geom.epsilon * pe / Pc
    Isp_del = Isp_ideal * geom.eta_noz
    thrust = chamber.mdot * Isp_del * G0 if chamber.mdot is not None else None

    return NozzleResult(
        Isp_ideal_vac=float(Isp_ideal), Isp_delivered=float(Isp_del),
        cstar=float(cstar), ue=float(ue), Te=float(st_e.T), pe=float(pe),
        gamma=float(st0.gamma_s), MW=float(st0.mw), thrust=thrust, Cf=float(Cf),
        Me=float(Me), p_throat=float(p_t), T_throat=float(st_t.T),
        alpha_chamber=float(st0.alpha), alpha_exit=float(st_e.alpha),
        h0=float(h0), h_exit=float(st_e.h),
        energy_residual=float((h0 - st_e.h - 0.5 * ue * ue) / h0),
        flow_model=flow_model,
    )


def compare_flow_models(chamber: ChamberState, geom: NozzleGeometry) -> dict:
    """Ideal vacuum Isp for equilibrium vs frozen vs pure-H2 expansion."""
    out = {}
    for name, kw in (("equilibrium", dict(flow_model="equilibrium")),
                     ("frozen", dict(flow_model="frozen")),
                     ("pure_H2", dict(use_dissociation=False))):
        out[name] = evaluate_nozzle(chamber, geom, **kw).Isp_ideal_vac
    return out


def demo():
    ch = ChamberState(Tc=2550.0, Pc=3.5e6, mdot=12.0)
    geom = NozzleGeometry(epsilon=100.0, eta_noz=0.96)
    res = evaluate_nozzle(ch, geom)
    print("=== Nozzle Demo (T0=2550 K, p0=3.5 MPa, eps=100) ===")
    print(f"gamma_s(chamber) = {res.gamma:.3f}   MW = {res.MW:.3f}")
    print(f"c*               = {res.cstar:.1f} m/s")
    print(f"ue / Me          = {res.ue:.1f} m/s / {res.Me:.2f}")
    print(f"Te / pe          = {res.Te:.0f} K / {res.pe:.0f} Pa")
    print(f"Isp ideal vac    = {res.Isp_ideal_vac:.1f} s")
    print(f"Isp delivered    = {res.Isp_delivered:.1f} s")
    print(f"Cf (vac)         = {res.Cf:.3f}")
    print(f"energy residual  = {res.energy_residual:.1e}")
    print(f"flow-model bracket: {compare_flow_models(ch, geom)}")


if __name__ == "__main__":
    demo()
