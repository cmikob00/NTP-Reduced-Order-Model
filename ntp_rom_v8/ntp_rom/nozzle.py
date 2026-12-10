"""
Nozzle performance model for NTP (solid-core)  (v6)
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

v6 changes
----------
  * Throat from the SONIC condition u^2 = a^2 (Brent on log p), which is the
    maximum-mass-flux condition for the model's own (equilibrium or frozen) sound
    speed; replaces the bounded minimiser.  Expansions use Newton temperature
    inversions with warm starts (~10x faster).
  * New flow model 'frozen_throat': shifting equilibrium to the throat, composition
    frozen at the throat value downstream (the usual recombination-lag bracket for
    high-area-ratio H2 nozzles; lies between 'equilibrium' and 'frozen').
    Use compare_flow_models(..., include_frozen_throat=True) for the full bracket.
  * Optional conical divergence loss: NozzleGeometry.half_angle_deg multiplies the
    MOMENTUM term of the thrust by (1+cos a)/2.  Default None -> unchanged.

Delivered Isp = eta_noz * ideal (kinetic / boundary-layer / divergence
losses; typically 0.92-0.98).  eta_noz is a calibration parameter.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.optimize import brentq

from .gasprops import gas_state, T_from_entropy, alpha_equilibrium

G0 = 9.80665  # m/s^2


@dataclass
class NozzleGeometry:
    epsilon: float = 100.0          # area ratio Ae/At
    At: Optional[float] = None      # throat area [m^2] (optional)
    eta_noz: float = 0.96           # delivered/ideal Isp
    half_angle_deg: Optional[float] = None   # conical divergence half-angle (None = ignored)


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


def _expand(s0, p, alpha_fixed, T_guess=None):
    T = T_from_entropy(s0, p, alpha_fixed, T_lo=3.0, T_hi=9000.0, T_guess=T_guess)
    return gas_state(T, p, alpha_fixed)


def evaluate_nozzle(
    chamber: ChamberState,
    geom: NozzleGeometry,
    use_dissociation: bool = True,
    flow_model: str = "equilibrium",
) -> NozzleResult:
    """
    flow_model: 'equilibrium' (shifting equilibrium), 'frozen' (composition frozen
    at the chamber value) or 'frozen_throat' (equilibrium to the throat, frozen
    after it).  use_dissociation=False forces pure H2 (alpha = 0, frozen).
    """
    Tc, Pc = chamber.Tc, chamber.Pc
    if not use_dissociation:
        a_fix = 0.0; flow_model = "frozen"
    elif flow_model == "frozen":
        a_fix = alpha_equilibrium(Tc, Pc)
    else:
        a_fix = None                        # equilibrium up to (at least) the throat

    st0 = gas_state(Tc, Pc, a_fix)
    s0, h0 = st0.s, st0.h
    guess = {"T": Tc}

    def G_of(p, afix):
        st = _expand(s0, p, afix, guess["T"])
        guess["T"] = st.T
        dh = h0 - st.h
        return st.rho * np.sqrt(max(2.0 * dh, 0.0)), st

    # throat = sonic point of the model's own sound speed (max mass flux)
    def sonic(lp):
        G, st = G_of(Pc * np.exp(lp), a_fix)
        return (G / st.rho) ** 2 - st.a_sound ** 2

    lp_t = brentq(sonic, np.log(0.2), np.log(0.9995), xtol=1e-13, rtol=1e-13)
    p_t = Pc * float(np.exp(lp_t))
    G_t, st_t = G_of(p_t, a_fix)

    # downstream composition rule
    a_dn = a_fix
    if flow_model == "frozen_throat" and use_dissociation:
        a_dn = st_t.alpha                  # freeze at the throat value
        guess["T"] = st_t.T

    # exit: G*/G_e = epsilon on the supersonic branch
    def f(lp):
        return G_t / G_of(Pc * np.exp(lp), a_dn)[0] - geom.epsilon
    guess["T"] = st_t.T
    lp_e = brentq(f, np.log(1e-7), lp_t - 1e-9, xtol=1e-12)
    pe = Pc * float(np.exp(lp_e))
    G_e, st_e = G_of(pe, a_dn)
    ue = G_e / st_e.rho
    Me = ue / st_e.a_sound

    lam = 1.0
    if geom.half_angle_deg is not None:
        lam = 0.5 * (1.0 + np.cos(np.radians(geom.half_angle_deg)))
    Isp_ideal = lam * ue / G0 + pe / (G_e * G0)
    cstar = Pc / G_t
    Cf = lam * G_t * ue / Pc + geom.epsilon * pe / Pc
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


def compare_flow_models(chamber: ChamberState, geom: NozzleGeometry,
                        include_frozen_throat: bool = False) -> dict:
    """Ideal vacuum Isp for equilibrium vs frozen vs pure-H2 expansion
    (optionally also 'frozen_throat', appended LAST so existing printing is unchanged)."""
    out = {}
    cases = [("equilibrium", dict(flow_model="equilibrium")),
             ("frozen", dict(flow_model="frozen")),
             ("pure_H2", dict(use_dissociation=False))]
    if include_frozen_throat:
        cases.append(("frozen_throat", dict(flow_model="frozen_throat")))
    for name, kw in cases:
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
