"""
Coupled core solver: flow streams, chamber mixing, predicted axial shape  (v6)
=============================================================================
FLOW ARCHITECTURE (from Finseth's state-point schematics)
---------------------------------------------------------
  total pumped flow  mdot_tot
      |-- fuel-element (core) channels : mdot_c, heated by P_core        <- solved here
      |-- prescribed streams (optional): tie rod / slat / annulus / MI ...
      |       from the state point: mdot_i, T_in,i, T_out,i  ->  Q_i = mdot_i (h_out - h_in)
      '-- one hydraulic structural stream (optional, design exploration): flow
              split from pressure balance with the core (HALEU designs, where
              no state point exists yet)
  Every stream joins the chamber at common total pressure and mixes (constant
  total pressure and enthalpy).  Nothing is discarded or vented.

  Heat deposited downstream of the core-inlet state:
        P_downstream = P_reactor * (1 - upstream_heating_fraction)
  (reflector / shield / vessel heating is taken up UPSTREAM of the core inlet;
  Table C-1 closure across 11 Rover/NERVA reactors gives ~4 +/- 3 %, see
  historic.py).  Then
        P_core = P_downstream - sum(Q_prescribed) - Q_hydraulic.
  Energy is conserved exactly:
        sum_i mdot_i h_out,i - sum_i mdot_i h_in,i = P_downstream.
  Single-pass cooling (Pewee) mixes cold tie-rod gas into the chamber and lowers
  the chamber T (and thrust/Isp) far below the fuel-exit T; two-pass regenerative
  cooling (Phoebus 2A) would return it to the core inlet instead (not modelled).

CHAMBER
-------
  The core-channel exit gas enters a plenum through a sudden expansion
  (Borda-Carnot; mass, momentum and total enthalpy conserved, real gas), so the
  chamber total pressure is below the channel-exit stagnation pressure.
  A_plenum = core cross-section if known, else flow area / default_sigma.

AXIAL POWER SHAPE   (v6: Anderson-accelerated fixed point)
-----------------
  The shape <-> (T_f(x), rho(x)) fixed point is solved with Anderson mixing
  (depth `anderson_depth`, damped restart if the residual grows) instead of plain
  under-relaxation: typically 4-6 channel solves to a 5e-4 shape residual rather
  than 8-12 to 2e-3, which also makes the model output smoother in the calibration
  parameters (important for MCMC / gradient-based inference).
  'diffusion' : neutronics.AxialDiffusionModel, fixed-point iteration with the
                channel T(x), rho(x); 'cosine': prescribed (legacy);
                'external': user callable.  Power is conserved exactly.

HOT CHANNEL
-----------
  radial_peaking F_r (power factor) and hot_flow_factor F_f (flow factor,
  default F_r = perfectly orificed): the hot channel's exit-gas enthalpy rise is
  F_r/F_f times the average channel's.  Gives the PEAK FUEL-EXIT GAS temperature
  (Finseth's "peak") and a peak solid-fuel temperature.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, List, Dict
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .gasprops import gas_state, T_from_enthalpy, stagnation_state
from .thermofluid import (ChannelGeometry, OperatingPoint, ChannelResult,
                          solve_channel, cosine_power_shape)
from .neutronics import NeutronicsParams, NeutronicsResult, AxialDiffusionModel
from .fuel import FuelCellParams, fuel_peak_temperature

_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class ParallelStream:
    """A stream that bypasses the fuel channels (state-point data)."""
    name: str
    mdot: float                  # kg/s
    T_in: float                  # K
    T_out: float                 # K


@dataclass
class StructuralPath:
    """OPTIONAL hydraulically-determined stream joining the chamber (design studies)."""
    heat_fraction: float = 0.04     # share of P_downstream heating this stream
    area_ratio: float = 0.05        # effective flow area / total core-channel flow area
    loss_coeff: float = 2.0         # lumped K (inlet-to-chamber), based on A_s


@dataclass
class EngineSetup:
    power_W: float                              # total reported reactor thermal power
    mdot_total: float                           # total pumped flow [kg/s]
    streams: List[ParallelStream] = field(default_factory=list)
    structural: Optional[StructuralPath] = None
    upstream_heating_fraction: float = 0.04
    shape_model: str = "diffusion"              # 'diffusion' | 'cosine' | 'external'
    neutronics: NeutronicsParams = field(default_factory=NeutronicsParams)
    loading: Optional[Callable] = None          # g(xi), relative axial fuel loading
    external_shape: Optional[Callable] = None   # f(x) -> relative shape
    shape_tol: float = 5e-4
    shape_relax: float = 0.6                    # damping of the first / restarted step
    shape_maxit: int = 25
    anderson_depth: int = 3                     # 0 -> plain relaxation (v5 behaviour)
    n_points: int = 101
    n_steps: int = 48                           # RK4 steps along the channel
    chamber_mixing: bool = True
    plenum_area_m2: Optional[float] = None
    default_sigma: float = 0.2                  # flow area / plenum area if unknown
    radial_peaking: float = 1.0
    hot_flow_factor: Optional[float] = None     # None -> equals radial_peaking


@dataclass
class CoreSolution:
    channel: ChannelResult
    mdot_core: float
    mdot_struct: float                  # hydraulic structural stream
    mdot_prescribed: float
    P_downstream_W: float
    P_core_W: float
    Q_prescribed_W: float
    Q_struct_W: float
    T_struct_exit: float
    dp_struct_Pa: float
    area_ratio_used: float
    p_chamber: float                    # chamber total pressure after mixing [Pa]
    p_core_stag: float                  # channel-exit isentropic stagnation pressure [Pa]
    h_chamber: float
    T_chamber: float                    # mixed chamber total temperature [K]
    T_core_exit: float                  # FUEL-EXIT (core-stream) total temperature [K]
    T_exit_peak: float                  # hot-channel exit total temperature [K]
    h_in_total: float
    h_struct_exit: float
    stream_table: List[Dict[str, float]]
    mix: Optional[Dict[str, float]]
    shape_x: np.ndarray
    shape: np.ndarray
    shape_history: List[float]
    shape_converged: bool
    shape_model: str
    neut: Optional[NeutronicsResult]
    Tf_peak: np.ndarray                 # average channel
    Tf_mean: np.ndarray
    dT_cond: np.ndarray
    r_o: float
    hot: Optional[ChannelResult] = None
    Tf_peak_hot: Optional[np.ndarray] = None
    A_plenum: float = 0.0
    n_core_solves: int = 0


def _interp_ext(x, xp, fp):
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    if np.any(lo):
        y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    if np.any(hi):
        y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return y


def _make_q(xs, s, q_avg, L):
    cs = CubicSpline(xs, s)
    norm = cs.integrate(0.0, L) / L
    return lambda x: q_avg * cs(x) / norm          # array-safe


def _normalise_shape(xs, s):
    return s / (_trapz(s, xs) / (xs[-1] - xs[0]))


def sudden_expansion(T1, p1, u1, mdot, A1, A2, alpha_fixed=None) -> Dict[str, float]:
    """
    Real-gas Borda-Carnot sudden expansion A1 -> A2.  Conserves mass, total
    enthalpy and axial momentum (annular face at p1):
        p2 = p1 + (mdot/A2)(u1 - u2),  h2 + u2^2/2 = h1 + u1^2/2,  rho2 u2 A2 = mdot
    """
    st1 = gas_state(T1, p1, alpha_fixed)
    h0 = st1.h + 0.5 * u1 * u1
    G2 = mdot / A2

    def state2(u2):
        p2 = p1 + G2 * (u1 - u2)
        return T_from_enthalpy(h0 - 0.5 * u2 * u2, p2, alpha_fixed), p2

    def f(u2):
        T2, p2 = state2(u2)
        return gas_state(T2, p2, alpha_fixed).rho * u2 - G2

    u2 = brentq(f, 1e-4, u1, xtol=1e-9, rtol=1e-12)
    T2, p2 = state2(u2)
    st2 = gas_state(T2, p2, alpha_fixed)
    stag = stagnation_state(T2, p2, u2, alpha_fixed)
    return dict(T1=T1, p1=p1, u1=u1, A1=A1, A2=A2, mdot=mdot, T2=T2, p2=p2, u2=u2,
                rho2=st2.rho, s1=st1.s, s2=st2.s, h0=h0, T0=stag.T, p0=stag.p,
                M2=u2 / st2.a_sound)


# ---------------------------------------------------------------------------
def solve_core(geom: ChannelGeometry, op: OperatingPoint, setup: EngineSetup,
               fuel: FuelCellParams, A_cell: float) -> CoreSolution:
    L, n = geom.L, geom.n_channels
    st = setup
    sp = st.structural if (st.structural and st.structural.area_ratio > 0.0) else None
    mtot = st.mdot_total
    st_in = gas_state(op.Tb_in, op.p_in)
    A_flow = n * geom.Ac
    A_plenum = st.plenum_area_m2 or A_flow / st.default_sigma
    counter = {"n": 0}

    # ---- prescribed streams (state-point data) ----
    m_presc = sum(s.mdot for s in st.streams)
    stream_table = []
    Q_presc = 0.0
    for s in st.streams:
        h_i, h_o = gas_state(s.T_in, op.p_in).h, gas_state(s.T_out, op.p_in).h
        Q_presc += s.mdot * (h_o - h_i)
        stream_table.append(dict(name=s.name, mdot=s.mdot, T_in=s.T_in, T_out=s.T_out,
                                 h_in=h_i, h_out=h_o, Q=s.mdot * (h_o - h_i)))
    m_pool = mtot - m_presc
    if m_pool <= 0:
        raise ValueError("prescribed streams carry all the flow")
    P_down = st.power_W * (1.0 - st.upstream_heating_fraction)
    Q_s = P_down * sp.heat_fraction if sp else 0.0
    P_core = P_down - Q_presc - Q_s
    if P_core <= 0:
        raise ValueError(f"no power left for the core (P_downstream {P_down/1e6:.1f} MW, "
                         f"stream heating {(Q_presc+Q_s)/1e6:.1f} MW)")
    q_avg = P_core / (n * L)

    xs = np.linspace(0.0, L, st.n_points)
    if st.shape_model == "external" and st.external_shape is not None:
        s = _normalise_shape(xs, np.array([st.external_shape(x) for x in xs]))
    else:
        s = _normalise_shape(xs, np.array([cosine_power_shape(x, L, 1.0, op.power_peaking)
                                           for x in xs]))
    nmodel = AxialDiffusionModel(st.neutronics, L, st.loading) if st.shape_model == "diffusion" else None

    def core_solve(mc, q_func):
        counter["n"] += 1
        return solve_channel(geom, replace(op, mdot_total=mc),
                             n_points=st.n_points, power_shape=q_func, n_steps=st.n_steps)

    def chamber_of(ch):
        if st.chamber_mixing:
            m = sudden_expansion(ch.Tb[-1], ch.p[-1], ch.u[-1], ch.mdot_channel * n,
                                 A_flow, A_plenum)
            return m["T0"], m["p0"], m
        return ch.T0_exit, ch.p0_exit, None

    def dp_struct(ms):
        h_e = st_in.h + Q_s / ms
        try:
            T_e = T_from_enthalpy(h_e, op.p_in, T_hi=15000.0)
        except ValueError:
            T_e = 15000.0
        rho_m = gas_state(0.5 * (op.Tb_in + T_e), op.p_in).rho
        A_s = sp.area_ratio * A_flow
        return sp.loss_coeff * ms ** 2 / (2.0 * rho_m * A_s ** 2), T_e

    def solve_flow(q_func, guess=None):
        if sp is None:
            ch = core_solve(m_pool, q_func)
            if not ch.success:
                raise RuntimeError(f"Core channel failed: {ch.message}")
            return ch, m_pool, 0.0, op.Tb_in, 0.0

        def resid(mc):
            ch = core_solve(mc, q_func)
            if not ch.success:
                return 1.0e9                      # choked: need MORE core flow
            dps, _ = dp_struct(m_pool - mc)
            try:
                return chamber_of(ch)[1] - (op.p_in - dps)
            except ValueError:                    # unphysically hot: too little core flow
                return 1.0e9

        hi_all, lo_all = m_pool * (1.0 - 1e-6), m_pool * 0.10
        mc = None
        if guess:                                  # warm-started secant (3-4 evaluations)
            x0, x1 = guess, guess * 1.005
            f0, f1 = resid(x0), resid(x1)
            for _ in range(8):
                if abs(f1) < 2.0e3 or abs(x1 - x0) < m_pool * 1e-7:
                    mc = x1
                    break
                if f1 == f0 or abs(f1) >= 1.0e8:
                    break
                x2 = min(max(x1 - f1 * (x1 - x0) / (f1 - f0), lo_all), hi_all)
                x0, f0, x1, f1 = x1, f1, x2, resid(x2)
            else:
                mc = x1 if abs(f1) < 2.0e4 else None
        if mc is None:
            f_lo, f_hi = resid(lo_all), resid(hi_all)
            if f_lo * f_hi > 0:
                raise RuntimeError("No hydraulic balance between core and structural "
                                   "stream (check area_ratio / loss_coeff / flow).")
            mc = brentq(resid, lo_all, hi_all, xtol=m_pool * 2e-5, rtol=1e-6)
        ch = core_solve(mc, q_func)
        dps, T_e = dp_struct(m_pool - mc)
        return ch, mc, m_pool - mc, T_e, dps

    history: List[float] = []
    converged = (nmodel is None)
    guess = None
    neut = None
    X_hist: List[np.ndarray] = []
    F_hist: List[np.ndarray] = []
    m_and = max(int(st.anderson_depth), 0)
    for _ in range(max(st.shape_maxit, 1)):
        q_func = _make_q(xs, s, q_avg, L)
        ch, mc, ms, T_se, dps = solve_flow(q_func, guess)
        guess = mc if sp else None
        Tf_peak, dTc, r_o = fuel_peak_temperature(ch.Tw, ch.q_prime, geom.Dh, A_cell, fuel)
        Tf_mean = ch.Tw + 0.5 * dTc
        if nmodel is None:
            break
        neut = nmodel.solve(np.interp(nmodel.xc, ch.x, Tf_mean),
                            np.interp(nmodel.xc, ch.x, ch.rho))
        s_new = _normalise_shape(xs, _interp_ext(xs, nmodel.xc, neut.shape))
        f = s_new - s
        err = float(np.max(np.abs(f)))
        if history and err > 1.5 * history[-1]:      # acceleration misbehaving: restart
            X_hist.clear(); F_hist.clear()
        history.append(err)
        if err < st.shape_tol:
            converged = True
            break
        X_hist.append(s.copy()); F_hist.append(f.copy())
        X_hist, F_hist = X_hist[-(m_and + 1):], F_hist[-(m_and + 1):]
        s_next = s + st.shape_relax * f
        if m_and > 0 and len(F_hist) >= 2:
            dF = np.array([F_hist[i + 1] - F_hist[i] for i in range(len(F_hist) - 1)]).T
            dX = np.array([X_hist[i + 1] - X_hist[i] for i in range(len(X_hist) - 1)]).T
            gam = np.linalg.lstsq(dF, f, rcond=1e-10)[0]
            s_next = s + st.shape_relax * f - (dX + st.shape_relax * dF) @ gam
        s = _normalise_shape(xs, np.maximum(s_next, 1e-3))

    # ---- hot channel ----
    hot, Tf_hot = None, None
    Fr = st.radial_peaking
    if Fr > 1.0 + 1e-9:
        Ff = st.hot_flow_factor if st.hot_flow_factor is not None else Fr
        qf = _make_q(xs, s, q_avg, L)
        hot = solve_channel(geom, replace(op, mdot_total=mc * Ff), n_points=st.n_points,
                            power_shape=lambda x: Fr * qf(x), n_steps=st.n_steps)
        counter["n"] += 1
        if hot.success:
            Tf_hot, _, _ = fuel_peak_temperature(hot.Tw, hot.q_prime, geom.Dh, A_cell, fuel)
        else:
            hot = None

    # ---- chamber ----
    T_c0, p_ch, mix = chamber_of(ch)
    h_in_tot = float(ch.h_t[0])
    h_c = float(ch.h_t[-1])
    h_s = h_in_tot + Q_s / ms if ms > 0 else h_in_tot
    H_out = mc * h_c + ms * h_s + sum(r["mdot"] * r["h_out"] for r in stream_table)
    h_mix = H_out / mtot
    T_ch = T_from_enthalpy(h_mix, p_ch, T_hi=15000.0)

    return CoreSolution(
        channel=ch, mdot_core=mc, mdot_struct=ms, mdot_prescribed=m_presc,
        P_downstream_W=P_down, P_core_W=P_core, Q_prescribed_W=Q_presc, Q_struct_W=Q_s,
        T_struct_exit=T_se, dp_struct_Pa=dps, area_ratio_used=sp.area_ratio if sp else 0.0,
        p_chamber=float(p_ch), p_core_stag=float(ch.p0_exit), h_chamber=h_mix,
        T_chamber=float(T_ch), T_core_exit=float(ch.T0_exit),
        T_exit_peak=float(hot.T0_exit if hot is not None else ch.T0_exit),
        h_in_total=h_in_tot, h_struct_exit=h_s, stream_table=stream_table, mix=mix,
        shape_x=xs, shape=s, shape_history=history, shape_converged=converged,
        shape_model=st.shape_model, neut=neut, Tf_peak=Tf_peak, Tf_mean=Tf_mean,
        dT_cond=dTc, r_o=r_o, hot=hot, Tf_peak_hot=Tf_hot, A_plenum=A_plenum,
        n_core_solves=counter["n"])
