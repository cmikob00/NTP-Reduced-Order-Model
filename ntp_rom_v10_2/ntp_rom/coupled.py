"""
Coupled core solver: flow network, energy deposition, chamber mixing, neutronics  (v10.1)
=====================================================================================
v10 removes every input that was inferred from the observations it is compared with:
  * NO bypass fraction chosen to hit the card T_exit (v5-v9 _infer_default_bypass)
  * NO bypass exit temperature set from the card T_chamber
  * NO inlet pressure set to 1.25 x the card chamber pressure (see design_spec.py)
and replaces the remaining heating fudge factors with physics:
  * upstream (reflector / vessel / nozzle / leakage) heating and the heat that
    goes into non-fuel structure come from the ENERGY-DEPOSITION split computed
    by the neutronics (neutronics.CoreNeutronics._energy)
  * bypass flow through non-fuel paths is solved from the PRESSURE BALANCE with
    the fuel channels (both start at the core inlet plenum and end in the chamber).
    Its flow area ratio is a physical, uncertain input (calibrated per card).
  * the axial power shape AND the radial peaking come from 3-group diffusion with
    feedback from the channel solution (T_fuel, T_gas, rho_H2)

FLOW ARCHITECTURE
  total pumped flow  mdot_tot
      |-- fuel-element channels : mdot_c, heated by P_core            <- solved
      |-- prescribed streams    : state-point data (Pewee tie rods ...)  Q_i = mdot_i dh_i
      '-- hydraulic bypass      : support / filler / periphery paths, flow split from
                                  p_in - dp_bypass(m_b) = p_chamber(core);  heated by the
                                  deposition in support (+ moderator if cooled in parallel)
  Heat taken up before the core inlet (reflector, nozzle, vessel, shield, escaped
  gammas, leaked neutrons, and the moderator when it is cooled two-pass) is the
  UPSTREAM heating; the core-inlet state T_in already contains it, so
        P_downstream = P_reactor (1 - f_upstream).
  If the design gives a pump-exit temperature instead, T_in is computed from it.
  Energy is conserved exactly:  sum mdot h_out - sum mdot h_in = P_downstream.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Callable, Optional, List, Dict
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from .gasprops import gas_state, T_from_enthalpy, stagnation_state
from .thermofluid import (ChannelGeometry, OperatingPoint, ChannelResult,
                          solve_channel, cosine_power_shape, friction_factor, mu_H2)
from .neutronics import NeutronicsParams, NeutronicsResult, CoreNeutronics, EnergySplit
from .materials import CoreLayout
from .fuel import FuelCellParams, fuel_peak_temperature

_trapz = getattr(np, "trapezoid", None) or np.trapz


@dataclass
class ParallelStream:
    """A stream that bypasses the fuel channels (state-point data)."""
    name: str
    mdot: float
    T_in: float
    T_out: float


@dataclass
class BypassPath:
    """
    Hydraulically determined non-fuel flow path (support elements, tie tubes, filler,
    core periphery) joining the chamber.  Loss: dp = (f L/D_b + K_minor) rho u^2/2
    with D_b equal to the fuel-channel D_h [ASSUMED] and K_minor = 1.5 (entry + exit).
    """
    area_ratio: float = 0.05            # bypass flow area / fuel-channel flow area (physical, uncertain)
    K_minor: float = 1.5
    heat_fraction: Optional[float] = None   # None -> from the energy-deposition split
    D_h_m: Optional[float] = None


# v9 name kept so old scripts import
StructuralPath = BypassPath


@dataclass
class EngineSetup:
    power_W: float
    mdot_total: float
    layout: Optional[CoreLayout] = None
    streams: List[ParallelStream] = field(default_factory=list)
    bypass: Optional[BypassPath] = None
    upstream_heating_fraction: Optional[float] = None   # None -> derived from deposition
    moderator_cooling: str = "two_pass"                 # 'two_pass' (upstream) | 'parallel' (bypass)
    support_cooling: str = "with_bypass"                # v10.1: 'with_bypass' | 'two_pass' (upstream)
    T_pump_exit_K: Optional[float] = None               # if set, core-inlet T computed from upstream heat
    shape_model: str = "multigroup"                     # 'multigroup' | 'cosine' | 'external'
    neutronics: NeutronicsParams = field(default_factory=NeutronicsParams)
    loading: Optional[Callable] = None
    external_shape: Optional[Callable] = None
    shape_tol: float = 2e-3
    shape_relax: float = 0.7
    shape_maxit: int = 25
    n_points: int = 101
    chamber_mixing: bool = True
    plenum_area_m2: Optional[float] = None
    default_sigma: float = 0.2
    radial_peaking: Optional[float] = None              # None -> neutronics F_r
    hot_flow_factor: Optional[float] = None             # None -> equals F_r (perfect orificing)
    want_kinetics: bool = False
    orificing: str = "uniform_exit_T"   # v10.1: 'uniform_exit_T' (Rover/NERVA practice: per-channel
                                        # orifice-jets sized so every channel reaches the same exit T;
                                        # the unorificed peak channel carries F_r x the mean flow and
                                        # sets the plenum-to-plenum pressure drop) | 'none'
    element_channel_peaking: float = 1.0  # v10.2: hottest channel / element mean (multiplies the
                                          # neutronics F_r for the hot channel and orifice sizing)
    power_basis: str = "thermal"        # v10.1: 'thermal' (total recoverable fission power) |
                                        # 'calorimetric' (power that ends in the propellant:
                                        # Rover/NERVA reported powers are enthalpy balances)


@dataclass
class CoreSolution:
    channel: ChannelResult
    mdot_core: float
    mdot_struct: float
    mdot_prescribed: float
    P_downstream_W: float
    P_core_W: float
    Q_prescribed_W: float
    Q_struct_W: float
    T_struct_exit: float
    dp_struct_Pa: float
    area_ratio_used: float
    p_chamber: float
    p_core_stag: float
    h_chamber: float
    T_chamber: float
    T_core_exit: float
    T_exit_peak: float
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
    Tf_peak: np.ndarray
    Tf_mean: np.ndarray
    dT_cond: np.ndarray
    r_o: float
    hot: Optional[ChannelResult] = None
    Tf_peak_hot: Optional[np.ndarray] = None
    A_plenum: float = 0.0
    n_core_solves: int = 0
    upstream_fraction: float = 0.0
    upstream_source: str = ""
    energy: Optional[EnergySplit] = None
    lost_fraction: float = 0.0           # v10.1: of power_W, leaves the engine (thermal basis only)
    dp_orifice_Pa: float = 0.0           # v10.1: flow-control orifice drop of the mean channel
    radial_peaking: float = 1.0
    Tb_in_used: float = 0.0
    Q_moderator_W: float = 0.0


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
    return lambda x: float(q_avg * cs(x) / norm)


def _normalise_shape(xs, s):
    return s / (_trapz(s, xs) / (xs[-1] - xs[0]))


def sudden_expansion(T1, p1, u1, mdot, A1, A2, alpha_fixed=None) -> Dict[str, float]:
    """Real-gas Borda-Carnot sudden expansion (mass, momentum, total enthalpy)."""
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
def _split(energy: Optional[EnergySplit], st: EngineSetup, has_presc: bool):
    """
    Map the deposition split to fractions OF power_W:
        (f_upstream_into_gas, f_bypass, f_moderator_upstream, source, f_lost)
    support heat -> bypass path if one exists, else into the fuel channels
    (support cooled by conduction to the fuel flow) [ASSUMED];
    moderator heat -> upstream (two-pass) or bypass (parallel).
    When prescribed streams exist their measured heat replaces the bypass share.
    v10.1: energy that leaves the engine (EnergySplit.lost) is removed for a
    'thermal' power basis; for a 'calorimetric' basis power_W already excludes it,
    so the in-engine fractions are renormalised by 1/(1 - lost).
    """
    if energy is None:
        f_up = 0.04 if st.upstream_heating_fraction is None else st.upstream_heating_fraction
        return f_up, 0.0, 0.0, "default 0.04 (no neutronics)", 0.0
    lost = float(getattr(energy, "lost", 0.0))
    c = 1.0 / (1.0 - lost) if st.power_basis == "calorimetric" else 1.0
    f_lost = 0.0 if st.power_basis == "calorimetric" else lost
    f_up = energy.upstream * c
    f_mod_up = energy.moderator * c if st.moderator_cooling == "two_pass" else 0.0
    sup_up = st.support_cooling == "two_pass"
    if sup_up:
        f_mod_up += energy.support * c
    f_byp = 0.0
    if st.bypass is not None and not has_presc:
        f_byp = ((0.0 if sup_up else energy.support)
                 + (energy.moderator if st.moderator_cooling == "parallel" else 0.0)) * c
        if st.bypass.heat_fraction is not None:
            f_byp = st.bypass.heat_fraction
    src = f"energy deposition (neutronics; {st.power_basis} power basis)"
    if st.upstream_heating_fraction is not None:
        f_up, f_mod_up, src, f_lost = st.upstream_heating_fraction, 0.0, "user override", 0.0
    return f_up + f_mod_up, f_byp, f_mod_up, src, f_lost


def solve_core(geom: ChannelGeometry, op: OperatingPoint, setup: EngineSetup,
               fuel: FuelCellParams, A_cell: float) -> CoreSolution:
    L, n = geom.L, geom.n_channels
    st = setup
    bp = st.bypass if (st.bypass and st.bypass.area_ratio > 0.0) else None
    mtot = st.mdot_total
    A_flow = n * geom.Ac
    A_plenum = st.plenum_area_m2 or A_flow / st.default_sigma
    counter = {"n": 0}

    m_presc = sum(s.mdot for s in st.streams)
    stream_table, Q_presc = [], 0.0
    for s in st.streams:
        h_i, h_o = gas_state(s.T_in, op.p_in).h, gas_state(s.T_out, op.p_in).h
        Q_presc += s.mdot * (h_o - h_i)
        stream_table.append(dict(name=s.name, mdot=s.mdot, T_in=s.T_in, T_out=s.T_out,
                                 h_in=h_i, h_out=h_o, Q=s.mdot * (h_o - h_i)))
    m_pool = mtot - m_presc
    if m_pool <= 0:
        raise ValueError("prescribed streams carry all the flow")

    xs = np.linspace(0.0, L, st.n_points)
    if st.shape_model == "external" and st.external_shape is not None:
        s = _normalise_shape(xs, np.array([st.external_shape(x) for x in xs]))
    else:
        s = _normalise_shape(xs, np.array([cosine_power_shape(x, L, 1.0, op.power_peaking)
                                           for x in xs]))
    nmodel = None
    if st.shape_model == "multigroup" and st.layout is not None:
        nmodel = CoreNeutronics(st.layout, st.neutronics, st.loading)

    energy: Optional[EnergySplit] = None
    Fr = st.radial_peaking if st.radial_peaking is not None else 1.0

    def inlet_state(f_up):
        if st.T_pump_exit_K is None:
            return op.Tb_in
        h0 = gas_state(st.T_pump_exit_K, op.p_in).h + f_up * st.power_W / mtot
        return float(T_from_enthalpy(h0, op.p_in))

    orif = {"dp": 0.0}
    orificed = st.orificing == "uniform_exit_T"

    def core_solve(mc, q_func, Tin):
        counter["n"] += 1
        return solve_channel(geom, replace(op, mdot_total=mc, Tb_in=Tin, dp_orifice=orif["dp"]),
                             n_points=st.n_points, power_shape=q_func)

    def update_orifice(ch, mc, q_func, Tin, Fr_now):
        """Peak channel (F_r x mean flow and power, no flow-control orifice) sets the
        core pressure drop; the mean channel's orifice makes up the difference."""
        if not orificed or Fr_now <= 1.0 + 1e-9:
            orif["dp"] = 0.0
            return 0.0
        counter["n"] += 1
        hot_ = solve_channel(geom, replace(op, mdot_total=mc * Fr_now, Tb_in=Tin, dp_orifice=0.0),
                             n_points=st.n_points, power_shape=lambda x: Fr_now * q_func(x))
        if not hot_.success:
            return 0.0
        new = max(orif["dp"] + (ch.p[-1] - hot_.p[-1]), 0.0)
        d = abs(new - orif["dp"]) / op.p_in
        orif["dp"] = new
        return d

    def chamber_of(ch):
        if st.chamber_mixing:
            m = sudden_expansion(ch.Tb[-1], ch.p[-1], ch.u[-1], ch.mdot_channel * n,
                                 A_flow, A_plenum)
            return m["T0"], m["p0"], m
        return ch.T0_exit, ch.p0_exit, None

    def dp_bypass(ms, Q_s, Tin):
        h_in = gas_state(Tin, op.p_in).h
        h_e = h_in + Q_s / ms
        try:
            T_e = T_from_enthalpy(h_e, op.p_in, T_hi=15000.0)
        except ValueError:
            T_e = 15000.0
        Tm = 0.5 * (Tin + T_e)
        rho_m = gas_state(Tm, op.p_in).rho
        A_s = bp.area_ratio * A_flow
        Db = bp.D_h_m or geom.Dh
        u = ms / (rho_m * A_s)
        Re = rho_m * u * Db / mu_H2(Tm)
        f = friction_factor(Re, Db, geom.roughness, op.f_mult)
        K = f * L / Db + bp.K_minor
        return K * ms ** 2 / (2.0 * rho_m * A_s ** 2), T_e

    def solve_flow(q_func, Q_s, Tin, guess=None):
        if bp is None:
            ch = core_solve(m_pool, q_func, Tin)
            if not ch.success:
                raise RuntimeError(f"Core channel failed: {ch.message}")
            return ch, m_pool, 0.0, Tin, 0.0

        def resid(mc):
            ch = core_solve(mc, q_func, Tin)
            if not ch.success:
                return 1.0e9
            dps, _ = dp_bypass(m_pool - mc, Q_s, Tin)
            try:
                return chamber_of(ch)[1] - (op.p_in - dps)
            except ValueError:
                return 1.0e9

        hi_all, lo_all = m_pool * (1.0 - 1e-6), m_pool * 0.30
        mc = None
        if guess:
            x0, x1 = guess, min(guess * 1.003, hi_all)
            f0, f1 = resid(x0), resid(x1)
            for _ in range(8):
                if abs(f1) < 2.0e3 or abs(x1 - x0) < m_pool * 1e-7:
                    mc = x1
                    break
                if f1 == f0 or abs(f1) >= 1.0e8:
                    break
                x2 = min(max(x1 - f1 * (x1 - x0) / (f1 - f0), lo_all), hi_all)
                x0, f0, x1, f1 = x1, f1, x2, resid(x2)
        if mc is None:
            f_lo, f_hi = resid(lo_all), resid(hi_all)
            if f_lo * f_hi > 0:
                raise RuntimeError("No hydraulic balance between core and bypass "
                                   "(check area ratio / flow / inlet pressure).")
            mc = brentq(resid, lo_all, hi_all, xtol=m_pool * 2e-5, rtol=1e-6)
        ch = core_solve(mc, q_func, Tin)
        dps, T_e = dp_bypass(m_pool - mc, Q_s, Tin)
        return ch, mc, m_pool - mc, T_e, dps

    history: List[float] = []
    converged = (nmodel is None)
    guess = None
    neut = None
    f_up, f_byp, f_mod_up, up_src, f_lost = _split(None, st, bool(st.streams))
    if nmodel is not None:
        f_up, f_byp, f_lost = 0.03, (0.01 if bp else 0.0), 0.0   # first-pass guess only
    for it in range(max(st.shape_maxit, 1)):
        P_down = st.power_W * (1.0 - f_up - f_lost)
        Q_s = st.power_W * f_byp if bp else 0.0
        P_core = P_down - Q_presc - Q_s
        if P_core <= 0:
            raise ValueError(f"no power left for the core (P_downstream {P_down/1e6:.1f} MW, "
                             f"stream heating {(Q_presc+Q_s)/1e6:.1f} MW)")
        q_avg = P_core / (n * L)
        Tin = inlet_state(f_up)
        q_func = _make_q(xs, s, q_avg, L)
        ch, mc, ms, T_se, dps = solve_flow(q_func, Q_s, Tin, guess)
        guess = mc if bp else None
        d_or = update_orifice(ch, mc, q_func, Tin, Fr)
        if nmodel is None:
            for _ in range(6):                          # fixed shape: converge the orifice alone
                if d_or < 1e-5:
                    break
                ch, mc, ms, T_se, dps = solve_flow(q_func, Q_s, Tin, guess)
                guess = mc if bp else None
                d_or = update_orifice(ch, mc, q_func, Tin, Fr)
            ch, mc, ms, T_se, dps = solve_flow(q_func, Q_s, Tin, guess)
        Tf_peak, dTc, r_o = fuel_peak_temperature(ch.Tw, ch.q_prime, geom.Dh, A_cell, fuel)
        Tf_mean = ch.Tw + 0.5 * dTc
        if nmodel is None:
            break
        xc = nmodel.xc
        neut = nmodel.solve(np.interp(xc, ch.x, Tf_mean), np.interp(xc, ch.x, ch.Tb),
                            np.interp(xc, ch.x, ch.rho))
        energy = neut.energy
        f_up_new, f_byp_new, f_mod_up, up_src, f_lost_new = _split(energy, st, bool(st.streams))
        s_new = _normalise_shape(xs, _interp_ext(xs, xc, neut.shape))
        err = float(np.max(np.abs(s_new - s))) + abs(f_up_new - f_up) * 10 + abs(f_byp_new - f_byp) * 10 \
            + abs(f_lost_new - f_lost) * 10 + d_or * 50
        history.append(err)
        f_up, f_byp, f_lost = f_up_new, f_byp_new, f_lost_new
        if st.radial_peaking is None:
            Fr = neut.radial_peaking * st.element_channel_peaking
        if err < st.shape_tol:
            converged = True
            # one more thermal solve with the converged shape/split for consistency
            P_down = st.power_W * (1.0 - f_up - f_lost)
            Q_s = st.power_W * f_byp if bp else 0.0
            P_core = P_down - Q_presc - Q_s
            q_avg = P_core / (n * L)
            Tin = inlet_state(f_up)
            s = s_new
            q_func = _make_q(xs, s, q_avg, L)
            ch, mc, ms, T_se, dps = solve_flow(q_func, Q_s, Tin, guess)
            Tf_peak, dTc, r_o = fuel_peak_temperature(ch.Tw, ch.q_prime, geom.Dh, A_cell, fuel)
            Tf_mean = ch.Tw + 0.5 * dTc
            break
        s = (1.0 - st.shape_relax) * s + st.shape_relax * s_new

    if st.want_kinetics and nmodel is not None:
        neut = nmodel.solve(np.interp(nmodel.xc, ch.x, Tf_mean), np.interp(nmodel.xc, ch.x, ch.Tb),
                            np.interp(nmodel.xc, ch.x, ch.rho), want_kinetics=True)
        energy = neut.energy

    # ---- hot channel ----
    hot, Tf_hot = None, None
    if Fr > 1.0 + 1e-9:
        Ff = st.hot_flow_factor if st.hot_flow_factor is not None else (Fr if orificed else 1.0)
        qf = _make_q(xs, s, q_avg, L)
        hot = solve_channel(geom, replace(op, mdot_total=mc * Ff, Tb_in=Tin), n_points=st.n_points,
                            power_shape=lambda x: Fr * qf(x))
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
        T_struct_exit=T_se, dp_struct_Pa=dps, area_ratio_used=bp.area_ratio if bp else 0.0,
        p_chamber=float(p_ch), p_core_stag=float(ch.p0_exit), h_chamber=h_mix,
        T_chamber=float(T_ch), T_core_exit=float(ch.T0_exit),
        T_exit_peak=float(hot.T0_exit if hot is not None else ch.T0_exit),
        h_in_total=h_in_tot, h_struct_exit=h_s, stream_table=stream_table, mix=mix,
        shape_x=xs, shape=s, shape_history=history, shape_converged=converged,
        shape_model=st.shape_model, neut=neut, Tf_peak=Tf_peak, Tf_mean=Tf_mean,
        dT_cond=dTc, r_o=r_o, hot=hot, Tf_peak_hot=Tf_hot, A_plenum=A_plenum,
        n_core_solves=counter["n"], upstream_fraction=float(f_up), upstream_source=up_src, lost_fraction=float(f_lost), dp_orifice_Pa=float(orif["dp"]),
        energy=energy, radial_peaking=float(Fr), Tb_in_used=float(Tin),
        Q_moderator_W=float(st.power_W * (energy.moderator if energy else 0.0)))
