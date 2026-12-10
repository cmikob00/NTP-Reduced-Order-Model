"""
Bayesian-calibration interface for the NTP ROM  (new in v6)
===========================================================
Thin, fast layer that turns the ROM into the function eta(x, theta) of the white
paper's  Y = eta(x, theta) + delta(x) + eps:

    ROMCase       one (card, operating point) = one experiment x, with a relevance
                  weight w (tempers the likelihood: "tests more similar to the
                  target design space exert stronger influence").
    Calibrator    parameter vector theta -> ROM observables -> log-posterior.
    local_sensitivities()   normalised finite-difference Jacobian (identifiability).
    adaptive_metropolis()   Haario-style adaptive random-walk MCMC (numpy only).

Evaluation is LEAN: core solve (coupled.solve_core) + chamber state + the Finseth
Isp convention.  No nozzle / bleed / mass / diagnostics -> tens of ms per case.

Observables (model value vs card value, units as in the card):
    T_exit_K        fuel-exit gas total T         card.T_exit_gas_K
    T_chamber_K     mixed chamber total T         card.T_chamber_K
    T_exit_peak_K   hot-channel exit gas total T  card.T_exit_peak_K
    p_chamber_Pa    chamber total pressure        card.chamber_pressure_Pa
    Isp_s           17.17 sqrt(T_fuel_exit)       card.Isp_s
    T_fuel_max_K    peak solid fuel T             card.T_fuel_max_K
Only observables that exist on the card enter the likelihood.

Flow partition (v6.1): the fuel-exit temperature, hence Finseth's Isp, depends on the
fraction of flow that bypasses the fuel (tie rods, support, periphery).  Where a card
does not list those streams, calibrate bypass_area_ratio (hydraulic stream, flow from
pressure balance with the core) -- T_chamber pins upstream_heating_fraction, T_exit pins
the bypass flow.  bypass_heat_fraction is degenerate with the flow (only the ratio
(1-eps)/(1-phi) enters T_exit): fix it, calibrate the area ratio.

Discrepancy: this module uses the simplest regularised form -- an independent,
per-observable Gaussian inflation delta_k ~ HalfNormal(scale) shared by all cases
(a zero-mean GP in x needs several experiments per observable).  Identifiability
must be checked (local_sensitivities) BEFORE sampling: observables that follow from
energy conservation (T_exit, T_chamber) do not constrain heat-transfer parameters.
"""
from __future__ import annotations
import dataclasses
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .driver import card_to_engine_inputs
from .coupled import solve_core, StructuralPath
from .fuel import FuelCellParams, cell_area_per_channel
from .historic import isp_equiv_ideal
from .test_cards import TestCard

OBS_FIELDS = {
    "T_exit_K": "T_exit_gas_K", "T_chamber_K": "T_chamber_K",
    "T_exit_peak_K": "T_exit_peak_K", "p_chamber_Pa": "chamber_pressure_Pa",
    "Isp_s": "Isp_s", "T_fuel_max_K": "T_fuel_max_K",
}
# default relative 1-sigma observation error when the card gives none
DEFAULT_REL_SIGMA = {"T_exit_K": 0.01, "T_chamber_K": 0.01, "T_exit_peak_K": 0.015,
                     "p_chamber_Pa": 0.03, "Isp_s": 0.01, "T_fuel_max_K": 0.03}


@dataclass
class Param:
    name: str
    lo: float
    hi: float
    prior: str = "uniform"          # 'uniform' | 'loguniform'
    nominal: Optional[float] = None

    def x0(self) -> float:
        if self.nominal is not None:
            return self.nominal
        return float(np.sqrt(self.lo * self.hi)) if self.prior == "loguniform" else 0.5 * (self.lo + self.hi)


# parameter name -> where it lives
_OP = {"h_mult", "f_mult", "K_inlet", "ht_exponent"}
_SETUP = {"upstream_heating_fraction", "radial_peaking", "hot_flow_factor"}
_FUEL = {"k_fuel", "k_exponent"}
_NEUT = {"alpha_T", "b_rho", "k_inf_ref", "M2_m2", "delta_inlet_m", "delta_outlet_m"}
_GEOM = {"roughness"}
# fuel-bypass (structural) stream: flow set by pressure balance with the core
_BYPASS = {"bypass_area_ratio": "area_ratio", "bypass_loss_coeff": "loss_coeff",
           "bypass_heat_fraction": "heat_fraction"}

DEFAULT_PARAMS = [
    Param("h_mult", 0.6, 1.6, "loguniform", 1.0),
    Param("f_mult", 0.6, 2.0, "loguniform", 1.0),
    Param("upstream_heating_fraction", 0.0, 0.12, "uniform", 0.04),
]


@dataclass
class ROMCase:
    card: TestCard
    op_index: int = 0
    weight: float = 1.0
    obs: Optional[Sequence[str]] = None          # subset of OBS_FIELDS; None -> all on the card
    base_kwargs: Dict = field(default_factory=dict)   # forwarded to card_to_engine_inputs

    def __post_init__(self):
        opc = self.card.operating_points[self.op_index]
        names = self.obs or list(OBS_FIELDS)
        self.y, self.sigma, self.names = [], [], []
        for n in names:
            u = getattr(opc, OBS_FIELDS[n], None)
            if u is None or u.value is None:
                continue
            s = u.sigma if u.sigma else DEFAULT_REL_SIGMA[n] * abs(u.value)
            self.names.append(n); self.y.append(u.value); self.sigma.append(s)
        self.y, self.sigma = np.array(self.y), np.array(self.sigma)

    def evaluate(self, theta: Dict[str, float], fuel: Optional[FuelCellParams] = None) -> Dict[str, float]:
        geom, op, setup = card_to_engine_inputs(self.card, self.op_index, **self.base_kwargs)
        fuel = fuel or FuelCellParams()
        nz, byp = {}, {}
        for k, v in theta.items():
            if k in _OP:
                op = dataclasses.replace(op, **{k: v})
            elif k in _SETUP:
                setup = dataclasses.replace(setup, **{k: v})
            elif k in _FUEL:
                fuel = dataclasses.replace(fuel, **{k: v})
            elif k in _NEUT:
                nz[k] = v
            elif k in _BYPASS:
                byp[_BYPASS[k]] = v
            elif k in _GEOM:
                geom = dataclasses.replace(geom, **{k: v})
            elif not k.startswith("delta_obs_"):
                raise KeyError(f"unknown ROM parameter '{k}'")
        if byp:
            sp = setup.structural or StructuralPath()
            setup = dataclasses.replace(setup, structural=dataclasses.replace(sp, **byp))
        if nz:
            setup = dataclasses.replace(setup, neutronics=dataclasses.replace(setup.neutronics, **nz))
        A_cell, _ = cell_area_per_channel(
            geom.n_channels, self.card.geometry.n_channels_per_element,
            self.card.geometry.element_flat_to_flat_m, self.card.geometry.core_diameter_m, fuel)
        sol = solve_core(geom, op, setup, fuel, A_cell)
        Tf = sol.Tf_peak_hot if sol.Tf_peak_hot is not None else sol.Tf_peak
        return {"T_exit_K": sol.T_core_exit, "T_chamber_K": sol.T_chamber,
                "T_exit_peak_K": sol.T_exit_peak, "p_chamber_Pa": sol.p_chamber,
                "Isp_s": isp_equiv_ideal(sol.T_core_exit), "T_fuel_max_K": float(np.max(Tf))}


class Calibrator:
    def __init__(self, cases: Sequence[ROMCase], params: Sequence[Param] = DEFAULT_PARAMS,
                 discrepancy_scale: Optional[Dict[str, float]] = None,
                 fuel: Optional[FuelCellParams] = None):
        self.cases, self.params, self.fuel = list(cases), list(params), fuel
        # one discrepancy sd per observable name (HalfNormal prior scale); None -> no discrepancy
        self.disc = dict(discrepancy_scale or {})
        self.disc_names = sorted(self.disc)
        self.n_fail = 0

    # ---- parameter vector <-> dict (theta in NATURAL units; discrepancy sds appended) ----
    @property
    def names(self) -> List[str]:
        return [p.name for p in self.params] + [f"delta_obs_{n}" for n in self.disc_names]

    def x0(self) -> np.ndarray:
        return np.array([p.x0() for p in self.params] + [0.5 * self.disc[n] for n in self.disc_names])

    def to_dict(self, x) -> Dict[str, float]:
        return dict(zip(self.names, map(float, x)))

    def log_prior(self, x) -> float:
        lp = 0.0
        for v, p in zip(x[:len(self.params)], self.params):
            if not (p.lo <= v <= p.hi):
                return -np.inf
            lp += -np.log(v) if p.prior == "loguniform" else 0.0     # density in natural units
        for v, n in zip(x[len(self.params):], self.disc_names):
            if v < 0.0:
                return -np.inf
            lp += -0.5 * (v / self.disc[n]) ** 2                      # HalfNormal
        return lp

    def predict(self, x) -> List[Dict[str, float]]:
        th = self.to_dict(x)
        return [c.evaluate(th, self.fuel) for c in self.cases]

    def log_likelihood(self, x) -> float:
        th = self.to_dict(x)
        ll = 0.0
        for c in self.cases:
            try:
                m = c.evaluate(th, self.fuel)
            except (RuntimeError, ValueError):          # choked / non-physical corner of theta-space
                self.n_fail += 1
                return -np.inf
            mv = np.array([m[n] for n in c.names])
            d = np.array([th.get(f"delta_obs_{n}", 0.0) for n in c.names])
            var = c.sigma ** 2 + d ** 2
            ll += c.weight * float(np.sum(-0.5 * (c.y - mv) ** 2 / var - 0.5 * np.log(2 * np.pi * var)))
        return ll

    def log_posterior(self, x) -> float:
        lp = self.log_prior(x)
        return lp + self.log_likelihood(x) if np.isfinite(lp) else -np.inf


def local_sensitivities(cal: Calibrator, x: Optional[np.ndarray] = None, rel_step: float = 0.05):
    """
    Normalised Jacobian  S[i, j] = (d y_i / y_i) / (d theta_j / theta_j)  by central
    differences, rows = (case, observable), columns = parameters.  Also returns the
    Fisher-information eigenvalues in sigma-units, a quick identifiability read:
    near-zero eigen-directions of  J^T diag(1/sigma^2) J  are not constrained by the data.
    """
    x = cal.x0() if x is None else np.asarray(x, float)
    npar = len(cal.params)
    rows = [(ci, n) for ci, c in enumerate(cal.cases) for n in c.names]
    J = np.zeros((len(rows), npar))
    sig = np.array([c.sigma[c.names.index(n)] for c, n in ((cal.cases[ci], n) for ci, n in rows)])
    base = cal.predict(x)
    y0 = np.array([base[ci][n] for ci, n in rows])
    for j in range(npar):
        h = rel_step * (abs(x[j]) if x[j] != 0 else 1.0)
        xp, xm = x.copy(), x.copy()
        xp[j] = min(x[j] + h, cal.params[j].hi); xm[j] = max(x[j] - h, cal.params[j].lo)
        yp = cal.predict(xp); ym = cal.predict(xm)
        J[:, j] = [(yp[ci][n] - ym[ci][n]) / (xp[j] - xm[j]) for ci, n in rows]
    S = J * x[:npar][None, :] / y0[:, None]
    F = (J / sig[:, None]).T @ (J / sig[:, None])
    return rows, S, np.linalg.eigvalsh(F)[::-1], J


def adaptive_metropolis(logpost, x0, n_iter=4000, cov0=None, adapt_start=400, seed=0,
                        target_accept=0.25):
    """Haario-style adaptive Metropolis. Returns (chain [n, d], logp [n], acceptance rate)."""
    rng = np.random.default_rng(seed)
    x = np.asarray(x0, float); d = len(x)
    lp = logpost(x)
    if not np.isfinite(lp):
        raise ValueError("initial point has zero posterior density")
    C = np.diag((0.05 * np.maximum(np.abs(x), 1e-3)) ** 2) if cov0 is None else np.asarray(cov0, float)
    sd = 2.38 ** 2 / d
    chain = np.empty((n_iter, d)); lps = np.empty(n_iter); acc = 0
    mean, cov = x.copy(), C.copy()
    L = np.linalg.cholesky(C)
    for i in range(n_iter):
        xp = x + np.sqrt(sd) * L @ rng.standard_normal(d)
        lpp = logpost(xp)
        if np.log(rng.uniform()) < lpp - lp:
            x, lp = xp, lpp; acc += 1
        chain[i], lps[i] = x, lp
        # recursive mean/covariance update
        k = i + 1
        dm = x - mean; mean = mean + dm / (k + 1)
        cov = cov + (np.outer(dm, x - mean) - cov) / (k + 1)
        if i >= adapt_start and i % 50 == 0:
            try:
                L = np.linalg.cholesky(cov + 1e-10 * np.eye(d) * np.trace(cov) / d)
            except np.linalg.LinAlgError:
                pass
    return chain, lps, acc / n_iter
