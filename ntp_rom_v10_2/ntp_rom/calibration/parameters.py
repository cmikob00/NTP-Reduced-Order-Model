"""
Calibration parameters, priors and data screening  (v10.1)
=========================================================
Every parameter is a physical quantity or a correlation multiplier whose prior
width comes from the correlation's own scatter.  No parameter scales a
quantity that was inferred from the data (v9's bypass_scale is gone).

Hierarchy
---------
  GLOBAL (shared by all reactors; these are what transfer to a new design)
    ln_h_mult     Dittus-Boelter heat-transfer multiplier        N(0, 0.15)
    ln_f_mult     channel friction multiplier                    N(0, 0.20)
    ln_K_inlet    core-entrance / orifice loss coefficient       N(ln 1, 1.0)
    ln_mu_gamma   gamma energy-absorption coefficient multiplier N(0, 0.10)
  POPULATION (hyper-parameters of the per-reactor bypass)
    mu_ln_a       mean of ln(bypass flow-area ratio)             N(ln 0.05, 0.7)
    ln_sd_ln_a    log sd of ln(a) across reactors                N(ln 0.5, 0.5)
  DISCREPANCY (model-form error per observable, added to measurement error)
    ln_sd_T_exit, ln_sd_T_ch [K], ln_sd_Pc [MPa]
    z_rho_disc    v10.1: logit of the correlation of one reactor's discrepancies
                  between its operating points (same hardware, same model error)
  PER-REACTOR LATENT (shared by all operating points of a card)
    ln_a          bypass flow-area ratio (cards without tabulated streams)
    ln_P          power-measurement bias / card value            N(0, sigma_P/P)
  PER-OPERATING-POINT LATENT (marginalised analytically after linearisation)
    ln_p_in       core-inlet pressure: measured -> N(ln p, sigma/p); unreported ->
                  input-scaled prior (Pewee D-1) or fleet N(ln 5 MPa, 0.25)
    ln_T_in       core-inlet temperature: measured -> N(ln T, sigma/T); else sd 0.10
    ln_mdot       total flow / card value                       N(0, sigma_m/m)
  v10.1 data handling: several operating points per reactor (Pewee Table D-1,
  XE-Prime hold points, Phoebus-1B average/peak); censored values (Table C-1
  ">2400 K") enter as lower bounds; a chamber temperature that was computed from
  the exit temperature (NRX-A6, Fig. D-81) is not used as a second observation.
  PRIOR-ONLY (not observable in the historic data; propagated to new designs)
    ln_RI238, ln_sigf1_238, ln_sigs1, ln_k_fuel
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class Prior:
    name: str
    mean: float
    sd: float
    description: str
    role: str                      # global | hyper | noise | prior_only
    transform: str = "exp"         # physical value = exp(x) (all are log-parameters)

    def physical(self, x):
        if self.transform == "logistic":
            return float(1.0 / (1.0 + np.exp(-x)))
        if self.transform == "none":
            return float(x)
        return float(np.exp(x))


GLOBAL = [
    Prior("ln_h_mult", 0.0, 0.15, "heat-transfer correlation multiplier", "global"),
    Prior("ln_f_mult", 0.0, 0.20, "friction-factor multiplier", "global"),
    Prior("ln_K_inlet", 0.0, 1.0, "core-entrance/orifice loss coefficient K", "global"),
    Prior("ln_mu_gamma", 0.0, 0.10, "gamma energy-absorption coefficient multiplier", "global"),
]
HYPER = [
    Prior("mu_ln_a", float(np.log(0.05)), 0.7, "population mean of ln(bypass area ratio)", "hyper",
          transform="none"),
    Prior("ln_sd_ln_a", float(np.log(0.5)), 0.5, "population log-sd of ln(a)", "hyper"),
]
NOISE = [
    Prior("ln_sd_T_exit", float(np.log(50.0)), 0.7, "discrepancy sd, fuel-exit T [K]", "noise"),
    Prior("ln_sd_T_ch", float(np.log(50.0)), 0.7, "discrepancy sd, chamber T [K]", "noise"),
    Prior("ln_sd_Pc", float(np.log(0.20)), 0.7, "discrepancy sd, chamber p [MPa]", "noise"),
    Prior("z_rho_disc", 0.0, 1.0, "logit of within-reactor discrepancy correlation", "noise",
          transform="logistic"),
]
PRIOR_ONLY = [
    Prior("ln_RI238", 0.0, 0.10, "U-238 effective resonance integral", "prior_only"),
    Prior("ln_sigf1_238", 0.0, 0.15, "U-238 fast fission", "prior_only"),
    Prior("ln_sigs1", 0.0, 0.05, "fast elastic scattering", "prior_only"),
    Prior("ln_k_fuel", 0.0, 0.20, "fuel thermal conductivity", "prior_only"),
]
SAMPLED = GLOBAL + HYPER + NOISE                    # the low-dimensional posterior

P_IN_PRIOR = (float(np.log(5.0e6)), 0.25)            # [ASSUMED] fleet nominal, not from Pc
P_IN_SCALED_SD = 0.15                                # [ASSUMED] sd of the input-scaled p_in prior
T_IN_ASSUMED_SD = 0.10                               # [ASSUMED] sd of ln T_in when not measured
SHARED_LATENTS = ("ln_a", "ln_a_regen", "ln_P")      # per reactor, shared by its operating points
A_REGEN_PRIOR = (float(np.log(0.005)), 1.0)          # [ASSUMED] periphery leakage only (regenerative cores)
DEFAULT_SIGMA = {"T_exit_K": 40.0, "T_chamber_K": 40.0, "P_chamber_MPa": 0.10}   # [ASSUMED] if card silent

# Card roles (Finseth set).  Screens are data-only (no ROM involved):
#  * energy closure: mdot (h(T_chamber) - h(T_in)) / P must lie in [0.85, 1.00 + 2 sd]
#    (1.0 = all reactor power in the chamber gas; sd = combined power/flow measurement
#    error of the point; v10.1, real-fluid para-H2 inlet enthalpy)
#  * duplicated temperatures: T_exit == T_chamber -> only T_chamber is used
CALIBRATION_CARDS = ["pewee-1", "nrx-a6", "nrx-a5", "nrx-a3", "nrx-a2", "phoebus-1a",
                     "phoebus-2a", "xe-prime", "kiwi-b4e", "kiwi-b4d", "nrx-est", "phoebus-1b"]
HOLD_OUT = ["rd-0410", "nf-1"]
CLOSURE_RANGE = (0.85, 1.00)


@dataclass
class Observation:
    """One operating point of one card (v10.1: a card can contribute several)."""
    card_id: str
    op_index: int
    names: List[str]               # observable keys present
    y: np.ndarray                  # observed values (K, K, MPa)
    sd_meas: np.ndarray
    latent: List[str]              # latent names (shared ones: SHARED_LATENTS)
    latent_prior_mean: Dict[str, float] = field(default_factory=dict)
    latent_prior_sd: Dict[str, float] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)
    closure: float = float("nan")
    included: bool = True
    censor: np.ndarray = None      # 1 -> lower bound (true value > y), 0 -> point value
    op_name: str = ""

    @property
    def key(self) -> str:
        return f"{self.card_id}@{self.op_index}"

    def __post_init__(self):
        if self.censor is None:
            self.censor = np.zeros(len(self.y), int)


def _u(x):
    return None if (x is None or getattr(x, "value", None) is None) else x


def build_observations(card_ids=None, verbose=True) -> List[Observation]:
    from ..test_cards import load_by_name
    from ..design_spec import calibration_ops, design_spec_from_card
    from ..gasprops import gas_state
    obs = []
    for cid in (card_ids or CALIBRATION_CARDS):
        card = load_by_name(cid)
        for oi in calibration_ops(card):
            obs.append(_observation(card, cid, oi, design_spec_from_card(card, oi), gas_state, verbose))
    return obs


def _observation(card, cid, oi, spec, gas_state, verbose):
    op = card.operating_points[oi]
    ex = op.extras or {}
    names, y, sd, cen, notes = [], [], [], [], []
    Te, Tc, Pc = _u(op.T_exit_gas_K), _u(op.T_chamber_K), _u(op.chamber_pressure_Pa)
    dup = Te is not None and Tc is not None and abs(Te.value - Tc.value) < 1.0
    te_cens = Te is not None and getattr(Te, "censored", None) == "lower"
    if Te is not None and not dup:
        names.append("T_exit_K"); y.append(Te.value)
        sd.append(Te.sigma or DEFAULT_SIGMA["T_exit_K"]); cen.append(1 if te_cens else 0)
        if te_cens:
            notes.append(f"T_exit censored: > {Te.value:.0f} K")
    if dup:
        notes.append("T_exit == T_chamber on the card: only T_chamber used")
    use_tc = Tc is not None and not (ex.get("T_chamber_derived") and Te is not None and not te_cens)
    if Tc is not None and not use_tc:
        notes.append("T_chamber computed from T_exit in the test data (not independent): not used")
    if use_tc:
        names.append("T_chamber_K"); y.append(Tc.value)
        sd.append(Tc.sigma or DEFAULT_SIGMA["T_chamber_K"]); cen.append(0)
    if Pc is not None:
        names.append("P_chamber_MPa"); y.append(Pc.value / 1e6)
        sd.append((Pc.sigma or DEFAULT_SIGMA["P_chamber_MPa"] * 1e6) / 1e6); cen.append(0)
    latent, mu, sdl = [], {}, {}
    if spec.bypass_area_ratio:
        from ..fleet_defaults import defaults_for
        if defaults_for(cid)["values"].get("bypass_population") == "regenerative":
            latent.append("ln_a_regen")
            mu["ln_a_regen"], sdl["ln_a_regen"] = A_REGEN_PRIOR
        else:
            latent.append("ln_a")                  # prior from the hyper-parameters
    P = op.power_MW
    latent.append("ln_P"); mu["ln_P"] = 0.0
    sdl["ln_P"] = (P.sigma / P.value) if P.sigma else 0.03
    pin = _u(op.core_inlet_pressure_Pa)
    latent.append("ln_p_in")
    if pin is not None and pin.source in ("reported", "derived", "digitized") and pin.sigma:
        mu["ln_p_in"], sdl["ln_p_in"] = float(np.log(pin.value)), max(pin.sigma / pin.value, 0.005)
    elif "p_in_prior_Pa" in ex:
        mu["ln_p_in"], sdl["ln_p_in"] = float(np.log(ex["p_in_prior_Pa"])), P_IN_SCALED_SD
    elif pin is not None:
        mu["ln_p_in"], sdl["ln_p_in"] = float(np.log(pin.value)), 0.10
    else:
        mu["ln_p_in"], sdl["ln_p_in"] = P_IN_PRIOR
    tin = _u(op.T_core_inlet_K)
    latent.append("ln_T_in")
    mu["ln_T_in"] = float(np.log(spec.T_in_K))
    if tin is not None and tin.source in ("reported", "derived", "digitized") and tin.sigma:
        sdl["ln_T_in"] = max(tin.sigma / tin.value, 0.005)
    else:
        sdl["ln_T_in"] = T_IN_ASSUMED_SD
    m = op.mdot_kg_s
    latent.append("ln_mdot"); mu["ln_mdot"] = 0.0
    sdl["ln_mdot"] = (m.sigma / m.value) if (m is not None and m.sigma) else 0.02
    # data-only energy-closure screen
    clo = float("nan")
    if Tc is not None and m is not None:
        pc = Pc.value if Pc else 4e6
        clo = m.value * (gas_state(Tc.value, pc).h - gas_state(spec.T_in_K, spec.p_in_Pa).h) \
            / (P.value * 1e6)
    # v10.1: the upper limit allows for the stated power/flow measurement errors
    # (2 sd); v10 used a hard 1.00, which rejected time-consistent points measured
    # with a neutron instrument (NRX/EST, 5 % sd) once the real-fluid inlet enthalpy is used
    rel = float(np.hypot(sdl["ln_P"], sdl["ln_mdot"]))
    hi = CLOSURE_RANGE[1] + 2.0 * rel
    inc = not (np.isfinite(clo) and not (CLOSURE_RANGE[0] <= clo <= hi))
    if not inc:
        notes.append(f"EXCLUDED: energy closure {clo:.3f} outside [{CLOSURE_RANGE[0]}, {hi:.3f}] "
                     "(card power/flow/temperature mutually inconsistent)")
    o = Observation(cid, oi, names, np.array(y, float), np.array(sd, float), latent,
                    mu, sdl, notes, clo, inc, np.array(cen, int), op.name)
    if verbose:
        print(f"[cal] {o.key:13s} {op.name[:34]:34s} obs={names} closure={clo:.3f} "
              f"{'INCLUDED' if inc else 'EXCLUDED'} {'; '.join(notes)}")
    return o


def log_prior(phi: np.ndarray, specs=SAMPLED) -> float:
    return float(sum(-0.5 * ((x - p.mean) / p.sd) ** 2 for x, p in zip(phi, specs)))


def unpack(phi: np.ndarray, specs=SAMPLED) -> Dict[str, float]:
    return {p.name: float(x) for x, p in zip(phi, specs)}


def phi0(specs=SAMPLED) -> np.ndarray:
    return np.array([p.mean for p in specs])
