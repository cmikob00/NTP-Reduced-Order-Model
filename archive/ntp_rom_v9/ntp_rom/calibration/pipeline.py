"""
Bayesian calibration pipeline for the NTP ROM.

Goal
----
Map input uncertainty → output uncertainty and attribute which inputs
drive which outputs (HALEU design trade-space insight).

Steps
-----
1. Define priors on physics knobs + residual discrepancy scales.
2. Likelihood on Finseth observables (T_exit, T_chamber, p_c only).
3. MCMC (emcee) → posterior samples.
4. Posterior predictive on historic cards and optional HALEU DesignSpec.
5. Rank-correlation / elementary sensitivity of outputs to inputs.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
import json
import time
import numpy as np

from .parameters import (
    ParameterSpec, default_parameter_vector, raw_to_physical,
    physical_to_raw_guess, log_prior,
)
from .forward import (
    build_observation_set, predict_all, predict_card, CardObservation,
    PRIMARY_CARD_IDS,
)
from .likelihood import log_posterior, log_likelihood
from ..design_spec import DesignSpec, example_haleu_spec


@dataclass
class CalibrationConfig:
    n_walkers: int = 24
    n_burn: int = 80
    n_steps: int = 200
    thin: int = 2
    seed: int = 42
    include_secondary_cards: bool = True
    out_dir: str = "calibration_results"
    # Optional: start near a physical guess
    start_physical: Optional[Dict[str, float]] = None


@dataclass
class CalibrationResult:
    specs: List[ParameterSpec]
    samples_raw: np.ndarray          # (n_samples, n_dim)
    samples_phys: List[Dict[str, float]]
    log_prob: np.ndarray
    observations: List[CardObservation]
    config: CalibrationConfig
    summary: Dict[str, Any] = field(default_factory=dict)
    predictive_historic: List[Dict] = field(default_factory=list)
    predictive_haleu: List[Dict] = field(default_factory=list)
    sensitivity: Dict[str, Any] = field(default_factory=dict)

    def save(self, out_dir: Optional[str] = None) -> Path:
        out = Path(out_dir or self.config.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "posterior_samples.npz",
            samples_raw=self.samples_raw,
            log_prob=self.log_prob,
            names=np.array([s.name for s in self.specs]),
        )
        # Physical sample table
        keys = list(self.samples_phys[0].keys()) if self.samples_phys else []
        if keys:
            arr = np.array([[s[k] for k in keys] for s in self.samples_phys])
            header = ",".join(keys)
            np.savetxt(out / "posterior_physical.csv", arr, delimiter=",",
                       header=header, comments="")
        meta = {
            "summary": self.summary,
            "sensitivity": self.sensitivity,
            "config": {
                "n_walkers": self.config.n_walkers,
                "n_burn": self.config.n_burn,
                "n_steps": self.config.n_steps,
                "thin": self.config.thin,
                "seed": self.config.seed,
            },
            "parameter_specs": [
                {"name": s.name, "description": s.description, "role": s.role,
                 "physical_low": s.physical_low, "physical_high": s.physical_high}
                for s in self.specs
            ],
            "cards": [o.card_id for o in self.observations],
        }
        with open(out / "calibration_summary.json", "w") as fh:
            json.dump(meta, fh, indent=2, default=str)
        if self.predictive_historic:
            with open(out / "predictive_historic.json", "w") as fh:
                json.dump(self.predictive_historic, fh, indent=2, default=str)
        if self.predictive_haleu:
            with open(out / "predictive_haleu.json", "w") as fh:
                json.dump(self.predictive_haleu, fh, indent=2, default=str)
        # Diagnostic figures
        try:
            from .plots import make_all_calibration_plots
            make_all_calibration_plots(self, out)
        except Exception as e:
            print(f"[cal] plot generation skipped: {e}")
        return out


def _run_mcmc(
    specs: List[ParameterSpec],
    observations: List[CardObservation],
    config: CalibrationConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    import emcee

    n_dim = len(specs)
    rng = np.random.default_rng(config.seed)

    def lnprob(theta):
        return log_posterior(theta, specs, observations)

    # Initial walker positions near prior mean (or physical guess)
    if config.start_physical:
        center = physical_to_raw_guess(config.start_physical, specs)
    else:
        center = np.array([s.prior_mean for s in specs])
    scale = np.array([0.15 * s.prior_std for s in specs])
    p0 = center + scale * rng.standard_normal((config.n_walkers, n_dim))

    sampler = emcee.EnsembleSampler(config.n_walkers, n_dim, lnprob)
    print(f"[cal] MCMC: {config.n_walkers} walkers, burn={config.n_burn}, "
          f"steps={config.n_steps}, dim={n_dim}, cards={len(observations)}")
    t0 = time.time()
    sampler.run_mcmc(p0, config.n_burn + config.n_steps, progress=True)
    elapsed = time.time() - t0
    print(f"[cal] MCMC done in {elapsed/60:.1f} min")

    chain = sampler.get_chain(discard=config.n_burn, thin=config.thin, flat=True)
    logp = sampler.get_log_prob(discard=config.n_burn, thin=config.thin, flat=True)
    return chain, logp


def _posterior_summary(samples_phys: List[Dict[str, float]], specs: List[ParameterSpec]) -> Dict:
    keys = [s.name for s in specs] + ["h_mult", "f_mult", "sigma_T_exit", "sigma_T_ch", "sigma_P_MPa"]
    keys = list(dict.fromkeys(keys))  # unique, preserve order
    summary = {}
    for k in keys:
        vals = np.array([s[k] for s in samples_phys if k in s and np.isfinite(s[k])])
        if len(vals) == 0:
            continue
        summary[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "p05": float(np.percentile(vals, 5)),
            "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)),
        }
    return summary


def _rank_sensitivity(
    samples_phys: List[Dict[str, float]],
    output_records: List[Dict[str, float]],
    input_names: List[str],
    output_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    Spearman rank correlation between posterior inputs and forward outputs.
    Simple, robust attribution of which inputs move which outputs.
    """
    from scipy.stats import spearmanr
    sens = {o: {} for o in output_names}
    n = min(len(samples_phys), len(output_records))
    if n < 10:
        return sens
    for o in output_names:
        y = np.array([output_records[i].get(o, np.nan) for i in range(n)], float)
        for xname in input_names:
            x = np.array([samples_phys[i].get(xname, np.nan) for i in range(n)], float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 10:
                sens[o][xname] = float("nan")
                continue
            rho, _ = spearmanr(x[m], y[m])
            sens[o][xname] = float(rho)
    return sens


def posterior_predictive_historic(
    samples_phys: List[Dict[str, float]],
    observations: List[CardObservation],
    n_draw: int = 40,
    seed: int = 0,
) -> List[Dict]:
    """Draw posterior parameters and re-predict each historic card."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples_phys), size=min(n_draw, len(samples_phys)), replace=False)
    records = []
    for i in idx:
        phys = samples_phys[i]
        preds = predict_all(observations, phys)
        for pr in preds:
            pr = dict(pr)
            pr["draw"] = int(i)
            records.append(pr)
    return records


def posterior_predictive_design(
    samples_phys: List[Dict[str, float]],
    design: DesignSpec,
    n_draw: int = 40,
    seed: int = 1,
) -> List[Dict]:
    """
    Propagate posterior physics knobs onto a HALEU (or other) design point.
    Geometry / enrichment stay fixed on the design; calibrated h_mult, f_mult,
    upstream_heating, K_inlet, bypass_scale are applied.
    """
    from ..driver import spec_to_engine_inputs, run_engine, EngineResult
    from ..fuel import FuelCellParams
    from ..coupled import ParallelStream
    import dataclasses

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(samples_phys), size=min(n_draw, len(samples_phys)), replace=False)
    records = []
    fuel = FuelCellParams(k_fuel=design.k_fuel_W_mK, k_exponent=design.k_fuel_exp)

    for i in idx:
        phys = samples_phys[i]
        spec = dataclasses.replace(
            design,
            upstream_heating_fraction=phys["upstream_heating"],
            h_mult=phys["h_mult"],
            f_mult=phys["f_mult"],
            K_inlet=phys["K_inlet"],
            allow_auto_bypass=False,
        )
        try:
            geom, op, setup = spec_to_engine_inputs(
                spec, mode="prediction",
                h_mult=phys["h_mult"], f_mult=phys["f_mult"],
                k_inlet=phys["K_inlet"],
                upstream_heating_fraction=phys["upstream_heating"],
            )
            # Optional design streams scaled by bypass_scale if present
            bs = phys.get("bypass_scale", 1.0)
            if setup.streams and abs(bs - 1.0) > 1e-6:
                new_s = [dataclasses.replace(s, mdot=s.mdot * bs) for s in setup.streams]
                setup = dataclasses.replace(setup, streams=new_s)
            res = run_engine(geom, op, setup, fuel=fuel, tag=spec.name, card=None)
            records.append({
                "draw": int(i),
                "T_exit_K": res.T_fuel_exit_K,
                "T_chamber_K": res.T_chamber_K,
                "P_chamber_MPa": res.P_chamber_Pa / 1e6,
                "Isp_delivered_s": res.Isp_delivered_s,
                "Isp_finseth_s": res.Isp_equiv_s,
                "thrust_kN": res.thrust_kN,
                "upstream_heating": phys["upstream_heating"],
                "h_mult": phys["h_mult"],
                "f_mult": phys["f_mult"],
                "K_inlet": phys["K_inlet"],
                "bypass_scale": phys.get("bypass_scale", 1.0),
            })
        except Exception as e:
            records.append({"draw": int(i), "error": str(e)})
    return records



def run_map_laplace(
    config: Optional[CalibrationConfig] = None,
    include_secondary: bool = False,
) -> CalibrationResult:
    """
    Fast approximate calibration: maximize posterior (MAP), then Laplace
    (Gaussian) approximation from a finite-difference Hessian.

    Good for pipeline checks and first design insight; use full MCMC for
    publication-quality posteriors.
    """
    from scipy.optimize import minimize

    config = config or CalibrationConfig()
    config.include_secondary_cards = include_secondary
    specs = default_parameter_vector()
    observations = build_observation_set(include_secondary=include_secondary)
    print(f"[cal] MAP+Laplace on cards: {[o.card_id for o in observations]}")

    def nlp(theta):
        v = log_posterior(theta, specs, observations)
        return -v if np.isfinite(v) else 1e12

    x0 = np.array([s.prior_mean for s in specs])
    print("[cal] Optimizing MAP...")
    res = minimize(nlp, x0, method="Nelder-Mead",
                   options={"maxiter": 80, "xatol": 1e-2, "fatol": 0.5})
    theta_map = res.x
    print(f"[cal] MAP success={res.success}  nll={res.fun:.2f}")
    phys_map = raw_to_physical(theta_map, specs)
    for k in ("upstream_heating", "h_mult", "f_mult", "K_inlet", "bypass_scale",
              "sigma_T_exit", "sigma_T_ch", "sigma_P_MPa"):
        print(f"  MAP {k:18s} = {phys_map[k]:.4g}")

    # Finite-difference Hessian of -log posterior near MAP
    print("[cal] Finite-difference Hessian...")
    n = len(theta_map)
    eps = 0.05 * np.ones(n)
    H = np.zeros((n, n))
    f0 = nlp(theta_map)
    for i in range(n):
        ei = np.zeros(n); ei[i] = eps[i]
        fpp = nlp(theta_map + ei)
        fmm = nlp(theta_map - ei)
        H[i, i] = (fpp - 2 * f0 + fmm) / (eps[i] ** 2)
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = eps[j]
            fpp = nlp(theta_map + ei + ej)
            fpm = nlp(theta_map + ei - ej)
            fmp = nlp(theta_map - ei + ej)
            fmm = nlp(theta_map - ei - ej)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * eps[i] * eps[j])

    # Covariance = inv(H); stabilize
    H = 0.5 * (H + H.T)
    try:
        # Ensure PD
        w, V = np.linalg.eigh(H)
        w = np.clip(w, 1e-3, None)
        cov = V @ np.diag(1.0 / w) @ V.T
    except Exception:
        cov = np.diag(np.maximum(1.0 / np.diag(H), 1e-3))

    rng = np.random.default_rng(config.seed)
    n_draw = 80
    chain = rng.multivariate_normal(theta_map, cov, size=n_draw)
    logp = np.array([-nlp(t) for t in chain])
    samples_phys = [raw_to_physical(chain[i], specs) for i in range(n_draw)]
    summary = _posterior_summary(samples_phys, specs)

    pred_hist = posterior_predictive_historic(samples_phys, observations, n_draw=20)
    haleu = example_haleu_spec()
    pred_haleu = posterior_predictive_design(samples_phys, haleu, n_draw=20)
    input_names = ["upstream_heating", "h_mult", "f_mult", "K_inlet", "bypass_scale"]
    output_names = ["T_exit_K", "Isp_delivered_s", "thrust_kN", "P_chamber_MPa"]
    ok = [r for r in pred_haleu if "error" not in r]
    phys_a, out_a = [], []
    for r in ok:
        if r["draw"] < len(samples_phys):
            phys_a.append(samples_phys[r["draw"]])
            out_a.append(r)
    sensitivity = _rank_sensitivity(phys_a, out_a, input_names, output_names)

    result = CalibrationResult(
        specs=specs, samples_raw=chain, samples_phys=samples_phys, log_prob=logp,
        observations=observations, config=config, summary=summary,
        predictive_historic=pred_hist, predictive_haleu=pred_haleu,
        sensitivity=sensitivity,
    )
    result.summary["method"] = "MAP_Laplace"
    result.summary["map_physical"] = {k: float(phys_map[k]) for k in phys_map}
    out = result.save()
    print(f"[cal] MAP+Laplace results → {out}/")
    print("[cal] Spearman sensitivity (HALEU):")
    for o, row in sensitivity.items():
        parts = [f"{k}={v:+.2f}" for k, v in row.items() if np.isfinite(v)]
        print(f"  {o}: " + ", ".join(parts))
    return result


def run_calibration(config: Optional[CalibrationConfig] = None) -> CalibrationResult:
    """
    Full pipeline: MCMC → summary → historic predictive → HALEU predictive → sensitivity.
    """
    config = config or CalibrationConfig()
    specs = default_parameter_vector()
    observations = build_observation_set(include_secondary=config.include_secondary_cards)
    print(f"[cal] Observation cards: {[o.card_id for o in observations]}")

    chain, logp = _run_mcmc(specs, observations, config)
    samples_phys = [raw_to_physical(chain[i], specs) for i in range(len(chain))]
    summary = _posterior_summary(samples_phys, specs)
    print("[cal] Posterior medians:")
    for k, v in summary.items():
        if k.startswith("log_") and k not in ("log_h_mult", "log_f_mult"):
            continue
        print(f"  {k:20s}  median={v['p50']:.4g}  90% CI [{v['p05']:.4g}, {v['p95']:.4g}]")

    # Historic posterior predictive (subset of draws)
    print("[cal] Posterior predictive on historic cards...")
    pred_hist = posterior_predictive_historic(samples_phys, observations, n_draw=30)

    # HALEU design propagation
    print("[cal] Posterior predictive on example HALEU design...")
    haleu = example_haleu_spec()
    pred_haleu = posterior_predictive_design(samples_phys, haleu, n_draw=30)

    # Sensitivity: correlate calibrated inputs with HALEU outputs
    input_names = ["upstream_heating", "h_mult", "f_mult", "K_inlet", "bypass_scale"]
    output_names = ["T_exit_K", "Isp_delivered_s", "thrust_kN", "P_chamber_MPa"]
    # Align draws: use pred_haleu entries that succeeded
    ok_haleu = [r for r in pred_haleu if "error" not in r]
    # Match phys samples by draw index
    phys_aligned = []
    out_aligned = []
    for r in ok_haleu:
        d = r["draw"]
        if d < len(samples_phys):
            phys_aligned.append(samples_phys[d])
            out_aligned.append(r)
    sensitivity = _rank_sensitivity(phys_aligned, out_aligned, input_names, output_names)
    print("[cal] Spearman rank sensitivity (HALEU outputs vs calibrated inputs):")
    for o, row in sensitivity.items():
        parts = [f"{k}={v:+.2f}" for k, v in row.items() if np.isfinite(v)]
        print(f"  {o}: " + ", ".join(parts))

    result = CalibrationResult(
        specs=specs,
        samples_raw=chain,
        samples_phys=samples_phys,
        log_prob=logp,
        observations=observations,
        config=config,
        summary=summary,
        predictive_historic=pred_hist,
        predictive_haleu=pred_haleu,
        sensitivity=sensitivity,
    )
    out = result.save()
    print(f"[cal] Results written to {out}/")
    return result


def load_calibration_result(out_dir: str) -> Dict[str, Any]:
    out = Path(out_dir)
    with open(out / "calibration_summary.json") as fh:
        meta = json.load(fh)
    data = np.load(out / "posterior_samples.npz", allow_pickle=True)
    meta["samples_raw"] = data["samples_raw"]
    meta["log_prob"] = data["log_prob"]
    return meta
