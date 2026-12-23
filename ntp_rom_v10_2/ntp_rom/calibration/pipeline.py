"""
Bayesian calibration pipeline  (v10.1)
=====================================
v10.1: the likelihood unit is a REACTOR (block of its operating points, see
likelihood.py); latents, linearisations and predictive checks are per operating
point ("card@op"); leave-one-out leaves out a whole reactor.
  1. Observations + data-only screens (parameters.build_observations)
  2. Outer loop (Gauss-Newton re-linearisation of the full ROM, default 3 passes):
       linearise every card about (g0, z0_i)  -> analytic marginal over latents
       MCMC (emcee) over the 9 global / hyper / discrepancy parameters
       g0 <- posterior median, z0_i <- conditional posterior mean
  3. Posterior predictive with the FULL nonlinear ROM (checks the linearisation)
  4. Leave-one-card-out (importance-sampling LOO) predictive checks
  5. Prediction of cards NOT used in the fit (hold-outs + screened cards): latents
     drawn from the population / priors -> the honest "new reactor" test
  6. Design propagation: HALEU demo and its HEU twin under the posterior plus the
     prior-only nuclear-data uncertainties
  7. Sobol indices on the HALEU design
"""
from __future__ import annotations
import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np

from .parameters import (SAMPLED, GLOBAL, PRIOR_ONLY, HOLD_OUT, build_observations, phi0,
                         unpack, Observation, P_IN_PRIOR)
from .likelihood import (Linearisation, log_marginal, z_prior, G_NAMES, make_blocks, Block,
                         block_prior, block_marginal, block_logpdf, conditional_z_block,
                         op_latents, op_latent_cov, NOISE_KEY)
from .forward import map_cards, map_designs, OBS_KEYS, default_workers

STEP = {"ln_h_mult": 0.05, "ln_f_mult": 0.05, "ln_K_inlet": 0.10, "ln_mu_gamma": 0.05,
        "ln_a": 0.10, "ln_p_in": 0.03, "ln_P": 0.02, "ln_mdot": 0.02, "ln_T_in": 0.03,
        "ln_a_regen": 0.10}


@dataclass
class CalibrationConfig:
    n_outer: int = 3
    n_walkers: int = 36
    n_steps: int = 5000
    n_burn: int = 1000
    n_ppc_draws: int = 24
    n_design_draws: int = 40
    sobol_N: int = 64
    workers: int = field(default_factory=default_workers)
    seed: int = 42
    out_dir: str = "calibration_results"
    design_file: Optional[str] = None
    skip_design: bool = False
    skip_sobol: bool = False
    skip_figures: bool = False          # v10.2.1: interpretable figure set (figures/)
    fast_figures: bool = False          # skip the extra ROM runs for prior-only sensitivities

    @classmethod
    def quick(cls, **kw):
        kw.setdefault("fast_figures", True)
        return cls(n_outer=1, n_walkers=24, n_steps=600, n_burn=200, n_ppc_draws=6,
                   n_design_draws=6, sobol_N=8, **kw)


# ---------------------------------------------------------------------------
def linearise(obs: List[Observation], g0: Dict[str, float], z0: Dict[str, Dict[str, float]],
              workers: int, z_prev: Optional[Dict[str, Dict[str, float]]] = None,
              max_backtrack: int = 5) -> Dict[str, Linearisation]:
    """
    Finite-difference linearisation of every card about (g0, z0).  Robustness:
      * if the base point is non-physical (e.g. the core chokes at that inlet
        pressure), z0 is backtracked toward z_prev (damped Gauss-Newton step);
      * a failed forward-difference column is retried with the opposite sign.
    z0 is updated in place with the point actually used.
    """
    def plan(cards):
        tasks, index = [], []
        for ob in cards:
            base_z = z0[ob.key]
            tasks.append((ob.key, dict(g0), dict(base_z))); index.append((ob.key, "base", None, 1))
            for gn in G_NAMES:
                g = dict(g0); g[gn] += STEP[gn]
                tasks.append((ob.key, g, dict(base_z))); index.append((ob.key, "g", gn, 1))
            for zn in ob.latent:
                z = dict(base_z); z[zn] += STEP[zn]
                tasks.append((ob.key, dict(g0), z)); index.append((ob.key, "z", zn, 1))
        return tasks, index

    t0 = time.time()
    todo = list(obs)
    res: Dict[str, Dict] = {}
    n_runs = 0
    for attempt in range(max_backtrack + 1):
        tasks, index = plan(todo)
        out = map_cards(tasks, workers)
        n_runs += len(tasks)
        failed = []
        for (cid, kind, nm, sgn), r in zip(index, out):
            res.setdefault(cid, {"g": {}, "z": {}})
            if kind == "base":
                res[cid]["base"] = r
            else:
                res[cid][kind][nm] = (r, sgn)
        for ob in todo:
            b = res[ob.key]["base"]
            if not all(np.isfinite(b.get(k, np.nan)) for k in ob.names):
                failed.append(ob)
        if not failed:
            break
        if z_prev is None or attempt == max_backtrack:
            raise RuntimeError(f"{[o.key for o in failed]}: ROM failed at the linearisation point: "
                               f"{[res[o.key]['base'].get('error') for o in failed]}")
        for ob in failed:
            print(f"[cal]   {ob.key}: non-physical linearisation point "
                  f"(z = {{{', '.join(f'{k}: {v:.3f}' for k, v in z0[ob.key].items())}}}; "
                  f"{res[ob.key]['base'].get('error', '')[:60]}), backtracking (step {attempt+1})")
            zp = z_prev[ob.key]
            z0[ob.key] = {k: 0.5 * (z0[ob.key][k] + zp[k]) for k in z0[ob.key]}
        todo = failed
    # retry failed difference columns with the opposite sign
    retry, rindex = [], []
    for ob in obs:
        R = res[ob.key]
        for kind, names in (("g", G_NAMES), ("z", ob.latent)):
            for nm in names:
                r, _ = R[kind][nm]
                if not all(np.isfinite(r.get(k, np.nan)) for k in ob.names):
                    g = dict(g0); z = dict(z0[ob.key])
                    (g if kind == "g" else z)[nm] -= STEP[nm]
                    retry.append((ob.key, g, z)); rindex.append((ob.key, kind, nm))
    if retry:
        for (cid, kind, nm), r in zip(rindex, map_cards(retry, workers)):
            res[cid][kind][nm] = (r, -1)
        n_runs += len(retry)
    print(f"[cal]   linearisation: {n_runs} ROM runs in {time.time()-t0:.0f} s")
    lins = {}
    for ob in obs:
        R = res[ob.key]
        base = np.array([R["base"][k] for k in ob.names])

        def col(entry, step):
            r, sgn = entry
            v = np.array([r.get(k, np.nan) for k in ob.names])
            return np.where(np.isfinite(v), (v - base) / (sgn * step), 0.0)
        Jg = np.column_stack([col(R["g"][gn], STEP[gn]) for gn in G_NAMES])
        Jz = np.column_stack([col(R["z"][zn], STEP[zn]) for zn in ob.latent]) \
            if ob.latent else np.zeros((len(ob.names), 0))
        lins[ob.key] = Linearisation(
            ob.key, ob.names, np.array([g0[n] for n in G_NAMES]),
            np.array([z0[ob.key][zn] for zn in ob.latent]), list(ob.latent), base, Jg, Jz)
    return lins


def sample_posterior(blocks, lins, cfg: CalibrationConfig, start: Optional[np.ndarray] = None,
                     n_steps=None, n_burn=None):
    import emcee
    rng = np.random.default_rng(cfg.seed)
    ndim = len(SAMPLED)
    x0 = phi0() if start is None else start
    p0 = x0 + 0.05 * np.array([p.sd for p in SAMPLED]) * rng.standard_normal((cfg.n_walkers, ndim))
    sampler = emcee.EnsembleSampler(cfg.n_walkers, ndim, log_marginal, args=(blocks, lins))
    n_steps = n_steps or cfg.n_steps
    n_burn = n_burn or cfg.n_burn
    sampler.run_mcmc(p0, n_steps, progress=False)
    chain = sampler.get_chain(discard=n_burn, flat=True)
    logp = sampler.get_log_prob(discard=n_burn, flat=True)
    try:
        tau = sampler.get_autocorr_time(discard=n_burn, quiet=True)
    except Exception:
        tau = np.full(ndim, np.nan)
    acc = float(np.mean(sampler.acceptance_fraction))
    return chain, logp, tau, acc


def _summ(x):
    return dict(mean=float(np.mean(x)), sd=float(np.std(x)), p05=float(np.percentile(x, 5)),
                p50=float(np.percentile(x, 50)), p95=float(np.percentile(x, 95)))


def _phys(p, v):
    return p.physical(v)


def _set_block_z(z0, b: Block, zb):
    for k, ob in enumerate(b.obs):
        z0[ob.key] = dict(zip(ob.latent, op_latents(b, zb, k).tolist()))


def run_calibration(cfg: Optional[CalibrationConfig] = None) -> Dict:
    cfg = cfg or CalibrationConfig()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    rng = np.random.default_rng(cfg.seed)
    print(f"[cal] v10.2 hierarchical calibration, workers={cfg.workers}")
    obs = build_observations()
    inc = [o for o in obs if o.included]
    blocks = make_blocks(inc)
    print(f"[cal] {len(blocks)} reactors / {len(inc)} operating points in the likelihood, "
          f"{sum(len(o.y) for o in inc)} observations "
          f"({int(sum(o.censor.sum() for o in inc))} censored)")

    g0 = {p.name: p.mean for p in GLOBAL}
    hyper0 = unpack(phi0())
    z0 = {}
    for b in make_blocks(obs):
        mu, _ = block_prior(b, hyper0)
        _set_block_z(z0, b, mu)
    history = []
    start = None
    z_prev = None
    for it in range(cfg.n_outer):
        print(f"[cal] outer iteration {it+1}/{cfg.n_outer}: linearising at "
              + ", ".join(f"{k}={np.exp(v):.3g}" for k, v in g0.items()))
        lins = linearise(inc, g0, z0, cfg.workers, z_prev)
        z_prev = {k: dict(v) for k, v in z0.items()}
        last = it == cfg.n_outer - 1
        chain, logp, tau, acc = sample_posterior(
            blocks, lins, cfg, start, n_steps=None if last else max(cfg.n_steps // 2, 400),
            n_burn=None if last else max(cfg.n_burn // 2, 150))
        med = np.median(chain, axis=0)
        par = unpack(med)
        history.append({"iteration": it + 1, "g0": dict(g0),
                        "posterior_median": {k: float(v) for k, v in par.items()},
                        "acceptance": acc, "autocorr_time": [float(t) for t in tau]})
        print(f"[cal]   posterior median: " + ", ".join(
            f"{p.name}={_phys(p, v):.4g}" for p, v in zip(SAMPLED, med))
            + f"  (acc {acc:.2f}, max tau {np.nanmax(tau):.0f})")
        start = med
        if not last:
            g0 = {n: par[n] for n in G_NAMES}
            for b in blocks:
                mz, _ = conditional_z_block(b, lins, par)
                mu_p, S_p = block_prior(b, par)                 # keep within +/-5 prior sd
                sd_p = np.sqrt(np.diag(S_p))
                _set_block_z(z0, b, np.clip(mz, mu_p - 5 * sd_p, mu_p + 5 * sd_p))
    # final latents at the posterior median
    par_med = unpack(np.median(chain, axis=0))
    latents = {}
    for b in blocks:
        mz, Pz = conditional_z_block(b, lins, par_med)
        for k, ob in enumerate(b.obs):
            latents[ob.key] = {"mean": dict(zip(ob.latent, op_latents(b, mz, k).tolist())),
                               "sd": dict(zip(ob.latent, np.sqrt(np.diag(op_latent_cov(b, Pz, k))).tolist()))}

    # ---- summaries ----
    summary = {}
    for j, p in enumerate(SAMPLED):
        x = chain[:, j]
        summary[p.name] = {"log_space": _summ(x),
                           "physical": _summ(np.array([_phys(p, v) for v in x])),
                           "prior": {"mean": p.mean, "sd": p.sd}, "description": p.description,
                           "shrinkage_sd_ratio": float(np.std(x) / p.sd)}
    np.savetxt(out / "posterior_samples.csv", chain, delimiter=",",
               header=",".join(p.name for p in SAMPLED), comments="")

    # ---- posterior predictive (nonlinear) ----
    from .parameters import build_observations as _bo
    hold = _bo(HOLD_OUT, verbose=False)
    screened = [o for o in obs if not o.included]
    fit_blocks = blocks
    other_blocks = make_blocks(screened) + make_blocks(hold)
    idx = rng.choice(len(chain), size=min(cfg.n_ppc_draws, len(chain)), replace=False)
    tasks, meta = [], []
    for i in idx:
        par = unpack(chain[i])
        g = {n: par[n] for n in G_NAMES}
        for b, fitted in [(bb, True) for bb in fit_blocks] + [(bb, False) for bb in other_blocks]:
            mz, Pz = conditional_z_block(b, lins, par) if fitted else block_prior(b, par)
            zs = rng.multivariate_normal(mz, Pz)
            for k, ob in enumerate(b.obs):
                tasks.append((ob.key, g, dict(zip(ob.latent, op_latents(b, zs, k).tolist()))))
                meta.append((ob.key, i))
    t0 = time.time()
    preds = map_cards(tasks, cfg.workers)
    print(f"[cal] posterior predictive: {len(tasks)} nonlinear ROM runs in {time.time()-t0:.0f} s")
    ppc = _ppc_tables(obs + hold, preds, meta, chain, idx, lins, fit_blocks, rng)

    # ---- importance-sampling leave-one-REACTOR-out ----
    loo = _is_loo(fit_blocks, lins, chain[rng.choice(len(chain), size=min(2000, len(chain)), replace=False)])

    result = {"config": asdict(cfg), "version": "10.2.0", "runtime_s": None,
              "observations": [_ob_dict(o) for o in obs + hold], "summary": summary,
              "history": history, "latents_at_median": latents, "ppc": ppc, "loo": loo,
              "linearisation": {key: {"names": l.names, "m": l.m.tolist(), "Jg": l.Jg.tolist(),
                                      "Jz": l.Jz.tolist(), "z_names": l.z_names}
                                for key, l in lins.items()}}

    # ---- design propagation ----
    if not cfg.skip_design:
        result["design"] = _design_propagation(chain, cfg, rng)
    if not cfg.skip_sobol:
        result["sobol"] = _sobol(chain, cfg)
    result["runtime_s"] = time.time() - t_start
    (out / "calibration_summary.json").write_text(json.dumps(result, indent=2, default=_jd))
    try:
        from .plots import make_all
        (out / "diagnostics").mkdir(exist_ok=True)
        make_all(result, chain, out / "diagnostics")          # statistical diagnostics
    except Exception as e:
        print(f"[cal] diagnostic plotting failed: {e}")
    if not cfg.skip_figures:
        try:
            from .figures import make_figures
            make_figures(json.loads((out / "calibration_summary.json").read_text()), out,
                         workers=cfg.workers, fast=cfg.fast_figures)
        except Exception as e:
            print(f"[cal] figure set failed: {e}")
    print(f"[cal] done in {result['runtime_s']/60:.1f} min -> {out}/")
    return result


def _jd(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _ob_dict(o: Observation):
    return {"card_id": o.card_id, "key": o.key, "op_index": o.op_index, "op_name": o.op_name,
            "names": o.names, "y": o.y.tolist(), "sd_meas": o.sd_meas.tolist(),
            "censored": o.censor.tolist(), "latent": o.latent, "notes": o.notes,
            "closure": o.closure, "included": o.included,
            "role": "hold-out" if o.card_id in HOLD_OUT else ("fit" if o.included else "screened")}


def _ppc_tables(all_obs, preds, meta, chain, idx, lins, fit_blocks, rng):
    """Per operating point and observable: predictive mean/sd/intervals incl. noise,
    coverage, linearisation error.  Censored values: 'inside' = the predictive p95
    reaches the bound (prediction consistent with '> bound')."""
    by = {}
    for (key, i), r in zip(meta, preds):
        by.setdefault(key, []).append((i, r))
    pm = unpack(np.median(chain, axis=0))
    lin_mean = {}
    for b in fit_blocks:
        mz, _ = conditional_z_block(b, lins, pm)
        from .likelihood import block_linear
        c, Jz = block_linear(b, lins, pm)
        mean = c + Jz @ mz
        for k, ob in enumerate(b.obs):
            r0, r1 = b.rows[k]
            lin_mean[ob.key] = mean[r0:r1]
    tables = []
    for ob in all_obs:
        rows = by.get(ob.key, [])
        for j, nm in enumerate(ob.names):
            vals, noise = [], []
            for i, r in rows:
                v = r.get(nm, np.nan)
                if np.isfinite(v):
                    par = unpack(chain[i])
                    sdd = np.exp(par[NOISE_KEY[nm]])
                    vals.append(v)
                    noise.append(np.sqrt(ob.sd_meas[j] ** 2 + sdd ** 2))
            if not vals:
                continue
            vals, noise = np.array(vals), np.array(noise)
            draws = vals + noise * rng.standard_normal(len(vals))
            lo, hi = np.percentile(draws, [5, 95])
            cens = bool(ob.censor[j])
            inside = bool(hi >= ob.y[j]) if cens else bool(lo <= ob.y[j] <= hi)
            tables.append({"card_id": ob.card_id, "key": ob.key, "op_name": ob.op_name,
                           "observable": nm, "observed": float(ob.y[j]), "censored": cens,
                           "role": "hold-out" if ob.card_id in HOLD_OUT else
                           ("fit" if ob.included else "screened"),
                           "rom_mean": float(vals.mean()), "rom_sd": float(vals.std()),
                           "pred_p05": float(lo), "pred_p95": float(hi),
                           "inside_90": inside,
                           "z_score": float("nan") if cens else
                           float((ob.y[j] - vals.mean()) / np.sqrt(vals.var() + np.mean(noise ** 2))),
                           "linearised_mean": float(lin_mean[ob.key][j]) if ob.key in lin_mean
                           else float("nan")})
    cov = {}
    for role in ("fit", "screened", "hold-out"):
        t = [r for r in tables if r["role"] == role]
        if t:
            cov[role] = {"n": len(t), "coverage_90": float(np.mean([r["inside_90"] for r in t]))}
    return {"table": tables, "coverage": cov}


def _is_loo(blocks, lins, chain):
    """Importance-sampling leave-one-REACTOR-out: elpd, ESS and LOO predictive z per value."""
    out = []
    for b in blocks:
        lp = np.array([block_logpdf(b, lins, unpack(phi)) for phi in chain])
        w = np.exp(-(lp - lp.min()))
        w /= w.sum()
        ess = 1.0 / np.sum(w ** 2)
        elpd = float(-np.log(np.mean(np.exp(-(lp - lp.max())))) + lp.max())
        sub = chain[::10]
        means, var = [], []
        for phi in sub:
            m, S = block_marginal(b, lins, unpack(phi))
            means.append(m); var.append(np.diag(S))
        ww = np.exp(-(lp[::10] - lp[::10].min()))
        ww /= ww.sum()
        means, var = np.array(means), np.array(var)
        mu = ww @ means
        sd = np.sqrt(ww @ (var + means ** 2) - mu ** 2)
        z = np.where(b.censor == 1, np.nan, (b.y - mu) / sd)
        keys = [ob.key for k, ob in enumerate(b.obs) for _ in ob.y]
        out.append({"card_id": b.card_id, "elpd_loo": elpd, "ess": float(ess),
                    "names": b.names, "keys": keys, "censored": b.censor.tolist(),
                    "loo_mean": mu.tolist(), "loo_sd": sd.tolist(),
                    "observed": b.y.tolist(), "z": z.tolist()})
    return out


def _design_specs(cfg):
    from ..design_spec import DesignSpec, example_haleu_spec
    from ..driver import heu_haleu_twins
    base = DesignSpec.from_json(cfg.design_file) if cfg.design_file else example_haleu_spec()
    heu, hal = heu_haleu_twins(base)
    return hal, heu


def _design_propagation(chain, cfg, rng):
    hal, heu = _design_specs(cfg)
    idx = rng.choice(len(chain), size=min(cfg.n_design_draws, len(chain)), replace=False)
    gs, pos = [], []
    for i in idx:
        par = unpack(chain[i])
        gs.append({n: par[n] for n in G_NAMES})
        pos.append({p.name: float(rng.normal(p.mean, p.sd)) for p in PRIOR_ONLY})
    res = {}
    for spec in (hal, heu):
        t0 = time.time()
        r = map_designs(spec, gs, pos, cfg.workers, want_kinetics=True)
        print(f"[cal] design propagation {spec.name}: {len(r)} runs in {time.time()-t0:.0f} s")
        keys = [k for k in r[0] if k != "error"]
        res[spec.name] = {"samples": r,
                          "summary": {k: _summ(np.array([x.get(k, np.nan) for x in r
                                                         if np.isfinite(x.get(k, np.nan))]))
                                      for k in keys if any(np.isfinite(x.get(k, np.nan)) for x in r)},
                          "n_failed": int(sum(1 for x in r if "error" in x))}
    return res


def _sobol(chain, cfg):
    from .sensitivity import run_sobol
    hal, _ = _design_specs(cfg)
    names = G_NAMES + [p.name for p in PRIOR_ONLY]
    j = [i for i, p in enumerate(SAMPLED) if p.name in G_NAMES]
    means = np.concatenate([chain[:, j].mean(axis=0), [p.mean for p in PRIOR_ONLY]])
    sds = np.concatenate([chain[:, j].std(axis=0), [p.sd for p in PRIOR_ONLY]])

    def batch(X):
        gs = [dict(zip(G_NAMES, x[:len(G_NAMES)])) for x in X]
        pos = [dict(zip([p.name for p in PRIOR_ONLY], x[len(G_NAMES):])) for x in X]
        t0 = time.time()
        r = map_designs(hal, gs, pos, cfg.workers, want_kinetics=False)
        print(f"[cal] Sobol: {len(r)} HALEU runs in {time.time()-t0:.0f} s")
        return r
    outs = ["Isp_delivered_s", "thrust_kN", "T_fuel_max_K", "T_chamber_K", "k_eff0"]
    return run_sobol(batch, names, means, sds, outs, N=cfg.sobol_N, seed=cfg.seed)


def load_calibration_result(out_dir: str) -> Dict:
    return json.loads((Path(out_dir) / "calibration_summary.json").read_text())
