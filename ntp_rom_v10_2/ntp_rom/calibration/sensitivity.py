"""
Variance-based (Sobol) sensitivity  (v10; replaces v9's Spearman-on-posterior)
=============================================================================
v9 correlated posterior draws with outputs, which mixes posterior CORRELATION
with sensitivity (e.g. bypass_scale showed rho = -0.46 on a HALEU design that
has no bypass).  Here each uncertain input is sampled independently from its
marginal and the ROM is re-run (Saltelli 2010 sampling; Saltelli 2010 first-order, Jansen total):

    S_i   first-order index  (share of output variance explained by input i alone)
    S_Ti  total index        (including all interactions)

Inputs are independent Gaussians in log space: calibrated globals use their
posterior marginals, prior-only nuclear-data inputs use their priors.
"""
from __future__ import annotations
from typing import Callable, Dict, List
import numpy as np


def saltelli_matrices(N: int, d: int, rng):
    from scipy.stats import qmc
    sob = qmc.Sobol(d=2 * d, scramble=True, seed=rng)
    u = sob.random(N)
    from scipy.stats import norm
    z = norm.ppf(np.clip(u, 1e-9, 1 - 1e-9))
    A, B = z[:, :d], z[:, d:]
    AB = []
    for i in range(d):
        M = A.copy(); M[:, i] = B[:, i]
        AB.append(M)
    return A, B, AB


def sobol_indices(fA, fB, fAB):
    """Saltelli (2010) first-order and Jansen total estimators.  fA, fB (N,), fAB list of (N,)."""
    m = np.isfinite(fA) & np.isfinite(fB)
    for f in fAB:
        m &= np.isfinite(f)
    mu = np.mean(np.concatenate([fA[m], fB[m]]))     # centre: outputs like Isp have a large mean
    fA, fB = fA[m] - mu, fB[m] - mu
    V = np.var(np.concatenate([fA, fB]), ddof=1)
    S, ST = [], []
    for f in fAB:
        f = f[m] - mu
        ST.append(0.5 * np.mean((fA - f) ** 2) / V)
        S.append(np.mean(fB * (f - fA)) / V)          # Saltelli (2010): exactly 0 for a dead input
    return np.array(S), np.array(ST), int(m.sum()), float(V)


def run_sobol(evaluate_batch: Callable[[np.ndarray], List[Dict[str, float]]],
              names: List[str], means: np.ndarray, sds: np.ndarray,
              outputs: List[str], N: int = 32, seed: int = 7) -> Dict:
    rng = np.random.default_rng(seed)
    d = len(names)
    A, B, AB = saltelli_matrices(N, d, rng)
    X = np.vstack([A, B] + AB) * sds[None, :] + means[None, :]
    res = evaluate_batch(X)
    out = {}
    for o in outputs:
        y = np.array([r.get(o, np.nan) for r in res], float)
        fA, fB = y[:N], y[N:2 * N]
        fAB = [y[(2 + i) * N:(3 + i) * N] for i in range(d)]
        S, ST, n_ok, V = sobol_indices(fA, fB, fAB)
        out[o] = {"S1": dict(zip(names, S.tolist())), "ST": dict(zip(names, ST.tolist())),
                  "n_valid": n_ok, "variance": V, "sd": float(np.sqrt(V))}
    return {"inputs": names, "N": N, "n_runs": int(X.shape[0]), "indices": out}
