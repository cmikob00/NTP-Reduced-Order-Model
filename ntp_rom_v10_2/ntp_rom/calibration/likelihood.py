"""
Linearised hierarchical likelihood  (v10.1)
==========================================
For operating point k of reactor (card) c, observables y_ck (T_exit, T_chamber,
p_chamber; whichever it has).  The full nonlinear ROM is linearised about (g0, z0_ck):

    y_ck ~= m_ck + J_g,ck (g - g0) + J_z,ck (z_ck - z0_ck)

Latents: per REACTOR (shared by its operating points)   ln_a, ln_P
         per OPERATING POINT                           ln_p_in, ln_T_in, ln_mdot
A reactor is one likelihood BLOCK: its points are stacked, the shared latent
columns are summed, and every latent integrates out exactly:

    y_c | g, hyper, noise ~ N( m_c + J_g (g-g0) + J_z (mu_z - z0),  J_z Sigma_z J_z^T + R_c )

R_c = diag(sd_meas^2) + D_c,   D_c[i,j] = sd_disc(obs_i) sd_disc(obs_j) * (1 if i==j else rho)
for the SAME observable at two operating points of the same reactor (rho sampled;
logistic(z_rho_disc)), 0 otherwise.  This stops a reactor with many points
(Pewee: 7, XE-Prime: 8) from counting as many independent reactors.

Censored values ("> 2400 K"): the uncensored part of the block is Gaussian as above;
each censored component c contributes log Phi((mu_c|u - y_c) / s_c|u), conditioned
on the uncensored components (exact for one censored value per block; with more
they are treated as conditionally independent).  The conditional latent posterior
(used to re-linearise) uses the uncensored values only.

The posterior over (g, hyper, noise) is 10-dimensional and is sampled with MCMC.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from scipy.special import log_ndtr

from .parameters import GLOBAL, SAMPLED, Observation, log_prior, unpack, SHARED_LATENTS

NOISE_KEY = {"T_exit_K": "ln_sd_T_exit", "T_chamber_K": "ln_sd_T_ch", "P_chamber_MPa": "ln_sd_Pc"}
G_NAMES = [p.name for p in GLOBAL]
_LOG2PI = np.log(2 * np.pi)


@dataclass
class Linearisation:
    card_id: str            # v10.1: the operating-point key "card@op"
    names: List[str]
    g0: np.ndarray
    z0: np.ndarray
    z_names: List[str]
    m: np.ndarray
    Jg: np.ndarray
    Jz: np.ndarray


@dataclass
class Block:
    card_id: str
    obs: List[Observation]
    z_names: List[str]                      # block latent names (shared once, others "name@key")
    col: List[List[int]]                    # per op: block column of each op latent
    rows: List[Tuple[int, int]]             # per op: row slice in the stacked vector
    names: List[str]                        # stacked observable names
    op_of_row: np.ndarray
    y: np.ndarray
    sd_meas: np.ndarray
    censor: np.ndarray

    @property
    def key(self):
        return self.card_id


def make_blocks(obs: List[Observation]) -> List[Block]:
    order, groups = [], {}
    for ob in obs:
        if ob.card_id not in groups:
            order.append(ob.card_id)
            groups[ob.card_id] = []
        groups[ob.card_id].append(ob)
    blocks = []
    for cid in order:
        ops = groups[cid]
        z_names, col, rows, names, opr = [], [], [], [], []
        r0 = 0
        for k, ob in enumerate(ops):
            c = []
            for nm in ob.latent:
                bn = nm if nm in SHARED_LATENTS else f"{nm}@{ob.key}"
                if bn not in z_names:
                    z_names.append(bn)
                c.append(z_names.index(bn))
            col.append(c)
            rows.append((r0, r0 + len(ob.y)))
            r0 += len(ob.y)
            names += ob.names
            opr += [k] * len(ob.y)
        blocks.append(Block(cid, ops, z_names, col, rows, names, np.array(opr),
                            np.concatenate([o.y for o in ops]),
                            np.concatenate([o.sd_meas for o in ops]),
                            np.concatenate([o.censor for o in ops])))
    return blocks


def z_prior(ob: Observation, par: Dict[str, float]):
    """Prior of ONE operating point's latents (shared ones included)."""
    mu, sd = [], []
    for nm in ob.latent:
        if nm == "ln_a":
            mu.append(par["mu_ln_a"]); sd.append(np.exp(par["ln_sd_ln_a"]))
        else:
            mu.append(ob.latent_prior_mean[nm]); sd.append(ob.latent_prior_sd[nm])
    return np.array(mu), np.diag(np.array(sd) ** 2)


def block_prior(b: Block, par):
    mu = np.zeros(len(b.z_names))
    var = np.zeros(len(b.z_names))
    for ob, c in zip(b.obs, b.col):
        m, S = z_prior(ob, par)
        mu[c] = m
        var[c] = np.diag(S)
    return mu, np.diag(var)


def _rho(par):
    return 1.0 / (1.0 + np.exp(-par.get("z_rho_disc", 0.0)))


def block_R(b: Block, par):
    sdd = np.array([np.exp(par[NOISE_KEY[n]]) for n in b.names])
    same = np.array([[ni == nj for nj in b.names] for ni in b.names])
    diffop = b.op_of_row[:, None] != b.op_of_row[None, :]
    C = np.where(same, np.where(diffop, _rho(par), 1.0), 0.0)
    return np.diag(b.sd_meas ** 2) + C * np.outer(sdd, sdd)


def block_linear(b: Block, lins: Dict[str, Linearisation], par):
    """Stacked constant term c (so that mean = c + Jz z) and Jz."""
    g = np.array([par[n] for n in G_NAMES])
    n, nz = len(b.y), len(b.z_names)
    c = np.zeros(n)
    Jz = np.zeros((n, nz))
    for ob, cols, (r0, r1) in zip(b.obs, b.col, b.rows):
        L = lins[ob.key]
        c[r0:r1] = L.m + L.Jg @ (g - L.g0) - L.Jz @ L.z0
        for j, cj in enumerate(cols):
            Jz[r0:r1, cj] += L.Jz[:, j]
    return c, Jz


def block_marginal(b: Block, lins, par):
    mu_z, Sz = block_prior(b, par)
    c, Jz = block_linear(b, lins, par)
    return c + Jz @ mu_z, Jz @ Sz @ Jz.T + block_R(b, par)


def _gauss_logpdf(r, S):
    L = np.linalg.cholesky(S)
    a = np.linalg.solve(L, r)
    return -0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * len(r) * _LOG2PI


def block_logpdf(b: Block, lins, par) -> float:
    mean, S = block_marginal(b, lins, par)
    u = b.censor == 0
    cz = np.where(~u)[0]
    ll = _gauss_logpdf(b.y[u] - mean[u], S[np.ix_(u, u)]) if u.any() else 0.0
    if len(cz):
        Suu = S[np.ix_(u, u)]
        ru = b.y[u] - mean[u]
        for i in cz:
            Siu = S[i, u]
            if u.any():
                w = np.linalg.solve(Suu, Siu)
                m_c = mean[i] + w @ ru
                v_c = S[i, i] - Siu @ w
            else:
                m_c, v_c = mean[i], S[i, i]
            ll += float(log_ndtr((m_c - b.y[i]) / np.sqrt(max(v_c, 1e-12))))
    return float(ll)


def log_marginal(phi: np.ndarray, blocks: List[Block], lins: Dict[str, Linearisation]) -> float:
    lp = log_prior(phi)
    par = unpack(phi)
    ll = 0.0
    for b in blocks:
        try:
            ll += block_logpdf(b, lins, par)
        except np.linalg.LinAlgError:
            return -np.inf
    v = lp + ll
    return float(v) if np.isfinite(v) else -np.inf


def conditional_z_block(b: Block, lins, par):
    """Gaussian posterior of a block's latents given its uncensored data."""
    mu_z, Sz = block_prior(b, par)
    c, Jz = block_linear(b, lins, par)
    u = b.censor == 0
    if not u.any():
        return mu_z, Sz
    R = block_R(b, par)[np.ix_(u, u)]
    J = Jz[u]
    Ri = np.linalg.inv(R)
    Szi = np.linalg.inv(Sz)
    P = np.linalg.inv(Szi + J.T @ Ri @ J)
    mean = P @ (Szi @ mu_z + J.T @ Ri @ (b.y[u] - c[u]))
    return mean, P


def op_latents(b: Block, zb: np.ndarray, k: int) -> np.ndarray:
    """Pick operating point k's latent vector out of the block vector."""
    return zb[b.col[k]]


def op_latent_cov(b: Block, Pb: np.ndarray, k: int) -> np.ndarray:
    c = b.col[k]
    return Pb[np.ix_(c, c)]
