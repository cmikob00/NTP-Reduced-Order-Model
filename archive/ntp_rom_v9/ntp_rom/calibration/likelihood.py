"""
Likelihood for historic Finseth observables.

Observables (independent Gaussian residuals, weighted by card confidence):
  T_exit, T_chamber, P_chamber

Finseth Isp is NOT included — it is the same information as T_exit.
"""
from __future__ import annotations
from typing import Dict, List, Optional
import numpy as np

from .parameters import ParameterSpec, raw_to_physical, log_prior
from .forward import CardObservation, predict_all, build_observation_set


def log_likelihood(
    theta_raw: np.ndarray,
    specs: List[ParameterSpec],
    observations: List[CardObservation],
) -> float:
    """
    log p(data | theta) under independent Gaussian residuals.

    sigma for each observable comes from the noise parameters in theta
    (learned discrepancy scales), not fixed a priori only.
    """
    phys = raw_to_physical(theta_raw, specs)
    sig_T = max(phys["sigma_T_exit"], 5.0)
    sig_Tc = max(phys["sigma_T_ch"], 5.0)
    sig_P = max(phys["sigma_P_MPa"], 0.02)

    try:
        preds = predict_all(observations, phys)
    except Exception:
        return -np.inf

    ll = 0.0
    n_terms = 0
    for ob, pr in zip(observations, preds):
        if pr.get("error"):
            return -np.inf
        w = ob.weight
        # T_exit
        if ob.T_exit_K is not None and np.isfinite(pr.get("T_exit_K", np.nan)):
            r = pr["T_exit_K"] - ob.T_exit_K
            ll += w * (-0.5 * (r / sig_T) ** 2 - np.log(sig_T * np.sqrt(2 * np.pi)))
            n_terms += 1
        # T_chamber
        if ob.T_chamber_K is not None and np.isfinite(pr.get("T_chamber_K", np.nan)):
            r = pr["T_chamber_K"] - ob.T_chamber_K
            ll += w * (-0.5 * (r / sig_Tc) ** 2 - np.log(sig_Tc * np.sqrt(2 * np.pi)))
            n_terms += 1
        # P_chamber
        if ob.P_chamber_MPa is not None and np.isfinite(pr.get("P_chamber_MPa", np.nan)):
            r = pr["P_chamber_MPa"] - ob.P_chamber_MPa
            ll += w * (-0.5 * (r / sig_P) ** 2 - np.log(sig_P * np.sqrt(2 * np.pi)))
            n_terms += 1

    if n_terms == 0:
        return -np.inf
    return float(ll)


def log_posterior(
    theta_raw: np.ndarray,
    specs: List[ParameterSpec],
    observations: List[CardObservation],
) -> float:
    lp = log_prior(theta_raw, specs)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta_raw, specs, observations)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll
