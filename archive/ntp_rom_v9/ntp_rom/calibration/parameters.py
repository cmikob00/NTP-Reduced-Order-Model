"""
Calibration parameter definitions and priors for the NTP ROM.

Design intent
-------------
Map uncertain *inputs* → *outputs* under uncertainty so a HALEU designer
can see which knobs drive delivered Isp, thrust, and peak temperature.

Parameters are global (shared across historic cards) unless marked
card-specific.  Discrepancy scales absorb model-form error that should not
be forced into physics parameters.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple
import numpy as np


@dataclass
class ParameterSpec:
    """One uncertain input with prior and transform to physical space."""
    name: str
    # Prior in *transformed* space (usually unconstrained real line)
    prior_mean: float
    prior_std: float
    # Physical bounds (applied after transform)
    physical_low: float
    physical_high: float
    # Transform: theta_phys = transform(theta_raw)
    # Default: logistic map from R → (low, high)
    description: str = ""
    # If True, only used in likelihood for cards that report that observable path
    role: str = "physics"  # "physics" | "discrepancy" | "noise"


def _logit_bounds(x: float, lo: float, hi: float) -> float:
    """Map unconstrained x to (lo, hi) via logistic."""
    z = 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    return lo + (hi - lo) * z


def default_parameter_vector() -> List[ParameterSpec]:
    """
    Default calibration vector for NTP ROM historic fit.

    Physics knobs (global):
      upstream_heating   – fraction of power deposited before fuel channels
      log_h_mult         – heat-transfer multiplier (centered at 1)
      log_f_mult         – friction multiplier (centered at 1)
      K_inlet            – inlet loss coefficient
      bypass_scale       – scales auto-inferred bypass when streams missing
                           (1 = energy-balance default; 0.5–1.5 band)

    Discrepancy / noise (log-std of residual in physical units):
      log_sigma_T_exit   – extra residual std on fuel-exit T [K]
      log_sigma_T_ch     – chamber T [K]
      log_sigma_P_MPa    – chamber pressure [MPa]
    """
    return [
        ParameterSpec(
            name="upstream_heating",
            prior_mean=-0.69, prior_std=0.9,     # ~0.04 after logistic
            physical_low=0.0, physical_high=0.12,
            description="Fraction of reactor power to upstream / non-fuel heating",
            role="physics",
        ),
        ParameterSpec(
            name="log_h_mult",
            prior_mean=-0.92, prior_std=0.5,     # ~1.0 after logistic
            physical_low=0.4, physical_high=2.5,
            description="Heat-transfer coefficient multiplier",
            role="physics",
        ),
        ParameterSpec(
            name="log_f_mult",
            prior_mean=-0.92, prior_std=0.5,     # ~1.0 after logistic
            physical_low=0.4, physical_high=2.5,
            description="Friction factor multiplier",
            role="physics",
        ),
        ParameterSpec(
            name="K_inlet",
            prior_mean=-2.7, prior_std=1.2,      # ~0.5 after logistic
            physical_low=0.0, physical_high=8.0,
            description="Inlet orifice / jet loss coefficient",
            role="physics",
        ),
        ParameterSpec(
            name="bypass_scale",
            prior_mean=-0.29, prior_std=0.7,     # ~1.0 after logistic
            physical_low=0.4, physical_high=1.8,
            description="Scale factor on energy-balance-inferred cool bypass",
            role="physics",
        ),
        # --- discrepancy / noise (log of sigma) ---
        ParameterSpec(
            name="log_sigma_T_exit",
            prior_mean=-1.61, prior_std=0.7,     # ~50 K after logistic
            physical_low=10.0, physical_high=250.0,
            description="Residual std on T_exit [K] (model discrepancy + data)",
            role="noise",
        ),
        ParameterSpec(
            name="log_sigma_T_ch",
            prior_mean=-1.22, prior_std=0.7,     # ~80 K after logistic
            physical_low=15.0, physical_high=300.0,
            description="Residual std on T_chamber [K]",
            role="noise",
        ),
        ParameterSpec(
            name="log_sigma_P_MPa",
            prior_mean=-1.52, prior_std=0.6,     # ~0.4 MPa after logistic
            physical_low=0.05, physical_high=2.0,
            description="Residual std on chamber pressure [MPa]",
            role="noise",
        ),
    ]


def raw_to_physical(theta_raw: np.ndarray, specs: List[ParameterSpec]) -> Dict[str, float]:
    """Map unconstrained MCMC coordinates → physical parameter dict."""
    out = {}
    for i, sp in enumerate(specs):
        out[sp.name] = float(_logit_bounds(theta_raw[i], sp.physical_low, sp.physical_high))
    # Convenience aliases used by the forward model
    out["h_mult"] = out["log_h_mult"]
    out["f_mult"] = out["log_f_mult"]
    out["sigma_T_exit"] = out["log_sigma_T_exit"]
    out["sigma_T_ch"] = out["log_sigma_T_ch"]
    out["sigma_P_MPa"] = out["log_sigma_P_MPa"]
    return out


def physical_to_raw_guess(phys: Dict[str, float], specs: List[ParameterSpec]) -> np.ndarray:
    """Approximate inverse for starting near a physical point (prior center)."""
    raw = np.zeros(len(specs))
    for i, sp in enumerate(specs):
        # Prefer explicit physical name; fall back to prior mean
        key = sp.name
        if key.startswith("log_") and key[4:] in phys:
            v = phys[key[4:]]
        else:
            v = phys.get(key, _logit_bounds(sp.prior_mean, sp.physical_low, sp.physical_high))
        v = np.clip(v, sp.physical_low + 1e-9, sp.physical_high - 1e-9)
        z = (v - sp.physical_low) / (sp.physical_high - sp.physical_low)
        z = np.clip(z, 1e-6, 1 - 1e-6)
        raw[i] = np.log(z / (1 - z))
    return raw


def log_prior(theta_raw: np.ndarray, specs: List[ParameterSpec]) -> float:
    """Independent Gaussian priors on the unconstrained coordinates."""
    lp = 0.0
    for i, sp in enumerate(specs):
        x = theta_raw[i]
        lp += -0.5 * ((x - sp.prior_mean) / sp.prior_std) ** 2
        lp += -np.log(sp.prior_std * np.sqrt(2 * np.pi))
    return float(lp)
