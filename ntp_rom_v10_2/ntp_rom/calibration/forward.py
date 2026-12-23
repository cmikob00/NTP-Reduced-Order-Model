"""
Forward model wrappers for calibration  (v10.1)
==============================================
v10.1: a task is keyed by the operating point, "card@op_index" (a bare card id
still works and means the card's default point).
Maps (global parameters, per-card latent parameters) -> ROM observables through the
SAME run_spec() used for point designs.  Nothing here reads an observation.
"""
from __future__ import annotations
import dataclasses
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

OBS_KEYS = ("T_exit_K", "T_chamber_K", "P_chamber_MPa")
DESIGN_OUTPUTS = ("Isp_delivered_s", "thrust_kN", "T_fuel_max_K", "T_chamber_K", "T_exit_K",
                  "P_chamber_MPa", "k_eff0", "upstream_fraction", "f238", "alpha_fuel_pcm_K",
                  "alpha_H2_pcm_per_kgm3", "Lambda_s", "radial_peaking")

_CACHE: Dict[str, tuple] = {}


def _card_spec(key: str):
    if key not in _CACHE:
        from ..test_cards import load_by_name
        from ..design_spec import design_spec_from_card, choose_calibration_op
        cid, _, o = key.partition("@")
        card = load_by_name(cid)
        oi = int(o) if o else choose_calibration_op(card)
        _CACHE[key] = (card, oi, design_spec_from_card(card, oi))
    return _CACHE[key]


def _overrides(g: Dict[str, float], spec, z: Optional[Dict[str, float]] = None,
               prior_only: Optional[Dict[str, float]] = None):
    z = z or {}
    po = prior_only or {}
    ov = dict(h_mult=np.exp(g.get("ln_h_mult", 0.0)), f_mult=np.exp(g.get("ln_f_mult", 0.0)),
              k_inlet=np.exp(g.get("ln_K_inlet", 0.0)))
    neut = {"mu_gamma_scale": float(np.exp(g.get("ln_mu_gamma", 0.0)))}
    for k, nk in (("ln_RI238", "RI238"), ("ln_sigf1_238", "sigf1_238"), ("ln_sigs1", "sigs1")):
        if k in po:
            neut[nk] = float(np.exp(po[k]))
    ov["neut_overrides"] = neut
    if "ln_a" in z:
        ov["bypass_area_ratio"] = float(np.exp(z["ln_a"]))
    if "ln_a_regen" in z:
        ov["bypass_area_ratio"] = float(np.exp(z["ln_a_regen"]))
    if "ln_p_in" in z:
        ov["p_in_override"] = float(np.exp(z["ln_p_in"]))
    if "ln_P" in z:
        ov["power_scale"] = float(np.exp(z["ln_P"]))
    if "ln_mdot" in z:
        ov["mdot_override"] = float(spec.mdot_total_kg_s * np.exp(z["ln_mdot"]))
    if "ln_T_in" in z:
        spec = dataclasses.replace(spec, T_in_K=float(np.exp(z["ln_T_in"])))
    if "ln_k_fuel" in po:
        spec = dataclasses.replace(spec, k_fuel_W_mK=(spec.k_fuel_W_mK or 35.0) * float(np.exp(po["ln_k_fuel"])))
    return spec, ov


def predict_card(card_id: str, g: Dict[str, float], z: Dict[str, float]) -> Dict[str, float]:
    """card_id: operating-point key 'card@op' (or a bare card id = its default point)."""
    from ..driver import run_spec
    card, oi, spec = _card_spec(card_id)
    spec2, ov = _overrides(g, spec, z)
    try:
        r = run_spec(spec2, card, oi, tag=card_id.replace("@", "-op"), **ov)
    except Exception as e:                       # non-physical corner of parameter space
        return {k: float("nan") for k in OBS_KEYS} | {"error": str(e)[:200]}
    return {"T_exit_K": r.T_fuel_exit_K, "T_chamber_K": r.T_chamber_K,
            "P_chamber_MPa": r.P_chamber_Pa / 1e6, "Isp_finseth_s": r.Isp_equiv_s,
            "bypass_fraction": r.inputs_used["bypass_fraction"],
            "upstream_fraction": r.core.upstream_fraction}


def predict_design(spec, g: Dict[str, float], prior_only: Dict[str, float],
                   want_kinetics: bool = True) -> Dict[str, float]:
    from ..driver import run_spec
    spec2, ov = _overrides(g, spec, None, prior_only)
    try:
        r = run_spec(spec2, None, 0, tag=spec.name, want_kinetics=want_kinetics, **ov)
    except Exception as e:
        return {k: float("nan") for k in DESIGN_OUTPUTS} | {"error": str(e)[:200]}
    n = r.core.neut
    kp = n.kinetics if n is not None else None
    return {"Isp_delivered_s": r.Isp_delivered_s, "thrust_kN": r.thrust_kN,
            "T_fuel_max_K": r.T_fuel_max_K, "T_chamber_K": r.T_chamber_K,
            "T_exit_K": r.T_fuel_exit_K, "P_chamber_MPa": r.P_chamber_Pa / 1e6,
            "k_eff0": n.k_eff0 if n else float("nan"),
            "upstream_fraction": r.core.upstream_fraction,
            "f238": kp.f238 if kp else float("nan"),
            "alpha_fuel_pcm_K": kp.alpha_fuel_per_K * 1e5 if kp else float("nan"),
            "alpha_H2_pcm_per_kgm3": kp.alpha_H2_per_kgm3 * 1e5 if kp else float("nan"),
            "Lambda_s": kp.Lambda_s if kp else float("nan"),
            "radial_peaking": r.core.radial_peaking}


# ---- parallel helpers (top-level so they pickle) -----------------------------
def _task_card(args):
    return predict_card(*args)


def _task_design(args):
    spec_dict, g, po, wk = args
    from ..design_spec import DesignSpec
    return predict_design(DesignSpec.from_dict(spec_dict), g, po, wk)


def map_cards(tasks: Sequence[Tuple[str, dict, dict]], workers: int = 2) -> List[dict]:
    if workers <= 1:
        return [predict_card(*t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_task_card, tasks, chunksize=1))


def map_designs(spec, gs: Sequence[dict], pos: Sequence[dict], workers: int = 2,
                want_kinetics: bool = True) -> List[dict]:
    d = spec.to_dict()
    tasks = [(d, g, p, want_kinetics) for g, p in zip(gs, pos)]
    if workers <= 1:
        return [_task_design(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_task_design, tasks, chunksize=1))


def default_workers() -> int:
    return max(1, min(os.cpu_count() or 1, 8))
