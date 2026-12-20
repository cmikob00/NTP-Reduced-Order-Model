"""
Forward model wrapper: physical parameters + card → predicted observables.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import dataclasses

from ..test_cards import TestCard, load_by_name, CARD_LOADERS
from ..design_spec import design_spec_from_card
from ..driver import (
    spec_to_engine_inputs, run_engine, _CORE_VOL, EngineResult,
)
from ..fuel import FuelCellParams
from ..coupled import ParallelStream
import copy


# Cards recommended for primary calibration (exclude NF-1; down-weight early later)
PRIMARY_CARD_IDS = [
    "pewee-1", "nrx-a6", "nrx-a5", "nrx-est",
    "phoebus-1a", "phoebus-1b", "phoebus-2a",
    "xe-prime", "kiwi-b4e",
]
# Lower confidence (still usable with larger discrepancy)
SECONDARY_CARD_IDS = ["nrx-a3", "nrx-a2", "kiwi-b4d"]
# Out-of-family check only
HOLD_OUT_IDS = ["rd-0410", "nf-1"]


@dataclass
class CardObservation:
    card_id: str
    weight: float  # hierarchical weight in likelihood
    T_exit_K: Optional[float] = None
    T_chamber_K: Optional[float] = None
    P_chamber_MPa: Optional[float] = None
    # Card object kept for forward runs
    card: Optional[TestCard] = None


def build_observation_set(
    include_secondary: bool = True,
) -> List[CardObservation]:
    """Assemble observations from Finseth cards for the likelihood."""
    obs = []
    for cid in PRIMARY_CARD_IDS:
        try:
            card = load_by_name(cid)
        except Exception:
            continue
        op = card.operating_points[0]
        def _v(u):
            return None if u is None else getattr(u, "value", u)
        obs.append(CardObservation(
            card_id=cid, weight=1.0, card=card,
            T_exit_K=_v(op.T_exit_gas_K),
            T_chamber_K=_v(op.T_chamber_K),
            P_chamber_MPa=(_v(op.chamber_pressure_Pa) / 1e6
                           if _v(op.chamber_pressure_Pa) is not None else None),
        ))
    if include_secondary:
        for cid in SECONDARY_CARD_IDS:
            try:
                card = load_by_name(cid)
            except Exception:
                continue
            op = card.operating_points[0]
            def _v(u):
                return None if u is None else getattr(u, "value", u)
            obs.append(CardObservation(
                card_id=cid, weight=0.35, card=card,  # down-weight
                T_exit_K=_v(op.T_exit_gas_K),
                T_chamber_K=_v(op.T_chamber_K),
                P_chamber_MPa=(_v(op.chamber_pressure_Pa) / 1e6
                               if _v(op.chamber_pressure_Pa) is not None else None),
            ))
    return obs


def predict_card(
    card: TestCard,
    phys: Dict[str, float],
    op_index: int = 0,
    q_scale: float = 1.0,
) -> Dict[str, float]:
    """
    Run the ROM for one card with physical calibration parameters.
    Returns predicted observables (and a few FoMs).
    """
    spec = design_spec_from_card(card, op_index)
    # Apply calibrated physics knobs
    spec.upstream_heating_fraction = phys["upstream_heating"]
    spec.h_mult = phys["h_mult"]
    spec.f_mult = phys["f_mult"]
    spec.K_inlet = phys["K_inlet"]
    # Bypass: scale the auto-inferred fraction via CLI-style override
    # We pass bypass_fraction = None and scale after inference, OR
    # set allow_auto_bypass and multiply stream mdot after build.
    op_card = card.operating_points[op_index]
    geom, op, setup = spec_to_engine_inputs(
        spec,
        peaking=spec.power_peaking,
        h_mult=phys["h_mult"],
        f_mult=phys["f_mult"],
        q_prime_scale=q_scale,
        k_inlet=phys["K_inlet"],
        upstream_heating_fraction=phys["upstream_heating"],
        mode="historic",
        op_card_for_bypass=op_card,
        bypass_fraction=None,
    )
    # Scale inferred (or existing) cool streams by bypass_scale
    bs = phys.get("bypass_scale", 1.0)
    if setup.streams and abs(bs - 1.0) > 1e-6:
        # Rescale cool-stream mass; core mass follows from total - sum
        new_streams = []
        for s in setup.streams:
            new_streams.append(dataclasses.replace(s, mdot=s.mdot * bs))
        # Keep total mdot fixed: if scaled streams exceed total, clip
        m_cool = sum(s.mdot for s in new_streams)
        if m_cool >= 0.95 * setup.mdot_total:
            scale = 0.95 * setup.mdot_total / max(m_cool, 1e-12)
            new_streams = [dataclasses.replace(s, mdot=s.mdot * scale) for s in new_streams]
        setup = dataclasses.replace(setup, streams=new_streams)

    core_vol = _CORE_VOL.get(card.id, 0.25)
    fuel = FuelCellParams()
    res = run_engine(
        geom, op, setup,
        core_volume=core_vol, card=card, tag=card.id,
        fuel=fuel, op_index=op_index, bleed=True,
    )
    return {
        "T_exit_K": res.T_fuel_exit_K,
        "T_chamber_K": res.T_chamber_K,
        "P_chamber_MPa": res.P_chamber_Pa / 1e6,
        "Isp_delivered_s": res.Isp_delivered_s,
        "Isp_finseth_s": res.Isp_equiv_s,
        "thrust_kN": res.thrust_kN,
        "T_fuel_max_K": getattr(res, "T_exit_peak_K", res.T_fuel_exit_K),
        "tag": res.tag,
    }


def predict_all(
    observations: List[CardObservation],
    phys: Dict[str, float],
) -> List[Dict[str, float]]:
    """Forward model for every observation card."""
    preds = []
    for ob in observations:
        try:
            p = predict_card(ob.card, phys)
            p["card_id"] = ob.card_id
            p["weight"] = ob.weight
            preds.append(p)
        except Exception as e:
            preds.append({
                "card_id": ob.card_id, "weight": ob.weight,
                "error": str(e),
                "T_exit_K": np.nan, "T_chamber_K": np.nan, "P_chamber_MPa": np.nan,
            })
    return preds
