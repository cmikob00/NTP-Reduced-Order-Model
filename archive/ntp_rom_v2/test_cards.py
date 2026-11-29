"""
Standardized Rover / NERVA test-card schema
===========================================
A "test card" is a single, self-contained record of one historic reactor
test (or a well-documented operating point) that can be used as probabilistic
evidence for Bayesian calibration of the reduced-order model.

Design goals
------------
- Human-readable (YAML or JSON) yet easily loaded into Python dataclasses.
- Explicit uncertainty fields so the Bayesian layer can treat data as noisy.
- Provenance (reference, page, notes) so every number can be traced.
- Enough geometry / materials / operating data to drive the ROM, but not so
  much that the card becomes a full CAD reconstruction.
- Support for multiple operating points per reactor (startup, steady, ramp).

Recommended file layout
-----------------------
  data/
    kiwi_b4e.yaml
    pewee_1.yaml
    nrx_a6.yaml
    phoebus_2a.yaml
    ...
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
@dataclass
class Uncertainty:
    """Symmetric or asymmetric uncertainty on a measured / reported quantity."""
    value: float
    sigma: Optional[float] = None          # 1-sigma if known
    plus: Optional[float] = None           # asymmetric +
    minus: Optional[float] = None          # asymmetric -
    source: str = "reported"               # "reported", "estimated", "assumed"
    notes: str = ""


@dataclass
class GeometryCard:
    core_diameter_m: Optional[float] = None
    core_length_m: Optional[float] = None
    n_fuel_elements: Optional[int] = None
    element_flat_to_flat_m: Optional[float] = None
    n_channels_per_element: Optional[int] = None
    channel_Dh_m: Optional[float] = None
    heated_length_m: Optional[float] = None
    # Free-form extras
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MaterialsCard:
    fuel_form: str = ""                    # "graphite composite", "CERMET", ...
    coating: str = ""                      # "NbC", "ZrC", ...
    moderator: str = ""                    # "graphite", "ZrH", "none (fast)", ...
    reflector: str = ""
    enrichment_wt_pct: Optional[float] = None
    # Loading / zoning notes
    notes: str = ""


@dataclass
class OperatingPointCard:
    """One measured or reported steady / quasi-steady point."""
    name: str                              # e.g. "full-power hold #2"
    power_MW: Uncertainty
    mdot_kg_s: Optional[Uncertainty] = None
    chamber_pressure_Pa: Optional[Uncertainty] = None
    T_exit_gas_K: Optional[Uncertainty] = None
    T_fuel_max_K: Optional[Uncertainty] = None
    duration_s: Optional[float] = None
    # Derived / reported performance
    Isp_s: Optional[Uncertainty] = None
    thrust_N: Optional[Uncertainty] = None
    # Any other sensors
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TestCard:
    """Top-level record for one historic test article / campaign."""
    id: str                                # unique slug, e.g. "pewee-1"
    name: str                              # human name
    program: str = "Rover/NERVA"           # or "ANL conceptual", etc.
    test_date: str = ""                    # ISO or free text
    reference: str = ""                    # primary citation (Finseth 1991, ...)
    page_or_section: str = ""
    # Physics description
    geometry: GeometryCard = field(default_factory=GeometryCard)
    materials: MaterialsCard = field(default_factory=MaterialsCard)
    # One or more operating points
    operating_points: List[OperatingPointCard] = field(default_factory=list)
    # Overall notes, caveats, data-quality flags
    notes: str = ""
    data_quality: str = "medium"           # "high", "medium", "low", "reconstructed"
    # Free-form bag for anything else
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "TestCard":
        # Lightweight loader; for production use a proper schema validator
        geom = GeometryCard(**d.get("geometry", {}))
        mat = MaterialsCard(**d.get("materials", {}))
        ops = []
        for op in d.get("operating_points", []):
            # Reconstruct Uncertainty objects
            def U(key):
                raw = op.get(key)
                if raw is None:
                    return None
                if isinstance(raw, dict):
                    return Uncertainty(**raw)
                return Uncertainty(value=float(raw))
            ops.append(
                OperatingPointCard(
                    name=op["name"],
                    power_MW=U("power_MW"),
                    mdot_kg_s=U("mdot_kg_s"),
                    chamber_pressure_Pa=U("chamber_pressure_Pa"),
                    T_exit_gas_K=U("T_exit_gas_K"),
                    T_fuel_max_K=U("T_fuel_max_K"),
                    duration_s=op.get("duration_s"),
                    Isp_s=U("Isp_s"),
                    thrust_N=U("thrust_N"),
                    extras=op.get("extras", {}),
                )
            )
        return cls(
            id=d["id"],
            name=d["name"],
            program=d.get("program", "Rover/NERVA"),
            test_date=d.get("test_date", ""),
            reference=d.get("reference", ""),
            page_or_section=d.get("page_or_section", ""),
            geometry=geom,
            materials=mat,
            operating_points=ops,
            notes=d.get("notes", ""),
            data_quality=d.get("data_quality", "medium"),
            extras=d.get("extras", {}),
        )


# ---------------------------------------------------------------------------
# Example cards (illustrative – numbers should be checked against Finseth)
# ---------------------------------------------------------------------------
def example_pewee_1() -> TestCard:
    """Rough Pewee-1 card for illustration.  Verify every number before use."""
    return TestCard(
        id="pewee-1",
        name="Pewee-1",
        program="Rover",
        test_date="1968",
        reference="Finseth, NASA-CR-184270 (1991); also various LANL reports",
        page_or_section="Pewee section",
        geometry=GeometryCard(
            core_diameter_m=0.53,          # approximate
            core_length_m=1.32,
            n_fuel_elements=402,
            heated_length_m=0.89,
            extras={"notes": "Small high-power-density core for fuel screening"},
        ),
        materials=MaterialsCard(
            fuel_form="graphite composite (coated)",
            coating="NbC / ZrC variants tested",
            moderator="graphite",
            reflector="Be / graphite",
            enrichment_wt_pct=93.0,
            notes="Multiple coating and matrix experiments in the same core",
        ),
        operating_points=[
            OperatingPointCard(
                name="full-power hold",
                power_MW=Uncertainty(value=503.0, sigma=10.0, source="reported"),
                T_exit_gas_K=Uncertainty(value=2550.0, sigma=30.0, source="reported"),
                duration_s=40.0 * 60.0,
                extras={"peak_fuel_T_K": 2750.0},
            ),
        ],
        notes=(
            "Set records for average power density and exit gas temperature. "
            "ZrC coatings outperformed NbC for corrosion. "
            "Numbers above are approximate; consult Finseth + primary test reports "
            "before quantitative calibration."
        ),
        data_quality="medium",
    )


def example_nrx_a6() -> TestCard:
    """Rough NRX-A6 card – important for thermal-hydraulic validation."""
    return TestCard(
        id="nrx-a6",
        name="NRX-A6",
        program="NERVA",
        test_date="1967",
        reference="Finseth, NASA-CR-184270 (1991); NRX-A6 test reports",
        geometry=GeometryCard(
            heated_length_m=0.89,
            extras={"notes": "Full-flow, high-temperature demonstration"},
        ),
        materials=MaterialsCard(
            fuel_form="graphite composite",
            coating="NbC",
            enrichment_wt_pct=93.0,
        ),
        operating_points=[
            OperatingPointCard(
                name="62-minute full-power",
                power_MW=Uncertainty(value=1100.0, sigma=20.0, source="reported"),
                T_exit_gas_K=Uncertainty(value=2400.0, sigma=40.0, source="estimated"),
                duration_s=62.0 * 60.0,
            ),
        ],
        notes="Longest continuous full-power run of the NRX series; key HT validation point.",
        data_quality="high",
    )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def save_example_cards(out_dir: str | Path = "data"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for card in (example_pewee_1(), example_nrx_a6()):
        path = out / f"{card.id}.json"
        card.save_json(path)
        print(f"Wrote {path}")


if __name__ == "__main__":
    save_example_cards()
    print("\nExample Pewee-1 card (dict form):")
    import pprint
    pprint.pprint(example_pewee_1().to_dict())
