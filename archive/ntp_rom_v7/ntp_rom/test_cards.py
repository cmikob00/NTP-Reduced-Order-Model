"""Standardized Rover / NERVA test-card schema (with real literature numbers)."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import json
from pathlib import Path


@dataclass
class Uncertainty:
    value: float
    sigma: Optional[float] = None
    plus: Optional[float] = None
    minus: Optional[float] = None
    source: str = "reported"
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
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MaterialsCard:
    fuel_form: str = ""
    coating: str = ""
    moderator: str = ""
    reflector: str = ""
    enrichment_wt_pct: Optional[float] = None
    notes: str = ""


@dataclass
class OperatingPointCard:
    name: str
    power_MW: Uncertainty
    mdot_kg_s: Optional[Uncertainty] = None
    chamber_pressure_Pa: Optional[Uncertainty] = None
    core_inlet_pressure_Pa: Optional[Uncertainty] = None
    T_exit_gas_K: Optional[Uncertainty] = None
    T_fuel_max_K: Optional[Uncertainty] = None
    T_core_inlet_K: Optional[Uncertainty] = None
    duration_s: Optional[float] = None
    Isp_s: Optional[Uncertainty] = None
    thrust_N: Optional[Uncertainty] = None
    extras: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TestCard:
    id: str
    name: str
    program: str = "Rover/NERVA"
    test_date: str = ""
    reference: str = ""
    page_or_section: str = ""
    geometry: GeometryCard = field(default_factory=GeometryCard)
    materials: MaterialsCard = field(default_factory=MaterialsCard)
    operating_points: List[OperatingPointCard] = field(default_factory=list)
    notes: str = ""
    data_quality: str = "medium"
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "TestCard":
        geom = GeometryCard(**{k: v for k, v in d.get("geometry", {}).items() if k in GeometryCard.__dataclass_fields__})
        mat = MaterialsCard(**{k: v for k, v in d.get("materials", {}).items() if k in MaterialsCard.__dataclass_fields__})
        ops = []
        for op in d.get("operating_points", []):
            def U(key):
                raw = op.get(key)
                if raw is None:
                    return None
                if isinstance(raw, dict):
                    return Uncertainty(**{k: v for k, v in raw.items() if k in Uncertainty.__dataclass_fields__})
                return Uncertainty(value=float(raw))
            ops.append(OperatingPointCard(
                name=op["name"],
                power_MW=U("power_MW"),
                mdot_kg_s=U("mdot_kg_s"),
                chamber_pressure_Pa=U("chamber_pressure_Pa"),
                core_inlet_pressure_Pa=U("core_inlet_pressure_Pa"),
                T_exit_gas_K=U("T_exit_gas_K"),
                T_fuel_max_K=U("T_fuel_max_K"),
                T_core_inlet_K=U("T_core_inlet_K"),
                duration_s=op.get("duration_s"),
                Isp_s=U("Isp_s"),
                thrust_N=U("thrust_N"),
                extras=op.get("extras", {}),
            ))
        return cls(
            id=d["id"], name=d["name"],
            program=d.get("program", "Rover/NERVA"),
            test_date=d.get("test_date", ""),
            reference=d.get("reference", ""),
            page_or_section=d.get("page_or_section", ""),
            geometry=geom, materials=mat, operating_points=ops,
            notes=d.get("notes", ""), data_quality=d.get("data_quality", "medium"),
            extras=d.get("extras", {}),
        )


def example_pewee_1() -> TestCard:
    """Pewee-1 with literature numbers (Finseth / Darling encyclopedia)."""
    return TestCard(
        id="pewee-1",
        name="Pewee-1",
        program="Rover",
        test_date="1968",
        reference="Finseth NASA-CR-184270; Darling encyclopedia; LA reports",
        geometry=GeometryCard(
            core_diameter_m=0.53,
            core_length_m=1.32,
            n_fuel_elements=402,
            n_channels_per_element=19,
            channel_Dh_m=0.0025,
            heated_length_m=0.89,
        ),
        materials=MaterialsCard(
            fuel_form="graphite composite (coated)",
            coating="NbC / ZrC variants",
            moderator="graphite",
            reflector="Be / graphite",
            enrichment_wt_pct=93.0,
        ),
        operating_points=[
            OperatingPointCard(
                name="full-power hold",
                power_MW=Uncertainty(value=503.0, sigma=10.0, source="reported"),
                mdot_kg_s=Uncertainty(value=18.6, sigma=0.5, source="reported"),
                chamber_pressure_Pa=Uncertainty(value=4.28e6, sigma=0.1e6, source="reported"),
                core_inlet_pressure_Pa=Uncertainty(value=5.56e6, sigma=0.1e6, source="reported"),
                T_exit_gas_K=Uncertainty(value=2556.0, sigma=30.0, source="reported"),
                T_core_inlet_K=Uncertainty(value=128.0, sigma=10.0, source="reported"),
                duration_s=2400.0,
                extras={"peak_fuel_T_K": 2750.0},
            ),
        ],
        notes="Highest power density / exit temperature of the program. ZrC outperformed NbC.",
        data_quality="high",
    )


def example_nrx_a6() -> TestCard:
    """NRX-A6 with literature numbers (Finseth, NERVA tables, Darling)."""
    return TestCard(
        id="nrx-a6",
        name="NRX-A6",
        program="NERVA",
        test_date="1967-12-15",
        reference="Finseth NASA-CR-184270; NRX-A6 test reports; Darling encyclopedia",
        geometry=GeometryCard(
            n_fuel_elements=1620,
            n_channels_per_element=19,
            channel_Dh_m=0.0025,
            heated_length_m=0.89,
            core_length_m=1.32,
        ),
        materials=MaterialsCard(
            fuel_form="graphite composite",
            coating="NbC",
            enrichment_wt_pct=93.0,
        ),
        operating_points=[
            OperatingPointCard(
                name="62-minute full-power",
                power_MW=Uncertainty(value=1125.0, sigma=20.0, source="reported"),
                mdot_kg_s=Uncertainty(value=32.7, sigma=0.5, source="reported"),
                chamber_pressure_Pa=Uncertainty(value=4.09e6, sigma=0.1e6, source="reported"),
                core_inlet_pressure_Pa=Uncertainty(value=4.96e6, sigma=0.1e6, source="reported"),
                T_exit_gas_K=Uncertainty(value=2472.0, sigma=40.0, source="reported"),
                T_core_inlet_K=Uncertainty(value=128.0, sigma=10.0, source="reported"),
                duration_s=3720.0,
                Isp_s=Uncertainty(value=869.0, sigma=20.0, source="reported"),
            ),
        ],
        notes="Longest continuous full-power run of the NRX series. Key thermal-hydraulic validation point.",
        data_quality="high",
    )


# ---------------------------------------------------------------------------
# JSON loading helpers (v2)
# ---------------------------------------------------------------------------
def load_card(path: str | Path) -> TestCard:
    """Load a card from a JSON file written by TestCard.save_json / by hand."""
    return TestCard.from_dict(json.loads(Path(path).read_text()))


def load_cards_from_dir(directory: str | Path) -> List[TestCard]:
    return [load_card(p) for p in sorted(Path(directory).glob("*.json"))]


def predictive_readiness(card: TestCard) -> List[str]:
    """
    List what a card lacks for a *predictive* ROM run (flow, inlet state,
    geometry).  Useful when adding new historic data.
    """
    missing = []
    if not card.operating_points:
        return ["no operating points"]
    op = card.operating_points[0]
    g = card.geometry
    if op.mdot_kg_s is None: missing.append("mdot_kg_s")
    if op.core_inlet_pressure_Pa is None and op.chamber_pressure_Pa is None:
        missing.append("core_inlet_pressure_Pa or chamber_pressure_Pa")
    if op.T_core_inlet_K is None: missing.append("T_core_inlet_K (defaults to 128 K)")
    if g.n_fuel_elements is None: missing.append("n_fuel_elements (defaults to 1000)")
    if g.n_channels_per_element is None: missing.append("n_channels_per_element (defaults to 19)")
    if g.channel_Dh_m is None: missing.append("channel_Dh_m (defaults to 2.5 mm)")
    if g.heated_length_m is None and g.core_length_m is None: missing.append("heated_length_m")
    return missing
