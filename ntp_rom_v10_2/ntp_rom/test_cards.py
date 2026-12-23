"""
Standardized Rover / NERVA test-card schema  (v5)
=================================================
Cards live as JSON in ntp_rom/cards/ (single source of truth); the example_*()
helpers load them.  Every number carries its provenance in Uncertainty.source:
    'reported'   printed in the source text / table
    'derived'    computed from reported numbers (unit conversion, energy balance)
    'digitized'  read from a figure
    'assumed'    NOT in the source: modeller's assumption / estimate (verify!)

DEFINITIONS (important -- these differ between quantities that look alike)
  T_exit_gas_K   FUEL-EXIT gas temperature: flow-weighted mean of the gas leaving
                 the fuel-element (core) channels.   NOT the chamber temperature.
  T_exit_peak_K  peak (hot-channel) fuel-exit gas temperature.  NOT a solid-fuel
                 temperature.
  T_chamber_K    nozzle-chamber (mixed) total temperature, after the core stream
                 has mixed with tie-rod / periphery / support coolant.
  chamber_pressure_Pa  nozzle-chamber pressure.
  Isp_s          Finseth's "ideal vacuum specific impulse": a metric of the
                 FUEL-EXIT temperature only (= 17.17 sqrt(T_exit); see historic.py),
                 not a delivered engine Isp.
  streams        parallel flows that bypass the fuel channels and join the chamber
                 (single-pass tie-rod cooling etc.), from the state-point schematic.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import json
from pathlib import Path

CARD_DIR = Path(__file__).parent / "cards"


@dataclass
class Uncertainty:
    value: float
    sigma: Optional[float] = None
    plus: Optional[float] = None
    minus: Optional[float] = None
    source: str = "reported"
    notes: str = ""
    censored: Optional[str] = None      # v10.1: 'lower' -> true value > value (e.g. Table C-1 ">2400 K")


@dataclass
class StreamCard:
    """A parallel (non-fuel-channel) stream that joins the chamber."""
    name: str
    mdot_kg_s: float
    T_in_K: float
    T_out_K: float
    source: str = "reported"
    notes: str = ""


@dataclass
class GeometryCard:
    core_diameter_m: Optional[float] = None
    core_length_m: Optional[float] = None
    n_fuel_elements: Optional[int] = None
    n_channels_total: Optional[int] = None          # v5: exact count if mixed element types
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
    mdot_kg_s: Optional[Uncertainty] = None              # TOTAL pumped flow
    chamber_pressure_Pa: Optional[Uncertainty] = None
    core_inlet_pressure_Pa: Optional[Uncertainty] = None
    T_exit_gas_K: Optional[Uncertainty] = None           # fuel-exit gas (core stream)
    T_exit_peak_K: Optional[Uncertainty] = None          # peak fuel-exit gas
    T_chamber_K: Optional[Uncertainty] = None            # mixed chamber
    T_fuel_max_K: Optional[Uncertainty] = None           # solid fuel (rarely available)
    T_core_inlet_K: Optional[Uncertainty] = None
    duration_s: Optional[float] = None
    Isp_s: Optional[Uncertainty] = None                  # Finseth 'ideal vacuum' metric
    thrust_N: Optional[Uncertainty] = None
    streams: List[StreamCard] = field(default_factory=list)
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
        gf = GeometryCard.__dataclass_fields__
        geom = GeometryCard(**{k: v for k, v in d.get("geometry", {}).items() if k in gf})
        mf = MaterialsCard.__dataclass_fields__
        mat = MaterialsCard(**{k: v for k, v in d.get("materials", {}).items() if k in mf})
        uf = Uncertainty.__dataclass_fields__
        sf = StreamCard.__dataclass_fields__
        U_KEYS = ["power_MW", "mdot_kg_s", "chamber_pressure_Pa", "core_inlet_pressure_Pa",
                  "T_exit_gas_K", "T_exit_peak_K", "T_chamber_K", "T_fuel_max_K",
                  "T_core_inlet_K", "Isp_s", "thrust_N"]
        ops = []
        for op in d.get("operating_points", []):
            def U(raw):
                if raw is None:
                    return None
                if isinstance(raw, dict):
                    # treat {"value": null, ...} as missing
                    if raw.get("value") is None and "value" in raw:
                        return None
                    return Uncertainty(**{k: v for k, v in raw.items() if k in uf})
                return Uncertainty(value=float(raw))
            kw = {k: U(op.get(k)) for k in U_KEYS}
            ops.append(OperatingPointCard(
                name=op["name"], duration_s=op.get("duration_s"),
                streams=[StreamCard(**{k: v for k, v in s.items() if k in sf})
                         for s in op.get("streams", [])],
                extras=op.get("extras", {}), **kw))
        return cls(
            id=d["id"], name=d["name"], program=d.get("program", "Rover/NERVA"),
            test_date=d.get("test_date", ""), reference=d.get("reference", ""),
            page_or_section=d.get("page_or_section", ""),
            geometry=geom, materials=mat, operating_points=ops,
            notes=d.get("notes", ""), data_quality=d.get("data_quality", "medium"),
            extras=d.get("extras", {}))


def load_card(path: str | Path) -> TestCard:
    """Load a card from a JSON file."""
    return TestCard.from_dict(json.loads(Path(path).read_text()))


def load_cards_from_dir(directory: str | Path = CARD_DIR) -> List[TestCard]:
    return [load_card(p) for p in sorted(Path(directory).glob("*.json"))]


# ---------------------------------------------------------------------------
# Convenience loaders (one per card)
# ---------------------------------------------------------------------------
def example_pewee_1() -> TestCard:
    """Pewee-1: Finseth (1991) state point (Fig. 37) and Table C-1."""
    return load_card(CARD_DIR / "pewee-1.json")


def example_nrx_a6() -> TestCard:
    """NRX-A6: Finseth (1991) text, Fig. D-81/D-82 and Table C-1."""
    return load_card(CARD_DIR / "nrx-a6.json")


def example_phoebus_2a() -> TestCard:
    """Phoebus-2A: highest-power Rover reactor, regenerative two-pass tie-tube."""
    return load_card(CARD_DIR / "phoebus-2a.json")


def example_phoebus_1b() -> TestCard:
    """Phoebus-1B: intermediate step, single-pass, Mo overcoat experiment."""
    return load_card(CARD_DIR / "phoebus-1b.json")


def example_nrx_a5() -> TestCard:
    """NRX-A5: last NRX with inner graphite reflector."""
    return load_card(CARD_DIR / "nrx-a5.json")


def example_xe_prime() -> TestCard:
    """XE-Prime: flight-like close-coupled hot-bleed engine (28 starts)."""
    return load_card(CARD_DIR / "xe-prime.json")


def example_kiwi_b4e() -> TestCard:
    """KIWI-B4E: first coated-particle fuel + deliberate restart."""
    return load_card(CARD_DIR / "kiwi-b4e.json")


def example_phoebus_1a() -> TestCard:
    """Phoebus-1A: first Phoebus-class, 1090 MW / 2444 K exit."""
    return load_card(CARD_DIR / "phoebus-1a.json")


def example_nrx_est() -> TestCard:
    """NRX/EST: first NERVA breadboard engine system (11 starts)."""
    return load_card(CARD_DIR / "nrx-est.json")


def example_rd_0410() -> TestCard:
    """RD-0410 (11B91): Soviet heterogeneous ZrH-moderated carbide NRE."""
    return load_card(CARD_DIR / "rd-0410.json")


def example_nrx_a3() -> TestCard:
    """NRX-A3: early NRX endurance & restart; first substantial full-power run + restart."""
    return load_card(CARD_DIR / "nrx-a3.json")


def example_nrx_a2() -> TestCard:
    """NRX-A2: first NERVA full-power reactor (WANL); short hold, precursor to A3."""
    return load_card(CARD_DIR / "nrx-a2.json")


def example_nf_1() -> TestCard:
    """NF-1 (Nuclear Furnace): last Rover nuclear test; fuels test bed (composite + carbide)."""
    return load_card(CARD_DIR / "nf-1.json")


def example_kiwi_b4d() -> TestCard:
    """KIWI-B4D: vibration-fixed precursor to B4E; first automatic startup, no core vibration."""
    return load_card(CARD_DIR / "kiwi-b4d.json")


# Short-name → loader map used by the driver / CLI
CARD_LOADERS = {
    "pewee":       example_pewee_1,
    "pewee-1":     example_pewee_1,
    "nrx":         example_nrx_a6,      # historical short alias kept for compatibility
    "nrx-a6":      example_nrx_a6,
    "nrx-a5":      example_nrx_a5,
    "nrx-a3":      example_nrx_a3,
    "nrx-a2":      example_nrx_a2,
    "nrx-est":     example_nrx_est,
    "nrx/est":     example_nrx_est,
    "phoebus-2a":  example_phoebus_2a,
    "phoebus2a":   example_phoebus_2a,
    "phoebus-1b":  example_phoebus_1b,
    "phoebus1b":   example_phoebus_1b,
    "phoebus-1a":  example_phoebus_1a,
    "phoebus1a":   example_phoebus_1a,
    "xe-prime":    example_xe_prime,
    "xeprime":     example_xe_prime,
    "xe":          example_xe_prime,
    "kiwi-b4e":    example_kiwi_b4e,
    "kiwi-b4d":    example_kiwi_b4d,
    "kiwi":        example_kiwi_b4e,
    "nf-1":        example_nf_1,
    "nf1":         example_nf_1,
    "nuclear-furnace": example_nf_1,
    "rd-0410":     example_rd_0410,
    "rd0410":      example_rd_0410,
    "11b91":       example_rd_0410,
}


def load_by_name(name: str) -> TestCard:
    """Load a card by any of its short aliases (case-insensitive)."""
    key = name.lower().strip()
    if key not in CARD_LOADERS:
        known = sorted(set(CARD_LOADERS))
        raise KeyError(f"Unknown card '{name}'. Known: {known}")
    return CARD_LOADERS[key]()


def predictive_readiness(card: TestCard) -> List[str]:
    """List what a card lacks for a *predictive* ROM run (flow, inlet state, geometry)."""
    if not card.operating_points:
        return ["no operating points"]
    op = card.operating_points[0]
    g = card.geometry
    missing = []
    if op.mdot_kg_s is None: missing.append("mdot_kg_s")
    if op.core_inlet_pressure_Pa is None and op.chamber_pressure_Pa is None:
        missing.append("core_inlet_pressure_Pa or chamber_pressure_Pa")
    if op.T_core_inlet_K is None: missing.append("T_core_inlet_K (defaults to 128 K)")
    if g.n_fuel_elements is None and g.n_channels_total is None:
        missing.append("n_fuel_elements / n_channels_total (defaults to 1000 x 19)")
    if g.n_channels_per_element is None: missing.append("n_channels_per_element (defaults to 19)")
    if g.channel_Dh_m is None: missing.append("channel_Dh_m (defaults to 2.5 mm)")
    if g.heated_length_m is None and g.core_length_m is None: missing.append("heated_length_m")
    if not op.streams: missing.append("streams (parallel tie-rod/periphery flows; none assumed)")
    return missing
