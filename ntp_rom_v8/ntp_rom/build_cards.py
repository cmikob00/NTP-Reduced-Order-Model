#!/usr/bin/env python3
"""
Regenerates ntp_rom/cards/*.json from Finseth (1991), "Overview of Rover Engine
Tests" (NASA CR-184270), with every unit conversion visible.  Edit HERE (or the
JSON) and re-run; keep the 'source' tags honest.

  reported  : printed in the text / table / state-point schematic
  derived   : arithmetic on reported numbers
  digitized : read off a figure
  assumed   : not in Finseth (verify against primary reports before trusting)
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ntp_rom.test_cards import (TestCard, GeometryCard, MaterialsCard, OperatingPointCard,
                                Uncertainty as U, StreamCard, CARD_DIR)

LB = 0.45359237            # kg per lbm
R2K = 5.0 / 9.0            # degR -> K
PSI = 6894.757293          # Pa per psi
KG = lambda lb_s: lb_s * LB
K = lambda degR: degR * R2K


# ---------------------------------------------------------------------------
# Pewee-1
# ---------------------------------------------------------------------------
def pewee():
    ref = "Finseth, NASA-CR-184270 (1991): Pewee-1 text, Fig. 37 state point, Table C-1"
    # ---- design state point (Fig. 37, 507 MW) ----
    T_ci = K(230)
    streams_design = [
        StreamCard("tie rod (single-pass support/ZrH cooling)", KG(10.0), K(50), K(469),
                   "reported", "split upstream of reactor; discharges into nozzle chamber"),
        StreamCard("slat", KG(2.84), T_ci, K(469), "reported", "core-periphery flow"),
        StreamCard("annulus", KG(1.18), T_ci, K(345), "reported", "core-periphery flow"),
        StreamCard("MI", KG(0.24), T_ci, K(418), "reported", ""),
    ]
    design = OperatingPointCard(
        name="design state point (Fig. 37)",
        power_MW=U(507.0, 10.0, source="reported", notes="'POWER ~ 507 MW' on state point"),
        mdot_kg_s=U(KG(41.0), 0.2, source="derived", notes="41.0 lb/s = 18.6 kg/s total hydrogen"),
        chamber_pressure_Pa=U(621 * PSI, 0.05e6, source="derived", notes="621 psia (4275 kPa in text)"),
        core_inlet_pressure_Pa=U(806 * PSI, 0.05e6, source="derived", notes="806 psia"),
        T_core_inlet_K=U(T_ci, 5.0, source="derived", notes="230 R"),
        T_exit_gas_K=U(K(4600), 25.0, source="derived", notes="fuel exit, core stream, 4600 R = 2556 K"),
        T_chamber_K=U(K(3306), 25.0, source="derived", notes="mixed nozzle chamber, 3306 R (text: 1833 K)"),
        duration_s=2400.0,
        streams=streams_design,
        extras={"core_stream_mdot_kg_s": KG(26.74),
                "note": "core 26.74 + tie 10.0 + slat 2.84 + annulus 1.18 + MI 0.24 = 41.0 lb/s"})
    # ---- achieved average (Table C-1) ----
    scale = 18.8 / KG(41.0)
    achieved = OperatingPointCard(
        name="achieved average, 3 starts (Table C-1)",
        power_MW=U(503.0, 15.0, source="reported"),
        mdot_kg_s=U(18.8, 0.3, source="reported"),
        chamber_pressure_Pa=U(4344e3, 0.1e6, source="reported"),
        core_inlet_pressure_Pa=U(806 * PSI, 0.1e6, source="assumed", notes="design value reused"),
        T_core_inlet_K=U(T_ci, 5.0, source="assumed", notes="design value reused"),
        T_exit_gas_K=U(2539.0, 30.0, source="reported", notes="avg fuel exit"),
        T_exit_peak_K=U(2750.0, 30.0, source="reported", notes="PEAK fuel-exit gas (not solid fuel)"),
        T_chamber_K=U(1803.0, 30.0, source="reported", notes="avg propellant, chamber"),
        Isp_s=U(865.0, 5.0, source="reported", notes="'ideal vacuum', 901 s at the 2750 K peak"),
        duration_s=2400.0,
        streams=[StreamCard(s.name, s.mdot_kg_s * scale, s.T_in_K, s.T_out_K, "assumed",
                            "design-point stream, flow scaled to 18.8 kg/s total")
                 for s in streams_design],
        extras={"core_stream_mdot_kg_s_assumed": KG(26.74) * scale})
    design.Isp_s = U(865.0, 5.0, source="reported", notes="Table C-1 ideal vacuum Isp (avg run)")
    return TestCard(
        id="pewee-1", name="Pewee-1", program="Rover", test_date="1968-11/12",
        reference=ref, page_or_section="Pewee 1 section; Fig. 37; Table C-1; App. D p. D-50",
        geometry=GeometryCard(
            core_diameter_m=0.5334, n_fuel_elements=402, n_channels_total=390 * 19 + 12 * 12,
            n_channels_per_element=19, element_flat_to_flat_m=0.01905,
            channel_Dh_m=0.00279, heated_length_m=0.889,
            extras={"notes": "390 nineteen-hole + 12 twelve-hole elements (reported); channel 0.279 cm "
                             "(reported); flat-to-flat 1.905 cm is the Rover-standard hex (assumed for Pewee); "
                             "heated length 88.9 cm ASSUMED (35 in core class) -- not stated for Pewee"}),
        materials=MaterialsCard(
            fuel_form="graphite composite", coating="NbC (some ZrC), Mo overcoat",
            moderator="ZrH sleeves around tie rods", reflector="Be", enrichment_wt_pct=93.0,
            notes="critical mass 36.4 kg U (reported); enrichment 93% ASSUMED"),
        operating_points=[design, achieved],
        notes="Single-pass tie-rod cooling: 24% of the flow bypasses the fuel and joins the chamber, so "
              "chamber T (1837 K) << fuel exit T (2556 K).  Finseth: 'no attempt was made to maximize "
              "specific impulse'.",
        data_quality="high", extras={})


# ---------------------------------------------------------------------------
# NRX-A6
# ---------------------------------------------------------------------------
def nrx_a6():
    ref = "Finseth, NASA-CR-184270 (1991): NRX A6 text; App. D Fig. D-78..D-83; Table C-1"
    hold = OperatingPointCard(
        name="62-minute full-power hold (text)",
        power_MW=U(1130.0, 20.0, source="reported",
                   notes="'1130 MW thermal' (1125 MW lower bound; neutronic power 1250 MW)"),
        mdot_kg_s=U(32.7, 0.3, source="reported", notes="72.0 lb/s"),
        chamber_pressure_Pa=U(4089e3, 0.1e6, source="reported", notes="593 psia"),
        T_chamber_K=U(2300.0, 40.0, source="reported",
                      notes="4140 R nominal; CALCULATED from cluster exit gas temperature; Finseth notes it "
                            "read low (gas stratification near the wall thermocouples); >= 2278 K for 62 min"),
        T_exit_gas_K=U(K(4450), 60.0, source="digitized",
                       notes="Fig. D-82 flow-weighted average fuel exit gas, ~4450 R (curve spans ~4450-4600 R)"),
        core_inlet_pressure_Pa=U(4.96e6, 0.4e6, source="assumed",
                                 notes="NOT in Finseth; carried over from the previous card -- verify"),
        T_core_inlet_K=U(128.0, 10.0, source="assumed", notes="NOT in Finseth for A6; Pewee value"),
        duration_s=3720.0,
        Isp_s=U(869.0, 5.0, source="reported", notes="Table C-1 ideal vacuum Isp (avg)"),
        extras={"note": "No stream breakdown for A6 in Finseth; chamber T < fuel exit T implies a cooler "
                        "stream joins the chamber (tie tubes, periphery)."})
    avg = OperatingPointCard(
        name="Table C-1 averages (2 starts)",
        power_MW=U(1199.0, 40.0, source="reported",
                   notes="avg full power per Table C-1 (differs from the 1130 MW text value: Finseth warns "
                         "tables are approximate)"),
        mdot_kg_s=U(32.7, 0.3, source="reported"),
        chamber_pressure_Pa=U(4151e3, 0.1e6, source="reported"),
        T_chamber_K=U(2406.0, 40.0, source="reported"),
        T_exit_gas_K=U(2558.0, 40.0, source="reported"),
        core_inlet_pressure_Pa=U(4.96e6, 0.4e6, source="assumed"),
        T_core_inlet_K=U(128.0, 10.0, source="assumed"),
        Isp_s=U(869.0, 5.0, source="reported"),
        duration_s=3623.0)
    return TestCard(
        id="nrx-a6", name="NRX-A6", program="NERVA", test_date="1967-12-15",
        reference=ref, page_or_section="NRX A6 section; App. D pp. D-95..D-101; Table C-1",
        geometry=GeometryCard(
            n_fuel_elements=1620, n_channels_per_element=19, element_flat_to_flat_m=0.01905,
            channel_Dh_m=0.0025, heated_length_m=1.32, core_length_m=1.32,
            extras={"notes": "ALL ASSUMED / unverified: element count 1620 (carried over), 19 holes, 2.5 mm "
                             "channels, 132 cm length (Finseth gives 132 cm for Phoebus-1B/NERVA-class "
                             "elements; the previous card used 0.89 m).  Verify against the A6 report."}),
        materials=MaterialsCard(fuel_form="graphite composite", coating="NbC + Mo overcoat",
                                moderator="graphite/none", reflector="Be", enrichment_wt_pct=93.0,
                                notes="enrichment ASSUMED"),
        operating_points=[hold, avg],
        notes="Longest continuous full-power run (62 min >= 2278 K). 14 fuel-loading zones (23.9-132.4 g/element) "
              "flatten the axial/radial power distribution.",
        data_quality="medium", extras={})


# ---------------------------------------------------------------------------
# Phoebus-2A  (highest power, regenerative two-pass tie-tube)
# ---------------------------------------------------------------------------
def phoebus_2a():
    ref = ("Finseth, NASA-CR-184270 (1991): Phoebus 2A text (pp. 70-77); "
           "Table C-1; Fig. 36 size comparison")
    full = OperatingPointCard(
        name="full-power hold (26 Jun 1968)",
        power_MW=U(4082.0, 50.0, source="reported",
                   notes="Peak thermal power achieved; design target was 5000 MW. "
                         "Clamp-band temperature limit prevented higher power."),
        mdot_kg_s=U(118.8, 1.0, source="reported",
                    notes="262 lb/s total; Table C-1 lists 119.0 kg/s average."),
        chamber_pressure_Pa=U(3827e3, 0.1e6, source="reported",
                              notes="Table C-1 value (≈555 psia)."),
        T_exit_gas_K=U(2256.0, 30.0, source="reported",
                       notes="Chamber temperature 2256 K (4060 R). Design target 2500 K."),
        T_chamber_K=U(2256.0, 30.0, source="reported",
                      notes="Same as fuel-exit average (regenerative tie-tube flow returns "
                            "upstream of fuel, so chamber ≈ fuel exit)."),
        duration_s=744.0,
        Isp_s=U(821.0, 5.0, source="reported",
                notes="Table C-1 ideal vacuum Isp (based on fuel-exit temperature)."),
        extras={"note": "Two-pass regenerative tie-tube cooling eliminates the large cold "
                        "bypass that depressed chamber temperature in single-pass designs "
                        "(Pewee, earlier NRX). Highest power ever achieved by a gas-cooled reactor."})
    avg = OperatingPointCard(
        name="Table C-1 average (4 starts)",
        power_MW=U(4082.0, 50.0, source="reported"),
        mdot_kg_s=U(119.0, 1.0, source="reported"),
        chamber_pressure_Pa=U(3827e3, 0.1e6, source="reported"),
        T_exit_gas_K=U(2256.0, 30.0, source="reported"),
        T_chamber_K=U(2256.0, 30.0, source="reported"),
        duration_s=744.0,
        Isp_s=U(821.0, 5.0, source="reported"))
    return TestCard(
        id="phoebus-2a", name="Phoebus-2A", program="Rover", test_date="1968-06/07",
        reference=ref, page_or_section="PHOEBUS 2A section; Table C-1; App. D pp. D-46 ff.",
        geometry=GeometryCard(
            core_diameter_m=1.397, core_length_m=1.32, n_fuel_elements=4789,
            n_channels_per_element=19, element_flat_to_flat_m=0.01905,
            channel_Dh_m=0.00279, heated_length_m=1.32,
            extras={"notes": "Core diameter 55 in (139.7 cm) reported. Channel diameter increased "
                             "from 0.254 cm to 0.279 cm relative to Phoebus-1B/NRX class. "
                             "Regeneratively cooled (two-pass) metallic tie-tube support "
                             "(≈10 % of flow returns to core inlet). Element count 4789 reported."}),
        materials=MaterialsCard(
            fuel_form="graphite composite (pyrolytic-carbon coated UC2 beads)",
            coating="NbC (tapered) + Mo overcoat",
            moderator="graphite", reflector="Be", enrichment_wt_pct=93.0,
            notes="Enrichment assumed (standard Rover practice). Experimental coating "
                  "variants (NbBr5, CH4 process, duplex) included."),
        operating_points=[full, avg],
        notes="Highest-power Rover reactor. Regenerative (two-pass) tie-tube cooling is the key "
              "architectural difference from Pewee/NRX. Design point was 5000 MW / 2500 K; thermal "
              "limit on clamp-band segments limited the run to 4082 MW / 2256 K. Four starts total.",
        data_quality="high", extras={})


# ---------------------------------------------------------------------------
# Phoebus-1B  (single-pass still; Mo overcoat experiment)
# ---------------------------------------------------------------------------
def phoebus_1b():
    ref = "Finseth, NASA-CR-184270 (1991): Phoebus 1B text (pp. 67-69); Table C-1"
    full = OperatingPointCard(
        name="full-power hold (23 Feb 1967)",
        power_MW=U(1450.0, 30.0, source="reported",
                   notes="Peak power; average full-power ≈1290 MW (Table C-1)."),
        mdot_kg_s=U(38.1, 0.5, source="reported", notes="Table C-1."),
        chamber_pressure_Pa=U(5075e3, 0.1e6, source="reported",
                              notes="Table C-1 (≈736 psia)."),
        T_exit_gas_K=U(2244.0, 30.0, source="reported",
                       notes="Peak fuel-exit gas 2244 K (4400 R). Design target 2500 K."),
        T_chamber_K=U(2094.0, 30.0, source="reported",
                      notes="Table C-1 average chamber temperature. Single-pass tie-rod cooling "
                            "still present (cold bypass depresses chamber T relative to fuel exit)."),
        duration_s=1800.0,
        Isp_s=U(825.0, 5.0, source="reported",
                notes="Table C-1 ideal vacuum Isp (avg); peak 851 s."),
        extras={"note": "30 min above 1250 MW. Single-pass tie-rod cooling still used "
                        "(chamber T << fuel-exit T). Mo overcoat + external NbC coating experiments."})
    return TestCard(
        id="phoebus-1b", name="Phoebus-1B", program="Rover", test_date="1967-02",
        reference=ref, page_or_section="PHOEBUS 1B section; Table C-1; App. D pp. D-41 ff.",
        geometry=GeometryCard(
            core_diameter_m=0.889, core_length_m=1.32, n_fuel_elements=1498,
            n_channels_per_element=19, element_flat_to_flat_m=0.01905,
            channel_Dh_m=0.00254, heated_length_m=1.32,
            extras={"notes": "Core diameter 35 in class (same as NRX/Phoebus-1A). 1498 elements reported. "
                             "49 experimental elements had reamed 0.279 cm channels (Phoebus-2A precursor). "
                             "Unloaded graphite tips (2.54 cm) glued to hot ends."}),
        materials=MaterialsCard(
            fuel_form="graphite composite (pyrolytic-carbon coated UC2)",
            coating="NbC (≈50–90 g) + Mo overcoat (≈2 g)",
            moderator="graphite", reflector="Be", enrichment_wt_pct=93.0,
            notes="Enrichment assumed. External NbC coating experiment on some elements; "
                  "mid-band Mo overcoat to mitigate mid-range corrosion."),
        operating_points=[full],
        notes="Important intermediate step between Phoebus-1A and Phoebus-2A. Demonstrated higher "
              "power density (≈1 MW/element) and improved corrosion resistance with Mo overcoat. "
              "Still single-pass tie-rod architecture.",
        data_quality="high", extras={})


# ---------------------------------------------------------------------------
# NRX-A5  (last NRX with inner graphite reflector)
# ---------------------------------------------------------------------------
def nrx_a5():
    ref = "Finseth, NASA-CR-184270 (1991): NRX A5 text (pp. 103-107); Table C-1"
    acc = OperatingPointCard(
        name="accumulated full-power (2 starts)",
        power_MW=U(1120.0, 30.0, source="reported",
                   notes="Table C-1 average 1120 MW; individual runs ≈1080–1120 MW."),
        mdot_kg_s=U(32.6, 0.5, source="reported", notes="Table C-1."),
        chamber_pressure_Pa=U(4047e3, 0.1e6, source="reported",
                              notes="Table C-1 (>2400 kPa)."),
        T_exit_gas_K=U(2287.0, 40.0, source="reported",
                       notes="Table C-1 fuel-exit average."),
        T_chamber_K=U(2222.0, 40.0, source="reported",
                      notes="Accumulated 22.4 min ≥ 2222 K (4000 R); 30.1 min ≥ 2056 K (3700 R)."),
        duration_s=1740.0,
        Isp_s=U(841.0, 10.0, source="reported",
                notes="Table C-1 lower bound (>841 s)."),
        extras={"note": "Two full-power runs (15.5 min + 14.5 min). Terminated by reactivity loss "
                        "(control-drum position limit of 145° = 2.2 $ corrosion loss). "
                        "Fixed-drum startup from low power demonstrated."})
    return TestCard(
        id="nrx-a5", name="NRX-A5", program="NERVA", test_date="1966-06",
        reference=ref, page_or_section="NRX A5 section; Table C-1; App. D pp. D-90 ff.",
        geometry=GeometryCard(
            n_fuel_elements=1584, n_channels_per_element=19, element_flat_to_flat_m=0.01905,
            channel_Dh_m=0.00254, heated_length_m=1.32, core_length_m=1.32,
            extras={"notes": "Element count 1584 reported. Two rows of peripheral elements externally "
                             "NbC-coated (vs one row on NRX/EST). Same 35-in class core as earlier NRX. "
                             "Nozzle expansion ratio 10:1."}),
        materials=MaterialsCard(
            fuel_form="graphite composite",
            coating="NbC (Y-12 and WAFF production) + limited Mo overcoat experiment",
            moderator="graphite", reflector="Be (inner graphite reflector still present)",
            enrichment_wt_pct=93.0,
            notes="Enrichment assumed. Y-12 elements substantially out-performed WAFF elements "
                  "(mass loss 16 g vs 37 g; breakage 9.7 % vs 70 %)."),
        operating_points=[acc],
        notes="Last NRX reactor that still used the inner graphite reflector. Important data point "
              "for corrosion rate vs NRX-A6 (which eliminated the inner reflector and added Mo "
              "overcoat + tighter dimensional control).",
        data_quality="high", extras={})


# ---------------------------------------------------------------------------
# XE-Prime  (flight-like close-coupled hot-bleed engine)
# ---------------------------------------------------------------------------
def xe_prime():
    ref = "Finseth, NASA-CR-184270 (1991): XE-PRIME text (pp. 112-127); Table C-1"
    avg = OperatingPointCard(
        name="Table C-1 average (28 starts)",
        power_MW=U(1137.0, 40.0, source="reported",
                   notes="Table C-1 average full power."),
        mdot_kg_s=U(32.8, 0.5, source="reported", notes="Table C-1."),
        chamber_pressure_Pa=U(3806e3, 0.1e6, source="reported",
                              notes="Table C-1 (>2400 kPa); engine rating 3861 kPa (560 psia)."),
        T_exit_gas_K=U(2267.0, 40.0, source="reported",
                       notes="Table C-1; engine rating 2272 K (4090 R)."),
        T_chamber_K=U(2267.0, 40.0, source="reported"),
        duration_s=1680.0,
        Isp_s=U(841.0, 10.0, source="reported",
                notes="Table C-1 lower bound (>841 s)."),
        extras={"note": "28 separate startups. Demonstrated hot-bleed bootstrap, multiple restart "
                        "capability, and flight-type close-coupled propellant feed system. "
                        "Longest cumulative operation of any NERVA engine system."})
    return TestCard(
        id="xe-prime", name="XE-Prime", program="NERVA",
        test_date="1968-12 to 1969-09",
        reference=ref, page_or_section="XE-PRIME section; Table C-1; App. D pp. D-102 ff.",
        geometry=GeometryCard(
            n_channels_per_element=19, element_flat_to_flat_m=0.01905,
            channel_Dh_m=0.00254, heated_length_m=1.32, core_length_m=1.32,
            extras={"notes": "Flight-type close-coupled engine configuration (hot-bleed cycle). "
                             "Used NRX-A5 type fuel. Exact element count not stated in Finseth "
                             "summary; geometry otherwise NRX-class."}),
        materials=MaterialsCard(
            fuel_form="graphite composite (NRX-A5 type)", coating="NbC",
            moderator="graphite", reflector="Be", enrichment_wt_pct=93.0,
            notes="Enrichment assumed. Hot-bleed bootstrap cycle demonstrated in flight-like arrangement."),
        operating_points=[avg],
        notes="Closest approach to a flight engine configuration in the entire Rover/NERVA program. "
              "Engine rating 1140 MW / 560 psia / 4090 R. Extensive restart and control-mode testing.",
        data_quality="medium-high", extras={})


# ---------------------------------------------------------------------------
# KIWI-B4E  (first coated-particle fuel + deliberate restart)
# ---------------------------------------------------------------------------
def kiwi_b4e():
    ref = "Finseth, NASA-CR-184270 (1991): KIWI B4E text (pp. 53-58); Table C-1"
    avg = OperatingPointCard(
        name="Table C-1 average (2 starts)",
        power_MW=U(937.0, 20.0, source="reported"),
        mdot_kg_s=U(31.0, 0.5, source="reported"),
        chamber_pressure_Pa=U(3427e3, 0.1e6, source="reported", notes="Table C-1."),
        T_exit_gas_K=U(1972.0, 40.0, source="reported",
                       notes="Table C-1 chamber/exit average."),
        T_chamber_K=U(1972.0, 40.0, source="reported"),
        duration_s=480.0,
        Isp_s=U(834.0, 5.0, source="reported", notes="Table C-1."))
    return TestCard(
        id="kiwi-b4e", name="KIWI-B4E", program="Rover", test_date="1964-08/09",
        reference=ref, page_or_section="KIWI B4E section; Table C-1",
        geometry=GeometryCard(
            n_channels_per_element=19, element_flat_to_flat_m=0.01905,
            channel_Dh_m=0.00254, heated_length_m=1.32, core_length_m=1.32,
            extras={"notes": "First reactor to use pyrolytic-graphite-coated UC2 particles "
                             "(solved the UO2 back-reaction problem). 10 different uranium "
                             "loadings for radial power flattening. Restart demonstrated after "
                             "first full-power run."}),
        materials=MaterialsCard(
            fuel_form="graphite composite (pyrolytic-C coated UC2 particles, 50–150 µm)",
            coating="NbC (tube-cladding process, ≈0.005 cm)",
            moderator="graphite", reflector="Be", enrichment_wt_pct=93.0,
            notes="Enrichment assumed. First successful coated-particle fuel."),
        operating_points=[avg],
        notes="Key technology milestone: first successful coated-particle fuel and first deliberate "
              "restart of a full-power nuclear rocket reactor. Vibration problems of KIWI-B4A solved.",
        data_quality="medium", extras={})


# ---------------------------------------------------------------------------
# Registry & main
# ---------------------------------------------------------------------------
CARD_BUILDERS = {
    "pewee-1":   pewee,
    "nrx-a6":    nrx_a6,
    "phoebus-2a": phoebus_2a,
    "phoebus-1b": phoebus_1b,
    "nrx-a5":    nrx_a5,
    "xe-prime":  xe_prime,
    "kiwi-b4e":  kiwi_b4e,
}


if __name__ == "__main__":
    CARD_DIR.mkdir(exist_ok=True)
    targets = sys.argv[1:] if len(sys.argv) > 1 else list(CARD_BUILDERS)
    for key in targets:
        if key not in CARD_BUILDERS:
            print(f"unknown card '{key}'; known: {sorted(CARD_BUILDERS)}")
            sys.exit(1)
        c = CARD_BUILDERS[key]()
        out = CARD_DIR / f"{c.id}.json"
        c.save_json(out)
        print("wrote", out)
