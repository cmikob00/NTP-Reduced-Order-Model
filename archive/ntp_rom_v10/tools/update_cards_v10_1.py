"""
v10.1 card corrections and new operating points  (run once; idempotent)
=======================================================================
Every change is traceable to Finseth (1991) NASA-CR-184270 Table C-1 (p. C-2)
or Appendix D (state-point tables and figures).  Each edited field carries a
"v10.1:" note.  Operating points with extras["calibrate"] = True are the ones
the calibration uses; other points stay on the card for reference.

  KIWI-B4E    T_exit 1972 -> 2356 K (card had copied the chamber column)
  Phoebus-2A  T_exit 2256 -> 2283 K (same)
  NRX-A5      T_ch 2222 -> 2287 K (2222 K = "4000 R" hold threshold in the text);
              T_exit ">2400 K" -> censored lower bound; core-inlet p 685 psia (Fig. D-77)
  NRX-A3      T_exit ">2400 K" -> censored
  NRX/EST     T_exit ">2400 K" -> censored; NEW calibration point = EP-III Run 1 trace,
              read at one instant (power, flow, T_ch, Pc mutually consistent)
  XE-Prime    T_exit ">2400 K" -> censored; NEW: 8 steady hold points 204-1137 MW
              (App. D tables, from Aerojet RN-S-0510) with MEASURED core-inlet flow,
              pressure and temperature
  Phoebus-1B  split into Table C-1 AVERAGE (1290 MW) and PEAK (1450 MW) points
  NRX-A6      chamber T flagged as derived from cluster exit T (Fig. D-81)
  Pewee-1     NEW: 7 Table D-1 points 125-503 MW (LA-4217-MS via Finseth App. D)
  NF-1        core inlet 346 K / 4.79 MPa, periphery stream 1.09 lb/s, core-outlet p
              (Table D-2, end of EP-II full-power hold)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
CARDS = HERE / "ntp_rom" / "cards"
LB, PSI = 0.45359237, 6894.757293168
R2K = 1.0 / 1.8


def U(value, sigma=None, source="reported", notes="", censored=None):
    d = {"value": value, "sigma": sigma, "plus": None, "minus": None, "source": source, "notes": notes}
    if censored:
        d["censored"] = censored
    return d


def load(cid):
    return json.loads((CARDS / f"{cid}.json").read_text())


def save(cid, d):
    (CARDS / f"{cid}.json").write_text(json.dumps(d, indent=2))


def note(d, txt):
    if txt not in d.get("notes", ""):
        d["notes"] = (d.get("notes", "") + " | v10.1: " + txt).strip(" |")


def op_by_name(d, prefix):
    for op in d["operating_points"]:
        if op["name"].startswith(prefix):
            return op
    raise KeyError(prefix)


def drop_generated(d):
    d["operating_points"] = [op for op in d["operating_points"]
                             if not op.get("extras", {}).get("v10_1_generated")]
    for op in d["operating_points"]:
        op.setdefault("extras", {}).pop("calibrate", None)


def base_op(name, **kw):
    op = {"name": name, "power_MW": None, "mdot_kg_s": None, "chamber_pressure_Pa": None,
          "core_inlet_pressure_Pa": None, "T_exit_gas_K": None, "T_exit_peak_K": None,
          "T_chamber_K": None, "T_fuel_max_K": None, "T_core_inlet_K": None,
          "duration_s": None, "Isp_s": None, "thrust_N": None, "streams": [],
          "extras": {"v10_1_generated": True, "calibrate": True}}
    op.update(kw)
    return op


# --------------------------------------------------------------------------- simple fixes
def fix_kiwi_b4e():
    d = load("kiwi-b4e")
    for op in d["operating_points"]:
        op["T_exit_gas_K"] = U(2356.0, 40.0, notes="v10.1: Table C-1 average fuel-exit 2356 K "
                               "(v10 card had copied the 1972 K chamber value)")
    note(d, "T_exit corrected to Table C-1 (2356 K).")
    save("kiwi-b4e", d)


def fix_phoebus_2a():
    d = load("phoebus-2a")
    for op in d["operating_points"]:
        op["T_exit_gas_K"] = U(2283.0, 40.0, notes="v10.1: Table C-1 fuel-exit 2283 K "
                               "(v10 card had copied the 2256 K chamber value)")
    note(d, "T_exit corrected to Table C-1 (2283 K).")
    save("phoebus-2a", d)


def fix_nrx_a5():
    d = load("nrx-a5")
    op = d["operating_points"][0]
    op["T_chamber_K"] = U(2287.0, 40.0, notes="v10.1: Table C-1 chamber 2287 K (v10 card's "
                          "2222 K was the '4000 R' hold threshold from the text)")
    op["T_exit_gas_K"] = U(2400.0, 40.0, notes="v10.1: Table C-1 '>2400 K' = lower bound",
                           censored="lower")
    op["core_inlet_pressure_Pa"] = U(685 * PSI, 10 * PSI, "digitized",
                                     "v10.1: Fig. D-77 EP-IV core-inlet ~685 psia (+/-10 psi read)")
    op.setdefault("extras", {})["calibrate"] = True
    note(d, "T_ch, censored T_exit and digitized core-inlet pressure from Table C-1 / Fig. D-77.")
    save("nrx-a5", d)


def fix_nrx_a3():
    d = load("nrx-a3")
    for op in d["operating_points"]:
        op["T_exit_gas_K"] = U(2400.0, 40.0, notes="v10.1: Table C-1 '>2400 K' = lower bound",
                               censored="lower")
    note(d, "T_exit treated as censored (>2400 K).")
    save("nrx-a3", d)


def fix_nrx_a6():
    d = load("nrx-a6")
    for op in d["operating_points"]:
        op.setdefault("extras", {})["T_chamber_derived"] = True
    note(d, "Fig. D-81: chamber temperature was CALCULATED from cluster exit gas temperature, "
            "so only T_exit enters the likelihood (T_ch is not an independent measurement).")
    save("nrx-a6", d)


# --------------------------------------------------------------------------- NRX/EST
def fix_nrx_est():
    d = load("nrx-est")
    drop_generated(d)
    for op in d["operating_points"]:
        op["T_exit_gas_K"] = U(2400.0, 40.0, notes="v10.1: Table C-1 '>2400 K' = lower bound",
                               censored="lower")
    ref = d["operating_points"][0]
    d["operating_points"].append(base_op(
        "EP-III Run 1 trace, one instant (v10.1)",
        power_MW=U(1146.0, 0.05 * 1146.0, "digitized",
                   "App. D EP-III trace 'Linear No. 1' (neutron instrument) ~1146 MW; 5 % sd"),
        mdot_kg_s=U(77.8 * LB, 0.02 * 77.8 * LB, "digitized", "FE-4 flow ~77.8 lb/s at the same time"),
        chamber_pressure_Pa=U(548 * PSI, 10 * PSI, "digitized", "~548 psia at the same time"),
        T_chamber_K=U(4035 * R2K, 40.0, "digitized", "~4035 R at the same time"),
        T_core_inlet_K=ref.get("T_core_inlet_K"),
        extras={"v10_1_generated": True, "calibrate": True,
                "why": "Table C-1 averages mix runs (closure 1.16); this point closes at ~1.01"}))
    note(d, "Calibration uses a time-consistent EP-III Run 1 trace point; Table C-1 average kept "
            "for reference (power/flow/temperature from different times).")
    save("nrx-est", d)


# --------------------------------------------------------------------------- XE-Prime
XE_HOLDS = [  # test, power MW, core-inlet flow lb/s, p_core_in psia, Pc psia, T_core_in R, Tc R
    ("EP-5C 39200", 204, 29.2, 198, 151, 109, 1957),
    ("EP-5C 38630", 284, 32.9, 240, 192, 124, 2388),
    ("EP-8A 57015", 430, 50.4, 368, 298, 130, 2418),
    ("EP-5C 38690", 454, 38.9, 328, 261, 169, 3128),
    ("EP-9A 60550", 589, 38.0, 376, 297, 229, 4075),
    ("EP-5C 38830", 644, 46.6, 426, 337, 198, 3644),
    ("EP-5C 38858", 821, 56.9, 530, 420, 204, 3800),
    ("EP-5C 38935", 1137, 72.4, 694, 553, 220, 4100),
]


def fix_xe_prime():
    d = load("xe-prime")
    drop_generated(d)
    for op in d["operating_points"]:
        op["T_exit_gas_K"] = U(2400.0, 40.0, notes="v10.1: Table C-1 '>2400 K' = lower bound",
                               censored="lower")
    for test, P, m, pin, pc, tin, tc in XE_HOLDS:
        d["operating_points"].append(base_op(
            f"hold point {test} ({P} MW) (v10.1)",
            power_MW=U(float(P), 0.03 * P, "reported", "App. D hold-point table (RN-S-0510)"),
            mdot_kg_s=U(m * LB, 0.02 * m * LB, "reported",
                        "CORE-INLET flow (pump flow minus dome diluent bleed to the turbine)"),
            core_inlet_pressure_Pa=U(pin * PSI, 5 * PSI, "reported", "measured core-inlet pressure"),
            T_core_inlet_K=U(tin * R2K, 3.0, "reported", "measured core-inlet temperature"),
            chamber_pressure_Pa=U(pc * PSI, 5 * PSI, "reported", "nozzle chamber pressure"),
            T_chamber_K=U(tc * R2K, 30.0, "reported", "nozzle chamber temperature"),
            extras={"v10_1_generated": True, "calibrate": True, "test": test,
                    "flow_architecture": "hot bleed (~2.6 % of core flow) taken after the core; "
                                         "dome diluent bleed to the turbine does not enter the core"}))
    note(d, "8 App. D steady hold points (204-1137 MW) with measured core-inlet flow, p and T are "
            "the calibration data; Table C-1 average kept for reference.  Core flow = pump flow "
            "minus the dome diluent bleed (5.42 lb/s at 1137 MW) that goes to the turbine.")
    save("xe-prime", d)


# --------------------------------------------------------------------------- Phoebus-1B
def fix_phoebus_1b():
    d = load("phoebus-1b")
    drop_generated(d)
    ref = d["operating_points"][0]
    d["operating_points"] = [ref]
    ref.setdefault("extras", {})["superseded"] = "v10.1: mixed peak power with average temperatures"
    common = dict(mdot_kg_s=U(38.1, 0.8, "reported", "Table C-1 flow (time not stated)"),
                  T_core_inlet_K=ref.get("T_core_inlet_K"))
    d["operating_points"].append(base_op(
        "Table C-1 AVERAGE (v10.1)", power_MW=U(1290.0, 40.0, "reported", "Table C-1 average"),
        T_chamber_K=U(2094.0, 30.0, "reported", "Table C-1 average"),
        T_exit_gas_K=U(2306.0, 30.0, "reported", "Table C-1 average fuel exit"),
        chamber_pressure_Pa=U(715 * PSI, 20 * PSI, "digitized",
                              "core-exit pressure, mid-hold of the 740->690 psia trace (Fig. D-33)"),
        **common))
    d["operating_points"].append(base_op(
        "Table C-1 PEAK, early hold (v10.1)",
        power_MW=U(1450.0, 40.0, "reported", "Table C-1 peak (start of hold, ~AT-3)"),
        T_chamber_K=U(2244.0, 30.0, "reported", "Table C-1 peak"),
        T_exit_gas_K=U(2456.0, 30.0, "reported", "Table C-1 peak fuel exit"),
        chamber_pressure_Pa=U(5075000.0, 70000.0, "reported",
                              "Table C-1 5075 kPa = 736 psia = CORE-EXIT pressure at the start of hold"),
        **common))
    note(d, "Split into Table C-1 average and peak points (v10 card mixed peak power with average "
            "temperatures).")
    save("phoebus-1b", d)


# --------------------------------------------------------------------------- NF-1
def fix_nf_1():
    d = load("nf-1")
    op = d["operating_points"][0]
    op["power_MW"] = U(44.1, 2.0, "reported", "Table D-2 EP-II AT-12")
    op["mdot_kg_s"] = U(3.60 * LB, 0.03 * 3.60 * LB, "reported",
                        "Table D-2 total H2 = fuel cells 2.41 + periphery 1.09 lb/s")
    op["T_core_inlet_K"] = U(622 * R2K, 5.0, "reported", "Table D-2 core inlet 622 R")
    op["core_inlet_pressure_Pa"] = U(695 * PSI, 5 * PSI, "reported", "Table D-2 core inlet 695 psia")
    op["chamber_pressure_Pa"] = U(468 * PSI, 5 * PSI, "reported",
                                  "Table D-2 CORE-OUTLET pressure 468 psia (no nozzle chamber)")
    op["streams"] = [{"name": "periphery bypass", "mdot_kg_s": 1.09 * LB, "T_in_K": 622 * R2K,
                      "T_out_K": 660 * R2K, "source": "reported",
                      "notes": "Table D-2: periphery flow 1.09 lb/s, exit 660 R"}]
    op.setdefault("extras", {})["calibrate"] = True
    note(d, "Inlet state, periphery stream and core-outlet pressure from Table D-2 (v10 card assumed "
            "a 128 K inlet and no periphery flow).")
    save("nf-1", d)


# --------------------------------------------------------------------------- Pewee-1
PEWEE_D1 = [  # plan, point, total lb/s, moderator lb/s, Pc psia, Tch R, Texit R, power MW
    ("EP-II", "4", 25.90, 5.46, 246.9, 1332, 1785, 124.9),
    ("EP-II", "5", 25.99, 5.82, 305.2, 1992, 2695, 187.8),
    ("EP-II", "7", 29.98, 6.85, 384.9, 2362, 3220, 258.7),
    ("EP-II", "8", 29.99, 7.03, 423.0, 2822, 3865, 312.7),
    ("EP-II", "9", 39.14, 8.98, 541.4, 2720, 3720, 392.5),
    ("EP-II", "10", 39.20, 9.16, 586.2, 3150, 4300, 460.0),
    ("EP-III", "FP1D", 41.52, 10.27, 630.5, 3242, 4540, 503.0),
]


def fix_pewee():
    from ntp_rom.gasprops import gas_state, T_from_enthalpy
    d = load("pewee-1")
    drop_generated(d)
    des = op_by_name(d, "design state point")
    P_d = des["power_MW"]["value"]
    m_d = des["mdot_kg_s"]["value"]
    p_d = des["core_inlet_pressure_Pa"]["value"]
    T_in_d = des["T_core_inlet_K"]["value"]
    st_d = des["streams"]
    tie_d = st_d[0]["mdot_kg_s"]
    T_pump = st_d[0]["T_in_K"]
    Q_d = [s["mdot_kg_s"] * (gas_state(s["T_out_K"], p_d).h - gas_state(s["T_in_K"], p_d).h)
           for s in st_d]
    dh_up_d = gas_state(T_in_d, p_d).h - gas_state(T_pump, p_d).h
    for plan, pt, m_lb, mod_lb, pc, tch, tex, P in PEWEE_D1:
        m, mod = m_lb * LB, mod_lb * LB
        r = (P / m) / (P_d / m_d)                  # specific-power ratio (inputs only)
        p_in = p_d * (m / m_d) * r ** 0.5          # choked-throat scaling, T ~ P/m (inputs only)
        T_in = float(T_from_enthalpy(gas_state(T_pump, p_in).h + dh_up_d * r, p_in))
        others = (m - mod) / (m_d - tie_d)
        streams = []
        for s, Q in zip(st_d, Q_d):
            ms = mod if s is st_d[0] else s["mdot_kg_s"] * others
            Tin_s = T_pump if s is st_d[0] else T_in
            h_out = gas_state(Tin_s, p_in).h + (Q / (P_d * 1e6)) * P * 1e6 / ms
            streams.append({"name": s["name"], "mdot_kg_s": ms, "T_in_K": Tin_s,
                            "T_out_K": float(T_from_enthalpy(h_out, p_in)),
                            "source": "assumed" if s is not st_d[0] else "reported flow / assumed T",
                            "notes": "v10.1: flow " + ("measured (Table D-1 moderator flow)"
                                                       if s is st_d[0] else "scaled with non-moderator flow")
                                     + "; heat = Fig. 37 design share of power x power [ASSUMED]"})
        d["operating_points"].append(base_op(
            f"Table D-1 {plan} {pt} ({P:.0f} MW) (v10.1)",
            power_MW=U(P, 0.03 * P, "reported", "Table D-1 DATUS-calculated power"),
            mdot_kg_s=U(m, 0.02 * m, "reported", "Table D-1 total flow"),
            chamber_pressure_Pa=U(pc * PSI, 8 * PSI, "reported", "Table D-1"),
            T_chamber_K=U(tch * R2K, 30.0, "reported", "Table D-1 chamber"),
            T_exit_gas_K=U(tex * R2K, 30.0, "reported",
                           "Table D-1 fuel-exit (with measured hot-end seal dP flows)"),
            T_core_inlet_K=U(T_in, 0.10 * T_in, "assumed",
                             "v10.1: NOT measured; prior from the Fig. 37 design upstream heating "
                             "scaled by P/mdot (inputs only)"),
            streams=streams,
            extras={"v10_1_generated": True, "calibrate": True,
                    "p_in_prior_Pa": p_in, "T_in_prior_K": T_in,
                    "drum_angle_deg": None,
                    "prior_rule": "p_in = p_design (m/m_d) sqrt((P/m)/(P_d/m_d)); "
                                  "h_in = h(T_pump) + dh_up,design (P/m)/(P_d/m_d)"}))
    note(d, "7 Table D-1 points (125-503 MW) are the calibration data; core-inlet p and T are NOT "
            "measured there and enter as latents with input-scaled priors.")
    save("pewee-1", d)


def main():
    for f in (fix_kiwi_b4e, fix_phoebus_2a, fix_nrx_a5, fix_nrx_a3, fix_nrx_a6, fix_nrx_est,
              fix_xe_prime, fix_phoebus_1b, fix_nf_1, fix_pewee):
        f()
        print("updated", f.__name__[4:])


if __name__ == "__main__":
    main()
