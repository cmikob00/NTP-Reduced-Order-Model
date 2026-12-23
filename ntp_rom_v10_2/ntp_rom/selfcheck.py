"""
Verification suite  (v10.1)     python run_ntp_rom.py selfcheck
===============================================================
Checks that do NOT involve historic data (verification, not validation):
  1. rxr.py analytic bare-cylinder diffusion eigenvalue (finite-volume solver)
  2. nuclear-data derived quantities (chi sums to 1, xi of H = 1, removal probabilities)
  3. period_solver.py checks on the ANL presets AND on ROM-derived cores
  4. ntp_stability.py class Bode plot (check_against_pdf)
  5. engine energy / mass / momentum conservation on a historic card and the HALEU demo
  6. no-leakage guard: perturbing a card's OBSERVED T_exit, T_chamber and p_chamber
     must not change any ROM input (v9 bug class)
  8. v10.2 radial zoning: U mass conserved, design-state flatness, node
     interpolation of the cross sections vs an exact per-zone evaluation
  7. v10.1 benchmarks: para-H2 real-fluid enthalpy (Leachman EOS values), gamma
     escape vs the exact slab result, and the out-of-core heating of the FY1992
     NERVA-derivative 50 klbf design vs its MCNP component tallies (2.34 %)
"""
from __future__ import annotations
import copy
import numpy as np


def _ok(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")
    return bool(cond)


def main() -> int:
    from .neutronics import check_bare_cylinder
    from .nuclear_data import CHI, xi_of_A, elastic_removal_probability
    from . import kinetics as kin, stability as stab
    from .driver import run_card, run_spec
    from .design_spec import example_haleu_spec, design_spec_from_card
    from .test_cards import load_by_name
    ok = True
    print("1. finite-volume diffusion vs analytic bare cylinder (rxr.py check)")
    k, ka = check_bare_cylinder()
    ok &= _ok("k_FV vs k_analytic", abs(k - ka) / ka < 1e-4, f"({k:.6f} vs {ka:.6f})")

    print("2. nuclear-data derived quantities")
    ok &= _ok("chi sums to 1", abs(CHI.sum() - 1) < 1e-12, f"chi = {CHI.round(4)}")
    ok &= _ok("xi(H) = 1", abs(xi_of_A(1.0) - 1.0) < 1e-12)
    ok &= _ok("xi(C) = 0.158", abs(xi_of_A(12.011) - 0.158) < 2e-3, f"({xi_of_A(12.011):.4f})")
    ok &= _ok("P_remove(H) > P_remove(C) > P_remove(U)",
              elastic_removal_probability(1.008) > elastic_removal_probability(12.0)
              > elastic_removal_probability(238.0))

    print("3. point kinetics (period_solver.py checks)")
    kin.self_checks(verbose=True)

    print("4. stability (ntp_stability.py PDF check)")
    try:
        d = stab.check_against_pdf()
        ok &= _ok("class Bode plot reproduced", True, f"{d}")
    except AssertionError as e:
        ok &= _ok("class Bode plot reproduced", False, str(e))

    print("5. conservation on NRX-A6 and the HALEU demo")
    for label, res in (("nrx-a6", run_card("nrx-a6", want_kinetics=True)),
                       ("haleu demo", run_spec(example_haleu_spec(), want_kinetics=True))):
        bal = [c for c in res.diag.checks if c.kind == "balance"]
        bad = [c.name for c in bal if not c.passed]
        ok &= _ok(f"{label}: {len(bal)} balance checks", not bad, f"failed: {bad}" if bad else "")
        c = kin.core_from_rom(res)
        kin.self_checks([c], verbose=True)

    print("6. no-leakage guard (observables must not reach the inputs)")
    for cid in ("nrx-a6", "kiwi-b4d", "phoebus-1a", "pewee-1", "xe-prime"):
        card = load_by_name(cid)
        s0 = design_spec_from_card(card)
        c2 = copy.deepcopy(card)
        for op in c2.operating_points:
            for k in ("T_exit_gas_K", "T_chamber_K", "chamber_pressure_Pa", "Isp_s"):
                u = getattr(op, k)
                if u is not None:
                    u.value *= 1.37
        s1 = design_spec_from_card(c2)
        d0, d1 = s0.to_dict(), s1.to_dict()
        diff = [k for k in d0 if k not in ("notes", "provenance") and d0[k] != d1[k]]
        ok &= _ok(f"{cid}: spec independent of observables", not diff, f"changed: {diff}" if diff else "")
    ok &= _v101_benchmarks()
    ok &= _v102_zoning()
    print("\nSELF-CHECK " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())


def _v101_benchmarks() -> bool:
    from pathlib import Path
    from .gasprops import gas_state, REAL_FLUID_COLD
    from .design_spec import DesignSpec
    from .driver import run_spec
    ok = True
    print("7. v10.1 benchmarks")
    if REAL_FLUID_COLD:
        # para-H2, 5 MPa: h(300 K) - h(128 K) = 2758 kJ/kg; h(300) - h(30) = 4329 kJ/kg
        # (Leachman et al. 2009 EOS, CoolProp 'ParaHydrogen'); rho(128 K) = 9.22 kg/m3
        d1 = (gas_state(300, 5e6).h - gas_state(128, 5e6).h) / 1e3
        d2 = (gas_state(300, 5e6).h - gas_state(30, 5e6).h) / 1e3
        ok &= _ok("para-H2 dh 128->300 K", abs(d1 - 2758) < 15, f"({d1:.0f} vs 2758 kJ/kg)")
        ok &= _ok("para-H2 dh 30->300 K", abs(d2 - 4329) < 20, f"({d2:.0f} vs 4329 kJ/kg)")
        ok &= _ok("para-H2 rho(128 K, 5 MPa)", abs(gas_state(128, 5e6).rho - 9.22) < 0.05,
                  f"({gas_state(128, 5e6).rho:.3f} vs 9.22 kg/m3)")
    else:
        print("  [SKIP] real-fluid inlet disabled (NTP_ROM_IDEAL_H2=1)")
    f = Path(__file__).resolve().parents[1] / "designs" / "fy92_50klbf_mcnp_benchmark.json"
    if f.exists():
        r = run_spec(DesignSpec.from_json(f))
        e = r.core.energy
        ok &= _ok("FY1992 50 klbf: out-of-core heating into propellant vs MCNP 2.34 %",
                  abs(e.upstream - 0.0234) < 0.010,
                  f"(ROM {e.upstream:.2%}; v10 formula gave ~5 %; lost from engine {e.lost:.2%})")
    return ok


def _v102_zoning() -> bool:
    import dataclasses
    import numpy as np
    from .test_cards import load_by_name
    from .design_spec import design_spec_from_card, choose_calibration_op
    from .driver import build_layout, _neut_params
    from .neutronics import CoreNeutronics
    from .gasprops import gas_state
    print("8. v10.2 radial fuel-loading zoning")
    ok = True
    card = load_by_name("nrx-a6")
    spec = design_spec_from_card(card, choose_calibration_op(card))
    lay = build_layout(spec)
    nm = CoreNeutronics(lay, _neut_params(spec))
    nz = nm.p.n_axial
    T = np.full(nz, 1500.0)
    rho = np.full(nz, gas_state(1500.0, 5e6).rho)
    res = nm.solve(T, T, rho)
    Vc = nm.rad.vol[:nm.nc]
    Vz = np.bincount(nm.zone_of_cell, Vc, nm.Z)
    mass = float(nm.m_zone @ Vz / Vz.sum())
    ok &= _ok("U mass conserved by the loading design", abs(mass - 1.0) < 1e-9, f"(mean multiplier {mass:.12f})")
    spread = float(np.max(np.abs(res.zone_power - 1.0)))
    ok &= _ok("zone power flat at the design state", spread < 0.01,
              f"(max |zone/mean - 1| = {spread:.4f}; F_r core {res.radial_peaking:.3f}; "
              f"loadings {nm.m_zone.min():.2f}-{nm.m_zone.max():.2f} x mean)")
    Tm = lay.T_moderator_K
    k_interp = nm._synthesis(nm._xs_set(T, T, rho, T_mod=Tm), 0.0, 0.0, Tm)[0].k      # control out
    nm.nodes = nm.m_zone.copy()                                    # exact: one node per zone
    nm.C = np.eye(nm.Z)[nm.zone_of_cell]
    k_exact = nm._synthesis(nm._xs_set(T, T, rho, T_mod=Tm), 0.0, 0.0, Tm)[0].k
    ok &= _ok("node interpolation vs exact per-zone cross sections", abs(k_exact - k_interp) < 3e-4,
              f"(dk = {1e5 * (k_exact - k_interp):+.1f} pcm)")
    return ok
