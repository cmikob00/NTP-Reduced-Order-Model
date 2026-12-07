"""
Regression tests (stdlib unittest; run:  python -m unittest discover -s tests -v)

They pin the properties the ROM must keep as it evolves:
  * thermodynamic self-consistency of the gas model
  * conservation laws in every solver (energy, mass, momentum, second law)
  * the Finseth data findings (Isp convention, Table C-1 energy closure,
    Pewee state-point closure) so a regression in properties/cards is caught
  * Pewee / NRX-A6 card predictions stay inside documented tolerances
"""
import os, sys, unittest, dataclasses
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from ntp_rom.gasprops import gas_state, T_from_entropy, T_from_enthalpy, kp_dissociation
from ntp_rom.nozzle import ChamberState, NozzleGeometry, evaluate_nozzle
from ntp_rom.driver import card_to_engine_inputs, run_engine
from ntp_rom.test_cards import example_pewee_1, example_nrx_a6, load_cards_from_dir, predictive_readiness
from ntp_rom.coupled import ParallelStream
from ntp_rom import historic


class TestGasProps(unittest.TestCase):
    def test_cp_matches_numerical_dhdT(self):
        for T, p in [(2500, 4e6), (3200, 1e5), (3500, 1e6)]:
            d = 1.0
            cpn = (gas_state(T + d, p).h - gas_state(T - d, p).h) / (2 * d)
            self.assertAlmostEqual(gas_state(T, p).cp / cpn, 1.0, places=4)

    def test_sound_speed_from_isentrope(self):
        T, p = 2500.0, 4e6
        s0 = gas_state(T, p)
        p2 = p * 1.0005
        r2 = gas_state(T_from_entropy(s0.s, p2), p2).rho
        a_num = np.sqrt((p2 - p) / (r2 - s0.rho))
        self.assertAlmostEqual(s0.a_sound / a_num, 1.0, places=3)

    def test_enthalpy_inversion(self):
        st = gas_state(2100.0, 3e6)
        self.assertAlmostEqual(T_from_enthalpy(st.h, 3e6), 2100.0, places=3)

    def test_dissociation_small_at_ntp_conditions(self):
        self.assertLess(gas_state(2556.0, 4.3e6).alpha, 0.01)
        self.assertGreater(kp_dissociation(3500.0), kp_dissociation(3000.0))


class TestNozzle(unittest.TestCase):
    def test_energy_and_range(self):
        r = evaluate_nozzle(ChamberState(2550.0, 3.5e6, 12.0), NozzleGeometry(100.0, 0.96))
        self.assertLess(abs(r.energy_residual), 1e-9)
        self.assertTrue(850 < r.Isp_ideal_vac < 910)


class TestHistoric(unittest.TestCase):
    def test_isp_is_a_temperature_metric(self):
        m, s, n = historic.isp_coefficient_fit()
        self.assertAlmostEqual(m, 17.17, delta=0.02)
        self.assertLess(s / m, 0.002)
        self.assertGreaterEqual(n, 15)

    def test_table_c1_energy_closure(self):
        m, s, n = historic.energy_closure_summary()
        self.assertTrue(0.93 < m < 0.99, m)
        self.assertLess(s, 0.04)


class TestPewee(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card = example_pewee_1()
        g, o, s = card_to_engine_inputs(cls.card, op_index=0)
        cls.res = run_engine(g, o, s, card=cls.card)

    def test_state_point_energy_closure(self):
        """Finseth Fig. 37: stream enthalpy flux minus pump inlet = ~507 MW (within 2 %)."""
        op = self.card.operating_points[0]
        p = op.chamber_pressure_Pa.value
        T_core, m_core = op.T_exit_gas_K.value, op.mdot_kg_s.value - sum(s.mdot_kg_s for s in op.streams)
        H = m_core * gas_state(T_core, p).h + sum(s.mdot_kg_s * gas_state(s.T_out_K, p).h for s in op.streams)
        Hin = op.mdot_kg_s.value * gas_state(50 * 5 / 9, 1e6).h
        self.assertAlmostEqual((H - Hin) / 1e6 / op.power_MW.value, 1.0, delta=0.02)

    def test_conservation_checks_pass(self):
        self.assertTrue(self.res.diag.all_balance_ok,
                        [c.name for c in self.res.diag.checks if c.kind == "balance" and not c.passed])

    def test_temperatures_match_finseth(self):
        self.assertLess(abs(self.res.residuals["T_exit_K"]), 15.0)
        self.assertLess(abs(self.res.residuals["T_chamber_K"]), 15.0)

    def test_chamber_is_much_cooler_than_fuel_exit(self):
        self.assertGreater(self.res.T_fuel_exit_K - self.res.T_chamber_K, 600.0)
        self.assertLess(self.res.Isp_delivered_s, 0.85 * self.res.Isp_equiv_s)

    def test_energy_balance_is_exact(self):
        c = {x.name: x for x in self.res.diag.checks}
        self.assertLess(abs(c["engine_energy_rel_err"].value), 1e-5)


class TestNRX(unittest.TestCase):
    def test_runs_with_tie_stream_and_conserves(self):
        card = example_nrx_a6()
        g, o, s = card_to_engine_inputs(card, op_index=0)
        s = dataclasses.replace(s, streams=[ParallelStream("tie", 3.9, 28.0, 260.0)])
        o = dataclasses.replace(o, K_inlet=200.0)
        r = run_engine(g, o, s, card=card, op_index=0)
        self.assertTrue(r.diag.all_balance_ok)
        self.assertLess(abs(r.residuals["T_exit_K"]), 60.0)


class TestCards(unittest.TestCase):
    def test_cards_load_and_have_provenance(self):
        cards = load_cards_from_dir()
        self.assertGreaterEqual(len(cards), 2)
        for c in cards:
            for op in c.operating_points:
                self.assertIsNotNone(op.power_MW)
                self.assertIn(op.power_MW.source, ("reported", "derived", "digitized", "assumed"))

    def test_pewee_streams_sum_to_total(self):
        c = example_pewee_1()
        op = c.operating_points[0]
        core = op.extras["core_stream_mdot_kg_s"]
        self.assertAlmostEqual(core + sum(s.mdot_kg_s for s in op.streams), op.mdot_kg_s.value, delta=0.01)

    def test_readiness_flags_missing_streams(self):
        self.assertTrue(any("streams" in m for m in predictive_readiness(example_nrx_a6())))


if __name__ == "__main__":
    unittest.main()
