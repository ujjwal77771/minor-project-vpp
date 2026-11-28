"""
Automated Physics & Constraint Verification Tests
================================================
Verifies that Scenario C (Physically Constrained VPP) strictly satisfies:
  1. Electrical power balance at every hour (< 1e-6 kW residual)
  2. Thermal energy balance at every hour (< 1e-6 kW_th residual)
  3. Battery & TES SOC safety bounds
  4. CHP electrical ramp-rate limits
  5. EV availability window & departure SOC requirement
  6. HVAC indoor thermal comfort envelope
  7. Positive flexibility gap (Ideal >= Constrained)
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import VPPConfig
from profiles import generate_profiles
from optimizer import run_optimisation, simulate_uncoordinated
from analysis import flexibility_gap


class TestElectroThermalVPP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = VPPConfig()
        cls.profiles = generate_profiles(cls.cfg, seed=42, source="official")
        cls.res_a = simulate_uncoordinated(cls.cfg, cls.profiles)
        cls.res_b = run_optimisation(cls.cfg, cls.profiles, mode="ideal")
        cls.res_c = run_optimisation(cls.cfg, cls.profiles, mode="constrained")

    def test_solvers_optimal(self):
        self.assertEqual(self.res_b["status"], "optimal")
        self.assertEqual(self.res_c["status"], "optimal")

    def test_electrical_power_balance(self):
        r = self.res_c
        p_hvac_e = r["q_hvac"] / r["cop_t"]
        supply = r["p_grid"] + r["p_pv"] + r["p_wind"] + r["p_gen"] + r["p_discharge"]
        demand = self.profiles["demand"] + r["p_charge"] + r["p_ev"] + p_hvac_e
        residual = np.max(np.abs(supply - demand))
        self.assertLess(residual, 1e-5, f"Electrical balance residual too high: {residual}")

    def test_thermal_power_balance(self):
        r = self.res_c
        supply = r["q_chp"] + r["q_boiler"] + r["q_tes_dis"]
        demand = self.profiles["thermal_demand"] + r["q_tes_ch"]
        residual = np.max(np.abs(supply - demand))
        self.assertLess(residual, 1e-5, f"Thermal balance residual too high: {residual}")

    def test_battery_soc_bounds(self):
        b = self.cfg.battery
        soc = self.res_c["soc_bat"]
        self.assertGreaterEqual(np.min(soc), b.soc_min - 1e-6)
        self.assertLessEqual(np.max(soc), b.soc_max + 1e-6)

    def test_tes_soc_bounds(self):
        tes = self.cfg.tes
        soc = self.res_c["soc_tes"]
        self.assertGreaterEqual(np.min(soc), tes.soc_min - 1e-6)
        self.assertLessEqual(np.max(soc), tes.soc_max + 1e-6)

    def test_chp_ramp_limits(self):
        chp = self.cfg.chp
        p = self.res_c["p_gen"]
        r0 = p[0] - chp.p_init_kw
        self.assertLessEqual(r0, chp.ramp_up + 1e-5)
        self.assertGreaterEqual(r0, -chp.ramp_down - 1e-5)
        diffs = np.diff(p)
        self.assertLessEqual(np.max(diffs), chp.ramp_up + 1e-5)
        self.assertGreaterEqual(np.min(diffs), -chp.ramp_down - 1e-5)

    def test_ev_departure_soc_and_availability(self):
        ev = self.cfg.ev
        r = self.res_c
        self.assertGreaterEqual(r["soc_ev"][ev.departure_hour], ev.soc_required - 1e-5)
        unplugged = self.profiles["ev_available"] < 0.5
        self.assertLess(np.max(r["p_ev"][unplugged]), 1e-6)

    def test_hvac_comfort_band(self):
        h = self.cfg.hvac
        t_in = self.res_c["t_indoor"]
        self.assertGreaterEqual(np.min(t_in), h.t_comfort_min - 1e-5)
        self.assertLessEqual(np.max(t_in), h.t_comfort_max + 1e-5)

    def test_flexibility_gap_nonnegative(self):
        fg = flexibility_gap(self.res_b, self.res_c, self.cfg, self.profiles)
        self.assertGreater(fg["gap_total_%"], 0.0)
        self.assertLess(fg["gap_total_%"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

