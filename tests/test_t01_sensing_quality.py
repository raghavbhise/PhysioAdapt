"""T01: Sensing and quality gating acceptance tests (Claims 2, 8, 9)."""

import unittest
import numpy as np

from physioadapt.config import load_config
from physioadapt.quality import qualify
from physioadapt.sensing import convert_thermistor_adc, process_window
from simulation.sensors import synthesize_sensor_window, temp_c_to_thermistor_adc


class TestT01SensingAndQuality(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()

    def test_clean_resting_ppg_recovers_hr_and_spo2(self) -> None:
        rng = np.random.default_rng(42)
        raw, truth = synthesize_sensor_window(
            true_hr_bpm=62.0,
            true_spo2_pct=98.0,
            motion_amp_g=0.01,
            step_hz=0.0,
            skin_temp_c=33.8,
            fault="none",
            config=self.cfg,
            rng=rng,
        )
        est = process_window(raw, self.cfg)
        qm = qualify(est, est["aligned_motion"], self.cfg)

        self.assertTrue(qm["hr_bpm"].valid)
        self.assertAlmostEqual(qm["hr_bpm"].value, truth["true_hr_bpm"], delta=5.0)
        self.assertTrue(qm["spo2_pct"].simulated)
        self.assertTrue(qm["skin_temp_c"].valid)
        self.assertAlmostEqual(qm["skin_temp_c"].value, 33.8, delta=0.6)

    def test_thermistor_beta_conversion_and_open_circuit_rejection(self) -> None:
        s_cfg = self.cfg["sampling"]
        adc_34 = temp_c_to_thermistor_adc(34.0, s_cfg)
        t_val, reason = convert_thermistor_adc(adc_34, s_cfg)
        self.assertEqual(reason, "ok")
        self.assertAlmostEqual(t_val, 34.0, delta=0.05)

        t_open, reason_open = convert_thermistor_adc(4095.0, s_cfg)
        self.assertIsNone(t_open)
        self.assertEqual(reason_open, "open_or_short_thermistor")

        adc_cold = temp_c_to_thermistor_adc(15.0, s_cfg)
        t_cold, reason_cold = convert_thermistor_adc(adc_cold, s_cfg)
        self.assertIsNone(t_cold)
        self.assertIn("out_of_range", reason_cold)

    def test_loose_strap_motion_artifact_gates_hr(self) -> None:
        rng = np.random.default_rng(7)
        raw, _ = synthesize_sensor_window(
            true_hr_bpm=75.0,
            motion_amp_g=0.35,
            step_hz=2.0,
            fault="loose_strap",
            config=self.cfg,
            rng=rng,
        )
        est = process_window(raw, self.cfg)
        qm = qualify(est, est["aligned_motion"], self.cfg)
        self.assertFalse(qm["hr_bpm"].valid)
        self.assertLess(qm["hr_bpm"].confidence, 0.50)

    def test_lost_contact_and_unplugged_inertial(self) -> None:
        rng = np.random.default_rng(11)
        raw_lc, _ = synthesize_sensor_window(true_hr_bpm=70.0, fault="lost_contact", config=self.cfg, rng=rng)
        est_lc = process_window(raw_lc, self.cfg)
        qm_lc = qualify(est_lc, est_lc["aligned_motion"], self.cfg)
        self.assertFalse(qm_lc["hr_bpm"].valid)
        self.assertEqual(qm_lc["hr_bpm"].confidence, 0.0)

        raw_imu, _ = synthesize_sensor_window(true_hr_bpm=70.0, fault="unplugged_inertial", config=self.cfg, rng=rng)
        est_imu = process_window(raw_imu, self.cfg)
        qm_imu = qualify(est_imu, est_imu["aligned_motion"], self.cfg)
        self.assertFalse(qm_imu["motion_intensity"].valid)
        self.assertEqual(qm_imu["motion_intensity"].confidence, 0.0)

    def test_flat_window_and_undefined_correlation(self) -> None:
        n = 1000
        raw = {
            "timestamp": "2026-01-01T00:00:00Z",
            "red": np.full(n, 40000.0),
            "infrared": np.full(n, 40000.0),
            "ax": np.zeros(n),
            "ay": np.zeros(n),
            "az": np.ones(n),
            "thermistor_adc": 2000.0,
        }
        est = process_window(raw, self.cfg)
        qm = qualify(est, est["aligned_motion"], self.cfg)
        self.assertFalse(qm["hr_bpm"].valid)
        self.assertFalse(qm["ppg_motion_corr"].valid)


if __name__ == "__main__":
    unittest.main()
