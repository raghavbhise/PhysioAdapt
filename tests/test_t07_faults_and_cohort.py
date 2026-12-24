"""T07: Sensor faults and cohort/ablation smoke tests."""

import tempfile
import unittest
from pathlib import Path

from experiments.cohort import run_cohort
from experiments.sensor_faults import run_sensor_faults
from experiments.three_day import run_three_day


class TestT07FaultsAndCohort(unittest.TestCase):
    def test_three_day_experiment_writes_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_three_day("configs/three_day.json", results_dir=td)
            run_dir = Path(res["run_dir"])
            self.assertTrue((run_dir / "manifest.json").exists())
            self.assertTrue((run_dir / "three_day_trace.csv").exists())
            self.assertTrue((run_dir / "three_day_plot.png").exists())

    def test_sensor_faults_experiment_covers_all_faults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_sensor_faults("configs/sensor_faults.json", seed=42, results_dir=td)
            fault_names = {f["fault"] for f in res["metrics"]["fault_gating"]}
            self.assertTrue(
                {"none", "loose_strap", "lost_contact", "unplugged_inertial", "open_thermistor", "combined"}.issubset(
                    fault_names
                )
            )
            by_fault = {f["fault"]: f for f in res["metrics"]["fault_gating"]}
            self.assertEqual(by_fault["lost_contact"]["hr_valid_coverage"], 0.0)
            self.assertEqual(by_fault["unplugged_inertial"]["imu_valid_coverage"], 0.0)
            self.assertEqual(by_fault["open_thermistor"]["temp_valid_coverage"], 0.0)

    def test_cohort_experiment_runs_all_eight_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = run_cohort("configs/cohort.json", results_dir=td)
            models = res["metrics"]["models"]
            self.assertEqual(len(models), 8)
            by_name = {m["model"]: m for m in models}
            self.assertLess(by_name["full_closed_loop"]["mae"], by_name["fixed_rule"]["mae"])


if __name__ == "__main__":
    unittest.main()
