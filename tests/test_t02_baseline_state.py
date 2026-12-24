"""T02: Personal baseline and current state acceptance tests (Claims 1, 3)."""

import unittest

from physioadapt.baseline import build_baseline
from physioadapt.config import load_config
from physioadapt.models import DailyInput
from physioadapt.state import estimate_state


class TestT02BaselineAndState(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()

    def test_anti_leakage_excludes_target_and_future_days(self) -> None:
        history = [
            DailyInput("u1", "2026-01-01", 58.0, 66.0, 8.0, 85.0, 40.0, 40.0),
            DailyInput("u1", "2026-01-02", 59.0, 64.0, 7.8, 82.0, 40.0, 40.0),
            DailyInput("u1", "2026-01-03", 57.0, 68.0, 8.2, 88.0, 40.0, 40.0),
            DailyInput("u1", "2026-01-04", 99.0, 15.0, 3.0, 20.0, 90.0, 40.0),  # target day spike!
            DailyInput("u1", "2026-01-05", 95.0, 20.0, 3.5, 25.0, 95.0, 40.0),  # future day spike!
        ]
        bl = build_baseline(history, self.cfg, target_date="2026-01-04", user_id="u1")
        self.assertEqual(bl.history_days, 3)
        self.assertFalse(bl.warm_up)
        self.assertAlmostEqual(bl.metrics["resting_hr_bpm"].mean, 58.0, delta=1e-6)

    def test_empty_history_triggers_warmup(self) -> None:
        bl = build_baseline([], self.cfg, target_date="2026-01-01", user_id="u1")
        self.assertTrue(bl.warm_up)
        today = DailyInput("u1", "2026-01-01", 60.0, 60.0, 7.5, 80.0, 40.0, 40.0)
        st = estimate_state(today, bl, (40.0, 40.0), self.cfg)
        self.assertEqual(st.data_status, "warm_up")

    def test_strain_increases_for_poor_recovery_and_handles_missing_channels(self) -> None:
        hist = [
            DailyInput("u1", f"2026-01-0{i}", 58.0, 66.0, 8.0, 85.0, 40.0, 40.0)
            for i in range(1, 6)
        ]
        bl = build_baseline(hist, self.cfg, target_date="2026-01-06", user_id="u1")
        # Zero variance in history must be protected by variance floors
        self.assertGreater(bl.metrics["resting_hr_bpm"].std, 0.0)

        good = DailyInput("u1", "2026-01-06", 57.0, 69.0, 8.2, 88.0, 40.0, 40.0)
        poor = DailyInput("u1", "2026-01-06", 70.0, 38.0, 5.2, 54.0, 62.0, 44.0)
        partial = DailyInput("u1", "2026-01-06", 70.0, None, None, None, 62.0, 44.0)

        s_good = estimate_state(good, bl, (40.0, 40.0), self.cfg)
        s_poor = estimate_state(poor, bl, (62.0, 44.0), self.cfg)
        s_part = estimate_state(partial, bl, (62.0, 44.0), self.cfg)

        self.assertEqual(s_good.strain_index, 0.0)
        self.assertGreater(s_poor.strain_index, 1.5)
        self.assertGreater(s_poor.load_excess, 0.3)
        self.assertEqual(s_part.data_status, "partial")
        self.assertGreater(s_part.strain_index, 1.0)

    def test_baselines_isolated_by_user(self) -> None:
        hist = [
            DailyInput("u1", f"2026-01-0{i}", 52.0, 80.0, 8.0, 85.0, 40.0, 40.0) for i in range(1, 5)
        ] + [
            DailyInput("u2", f"2026-01-0{i}", 70.0, 40.0, 6.5, 70.0, 40.0, 40.0) for i in range(1, 5)
        ]
        bl1 = build_baseline(hist, self.cfg, target_date="2026-01-05", user_id="u1")
        bl2 = build_baseline(hist, self.cfg, target_date="2026-01-05", user_id="u2")
        self.assertAlmostEqual(bl1.metrics["resting_hr_bpm"].mean, 52.0)
        self.assertAlmostEqual(bl2.metrics["resting_hr_bpm"].mean, 70.0)


if __name__ == "__main__":
    unittest.main()
