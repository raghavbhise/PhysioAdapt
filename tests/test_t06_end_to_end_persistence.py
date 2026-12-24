"""T06: End-to-end three-day persistence, idempotency & user isolation tests (Claims 1, 7)."""

import tempfile
import unittest
from pathlib import Path

from physioadapt.config import load_config
from physioadapt.models import DailyInput, SessionObservation
from physioadapt.pipeline import PhysioAdaptPipeline
from physioadapt.storage import PhysioAdaptStore
from simulation.presets import make_burn_in_history


class TestT06EndToEndPersistence(unittest.TestCase):
    def test_three_day_cycle_persists_reloads_and_isolates_users(self) -> None:
        cfg = load_config()
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "test.db"
            store = PhysioAdaptStore(db_path)
            pipe = PhysioAdaptPipeline(store, cfg)

            for d in make_burn_in_history("user_a", days=10, start_date="2025-12-20", seed=1):
                store.upsert_daily_input(d)
            for d in make_burn_in_history("user_b", days=10, start_date="2025-12-20", seed=2):
                store.upsert_daily_input(d)

            day_inputs = [
                DailyInput("user_a", "2026-01-01", 58.0, 68.0, 8.0, 86.0, 40.0, 40.0),
                DailyInput("user_a", "2026-01-02", 70.0, 38.0, 5.2, 54.0, 62.0, 44.0),
                DailyInput("user_a", "2026-01-03", 62.0, 54.0, 7.0, 74.0, 56.0, 42.0),
            ]
            for i, di in enumerate(day_inputs, start=1):
                sid = f"ua_d{i}"
                plan = pipe.plan_session(di, session_id=sid)
                self.assertTrue(plan.recommendation.has_recommendation)
                sel = plan.recommendation.selected
                obs = SessionObservation(
                    session_id=sid,
                    user_id="user_a",
                    activity=sel.candidate.activity,
                    intensity=sel.candidate.intensity,
                    duration_min=sel.candidate.duration_min,
                    resting_hr_bpm=float(di.resting_hr_bpm),
                    avg_hr_bpm=128.0,
                    hr_end_bpm=140.0,
                    hr_60s_bpm=118.0,
                    event_id=f"{sid}:evt",
                )
                _, cal1, _ = pipe.complete_session(obs)
                self.assertTrue(cal1.applied)
                # Duplicate completion must be idempotent
                _, cal2, _ = pipe.complete_session(obs)
                self.assertFalse(cal2.applied)

            # Verify user_b was not mutated
            mb = store.get_model_state("user_b")
            ma = store.get_model_state("user_a")
            self.assertEqual(mb.version, 1)
            self.assertEqual(ma.version, 4)
            store.close()

            # Reload DB and confirm persistence
            store2 = PhysioAdaptStore(db_path)
            self.assertEqual(store2.get_model_state("user_a").version, 4)
            self.assertEqual(len(store2.get_sessions("user_a")), 3)
            self.assertEqual(len(store2.get_sessions("user_b")), 0)
            store2.close()


if __name__ == "__main__":
    unittest.main()
