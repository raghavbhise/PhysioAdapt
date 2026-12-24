"""T04: Recommendation engine acceptance tests (Claims 1, 7, 12)."""

import unittest

from physioadapt.capacity import estimate_capacity
from physioadapt.config import load_config
from physioadapt.models import CurrentState
from physioadapt.recommendation import recommend_activity


class TestT04Recommendation(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.w = (1.00, 0.30, 0.20)

    def test_selected_candidate_respects_strain_band_and_budget(self) -> None:
        high_strain = CurrentState("u1", "2026-01-02", 2.2, 0.4, {}, ("rhr",), "ok")
        cap = estimate_capacity(high_strain, self.w, "morning", self.cfg)
        rec = recommend_activity(high_strain, cap, self.w, self.cfg)

        self.assertTrue(rec.has_recommendation)
        self.assertIsNotNone(rec.selected)
        self.assertEqual(rec.selected.candidate.intensity, "low")
        self.assertLessEqual(rec.selected.predicted_cost, rec.capacity_budget + 1e-6)

    def test_deterministic_tie_break(self) -> None:
        st = CurrentState("u1", "2026-01-01", 0.2, 0.1, {}, ("rhr",), "ok")
        cap = estimate_capacity(st, self.w, "morning", self.cfg)
        r1 = recommend_activity(st, cap, self.w, self.cfg)
        r2 = recommend_activity(st, cap, self.w, self.cfg)
        self.assertEqual(r1.selected.candidate, r2.selected.candidate)

    def test_no_feasible_candidate_handled_explicitly(self) -> None:
        st = CurrentState("u1", "2026-01-01", 0.2, 0.1, {}, ("rhr",), "ok")
        cap = estimate_capacity(st, self.w, "morning", self.cfg, consumed_load=99.0)
        rec = recommend_activity(st, cap, self.w, self.cfg)
        self.assertFalse(rec.has_recommendation)
        self.assertIsNone(rec.selected)
        self.assertIn("No feasible candidate", rec.explanation)


if __name__ == "__main__":
    unittest.main()
