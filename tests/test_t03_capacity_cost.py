"""T03: Capacity and activity-cost acceptance tests (Claims 4, 5, 10, 11)."""

import math
import unittest

from physioadapt.activity_cost import predict_cost
from physioadapt.capacity import estimate_capacity
from physioadapt.config import load_config
from physioadapt.models import ActivityCandidate, CurrentState


class TestT03CapacityAndCost(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.init_w = (1.00, 0.30, 0.20)

    def test_same_activity_has_context_dependent_cost(self) -> None:
        cand = ActivityCandidate("walk", "moderate", 30)
        fresh = CurrentState("u1", "2026-01-01", 0.0, 0.0, {}, ("rhr",), "ok")
        tired = CurrentState("u1", "2026-01-02", 2.0, 0.4, {}, ("rhr",), "ok")

        p_fresh = predict_cost(cand, fresh, self.init_w, self.cfg)
        p_tired = predict_cost(cand, tired, self.init_w, self.cfg)

        self.assertAlmostEqual(p_fresh.predicted_cost, 30.0, delta=1e-6)
        self.assertGreater(p_tired.predicted_cost, p_fresh.predicted_cost)
        self.assertEqual(len(p_tired.feature_vector), 3)

    def test_capacity_finite_non_negative_and_tracks_consumed_load(self) -> None:
        fresh = CurrentState("u1", "2026-01-01", 0.0, 0.0, {}, ("rhr",), "ok")
        tired = CurrentState("u1", "2026-01-02", 2.5, 0.8, {}, ("rhr",), "ok")

        c_fresh = estimate_capacity(fresh, self.init_w, "morning", self.cfg, consumed_load=0.0)
        c_after = estimate_capacity(fresh, self.init_w, "morning", self.cfg, consumed_load=35.0)
        c_over = estimate_capacity(fresh, self.init_w, "morning", self.cfg, consumed_load=200.0)
        c_tired = estimate_capacity(tired, self.init_w, "morning", self.cfg, consumed_load=0.0)
        c_eve = estimate_capacity(fresh, self.init_w, "evening", self.cfg, consumed_load=0.0)

        self.assertTrue(math.isfinite(c_fresh.remaining_capacity))
        self.assertAlmostEqual(c_after.remaining_capacity, c_fresh.gross_capacity - 35.0, delta=1e-6)
        self.assertEqual(c_over.remaining_capacity, 0.0)
        self.assertLess(c_tired.gross_capacity, c_fresh.gross_capacity)
        self.assertLess(c_eve.gross_capacity, c_fresh.gross_capacity)

    def test_unavailable_state_returns_unavailable_capacity(self) -> None:
        unavail = CurrentState("u1", "2026-01-01", 0.0, 0.0, {}, (), "unavailable", "no_data")
        cap = estimate_capacity(unavail, self.init_w, "morning", self.cfg)
        self.assertFalse(cap.available)
        self.assertEqual(cap.remaining_capacity, 0.0)


if __name__ == "__main__":
    unittest.main()
