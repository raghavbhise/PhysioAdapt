"""T05: Response and NLMS calibration acceptance tests (Claims 6, 7, 11, 12)."""

import unittest

from physioadapt.calibration import nlms_update
from physioadapt.config import load_config
from physioadapt.models import ModelState, SessionObservation
from physioadapt.response import evaluate_response


class TestT05ResponseAndCalibration(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_config()
        self.model = ModelState("u1", 1, 1.00, 0.30, 0.20)

    def test_positive_and_negative_errors_update_consistently(self) -> None:
        m_pos, c_pos = nlms_update(
            self.model,
            session_id="s1",
            predicted_cost=30.0,
            observed_cost=38.0,
            feature_vector=(30.0, 12.0, 6.0),
            valid=True,
            already_calibrated=False,
            config=self.cfg,
        )
        m_neg, c_neg = nlms_update(
            self.model,
            session_id="s2",
            predicted_cost=38.0,
            observed_cost=30.0,
            feature_vector=(30.0, 12.0, 6.0),
            valid=True,
            already_calibrated=False,
            config=self.cfg,
        )
        self.assertTrue(c_pos.applied)
        self.assertTrue(c_neg.applied)
        self.assertGreater(m_pos.w0, self.model.w0)
        self.assertLess(m_neg.w0, self.model.w0)

    def test_duplicate_or_invalid_session_cannot_update(self) -> None:
        _, c_dup = nlms_update(
            self.model,
            session_id="s1",
            predicted_cost=30.0,
            observed_cost=38.0,
            feature_vector=(30.0, 12.0, 6.0),
            valid=True,
            already_calibrated=True,
            config=self.cfg,
        )
        self.assertFalse(c_dup.applied)
        self.assertEqual(c_dup.reason, "duplicate_session_id")

        obs_bad = SessionObservation(
            session_id="s_bad",
            user_id="u1",
            activity="walk",
            intensity="moderate",
            duration_min=30,
            resting_hr_bpm=58.0,
            avg_hr_bpm=125.0,
            hr_end_bpm=138.0,
            hr_60s_bpm=116.0,
            hr_quality_valid=False,
            quality_status="loose_strap",
        )
        resp_bad = evaluate_response(obs_bad, self.cfg)
        self.assertFalse(resp_bad.valid)
        self.assertIsNone(resp_bad.observed_cost)

        m_skip, c_skip = nlms_update(
            self.model,
            session_id="s_bad",
            predicted_cost=30.0,
            observed_cost=resp_bad.observed_cost,
            feature_vector=(30.0, 12.0, 6.0),
            valid=resp_bad.valid,
            already_calibrated=False,
            config=self.cfg,
        )
        self.assertFalse(c_skip.applied)
        self.assertEqual(m_skip.version, self.model.version)


if __name__ == "__main__":
    unittest.main()
