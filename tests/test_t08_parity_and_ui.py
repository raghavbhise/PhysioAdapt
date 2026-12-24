"""T08: Cross-language parity fixture & Streamlit UI AppTest checks."""

import json
import unittest
from pathlib import Path

from physioadapt.activity_cost import predict_cost
from physioadapt.calibration import nlms_update
from physioadapt.capacity import estimate_capacity
from physioadapt.config import load_config
from physioadapt.models import ActivityCandidate, CurrentState, ModelState, SessionObservation
from physioadapt.response import evaluate_response


class TestT08ParityAndUI(unittest.TestCase):
    def test_python_matches_shared_parity_fixture(self) -> None:
        cfg = load_config()
        fixture_path = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "parity_fixture.json"
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        tol = float(fixture["tolerance_desktop"])

        for case in fixture["cases"]:
            st = CurrentState(
                user_id="parity",
                date="2026-01-01",
                strain_index=case["state"]["strain_index"],
                load_excess=case["state"]["load_excess"],
                deviations={},
                available_channels=("rhr",),
                data_status="ok" if case["state"]["available"] else "unavailable",
            )
            ms = ModelState(
                user_id="parity",
                version=case["weights"]["version"],
                w0=case["weights"]["w0"],
                w1=case["weights"]["w1"],
                w2=case["weights"]["w2"],
            )
            cap = estimate_capacity(
                st,
                ms.weights,
                case["time_context"],
                cfg,
                consumed_load=case["consumed_load"],
            )
            cand = ActivityCandidate(
                activity=case["candidate"]["activity"],
                intensity=case["candidate"]["intensity"],
                duration_min=case["candidate"]["duration_min"],
            )
            pred = predict_cost(cand, st, ms.weights, cfg, model_version=ms.version)
            obs = SessionObservation(
                session_id=case["name"],
                user_id="parity",
                activity=cand.activity,
                intensity=cand.intensity,
                duration_min=cand.duration_min,
                resting_hr_bpm=case["observation"]["resting_hr_bpm"],
                avg_hr_bpm=case["observation"]["avg_hr_bpm"],
                hr_end_bpm=case["observation"]["hr_end_bpm"],
                hr_60s_bpm=case["observation"]["hr_60s_bpm"],
                hr_quality_valid=case["observation"]["hr_quality_valid"],
                quality_status="valid" if case["observation"]["hr_quality_valid"] else "invalid",
            )
            resp = evaluate_response(obs, cfg)
            _, cal = nlms_update(
                ms,
                session_id=case["name"],
                predicted_cost=pred.predicted_cost,
                observed_cost=resp.observed_cost,
                feature_vector=pred.feature_vector,
                valid=resp.valid,
                already_calibrated=False,
                config=cfg,
            )

            exp = case["expected"]
            self.assertAlmostEqual(cap.gross_capacity, exp["gross_capacity"], delta=tol)
            self.assertAlmostEqual(cap.remaining_capacity, exp["remaining_capacity"], delta=tol)
            self.assertAlmostEqual(pred.predicted_cost, exp["predicted_cost"], delta=tol)
            if exp["observed_cost"] is None:
                self.assertIsNone(resp.observed_cost)
                self.assertFalse(cal.applied)
            else:
                self.assertAlmostEqual(resp.observed_cost, exp["observed_cost"], delta=tol)
                self.assertAlmostEqual(cal.error, exp["error"], delta=tol)
                self.assertTrue(cal.applied)

    def test_streamlit_apptest_loads_without_exception(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = Path(__file__).resolve().parents[1] / "app.py"
        at = AppTest.from_file(str(app_path), default_timeout=20)
        at.run()
        self.assertFalse(at.exception, msg=f"Streamlit AppTest exception: {at.exception}")


if __name__ == "__main__":
    unittest.main()
