"""Engine 116: Normalized Least-Mean-Squares (NLMS) personal model calibration.

Provisional update rule (Blueprint p. 8):
  e = observed_cost - predicted_cost
  w_next = w + learning_rate * e * x / (epsilon + dot(x, x))
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from physioadapt.models import CalibrationUpdate, ModelState


def nlms_update(
    model_state: ModelState,
    *,
    session_id: str,
    predicted_cost: float,
    observed_cost: float | None,
    feature_vector: Sequence[float],
    valid: bool,
    already_calibrated: bool,
    config: dict[str, Any],
) -> tuple[ModelState, CalibrationUpdate]:
    """Perform a single safe, bounded, idempotent NLMS weight update."""
    old_w = model_state.weights
    old_v = model_state.version

    def skip(reason: str, err: float | None = None) -> tuple[ModelState, CalibrationUpdate]:
        return model_state, CalibrationUpdate(
            session_id=session_id,
            applied=False,
            reason=reason,
            error=err,
            old_weights=old_w,
            new_weights=old_w,
            old_version=old_v,
            new_version=old_v,
        )

    if already_calibrated or model_state.last_session_id == session_id:
        return skip("duplicate_session_id")
    if not valid:
        return skip("invalid_observation")
    if observed_cost is None or not math.isfinite(float(observed_cost)):
        return skip("missing_or_non_finite_observed_cost")
    if not math.isfinite(float(predicted_cost)):
        return skip("non_finite_predicted_cost")
    if len(feature_vector) != 3 or any(not math.isfinite(float(x)) for x in feature_vector):
        return skip("invalid_feature_vector")

    cal_cfg = config.get("calibration", {})
    cost_cfg = config.get("cost", {})
    lr = float(cal_cfg.get("learning_rate", 0.25))
    eps = float(cal_cfg.get("epsilon", 25.0))
    max_step = float(cal_cfg.get("max_step_abs", 0.25))
    max_valid_cost = float(cal_cfg.get("max_valid_cost", 300.0))
    w_min = float(cost_cfg.get("min_weight", 0.05))
    w_max = float(cost_cfg.get("max_weight", 3.50))

    obs = float(observed_cost)
    pred = float(predicted_cost)
    if obs < 0.0 or obs > max_valid_cost:
        return skip("observed_cost_out_of_bounds")

    error = obs - pred
    x = [float(v) for v in feature_vector]
    denom = eps + sum(xi * xi for xi in x)
    if denom <= 0.0 or not math.isfinite(denom):
        return skip("invalid_nlms_denominator", err=error)

    new_w_list: list[float] = []
    for wi, xi in zip(old_w, x):
        delta = (lr * error * xi) / denom
        delta = max(-max_step, min(max_step, delta))
        wi_next = max(w_min, min(w_max, wi + delta))
        new_w_list.append(float(wi_next))

    new_w = (new_w_list[0], new_w_list[1], new_w_list[2])
    updated_state = ModelState(
        user_id=model_state.user_id,
        version=old_v + 1,
        w0=new_w[0],
        w1=new_w[1],
        w2=new_w[2],
        last_session_id=session_id,
    )
    return updated_state, CalibrationUpdate(
        session_id=session_id,
        applied=True,
        reason="ok",
        error=float(error),
        old_weights=old_w,
        new_weights=new_w,
        old_version=old_v,
        new_version=updated_state.version,
    )
