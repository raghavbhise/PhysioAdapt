"""Engine 110: Personalized activity-cost prediction.

Draft Claim 10 formulation:
  predicted_cost = base_cost(activity, intensity) * duration_min * (w0 + w1 * S + w2 * Lx)
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from physioadapt.models import ActivityCandidate, CostPrediction, CurrentState


def get_base_cost_per_min(activity: str, intensity: str, config: dict[str, Any]) -> float:
    """Look up base cost per minute from the configured candidate catalogue."""
    catalogue = config.get("cost", {}).get("base_cost_per_min", {})
    act_map = catalogue.get(activity)
    if act_map is None:
        raise ValueError(f"Unknown activity type: {activity!r}")
    if intensity not in act_map:
        raise ValueError(f"Unknown intensity {intensity!r} for activity {activity!r}")
    return float(act_map[intensity])


def predict_cost(
    candidate: ActivityCandidate,
    state: CurrentState,
    personal_weights: Sequence[float],
    config: dict[str, Any],
    *,
    model_version: int = 1,
) -> CostPrediction:
    """Predict personalized internal load cost and retain exact feature vector."""
    if candidate.duration_min <= 0:
        raise ValueError(f"Activity duration must be positive, got {candidate.duration_min}")
    if len(personal_weights) != 3:
        raise ValueError(f"Expected 3 weights (w0, w1, w2), got {len(personal_weights)}")

    w0, w1, w2 = (float(personal_weights[0]), float(personal_weights[1]), float(personal_weights[2]))
    s_val = float(state.strain_index)
    lx_val = float(state.load_excess)
    if not all(math.isfinite(v) for v in (w0, w1, w2, s_val, lx_val)):
        raise ValueError("Non-finite weights or state passed to predict_cost")

    base_rate = get_base_cost_per_min(candidate.activity, candidate.intensity, config)
    scale = base_rate * float(candidate.duration_min)
    feature_vector = (scale, scale * s_val, scale * lx_val)

    raw_cost = feature_vector[0] * w0 + feature_vector[1] * w1 + feature_vector[2] * w2
    predicted_cost = max(0.0, float(raw_cost))

    return CostPrediction(
        candidate=candidate,
        base_cost=float(base_rate),
        predicted_cost=predicted_cost,
        feature_vector=feature_vector,
        weights_used=(w0, w1, w2),
        model_version=int(model_version),
    )
