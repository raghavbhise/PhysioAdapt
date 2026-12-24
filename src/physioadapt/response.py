"""Engine 114: Session response capture and observed cost computation."""

from __future__ import annotations

import math
from typing import Any

from physioadapt.models import ObservedResponse, SessionObservation


def evaluate_response(
    observation: SessionObservation,
    config: dict[str, Any],
) -> ObservedResponse:
    """Convert observed session HR and 1-minute recovery HR into internal observed cost.

    Refuses to produce a valid observed cost when signals are invalid, missing,
    or non-finite, preventing corrupted feedback from updating the model.
    """
    r_cfg = config.get("response", {})
    hr_scale = float(r_cfg.get("hr_reserve_scale", 0.52))
    hrr_target = float(r_cfg.get("recovery_drop_target_bpm", 25.0))
    hrr_penalty_rate = float(r_cfg.get("recovery_penalty_per_bpm", 0.45))
    dur_norm = float(r_cfg.get("duration_normalization_min", 30.0))
    sleep_penalty_w = float(r_cfg.get("downstream_sleep_penalty_weight", 0.15))

    event_id = observation.event_id or f"{observation.session_id}:immediate"

    if not observation.hr_quality_valid or observation.quality_status not in ("valid", "ok"):
        return ObservedResponse(
            session_id=observation.session_id,
            event_id=event_id,
            observed_cost=None,
            hrr_60s_bpm=None,
            hr_component=0.0,
            recovery_penalty=0.0,
            downstream_penalty=0.0,
            valid=False,
            reason=f"invalid_signal_quality:{observation.quality_status}",
        )

    required = (
        observation.resting_hr_bpm,
        observation.avg_hr_bpm,
        observation.hr_end_bpm,
        observation.hr_60s_bpm,
    )
    if any(v is None or not math.isfinite(float(v)) for v in required):
        return ObservedResponse(
            session_id=observation.session_id,
            event_id=event_id,
            observed_cost=None,
            hrr_60s_bpm=None,
            hr_component=0.0,
            recovery_penalty=0.0,
            downstream_penalty=0.0,
            valid=False,
            reason="incomplete_session_hr_signals",
        )

    if observation.duration_min <= 0:
        return ObservedResponse(
            session_id=observation.session_id,
            event_id=event_id,
            observed_cost=None,
            hrr_60s_bpm=None,
            hr_component=0.0,
            recovery_penalty=0.0,
            downstream_penalty=0.0,
            valid=False,
            reason="non_positive_duration",
        )

    rhr = float(observation.resting_hr_bpm)
    avg_hr = float(observation.avg_hr_bpm)  # type: ignore[arg-type]
    hr_end = float(observation.hr_end_bpm)  # type: ignore[arg-type]
    hr_60s = float(observation.hr_60s_bpm)  # type: ignore[arg-type]

    hr_delta = max(0.0, avg_hr - rhr)
    hr_component = hr_delta * hr_scale * (float(observation.duration_min) / max(dur_norm, 1e-6))

    hrr_60s = hr_end - hr_60s
    recovery_penalty = max(0.0, hrr_target - hrr_60s) * hrr_penalty_rate

    downstream_penalty = 0.0
    if observation.downstream_sleep_delta is not None and math.isfinite(observation.downstream_sleep_delta):
        # Negative sleep quality delta increases observed physiological cost
        downstream_penalty = max(0.0, -float(observation.downstream_sleep_delta)) * sleep_penalty_w

    observed_cost = max(0.0, hr_component + recovery_penalty + downstream_penalty)
    return ObservedResponse(
        session_id=observation.session_id,
        event_id=event_id,
        observed_cost=float(observed_cost),
        hrr_60s_bpm=float(hrr_60s),
        hr_component=float(hr_component),
        recovery_penalty=float(recovery_penalty),
        downstream_penalty=float(downstream_penalty),
        valid=True,
        reason="ok",
    )
