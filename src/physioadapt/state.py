"""Engine 106: Current physiological state (strain index S and load excess Lx)."""

from __future__ import annotations

import math
from typing import Any

from physioadapt.models import BaselineState, CurrentState, DailyInput


def estimate_state(
    today: DailyInput,
    baseline: BaselineState,
    recent_load: tuple[float | None, float | None] | dict[str, float | None] | None,
    config: dict[str, Any],
) -> CurrentState:
    """Compute non-negative strain index S and acute/chronic load excess Lx.

    Contract: estimate_state(today, baseline, recent_load, config) -> CurrentState
    """
    s_cfg = config.get("state", {})
    weights = s_cfg.get(
        "strain_weights",
        {"resting_hr": 0.40, "hrv": 0.35, "sleep_hours": 0.125, "sleep_quality": 0.125},
    )
    strain_max = float(s_cfg.get("strain_max", 3.5))
    lx_max = float(s_cfg.get("load_excess_max", 2.0))
    chronic_floor = float(s_cfg.get("chronic_load_floor", 15.0))

    # Extract acute/chronic load
    if isinstance(recent_load, dict):
        acute = recent_load.get("acute_load")
        chronic = recent_load.get("chronic_load")
    elif isinstance(recent_load, tuple) and len(recent_load) == 2:
        acute, chronic = recent_load
    else:
        acute, chronic = today.acute_load, today.chronic_load

    if acute is not None and chronic is not None and math.isfinite(acute) and math.isfinite(chronic):
        denom = max(float(chronic), chronic_floor)
        load_excess = max(0.0, (float(acute) - float(chronic)) / denom)
        load_excess = min(load_excess, lx_max)
    else:
        load_excess = 0.0

    # If baseline is still warming up or empty, report warm_up state safely
    if baseline.warm_up or not baseline.metrics:
        return CurrentState(
            user_id=today.user_id,
            date=today.date,
            strain_index=0.0,
            load_excess=round(load_excess, 6),
            deviations={},
            available_channels=(),
            data_status="warm_up",
            reason="insufficient_baseline_history",
        )

    channel_specs = [
        ("resting_hr", "resting_hr_bpm", +1.0, (30.0, 140.0)),   # higher RHR => higher strain
        ("hrv", "hrv_ms", -1.0, (5.0, 250.0)),                  # lower HRV => higher strain
        ("sleep_hours", "sleep_hours", -1.0, (0.0, 16.0)),      # fewer hours => higher strain
        ("sleep_quality", "sleep_quality", -1.0, (0.0, 100.0)), # lower score => higher strain
    ]

    deviations: dict[str, float] = {}
    available: list[str] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for w_key, field_name, direction, (lo, hi) in channel_specs:
        if today.quality_flags and not today.quality_flags.get(field_name, True):
            continue
        raw = getattr(today, field_name, None)
        b_stat = baseline.metrics.get(field_name)
        if raw is None or b_stat is None or not math.isfinite(float(raw)):
            continue
        val = float(raw)
        if val < lo or val > hi:
            continue
        std = max(float(b_stat.std), 1e-6)
        z = direction * (val - float(b_stat.mean)) / std
        dev = max(0.0, z)
        w = float(weights.get(w_key, 0.0))
        deviations[field_name] = float(dev)
        available.append(field_name)
        weighted_sum += w * dev
        total_weight += w

    if total_weight <= 0.0:
        return CurrentState(
            user_id=today.user_id,
            date=today.date,
            strain_index=0.0,
            load_excess=round(load_excess, 6),
            deviations={},
            available_channels=(),
            data_status="unavailable",
            reason="no_valid_daily_channels",
        )

    strain = min(max(weighted_sum / total_weight, 0.0), strain_max)
    status = "ok" if len(available) == len(channel_specs) else "partial"
    return CurrentState(
        user_id=today.user_id,
        date=today.date,
        strain_index=float(strain),
        load_excess=float(load_excess),
        deviations=deviations,
        available_channels=tuple(available),
        data_status=status,
        reason="ok" if status == "ok" else "missing_some_channels_renormalized",
    )
