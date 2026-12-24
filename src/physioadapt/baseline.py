"""Engine 104: Personal rolling baseline construction with strict anti-leakage."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from physioadapt.models import BaselineState, DailyInput, MetricBaseline

BASELINE_CHANNELS = ("resting_hr_bpm", "hrv_ms", "sleep_hours", "sleep_quality")


def _ewma(values: list[float], alpha: float) -> float:
    acc = values[0]
    for v in values[1:]:
        acc = alpha * v + (1.0 - alpha) * acc
    return float(acc)


def build_baseline(
    qualified_history: Sequence[DailyInput],
    config: dict[str, Any],
    *,
    target_date: str | None = None,
    user_id: str | None = None,
) -> BaselineState:
    """Build personal baseline using strictly earlier records than target_date.

    Contract: build_baseline(qualified_history, config) -> BaselineState
    """
    b_cfg = config.get("baseline", {})
    short_w = int(b_cfg.get("short_window_days", 7))
    long_w = int(b_cfg.get("long_window_days", 28))
    min_days = int(b_cfg.get("min_history_days", 3))
    alpha = float(b_cfg.get("ewma_alpha", 0.25))
    floors = b_cfg.get("variance_floor", {})
    spec_ver = str(config.get("spec_version", "0.1.0-provisional"))

    # Sort chronologically and exclude target_date and future dates to prevent data leakage
    ordered = sorted(qualified_history, key=lambda d: d.date)
    if target_date is not None:
        ordered = [d for d in ordered if d.date < target_date]
    if user_id is not None:
        ordered = [d for d in ordered if d.user_id == user_id]

    recent = ordered[-long_w:] if long_w > 0 else ordered
    resolved_user = user_id or (recent[-1].user_id if recent else "unknown")
    resolved_date = target_date or (recent[-1].date if recent else "")

    metrics: dict[str, MetricBaseline] = {}
    for ch in BASELINE_CHANNELS:
        vals: list[float] = []
        for rec in recent:
            if rec.quality_flags and not rec.quality_flags.get(ch, True):
                continue
            raw = getattr(rec, ch, None)
            if raw is None or not math.isfinite(float(raw)):
                continue
            vals.append(float(raw))
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        floor = float(floors.get(ch, 1.0))
        std = float(np.std(arr, ddof=1)) if arr.size >= 2 else floor
        std = max(std, floor)
        p25 = float(np.percentile(arr, 25))
        p75 = float(np.percentile(arr, 75))
        short_arr = arr[-short_w:] if short_w > 0 else arr
        metrics[ch] = MetricBaseline(
            mean=float(np.mean(arr)),
            median=float(np.median(arr)),
            std=std,
            ewma=_ewma(vals, alpha),
            p25=p25,
            p75=p75,
            iqr=float(p75 - p25),
            count=int(arr.size),
            short_mean=float(np.mean(short_arr)),
        )

    history_days = len(recent)
    min_channel_count = min((m.count for m in metrics.values()), default=0)
    warm_up = history_days < min_days or len(metrics) == 0 or min_channel_count < min_days

    return BaselineState(
        user_id=resolved_user,
        date=resolved_date,
        metrics=metrics,
        history_days=history_days,
        warm_up=warm_up,
        model_version=spec_ver,
    )
