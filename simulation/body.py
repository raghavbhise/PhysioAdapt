"""Simulation component 500: Independent physiological body/environment truth model.

STRICT SEPARATION: Latent truth defined here is ONLY accessible to virtual sensors
(simulation/sensors.py) and evaluation (simulation/evaluation.py). It is NEVER passed
to core engines in src/physioadapt/.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np


@dataclass(frozen=True)
class SyntheticUserProfile:
    """Latent individual physiological profile (evaluation/simulation only)."""

    user_id: str
    profile_type: str
    base_rhr_bpm: float
    base_hrv_ms: float
    base_sleep_hours: float
    base_sleep_quality: float
    true_w0: float
    true_w1: float
    true_w2: float
    hr_max_bpm: float
    recovery_drop_base_bpm: float
    seed: int

    @property
    def true_weights(self) -> tuple[float, float, float]:
        return (self.true_w0, self.true_w1, self.true_w2)


@dataclass(frozen=True)
class TrueSessionOutcome:
    """Latent ground-truth response to a completed activity (evaluation only)."""

    true_avg_hr_bpm: float
    true_hr_end_bpm: float
    true_hr_60s_bpm: float
    true_hrr_60s_bpm: float
    true_cost: float
    true_capacity: float
    overload_label: int  # 1 if true_cost > 0.72 * true_capacity else 0


def simulate_true_session_response(
    *,
    profile: SyntheticUserProfile,
    activity: str,
    intensity: str,
    duration_min: int,
    resting_hr_bpm: float,
    strain_index: float,
    load_excess: float,
    config: dict[str, Any],
    rng: np.random.Generator,
    noise_scale: float = 1.0,
) -> TrueSessionOutcome:
    """Generate true physiological response and overload label from latent parameters."""
    catalogue = config.get("cost", {}).get("base_cost_per_min", {})
    base_rate = float(catalogue[activity][intensity])

    # Latent cost follows the user's true sensitivity weights plus small physiological noise
    clean_cost = (
        base_rate
        * float(duration_min)
        * (profile.true_w0 + profile.true_w1 * strain_index + profile.true_w2 * load_excess)
    )
    true_cost = max(1.0, clean_cost + float(rng.normal(0.0, 1.8 * noise_scale)))

    # True capacity derived from latent user sensitivity
    ref_units = float(config.get("capacity", {}).get("reference_units", 100.0))
    sens_sum = profile.true_w0 + profile.true_w1 + profile.true_w2
    ref_sum = float(config.get("capacity", {}).get("sensitivity_ref_sum", 1.50))
    sens_factor = max(0.65, min(1.30, 1.0 - 0.35 * (sens_sum / ref_sum - 1.0)))
    true_capacity = max(
        15.0,
        min(125.0, (ref_units - 15.0 * strain_index - 12.0 * load_excess) * sens_factor),
    )

    # Map true cost & recovery drop consistently to session HR / HRR traces
    r_cfg = config.get("response", {})
    hr_scale = float(r_cfg.get("hr_reserve_scale", 0.52))
    dur_norm = float(r_cfg.get("duration_normalization_min", 30.0))
    hrr_target = float(r_cfg.get("recovery_drop_target_bpm", 25.0))
    hrr_pen_rate = float(r_cfg.get("recovery_penalty_per_bpm", 0.45))

    hrr_raw = (
        profile.recovery_drop_base_bpm
        - 4.5 * strain_index
        - 3.0 * load_excess
        + float(rng.normal(0.0, 1.8 * noise_scale))
    )
    true_hrr = float(max(6.0, min(48.0, hrr_raw)))
    rec_penalty = max(0.0, hrr_target - true_hrr) * hrr_pen_rate

    hr_component = max(2.0, true_cost - rec_penalty)
    hr_delta = hr_component / max(hr_scale * (float(duration_min) / max(dur_norm, 1e-6)), 1e-6)
    true_avg_hr = float(min(profile.hr_max_bpm - 4.0, max(resting_hr_bpm + 5.0, resting_hr_bpm + hr_delta)))
    true_hr_end = float(min(profile.hr_max_bpm, true_avg_hr + 6.0 + float(rng.normal(0.0, 1.5 * noise_scale))))
    true_hr_60s = float(max(resting_hr_bpm + 2.0, true_hr_end - true_hrr))

    overload_label = 1 if true_cost > 0.72 * true_capacity else 0

    return TrueSessionOutcome(
        true_avg_hr_bpm=round(true_avg_hr, 2),
        true_hr_end_bpm=round(true_hr_end, 2),
        true_hr_60s_bpm=round(true_hr_60s, 2),
        true_hrr_60s_bpm=round(true_hr_end - true_hr_60s, 2),
        true_cost=round(true_cost, 3),
        true_capacity=round(true_capacity, 3),
        overload_label=overload_label,
    )


def generate_daily_truth_series(
    profile: SyntheticUserProfile,
    *,
    total_days: int,
    config: dict[str, Any],
    rng: np.random.Generator,
    start_date: str = "2026-01-01",
) -> list[dict[str, Any]]:
    """Generate a realistic multi-day trajectory of recovery metrics & latent strain."""
    rows: list[dict[str, Any]] = []
    acute_hist: list[float] = [40.0] * 7
    chronic_hist: list[float] = [40.0] * 28
    base_d = date.fromisoformat(start_date)

    fatigue = 0.0
    for day_idx in range(total_days):
        wave = 10.0 * math.sin(2.0 * math.pi * day_idx / 7.0)
        spike = 22.0 if (day_idx % 17 == 5) else 0.0
        daily_load = max(8.0, 40.0 + wave + spike + float(rng.normal(0.0, 6.0)))

        acute_hist.append(daily_load)
        acute_hist = acute_hist[-7:]
        chronic_hist.append(daily_load)
        chronic_hist = chronic_hist[-28:]
        acute_load = float(np.mean(acute_hist))
        chronic_load = float(np.mean(chronic_hist))

        lx_true = max(0.0, min(2.0, (acute_load - chronic_load) / max(chronic_load, 15.0)))
        fatigue = max(0.0, min(2.8, 0.52 * fatigue + 0.95 * lx_true + float(rng.normal(0.0, 0.25))))

        rhr = float(np.clip(profile.base_rhr_bpm + 4.2 * fatigue + rng.normal(0.0, 1.8), 42.0, 105.0))
        hrv = float(np.clip(profile.base_hrv_ms - 12.0 * fatigue + rng.normal(0.0, 4.5), 14.0, 130.0))
        sleep_h = float(np.clip(profile.base_sleep_hours - 0.55 * fatigue + rng.normal(0.0, 0.55), 3.8, 10.0))
        sleep_q = float(np.clip(profile.base_sleep_quality - 9.0 * fatigue + rng.normal(0.0, 6.0), 25.0, 99.0))

        s_true = float(
            np.clip(
                0.40 * max(0.0, (rhr - profile.base_rhr_bpm) / 2.8)
                + 0.35 * max(0.0, (profile.base_hrv_ms - hrv) / 8.0)
                + 0.125 * max(0.0, (profile.base_sleep_hours - sleep_h) / 0.7)
                + 0.125 * max(0.0, (profile.base_sleep_quality - sleep_q) / 9.0),
                0.0,
                3.5,
            )
        )

        rows.append(
            {
                "day_index": day_idx,
                "date": (base_d + timedelta(days=day_idx)).isoformat(),
                "resting_hr_bpm": round(rhr, 2),
                "hrv_ms": round(hrv, 2),
                "sleep_hours": round(sleep_h, 2),
                "sleep_quality": round(sleep_q, 2),
                "acute_load": round(acute_load, 2),
                "chronic_load": round(chronic_load, 2),
                "true_strain": round(s_true, 4),
                "true_load_excess": round(lx_true, 4),
            }
        )
    return rows
