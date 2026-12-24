"""Simulation component 512: Recovery presets and heterogeneous synthetic cohort generator."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np

from physioadapt.models import DailyInput
from simulation.body import SyntheticUserProfile

RECOVERY_PRESETS: dict[str, dict[str, Any]] = {
    "good_recovery": {
        "label": "Good Recovery",
        "resting_hr_bpm": 58.0,
        "hrv_ms": 68.0,
        "sleep_hours": 8.0,
        "sleep_quality": 86.0,
        "acute_load": 40.0,
        "chronic_load": 40.0,
        "context": "morning",
    },
    "poor_recovery": {
        "label": "Poor Recovery",
        "resting_hr_bpm": 70.0,
        "hrv_ms": 38.0,
        "sleep_hours": 5.2,
        "sleep_quality": 54.0,
        "acute_load": 62.0,
        "chronic_load": 44.0,
        "context": "morning",
    },
    "partial_recovery": {
        "label": "Partial Recovery",
        "resting_hr_bpm": 62.0,
        "hrv_ms": 54.0,
        "sleep_hours": 7.0,
        "sleep_quality": 74.0,
        "acute_load": 56.0,
        "chronic_load": 42.0,
        "context": "morning",
    },
}


def make_demo_user_profile(seed: int = 42, user_id: str = "demo_user_001") -> SyntheticUserProfile:
    """Deterministic profile used for the three-day demonstration."""
    return SyntheticUserProfile(
        user_id=user_id,
        profile_type="demo_moderate_responder",
        base_rhr_bpm=58.0,
        base_hrv_ms=66.0,
        base_sleep_hours=7.8,
        base_sleep_quality=84.0,
        true_w0=1.08,
        true_w1=0.48,
        true_w2=0.30,
        hr_max_bpm=192.0,
        recovery_drop_base_bpm=27.0,
        seed=seed,
    )


def make_burn_in_history(
    user_id: str,
    *,
    days: int = 14,
    start_date: str = "2025-12-18",
    base_rhr: float = 58.0,
    base_hrv: float = 66.0,
    base_sleep_h: float = 7.8,
    base_sleep_q: float = 84.0,
    seed: int = 42,
) -> list[DailyInput]:
    """Generate clean prior burn-in days strictly before the evaluation start date."""
    rng = np.random.default_rng(seed)
    start = date.fromisoformat(start_date)
    history: list[DailyInput] = []
    for i in range(days):
        d_str = (start + timedelta(days=i)).isoformat()
        history.append(
            DailyInput(
                user_id=user_id,
                date=d_str,
                resting_hr_bpm=round(float(base_rhr + rng.normal(0.0, 1.8)), 2),
                hrv_ms=round(float(max(20.0, base_hrv + rng.normal(0.0, 4.5))), 2),
                sleep_hours=round(float(np.clip(base_sleep_h + rng.normal(0.0, 0.45), 5.0, 9.5)), 2),
                sleep_quality=round(float(np.clip(base_sleep_q + rng.normal(0.0, 5.0), 50.0, 98.0)), 2),
                acute_load=round(float(max(20.0, 40.0 + rng.normal(0.0, 4.0))), 2),
                chronic_load=40.0,
                context="morning",
            )
        )
    return history


def generate_cohort_profiles(n_users: int = 40, seed: int = 42) -> list[SyntheticUserProfile]:
    """Generate a heterogeneous cohort of synthetic users with distinct baselines & sensitivities."""
    rng = np.random.default_rng(seed)
    archetypes = ["low_sensitivity", "balanced", "high_sensitivity", "slow_recoverer"]
    profiles: list[SyntheticUserProfile] = []
    for i in range(n_users):
        arch = archetypes[i % len(archetypes)]
        if arch == "low_sensitivity":
            w0, w1, w2 = 0.85, 0.18, 0.12
            rec_drop = 31.0
        elif arch == "high_sensitivity":
            w0, w1, w2 = 1.25, 0.62, 0.42
            rec_drop = 22.0
        elif arch == "slow_recoverer":
            w0, w1, w2 = 1.12, 0.55, 0.35
            rec_drop = 19.0
        else:
            w0, w1, w2 = 1.00, 0.36, 0.24
            rec_drop = 26.0

        profiles.append(
            SyntheticUserProfile(
                user_id=f"cohort_u{i + 1:03d}",
                profile_type=arch,
                base_rhr_bpm=round(float(rng.uniform(50.0, 72.0)), 1),
                base_hrv_ms=round(float(rng.uniform(42.0, 88.0)), 1),
                base_sleep_hours=round(float(rng.uniform(6.4, 8.6)), 2),
                base_sleep_quality=round(float(rng.uniform(70.0, 90.0)), 1),
                true_w0=round(float(np.clip(w0 + rng.normal(0.0, 0.08), 0.65, 1.85)), 3),
                true_w1=round(float(np.clip(w1 + rng.normal(0.0, 0.06), 0.08, 1.10)), 3),
                true_w2=round(float(np.clip(w2 + rng.normal(0.0, 0.05), 0.05, 0.85)), 3),
                hr_max_bpm=round(float(rng.uniform(172.0, 202.0)), 1),
                recovery_drop_base_bpm=round(float(np.clip(rec_drop + rng.normal(0.0, 2.5), 14.0, 38.0)), 1),
                seed=int(seed * 1000 + i + 1),
            )
        )
    return profiles
