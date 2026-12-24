"""PhysioAdapt simulation test bench (Components 500–514)."""

from simulation.body import (
    SyntheticUserProfile,
    TrueSessionOutcome,
    generate_daily_truth_series,
    simulate_true_session_response,
)
from simulation.presets import (
    RECOVERY_PRESETS,
    generate_cohort_profiles,
    make_burn_in_history,
    make_demo_user_profile,
)
from simulation.sensors import synthesize_sensor_window

__all__ = [
    "SyntheticUserProfile",
    "TrueSessionOutcome",
    "generate_daily_truth_series",
    "simulate_true_session_response",
    "RECOVERY_PRESETS",
    "generate_cohort_profiles",
    "make_burn_in_history",
    "make_demo_user_profile",
    "synthesize_sensor_window",
]
