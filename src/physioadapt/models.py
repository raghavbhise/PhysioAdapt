"""Shared immutable data contracts for PhysioAdapt core engines."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class QualifiedMetric:
    """Quality-gated physiological or sensor estimate (Ref 102)."""

    value: float | None
    unit: str
    confidence: float
    valid: bool
    reason: str
    timestamp: str
    metric: str = ""
    simulated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DailyInput:
    """Morning recovery and workload record (no simulation truth allowed)."""

    user_id: str
    date: str
    resting_hr_bpm: float | None
    hrv_ms: float | None
    sleep_hours: float | None
    sleep_quality: float | None
    acute_load: float | None
    chronic_load: float | None
    context: str = "morning"
    quality_flags: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MetricBaseline:
    """Rolling and robust summary statistics for a single channel."""

    mean: float
    median: float
    std: float
    ewma: float
    p25: float
    p75: float
    iqr: float
    count: int
    short_mean: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BaselineState:
    """Personal rolling baseline built strictly from earlier observations (Ref 104)."""

    user_id: str
    date: str
    metrics: dict[str, MetricBaseline]
    history_days: int
    warm_up: bool
    model_version: str = "0.1.0-provisional"

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "date": self.date,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "history_days": self.history_days,
            "warm_up": self.warm_up,
            "model_version": self.model_version,
        }


@dataclass(frozen=True)
class CurrentState:
    """Quantified recovery, strain index S, and recent-load excess Lx (Ref 106)."""

    user_id: str
    date: str
    strain_index: float
    load_excess: float
    deviations: dict[str, float]
    available_channels: tuple[str, ...]
    data_status: str  # "ok", "partial", "warm_up", "unavailable"
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CapacityEstimate:
    """Internal model representation of daily and remaining capacity (Ref 108)."""

    gross_capacity: float
    consumed_load: float
    remaining_capacity: float
    sensitivity_factor: float
    time_of_day_factor: float
    available: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActivityCandidate:
    """Candidate activity prescription evaluated by cost and recommendation engines."""

    activity: str
    intensity: str
    duration_min: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CostPrediction:
    """Personalized activity cost prediction with retained feature vector (Ref 110)."""

    candidate: ActivityCandidate
    base_cost: float
    predicted_cost: float
    feature_vector: tuple[float, float, float]
    weights_used: tuple[float, float, float]
    model_version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.to_dict(),
            "base_cost": self.base_cost,
            "predicted_cost": self.predicted_cost,
            "feature_vector": list(self.feature_vector),
            "weights_used": list(self.weights_used),
            "model_version": self.model_version,
        }


@dataclass(frozen=True)
class Recommendation:
    """Selected feasible activity and human-readable explanation (Ref 112)."""

    has_recommendation: bool
    selected: CostPrediction | None
    strain_band: str
    allowed_intensities: tuple[str, ...]
    capacity_budget: float
    remaining_after: float | None
    explanation: str
    candidates_evaluated: int
    candidates_feasible: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_recommendation": self.has_recommendation,
            "selected": self.selected.to_dict() if self.selected else None,
            "strain_band": self.strain_band,
            "allowed_intensities": list(self.allowed_intensities),
            "capacity_budget": self.capacity_budget,
            "remaining_after": self.remaining_after,
            "explanation": self.explanation,
            "candidates_evaluated": self.candidates_evaluated,
            "candidates_feasible": self.candidates_feasible,
        }


@dataclass(frozen=True)
class SessionObservation:
    """Observed session signals and recovery metrics (Ref 114)."""

    session_id: str
    user_id: str
    activity: str
    intensity: str
    duration_min: int
    resting_hr_bpm: float
    avg_hr_bpm: float | None
    hr_end_bpm: float | None
    hr_60s_bpm: float | None
    hr_quality_valid: bool = True
    quality_status: str = "valid"
    downstream_sleep_delta: float | None = None
    event_id: str = ""
    observed_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ObservedResponse:
    """Processed observed cost and recovery diagnostics (Ref 114)."""

    session_id: str
    event_id: str
    observed_cost: float | None
    hrr_60s_bpm: float | None
    hr_component: float
    recovery_penalty: float
    downstream_penalty: float
    valid: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelState:
    """Versioned personal model weights and capacity metadata (Ref 120)."""

    user_id: str
    version: int
    w0: float
    w1: float
    w2: float
    updated_at: str = field(default_factory=utc_now_iso)
    last_session_id: str | None = None

    @property
    def weights(self) -> tuple[float, float, float]:
        return (self.w0, self.w1, self.w2)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationUpdate:
    """Audit record for a single NLMS calibration attempt (Ref 116)."""

    session_id: str
    applied: bool
    reason: str
    error: float | None
    old_weights: tuple[float, float, float]
    new_weights: tuple[float, float, float]
    old_version: int
    new_version: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "applied": self.applied,
            "reason": self.reason,
            "error": self.error,
            "old_weights": list(self.old_weights),
            "new_weights": list(self.new_weights),
            "old_version": self.old_version,
            "new_version": self.new_version,
        }


@dataclass(frozen=True)
class SessionRecord:
    """Complete persisted session lifecycle record (Blueprint p. 5)."""

    session_id: str
    user_id: str
    date: str
    activity: str
    duration_min: int
    intensity: str
    pre_capacity: float
    predicted_cost: float
    strain_index: float
    load_excess: float
    feature_vector: tuple[float, float, float]
    model_version: int
    avg_hr: float | None = None
    hr_end: float | None = None
    hr_60s: float | None = None
    observed_cost: float | None = None
    error: float | None = None
    quality_status: str = "pending"
    calibrated: bool = False
    event_id: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "feature_vector": list(self.feature_vector),
        }
