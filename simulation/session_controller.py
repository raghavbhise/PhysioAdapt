"""Simulation component 508: Session controller for start/stop, 60s recovery & feedback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class FeedbackEvent:
    """Simulated buzzer/vibration alert event emitted by the virtual wearable."""

    event_type: str  # "start", "stop", "recovery_ready", "fault_alert", "calibrated"
    buzzer_ms: int
    vibrate_ms: int
    message: str


@dataclass
class SessionController:
    """Tracks live session lifecycle, 60-second recovery window, and feedback events."""

    active: bool = False
    session_id: str | None = None
    activity: str | None = None
    intensity: str | None = None
    duration_min: int = 0
    elapsed_s: int = 0
    recovery_pending: bool = False
    recovery_elapsed_s: int = 0
    events: list[FeedbackEvent] = field(default_factory=list)

    def start_session(self, session_id: str, activity: str, intensity: str, duration_min: int) -> None:
        self.active = True
        self.session_id = session_id
        self.activity = activity
        self.intensity = intensity
        self.duration_min = duration_min
        self.elapsed_s = 0
        self.recovery_pending = False
        self.recovery_elapsed_s = 0
        self.events.append(
            FeedbackEvent("start", buzzer_ms=120, vibrate_ms=200, message=f"Started {duration_min}m {intensity} {activity}")
        )

    def stop_session(self) -> None:
        self.active = False
        self.elapsed_s = self.duration_min * 60
        self.recovery_pending = True
        self.recovery_elapsed_s = 0
        self.events.append(
            FeedbackEvent("stop", buzzer_ms=200, vibrate_ms=250, message="Session stopped — hold still for 60s HR recovery")
        )

    def complete_recovery_window(self) -> None:
        self.recovery_pending = False
        self.recovery_elapsed_s = 60
        self.events.append(
            FeedbackEvent("recovery_ready", buzzer_ms=100, vibrate_ms=150, message="60s recovery HR captured")
        )

    def emit_fault_alert(self, message: str) -> None:
        self.events.append(
            FeedbackEvent("fault_alert", buzzer_ms=400, vibrate_ms=400, message=message)
        )

    def emit_calibrated(self, error: float) -> None:
        self.events.append(
            FeedbackEvent("calibrated", buzzer_ms=80, vibrate_ms=120, message=f"Model calibrated (error {error:+.1f} units)")
        )

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "session_id": self.session_id,
            "activity": self.activity,
            "intensity": self.intensity,
            "duration_min": self.duration_min,
            "recovery_pending": self.recovery_pending,
            "recovery_elapsed_s": self.recovery_elapsed_s,
            "last_event": self.events[-1].message if self.events else "Idle",
        }
