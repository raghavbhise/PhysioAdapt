"""Runtime orchestration connecting engines 100–120 in a closed loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from physioadapt.baseline import build_baseline
from physioadapt.calibration import nlms_update
from physioadapt.capacity import estimate_capacity
from physioadapt.models import (
    BaselineState,
    CalibrationUpdate,
    CapacityEstimate,
    CurrentState,
    DailyInput,
    ModelState,
    ObservedResponse,
    Recommendation,
    SessionObservation,
    SessionRecord,
)
from physioadapt.recommendation import recommend_activity
from physioadapt.response import evaluate_response
from physioadapt.storage import PhysioAdaptStore


@dataclass(frozen=True)
class PreSessionPlan:
    """Output of the pre-session planning phase (persisted prior to observation)."""

    session_id: str
    baseline: BaselineState
    state: CurrentState
    capacity: CapacityEstimate
    recommendation: Recommendation
    model_state: ModelState


class PhysioAdaptPipeline:
    """Shared deterministic orchestrator for Streamlit, CLI experiments, and tests."""

    def __init__(self, store: PhysioAdaptStore, config: dict[str, Any]) -> None:
        self.store = store
        self.config = config
        w_cfg = config.get("cost", {}).get("initial_weights", {})
        self.initial_weights = (
            float(w_cfg.get("w0", 1.00)),
            float(w_cfg.get("w1", 0.30)),
            float(w_cfg.get("w2", 0.20)),
        )

    def ensure_user(self, user_id: str, profile_type: str = "synthetic") -> ModelState:
        return self.store.ensure_user(
            user_id=user_id,
            initial_weights=self.initial_weights,
            profile_type=profile_type,
        )

    def plan_session(
        self,
        daily_input: DailyInput,
        *,
        session_id: str,
        time_context: str = "morning",
        persist_prediction: bool = True,
    ) -> PreSessionPlan:
        """Execute BASELINE -> STATE -> CAPACITY -> COST -> RECOMMEND and persist prediction."""
        model = self.ensure_user(daily_input.user_id)
        history = self.store.get_daily_history(daily_input.user_id, before_date=daily_input.date)
        baseline = build_baseline(
            history,
            self.config,
            target_date=daily_input.date,
            user_id=daily_input.user_id,
        )
        from physioadapt.state import estimate_state

        state = estimate_state(
            daily_input,
            baseline,
            (daily_input.acute_load, daily_input.chronic_load),
            self.config,
        )
        consumed = self.store.get_consumed_load(daily_input.user_id, daily_input.date)
        capacity = estimate_capacity(
            state,
            model.weights,
            time_context,
            self.config,
            consumed_load=consumed,
        )
        rec = recommend_activity(
            state,
            capacity,
            model.weights,
            self.config,
            model_version=model.version,
        )

        # Persist daily record and baseline snapshot
        self.store.upsert_daily_input(daily_input)
        self.store.save_baseline_state(baseline, state.strain_index, state.load_excess)

        # Persist pre-session prediction strictly before observation
        if persist_prediction and rec.has_recommendation and rec.selected is not None:
            sel = rec.selected
            self.store.persist_pre_session(
                SessionRecord(
                    session_id=session_id,
                    user_id=daily_input.user_id,
                    date=daily_input.date,
                    activity=sel.candidate.activity,
                    duration_min=sel.candidate.duration_min,
                    intensity=sel.candidate.intensity,
                    pre_capacity=capacity.remaining_capacity,
                    predicted_cost=sel.predicted_cost,
                    strain_index=state.strain_index,
                    load_excess=state.load_excess,
                    feature_vector=sel.feature_vector,
                    model_version=model.version,
                    quality_status="pending",
                    event_id="",
                )
            )

        return PreSessionPlan(
            session_id=session_id,
            baseline=baseline,
            state=state,
            capacity=capacity,
            recommendation=rec,
            model_state=model,
        )

    def complete_session(
        self,
        observation: SessionObservation,
    ) -> tuple[ObservedResponse, CalibrationUpdate, ModelState]:
        """Execute OBSERVE -> CALIBRATE -> ATOMIC STORE UPDATE."""
        existing = self.store.get_session(observation.session_id)
        model = self.ensure_user(observation.user_id)
        if existing is None:
            raise KeyError(f"Pre-session record not found for session_id={observation.session_id!r}")
        if existing.user_id != observation.user_id:
            raise PermissionError("Session user_id mismatch (cross-user isolation enforced)")

        event_id = observation.event_id or f"{observation.session_id}:immediate"
        duplicate_event = self.store.is_event_processed(event_id)

        response = evaluate_response(observation, self.config)
        new_model, cal = nlms_update(
            model,
            session_id=observation.session_id,
            predicted_cost=existing.predicted_cost,
            observed_cost=response.observed_cost,
            feature_vector=existing.feature_vector,
            valid=response.valid and not duplicate_event,
            already_calibrated=existing.calibrated or duplicate_event,
            config=self.config,
        )
        if duplicate_event and not cal.applied:
            cal = CalibrationUpdate(
                session_id=observation.session_id,
                applied=False,
                reason="duplicate_event_id",
                error=cal.error,
                old_weights=cal.old_weights,
                new_weights=cal.new_weights,
                old_version=cal.old_version,
                new_version=cal.new_version,
            )

        # Preserve prior valid state if a duplicate event arrives later
        q_status = (
            existing.quality_status
            if duplicate_event
            else ("valid" if response.valid else response.reason)
        )
        self.store.commit_session_and_calibration(
            session_id=observation.session_id,
            user_id=observation.user_id,
            event_id=event_id,
            avg_hr=observation.avg_hr_bpm if not duplicate_event else existing.avg_hr,
            hr_end=observation.hr_end_bpm if not duplicate_event else existing.hr_end,
            hr_60s=observation.hr_60s_bpm if not duplicate_event else existing.hr_60s,
            observed_cost=response.observed_cost if not duplicate_event else existing.observed_cost,
            error=cal.error if not duplicate_event else existing.error,
            quality_status=q_status,
            new_model_state=new_model,
            calibration=cal,
        )
        return response, cal, new_model
