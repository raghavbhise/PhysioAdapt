"""Session state and SQLite storage adapter for the Streamlit UI."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from physioadapt.config import load_config
from physioadapt.models import DailyInput
from physioadapt.pipeline import PhysioAdaptPipeline
from physioadapt.quality import qualify
from physioadapt.sensing import process_window
from physioadapt.storage import PhysioAdaptStore
from simulation.presets import RECOVERY_PRESETS, make_burn_in_history, make_demo_user_profile
from simulation.sensors import synthesize_sensor_window
from simulation.session_controller import SessionController

DEFAULT_DB_PATH = Path(__file__).resolve().parents[1] / "data" / "generated" / "physioadapt.db"


def get_store_and_pipeline(db_path: Path | None = None) -> tuple[PhysioAdaptStore, PhysioAdaptPipeline, dict[str, Any]]:
    cfg = load_config()
    resolved_db = str(db_path or DEFAULT_DB_PATH)
    if "pa_store_path" not in st.session_state or st.session_state["pa_store_path"] != resolved_db:
        old = st.session_state.get("pa_store")
        if old is not None:
            try:
                old.close()
            except Exception:
                pass
        st.session_state["pa_store"] = PhysioAdaptStore(resolved_db)
        st.session_state["pa_store_path"] = resolved_db

    store: PhysioAdaptStore = st.session_state["pa_store"]
    pipeline = PhysioAdaptPipeline(store, cfg)
    return store, pipeline, cfg


def init_demo_state(user_id: str = "demo_user_001", seed: int = 42, burn_in_days: int = 14) -> None:
    """Initialize session_state defaults and seed burn-in history once per fresh user."""
    store, pipeline, cfg = get_store_and_pipeline()

    if "pa_user_id" not in st.session_state:
        st.session_state["pa_user_id"] = user_id
    if "pa_day_num" not in st.session_state:
        st.session_state["pa_day_num"] = 1
    if "pa_seed" not in st.session_state:
        st.session_state["pa_seed"] = seed
    if "pa_fault" not in st.session_state:
        st.session_state["pa_fault"] = "none"
    if "pa_controller" not in st.session_state:
        st.session_state["pa_controller"] = SessionController()
    if "pa_preset" not in st.session_state:
        st.session_state["pa_preset"] = "good_recovery"
    if "pa_inputs" not in st.session_state:
        st.session_state["pa_inputs"] = dict(RECOVERY_PRESETS["good_recovery"])

    active_user = st.session_state["pa_user_id"]
    pipeline.ensure_user(active_user, profile_type="demo_moderate_responder")
    history = store.get_daily_history(active_user)
    if not history:
        profile = make_demo_user_profile(seed=seed, user_id=active_user)
        start_eval = date(2026, 1, 1)
        burn_start = (start_eval - timedelta(days=burn_in_days)).isoformat()
        for d in make_burn_in_history(
            active_user,
            days=burn_in_days,
            start_date=burn_start,
            base_rhr=profile.base_rhr_bpm,
            base_hrv=profile.base_hrv_ms,
            base_sleep_h=profile.base_sleep_hours,
            base_sleep_q=profile.base_sleep_quality,
            seed=seed,
        ):
            store.upsert_daily_input(d)

    if "pa_last_sensor" not in st.session_state:
        refresh_sensor_sample(cfg, active_user, st.session_state["pa_fault"], seed)


def current_date_iso() -> str:
    base = date(2026, 1, 1)
    return (base + timedelta(days=int(st.session_state.get("pa_day_num", 1)) - 1)).isoformat()


def build_current_daily_input() -> DailyInput:
    inp = st.session_state["pa_inputs"]
    return DailyInput(
        user_id=st.session_state["pa_user_id"],
        date=current_date_iso(),
        resting_hr_bpm=float(inp["resting_hr_bpm"]),
        hrv_ms=float(inp["hrv_ms"]),
        sleep_hours=float(inp["sleep_hours"]),
        sleep_quality=float(inp["sleep_quality"]),
        acute_load=float(inp["acute_load"]),
        chronic_load=float(inp["chronic_load"]),
        context=str(inp.get("context", "morning")),
    )


def refresh_sensor_sample(cfg: dict[str, Any], user_id: str, fault: str, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed + int(st.session_state.get("pa_day_num", 1)) * 17)
    rhr = float(st.session_state.get("pa_inputs", {}).get("resting_hr_bpm", 60.0))
    raw, truth = synthesize_sensor_window(
        true_hr_bpm=rhr,
        true_spo2_pct=98.0,
        motion_amp_g=0.02,
        step_hz=0.0,
        skin_temp_c=33.8,
        fault=fault,
        timestamp=f"{current_date_iso()}T08:00:00Z",
        config=cfg,
        rng=rng,
    )
    est = process_window(raw, cfg)
    qm = qualify(est, est.get("aligned_motion"), cfg)
    payload = {"estimates": est, "qualified": qm, "fault": fault, "truth_eval_only": truth}
    st.session_state["pa_last_sensor"] = payload
    return payload


def reset_demo_user(user_id: str | None = None) -> None:
    store, _, cfg = get_store_and_pipeline()
    uid = user_id or st.session_state.get("pa_user_id", "demo_user_001")
    store.reset_user(uid)
    st.session_state["pa_day_num"] = 1
    st.session_state["pa_preset"] = "good_recovery"
    st.session_state["pa_inputs"] = dict(RECOVERY_PRESETS["good_recovery"])
    st.session_state["pa_fault"] = "none"
    st.session_state["pa_controller"] = SessionController()
    st.session_state.pop("pa_active_plan", None)
    st.session_state.pop("pa_last_calibration", None)
    st.session_state.pop("pa_last_sensor", None)
    init_demo_state(user_id=uid, seed=int(st.session_state.get("pa_seed", 42)))
