"""Overview screen: simulated vitals, capacity, strain, and morning presets."""

from __future__ import annotations

import streamlit as st

from dashboard.state import (
    build_current_daily_input,
    current_date_iso,
    get_store_and_pipeline,
    reset_demo_user,
)
from physioadapt.baseline import build_baseline
from physioadapt.capacity import estimate_capacity
from physioadapt.state import estimate_state
from simulation.presets import RECOVERY_PRESETS


def render_overview() -> None:
    store, pipeline, cfg = get_store_and_pipeline()
    user_id = st.session_state["pa_user_id"]
    day_num = int(st.session_state["pa_day_num"])
    d_iso = current_date_iso()

    st.subheader(f"Morning Recovery Overview — Day {day_num} ({d_iso})")
    st.caption(
        "SYNTHETIC SIMULATION: All sensor readings, sleep scores, and SpO₂ values are simulated and unvalidated. "
        "Capacity units represent internal model load units, NOT medical clearance."
    )

    # Morning preset selector & day controls
    col_p1, col_p2, col_p3, col_p4 = st.columns([2, 1, 1, 1])
    with col_p1:
        preset_key = st.selectbox(
            "Morning recovery preset",
            options=list(RECOVERY_PRESETS.keys()),
            index=list(RECOVERY_PRESETS.keys()).index(st.session_state.get("pa_preset", "good_recovery")),
            format_func=lambda k: RECOVERY_PRESETS[k]["label"],
            key="overview_preset_select",
        )
    with col_p2:
        if st.button("Apply preset", width="stretch"):
            st.session_state["pa_preset"] = preset_key
            st.session_state["pa_inputs"] = dict(RECOVERY_PRESETS[preset_key])
            st.session_state.pop("pa_active_plan", None)
            st.rerun()
    with col_p3:
        if st.button("Advance day →", width="stretch"):
            # Save current day's input to history before moving to next day
            store.upsert_daily_input(build_current_daily_input())
            st.session_state["pa_day_num"] = day_num + 1
            st.session_state.pop("pa_active_plan", None)
            st.session_state.pop("pa_last_calibration", None)
            # Cycle illustrative default presets for days 1-3
            next_cycle = {2: "poor_recovery", 3: "partial_recovery"}.get(day_num + 1)
            if next_cycle:
                st.session_state["pa_preset"] = next_cycle
                st.session_state["pa_inputs"] = dict(RECOVERY_PRESETS[next_cycle])
            st.rerun()
    with col_p4:
        if st.button("Reset user", width="stretch"):
            reset_demo_user(user_id)
            st.rerun()

    # Editable synthetic inputs
    inp = st.session_state["pa_inputs"]
    with st.expander("Edit synthetic morning inputs", expanded=False):
        with st.form("edit_daily_inputs_form"):
            c1, c2, c3 = st.columns(3)
            rhr = c1.number_input("Resting HR (bpm)", 35.0, 130.0, float(inp["resting_hr_bpm"]), 0.5)
            hrv = c2.number_input("HRV RMSSD (ms)", 10.0, 180.0, float(inp["hrv_ms"]), 1.0)
            sh = c3.number_input("Sleep hours", 2.0, 14.0, float(inp["sleep_hours"]), 0.1)
            c4, c5, c6 = st.columns(3)
            sq = c4.number_input("Sleep quality (0–100)", 0.0, 100.0, float(inp["sleep_quality"]), 1.0)
            al = c5.number_input("Acute load (7d)", 0.0, 150.0, float(inp["acute_load"]), 1.0)
            cl = c6.number_input("Chronic load (28d)", 5.0, 150.0, float(inp["chronic_load"]), 1.0)
            ctx = st.selectbox(
                "Time context",
                options=["morning", "midday", "afternoon", "evening", "night"],
                index=["morning", "midday", "afternoon", "evening", "night"].index(inp.get("context", "morning")),
            )
            if st.form_submit_button("Update inputs"):
                st.session_state["pa_inputs"] = {
                    "label": "Custom",
                    "resting_hr_bpm": rhr,
                    "hrv_ms": hrv,
                    "sleep_hours": sh,
                    "sleep_quality": sq,
                    "acute_load": al,
                    "chronic_load": cl,
                    "context": ctx,
                }
                st.session_state.pop("pa_active_plan", None)
                st.rerun()

    # Compute snapshot (read-only on rerun; never mutates model state)
    daily = build_current_daily_input()
    model = pipeline.ensure_user(user_id)
    history = store.get_daily_history(user_id, before_date=daily.date)
    baseline = build_baseline(history, cfg, target_date=daily.date, user_id=user_id)
    state = estimate_state(daily, baseline, (daily.acute_load, daily.chronic_load), cfg)
    consumed = store.get_consumed_load(user_id, daily.date)
    cap = estimate_capacity(state, model.weights, daily.context, cfg, consumed_load=consumed)

    # Top-level metrics row
    sensor = st.session_state.get("pa_last_sensor", {})
    qm = sensor.get("qualified", {})
    hr_q = qm.get("hr_bpm")
    spo2_q = qm.get("spo2_pct")
    temp_q = qm.get("skin_temp_c")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Remaining Capacity (internal)", f"{cap.remaining_capacity:.1f} units", f"Gross {cap.gross_capacity:.1f}")
    m2.metric("Strain Index (S)", f"{state.strain_index:.2f}", state.data_status)
    m3.metric("Load Excess (Lx)", f"{state.load_excess:.2f}", f"Acute {daily.acute_load:.0f} / Chron {daily.chronic_load:.0f}")
    m4.metric("Model Version", f"v{model.version}", f"w=({model.w0:.2f}, {model.w1:.2f}, {model.w2:.2f})")

    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Resting HR (synth)", f"{daily.resting_hr_bpm:.1f} bpm", f"BL {baseline.metrics['resting_hr_bpm'].mean:.1f}" if "resting_hr_bpm" in baseline.metrics else "warm-up")
    s2.metric("HRV RMSSD (synth)", f"{daily.hrv_ms:.0f} ms", f"BL {baseline.metrics['hrv_ms'].mean:.0f}" if "hrv_ms" in baseline.metrics else "warm-up")
    s3.metric("Sleep (synth)", f"{daily.sleep_hours:.1f} h", f"Q {daily.sleep_quality:.0f}/100")
    s4.metric(
        "SpO₂ (sim/unvalidated)",
        f"{spo2_q.value:.1f}%" if (spo2_q and spo2_q.valid and spo2_q.value is not None) else "Withheld",
        f"conf {spo2_q.confidence:.2f}" if spo2_q else "n/a",
    )
    s5.metric(
        "Skin Temp (synth)",
        f"{temp_q.value:.1f} °C" if (temp_q and temp_q.valid and temp_q.value is not None) else "Rejected",
        temp_q.reason if temp_q else "n/a",
    )

    if hr_q is not None:
        status_fn = st.success if hr_q.valid else st.warning
        status_fn(
            f"Live Sensor Quality Gate (fault=`{sensor.get('fault', 'none')}`): "
            f"HR={'VALID' if hr_q.valid else 'WITHHELD'} (confidence={hr_q.confidence:.2f}, reason=`{hr_q.reason}`)"
        )

    st.info(
        f"Personal baseline window: {baseline.history_days} prior day(s) "
        f"({'warm-up' if baseline.warm_up else 'ready'}). "
        f"Consumed load today: {consumed:.1f} units. Sensitivity factor: {cap.sensitivity_factor:.2f}×, "
        f"time-of-day factor ({daily.context}): {cap.time_of_day_factor:.2f}×."
    )
