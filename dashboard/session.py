"""Session & Virtual Wearable screen: candidates, OLED mock, fault injection, calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.state import (
    build_current_daily_input,
    current_date_iso,
    get_store_and_pipeline,
    refresh_sensor_sample,
)
from physioadapt.activity_cost import predict_cost
from physioadapt.models import SessionObservation
from physioadapt.recommendation import generate_candidates, get_strain_band
from simulation.body import simulate_true_session_response
from simulation.presets import make_demo_user_profile
from simulation.session_controller import SessionController

FAULT_OPTIONS = [
    "none",
    "loose_strap",
    "lost_contact",
    "unplugged_inertial",
    "open_thermistor",
    "combined",
]


def _render_oled_card(lines: list[str], buzzer_msg: str) -> None:
    content = "\n".join(lines)
    st.markdown(
        f"""
        <div style="background:#0E171D;color:#7FFFD4;font-family:monospace;padding:16px 20px;
                    border-radius:10px;border:3px solid #2A3F4C;box-shadow:0 2px 8px rgba(0,0,0,0.2);">
          <div style="font-size:11px;color:#6EA6B0;margin-bottom:6px;">SSD1306 VIRTUAL OLED (128×64 SIM)</div>
          <pre style="margin:0;color:#7FFFD4;background:transparent;border:none;font-size:14px;line-height:1.45;">{content}</pre>
          <div style="font-size:11px;color:#F6BD60;margin-top:8px;">FEEDBACK: {buzzer_msg}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_session() -> None:
    store, pipeline, cfg = get_store_and_pipeline()
    user_id = st.session_state["pa_user_id"]
    day_num = int(st.session_state["pa_day_num"])
    d_iso = current_date_iso()
    controller: SessionController = st.session_state["pa_controller"]

    st.subheader(f"Activity Recommendation & Virtual Wearable — Day {day_num}")

    col_left, col_right = st.columns([1.3, 1.0])

    with col_left:
        st.markdown("#### 1. Plan Session & Inspect Candidates")
        if st.button("Generate recommendation (persist pre-session prediction)", type="primary"):
            daily = build_current_daily_input()
            sid = f"{user_id}_day{day_num}_s{len(store.get_sessions(user_id)) + 1}"
            plan = pipeline.plan_session(daily, session_id=sid, time_context=daily.context, persist_prediction=True)
            st.session_state["pa_active_plan"] = plan
            st.session_state.pop("pa_last_calibration", None)

        plan = st.session_state.get("pa_active_plan")
        if plan is not None:
            rec = plan.recommendation
            if rec.has_recommendation and rec.selected is not None:
                st.success(rec.explanation)
            else:
                st.warning(rec.explanation)

            # Show candidate table with feasibility
            band, allowed = get_strain_band(plan.state.strain_index, cfg)
            c_rows = []
            for cand in generate_candidates(cfg):
                p = predict_cost(cand, plan.state, plan.model_state.weights, cfg, model_version=plan.model_state.version)
                in_band = cand.intensity in allowed
                in_budget = p.predicted_cost <= rec.capacity_budget + 1e-9
                is_sel = bool(rec.selected and rec.selected.candidate == cand)
                c_rows.append(
                    {
                        "Selected": "YES" if is_sel else "",
                        "Activity": cand.activity,
                        "Intensity": cand.intensity,
                        "Duration (min)": cand.duration_min,
                        "Predicted Cost": round(p.predicted_cost, 1),
                        "Strain Band OK": in_band,
                        "Within Budget": in_budget,
                    }
                )
            st.caption(f"Strain band: `{band}` | Allowed intensities: {', '.join(allowed)} | Budget: {rec.capacity_budget:.1f} units")
            st.dataframe(pd.DataFrame(c_rows), height=240, width="stretch", hide_index=True)
        else:
            st.info("Click **Generate recommendation** to run Baseline → State → Capacity → Cost → Recommend and persist the pre-session prediction.")

        st.markdown("#### 2. Fault Injection Controls (Virtual Sensors)")
        fault = st.selectbox(
            "Inject sensor fault",
            options=FAULT_OPTIONS,
            index=FAULT_OPTIONS.index(st.session_state.get("pa_fault", "none")),
            key="session_fault_select",
        )
        if st.button("Sample virtual sensors with selected fault"):
            st.session_state["pa_fault"] = fault
            payload = refresh_sensor_sample(cfg, user_id, fault, int(st.session_state["pa_seed"]))
            store.save_qualified_metrics(user_id, payload["qualified"], session_id=plan.session_id if plan else None)
            if not payload["qualified"]["hr_bpm"].valid:
                controller.emit_fault_alert(f"Fault `{fault}`: HR withheld ({payload['qualified']['hr_bpm'].reason})")
            st.rerun()

        sensor = st.session_state.get("pa_last_sensor", {})
        qm = sensor.get("qualified", {})
        if qm:
            q_rows = [
                {
                    "Metric": name,
                    "Value": f"{m.value:.2f} {m.unit}" if (m.value is not None and m.valid) else "WITHHELD",
                    "Confidence": round(m.confidence, 3),
                    "Valid": m.valid,
                    "Reason": m.reason,
                    "Simulated": m.simulated,
                }
                for name, m in qm.items()
            ]
            st.dataframe(pd.DataFrame(q_rows), width="stretch", hide_index=True)

    with col_right:
        st.markdown("#### 3. Virtual OLED Wearable & Session Control")
        plan = st.session_state.get("pa_active_plan")
        sensor = st.session_state.get("pa_last_sensor", {})
        hr_q = sensor.get("qualified", {}).get("hr_bpm")

        if plan and plan.recommendation.has_recommendation and plan.recommendation.selected:
            sel = plan.recommendation.selected
            oled_lines = [
                f"DAY {day_num}  CAP: {plan.capacity.remaining_capacity:5.1f} u",
                f"S:{plan.state.strain_index:.2f}  Lx:{plan.state.load_excess:.2f}",
                f"REC: {sel.candidate.duration_min}m {sel.candidate.intensity[:5].upper()}",
                f"     {sel.candidate.activity.upper()} ({sel.predicted_cost:.1f}u)",
                f"HRQ: {'OK' if (hr_q and hr_q.valid) else 'BAD'} ({hr_q.confidence:.2f})" if hr_q else "HRQ: --",
                f"STATE: {'RUNNING' if controller.active else ('60s REC' if controller.recovery_pending else 'READY')}",
            ]
        else:
            oled_lines = [
                f"DAY {day_num}  {d_iso}",
                "PHYSIOADAPT v0.1",
                "SYNTHETIC DEMO",
                f"FAULT: {st.session_state.get('pa_fault', 'none').upper()}",
                f"HRQ: {'OK' if (hr_q and hr_q.valid) else 'BAD'}" if hr_q else "HRQ: --",
                "AWAITING PLAN...",
            ]

        snap = controller.status_snapshot()
        _render_oled_card(oled_lines, snap["last_event"])

        st.write("")
        b1, b2, b3 = st.columns(3)
        can_act = bool(plan and plan.recommendation.has_recommendation and plan.recommendation.selected)
        if b1.button("Start session", disabled=not can_act or controller.active, width="stretch"):
            sel = plan.recommendation.selected
            controller.start_session(plan.session_id, sel.candidate.activity, sel.candidate.intensity, sel.candidate.duration_min)
            st.rerun()

        if b2.button("Stop → 60s Rec", disabled=not controller.active, width="stretch"):
            controller.stop_session()
            st.rerun()

        if b3.button("Observe & Calibrate", disabled=not can_act, width="stretch"):
            sel = plan.recommendation.selected
            daily = build_current_daily_input()
            profile = make_demo_user_profile(seed=int(st.session_state["pa_seed"]), user_id=user_id)
            rng = np.random.default_rng(int(st.session_state["pa_seed"]) + day_num * 101)
            truth = simulate_true_session_response(
                profile=profile,
                activity=sel.candidate.activity,
                intensity=sel.candidate.intensity,
                duration_min=sel.candidate.duration_min,
                resting_hr_bpm=float(daily.resting_hr_bpm or 60.0),
                strain_index=plan.state.strain_index,
                load_excess=plan.state.load_excess,
                config=cfg,
                rng=rng,
                noise_scale=0.5,
            )
            hr_valid_flag = bool(hr_q.valid) if hr_q is not None else True
            obs = SessionObservation(
                session_id=plan.session_id,
                user_id=user_id,
                activity=sel.candidate.activity,
                intensity=sel.candidate.intensity,
                duration_min=sel.candidate.duration_min,
                resting_hr_bpm=float(daily.resting_hr_bpm or 60.0),
                avg_hr_bpm=truth.true_avg_hr_bpm if hr_valid_flag else None,
                hr_end_bpm=truth.true_hr_end_bpm if hr_valid_flag else None,
                hr_60s_bpm=truth.true_hr_60s_bpm if hr_valid_flag else None,
                hr_quality_valid=hr_valid_flag,
                quality_status="valid" if hr_valid_flag else f"fault_{st.session_state.get('pa_fault', 'bad')}",
                event_id=f"{plan.session_id}:immediate",
            )
            resp, cal, new_model = pipeline.complete_session(obs)
            controller.complete_recovery_window()
            if cal.applied and cal.error is not None:
                controller.emit_calibrated(cal.error)
            else:
                controller.emit_fault_alert(f"Calibration skipped: {cal.reason}")
            st.session_state["pa_last_calibration"] = {
                "response": resp,
                "calibration": cal,
                "new_model": new_model,
                "predicted_cost": sel.predicted_cost,
                "pre_capacity": plan.capacity.remaining_capacity,
            }
            st.rerun()

        last_cal = st.session_state.get("pa_last_calibration")
        if last_cal is not None:
            st.markdown("#### 4. Response & Calibration Result")
            resp = last_cal["response"]
            cal = last_cal["calibration"]
            new_m = last_cal["new_model"]
            if cal.applied:
                st.success(f"Model updated: v{cal.old_version} → v{cal.new_version} (idempotent per session_id)")
            else:
                st.warning(f"Calibration NOT applied — reason: `{cal.reason}`")

            c1, c2, c3 = st.columns(3)
            c1.metric("Predicted Cost", f"{last_cal['predicted_cost']:.1f}")
            c2.metric("Observed Cost", f"{resp.observed_cost:.1f}" if resp.observed_cost is not None else "Invalid")
            c3.metric("Error (obs - pred)", f"{cal.error:+.1f}" if cal.error is not None else "n/a")

            st.table(
                pd.DataFrame(
                    {
                        "Weight": ["w0 (base)", "w1 (strain)", "w2 (load excess)"],
                        "Before": [round(x, 4) for x in cal.old_weights],
                        "After": [round(x, 4) for x in cal.new_weights],
                    }
                )
            )
            st.caption(f"60s HRR: {resp.hrr_60s_bpm:.1f} bpm" if resp.hrr_60s_bpm is not None else f"HRR unavailable ({resp.reason})")
            st.caption(f"Current stored model: v{new_m.version}")
