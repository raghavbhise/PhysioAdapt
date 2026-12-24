"""History & Reports screen: sessions, charts, exports, and experiment viewer."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.state import get_store_and_pipeline


def render_reports() -> None:
    store, _, _ = get_store_and_pipeline()
    user_id = st.session_state["pa_user_id"]

    st.subheader("Session History, Calibration Trends & Reports")
    sessions = store.get_sessions(user_id)
    model_hist = store.get_model_history(user_id)

    if not sessions:
        st.info("No persisted sessions yet for this user. Plan and complete a session in the **Session & Wearable** tab.")
    else:
        df_s = pd.DataFrame(
            [
                {
                    "session_id": s.session_id,
                    "date": s.date,
                    "activity": s.activity,
                    "intensity": s.intensity,
                    "duration_min": s.duration_min,
                    "pre_capacity": round(s.pre_capacity, 2),
                    "predicted_cost": round(s.predicted_cost, 2),
                    "observed_cost": round(s.observed_cost, 2) if s.observed_cost is not None else None,
                    "error": round(s.error, 2) if s.error is not None else None,
                    "quality_status": s.quality_status,
                    "calibrated": s.calibrated,
                }
                for s in sessions
            ]
        )
        st.dataframe(df_s, width="stretch", hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig_cost = go.Figure()
            fig_cost.add_trace(go.Bar(x=df_s["session_id"], y=df_s["predicted_cost"], name="Predicted Cost"))
            fig_cost.add_trace(go.Bar(x=df_s["session_id"], y=df_s["observed_cost"], name="Observed Cost"))
            fig_cost.update_layout(
                title="Predicted vs Observed Activity Cost (Synthetic)",
                barmode="group",
                height=340,
                xaxis_title="Session",
                yaxis_title="Internal load units",
            )
            st.plotly_chart(fig_cost, width="stretch")

        with c2:
            fig_cap = go.Figure()
            fig_cap.add_trace(go.Scatter(x=df_s["session_id"], y=df_s["pre_capacity"], mode="lines+markers", name="Pre-session Capacity"))
            fig_cap.update_layout(
                title="Remaining Capacity Trend (Internal Units)",
                height=340,
                xaxis_title="Session",
                yaxis_title="Capacity units",
            )
            st.plotly_chart(fig_cap, width="stretch")

        # Export buttons
        snapshot = store.export_user_snapshot(user_id)
        e1, e2 = st.columns(2)
        e1.download_button(
            "Download JSON state snapshot",
            data=json.dumps(snapshot, indent=2),
            file_name=f"{user_id}_snapshot.json",
            mime="application/json",
            width="stretch",
        )
        e2.download_button(
            "Download sessions CSV",
            data=df_s.to_csv(index=False),
            file_name=f"{user_id}_sessions.csv",
            mime="text/csv",
            width="stretch",
        )

    if model_hist:
        st.markdown("#### Model Weight History (NLMS Calibration)")
        df_m = pd.DataFrame(model_hist)
        fig_w = go.Figure()
        for col, label in [("w0", "w0 (base)"), ("w1", "w1 (strain)"), ("w2", "w2 (load excess)")]:
            fig_w.add_trace(go.Scatter(x=df_m["version"], y=df_m[col], mode="lines+markers", name=label))
        fig_w.update_layout(height=300, xaxis_title="Model Version", yaxis_title="Weight Value")
        st.plotly_chart(fig_w, width="stretch")

    st.divider()
    st.markdown("#### Saved Experiment Runs (`results/`)")
    results_dir = Path(__file__).resolve().parents[1] / "results"
    runs = sorted([p for p in results_dir.glob("*") if p.is_dir()], reverse=True) if results_dir.exists() else []
    if not runs:
        st.caption("No saved experiment runs found yet. Run `python -m experiments.three_day`, `experiments.sensor_faults`, or `experiments.cohort`.")
    else:
        chosen = st.selectbox("Select run folder", options=runs, format_func=lambda p: p.name)
        manifest_path = chosen / "manifest.json"
        metrics_path = chosen / "metrics.json"
        if manifest_path.exists():
            with st.expander("Run manifest.json", expanded=False):
                st.json(json.loads(manifest_path.read_text(encoding="utf-8")))
        if metrics_path.exists():
            st.json(json.loads(metrics_path.read_text(encoding="utf-8")))
        for png in sorted(chosen.glob("*.png")):
            st.image(str(png), caption=png.name)
