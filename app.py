"""PhysioAdapt Streamlit Wearable Simulator & Dashboard entry point.

Run locally:
  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from dashboard.overview import render_overview
from dashboard.reports import render_reports
from dashboard.session import render_session
from dashboard.state import init_demo_state


def main() -> None:
    st.set_page_config(
        page_title="PhysioAdapt — Synthetic Wearable Simulator",
        page_icon="⌚",
        layout="wide",
    )

    init_demo_state()

    with st.sidebar:
        st.title("PhysioAdapt")
        st.caption("Research & Wellness Prototype · v0.1.0")
        page = st.radio(
            "Navigation",
            options=["Overview & Presets", "Session & Wearable", "History & Reports"],
            index=0,
        )
        st.divider()
        st.text_input("Active synthetic user ID", value=st.session_state["pa_user_id"], key="sidebar_uid", disabled=True)
        st.write(f"**Simulated Day:** {st.session_state['pa_day_num']}")
        st.write(f"**Active Fault:** `{st.session_state['pa_fault']}`")
        st.warning(
            "Not a clinically validated device. Capacity units are internal model representations, "
            "not safe exertion thresholds. SpO₂ is simulated and unvalidated."
        )

    st.title("PhysioAdapt Interactive Simulator")
    if page == "Overview & Presets":
        render_overview()
    elif page == "Session & Wearable":
        render_session()
    else:
        render_reports()


if __name__ == "__main__":
    main()
