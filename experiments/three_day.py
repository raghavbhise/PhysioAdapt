"""Experiment B: Three-day closed-loop adaptation demonstration.

Usage:
  python -m experiments.three_day --config configs/three_day.json
"""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.utils import create_run_dir, write_manifest
from physioadapt.config import load_config
from physioadapt.models import DailyInput, SessionObservation
from physioadapt.pipeline import PhysioAdaptPipeline
from physioadapt.storage import PhysioAdaptStore
from simulation.body import simulate_true_session_response
from simulation.presets import make_burn_in_history, make_demo_user_profile


def run_three_day(config_path: str | Path = "configs/three_day.json", results_dir: str | Path = "results") -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    user_id = str(cfg.get("user_id", "demo_user_001"))
    burn_in_days = int(cfg.get("burn_in_days", 14))
    rng = np.random.default_rng(seed)

    profile = make_demo_user_profile(seed=seed, user_id=user_id)
    run_dir = create_run_dir("three_day", seed, results_dir)
    store = PhysioAdaptStore(run_dir / "three_day.db")
    pipeline = PhysioAdaptPipeline(store, cfg)
    pipeline.ensure_user(user_id, profile_type=profile.profile_type)

    start_eval = date(2026, 1, 1)
    burn_start = (start_eval - timedelta(days=burn_in_days)).isoformat()
    for d in make_burn_in_history(
        user_id,
        days=burn_in_days,
        start_date=burn_start,
        base_rhr=profile.base_rhr_bpm,
        base_hrv=profile.base_hrv_ms,
        base_sleep_h=profile.base_sleep_hours,
        base_sleep_q=profile.base_sleep_quality,
        seed=seed,
    ):
        store.upsert_daily_input(d)

    rows: list[dict[str, Any]] = []
    for item in cfg.get("days", []):
        day_num = int(item["day"])
        d_str = (start_eval + timedelta(days=day_num - 1)).isoformat()
        di_raw = item["daily_input"]
        daily = DailyInput(
            user_id=user_id,
            date=d_str,
            resting_hr_bpm=float(di_raw["resting_hr_bpm"]),
            hrv_ms=float(di_raw["hrv_ms"]),
            sleep_hours=float(di_raw["sleep_hours"]),
            sleep_quality=float(di_raw["sleep_quality"]),
            acute_load=float(di_raw["acute_load"]),
            chronic_load=float(di_raw["chronic_load"]),
            context=str(di_raw.get("context", "morning")),
        )
        sid = f"{user_id}_day{day_num}"
        plan = pipeline.plan_session(daily, session_id=sid, time_context=daily.context)
        rec = plan.recommendation
        if not rec.has_recommendation or rec.selected is None:
            rows.append(
                {
                    "day": day_num,
                    "label": item.get("label", ""),
                    "date": d_str,
                    "strain_index": round(plan.state.strain_index, 4),
                    "load_excess": round(plan.state.load_excess, 4),
                    "capacity": round(plan.capacity.remaining_capacity, 2),
                    "recommendation": "none",
                    "predicted_cost": None,
                    "observed_cost": None,
                    "error": None,
                    "w0_after": round(plan.model_state.w0, 4),
                    "w1_after": round(plan.model_state.w1, 4),
                    "w2_after": round(plan.model_state.w2, 4),
                }
            )
            continue

        sel = rec.selected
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
        obs = SessionObservation(
            session_id=sid,
            user_id=user_id,
            activity=sel.candidate.activity,
            intensity=sel.candidate.intensity,
            duration_min=sel.candidate.duration_min,
            resting_hr_bpm=float(daily.resting_hr_bpm or 60.0),
            avg_hr_bpm=truth.true_avg_hr_bpm,
            hr_end_bpm=truth.true_hr_end_bpm,
            hr_60s_bpm=truth.true_hr_60s_bpm,
            hr_quality_valid=True,
            quality_status="valid",
            event_id=f"{sid}:immediate",
        )
        resp, cal, new_model = pipeline.complete_session(obs)
        rows.append(
            {
                "day": day_num,
                "label": item.get("label", ""),
                "date": d_str,
                "strain_index": round(plan.state.strain_index, 4),
                "load_excess": round(plan.state.load_excess, 4),
                "capacity": round(plan.capacity.remaining_capacity, 2),
                "activity": sel.candidate.activity,
                "intensity": sel.candidate.intensity,
                "duration_min": sel.candidate.duration_min,
                "recommendation": f"{sel.candidate.duration_min} min {sel.candidate.intensity} {sel.candidate.activity}",
                "predicted_cost": round(sel.predicted_cost, 2),
                "observed_cost": round(resp.observed_cost or 0.0, 2),
                "true_cost_eval_only": round(truth.true_cost, 2),
                "error": round(cal.error or 0.0, 2),
                "hrr_60s_bpm": round(resp.hrr_60s_bpm or 0.0, 2),
                "w0_after": round(new_model.w0, 4),
                "w1_after": round(new_model.w1, 4),
                "w2_after": round(new_model.w2, 4),
                "calibrated": cal.applied,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(run_dir / "three_day_trace.csv", index=False)

    snapshot = store.export_user_snapshot(user_id)
    with (run_dir / "state_snapshot.json").open("w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)

    valid_errs = [abs(r["error"]) for r in rows if r["error"] is not None]
    metrics = {
        "days": len(rows),
        "mae": round(float(np.mean(valid_errs)), 4) if valid_errs else None,
        "final_weights": {
            "w0": rows[-1]["w0_after"],
            "w1": rows[-1]["w1_after"],
            "w2": rows[-1]["w2_after"],
        }
        if rows
        else None,
        "true_weights_eval_only": {
            "w0": profile.true_w0,
            "w1": profile.true_w1,
            "w2": profile.true_w2,
        },
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Diagnostic plot: capacity, predicted vs observed cost, and weight trajectories
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    days_x = df["day"].values

    axes[0].bar(days_x, df["capacity"].values, color=["#0F6E6E", "#C85A32", "#3A7CA5"])
    axes[0].set_title("Remaining Capacity (internal units)")
    axes[0].set_xlabel("Day")
    axes[0].set_xticks(days_x)
    axes[0].set_ylim(0, 120)

    w = 0.35
    axes[1].bar(days_x - w / 2, df["predicted_cost"].fillna(0).values, width=w, label="Predicted", color="#3A7CA5")
    axes[1].bar(days_x + w / 2, df["observed_cost"].fillna(0).values, width=w, label="Observed", color="#0F6E6E")
    axes[1].set_title("Predicted vs Observed Cost")
    axes[1].set_xlabel("Day")
    axes[1].set_xticks(days_x)
    axes[1].legend()

    axes[2].plot(days_x, df["w0_after"].values, marker="o", label="w0 (base)")
    axes[2].plot(days_x, df["w1_after"].values, marker="s", label="w1 (strain)")
    axes[2].plot(days_x, df["w2_after"].values, marker="^", label="w2 (load excess)")
    axes[2].set_title("NLMS Weight Trajectory")
    axes[2].set_xlabel("Day")
    axes[2].set_xticks(days_x)
    axes[2].legend()

    fig.suptitle("PhysioAdapt Experiment B — Three-Day Adaptation (Synthetic)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(run_dir / "three_day_plot.png", dpi=150)
    plt.close(fig)

    write_manifest(run_dir, experiment_name="three_day", seed=seed, config=cfg, extra={"metrics_file": "metrics.json"})
    store.close()
    return {"run_dir": str(run_dir), "metrics": metrics, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhysioAdapt three-day adaptation demo.")
    parser.add_argument("--config", default="configs/three_day.json", help="Path to config JSON")
    parser.add_argument("--results-dir", default="results", help="Output directory")
    args = parser.parse_args()
    result = run_three_day(args.config, args.results_dir)
    print(f"Run saved to: {result['run_dir']}")
    print(json.dumps(result["metrics"], indent=2))
    print(pd.DataFrame(result["rows"])[["day", "strain_index", "load_excess", "capacity", "recommendation", "predicted_cost", "observed_cost", "error", "w0_after", "w1_after", "w2_after"]].to_string(index=False))


if __name__ == "__main__":
    main()
