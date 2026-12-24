"""Experiment C: 40-user, 150-day cohort evaluation (14-day burn-in), 5 baselines + 3 ablations.

Usage:
  python -m experiments.cohort --config configs/cohort.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.utils import create_run_dir, write_manifest
from physioadapt.activity_cost import predict_cost
from physioadapt.baseline import build_baseline
from physioadapt.calibration import nlms_update
from physioadapt.capacity import estimate_capacity
from physioadapt.config import load_config
from physioadapt.models import ActivityCandidate, CurrentState, DailyInput, ModelState, SessionObservation
from physioadapt.response import evaluate_response
from physioadapt.state import estimate_state
from simulation.body import generate_daily_truth_series, simulate_true_session_response
from simulation.evaluation import classification_metrics, regression_metrics, window_error_summary
from simulation.presets import generate_cohort_profiles


MODEL_ORDER = [
    "fixed_rule",
    "population",
    "baseline_only",
    "personal_no_feedback",
    "full_closed_loop",
    "ablation_no_baseline",
    "ablation_no_recent_load",
    "ablation_no_current_state",
]

MODEL_LABELS = {
    "fixed_rule": "Fixed rule",
    "population": "Population",
    "baseline_only": "Baseline only",
    "personal_no_feedback": "Personal, no feedback",
    "full_closed_loop": "Full closed loop",
    "ablation_no_baseline": "No baseline",
    "ablation_no_recent_load": "No recent load",
    "ablation_no_current_state": "No current state",
}


def _evaluate_model_variant(
    model_name: str,
    *,
    profiles: list[Any],
    user_days: dict[str, list[dict[str, Any]]],
    user_baselines: dict[str, list[Any]],
    user_sessions: dict[str, list[dict[str, Any]]],
    cfg: dict[str, Any],
    burn_in_days: int,
    eval_days: int,
    window_size: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, float]]]:
    w_init = cfg.get("cost", {}).get("initial_weights", {})
    init_w = (float(w_init.get("w0", 1.0)), float(w_init.get("w1", 0.30)), float(w_init.get("w2", 0.20)))
    pop_rhr, pop_hrv, pop_sh, pop_sq = 60.0, 62.0, 7.5, 80.0

    all_true_cost: list[float] = []
    all_pred_cost: list[float] = []
    all_true_ov: list[int] = []
    all_pred_ov: list[int] = []
    all_day_idx: list[int] = []
    all_abs_err: list[float] = []
    per_user_rows: list[dict[str, Any]] = []

    for prof in profiles:
        days = user_days[prof.user_id]
        baselines = user_baselines[prof.user_id]
        sessions = user_sessions[prof.user_id]
        ms = ModelState(user_id=prof.user_id, version=1, w0=init_w[0], w1=init_w[1], w2=init_w[2])

        u_true_c: list[float] = []
        u_pred_c: list[float] = []

        for idx, d_row in enumerate(days):
            daily = DailyInput(
                user_id=prof.user_id,
                date=d_row["date"],
                resting_hr_bpm=d_row["obs_rhr"],
                hrv_ms=d_row["obs_hrv"],
                sleep_hours=d_row["obs_sleep_h"],
                sleep_quality=d_row["obs_sleep_q"],
                acute_load=d_row["acute_load"],
                chronic_load=d_row["chronic_load"],
            )
            sess = sessions[idx]
            cand = ActivityCandidate(
                activity=sess["activity"],
                intensity=sess["intensity"],
                duration_min=sess["duration_min"],
            )

            # Reuse precomputed strictly-prior personal baseline (no data leakage)
            baseline = baselines[idx]

            # Construct state according to model variant
            if model_name == "fixed_rule":
                state = CurrentState(prof.user_id, daily.date, 0.0, 0.0, {}, (), "ok")
                weights = (1.0, 0.0, 0.0)
            elif model_name in ("population", "ablation_no_baseline"):
                # Uses generic population thresholds instead of personal rolling baseline
                s_pop = float(
                    np.clip(
                        0.40 * max(0.0, ((daily.resting_hr_bpm or pop_rhr) - pop_rhr) / 4.0)
                        + 0.35 * max(0.0, (pop_hrv - (daily.hrv_ms or pop_hrv)) / 10.0)
                        + 0.125 * max(0.0, (pop_sh - (daily.sleep_hours or pop_sh)) / 0.8)
                        + 0.125 * max(0.0, (pop_sq - (daily.sleep_quality or pop_sq)) / 10.0),
                        0.0,
                        3.5,
                    )
                )
                lx = max(0.0, min(2.0, (daily.acute_load - daily.chronic_load) / max(daily.chronic_load, 15.0))) if (daily.acute_load is not None and daily.chronic_load is not None) else 0.0
                state = CurrentState(prof.user_id, daily.date, s_pop, lx, {}, ("population",), "ok")
                weights = init_w if model_name == "population" else ms.weights
            elif model_name == "baseline_only":
                raw_state = estimate_state(daily, baseline, (daily.acute_load, daily.chronic_load), cfg)
                state = CurrentState(prof.user_id, daily.date, raw_state.strain_index, 0.0, raw_state.deviations, raw_state.available_channels, raw_state.data_status)
                weights = init_w
            elif model_name == "personal_no_feedback":
                state = estimate_state(daily, baseline, (daily.acute_load, daily.chronic_load), cfg)
                weights = init_w
            elif model_name == "ablation_no_recent_load":
                raw_state = estimate_state(daily, baseline, (daily.acute_load, daily.chronic_load), cfg)
                state = CurrentState(prof.user_id, daily.date, raw_state.strain_index, 0.0, raw_state.deviations, raw_state.available_channels, raw_state.data_status)
                weights = ms.weights
            elif model_name == "ablation_no_current_state":
                raw_state = estimate_state(daily, baseline, (daily.acute_load, daily.chronic_load), cfg)
                state = CurrentState(prof.user_id, daily.date, 0.0, raw_state.load_excess, {}, raw_state.available_channels, "ok")
                weights = ms.weights
            else:  # full_closed_loop
                state = estimate_state(daily, baseline, (daily.acute_load, daily.chronic_load), cfg)
                weights = ms.weights

            # Record pre-session prediction
            cap = estimate_capacity(state, weights, "morning", cfg)
            pred = predict_cost(cand, state, weights, cfg, model_version=ms.version)
            pred_ov = 1 if pred.predicted_cost > 0.72 * cap.gross_capacity else 0

            # Only score post burn-in evaluation window
            if idx >= burn_in_days:
                eval_day = idx - burn_in_days
                true_cost = float(sess["true_cost"])
                true_ov = int(sess["overload_label"])
                all_true_cost.append(true_cost)
                all_pred_cost.append(pred.predicted_cost)
                all_true_ov.append(true_ov)
                all_pred_ov.append(pred_ov)
                all_day_idx.append(eval_day)
                all_abs_err.append(abs(pred.predicted_cost - true_cost))
                u_true_c.append(true_cost)
                u_pred_c.append(pred.predicted_cost)

            # Closed-loop calibration for feedback-enabled models
            if model_name in ("full_closed_loop", "ablation_no_baseline", "ablation_no_recent_load", "ablation_no_current_state"):
                obs = SessionObservation(
                    session_id=f"{model_name}_{prof.user_id}_d{idx}",
                    user_id=prof.user_id,
                    activity=cand.activity,
                    intensity=cand.intensity,
                    duration_min=cand.duration_min,
                    resting_hr_bpm=float(daily.resting_hr_bpm or prof.base_rhr_bpm),
                    avg_hr_bpm=sess["obs_avg_hr"],
                    hr_end_bpm=sess["obs_hr_end"],
                    hr_60s_bpm=sess["obs_hr_60s"],
                    hr_quality_valid=sess["hr_valid"],
                    quality_status="valid" if sess["hr_valid"] else "fault_rejected",
                )
                resp = evaluate_response(obs, cfg)
                ms, _ = nlms_update(
                    ms,
                    session_id=obs.session_id,
                    predicted_cost=pred.predicted_cost,
                    observed_cost=resp.observed_cost,
                    feature_vector=pred.feature_vector,
                    valid=resp.valid,
                    already_calibrated=False,
                    config=cfg,
                )

        u_reg = regression_metrics(u_true_c, u_pred_c)
        per_user_rows.append(
            {
                "model": model_name,
                "user_id": prof.user_id,
                "profile_type": prof.profile_type,
                "mae": round(u_reg["mae"], 4),
                "rmse": round(u_reg["rmse"], 4),
            }
        )

    reg = regression_metrics(all_true_cost, all_pred_cost)
    clf = classification_metrics(all_true_ov, all_pred_ov)
    win = window_error_summary(all_day_idx, all_abs_err, window_size=window_size)
    summary = {
        "model": model_name,
        "label": MODEL_LABELS.get(model_name, model_name),
        "mae": round(reg["mae"], 4),
        "rmse": round(reg["rmse"], 4),
        "accuracy": round(clf["accuracy"], 4),
        "precision": round(clf["precision"], 4),
        "recall": round(clf["recall"], 4),
        "f1": round(clf["f1"], 4),
        "tp": clf["tp"],
        "fp": clf["fp"],
        "tn": clf["tn"],
        "fn": clf["fn"],
        "n_eval_sessions": int(reg["n"]),
    }
    return summary, per_user_rows, win


def run_cohort(
    config_path: str | Path = "configs/cohort.json",
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    seed = int(cfg.get("seed", 42))
    n_users = int(cfg.get("n_users", 40))
    eval_days = int(cfg.get("evaluation_days", 150))
    burn_in_days = int(cfg.get("burn_in_days", 14))
    total_days = burn_in_days + eval_days
    missing_rate = float(cfg.get("missing_rate", 0.03))
    fault_rate = float(cfg.get("fault_rate", 0.04))
    window_size = int(cfg.get("window_size_days", 10))
    models = list(cfg.get("models", MODEL_ORDER))

    run_dir = create_run_dir("cohort", seed, results_dir)
    profiles = generate_cohort_profiles(n_users=n_users, seed=seed)
    activities = ["rest_mobility", "walk", "cycle", "jog", "strength"]
    intensities = ["low", "light-moderate", "moderate", "vigorous"]
    durations = [20, 30, 40, 45, 60]

    # Pre-generate identical scenarios, strictly-prior baselines, and independent ground truth
    user_days: dict[str, list[dict[str, Any]]] = {}
    user_baselines: dict[str, list[Any]] = {}
    user_sessions: dict[str, list[dict[str, Any]]] = {}
    for prof in profiles:
        u_rng = np.random.default_rng(prof.seed)
        raw_days = generate_daily_truth_series(prof, total_days=total_days, config=cfg, rng=u_rng)
        days_with_obs: list[dict[str, Any]] = []
        baselines_u: list[Any] = []
        history_u: list[DailyInput] = []
        sessions_u: list[dict[str, Any]] = []
        for d_row in raw_days:
            # Occasional missingness on daily inputs (keep burn-in clean so baselines initialize)
            is_miss = (d_row["day_index"] >= burn_in_days) and (u_rng.random() < missing_rate)
            obs_rhr = None if is_miss else d_row["resting_hr_bpm"]
            obs_hrv = None if is_miss else d_row["hrv_ms"]
            obs_sh = None if is_miss else d_row["sleep_hours"]
            obs_sq = None if is_miss else d_row["sleep_quality"]
            days_with_obs.append(
                {
                    **d_row,
                    "obs_rhr": obs_rhr,
                    "obs_hrv": obs_hrv,
                    "obs_sleep_h": obs_sh,
                    "obs_sleep_q": obs_sq,
                }
            )
            baselines_u.append(build_baseline(history_u, cfg, target_date=d_row["date"], user_id=prof.user_id))
            if obs_rhr is not None:
                history_u.append(
                    DailyInput(
                        user_id=prof.user_id,
                        date=d_row["date"],
                        resting_hr_bpm=obs_rhr,
                        hrv_ms=obs_hrv,
                        sleep_hours=obs_sh,
                        sleep_quality=obs_sq,
                        acute_load=d_row["acute_load"],
                        chronic_load=d_row["chronic_load"],
                    )
                )
            act = activities[int(u_rng.integers(0, len(activities)))]
            inten = intensities[int(u_rng.integers(0, len(intensities)))]
            dur = durations[int(u_rng.integers(0, len(durations)))]
            truth = simulate_true_session_response(
                profile=prof,
                activity=act,
                intensity=inten,
                duration_min=dur,
                resting_hr_bpm=d_row["resting_hr_bpm"],
                strain_index=d_row["true_strain"],
                load_excess=d_row["true_load_excess"],
                config=cfg,
                rng=u_rng,
            )
            hr_valid = bool(u_rng.random() >= fault_rate)
            sessions_u.append(
                {
                    "activity": act,
                    "intensity": inten,
                    "duration_min": dur,
                    "obs_avg_hr": truth.true_avg_hr_bpm if hr_valid else None,
                    "obs_hr_end": truth.true_hr_end_bpm if hr_valid else None,
                    "obs_hr_60s": truth.true_hr_60s_bpm if hr_valid else None,
                    "hr_valid": hr_valid,
                    "true_cost": truth.true_cost,
                    "true_capacity": truth.true_capacity,
                    "overload_label": truth.overload_label,
                }
            )
        user_days[prof.user_id] = days_with_obs
        user_baselines[prof.user_id] = baselines_u
        user_sessions[prof.user_id] = sessions_u

    summaries: list[dict[str, Any]] = []
    per_user_all: list[dict[str, Any]] = []
    windows_by_model: dict[str, list[dict[str, float]]] = {}

    for m_name in models:
        summary, u_rows, win = _evaluate_model_variant(
            m_name,
            profiles=profiles,
            user_days=user_days,
            user_baselines=user_baselines,
            user_sessions=user_sessions,
            cfg=cfg,
            burn_in_days=burn_in_days,
            eval_days=eval_days,
            window_size=window_size,
        )
        summaries.append(summary)
        per_user_all.extend(u_rows)
        windows_by_model[m_name] = win

    sum_df = pd.DataFrame(summaries)
    sum_df.to_csv(run_dir / "cohort_comparison.csv", index=False)
    pd.DataFrame(per_user_all).to_csv(run_dir / "per_user_errors.csv", index=False)

    win_rows = []
    for m_name, wlist in windows_by_model.items():
        for w_item in wlist:
            win_rows.append({"model": m_name, **w_item})
    win_df = pd.DataFrame(win_rows)
    win_df.to_csv(run_dir / "ten_day_window_errors.csv", index=False)

    metrics = {
        "n_users": n_users,
        "burn_in_days": burn_in_days,
        "evaluation_days": eval_days,
        "models": summaries,
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Diagnostic plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    labels = [MODEL_LABELS.get(m["model"], m["model"]) for m in summaries]
    x = np.arange(len(labels))
    axes[0].bar(x, [m["mae"] for m in summaries], color=["#8FA3AD" if m["model"] != "full_closed_loop" else "#0F6E6E" for m in summaries])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    axes[0].set_ylabel("MAE (internal load units)")
    axes[0].set_title("Model Comparison — Cost MAE")

    axes[1].bar(x, [m["f1"] for m in summaries], color=["#8FA3AD" if m["model"] != "full_closed_loop" else "#0F6E6E" for m in summaries])
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=32, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("F1 Score")
    axes[1].set_title("Overload Detection F1")

    for m_name in ("fixed_rule", "personal_no_feedback", "full_closed_loop"):
        if m_name in windows_by_model:
            w_sub = windows_by_model[m_name]
            axes[2].plot(
                [w["end_day"] for w in w_sub],
                [w["mae"] for w in w_sub],
                marker="o",
                markersize=3,
                label=MODEL_LABELS.get(m_name, m_name),
            )
    axes[2].set_xlabel("Evaluation Day")
    axes[2].set_ylabel("10-day Window MAE")
    axes[2].set_title("Adaptation Over Time")
    axes[2].legend(fontsize=8)

    fig.suptitle(
        f"PhysioAdapt Experiment C — {n_users} Users × {eval_days} Days (+{burn_in_days}d Burn-In, Synthetic)",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(run_dir / "cohort_comparison_plot.png", dpi=150)
    plt.close(fig)

    write_manifest(run_dir, experiment_name="cohort", seed=seed, config=cfg)
    return {"run_dir": str(run_dir), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhysioAdapt synthetic cohort & ablation evaluation.")
    parser.add_argument("--config", default="configs/cohort.json")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    res = run_cohort(args.config, args.results_dir)
    print(f"Run saved to: {res['run_dir']}")
    print(pd.DataFrame(res["metrics"]["models"])[["label", "mae", "rmse", "accuracy", "precision", "recall", "f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
