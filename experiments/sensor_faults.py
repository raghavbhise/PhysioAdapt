"""Experiment A: Virtual sensing accuracy and fault-injection gating benchmark.

Usage:
  python -m experiments.sensor_faults --seed 42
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
from physioadapt.config import load_config
from physioadapt.quality import qualify
from physioadapt.sensing import process_window
from simulation.sensors import synthesize_sensor_window


def run_sensor_faults(
    config_path: str | Path = "configs/sensor_faults.json",
    seed: int | None = None,
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    resolved_seed = int(seed if seed is not None else cfg.get("seed", 42))
    rng = np.random.default_rng(resolved_seed)
    n_win = int(cfg.get("windows_per_activity", 20))
    activities = cfg.get("activities", [])
    faults = cfg.get("faults", ["none", "loose_strap", "lost_contact", "unplugged_inertial", "open_thermistor", "combined"])

    run_dir = create_run_dir("sensor_faults", resolved_seed, results_dir)
    records: list[dict[str, Any]] = []

    for fault in faults:
        for act in activities:
            for w_idx in range(n_win):
                raw, truth = synthesize_sensor_window(
                    true_hr_bpm=float(act["true_hr_bpm"]),
                    true_spo2_pct=float(act["true_spo2_pct"]),
                    motion_amp_g=float(act["motion_amp_g"]),
                    step_hz=float(act["step_hz"]),
                    skin_temp_c=float(act["skin_temp_c"]),
                    fault=fault,
                    timestamp=f"2026-01-01T08:00:{w_idx:02d}Z",
                    config=cfg,
                    rng=rng,
                )
                est = process_window(raw, cfg)
                qm = qualify(est, est.get("aligned_motion"), cfg)

                hr_raw = est.get("hr_bpm")
                hr_q = qm["hr_bpm"]
                spo2_q = qm["spo2_pct"]
                temp_q = qm["skin_temp_c"]
                imu_q = qm["motion_intensity"]
                corr_q = qm["ppg_motion_corr"]

                records.append(
                    {
                        "fault": fault,
                        "activity": act["name"],
                        "window": w_idx,
                        "true_hr_bpm": truth["true_hr_bpm"],
                        "ungated_hr_bpm": hr_raw,
                        "ungated_hr_abs_err": abs(hr_raw - truth["true_hr_bpm"]) if hr_raw is not None else np.nan,
                        "gated_hr_bpm": hr_q.value if hr_q.valid else np.nan,
                        "gated_hr_abs_err": abs(hr_q.value - truth["true_hr_bpm"]) if (hr_q.valid and hr_q.value is not None) else np.nan,
                        "hr_valid": hr_q.valid,
                        "hr_confidence": hr_q.confidence,
                        "hr_reason": hr_q.reason,
                        "motion_intensity": imu_q.value if imu_q.valid else np.nan,
                        "spo2_simulated": spo2_q.value if spo2_q.valid else np.nan,
                        "temp_valid": temp_q.valid,
                        "temp_reason": temp_q.reason,
                        "imu_valid": imu_q.valid,
                        "ppg_motion_corr": corr_q.value if corr_q.valid else np.nan,
                    }
                )

    df = pd.DataFrame(records)
    df.to_csv(run_dir / "sensor_windows.csv", index=False)

    # Summary Table 1-equivalent (fault == "none")
    clean = df[df["fault"] == "none"]
    act_summary = []
    for act in activities:
        sub = clean[clean["activity"] == act["name"]]
        act_summary.append(
            {
                "activity": act["name"],
                "mean_motion_intensity_g": round(float(sub["motion_intensity"].mean()), 3),
                "ungated_hr_mae_bpm": round(float(sub["ungated_hr_abs_err"].mean()), 2),
                "gated_hr_mae_bpm": round(float(sub["gated_hr_abs_err"].mean()), 2),
                "hr_coverage": round(float(sub["hr_valid"].mean()), 3),
                "mean_spo2_simulated_pct": round(float(sub["spo2_simulated"].mean()), 2),
            }
        )
    act_df = pd.DataFrame(act_summary)
    act_df.to_csv(run_dir / "sensor_accuracy_clean.csv", index=False)

    # Fault gating summary (coverage tracked alongside MAE so rejecting all doesn't masquerade as accuracy)
    fault_summary = []
    for fault in faults:
        sub = df[df["fault"] == fault]
        fault_summary.append(
            {
                "fault": fault,
                "windows": int(len(sub)),
                "ungated_hr_mae_bpm": round(float(sub["ungated_hr_abs_err"].mean()), 2) if sub["ungated_hr_abs_err"].notna().any() else None,
                "gated_hr_mae_bpm": round(float(sub["gated_hr_abs_err"].mean()), 2) if sub["gated_hr_abs_err"].notna().any() else None,
                "hr_valid_coverage": round(float(sub["hr_valid"].mean()), 3),
                "imu_valid_coverage": round(float(sub["imu_valid"].mean()), 3),
                "temp_valid_coverage": round(float(sub["temp_valid"].mean()), 3),
                "mean_hr_confidence": round(float(sub["hr_confidence"].mean()), 3),
            }
        )
    fault_df = pd.DataFrame(fault_summary)
    fault_df.to_csv(run_dir / "fault_gating_summary.csv", index=False)

    metrics = {
        "clean_activity_accuracy": act_summary,
        "fault_gating": fault_summary,
    }
    with (run_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Diagnostic figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(act_df))
    w = 0.35
    axes[0].bar(x - w / 2, act_df["ungated_hr_mae_bpm"], width=w, label="Ungated", color="#9BB1BC")
    axes[0].bar(x + w / 2, act_df["gated_hr_mae_bpm"], width=w, label="Gated", color="#0F6E6E")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(act_df["activity"])
    axes[0].set_ylabel("HR MAE (bpm)")
    axes[0].set_title("Clean Signal HR MAE (Synthetic)")
    axes[0].legend()

    fx = np.arange(len(fault_df))
    axes[1].bar(fx - 0.25, fault_df["hr_valid_coverage"], width=0.25, label="HR", color="#0F6E6E")
    axes[1].bar(fx, fault_df["imu_valid_coverage"], width=0.25, label="IMU", color="#3A7CA5")
    axes[1].bar(fx + 0.25, fault_df["temp_valid_coverage"], width=0.25, label="Temp", color="#C85A32")
    axes[1].set_xticks(fx)
    axes[1].set_xticklabels(fault_df["fault"], rotation=25, ha="right")
    axes[1].set_ylim(0, 1.1)
    axes[1].set_ylabel("Valid Coverage Fraction")
    axes[1].set_title("Quality Gate Coverage by Fault Type")
    axes[1].legend()

    fig.suptitle("PhysioAdapt Experiment A — Virtual Sensing & Fault Gating", fontweight="bold")
    fig.tight_layout()
    fig.savefig(run_dir / "sensor_faults_plot.png", dpi=150)
    plt.close(fig)

    write_manifest(run_dir, experiment_name="sensor_faults", seed=resolved_seed, config=cfg)
    return {"run_dir": str(run_dir), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PhysioAdapt sensor fault & accuracy benchmark.")
    parser.add_argument("--config", default="configs/sensor_faults.json")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    res = run_sensor_faults(args.config, args.seed, args.results_dir)
    print(f"Run saved to: {res['run_dir']}")
    print("\nClean Activity Accuracy (Synthetic):")
    print(pd.DataFrame(res["metrics"]["clean_activity_accuracy"]).to_string(index=False))
    print("\nFault Gating Summary:")
    print(pd.DataFrame(res["metrics"]["fault_gating"]).to_string(index=False))


if __name__ == "__main__":
    main()
