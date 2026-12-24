"""Engine 102: Signal quality assessment and confidence gating.

Draft rule (Blueprint p. 6):
- Compute correlation between time-aligned PPG AC and inertial dynamic motion.
- When |correlation| > 0.6 and motion intensity > 0.1, multiply HR confidence by 0.3.
- Withhold estimates with confidence < 0.5 from baseline and response engines.
- Missing, disconnected, flat, undefined-correlation, or out-of-range channels get 0.0 confidence.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from physioadapt.models import QualifiedMetric


def safe_correlation(x: np.ndarray, y: np.ndarray, min_std: float = 1e-4) -> float | None:
    """Compute Pearson correlation safely handling flat, mismatched, or non-finite arrays."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size < 4 or b.size < 4 or a.size != b.size:
        return None
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < min_std or sb < min_std:
        return None
    corr = float(np.corrcoef(a, b)[0, 1])
    if not math.isfinite(corr):
        return None
    return corr


def qualify(
    estimates: dict[str, Any],
    aligned_motion: np.ndarray | None,
    config: dict[str, Any],
) -> dict[str, QualifiedMetric]:
    """Attach confidence scores and validity flags to sensor estimates.

    Contract: qualify(estimates, aligned_motion, config) -> qualified_metrics
    """
    q_cfg = config.get("quality", {})
    corr_thresh = float(q_cfg.get("motion_correlation_threshold", 0.60))
    motion_thresh = float(q_cfg.get("motion_intensity_threshold", 0.10))
    motion_mult = float(q_cfg.get("motion_artifact_confidence_multiplier", 0.30))
    min_valid_conf = float(q_cfg.get("min_valid_confidence", 0.50))
    min_motion_std = float(q_cfg.get("min_motion_std_g", 1e-4))

    ts = str(estimates.get("timestamp", ""))
    motion_intensity = estimates.get("motion_intensity")
    ppg_ac = np.asarray(estimates.get("ppg_ir_ac", []), dtype=float)
    motion_arr = (
        np.asarray(aligned_motion, dtype=float)
        if aligned_motion is not None
        else np.asarray(estimates.get("aligned_motion", []), dtype=float)
    )

    corr = safe_correlation(ppg_ac, motion_arr, min_std=min_motion_std)
    imu_available = bool(estimates.get("inertial_available", False))
    motion_artifact = (
        imu_available
        and corr is not None
        and motion_intensity is not None
        and abs(corr) > corr_thresh
        and float(motion_intensity) > motion_thresh
    )

    # Heart rate gating
    hr_val = estimates.get("hr_bpm")
    hr_reason = str(estimates.get("hr_reason", "unknown"))
    if hr_val is None or not math.isfinite(float(hr_val)):
        hr_q = QualifiedMetric(
            value=None,
            unit="bpm",
            confidence=0.0,
            valid=False,
            reason=hr_reason,
            timestamp=ts,
            metric="hr_bpm",
        )
    else:
        conf = 0.95
        reasons: list[str] = []
        if not imu_available:
            conf *= 0.70
            reasons.append("inertial_unavailable_unverified_motion")
        if motion_artifact:
            conf *= motion_mult
            reasons.append(
                f"motion_artifact(r={corr:.2f},m={float(motion_intensity):.2f})"
            )
        elif motion_intensity is not None and float(motion_intensity) > 0.45:
            conf *= 0.85
            reasons.append("high_motion_mild_penalty")
        valid = conf >= min_valid_conf
        if not valid and not reasons:
            reasons.append("below_confidence_threshold")
        hr_q = QualifiedMetric(
            value=float(hr_val),
            unit="bpm",
            confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
            valid=valid,
            reason=";".join(reasons) if reasons else "ok",
            timestamp=ts,
            metric="hr_bpm",
        )

    # HRV gating (stricter under motion artifact)
    hrv_val = estimates.get("hrv_rmssd_ms")
    hrv_reason = str(estimates.get("hrv_reason", "unknown"))
    if hrv_val is None or not math.isfinite(float(hrv_val)):
        hrv_q = QualifiedMetric(
            value=None,
            unit="ms",
            confidence=0.0,
            valid=False,
            reason=hrv_reason,
            timestamp=ts,
            metric="hrv_rmssd_ms",
        )
    else:
        conf = 0.90 if (motion_intensity is None or float(motion_intensity) < 0.15) else 0.65
        reasons = []
        if motion_artifact:
            conf *= motion_mult
            reasons.append("motion_artifact_hrv")
        elif not imu_available:
            conf *= 0.70
            reasons.append("inertial_unavailable")
        valid = conf >= min_valid_conf
        hrv_q = QualifiedMetric(
            value=float(hrv_val),
            unit="ms",
            confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
            valid=valid,
            reason=";".join(reasons) if reasons else "ok",
            timestamp=ts,
            metric="hrv_rmssd_ms",
        )

    # SpO2 gating (explicitly simulated/unvalidated)
    spo2_val = estimates.get("spo2_pct")
    spo2_reason = str(estimates.get("spo2_reason", "unknown"))
    if spo2_val is None or not math.isfinite(float(spo2_val)):
        spo2_q = QualifiedMetric(
            value=None,
            unit="%",
            confidence=0.0,
            valid=False,
            reason=spo2_reason,
            timestamp=ts,
            metric="spo2_pct",
            simulated=True,
        )
    else:
        conf = 0.85
        reasons = ["simulated_unvalidated"]
        if motion_artifact:
            conf *= motion_mult
            reasons.append("motion_artifact_spo2")
        valid = conf >= min_valid_conf
        spo2_q = QualifiedMetric(
            value=float(spo2_val),
            unit="%",
            confidence=round(float(np.clip(conf, 0.0, 1.0)), 4),
            valid=valid,
            reason=";".join(reasons),
            timestamp=ts,
            metric="spo2_pct",
            simulated=True,
        )

    # Motion intensity gating
    if not imu_available or motion_intensity is None or not math.isfinite(float(motion_intensity)):
        motion_q = QualifiedMetric(
            value=None,
            unit="g",
            confidence=0.0,
            valid=False,
            reason=str(estimates.get("inertial_reason", "unplugged_inertial")),
            timestamp=ts,
            metric="motion_intensity",
        )
        steps_q = QualifiedMetric(
            value=None,
            unit="steps",
            confidence=0.0,
            valid=False,
            reason=str(estimates.get("inertial_reason", "unplugged_inertial")),
            timestamp=ts,
            metric="steps",
        )
    else:
        motion_q = QualifiedMetric(
            value=float(motion_intensity),
            unit="g",
            confidence=0.95,
            valid=True,
            reason="ok",
            timestamp=ts,
            metric="motion_intensity",
        )
        steps_q = QualifiedMetric(
            value=float(estimates.get("steps", 0)),
            unit="steps",
            confidence=0.92,
            valid=True,
            reason="ok",
            timestamp=ts,
            metric="steps",
        )

    # Skin temperature gating
    temp_val = estimates.get("skin_temp_c")
    temp_reason = str(estimates.get("skin_temp_reason", "unknown"))
    if temp_val is None or not math.isfinite(float(temp_val)):
        temp_q = QualifiedMetric(
            value=None,
            unit="C",
            confidence=0.0,
            valid=False,
            reason=temp_reason,
            timestamp=ts,
            metric="skin_temp_c",
        )
    else:
        temp_q = QualifiedMetric(
            value=float(temp_val),
            unit="C",
            confidence=0.95,
            valid=True,
            reason="ok",
            timestamp=ts,
            metric="skin_temp_c",
        )

    # Correlation diagnostic metric
    corr_q = QualifiedMetric(
        value=corr,
        unit="r",
        confidence=1.0 if corr is not None else 0.0,
        valid=corr is not None,
        reason="motion_artifact_detected" if motion_artifact else ("ok" if corr is not None else "undefined_correlation"),
        timestamp=ts,
        metric="ppg_motion_corr",
    )

    return {
        "hr_bpm": hr_q,
        "hrv_rmssd_ms": hrv_q,
        "spo2_pct": spo2_q,
        "motion_intensity": motion_q,
        "steps": steps_q,
        "skin_temp_c": temp_q,
        "ppg_motion_corr": corr_q,
    }
