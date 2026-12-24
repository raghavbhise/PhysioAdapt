"""Engine 100: Sensing and signal processing for PPG, SpO2, IMU, and NTC thermistor.

Note: SpO2 uses the draft ratio-of-ratios example (110 - 25R) and is explicitly
marked simulated/unvalidated.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks


def _moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(x) == 0:
        return x.copy()
    w = min(window, len(x))
    kernel = np.ones(w, dtype=float) / float(w)
    pad = w // 2
    padded = np.pad(x, (pad, w - 1 - pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: len(x)]


def filter_ppg(signal: np.ndarray, fs: float, hp_hz: float = 0.5, lp_hz: float = 4.0) -> tuple[np.ndarray, float]:
    """Remove slow/DC component and low-pass filter a PPG window.

    Returns (ac_filtered, dc_mean).
    """
    arr = np.asarray(signal, dtype=float)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return np.zeros_like(arr, dtype=float), float("nan")

    dc_mean = float(np.mean(arr))
    centered = arr - dc_mean

    # Require sufficient samples for stable filtfilt; fall back to moving average otherwise.
    nyq = 0.5 * fs
    low = max(1e-3, min(hp_hz / nyq, 0.90))
    high = max(low + 0.01, min(lp_hz / nyq, 0.95))
    if arr.size >= 30 and low < high:
        try:
            b, a = butter(2, [low, high], btype="bandpass")
            filtered = filtfilt(b, a, centered)
            return filtered, dc_mean
        except ValueError:
            pass

    slow = _moving_average(arr, max(3, int(fs * 1.2)))
    ac = arr - slow
    smooth = _moving_average(ac, max(1, int(fs * 0.06)))
    return smooth, dc_mean


def convert_thermistor_adc(adc_value: float, sampling_cfg: dict[str, Any]) -> tuple[float | None, str]:
    """Convert NTC thermistor ADC reading to Celsius using the beta equation.

    Rejects open/short-circuit ADC limits and readings outside [min_c, max_c].
    """
    adc_max = float(sampling_cfg.get("adc_max", 4095.0))
    if adc_value is None or not math.isfinite(adc_value):
        return None, "missing_thermistor"
    if adc_value <= 5.0 or adc_value >= (adc_max - 5.0):
        return None, "open_or_short_thermistor"

    r_series = float(sampling_cfg.get("thermistor_series_r_ohm", 10000.0))
    r0 = float(sampling_cfg.get("thermistor_r0_ohm", 10000.0))
    t0_k = float(sampling_cfg.get("thermistor_t0_k", 298.15))
    beta = float(sampling_cfg.get("thermistor_beta", 3950.0))

    r_ntc = r_series * (adc_value / (adc_max - adc_value))
    if r_ntc <= 0.0:
        return None, "invalid_thermistor_resistance"

    inv_t = (1.0 / t0_k) + (1.0 / beta) * math.log(r_ntc / r0)
    if inv_t <= 0.0:
        return None, "invalid_thermistor_temperature"

    temp_c = (1.0 / inv_t) - 273.15
    min_c = float(sampling_cfg.get("skin_temp_min_c", 25.0))
    max_c = float(sampling_cfg.get("skin_temp_max_c", 42.0))
    if temp_c < min_c or temp_c > max_c:
        return None, f"temperature_out_of_range_{temp_c:.1f}C"

    return float(temp_c), "ok"


def estimate_spo2(red_ac: float, red_dc: float, ir_ac: float, ir_dc: float, sampling_cfg: dict[str, Any]) -> tuple[float | None, str]:
    """Compute draft example ratio-of-ratios SpO2 = 110 - 25 * R (simulated/unvalidated)."""
    vals = (red_ac, red_dc, ir_ac, ir_dc)
    if any(not math.isfinite(v) for v in vals):
        return None, "non_finite_ppg"
    if abs(red_dc) < 1e-6 or abs(ir_dc) < 1e-6 or abs(ir_ac) < 1e-6:
        return None, "zero_denominator_spo2"

    ratio = (abs(red_ac) / abs(red_dc)) / (abs(ir_ac) / abs(ir_dc))
    intercept = float(sampling_cfg.get("spo2_intercept", 110.0))
    slope = float(sampling_cfg.get("spo2_slope", 25.0))
    spo2 = intercept - slope * ratio
    if not math.isfinite(spo2):
        return None, "non_finite_spo2"
    lo = float(sampling_cfg.get("spo2_min", 70.0))
    hi = float(sampling_cfg.get("spo2_max", 100.0))
    return float(np.clip(spo2, lo, hi)), "ok_simulated"


def process_inertial(
    ax: np.ndarray,
    ay: np.ndarray,
    az: np.ndarray,
    fs: float,
    sampling_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute acceleration magnitude, dynamic component, motion intensity, and steps."""
    ax_a = np.asarray(ax, dtype=float)
    ay_a = np.asarray(ay, dtype=float)
    az_a = np.asarray(az, dtype=float)
    if ax_a.size == 0 or not (ax_a.size == ay_a.size == az_a.size):
        return {
            "available": False,
            "reason": "missing_or_mismatched_inertial",
            "motion_intensity": None,
            "steps": None,
            "dynamic_accel": np.array([], dtype=float),
        }
    if not (np.all(np.isfinite(ax_a)) and np.all(np.isfinite(ay_a)) and np.all(np.isfinite(az_a))):
        return {
            "available": False,
            "reason": "non_finite_inertial",
            "motion_intensity": None,
            "steps": None,
            "dynamic_accel": np.array([], dtype=float),
        }

    mag = np.sqrt(ax_a**2 + ay_a**2 + az_a**2)
    # Disconnected IMU typically outputs constant 0 g across all axes
    if float(np.mean(mag)) < 0.05 and float(np.std(mag)) < 1e-4:
        return {
            "available": False,
            "reason": "unplugged_inertial",
            "motion_intensity": None,
            "steps": None,
            "dynamic_accel": np.zeros_like(mag),
        }

    dyn = mag - float(np.mean(mag))
    dyn_smooth = _moving_average(dyn, max(1, int(fs * 0.08)))
    motion_intensity = float(np.sqrt(np.mean(dyn_smooth**2)))

    step_thresh = float(sampling_cfg.get("motion_step_threshold_g", 0.12))
    min_dist = max(1, int(fs * float(sampling_cfg.get("motion_min_step_interval_s", 0.30))))
    peaks, _ = find_peaks(dyn_smooth, height=step_thresh, distance=min_dist)

    return {
        "available": True,
        "reason": "ok",
        "motion_intensity": motion_intensity,
        "steps": int(len(peaks)),
        "dynamic_accel": dyn_smooth,
    }


def process_window(raw_samples: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Process a time-aligned window of raw PPG, IMU, and thermistor samples.

    Contract: process_window(raw_samples, config) -> metric_estimates
    """
    s_cfg = config.get("sampling", {})
    fs = float(s_cfg.get("sample_rate_hz", 100.0))
    timestamp = str(raw_samples.get("timestamp", ""))

    red = np.asarray(raw_samples.get("red", []), dtype=float)
    ir = np.asarray(raw_samples.get("infrared", []), dtype=float)
    ax = np.asarray(raw_samples.get("ax", []), dtype=float)
    ay = np.asarray(raw_samples.get("ay", []), dtype=float)
    az = np.asarray(raw_samples.get("az", []), dtype=float)
    therm_adc = raw_samples.get("thermistor_adc")
    if isinstance(therm_adc, (list, tuple, np.ndarray)):
        therm_arr = np.asarray(therm_adc, dtype=float)
        therm_val = float(np.nanmedian(therm_arr)) if therm_arr.size > 0 else float("nan")
    else:
        therm_val = float(therm_adc) if therm_adc is not None else float("nan")

    # Inertial channel
    imu = process_inertial(ax, ay, az, fs, s_cfg)

    # Thermistor channel
    temp_c, temp_reason = convert_thermistor_adc(therm_val, s_cfg)

    # PPG processing
    min_hr = float(s_cfg.get("min_hr_bpm", 35.0))
    max_hr = float(s_cfg.get("max_hr_bpm", 220.0))
    min_rr_ms = float(s_cfg.get("min_rr_ms", 270.0))
    max_rr_ms = float(s_cfg.get("max_rr_ms", 1700.0))
    min_dc = float(config.get("quality", {}).get("min_ppg_dc_level", 50.0))
    min_ac = float(config.get("quality", {}).get("min_ppg_ac_amplitude", 5.0))

    ppg_valid_input = (
        red.size >= int(fs * 2)
        and ir.size == red.size
        and np.all(np.isfinite(red))
        and np.all(np.isfinite(ir))
    )

    hr_bpm: float | None = None
    hr_reason = "insufficient_ppg"
    hrv_ms: float | None = None
    hrv_reason = "insufficient_rr"
    spo2_pct: float | None = None
    spo2_reason = "insufficient_ppg"
    ir_ac = np.zeros_like(ir, dtype=float)
    ir_dc = 0.0
    red_dc = 0.0
    ir_ac_rms = 0.0
    red_ac_rms = 0.0
    rr_intervals_ms: list[float] = []

    if ppg_valid_input:
        red_ac, red_dc = filter_ppg(red, fs, float(s_cfg.get("ppg_highpass_hz", 0.5)), float(s_cfg.get("ppg_lowpass_hz", 4.0)))
        ir_ac, ir_dc = filter_ppg(ir, fs, float(s_cfg.get("ppg_highpass_hz", 0.5)), float(s_cfg.get("ppg_lowpass_hz", 4.0)))
        red_ac_rms = float(np.sqrt(np.mean(red_ac**2)))
        ir_ac_rms = float(np.sqrt(np.mean(ir_ac**2)))

        if ir_dc < min_dc or red_dc < min_dc:
            hr_reason = "lost_contact_low_dc"
            hrv_reason = "lost_contact_low_dc"
            spo2_reason = "lost_contact_low_dc"
        elif ir_ac_rms < min_ac:
            hr_reason = "flat_ppg_window"
            hrv_reason = "flat_ppg_window"
            spo2_reason = "flat_ppg_window"
        else:
            min_dist = max(1, int(fs * (60.0 / max_hr)))
            prominence = max(min_ac * 0.6, 0.55 * ir_ac_rms)
            peaks, _ = find_peaks(ir_ac, distance=min_dist, prominence=prominence)
            if len(peaks) >= 2:
                rr_raw = np.diff(peaks) * (1000.0 / fs)
                valid_rr = rr_raw[(rr_raw >= min_rr_ms) & (rr_raw <= max_rr_ms)]
                rr_intervals_ms = [float(x) for x in valid_rr]
                if len(valid_rr) >= 1:
                    hr_candidate = 60000.0 / float(np.median(valid_rr))
                    if min_hr <= hr_candidate <= max_hr:
                        hr_bpm = float(hr_candidate)
                        hr_reason = "ok"
                    else:
                        hr_reason = "hr_out_of_range"
                else:
                    hr_reason = "no_valid_rr_intervals"

                if len(valid_rr) >= 3:
                    diffs = np.diff(valid_rr)
                    hrv_ms = float(np.sqrt(np.mean(diffs**2)))
                    hrv_reason = "ok"
                else:
                    hrv_reason = "insufficient_valid_rr_for_rmssd"
            else:
                hr_reason = "insufficient_peaks"
                hrv_reason = "insufficient_peaks"

            spo2_pct, spo2_reason = estimate_spo2(red_ac_rms, red_dc, ir_ac_rms, ir_dc, s_cfg)

    return {
        "timestamp": timestamp,
        "sample_rate_hz": fs,
        "hr_bpm": hr_bpm,
        "hr_reason": hr_reason,
        "hrv_rmssd_ms": hrv_ms,
        "hrv_reason": hrv_reason,
        "rr_intervals_ms": rr_intervals_ms,
        "spo2_pct": spo2_pct,
        "spo2_reason": spo2_reason,
        "spo2_simulated": True,
        "motion_intensity": imu["motion_intensity"],
        "steps": imu["steps"],
        "inertial_available": imu["available"],
        "inertial_reason": imu["reason"],
        "skin_temp_c": temp_c,
        "skin_temp_reason": temp_reason,
        "ppg_ir_ac": ir_ac,
        "ppg_ir_dc": ir_dc,
        "ppg_red_dc": red_dc,
        "ppg_ir_ac_rms": ir_ac_rms,
        "ppg_red_ac_rms": red_ac_rms,
        "aligned_motion": imu["dynamic_accel"],
    }
