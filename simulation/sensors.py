"""Simulation component 502: Virtual sensors with realistic waveforms & fault injection.

Supported faults:
  - none
  - loose_strap (correlated PPG-motion artifact)
  - lost_contact (collapsed PPG DC & AC signal)
  - unplugged_inertial (zero/constant accelerometer readings)
  - open_thermistor (open-circuit ADC rail reading)
  - combined (loose_strap + open_thermistor)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def temp_c_to_thermistor_adc(temp_c: float, sampling_cfg: dict[str, Any]) -> float:
    """Inverse of the NTC beta equation for virtual thermistor ADC generation."""
    beta = float(sampling_cfg.get("thermistor_beta", 3950.0))
    r0 = float(sampling_cfg.get("thermistor_r0_ohm", 10000.0))
    t0_k = float(sampling_cfg.get("thermistor_t0_k", 298.15))
    r_series = float(sampling_cfg.get("thermistor_series_r_ohm", 10000.0))
    adc_max = float(sampling_cfg.get("adc_max", 4095.0))

    t_k = temp_c + 273.15
    r_ntc = r0 * math.exp(beta * ((1.0 / t_k) - (1.0 / t0_k)))
    adc = adc_max * (r_ntc / (r_series + r_ntc))
    return float(np.clip(adc, 0.0, adc_max))


def synthesize_sensor_window(
    *,
    true_hr_bpm: float,
    true_spo2_pct: float = 98.0,
    motion_amp_g: float = 0.02,
    step_hz: float = 0.0,
    skin_temp_c: float = 34.0,
    hrv_jitter_s: float = 0.015,
    fault: str = "none",
    timestamp: str = "2026-12-24T08:00:00Z",
    config: dict[str, Any],
    rng: np.random.Generator,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Synthesize a raw sensor window and separate truth dictionary.

    Returns (raw_samples, truth_eval_only).
    """
    s_cfg = config.get("sampling", {})
    fs = float(s_cfg.get("sample_rate_hz", 100.0))
    dur_s = float(s_cfg.get("window_seconds", 10.0))
    n = int(fs * dur_s)
    t = np.arange(n, dtype=float) / fs

    # Beat times with controlled RR variability
    mean_rr = 60.0 / max(true_hr_bpm, 35.0)
    beat_times: list[float] = []
    cur = 0.2
    while cur < dur_s:
        beat_times.append(cur)
        rr = max(0.28, mean_rr + float(rng.normal(0.0, hrv_jitter_s)))
        cur += rr

    # Smooth arterial pulse waveform (systolic peak + dicrotic notch)
    pulse = np.zeros(n, dtype=float)
    for bt in beat_times:
        dt = t - bt
        systolic = np.exp(-0.5 * ((dt - 0.06) / 0.042) ** 2)
        dicrotic = 0.32 * np.exp(-0.5 * ((dt - 0.20) / 0.055) ** 2)
        pulse += systolic + dicrotic

    # Center pulse around zero and normalize AC amplitude
    pulse = pulse - float(np.mean(pulse))
    p_rms = max(float(np.sqrt(np.mean(pulse**2))), 1e-6)
    pulse = pulse / p_rms

    # Map true SpO2 to inverse draft ratio R = (110 - SpO2) / 25
    spo2_int = float(s_cfg.get("spo2_intercept", 110.0))
    spo2_slope = float(s_cfg.get("spo2_slope", 25.0))
    target_r = max(0.2, (spo2_int - true_spo2_pct) / max(spo2_slope, 1e-6))

    ir_dc = 42000.0
    red_dc = 38000.0
    ir_ac_amp = 420.0
    red_ac_amp = ir_ac_amp * (red_dc / ir_dc) * target_r

    # Inertial 3-axis signal (gravity on Z + step cadence oscillation)
    if step_hz > 0.0:
        step_wave = motion_amp_g * np.sin(2.0 * math.pi * step_hz * t)
        harmonic = 0.28 * motion_amp_g * np.sin(4.0 * math.pi * step_hz * t + 0.4)
    else:
        step_wave = np.zeros(n, dtype=float)
        harmonic = np.zeros(n, dtype=float)

    ax = 0.55 * step_wave + rng.normal(0.0, 0.012 + 0.04 * motion_amp_g, n)
    ay = 0.45 * harmonic + rng.normal(0.0, 0.012 + 0.04 * motion_amp_g, n)
    az = 1.0 + step_wave + rng.normal(0.0, 0.012 + 0.04 * motion_amp_g, n)

    # Dynamic motion proxy for realistic slight coupling even during normal jogging/running
    dyn_motion = step_wave
    motion_coupling = 0.25 * (motion_amp_g / 0.8) * dyn_motion

    noise_lvl = 14.0 + 38.0 * motion_amp_g
    red = red_dc + red_ac_amp * pulse + 300.0 * motion_coupling + rng.normal(0.0, noise_lvl * target_r, n)
    infrared = ir_dc + ir_ac_amp * pulse + 350.0 * motion_coupling + rng.normal(0.0, noise_lvl, n)
    # Slow baseline wander
    wander = 120.0 * np.sin(2.0 * math.pi * 0.12 * t)
    red += wander
    infrared += wander

    therm_adc = temp_c_to_thermistor_adc(skin_temp_c, s_cfg) + float(rng.normal(0.0, 6.0))

    # Apply requested fault injection
    fault_norm = fault.lower().strip()
    if fault_norm in ("loose_strap", "combined"):
        # Strong PPG-motion correlation (>0.6) with motion intensity >0.1
        if motion_amp_g < 0.20:
            step_f = 2.0
            synth_motion = 0.35 * np.sin(2.0 * math.pi * step_f * t)
            az = 1.0 + synth_motion + rng.normal(0.0, 0.01, n)
            ax = 0.4 * synth_motion + rng.normal(0.0, 0.01, n)
            dyn_motion = synth_motion
        artifact = 2800.0 * (dyn_motion / max(float(np.std(dyn_motion)), 0.05))
        red = red + 0.8 * artifact
        infrared = infrared + artifact

    if fault_norm == "lost_contact":
        red = rng.normal(8.0, 1.5, n)
        infrared = rng.normal(6.0, 1.2, n)

    if fault_norm == "unplugged_inertial":
        ax = np.zeros(n, dtype=float)
        ay = np.zeros(n, dtype=float)
        az = np.zeros(n, dtype=float)

    if fault_norm in ("open_thermistor", "combined"):
        therm_adc = float(s_cfg.get("adc_max", 4095.0))

    raw_samples = {
        "timestamp": timestamp,
        "red": red,
        "infrared": infrared,
        "ax": ax,
        "ay": ay,
        "az": az,
        "thermistor_adc": float(therm_adc),
        "fault_label": fault_norm,
    }
    truth = {
        "true_hr_bpm": float(true_hr_bpm),
        "true_spo2_pct": float(true_spo2_pct),
        "true_skin_temp_c": float(skin_temp_c),
        "motion_amp_g": float(motion_amp_g),
        "fault": fault_norm,
    }
    return raw_samples, truth
