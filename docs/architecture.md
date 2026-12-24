# PhysioAdapt System Architecture

> **Status:** Research prototype (synthetic validation). Not a clinically validated device.

## Runtime Closed-Loop Workflow

```text
SENSE (100)
  → QUALITY GATE (102)
  → PERSONAL BASELINE (104)
  → CURRENT STATE (106)
  → ACTIVITY CAPACITY (108)
  → ACTIVITY COST (110)
  → RECOMMENDATION (112)
  → [PERSIST PRE-SESSION PREDICTION]
  → OBSERVE RESPONSE (114)
  → CALIBRATE (116)
  → PERSIST ATOMIC UPDATE (120)
  → REPEAT
```

## Module Map (Engines 100–120 & Simulation 500–516)

| Ref | Component | Path | Responsibility |
|-----|-----------|------|----------------|
| 100 | Sensing | `src/physioadapt/sensing.py` | PPG DC/AC filtering, peak HR, RMSSD HRV, simulated SpO₂, IMU steps/motion, NTC thermistor beta conversion |
| 102 | Data quality | `src/physioadapt/quality.py` | PPG–motion correlation gating (>0.6 & motion>0.1 ⇒ ×0.3), confidence threshold (<0.5 withheld) |
| 104 | Baseline | `src/physioadapt/baseline.py` | Rolling mean/median, EWMA, IQR/std, percentiles, strict anti-leakage, warm-up fallback |
| 106 | Current state | `src/physioadapt/state.py` | Strain index S and acute/chronic load excess Lx |
| 108 | Capacity | `src/physioadapt/capacity.py` | Gross capacity, remaining load units, sensitivity scaling, time-of-day factor |
| 110 | Activity cost | `src/physioadapt/activity_cost.py` | Personalized predicted demand with feature vector and model version |
| 112 | Recommendation | `src/physioadapt/recommendation.py` | Strain-band filtering, capacity fraction cap, deterministic tie-breaking |
| 114 | Response | `src/physioadapt/response.py` | Session HR reserve + 1-min HRR penalty → observed cost, event deduplication |
| 116 | Calibration | `src/physioadapt/calibration.py` | NLMS update on valid, finite, non-duplicate errors; bounded weights |
| 118 | UI | `app.py`, `dashboard/` | Streamlit wearable simulator, virtual OLED, fault toggles, reports |
| 120 | Data store | `src/physioadapt/storage.py` | SQLite persistence (PK/FK, atomic updates, idempotent sessions, JSON snapshot) |
| 500 | Body model | `simulation/body.py` | Independent physiological truth (never visible to core engines) |
| 502 | Virtual sensors | `simulation/sensors.py` | 100 Hz PPG, 3-axis accel, thermistor ADC + noise and fault injection |
| 508 | Session ctrl | `simulation/session_controller.py` | Start/stop, 60-second recovery capture, downstream indicators |
| 510 | UI emulation | `dashboard/session.py` | Virtual OLED, buzzer/vibration event indicators |
| 512 | Cohort/presets | `simulation/presets.py` | Good/poor/partial recovery presets and 40-user 150-day synthetic cohort |
| 514 | Evaluation | `simulation/evaluation.py` | MAE, RMSE, accuracy, precision, recall, F1, coverage, per-user & 10-day windows |
| 516 | Outputs | `experiments/utils.py` | Immutable run folders with `manifest.json`, config, metrics, CSV traces, plots |

## Separation of Concerns

1. **Ground-truth isolation:** `simulation/body.py` holds latent user parameters and true physiological response. Only `simulation/sensors.py` and `simulation/evaluation.py` read ground truth; `src/physioadapt/` receives only raw/qualified sensor and daily records.
2. **UI isolation:** Streamlit reads immutable snapshots and triggers explicit pipeline commands; transient UI controls stay in `st.session_state`, while sessions and model versions persist in SQLite.
3. **Cross-language parity:** `data/fixtures/parity_fixture.json` tests identical core decisions between Python (`src/physioadapt/`) and C++ (`firmware/src/engines.cpp`).
4. **Confidentiality:** Do not commit patent drafts, personal identifying data, secrets, or bulk generated databases. Confirm disclosure permissions with the patent advisor before making any repository public.
