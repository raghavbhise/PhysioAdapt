# Claim, Figure & Acceptance Traceability Matrix

> This mapping documents engineering traceability to the planning blueprint v1.1 (derived from `Patent Draft.docx`). It does **not** assert legal validity, patentability, or clinical efficacy.

| Blueprint Test | Draft Claim Coverage | Implementation Modules | Test File |
|----------------|---------------------|------------------------|-----------|
| T01 Sensing & quality | Claims 2, 8, 9; Figs. 3 & 5 | `src/physioadapt/sensing.py`, `src/physioadapt/quality.py` | `tests/test_t01_sensing_quality.py` |
| T02 Baseline & state | Claims 1, 3 | `src/physioadapt/baseline.py`, `src/physioadapt/state.py` | `tests/test_t02_baseline_state.py` |
| T03 Capacity & activity cost | Claims 4, 5, 10, 11 | `src/physioadapt/capacity.py`, `src/physioadapt/activity_cost.py` | `tests/test_t03_capacity_cost.py` |
| T04 Recommendation | Claims 1, 7, 12 | `src/physioadapt/recommendation.py` | `tests/test_t04_recommendation.py` |
| T05 Response & calibration | Claims 6, 7, 11, 12 | `src/physioadapt/response.py`, `src/physioadapt/calibration.py` | `tests/test_t05_response_calibration.py` |
| T06 End-to-end & persistence | Claims 1, 7 | `src/physioadapt/pipeline.py`, `src/physioadapt/storage.py` | `tests/test_t06_end_to_end_persistence.py` |
| T07 Sensor faults & cohort | Tables 1–3; Fig. 5 | `simulation/sensors.py`, `simulation/presets.py`, `simulation/evaluation.py`, `experiments/` | `tests/test_t07_faults_and_cohort.py` |
| T08 Cross-language parity & UI | Fig. 1–2; p. 8, 11–13 | `firmware/src/engines.cpp`, `firmware/replay_test.cpp`, `data/fixtures/parity_fixture.json`, `app.py`, `dashboard/` | `tests/test_t08_parity_and_ui.py` |

## Figures Mapping

- **Fig. 1 & 2 (Closed-loop architecture & runtime flow):** `src/physioadapt/pipeline.py`, `docs/architecture.md`
- **Fig. 3 & 4 (Hardware block diagram & ESP32 wiring):** `firmware/include/board_config.h`, `firmware/src/`
- **Fig. 5 (Simulation test bench 500–516):** `simulation/` + `experiments/` + `dashboard/session.py`

## Tables Mapping

- **Table 1 (Sensor accuracy):** `python -m experiments.sensor_faults --seed 42`
- **Table 2 (Three-day adaptation):** `python -m experiments.three_day --config configs/three_day.json`
- **Table 3 (Cohort baselines & ablations):** `python -m experiments.cohort --config configs/cohort.json`
