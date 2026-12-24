# PhysioAdapt

**Wearable System for Dynamic Personalized Activity Capacity Estimation and Response-Based Adaptation**

> **Important Notice & Boundaries**
> - This repository is a **research and wellness prototype**, **not** a clinically validated medical device or exercise-clearance tool.
> - **Capacity units** are internal model representations, not established measures of safe exertion.
> - All sensor streams, sleep scores, and $\text{SpO}_2$ estimates in this MVP are **synthetic / simulated and unvalidated**.
> - **Confidentiality:** Do not publish patent drafts, personal data, or potentially undisclosed inventive details without patent advisor approval.

## Quickstart

### 1. Environment setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Run the Streamlit simulator and dashboard

```bash
streamlit run app.py
```

### 3. Run reproducible experiments

Each command writes an immutable timestamped run folder under `results/` with `manifest.json`, resolved config, metrics, CSV traces, and plots:

```bash
# Experiment B: Three-day closed-loop adaptation demo
python -m experiments.three_day --config configs/three_day.json

# Experiment A: Virtual sensing & fault-injection benchmark
python -m experiments.sensor_faults --seed 42

# Experiment C: 40-user, 150-day cohort (14-day burn-in), 5 baselines + 3 ablations
python -m experiments.cohort --config configs/cohort.json
```

### 4. Run automated tests

```bash
pytest
```

## Architecture

Runtime closed-loop workflow:

```text
SENSE (100) → QUALITY GATE (102) → PERSONAL BASELINE (104) → CURRENT STATE (106)
  → CAPACITY (108) → ACTIVITY COST (110) → RECOMMEND (112)
  → OBSERVE RESPONSE (114) → CALIBRATE (116) → PERSIST (120) → REPEAT
```

Pre-session predictions are persisted before observing outcomes. Simulator ground truth lives strictly in `simulation/` and is never exposed to core engines in `src/physioadapt/`.

## Repository Layout

- `configs/` — Parameters, seeds, activity catalogue, and experiment configurations
- `data/schemas/` — Data entity schemas and contract definitions
- `data/fixtures/` — Small deterministic synthetic fixtures (including Python/C++ parity fixture)
- `src/physioadapt/` — Canonical deterministic Python core engines (100–120)
- `simulation/` — Body model (500), virtual sensors (502), session controller (508), presets/cohorts (512), evaluation (514)
- `experiments/` — Reproducible CLI experiments (`three_day`, `sensor_faults`, `cohort`)
- `dashboard/` & `app.py` — Streamlit simulator, virtual OLED wearable, fault controls, history & reports
- `firmware/` — ESP32 C++ PlatformIO project with hardware mapping and parity core
- `tests/` — Acceptance tests T01–T08 mapped to blueprint traceability gates
- `docs/` — Architecture, provisional equations, setup guide, claim mapping, and decision log
- `results/` — Generated run manifests, metrics, traces, and plots (gitignored)

## Status

- Core Python engines, simulation test bench, experiments, Streamlit UI, and test suite: **implemented (synthetic validation)**
- ESP32 C++ firmware: **scaffolded with replay parity core; not yet bench-tested on physical hardware**
- Draft-vs-generated metrics: All experimental outputs are generated independently from the documented provisional specification and are **not** forced to match draft reference tables.
