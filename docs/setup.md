# Setup & Verification Guide

## Requirements

- Python 3.11+ (tested locally on Python 3.14)
- Optional: `g++` (C++17) for desktop parity test compilation
- Optional: PlatformIO (`pio`) for ESP32 firmware builds

## Installation

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

## Running the Streamlit Simulator

```bash
streamlit run app.py
```

The app runs locally on `http://localhost:8501`. All synthetic data is clearly labeled. State persists to `data/generated/physioadapt.db` (ignored by Git).

## Running Experiments

```bash
python -m experiments.three_day --config configs/three_day.json
python -m experiments.sensor_faults --seed 42
python -m experiments.cohort --config configs/cohort.json
```

Each run creates an immutable directory in `results/<experiment>_<UTC timestamp>_s<seed>/` containing:
- `manifest.json` (config hash, seed, Python/library versions, git revision, timestamp)
- `config.json` (resolved parameters)
- `metrics.json` (summary metrics)
- `*.csv` (traces, per-user errors, window metrics, ablation table)
- `*.png` (diagnostic figures)

## Running Tests

With `pytest`:
```bash
pytest
```

With standard library `unittest` (zero extra deps):
```bash
python -m unittest discover -s tests -v
```

## C++ Parity Replay Test (Optional)

```bash
g++ -std=c++17 -O2 -I firmware/include firmware/src/engines.cpp firmware/replay_test.cpp -o firmware/replay_test
./firmware/replay_test data/fixtures/parity_fixture.json
```

## ESP32 Firmware Build (PlatformIO)

```bash
cd firmware
pio run
```

Before connecting hardware, verify board pinouts and electrical ratings against component datasheets (MAX30102, MPU6050, SSD1306, NTC divider, LiPo protection).
