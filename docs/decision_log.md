# Design Decision Log & Open Risks

## Provisional Decisions (Frozen for v0.1.0 Prototype)

| ID | Area | Decision | Status |
|----|------|----------|--------|
| D01 | Primary UI | Streamlit Python app replaces custom HTML/JS for MVP; JS parity deferred pending patent review | Provisional |
| D02 | HRV metric | RMSSD computed from valid successive RR intervals (270–1700 ms) | Provisional |
| D03 | Baseline windows | 7-day short / 28-day long, min 3 history days, EWMA α = 0.25, explicit variance floors | Provisional |
| D04 | Strain & load excess | One-sided non-negative standardized deviations with missing-channel re-normalization; acute 7d vs chronic 28d | Provisional |
| D05 | Capacity mapping | Linear penalty from `reference_units = 100`, scaled by personal sensitivity factor and time-of-day factor | Provisional |
| D06 | Activity catalogue | 5 types (`rest_mobility`, `walk`, `cycle`, `jog`, `strength`) × 4 intensities × 6 durations | Provisional |
| D07 | Recommendation | `capacity_fraction = 0.70`, 4 strain bands, deterministic tie-break | Provisional |
| D08 | Observed cost | HR reserve cost + 1-minute HRR penalty + optional downstream sleep indicator penalty | Provisional |
| D09 | NLMS calibration | `learning_rate = 0.25`, `epsilon = 25.0`, step clip `±0.25`, bounds `[0.05, 3.50]` | Provisional |
| D10 | Burn-in vs eval window | 14-day initial burn-in precedes the 150-day evaluation window (total 164 simulated days per cohort user) | Provisional |
| D11 | Parity tolerances | Proposed `1e-5` desktop C++ / `1e-3` embedded | Provisional |

## Open Risks

1. **Draft omissions:** Exact original equations for capacity, strain, observed cost, and NLMS hyperparameters were not provided in the planning PDF. Results are regenerated transparently from the provisional spec and are not forced to match draft reference tables.
2. **Sensor artifacts & unvalidated SpO₂:** Ratio-of-ratios SpO₂ (`110 - 25R`) is purely simulated and unvalidated.
3. **Clinical boundary:** Capacity units must never be presented as medical clearance or safe exertion limits.
4. **JavaScript parity:** Confirm with inventors whether a JS port is required by the patent plan.
5. **Hardware verification:** ESP32 firmware has not yet been bench-tested on physical hardware; pinouts and electrical ratings require datasheet review before assembly.
6. **Confidentiality:** Keep repository private until cleared by the patent advisor.
