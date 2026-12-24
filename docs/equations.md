# Mathematical Specification (Provisional)

> **Important:** The patent draft omits several exact equations, hyperparameters, and synthetic generator details. Formulas marked **[PROPOSED]** are clean, documented implementation proposals intended to be reviewed and frozen against original artifacts or inventor approval.

## 100 · Sensing & Signal Processing

- **PPG filtering:** Remove slow/DC component using moving-average baseline subtraction (high-pass ~0.5 Hz equivalent), then low-pass smooth (~4 Hz cutoff) at nominal $f_s = 100\text{ Hz}$.
- **Heart rate (HR):** Detect systolic peaks with minimum refractory distance $\ge 0.27\text{ s}$ (≤ 220 bpm); compute $\text{HR} = 60 / \overline{\Delta t}$.
- **HRV (RMSSD):** From valid successive RR intervals ($270\text{–}1700\text{ ms}$),
  $$\text{RMSSD} = \sqrt{\frac{1}{N-1}\sum_{i=1}^{N-1} (\text{RR}_{i+1} - \text{RR}_i)^2}$$
- **$\text{SpO}_2$ [DRAFT EXAMPLE — SIMULATED/UNVALIDATED]:**
  $$R = \frac{\text{AC}_{\text{red}} / \text{DC}_{\text{red}}}{\text{AC}_{\text{IR}} / \text{DC}_{\text{IR}}}, \qquad \text{SpO}_2 = \text{clip}(110 - 25 R, 70, 100)$$
- **Inertial motion:** Acceleration magnitude $a = \sqrt{a_x^2 + a_y^2 + a_z^2}$; dynamic component $a_{\text{dyn}} = a - \overline{a}$; motion intensity is the RMS of $a_{\text{dyn}}$ (in $g$). Step count uses positive peak detection above threshold.
- **Thermistor temperature (Beta equation, draft $\beta = 3950$):**
  $$R_{\text{ntc}} = R_{\text{series}} \cdot \frac{\text{ADC}}{\text{ADC}_{\max} - \text{ADC}}, \qquad T(^\circ\text{C}) = \left(\frac{1}{T_0} + \frac{1}{\beta}\ln\frac{R_{\text{ntc}}}{R_0}\right)^{-1} - 273.15$$
  Reject readings outside $25\text{–}42^\circ\text{C}$ or open/short-circuit ADC limits.

## 102 · Data Quality Gating [DRAFT SPEC]

Time-align PPG pulsatile component and dynamic inertial magnitude. Let $r = \text{corr}(\text{PPG}_{\text{AC}}, a_{\text{dyn}})$ and $m = \text{motion intensity}$.

- Missing, disconnected, flat-window, undefined-correlation, or out-of-range channels receive confidence `0.0`, `valid = False`.
- If $|r| > 0.60$ and $m > 0.10$, multiply HR confidence by `0.30`.
- Any metric with confidence `< 0.50` is marked `valid = False` and withheld from baseline and calibration engines.

## 104 · Personal Baseline [PROPOSED]

Using strictly earlier qualified daily records ($t' < t$, no data leakage):
- Rolling mean, median, std, IQR, 25th/75th percentiles over configurable short (7 d) and long (28 d) windows.
- EWMA mean with $\alpha = 0.25$.
- Variance floors prevent division by near-zero std.
- If fewer than `min_history_days = 3` observations exist, flag `warm_up = True`.

## 106 · Current State ($S$ and $L_x$) [PROPOSED]

One-sided non-negative standardized deviations (only worse-than-baseline deviations increase strain):
- $z_{\text{RHR}} = \max(0, (\text{RHR} - \mu_{\text{RHR}}) / \sigma_{\text{RHR}})$
- $z_{\text{HRV}} = \max(0, (\mu_{\text{HRV}} - \text{HRV}) / \sigma_{\text{HRV}})$
- $z_{\text{sleep,h}} = \max(0, (\mu_h - h) / \sigma_h)$
- $z_{\text{sleep,q}} = \max(0, (\mu_q - q) / \sigma_q)$

Strain index $S$:
$$S = \text{clip}\left(\frac{\sum_{k \in \mathcal{A}} w_k z_k}{\sum_{k \in \mathcal{A}} w_k},\ 0,\ 3.5\right)$$
where $\mathcal{A}$ is the set of available valid channels (missing channels are re-normalized out rather than imputed as zero).

Load excess $L_x$:
$$L_x = \text{clip}\left(\frac{\max(0, \text{load}_{\text{acute}} - \text{load}_{\text{chronic}})}{\max(\text{load}_{\text{chronic}}, \text{floor})},\ 0,\ 2.0\right)$$

## 108 · Activity Capacity [PROPOSED]

$$\text{sens\_factor} = \text{clip}\left(1 - \gamma\left(\frac{w_0 + w_1 + w_2}{w_{\text{ref}}} - 1\right),\ 0.65,\ 1.30\right)$$
$$\text{gross\_capacity} = \text{clip}\left((C_{\text{ref}} - k_S S - k_L L_x) \cdot \text{sens\_factor} \cdot f_{\text{tod}},\ C_{\min},\ C_{\max}\right)$$
$$\text{remaining\_capacity} = \max(0,\ \text{gross\_capacity} - \text{consumed\_load})$$

## 110 · Activity Cost [DRAFT CLAIM 10 + TABLE 2 INIT]

$$\text{predicted\_cost} = \text{base\_cost}(a, i) \cdot d \cdot (w_0 + w_1 S + w_2 L_x)$$
Initial weights: $(w_0, w_1, w_2) = (1.00, 0.30, 0.20)$. Feature vector:
$$\mathbf{x} = \text{base\_cost}(a, i) \cdot d \cdot [1,\ S,\ L_x]$$

## 112 · Recommendation [DRAFT CLAIM 12 + PROPOSED TIE-BREAK]

1. Restrict allowed intensities based on strain band of $S$.
2. Filter feasible candidates where $\text{predicted\_cost} \le \eta \cdot \text{remaining\_capacity}$ ($\eta = 0.70$).
3. Select largest predicted cost, breaking ties deterministically by: duration descending, intensity ascending, activity name ascending.
4. If no feasible candidate or required state is unavailable, return no recommendation with explicit explanation.

## 114 · Observed Response Cost [PROPOSED]

Given session average HR $\overline{\text{HR}}$, resting HR $\text{HR}_0$, end-of-session HR $\text{HR}_{\text{end}}$, and 60-second recovery HR $\text{HR}_{60}$:
- $\text{HRR}_{60} = \text{HR}_{\text{end}} - \text{HR}_{60}$
- $\text{hr\_cost} = \max(0, \overline{\text{HR}} - \text{HR}_0) \cdot c_{\text{hr}} \cdot (d / 30)$
- $\text{recovery\_penalty} = \max(0, \text{HRR}_{\text{target}} - \text{HRR}_{60}) \cdot c_{\text{rec}}$
- $\text{observed\_cost} = \max(0, \text{hr\_cost} + \text{recovery\_penalty} + \text{downstream\_penalty})$

Deduplicate delayed updates using `event_id`.

## 116 · Calibration (NLMS) [PROPOSED]

$$e = \text{observed\_cost} - \text{predicted\_cost}$$
$$\Delta \mathbf{w} = \text{clip}\left(\frac{\mu \cdot e \cdot \mathbf{x}}{\epsilon + \mathbf{x}^\top \mathbf{x}},\ -\Delta_{\max},\ \Delta_{\max}\right)$$
$$\mathbf{w}_{\text{next}} = \text{clip}(\mathbf{w} + \Delta \mathbf{w},\ w_{\min},\ w_{\max})$$
Defaults: $\mu = 0.25$, $\epsilon = 25.0$, $w \in [0.05, 3.50]$.
Skip update if session is invalid, incomplete, non-finite, or already calibrated (`session_id` idempotency).
