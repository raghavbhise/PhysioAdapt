#include "core_types.h"

#include <algorithm>
#include <cmath>

namespace physioadapt {

namespace {
constexpr double kRefUnits = 100.0;
constexpr double kStrainDrop = 15.0;
constexpr double kLxDrop = 12.0;
constexpr double kSensRefSum = 1.50;
constexpr double kSensStrength = 0.35;
constexpr double kSensMin = 0.65;
constexpr double kSensMax = 1.30;
constexpr double kMinCap = 15.0;
constexpr double kMaxCap = 125.0;

constexpr double kHrReserveScale = 0.52;
constexpr double kDurNorm = 30.0;
constexpr double kHrrTarget = 25.0;
constexpr double kHrrPenaltyPerBpm = 0.45;

constexpr double kLearningRate = 0.25;
constexpr double kEpsilon = 25.0;
constexpr double kMaxStepAbs = 0.25;
constexpr double kMaxValidCost = 300.0;
constexpr double kMinWeight = 0.05;
constexpr double kMaxWeight = 3.50;

inline double clamp_d(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}
}  // namespace

double convert_thermistor_adc(double adc_value, bool* valid) {
    constexpr double kAdcMax = 4095.0;
    constexpr double kBeta = 3950.0;
    constexpr double kR0 = 10000.0;
    constexpr double kT0K = 298.15;
    constexpr double kSeries = 10000.0;

    if (!std::isfinite(adc_value) || adc_value <= 5.0 || adc_value >= (kAdcMax - 5.0)) {
        if (valid) *valid = false;
        return 0.0;
    }
    const double r_ntc = kSeries * (adc_value / (kAdcMax - adc_value));
    if (r_ntc <= 0.0) {
        if (valid) *valid = false;
        return 0.0;
    }
    const double inv_t = (1.0 / kT0K) + (1.0 / kBeta) * std::log(r_ntc / kR0);
    const double temp_c = (1.0 / inv_t) - 273.15;
    const bool ok = (temp_c >= 25.0 && temp_c <= 42.0);
    if (valid) *valid = ok;
    return ok ? temp_c : 0.0;
}

double apply_motion_confidence_gate(double base_conf, double ppg_motion_corr, double motion_intensity, bool* valid) {
    double conf = clamp_d(base_conf, 0.0, 1.0);
    if (std::isfinite(ppg_motion_corr) && std::isfinite(motion_intensity) &&
        std::fabs(ppg_motion_corr) > 0.60 && motion_intensity > 0.10) {
        conf *= 0.30;
    }
    const bool ok = conf >= 0.50;
    if (valid) *valid = ok;
    return conf;
}

double compute_load_excess(double acute_load, double chronic_load, double chronic_floor, double lx_max) {
    if (!std::isfinite(acute_load) || !std::isfinite(chronic_load)) {
        return 0.0;
    }
    const double denom = std::max(chronic_load, chronic_floor);
    const double lx = std::max(0.0, (acute_load - chronic_load) / denom);
    return std::min(lx, lx_max);
}

CapacityResult estimate_capacity(
    const StateSnapshot& state,
    const ModelWeights& weights,
    double tod_factor,
    double consumed_load
) {
    if (!state.available || !std::isfinite(state.strain_index) || !std::isfinite(state.load_excess)) {
        return {0.0, 0.0, 1.0, tod_factor, false};
    }
    const double w_sum = weights.w0 + weights.w1 + weights.w2;
    const double ratio = w_sum / kSensRefSum;
    const double sens = clamp_d(1.0 - kSensStrength * (ratio - 1.0), kSensMin, kSensMax);
    const double raw_gross = (kRefUnits - kStrainDrop * state.strain_index - kLxDrop * state.load_excess) * sens * tod_factor;
    const double gross = clamp_d(raw_gross, kMinCap, kMaxCap);
    const double safe_consumed = std::max(0.0, consumed_load);
    return {gross, std::max(0.0, gross - safe_consumed), sens, tod_factor, true};
}

CostResult predict_cost(
    double base_cost_per_min,
    int duration_min,
    const StateSnapshot& state,
    const ModelWeights& weights
) {
    const double scale = base_cost_per_min * static_cast<double>(duration_min);
    const double x0 = scale;
    const double x1 = scale * state.strain_index;
    const double x2 = scale * state.load_excess;
    const double raw = x0 * weights.w0 + x1 * weights.w1 + x2 * weights.w2;
    return {base_cost_per_min, std::max(0.0, raw), x0, x1, x2};
}

ObservedResponseResult evaluate_response(
    double resting_hr_bpm,
    double avg_hr_bpm,
    double hr_end_bpm,
    double hr_60s_bpm,
    int duration_min,
    bool hr_quality_valid
) {
    if (!hr_quality_valid || duration_min <= 0 ||
        !std::isfinite(resting_hr_bpm) || !std::isfinite(avg_hr_bpm) ||
        !std::isfinite(hr_end_bpm) || !std::isfinite(hr_60s_bpm)) {
        return {0.0, 0.0, false};
    }
    const double hr_delta = std::max(0.0, avg_hr_bpm - resting_hr_bpm);
    const double hr_comp = hr_delta * kHrReserveScale * (static_cast<double>(duration_min) / kDurNorm);
    const double hrr_60s = hr_end_bpm - hr_60s_bpm;
    const double rec_pen = std::max(0.0, kHrrTarget - hrr_60s) * kHrrPenaltyPerBpm;
    return {std::max(0.0, hr_comp + rec_pen), hrr_60s, true};
}

CalibrationResult nlms_update(
    const ModelWeights& current,
    double predicted_cost,
    double observed_cost,
    double x0,
    double x1,
    double x2,
    bool valid,
    bool already_calibrated
) {
    if (!valid || already_calibrated ||
        !std::isfinite(predicted_cost) || !std::isfinite(observed_cost) ||
        observed_cost < 0.0 || observed_cost > kMaxValidCost) {
        return {current, 0.0, false};
    }
    const double err = observed_cost - predicted_cost;
    const double denom = kEpsilon + x0 * x0 + x1 * x1 + x2 * x2;
    if (denom <= 0.0 || !std::isfinite(denom)) {
        return {current, err, false};
    }
    const double d0 = clamp_d((kLearningRate * err * x0) / denom, -kMaxStepAbs, kMaxStepAbs);
    const double d1 = clamp_d((kLearningRate * err * x1) / denom, -kMaxStepAbs, kMaxStepAbs);
    const double d2 = clamp_d((kLearningRate * err * x2) / denom, -kMaxStepAbs, kMaxStepAbs);
    ModelWeights next{
        clamp_d(current.w0 + d0, kMinWeight, kMaxWeight),
        clamp_d(current.w1 + d1, kMinWeight, kMaxWeight),
        clamp_d(current.w2 + d2, kMinWeight, kMaxWeight),
        current.version + 1
    };
    return {next, err, true};
}

}  // namespace physioadapt
