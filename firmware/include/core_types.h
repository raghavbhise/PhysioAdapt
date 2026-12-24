#pragma once
/**
 * Shared C++ data contracts matching src/physioadapt/models.py.
 * Kept Arduino-free so engines.cpp can be compiled and parity-tested on desktop.
 */

#include <stdint.h>

namespace physioadapt {

struct QualifiedMetric {
    double value;
    double confidence;
    bool valid;
    const char* reason;
};

struct ModelWeights {
    double w0;
    double w1;
    double w2;
    int version;
};

struct StateSnapshot {
    double strain_index;
    double load_excess;
    bool available;
};

struct CapacityResult {
    double gross_capacity;
    double remaining_capacity;
    double sensitivity_factor;
    double time_of_day_factor;
    bool available;
};

struct CostResult {
    double base_cost_per_min;
    double predicted_cost;
    double x0;
    double x1;
    double x2;
};

struct ObservedResponseResult {
    double observed_cost;
    double hrr_60s_bpm;
    bool valid;
};

struct CalibrationResult {
    ModelWeights next_weights;
    double error;
    bool applied;
};

// Core engine declarations (parity with Python src/physioadapt/)
double convert_thermistor_adc(double adc_value, bool* valid);
double apply_motion_confidence_gate(double base_conf, double ppg_motion_corr, double motion_intensity, bool* valid);
double compute_load_excess(double acute_load, double chronic_load, double chronic_floor = 15.0, double lx_max = 2.0);
CapacityResult estimate_capacity(
    const StateSnapshot& state,
    const ModelWeights& weights,
    double tod_factor,
    double consumed_load = 0.0
);
CostResult predict_cost(
    double base_cost_per_min,
    int duration_min,
    const StateSnapshot& state,
    const ModelWeights& weights
);
ObservedResponseResult evaluate_response(
    double resting_hr_bpm,
    double avg_hr_bpm,
    double hr_end_bpm,
    double hr_60s_bpm,
    int duration_min,
    bool hr_quality_valid
);
CalibrationResult nlms_update(
    const ModelWeights& current,
    double predicted_cost,
    double observed_cost,
    double x0,
    double x1,
    double x2,
    bool valid,
    bool already_calibrated
);

}  // namespace physioadapt
