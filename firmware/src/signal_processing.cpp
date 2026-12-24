/**
 * Signal processing scaffold (Engine 100):
 * AC/DC PPG separation, peak HR, RMSSD HRV, dynamic IMU intensity, NTC conversion.
 * Note: SpO2 (110 - 25R) is simulated/unvalidated.
 */
#include "board_config.h"
#include "core_types.h"

namespace physioadapt {

bool is_thermistor_valid(double adc_reading, double* out_temp_c) {
    bool ok = false;
    const double t = convert_thermistor_adc(adc_reading, &ok);
    if (out_temp_c) *out_temp_c = t;
    return ok;
}

}  // namespace physioadapt
