/**
 * Board-specific sensor driver scaffold (MAX30102 0x57, MPU6050 0x68, NTC GPIO32, Battery GPIO35).
 * Isolated from canonical core engines. Use replay mode before attaching physical hardware.
 */
#include "board_config.h"

#ifdef ARDUINO
#include <Arduino.h>
#include <Wire.h>

void sensors_init() {
    Wire.begin(physioadapt::PIN_I2C_SDA, physioadapt::PIN_I2C_SCL);
    pinMode(physioadapt::PIN_MAX30102_INT, INPUT_PULLUP);
    pinMode(physioadapt::PIN_MPU6050_INT, INPUT_PULLUP);
}

float read_battery_voltage_raw() {
    return static_cast<float>(analogRead(physioadapt::PIN_BATTERY_SENSE_ADC));
}
#endif
