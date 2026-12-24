#pragma once
/**
 * PhysioAdapt ESP32 Hardware Mapping (Blueprint p. 12, Draft Figs. 3-4)
 *
 * SAFETY NOTE: Verify exact board pinouts, pull-ups, and electrical ratings against
 * component datasheets before physical assembly.
 */

#include <stdint.h>

namespace physioadapt {

// Shared I2C bus (standard ESP32 defaults; verify per devkit revision)
static constexpr uint8_t PIN_I2C_SDA = 21;
static constexpr uint8_t PIN_I2C_SCL = 22;

// Sensor / Display I2C addresses & interrupts
static constexpr uint8_t ADDR_MAX30102_PPG = 0x57;
static constexpr uint8_t PIN_MAX30102_INT  = 4;    // GPIO4

static constexpr uint8_t ADDR_MPU6050_IMU  = 0x68;
static constexpr uint8_t PIN_MPU6050_INT   = 19;   // GPIO19

static constexpr uint8_t ADDR_SSD1306_OLED = 0x3C;

// Analog channels
static constexpr uint8_t PIN_NTC_THERMISTOR_ADC = 32;  // GPIO32
static constexpr uint8_t PIN_BATTERY_SENSE_ADC  = 35;  // GPIO35

// User buttons & feedback actuators (transistor-driven vibration motor + flyback diode)
static constexpr uint8_t PIN_BTN_START_STOP = 14;
static constexpr uint8_t PIN_BTN_CONFIRM    = 27;
static constexpr uint8_t PIN_BUZZER         = 25;
static constexpr uint8_t PIN_VIBRATION      = 26;

// Nominal sampling rate
static constexpr float SAMPLE_RATE_HZ = 100.0f;

// NTC beta parameters (draft beta = 3950)
static constexpr float NTC_BETA        = 3950.0f;
static constexpr float NTC_R0_OHM      = 10000.0f;
static constexpr float NTC_T0_K        = 298.15f;
static constexpr float NTC_SERIES_OHM  = 10000.0f;
static constexpr float ADC_MAX_VALUE   = 4095.0f;

}  // namespace physioadapt
