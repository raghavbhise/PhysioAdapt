/**
 * PhysioAdapt ESP32 Main Entry Point (PlatformIO / Arduino framework)
 *
 * Interrupt flags mark data-ready events; all signal processing and engine updates
 * execute outside ISR context in loop().
 */
#ifdef ARDUINO
#include <Arduino.h>
#include "board_config.h"
#include "core_types.h"

extern void sensors_init();
extern void feedback_init();

static volatile bool g_ppg_ready = false;
static volatile bool g_imu_ready = false;

void IRAM_ATTR on_ppg_int() { g_ppg_ready = true; }
void IRAM_ATTR on_imu_int() { g_imu_ready = true; }

void setup() {
    Serial.begin(115200);
    sensors_init();
    feedback_init();
    attachInterrupt(digitalPinToInterrupt(physioadapt::PIN_MAX30102_INT), on_ppg_int, FALLING);
    attachInterrupt(digitalPinToInterrupt(physioadapt::PIN_MPU6050_INT), on_imu_int, RISING);
    Serial.println("PhysioAdapt ESP32 prototype initialized (not clinically validated).");
}

void loop() {
    if (g_ppg_ready) {
        g_ppg_ready = false;
        // Read MAX30102 FIFO into timestamped buffer and run processing pipeline.
    }
    if (g_imu_ready) {
        g_imu_ready = false;
        // Read MPU6050 accel sample into aligned buffer.
    }
    delay(5);
}
#endif
