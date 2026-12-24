/**
 * OLED SSD1306 (0x3C) and buzzer/vibration feedback scaffold.
 */
#include "board_config.h"

#ifdef ARDUINO
#include <Arduino.h>

void feedback_init() {
    pinMode(physioadapt::PIN_BUZZER, OUTPUT);
    pinMode(physioadapt::PIN_VIBRATION, OUTPUT);
    digitalWrite(physioadapt::PIN_BUZZER, LOW);
    digitalWrite(physioadapt::PIN_VIBRATION, LOW);
}

void feedback_pulse(uint16_t ms) {
    digitalWrite(physioadapt::PIN_BUZZER, HIGH);
    digitalWrite(physioadapt::PIN_VIBRATION, HIGH);
    delay(ms);
    digitalWrite(physioadapt::PIN_BUZZER, LOW);
    digitalWrite(physioadapt::PIN_VIBRATION, LOW);
}
#endif
