/**
 * Non-blocking session controller scaffold with 60-second recovery window.
 */
#ifdef ARDUINO
#include <Arduino.h>

static bool g_session_active = false;
static unsigned long g_recovery_start_ms = 0;
static bool g_recovery_pending = false;

void session_start() {
    g_session_active = true;
    g_recovery_pending = false;
}

void session_stop() {
    g_session_active = false;
    g_recovery_pending = true;
    g_recovery_start_ms = millis();
}

bool session_recovery_complete() {
    if (!g_recovery_pending) return false;
    if (millis() - g_recovery_start_ms >= 60000UL) {
        g_recovery_pending = false;
        return true;
    }
    return false;
}
#endif
