/*
 * Slab-Guard PK — Non-Invasive ESP32 Electricity Meter LED Blink Reader
 * ---------------------------------------------------------------------
 * Hardware:
 *   - ESP32 DevKit
 *   - Photodiode / LDR sensor module (digital DO pin -> GPIO 34 or 27)
 *   - Tape sensor gently on the OUTSIDE glass directly over the meter's
 *     blinking red "IMP" LED (typically 3200 imp/kWh or 1600 imp/kWh).
 *   - NEVER open or tamper with the utility meter seal.
 */

#include <WiFi.h>
#include <HTTPClient.h>

// ── User Configuration ───────────────────────────────────────────────────────
const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* API_URL       = "http://192.168.1.100:8000/api/reading";
const char* API_TOKEN     = "slabguard-dev-token";

const int   SENSOR_PIN    = 27;       // Digital output from LDR/photodiode module
const int   IMP_PER_KWH   = 3200;     // Check label on your meter (3200 or 1600)
const unsigned long POST_INTERVAL_MS = 300000; // Send every 5 minutes
const unsigned long DEBOUNCE_MS      = 45;     // Prevent double-counting one blink

volatile unsigned long pulseCount = 0;
volatile unsigned long lastPulseMs = 0;
unsigned long lastPostMs = 0;

void IRAM_ATTR onLedBlink() {
  unsigned long now = millis();
  if (now - lastPulseMs > DEBOUNCE_MS) {
    pulseCount++;
    lastPulseMs = now;
  }
}

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  int retries = 0;
  while (WiFi.status() != WL_CONNECTED && retries < 30) {
    delay(500);
    Serial.print(".");
    retries++;
  }
  Serial.println(WiFi.status() == WL_CONNECTED ? " Connected!" : " Failed.");
}

void sendPulses(unsigned long pulses) {
  if (WiFi.status() != WL_CONNECTED) connectWiFi();
  if (WiFi.status() != WL_CONNECTED) return;

  HTTPClient http;
  http.begin(API_URL);
  http.addHeader("Content-Type", "application/json");
  http.addHeader("X-API-Token", API_TOKEN);

  String payload = "{\"pulse_count\": " + String(pulses) +
                   ", \"imp_per_kwh\": " + String(IMP_PER_KWH) +
                   ", \"source\": \"esp32_led\"}";

  int code = http.POST(payload);
  Serial.printf("POST %lu pulses -> HTTP %d\n", pulses, code);
  http.end();
}

void setup() {
  Serial.begin(115200);
  pinMode(SENSOR_PIN, INPUT);
  attachInterrupt(digitalPinToInterrupt(SENSOR_PIN), onLedBlink, RISING);
  connectWiFi();
}

void loop() {
  unsigned long now = millis();
  if (now - lastPostMs >= POST_INTERVAL_MS) {
    noInterrupts();
    unsigned long batch = pulseCount;
    pulseCount = 0;
    interrupts();

    if (batch > 0) {
      sendPulses(batch);
    }
    lastPostMs = now;
  }
  delay(200);
}
