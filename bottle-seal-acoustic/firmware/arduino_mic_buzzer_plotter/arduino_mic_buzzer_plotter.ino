// arduino_mic_buzzer_plotter.ino
// Standalone Arduino IDE Serial Plotter sketch for Original INMP441 Amplitude,
// Buzzer Output, and Measured Acoustic Frequency (Hz).
//
// Board: Seeed Studio XIAO ESP32-S3 (ESP32S3 Dev Module)
// Arduino IDE -> Tools:
//   - Board: "XIAO_ESP32S3" or "ESP32S3 Dev Module"
//   - USB CDC On Boot: "Enabled"
// Open Arduino IDE -> Tools -> Serial Plotter @ 115200 baud to view live original traces.
//
// NOTE: To stream raw 16 kHz I2S audio frames directly to the SealCheck QC web dashboard,
// flash firmware/esp32_microphone/esp32_microphone.ino instead.

#include <Arduino.h>
#include <ESP_I2S.h>
#include <math.h>

// Exact wiring from 2D Schematic (/circuit):
// INMP441 SCK -> D3 (GPIO 4)
// INMP441 WS  -> D4 (GPIO 5)
// INMP441 SD  -> D5 (GPIO 6)
// INMP441 L/R -> GND (Left I2S slot)
// Buzzer +    -> D8 (GPIO 7)
static const int PIN_I2S_BCLK = 4;
static const int PIN_I2S_WS   = 5;
static const int PIN_I2S_SD   = 6;
static const int PIN_BUZZER   = 7;

static const uint32_t SAMPLE_RATE = 16000;
static const size_t   WIN_SAMPLES = 256; // 16 ms analysis window
static const double   FULL_SCALE  = 8388608.0; // 2^23 for 24-bit signed INMP441

I2SClass i2s;
static int32_t raw_buf[WIN_SAMPLES];
static double  norm_buf[WIN_SAMPLES];

// Periodic excitation cycle (auto 550 ms buzzer pulse every 2500 ms, or via Serial command)
static bool     auto_excite = true;
static bool     buzzer_on   = false;
static uint32_t last_cycle  = 0;

static inline int32_t slot_to_24bit(int32_t raw) {
  return raw >> 8; // sign-extend 24-bit left-aligned sample inside 32-bit I2S slot
}

// Pure Goertzel power estimate at target frequency (Hz) on zero-mean normalized audio
static double goertzel_power(const double *x, size_t n, double target_hz) {
  double omega = (2.0 * M_PI * target_hz) / (double)SAMPLE_RATE;
  double coeff = 2.0 * cos(omega);
  double q0 = 0.0, q1 = 0.0, q2 = 0.0;
  for (size_t i = 0; i < n; i++) {
    double w = 0.5 * (1.0 - cos((2.0 * M_PI * i) / (double)(n - 1))); // Hann window
    q0 = coeff * q1 - q2 + x[i] * w;
    q2 = q1;
    q1 = q0;
  }
  return q1 * q1 + q2 * q2 - coeff * q1 * q2;
}

static void handle_serial_commands() {
  while (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    cmd.toUpperCase();
    if (cmd == "B" || cmd == "SEAL" || cmd == "EXCITE") {
      auto_excite = false;
      buzzer_on = true;
      digitalWrite(PIN_BUZZER, HIGH);
      last_cycle = millis();
    } else if (cmd == "OFF" || cmd == "STOP" || cmd == "UNSEAL") {
      auto_excite = false;
      buzzer_on = false;
      digitalWrite(PIN_BUZZER, LOW);
    } else if (cmd == "AUTO") {
      auto_excite = true;
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, LOW);

  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1, PIN_I2S_SD);
  i2s.setTimeout(100);
  i2s.begin(I2S_MODE_STD, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT);
  last_cycle = millis();
}

void loop() {
  handle_serial_commands();

  uint32_t now = millis();
  if (auto_excite) {
    uint32_t phase = (now - last_cycle) % 2500;
    buzzer_on = (phase < 550);
    digitalWrite(PIN_BUZZER, buzzer_on ? HIGH : LOW);
  }

  size_t got = i2s.readBytes((char *)raw_buf, sizeof(raw_buf)) / sizeof(int32_t);
  if (got < WIN_SAMPLES) return;

  double mean = 0.0;
  for (size_t i = 0; i < got; i++) {
    raw_buf[i] = slot_to_24bit(raw_buf[i]);
    mean += (double)raw_buf[i];
  }
  mean /= (double)got;

  double sum_sq = 0.0;
  double peak_abs = 0.0;
  for (size_t i = 0; i < got; i++) {
    double v = ((double)raw_buf[i] - mean) / FULL_SCALE;
    norm_buf[i] = v;
    sum_sq += v * v;
    double a = fabs(v);
    if (a > peak_abs) peak_abs = a;
  }

  double rms = sqrt(sum_sq / (double)got);
  double mic_amp_pct = peak_abs * 100.0;
  double mic_dbfs = 20.0 * log10(rms + 1e-9);

  // Measure dominant frequency across 500 Hz - 7500 Hz (fine resolution near 5 kHz buzzer)
  double best_hz = 0.0;
  double best_pow = 0.0;
  for (int hz = 500; hz <= 7500; hz += 125) {
    double p = goertzel_power(norm_buf, got, (double)hz);
    if (p > best_pow) {
      best_pow = p;
      best_hz = (double)hz;
    }
  }

  // Serial Plotter friendly named channels:
  // 1) Original INMP441 peak amplitude (% FS)
  // 2) Original INMP441 RMS level (dBFS)
  // 3) Original Buzzer drive output (0 = LOW, 50 = HIGH for plotter visibility)
  // 4) Measured dominant frequency in kHz*10 (e.g. 50.0 = 5000 Hz) + exact Peak_Freq_Hz
  Serial.printf("Mic_Amplitude_Pct:%.2f Mic_dBFS:%.1f Buzzer_Out:%d Peak_Freq_Hz:%.0f\n",
                mic_amp_pct, mic_dbfs, buzzer_on ? 50 : 0, best_hz);
}
