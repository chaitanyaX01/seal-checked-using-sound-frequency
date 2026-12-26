// esp32_microphone.ino - Bottle Seal Detection: audio capture + buzzer
//
// Board:      ESP32-S3 (N16R8 / N18R8 class dev board), Arduino-ESP32 core 3.x / 4.x
// Microphone: INMP441 I2S  SCK->GPIO4  WS->GPIO5  SD->GPIO6  L/R->GND  VDD->3V3
// Buzzer:     piezo directly on GPIO7 (+) and GND (-). Active piezo: BUZZMODE ACTIVE;
//             passive piezo: BUZZMODE PASSIVE <hz> (LEDC PWM tone). See README.
//
// The firmware never prints plain text. Everything sent to the Mac is inside
// a framed packet (see protocol.h). The Mac sends ASCII command lines.
//
// Arduino IDE settings (Tools menu):
//   Board            : ESP32S3 Dev Module
//   USB CDC On Boot  : Enabled   (when you plug into the board's native "USB" port)
//                      Disabled  (when you plug into the "COM"/"UART" port)
//   USB Mode         : Hardware CDC and JTAG
//   PSRAM            : OPI PSRAM
//   Flash Size       : 16MB

#include <Arduino.h>
#include <ESP_I2S.h>
#include "protocol.h"

// ----------------------------- configuration -------------------------------
#define FW_VERSION "1.0.0"

static const int PIN_I2S_BCLK = 4;
static const int PIN_I2S_WS = 5;
static const int PIN_I2S_SD = 6;
static const int PIN_BUZZER = 7;

// Set to 1 if your driver turns the buzzer ON with a LOW level (PNP stage).
#define BUZZER_ACTIVE_LOW 0

static const uint32_t SERIAL_BAUD = 921600;  // ignored on native USB CDC

// Defaults; all of these can be changed at run time with the CFG command.
static uint32_t cfg_rate = 16000;     // Hz
static uint16_t cfg_frame = 256;      // samples per AUDIO packet (16 ms at 16 kHz)
static uint8_t cfg_bps = 4;           // 4 = full 24-bit samples, 2 = int16 (for slow UART links)
static uint8_t cfg_gain = 0;          // left shift applied only when bps = 2
static uint32_t cfg_guard_ms = 300;   // audio flagged BUZZER for this long after a beep
static int cfg_slot_right = 0;        // INMP441 with L/R -> GND talks in the LEFT slot

static const uint16_t MAX_FRAME = 1000;

// ------------------------------- state -------------------------------------
I2SClass i2s;
static bool i2s_ok = false;
static bool streaming = false;
static uint16_t tx_seq = 0;
static uint32_t frame_index = 0;
static uint32_t frames_sent = 0, tx_drops = 0, read_errors = 0, short_reads = 0;
static bool dropped_pending = false;
static bool buzzer_passive = false;
static uint32_t buzzer_tone_hz = 2700;
static bool buzzer_pin_on = false;

static proto::BuzzerPlayer buzzer;
static proto::Exciter exciter;
static bool exciting = false;     // stimulus currently driving the pin
static long excite_freq = -1;     // last frequency written (-1 none, 0 DC)
static bool excite_ledc = false;  // pin attached to LEDC for this stimulus
static void excite_update(uint32_t now);
static void buzzer_setup();

static int32_t i2s_buf[MAX_FRAME];
static uint8_t payload_buf[proto::AUDIO_HEADER_LEN + MAX_FRAME * 4];
static uint8_t packet_buf[proto::HEADER_LEN + proto::AUDIO_HEADER_LEN + MAX_FRAME * 4 + proto::CRC_LEN];

static char line_buf[proto::MAX_LINE + 1];
static size_t line_len = 0;
static bool line_overflow = false;

// ------------------------------ packets ------------------------------------
// Sends one packet atomically: if the USB/UART TX buffer cannot take the
// whole packet it is dropped (and counted) instead of being half-written.
static bool send_packet(uint8_t type, const uint8_t *payload, size_t len, bool may_drop) {
  size_t n = proto::build_packet(type, tx_seq, payload, len, packet_buf, sizeof(packet_buf));
  if (!n) return false;
  if (may_drop && Serial.availableForWrite() < (int)n) {
    tx_drops++;
    dropped_pending = true;
    return false;
  }
  tx_seq++;
  Serial.write(packet_buf, n);
  return true;
}

static void send_text(uint8_t type, const char *text) {
  send_packet(type, (const uint8_t *)text, strlen(text), false);
}

static void send_fmt(uint8_t type, const char *fmt, ...) {
  char buf[400];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, sizeof(buf), fmt, ap);
  va_end(ap);
  send_text(type, buf);
}

// ------------------------------- I2S ---------------------------------------
static bool start_i2s() {
  i2s.end();
  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1 /*dout*/, PIN_I2S_SD /*din*/);
  i2s.setTimeout(100);
  int8_t mask = cfg_slot_right ? I2S_STD_SLOT_RIGHT : I2S_STD_SLOT_LEFT;
  i2s_ok = i2s.begin(I2S_MODE_STD, cfg_rate, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, mask);
  if (!i2s_ok) {
    send_fmt(proto::PKT_ERROR, "event=i2s_init_failed code=%d rate=%lu hint=check_wiring_SCK4_WS5_SD6",
             i2s.lastError(), (unsigned long)cfg_rate);
  }
  return i2s_ok;
}

// Reads n samples (24-bit values in int32). Returns samples actually read.
static size_t read_samples(int32_t *dst, size_t n) {
  size_t want = n * sizeof(int32_t);
  size_t got = i2s.readBytes((char *)dst, want);
  size_t count = got / sizeof(int32_t);
  for (size_t i = 0; i < count; i++) dst[i] = proto::i2s_slot_to_24bit(dst[i]);
  return count;
}

// ------------------------------ buzzer -------------------------------------
static void buzzer_write(bool on) {
  if (on == buzzer_pin_on) return;
  buzzer_pin_on = on;
  if (buzzer_passive) {
    ledcWriteTone(PIN_BUZZER, on ? buzzer_tone_hz : 0);
  } else {
    digitalWrite(PIN_BUZZER, (on ^ BUZZER_ACTIVE_LOW) ? HIGH : LOW);
  }
}

static void buzzer_setup() {
  if (buzzer_passive) {
    ledcAttach(PIN_BUZZER, buzzer_tone_hz, 10);
    ledcWriteTone(PIN_BUZZER, 0);
  } else {
    pinMode(PIN_BUZZER, OUTPUT);
    digitalWrite(PIN_BUZZER, BUZZER_ACTIVE_LOW ? HIGH : LOW);
  }
  buzzer_pin_on = false;
}

// ------------------------------ status -------------------------------------
static void send_status(uint8_t type) {
  send_fmt(type,
           "fw=%s i2s_ok=%d rate=%lu frame=%u bps=%u gain=%u guard_ms=%lu slot=%s streaming=%d "
           "frames_sent=%lu tx_drops=%lu read_errors=%lu short_reads=%lu buzzer_pin=%d "
           "buzzer_mode=%s tone_hz=%lu buzzing=%d uptime_ms=%lu",
           FW_VERSION, i2s_ok ? 1 : 0, (unsigned long)cfg_rate, cfg_frame, cfg_bps, cfg_gain,
           (unsigned long)cfg_guard_ms, cfg_slot_right ? "R" : "L", streaming ? 1 : 0,
           (unsigned long)frames_sent, (unsigned long)tx_drops, (unsigned long)read_errors,
           (unsigned long)short_reads, PIN_BUZZER, buzzer_passive ? "passive" : "active",
           (unsigned long)buzzer_tone_hz, buzzer.playing != proto::BUZZ_NONE ? 1 : 0,
           (unsigned long)millis());
}

// Records ~0.5 s and reports level statistics, so the Mac can tell a dead,
// mis-wired or saturated microphone from a working one.
static void mic_test() {
  if (!i2s_ok && !start_i2s()) {
    send_text(proto::PKT_MICTEST, "verdict=NO_I2S i2s_ok=0");
    return;
  }
  const size_t total = cfg_rate / 2;
  size_t done = 0, zeros = 0, clipped = 0, changes = 0;
  double sum = 0, sum_sq = 0;
  int32_t peak = 0, prev = 0;
  bool first = true;
  uint32_t t0 = millis();
  while (done < total && millis() - t0 < 2000) {
    size_t n = read_samples(i2s_buf, min((size_t)256, total - done));
    if (!n) { read_errors++; continue; }
    for (size_t i = 0; i < n; i++) {
      int32_t s = i2s_buf[i];
      sum += s;
      sum_sq += (double)s * s;
      int32_t a = s < 0 ? -s : s;
      if (a > peak) peak = a;
      if (s == 0) zeros++;
      if (a >= 8388000) clipped++;
      if (!first && s != prev) changes++;
      prev = s;
      first = false;
    }
    done += n;
  }
  if (!done) {
    send_text(proto::PKT_MICTEST, "verdict=NO_DATA samples=0 hint=check_SCK_WS_SD_wiring");
    return;
  }
  double mean = sum / done;
  double rms = sqrt(sum_sq / done - mean * mean) / 8388608.0;
  double peak_fs = peak / 8388608.0;
  const char *verdict = "OK";
  if (zeros == done) verdict = "SILENT";            // SD not connected, wrong slot or L/R floating
  else if (changes < done / 100) verdict = "STUCK"; // data line held at a constant value
  else if (clipped > done / 50) verdict = "CLIPPING";
  else if (rms < 1e-6) verdict = "VERY_QUIET";
  send_fmt(proto::PKT_MICTEST,
           "verdict=%s samples=%u rms=%.7f peak=%.6f dc=%.6f zeros=%u clipped=%u slot=%s rate=%lu",
           verdict, (unsigned)done, rms, peak_fs, mean / 8388608.0, (unsigned)zeros,
           (unsigned)clipped, cfg_slot_right ? "R" : "L", (unsigned long)cfg_rate);
}

// ----------------------------- commands ------------------------------------
static void handle_command(char *line) {
  proto::Command c = proto::parse_command(line);
  if (c.error) {
    send_fmt(proto::PKT_ERROR, "event=bad_command reason=\"%s\"", c.error);
    return;
  }
  uint32_t now = millis();
  switch (c.id) {
    case proto::CMD_PING:
      send_fmt(proto::PKT_ACK, "cmd=PING pong=1 fw=%s i2s_ok=%d", FW_VERSION, i2s_ok ? 1 : 0);
      break;
    case proto::CMD_STATUS:
      send_status(proto::PKT_STATUS);
      break;
    case proto::CMD_START:
      if (!i2s_ok && !start_i2s()) break;
      streaming = true;
      frame_index = 0;
      dropped_pending = false;
      send_text(proto::PKT_ACK, "cmd=START streaming=1");
      break;
    case proto::CMD_STOP:
      streaming = false;
      send_text(proto::PKT_ACK, "cmd=STOP streaming=0");
      break;
    case proto::CMD_MICTEST: {
      bool was = streaming;
      streaming = false;
      mic_test();
      streaming = was;
      break;
    }
    case proto::CMD_CFG: {
      bool restart = false;
      if (c.rate != -1 && (uint32_t)c.rate != cfg_rate) { cfg_rate = c.rate; restart = true; }
      if (c.slot != -1 && c.slot != cfg_slot_right) { cfg_slot_right = c.slot; restart = true; }
      if (c.frame != -1) cfg_frame = (uint16_t)c.frame;
      if (c.bps != -1) cfg_bps = (uint8_t)c.bps;
      if (c.gain != -1) cfg_gain = (uint8_t)c.gain;
      if (c.guard != -1) cfg_guard_ms = (uint32_t)c.guard;
      if (restart) start_i2s();
      frame_index = 0;
      send_status(proto::PKT_ACK);
      break;
    }
    case proto::CMD_BUZZ:
      if (exciting) {
        send_text(proto::PKT_ERROR, "event=busy reason=\"stimulus playing\"");
        break;
      }
      if (c.buzz == proto::BUZZ_OFF) {
        buzzer.stop(now);
        buzzer_write(false);
      } else {
        buzzer.start(c.buzz, now);
      }
      send_fmt(proto::PKT_ACK, "cmd=BUZZ pattern=%s", proto::buzz_name(c.buzz));
      break;
    case proto::CMD_PATTERN:
      buzzer.set(c.buzz, c.steps, c.n_steps);
      send_fmt(proto::PKT_ACK, "cmd=PATTERN pattern=%s steps=%d", proto::buzz_name(c.buzz), c.n_steps);
      break;
    case proto::CMD_EXCITE:
      if (c.excite_kind == proto::EXCITE_STOP) {
        exciter.duration = 0;
        excite_update(now);
        send_text(proto::PKT_ACK, "cmd=EXCITE kind=STOP");
        break;
      }
      if (exciting || buzzer.playing != proto::BUZZ_NONE) {
        send_text(proto::PKT_ERROR, "event=busy reason=\"buzzer or stimulus already playing\"");
        break;
      }
      buzzer_write(false);
      if (buzzer_passive) ledcDetach(PIN_BUZZER);  // exciter re-attaches as needed
      pinMode(PIN_BUZZER, OUTPUT);
      buzzer_pin_on = false;
      exciter.begin(c, now);
      exciting = true;
      excite_freq = -1;
      excite_ledc = false;
      excite_update(now);
      send_fmt(proto::PKT_ACK, "cmd=EXCITE kind=%d duration_ms=%lu frame=%lu", c.excite_kind,
               (unsigned long)exciter.duration, (unsigned long)frame_index);
      break;
    case proto::CMD_BUZZMODE:
      buzzer.stop(now);
      buzzer_write(false);
      if (buzzer_passive) ledcDetach(PIN_BUZZER);
      buzzer_passive = c.passive;
      if (c.tone_hz > 0) buzzer_tone_hz = c.tone_hz;
      buzzer_setup();
      send_fmt(proto::PKT_ACK, "cmd=BUZZMODE mode=%s tone_hz=%lu", buzzer_passive ? "passive" : "active",
               (unsigned long)buzzer_tone_hz);
      break;
    default:
      send_fmt(proto::PKT_ERROR, "event=unknown_command line=\"%s\"", line);
      break;
  }
}

static void poll_serial() {
  while (Serial.available()) {
    int ch = Serial.read();
    if (ch < 0) break;
    if (ch == '\n' || ch == '\r') {
      if (line_overflow) {
        send_text(proto::PKT_ERROR, "event=command_too_long");
      } else if (line_len) {
        line_buf[line_len] = 0;
        handle_command(line_buf);
      }
      line_len = 0;
      line_overflow = false;
    } else if (line_len < proto::MAX_LINE) {
      line_buf[line_len++] = (char)ch;
    } else {
      line_overflow = true;
    }
  }
}

// ------------------------------- audio -------------------------------------
static void stream_one_frame() {
  uint16_t n = cfg_frame;
  size_t got = read_samples(i2s_buf, n);
  uint8_t flags = 0;
  if (got != n) {
    if (got == 0) { read_errors++; return; }
    short_reads++;
    flags |= proto::FLAG_READ_ERR;
    n = (uint16_t)got;
  }
  uint32_t now = millis();
  if (buzzer.active_or_guard(now, cfg_guard_ms)) flags |= proto::FLAG_BUZZER;
  if (exciting && exciter.active(now)) flags |= proto::FLAG_EXCITE;
  if (dropped_pending) flags |= proto::FLAG_DROPPED;

  proto::build_audio_header(payload_buf, frame_index, cfg_rate, n, cfg_bps, flags);
  uint8_t *p = payload_buf + proto::AUDIO_HEADER_LEN;
  if (cfg_bps == 4) {
    for (uint16_t i = 0; i < n; i++) proto::put_u32(p + 4 * i, (uint32_t)i2s_buf[i]);
  } else {
    for (uint16_t i = 0; i < n; i++) proto::put_u16(p + 2 * i, (uint16_t)proto::s24_to_s16(i2s_buf[i], cfg_gain));
  }
  frame_index++;
  if (send_packet(proto::PKT_AUDIO, payload_buf, proto::AUDIO_HEADER_LEN + (size_t)n * cfg_bps, true)) {
    frames_sent++;
    dropped_pending = false;
  }
}

// ------------------------------- main --------------------------------------
void setup() {
  Serial.setRxBufferSize(1024);
  Serial.setTxBufferSize(16384);
  Serial.begin(SERIAL_BAUD);
  buzzer.init_defaults();
  buzzer_setup();
  delay(300);
  start_i2s();
  // Announce ourselves (inside a packet, never as plain text).
  send_fmt(proto::PKT_HELLO, "device=bottle-seal-mic fw=%s i2s_ok=%d rate=%lu", FW_VERSION, i2s_ok ? 1 : 0,
           (unsigned long)cfg_rate);
}

// Drives the chamber stimulus. While it plays, the pin belongs to the exciter.
static void excite_update(uint32_t now) {
  if (!exciting) return;
  if (!exciter.active(now)) {
    // stimulus finished: release the pin and restore the buzzer mode
    if (excite_ledc) { ledcWriteTone(PIN_BUZZER, 0); ledcDetach(PIN_BUZZER); }
    exciting = false;
    excite_ledc = false;
    excite_freq = -1;
    exciter.stop();
    buzzer_setup();
    return;
  }
  long f = exciter.freq(now);
  if (f == 0 && buzzer_passive) f = buzzer_tone_hz;  // passive part needs a tone for TONE
  if (f == excite_freq) return;
  if (f == 0) {
    digitalWrite(PIN_BUZZER, BUZZER_ACTIVE_LOW ? LOW : HIGH);
  } else {
    if (!excite_ledc) { ledcAttach(PIN_BUZZER, f, 10); excite_ledc = true; }
    ledcWriteTone(PIN_BUZZER, f);
  }
  excite_freq = f;
}

void loop() {
  poll_serial();
  uint32_t now = millis();
  excite_update(now);
  if (!exciting) buzzer_write(buzzer.update(now));
  if (streaming && i2s_ok) {
    stream_one_frame();  // blocks for one frame time (16 ms at 16 kHz / 256)
  } else {
    delay(2);
  }
}
