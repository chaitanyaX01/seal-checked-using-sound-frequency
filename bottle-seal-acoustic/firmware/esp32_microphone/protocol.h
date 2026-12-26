// protocol.h - framed serial protocol shared by the ESP32-S3 firmware.
//
// This file is plain C++ with no Arduino dependency, so the same code is
// compiled into the firmware AND into a host-side test (tests/firmware_host)
// whose output is decoded by the Python receiver. That keeps the C++ and
// Python sides of the protocol provably in step.
//
// ---------------------------------------------------------------------------
// Device -> Mac: every byte is inside a packet. No raw text is ever printed.
//
//   offset  size  field
//   0       1     SYNC0 = 0xA5
//   1       1     SYNC1 = 0x5A
//   2       1     type          (PacketType below)
//   3       2     seq           (uint16 LE, increments per packet, wraps)
//   5       2     payload_len   (uint16 LE, <= MAX_PAYLOAD)
//   7       N     payload
//   7+N     2     crc16         (uint16 LE, CRC-16/CCITT-FALSE over bytes 2 .. 6+N)
//
// AUDIO payload:
//   0  4  frame_index      uint32 LE (counts frames since START)
//   4  4  sample_rate      uint32 LE (Hz)
//   8  2  n_samples        uint16 LE
//   10 1  bytes_per_sample 2 = int16, 4 = int32 holding a signed 24-bit value
//   11 1  flags            bit0 BUZZER (buzzer on or in its guard time)
//                          bit1 READ_ERR (I2S returned an error / short read)
//                          bit2 DROPPED (earlier frames were dropped: USB busy)
//   12 .. samples, little endian
//
// STATUS / ACK / ERROR / LOG / HELLO / MICTEST payloads are ASCII text,
// usually "key=value key=value ...".
//
// Mac -> device: ASCII command lines ending in '\n' (see parse_command).
// Commands travel in the opposite direction from audio, so they can never
// corrupt the audio stream.
// ---------------------------------------------------------------------------
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>
#include <ctype.h>

namespace proto {

static const uint8_t SYNC0 = 0xA5;
static const uint8_t SYNC1 = 0x5A;
static const size_t HEADER_LEN = 7;
static const size_t CRC_LEN = 2;
static const size_t MAX_PAYLOAD = 4096;
static const size_t AUDIO_HEADER_LEN = 12;

enum PacketType : uint8_t {
  PKT_AUDIO = 0x01,
  PKT_STATUS = 0x02,
  PKT_ACK = 0x03,
  PKT_ERROR = 0x04,
  PKT_LOG = 0x05,
  PKT_HELLO = 0x06,
  PKT_MICTEST = 0x07,
};

enum AudioFlags : uint8_t {
  FLAG_BUZZER = 0x01,
  FLAG_READ_ERR = 0x02,
  FLAG_DROPPED = 0x04,
  FLAG_EXCITE = 0x08,   // the chamber stimulus is playing during this frame
};

// CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no xorout.
// Check value for "123456789" is 0x29B1.
inline uint16_t crc16(const uint8_t *data, size_t len, uint16_t crc = 0xFFFF) {
  for (size_t i = 0; i < len; i++) {
    crc ^= (uint16_t)data[i] << 8;
    for (int b = 0; b < 8; b++) {
      crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    }
  }
  return crc;
}

inline void put_u16(uint8_t *p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
inline void put_u32(uint8_t *p, uint32_t v) {
  p[0] = v & 0xFF; p[1] = (v >> 8) & 0xFF; p[2] = (v >> 16) & 0xFF; p[3] = (v >> 24) & 0xFF;
}

// Writes a complete packet into out (capacity out_cap). Returns the number of
// bytes written, or 0 if it does not fit / payload too large.
inline size_t build_packet(uint8_t type, uint16_t seq, const uint8_t *payload, size_t len,
                           uint8_t *out, size_t out_cap) {
  if (len > MAX_PAYLOAD) return 0;
  size_t total = HEADER_LEN + len + CRC_LEN;
  if (total > out_cap) return 0;
  out[0] = SYNC0;
  out[1] = SYNC1;
  out[2] = type;
  put_u16(out + 3, seq);
  put_u16(out + 5, (uint16_t)len);
  if (len) memcpy(out + HEADER_LEN, payload, len);
  uint16_t crc = crc16(out + 2, 5 + len);
  put_u16(out + HEADER_LEN + len, crc);
  return total;
}

// Fills the 12-byte audio header at the start of payload.
inline void build_audio_header(uint8_t *payload, uint32_t frame_index, uint32_t sample_rate,
                               uint16_t n_samples, uint8_t bytes_per_sample, uint8_t flags) {
  put_u32(payload + 0, frame_index);
  put_u32(payload + 4, sample_rate);
  put_u16(payload + 8, n_samples);
  payload[10] = bytes_per_sample;
  payload[11] = flags;
}

// The INMP441 sends 24-bit two's-complement data left-aligned in a 32-bit
// I2S slot (the low 8 bits are zero). Arithmetic shift right by 8 gives the
// signed 24-bit sample.
inline int32_t i2s_slot_to_24bit(int32_t slot) { return slot >> 8; }

// Converts a 24-bit sample to int16 with a digital gain given as a left
// shift (0 = take the top 16 of 24 bits; each +1 doubles the level), with
// saturation instead of wrap-around.
inline int16_t s24_to_s16(int32_t s24, uint8_t gain_shift) {
  int64_t v = ((int64_t)s24 * ((int64_t)1 << gain_shift)) >> 8;  // top 16 of 24 bits, with gain
  if (v > 32767) v = 32767;
  if (v < -32768) v = -32768;
  return (int16_t)v;
}

// ---------------------------------------------------------------------------
// Commands (Mac -> device)
// ---------------------------------------------------------------------------
enum CommandId {
  CMD_UNKNOWN = 0,
  CMD_PING,
  CMD_STATUS,
  CMD_START,
  CMD_STOP,
  CMD_MICTEST,
  CMD_CFG,        // CFG RATE=16000 FRAME=256 BPS=4 GAIN=0 GUARD=300 SLOT=L
  CMD_BUZZ,       // BUZZ_SEALED | BUZZ_LOOSE | BUZZ_UNSEALED | BUZZ_UNKNOWN | BUZZ_TEST | BUZZ_OFF
  CMD_PATTERN,    // PATTERN SEALED 80,120,80   (on,off,on,... in ms)
  CMD_BUZZMODE,   // BUZZMODE ACTIVE  |  BUZZMODE PASSIVE 2700
  CMD_EXCITE,     // EXCITE TONE <ms> | EXCITE SWEEP <f0> <f1> <ms> | EXCITE STEPS <ms_each> <f1,f2,...> | EXCITE STOP
};

enum BuzzId {
  BUZZ_NONE = -1,
  BUZZ_SEALED = 0,
  BUZZ_LOOSE = 1,
  BUZZ_UNSEALED = 2,
  BUZZ_UNKNOWN = 3,
  BUZZ_TEST = 4,
  BUZZ_COUNT = 5,
  BUZZ_OFF = 99,
};

static const int MAX_PATTERN_STEPS = 16;

enum ExciteKind { EXCITE_NONE = 0, EXCITE_TONE, EXCITE_SWEEP, EXCITE_STEPS, EXCITE_STOP };
static const size_t MAX_LINE = 160;

struct Command {
  CommandId id;
  int buzz;                 // BuzzId for CMD_BUZZ / CMD_PATTERN
  // CMD_CFG fields: -1 means "not given"
  long rate, frame, bps, gain, guard;
  int slot;                 // 0 = left, 1 = right, -1 not given
  // CMD_PATTERN
  uint16_t steps[MAX_PATTERN_STEPS];
  int n_steps;
  // CMD_BUZZMODE
  int passive;              // 0 active, 1 passive
  long tone_hz;
  // CMD_EXCITE
  int excite_kind;          // EXCITE_TONE / EXCITE_SWEEP / EXCITE_STEPS / EXCITE_STOP
  long excite_ms;           // total (TONE, SWEEP) or per step (STEPS)
  long f0, f1;              // SWEEP start/end Hz
  const char *error;        // non-null when the line was understood but invalid
};

inline int buzz_from_name(const char *name) {
  if (!strcmp(name, "SEALED")) return BUZZ_SEALED;
  if (!strcmp(name, "LOOSE")) return BUZZ_LOOSE;
  if (!strcmp(name, "UNSEALED")) return BUZZ_UNSEALED;
  if (!strcmp(name, "UNKNOWN")) return BUZZ_UNKNOWN;
  if (!strcmp(name, "TEST")) return BUZZ_TEST;
  if (!strcmp(name, "OFF")) return BUZZ_OFF;
  return BUZZ_NONE;
}

inline const char *buzz_name(int id) {
  switch (id) {
    case BUZZ_SEALED: return "SEALED";
    case BUZZ_LOOSE: return "LOOSE";
    case BUZZ_UNSEALED: return "UNSEALED";
    case BUZZ_UNKNOWN: return "UNKNOWN";
    case BUZZ_TEST: return "TEST";
    case BUZZ_OFF: return "OFF";
    default: return "?";
  }
}

// Parses a "KEY=VALUE" token into key/value (both upper-cased in place).
inline bool split_kv(char *tok, char **key, char **val) {
  char *eq = strchr(tok, '=');
  if (!eq) return false;
  *eq = 0;
  *key = tok;
  *val = eq + 1;
  return true;
}

// Parses one command line. `line` is modified (upper-cased, tokenised).
inline Command parse_command(char *line) {
  Command c;
  memset(&c, 0, sizeof(c));
  c.id = CMD_UNKNOWN;
  c.buzz = BUZZ_NONE;
  c.rate = c.frame = c.bps = c.gain = c.guard = -1;
  c.slot = -1;
  c.tone_hz = -1;
  c.error = 0;

  // trim and upper-case
  size_t n = strlen(line);
  while (n && (line[n - 1] == '\r' || line[n - 1] == '\n' || line[n - 1] == ' ')) line[--n] = 0;
  for (size_t i = 0; i < n; i++) line[i] = (char)toupper((unsigned char)line[i]);
  char *p = line;
  while (*p == ' ') p++;
  if (!*p) return c;

  char *save = 0;
  char *word = strtok_r(p, " ", &save);
  if (!word) return c;

  if (!strcmp(word, "PING")) { c.id = CMD_PING; return c; }
  if (!strcmp(word, "STATUS")) { c.id = CMD_STATUS; return c; }
  if (!strcmp(word, "START")) { c.id = CMD_START; return c; }
  if (!strcmp(word, "STOP")) { c.id = CMD_STOP; return c; }
  if (!strcmp(word, "MICTEST")) { c.id = CMD_MICTEST; return c; }

  if (!strncmp(word, "BUZZ_", 5)) {
    c.id = CMD_BUZZ;
    c.buzz = buzz_from_name(word + 5);
    if (c.buzz == BUZZ_NONE) c.error = "unknown buzz pattern";
    return c;
  }

  if (!strcmp(word, "CFG")) {
    c.id = CMD_CFG;
    char *tok;
    while ((tok = strtok_r(0, " ", &save))) {
      char *k, *v;
      if (!split_kv(tok, &k, &v)) { c.error = "CFG expects KEY=VALUE"; return c; }
      if (!strcmp(k, "RATE")) c.rate = atol(v);
      else if (!strcmp(k, "FRAME")) c.frame = atol(v);
      else if (!strcmp(k, "BPS")) c.bps = atol(v);
      else if (!strcmp(k, "GAIN")) c.gain = atol(v);
      else if (!strcmp(k, "GUARD")) c.guard = atol(v);
      else if (!strcmp(k, "SLOT")) {
        if (!strcmp(v, "L") || !strcmp(v, "LEFT")) c.slot = 0;
        else if (!strcmp(v, "R") || !strcmp(v, "RIGHT")) c.slot = 1;
        else { c.error = "SLOT must be L or R"; return c; }
      } else { c.error = "unknown CFG key"; return c; }
    }
    if (c.rate != -1 && (c.rate < 8000 || c.rate > 48000)) c.error = "RATE must be 8000..48000";
    else if (c.frame != -1 && (c.frame < 32 || c.frame > 1000)) c.error = "FRAME must be 32..1000 samples";
    else if (c.bps != -1 && c.bps != 2 && c.bps != 4) c.error = "BPS must be 2 or 4";
    else if (c.gain != -1 && (c.gain < 0 || c.gain > 12)) c.error = "GAIN must be 0..12";
    else if (c.guard != -1 && (c.guard < 0 || c.guard > 5000)) c.error = "GUARD must be 0..5000 ms";
    return c;
  }

  if (!strcmp(word, "PATTERN")) {
    c.id = CMD_PATTERN;
    char *name = strtok_r(0, " ", &save);
    char *list = strtok_r(0, " ", &save);
    if (!name || !list) { c.error = "PATTERN <NAME> <on,off,on...>"; return c; }
    c.buzz = buzz_from_name(name);
    if (c.buzz < 0 || c.buzz >= BUZZ_COUNT) { c.error = "unknown pattern name"; return c; }
    char *s2 = 0;
    char *num = strtok_r(list, ",", &s2);
    while (num) {
      if (c.n_steps >= MAX_PATTERN_STEPS) { c.error = "too many steps (max 16)"; return c; }
      long ms = atol(num);
      if (ms < 1 || ms > 5000) { c.error = "each step must be 1..5000 ms"; return c; }
      c.steps[c.n_steps++] = (uint16_t)ms;
      num = strtok_r(0, ",", &s2);
    }
    if (c.n_steps == 0) c.error = "empty pattern";
    return c;
  }

  if (!strcmp(word, "EXCITE")) {
    c.id = CMD_EXCITE;
    char *kind = strtok_r(0, " ", &save);
    if (!kind) { c.error = "EXCITE TONE|SWEEP|STEPS|STOP ..."; return c; }
    if (!strcmp(kind, "STOP")) { c.excite_kind = EXCITE_STOP; return c; }
    if (!strcmp(kind, "TONE")) {
      c.excite_kind = EXCITE_TONE;
      char *ms = strtok_r(0, " ", &save);
      c.excite_ms = ms ? atol(ms) : 0;
    } else if (!strcmp(kind, "SWEEP")) {
      c.excite_kind = EXCITE_SWEEP;
      char *a = strtok_r(0, " ", &save), *b = strtok_r(0, " ", &save), *ms = strtok_r(0, " ", &save);
      if (!a || !b || !ms) { c.error = "EXCITE SWEEP <f0> <f1> <ms>"; return c; }
      c.f0 = atol(a); c.f1 = atol(b); c.excite_ms = atol(ms);
      if (c.f0 < 100 || c.f0 > 10000 || c.f1 < 100 || c.f1 > 10000) { c.error = "sweep Hz must be 100..10000"; return c; }
    } else if (!strcmp(kind, "STEPS")) {
      c.excite_kind = EXCITE_STEPS;
      char *ms = strtok_r(0, " ", &save), *list = strtok_r(0, " ", &save);
      if (!ms || !list) { c.error = "EXCITE STEPS <ms_each> <f1,f2,...>"; return c; }
      c.excite_ms = atol(ms);
      char *s2 = 0;
      for (char *num = strtok_r(list, ",", &s2); num; num = strtok_r(0, ",", &s2)) {
        if (c.n_steps >= MAX_PATTERN_STEPS) { c.error = "max 16 frequencies"; return c; }
        long hz = atol(num);
        if (hz < 100 || hz > 10000) { c.error = "step Hz must be 100..10000"; return c; }
        c.steps[c.n_steps++] = (uint16_t)hz;
      }
      if (!c.n_steps) { c.error = "no frequencies"; return c; }
    } else { c.error = "EXCITE TONE|SWEEP|STEPS|STOP ..."; return c; }
    long total = c.excite_kind == EXCITE_STEPS ? c.excite_ms * c.n_steps : c.excite_ms;
    if (c.excite_ms < 10 || total > 5000) c.error = "stimulus must be 10..5000 ms in total";
    return c;
  }

  if (!strcmp(word, "BUZZMODE")) {
    c.id = CMD_BUZZMODE;
    char *mode = strtok_r(0, " ", &save);
    if (!mode) { c.error = "BUZZMODE ACTIVE | PASSIVE <hz>"; return c; }
    if (!strcmp(mode, "ACTIVE")) c.passive = 0;
    else if (!strcmp(mode, "PASSIVE")) {
      c.passive = 1;
      char *hz = strtok_r(0, " ", &save);
      c.tone_hz = hz ? atol(hz) : 2700;
      if (c.tone_hz < 100 || c.tone_hz > 10000) c.error = "tone must be 100..10000 Hz";
    } else c.error = "BUZZMODE ACTIVE | PASSIVE <hz>";
    return c;
  }

  return c;  // CMD_UNKNOWN
}

// ---------------------------------------------------------------------------
// Buzzer pattern player (time-driven, non-blocking, no Arduino calls).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Chamber stimulus player (time-driven). freq_hz == 0 means "plain DC on"
// (an active buzzer makes its own tone); > 0 means drive a PWM tone.
// ---------------------------------------------------------------------------
struct Exciter {
  int kind;
  uint32_t start, duration, step_ms;
  long f0, f1;
  uint16_t freqs[MAX_PATTERN_STEPS];
  int n;

  void begin(const Command &c, uint32_t now) {
    kind = c.excite_kind;
    start = now;
    f0 = c.f0; f1 = c.f1;
    n = c.n_steps;
    for (int i = 0; i < n; i++) freqs[i] = c.steps[i];
    step_ms = (uint32_t)c.excite_ms;
    duration = kind == EXCITE_STEPS ? step_ms * n : (uint32_t)c.excite_ms;
  }
  void stop() { kind = EXCITE_NONE; }
  bool active(uint32_t now) const { return kind != EXCITE_NONE && (uint32_t)(now - start) < duration; }

  // Frequency to play now (0 = DC on). Only meaningful while active().
  long freq(uint32_t now) const {
    uint32_t t = now - start;
    if (kind == EXCITE_SWEEP) {
      double x = duration ? (double)t / duration : 0;
      // exponential (log-frequency) sweep without libm: piecewise via repeated ratio
      double r = (double)f1 / (double)f0, v = (double)f0;
      // v = f0 * r^x  ->  use exp/log approximation through powf-free loop
      double acc = 1.0, base = r;
      double frac = x;
      // binary expansion of x (12 bits is ample for Hz resolution)
      for (int i = 0; i < 12; i++) {
        base = __builtin_sqrt(base);
        frac *= 2;
        if (frac >= 1) { acc *= base; frac -= 1; }
      }
      return (long)(v * acc);
    }
    if (kind == EXCITE_STEPS) {
      uint32_t i = step_ms ? t / step_ms : 0;
      if (i >= (uint32_t)n) i = n - 1;
      return freqs[i];
    }
    return 0;  // TONE
  }
};

struct Pattern {
  uint16_t steps[MAX_PATTERN_STEPS];
  int n;
};

struct BuzzerPlayer {
  Pattern patterns[BUZZ_COUNT];
  int playing;          // BuzzId or BUZZ_NONE
  int step;
  uint32_t step_started;
  uint32_t last_off;    // time the buzzer last turned fully off
  bool on;

  void init_defaults() {
    // on,off,on,... (ms). Configurable at run time with the PATTERN command.
    const uint16_t sealed[] = {450, 400, 450, 400, 450, 400, 450};
    const uint16_t loose[] = {450, 400, 450, 400, 450, 400, 450};
    const uint16_t unsealed[] = {450, 400, 450, 400, 450, 400, 450};
    const uint16_t unknown[] = {600};
    const uint16_t test[] = {200};
    set(BUZZ_SEALED, sealed, 7);
    set(BUZZ_LOOSE, loose, 7);
    set(BUZZ_UNSEALED, unsealed, 7);
    set(BUZZ_UNKNOWN, unknown, 1);
    set(BUZZ_TEST, test, 1);
    playing = BUZZ_NONE;
    step = 0;
    step_started = 0;
    last_off = 0;
    on = false;
  }

  void set(int id, const uint16_t *steps, int n) {
    if (id < 0 || id >= BUZZ_COUNT) return;
    if (n > MAX_PATTERN_STEPS) n = MAX_PATTERN_STEPS;
    for (int i = 0; i < n; i++) patterns[id].steps[i] = steps[i];
    patterns[id].n = n;
  }

  void start(int id, uint32_t now) {
    if (id < 0 || id >= BUZZ_COUNT || patterns[id].n == 0) return;
    playing = id;
    step = 0;
    step_started = now;
    on = true;
  }

  void stop(uint32_t now) {
    if (playing != BUZZ_NONE || on) last_off = now;
    playing = BUZZ_NONE;
    on = false;
  }

  // Advances the pattern. Returns whether the buzzer should be on now.
  bool update(uint32_t now) {
    if (playing == BUZZ_NONE) return false;
    const Pattern &p = patterns[playing];
    while ((uint32_t)(now - step_started) >= p.steps[step]) {
      step_started += p.steps[step];
      step++;
      if (step >= p.n) { stop(now); return false; }
      on = (step % 2) == 0;
      if (!on) last_off = now;
    }
    return on;
  }

  // True while sounding, and for guard_ms after it stops, so audio captured
  // in that time can be flagged and ignored by the classifier.
  bool active_or_guard(uint32_t now, uint32_t guard_ms) const {
    if (playing != BUZZ_NONE) return true;
    return (uint32_t)(now - last_off) < guard_ms && last_off != 0;
  }
};

}  // namespace proto
