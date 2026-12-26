// Host-side test of firmware/esp32_microphone/protocol.h (no ESP32 needed).
//
//   c++ -std=c++17 -I../../firmware/esp32_microphone host_test.cpp -o host_test
//   ./host_test out.bin
//
// Runs C++ assertions (prints "FAIL ..." and exits 1 on error), then writes
// a packet stream to out.bin exactly as the firmware would, which the Python
// test decodes with audio/protocol.py.
#include <stdio.h>
#include <string.h>
#include "protocol.h"

static int failures = 0;
#define CHECK(cond)                                                     \
  do {                                                                  \
    if (!(cond)) {                                                      \
      printf("FAIL line %d: %s\n", __LINE__, #cond);                    \
      failures++;                                                       \
    }                                                                   \
  } while (0)

static proto::Command parse(const char *s) {
  static char buf[256];
  strncpy(buf, s, sizeof(buf) - 1);
  buf[sizeof(buf) - 1] = 0;
  return proto::parse_command(buf);
}

int main(int argc, char **argv) {
  using namespace proto;
  // CRC check value
  CHECK(crc16((const uint8_t *)"123456789", 9) == 0x29B1);

  // sample conversion
  CHECK(i2s_slot_to_24bit((int32_t)0x7FFFFF00) == 0x7FFFFF);
  CHECK(i2s_slot_to_24bit((int32_t)0x80000000) == -8388608);
  CHECK(i2s_slot_to_24bit((int32_t)0xFFFFFF00) == -1);
  CHECK(s24_to_s16(0x7FFFFF, 0) == 32767);
  CHECK(s24_to_s16(-8388608, 0) == -32768);
  CHECK(s24_to_s16(256, 0) == 1);
  CHECK(s24_to_s16(256, 4) == 16);
  CHECK(s24_to_s16(0x400000, 4) == 32767);  // saturates, no wrap

  // command parsing
  Command c = parse("BUZZ_SEALED\r\n");
  CHECK(c.id == CMD_BUZZ && c.buzz == BUZZ_SEALED && !c.error);
  c = parse("buzz_loose");
  CHECK(c.id == CMD_BUZZ && c.buzz == BUZZ_LOOSE);
  c = parse("BUZZ_UNSEALED");
  CHECK(c.buzz == BUZZ_UNSEALED);
  c = parse("BUZZ_UNKNOWN");
  CHECK(c.buzz == BUZZ_UNKNOWN);
  c = parse("BUZZ_OFF");
  CHECK(c.buzz == BUZZ_OFF);
  c = parse("BUZZ_PARTY");
  CHECK(c.id == CMD_BUZZ && c.error);
  c = parse("CFG RATE=16000 FRAME=256 BPS=4 GAIN=0 GUARD=300 SLOT=L");
  CHECK(c.id == CMD_CFG && !c.error && c.rate == 16000 && c.frame == 256 && c.bps == 4 && c.guard == 300 && c.slot == 0);
  c = parse("CFG RATE=96000");
  CHECK(c.error);
  c = parse("CFG BPS=3");
  CHECK(c.error);
  c = parse("PATTERN LOOSE 50,100,50");
  CHECK(c.id == CMD_PATTERN && !c.error && c.buzz == BUZZ_LOOSE && c.n_steps == 3 && c.steps[1] == 100);
  c = parse("PATTERN LOOSE 0,100");
  CHECK(c.error);
  c = parse("BUZZMODE PASSIVE 2000");
  CHECK(c.id == CMD_BUZZMODE && c.passive == 1 && c.tone_hz == 2000 && !c.error);
  c = parse("PING");
  CHECK(c.id == CMD_PING);
  c = parse("HELLO WORLD");
  CHECK(c.id == CMD_UNKNOWN);
  c = parse("");
  CHECK(c.id == CMD_UNKNOWN);

  // chamber stimulus
  c = parse("EXCITE TONE 800");
  CHECK(c.id == CMD_EXCITE && c.excite_kind == EXCITE_TONE && c.excite_ms == 800 && !c.error);
  c = parse("EXCITE TONE 9000");
  CHECK(c.error);
  c = parse("EXCITE SWEEP 1000 8000 1000");
  CHECK(c.excite_kind == EXCITE_SWEEP && c.f0 == 1000 && c.f1 == 8000 && !c.error);
  c = parse("EXCITE STEPS 200 2000,3000,4000");
  CHECK(c.excite_kind == EXCITE_STEPS && c.n_steps == 3 && c.steps[2] == 4000 && !c.error);
  c = parse("EXCITE STOP");
  CHECK(c.excite_kind == EXCITE_STOP && !c.error);
  {
    Exciter ex;
    Command sw = parse("EXCITE SWEEP 1000 8000 1000");
    ex.begin(sw, 100);
    CHECK(ex.active(100) && ex.active(1099) && !ex.active(1100));
    long fa = ex.freq(100), fm = ex.freq(600), fb = ex.freq(1099);
    CHECK(fa >= 990 && fa <= 1010);
    CHECK(fm >= 2780 && fm <= 2880);   // geometric middle of 1k..8k is 2828 Hz
    CHECK(fb >= 7900 && fb <= 8000);
    Command st = parse("EXCITE STEPS 200 2000,3000,4000");
    ex.begin(st, 0);
    CHECK(ex.freq(0) == 2000 && ex.freq(250) == 3000 && ex.freq(599) == 4000 && !ex.active(600));
    Command tn = parse("EXCITE TONE 500");
    ex.begin(tn, 0);
    CHECK(ex.freq(10) == 0 && ex.active(499) && !ex.active(500));
  }

  // buzzer player: LOOSE = 4 steady slow beeps (on 450, off 400, ...)
  BuzzerPlayer bz;
  bz.init_defaults();
  bz.start(BUZZ_LOOSE, 1000);
  CHECK(bz.update(1000) == true);
  CHECK(bz.update(1449) == true);
  CHECK(bz.update(1451) == false);   // first off gap
  CHECK(bz.active_or_guard(1451, 300));
  CHECK(bz.update(1851) == true);    // second beep
  CHECK(bz.update(2701) == true);    // third beep
  CHECK(bz.update(3551) == true);    // fourth beep
  CHECK(bz.update(4001) == false);   // finished
  CHECK(bz.playing == BUZZ_NONE);
  CHECK(bz.active_or_guard(4100, 300));   // inside guard
  CHECK(!bz.active_or_guard(4350, 300));  // guard over
  uint16_t custom[] = {10, 10, 10, 10, 10};
  bz.set(BUZZ_UNKNOWN, custom, 5);
  CHECK(bz.patterns[BUZZ_UNKNOWN].n == 5);

  // packet stream for the Python side
  if (argc > 1) {
    FILE *f = fopen(argv[1], "wb");
    if (!f) { printf("FAIL cannot open %s\n", argv[1]); return 1; }
    static uint8_t pkt[8192], payload[4096];
    uint16_t seq = 0;
    const char *hello = "device=bottle-seal-mic fw=1.0.0 i2s_ok=1 rate=16000";
    size_t n = build_packet(PKT_HELLO, seq++, (const uint8_t *)hello, strlen(hello), pkt, sizeof(pkt));
    fwrite(pkt, 1, n, f);
    fwrite("boot noise\r\n", 1, 12, f);  // garbage the parser must skip
    // audio frame 0: int32 24-bit ramp, flags 0
    int32_t slots[8] = {(int32_t)0x7FFFFF00, (int32_t)0x80000000, 0x00000100, (int32_t)0xFFFFFF00, 0, 0x00400000, -0x00400000, 0x12345600};
    build_audio_header(payload, 0, 16000, 8, 4, 0);
    for (int i = 0; i < 8; i++) put_u32(payload + 12 + 4 * i, (uint32_t)i2s_slot_to_24bit(slots[i]));
    n = build_packet(PKT_AUDIO, seq++, payload, 12 + 32, pkt, sizeof(pkt));
    fwrite(pkt, 1, n, f);
    // audio frame 1: int16 with buzzer flag
    build_audio_header(payload, 1, 16000, 4, 2, FLAG_BUZZER);
    int16_t s16[4] = {32767, -32768, 1, -1};
    for (int i = 0; i < 4; i++) put_u16(payload + 12 + 2 * i, (uint16_t)s16[i]);
    n = build_packet(PKT_AUDIO, seq++, payload, 12 + 8, pkt, sizeof(pkt));
    pkt[n - 1] ^= 0xFF;  // corrupt the CRC of this one: parser must drop it
    fwrite(pkt, 1, n, f);
    n = build_packet(PKT_AUDIO, seq++, payload, 12 + 8, pkt, sizeof(pkt));  // and send it again intact
    fwrite(pkt, 1, n, f);
    const char *ack = "cmd=BUZZ pattern=SEALED";
    n = build_packet(PKT_ACK, seq++, (const uint8_t *)ack, strlen(ack), pkt, sizeof(pkt));
    fwrite(pkt, 1, n, f);
    fclose(f);
  }
  if (failures) { printf("%d C++ check(s) failed\n", failures); return 1; }
  printf("ALL C++ CHECKS PASSED\n");
  return 0;
}
