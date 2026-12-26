import struct

import numpy as np
import pytest

from audio import protocol as P


def test_crc_check_value():
    assert P.crc16(b"123456789") == 0x29B1


def test_packet_roundtrip_and_split_reads():
    pkts = [P.build_packet(P.PKT_ACK, i, f"cmd=PING n={i}".encode()) for i in range(5)]
    stream = b"".join(pkts)
    parser = P.PacketParser()
    out = []
    for i in range(0, len(stream), 3):  # feed in tiny pieces
        out += parser.feed(stream[i:i + 3])
    assert [p.seq for p in out] == list(range(5))
    assert out[2].fields() == {"cmd": "PING", "n": "2"}
    assert parser.stats.crc_errors == 0 and parser.stats.seq_gaps == 0


def test_parser_skips_garbage_and_corrupt_packets():
    good = P.build_packet(P.PKT_LOG, 1, b"hello")
    bad = bytearray(P.build_packet(P.PKT_LOG, 2, b"world"))
    bad[-1] ^= 0xFF
    stream = b"ESP-ROM:esp32s3 boot text\r\n\xa5" + good + bytes(bad) + P.build_packet(P.PKT_LOG, 3, b"again")
    parser = P.PacketParser()
    out = parser.feed(stream)
    assert [p.text() for p in out] == ["hello", "again"]
    assert parser.stats.crc_errors >= 1
    assert parser.stats.seq_gaps == 1  # seq 2 was lost


def test_false_sync_with_huge_length_is_rejected():
    stream = b"\xa5\x5a\x01\x00\x00\xff\xff" + P.build_packet(P.PKT_ACK, 0, b"ok")
    out = P.PacketParser().feed(stream)
    assert len(out) == 1 and out[0].text() == "ok"


def test_audio_decode_int32_24bit():
    vals = np.array([8388607, -8388608, 0, 4194304], dtype=np.int32)
    pay = P.build_audio_payload(7, 16000, vals, 4, P.FLAG_BUZZER)
    f = P.decode_audio(P.Packet(P.PKT_AUDIO, 0, pay))
    assert f.frame_index == 7 and f.sample_rate == 16000 and f.bytes_per_sample == 4
    assert f.buzzer and not f.read_error
    np.testing.assert_allclose(f.samples, [8388607 / 8388608, -1.0, 0.0, 0.5], atol=1e-7)
    assert f.samples.dtype == np.float32


def test_audio_decode_int16():
    vals = np.array([32767, -32768, 16384], dtype=np.int16)
    f = P.decode_audio(P.Packet(P.PKT_AUDIO, 0, P.build_audio_payload(0, 8000, vals, 2)))
    np.testing.assert_allclose(f.samples, [32767 / 32768, -1.0, 0.5])


def test_audio_length_mismatch_raises():
    pay = struct.pack("<IIHBB", 0, 16000, 10, 4, 0) + b"\x00" * 8
    with pytest.raises(ValueError):
        P.decode_audio(P.Packet(P.PKT_AUDIO, 0, pay))


def test_i2s_slot_conversion():
    slots = np.array([0x7FFFFF00, -0x80000000, 0x00000100, -0x100], dtype=np.int64).astype(np.int32)
    np.testing.assert_array_equal(P.i2s_slot_to_24bit(slots), [8388607, -8388608, 1, -1])


def test_parse_kv_quotes():
    assert P.parse_kv('event=bad_command reason="unknown buzz pattern" x=1') == {
        "event": "bad_command", "reason": "unknown buzz pattern", "x": "1"}


def test_buzzer_and_config_commands():
    assert P.cmd_buzz("sealed") == "BUZZ_SEALED"
    assert P.cmd_buzz("UNKNOWN") == "BUZZ_UNKNOWN"
    with pytest.raises(ValueError):
        P.cmd_buzz("maybe")
    assert P.cmd_cfg(rate=16000, frame=256, bps=4, slot="left") == "CFG RATE=16000 FRAME=256 BPS=4 SLOT=L"
    with pytest.raises(ValueError):
        P.cmd_cfg(rate=96000)
    assert P.cmd_pattern("loose", [90, 140, 90]) == "PATTERN LOOSE 90,140,90"
    with pytest.raises(ValueError):
        P.cmd_pattern("loose", [0])
    assert P.cmd_buzzmode("passive", 2000) == "BUZZMODE PASSIVE 2000"
