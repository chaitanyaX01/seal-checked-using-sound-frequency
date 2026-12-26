"""Compiles the firmware's protocol.h on the Mac and decodes its output in Python.

This checks the C++ (ESP32) side and the Python side of the protocol agree,
including buzzer command parsing, without any hardware.
"""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from audio import protocol as P

HERE = Path(__file__).parent
FW = HERE.parent / "firmware" / "esp32_microphone"


@pytest.fixture(scope="module")
def host_binary(tmp_path_factory):
    cxx = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        pytest.skip("no C++ compiler (install Xcode command line tools: xcode-select --install)")
    out = tmp_path_factory.mktemp("fw") / "host_test"
    subprocess.run([cxx, "-std=c++17", "-Wall", "-Werror", f"-I{FW}", str(HERE / "firmware_host" / "host_test.cpp"),
                    "-o", str(out)], check=True)
    return out


def test_cpp_protocol_checks_and_stream(host_binary, tmp_path):
    stream_file = tmp_path / "stream.bin"
    r = subprocess.run([str(host_binary), str(stream_file)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
    assert "ALL C++ CHECKS PASSED" in r.stdout

    parser = P.PacketParser()
    pkts = parser.feed(stream_file.read_bytes())
    names = [p.name for p in pkts]
    assert names == ["HELLO", "AUDIO", "AUDIO", "ACK"]
    assert parser.stats.crc_errors >= 1        # the deliberately corrupted packet
    assert pkts[0].fields()["fw"] == "1.0.0"
    a0 = P.decode_audio(pkts[1])
    np.testing.assert_allclose(a0.samples[:4], [8388607 / 8388608, -1.0, 1 / 8388608, -1 / 8388608], atol=1e-9)
    assert a0.bytes_per_sample == 4 and not a0.buzzer
    a1 = P.decode_audio(pkts[2])
    assert a1.bytes_per_sample == 2 and a1.buzzer and a1.frame_index == 1
    np.testing.assert_allclose(a1.samples, [32767 / 32768, -1.0, 1 / 32768, -1 / 32768])
    assert pkts[3].fields() == {"cmd": "BUZZ", "pattern": "SEALED"}
