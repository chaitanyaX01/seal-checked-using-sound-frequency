# AI Bottle Seal Detection System (acoustic chamber)

Classifies an already-capped plastic bottle as **SEALED**, **LOOSE** or
**UNSEALED** from how it changes the sound inside a closed chamber, and says
**UNKNOWN** when it cannot tell.

**Method (yours):** the INMP441 microphone lies on foam at the bottom of the
chamber, the capped bottle stands in the middle, and the buzzer is at the
top. Nobody touches the bottle during a measurement. For each take the
ESP32 plays the buzzer in short bursts while the microphone records; Python
compares the recorded response (level, spectrum, tone peak, ring-down after
each burst, MFCCs) with verified examples of each class.

```
          buzzer (GPIO7)  <-- EXCITE / BUZZ commands --+
             |  sound                                   |
         capped bottle                                  |
             |                                          |
INMP441 --I2S--> ESP32-S3 --USB serial (framed, CRC)--> MacBook: response features -> classifier -> dashboard
```

> **Status:** code complete; 56 unit tests pass; firmware flashed and checked
> on your board and chamber (buzzer heard ~30 dB above the chamber's ambient,
> burst level repeatable to about 0.1 dB). No bottle data has been recorded
> yet, so there is no accuracy figure until you record and run
> `python -m ml.evaluate`.

### What one take looks like
0.5 s quiet (ambient) → 1 s buzzer burst → 0.7 s quiet (ring-down) → repeated
3 times (about 5.6 s in total). The ESP32 flags every audio frame recorded
while the buzzer is on, so the software knows exactly which part is
stimulus, ring-down and ambient. Change these in `config.yaml` →
`measurement`.

### What your buzzer can and cannot do (measured)
Your buzzer is **active**: it has its own oscillator and always plays about
**5 kHz**. I tried driving it at 2, 3, 4, 5 and 6 kHz and it played 5 kHz
every time. So the chamber is probed at essentially **one frequency**. That
is enough to measure how much of that tone reaches the mic and how it dies
away, but it gives far less information than a sweep. A cap that is loose
but still sitting on the neck may change the 5 kHz response very little, so
sealed vs loose may turn out hard to separate; the separability report will
show this honestly.

**Recommended upgrade (cheap):** a **passive** piezo disc or a small 8 Ω
speaker with a small amplifier module (e.g. PAM8302) on GPIO7. Then set
`measurement.stimulus: sweep` (1–7.5 kHz) or `steps`; the firmware already
supports both, and the features pick up resonances across the whole range.

---

## 1. Hardware and wiring

| INMP441 | ESP32-S3 |
|---|---|
| VDD | 3V3 |
| GND | GND |
| SCK (BCLK) | GPIO 4 |
| WS (LRCLK) | GPIO 5 |
| SD | GPIO 6 |
| L/R | GND (mic talks in the LEFT slot) |

### Buzzer wiring (your setup: piezo buzzer, direct to GPIO7)

| Piezo buzzer | ESP32-S3 |
|---|---|
| `+` (longer leg / red wire / marked +) | GPIO 7 |
| `–` | GND |

No resistor or transistor is needed for a piezo: it draws only a few mA,
well inside GPIO7's 20 mA default drive (ESP32-S3 datasheet). Two things to
know:

- **It will be quieter than its rating.** A 5 V piezo driven from a 3.3 V
  GPIO gets about two-thirds of its rated voltage. Never connect GPIO7 or the
  buzzer `+` to the board's 5V pin to make it louder. If you need it louder
  later, the buzzer can run from 5V through an NPN transistor switched by
  GPIO7 (not needed for the demo).
- **Active or passive?** Touch the buzzer's `+` to 3V3 and `–` to GND for a
  second (not through the GPIO).
  - It beeps continuously → **active** (built-in oscillator). Keep
    `buzzer.mode: active` in `config.yaml`. GPIO7 is simply switched on/off.
  - It only clicks once → **passive**. Set `buzzer.mode: passive` and
    `buzzer.tone_hz` (start at 2700 Hz; most small piezos are loudest between
    2–4 kHz). The firmware then drives a PWM tone through the ESP32's LEDC.

Both modes are sent to the ESP32 on every connect, and the beep patterns are
the same in both. (If you ever swap in a *magnetic* buzzer, which draws
25–35 mA, it needs an NPN transistor and a 1N4148 diode instead of direct
wiring.)

### About "N18R8"
Espressif's modules are N8R8/N16R8/N32R8. The firmware does not depend on the
flash size; choose **16MB** in the IDE (use 8MB if your module has 8 MB).

---

## 2. Install the Python software (macOS, Apple Silicon)

Python 3.14 from python.org is already on your Mac. In Terminal:

```bash
cd ~/Desktop/EDI/bottle-seal-acoustic
```

```bash
python3 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

Run the tests (no hardware needed; takes ~15 s):

```bash
python -m pytest
```

Every later command assumes you are in `bottle-seal-acoustic` with the
virtual environment active (`source .venv/bin/activate`).

---

## 3. Upload the ESP32 firmware

The sketch is `firmware/esp32_microphone/esp32_microphone.ino` (with
`protocol.h` next to it). Your Arduino IDE already has the ESP32 core 4.0.0.

**Which USB port?** Many ESP32-S3 boards have two USB-C ports. Use the one
marked **USB** (native USB, fastest). The **COM/UART** port also works (see
the table).

| Setting (Tools menu) | Native "USB" port | "COM"/"UART" port |
|---|---|---|
| Board | ESP32S3 Dev Module | ESP32S3 Dev Module |
| USB CDC On Boot | **Enabled** | **Disabled** |
| USB Mode | Hardware CDC and JTAG | Hardware CDC and JTAG |
| PSRAM | OPI PSRAM | OPI PSRAM |
| Flash Size | 16MB | 16MB |
| config.yaml `audio.bytes_per_sample` | 4 | 4 (tested OK on a CP210x at 921600 baud; use 2 only if check_device reports dropped frames) |

**Option A: Arduino IDE.** Open `esp32_microphone.ino`, set the options
above, select the port, and click Upload. If the upload does not start, hold
**BOOT**, tap **RST**, release BOOT, and upload again; afterwards tap **RST**.

**Option B: command line** (uses the arduino-cli inside Arduino IDE).
Replace the port with yours (see step 4):

```bash
"/Applications/Arduino IDE.app/Contents/Resources/app/lib/backend/resources/arduino-cli" compile --upload -p /dev/cu.usbmodem1101 --fqbn "esp32:esp32:esp32s3:USBMode=hwcdc,CDCOnBoot=cdc,PSRAM=opi,FlashSize=16M" firmware/esp32_microphone
```

(For the COM port use `CDCOnBoot=default` instead of `CDCOnBoot=cdc`.)

The firmware prints **no plain text**: the Arduino Serial Monitor will show
garbage, which is expected. Close the Serial Monitor before running the
Python tools (only one program can use the port).

---

## 4. Connect the board and find the serial port

```bash
python -m app.check_device --list
```

The line marked `<- likely ESP32` is your board (e.g.
`/dev/cu.usbmodem1101` for native USB, `/dev/cu.wchusbserial…` or
`/dev/cu.usbserial…` for the COM port). Tools find it automatically; to force
one, add `--port /dev/cu.usbmodem1101` or set `serial.port` in `config.yaml`.

You can also check in macOS: `ls /dev/cu.*`

---

## 5. Test the microphone

```bash
python -m app.check_device
```

This pings the firmware, reads its status, runs the on-board microphone test
(`verdict=OK / SILENT / STUCK / CLIPPING / VERY_QUIET`), streams 3 s and
checks the real sample rate and dropped frames. Clap or talk during the
stream step. To hear what the Mac receives:

```bash
python -m app.check_device --record-test 5
```

```bash
afplay recordings/test_*.wav
```

---

## 6. Test the buzzer

```bash
python -m app.check_device --buzzer
```

You should hear 1 beep (SEALED), 2 (LOOSE), 3 (UNSEALED) and one long beep
(UNKNOWN). Patterns are set in `config.yaml` under `buzzer.patterns`
(on,off,on,… in ms) and are sent to the ESP32 on every connect.

---

## 7. Record training examples (chamber method)

Read [docs/RECORDING_GUIDE.md](docs/RECORDING_GUIDE.md) first. For each take:
seal/loosen/open the bottle by hand **outside** the chamber, put it in,
close the chamber, press **Enter**, keep hands off; the take runs by itself
(~6 s) and reports whether the buzzer was heard clearly.

```bash
python -m app.data_collection --label sealed --session S01 --bottle B01 --count 10
```

```bash
python -m app.data_collection --label loose --session S01 --bottle B02 --count 10
```

```bash
python -m app.data_collection --label unsealed --session S01 --bottle B03 --count 10
```

```bash
python -m app.data_collection --summary
```

Optional: a few takes of the closed **empty** chamber (`--label reference
--bottle none`) let you set `measurement.use_reference: true`, which
expresses every take relative to the empty chamber of the same session.

Takes are saved as `data/raw/<class>/…wav` (24-bit, real sample rate) with a
`.json` sidecar holding the burst positions and settings, and are listed in
`data/metadata.csv`. Files are never overwritten.

## 8. Check take quality and separability

```bash
python -m app.calibrate events
```

```bash
python -m app.calibrate analyze
```

The first shows, per class, how many takes heard the buzzer clearly and how
steady its level was. The second writes `results/separability_report_*.md`:
how well each pair of classes can be told apart on sessions held out from
training, which features differ, and suggestions when a pair cannot be
separated.

## 9. Train the model

```bash
python -m ml.train
```

It extracts features from every take, splits **by session** (25% of
sessions held out), compares Random Forest and SVM with grouped
cross-validation on the training sessions, saves
`ml/model/bottle_seal_model.joblib`, and evaluates. Options:
`--split-by bottle`, `--model random_forest`.

## 10. Evaluate the model

```bash
python -m ml.evaluate
```

Prints accuracy, per-class precision/recall/F1, the confusion matrix (also
`results/confusion_*.png`), how often the live rule answers UNKNOWN, and how
many non-sealed bottles would be called SEALED. It writes
`ml/model/validation.json`. **SEALED output stays disabled** (reported as
UNKNOWN) until this held-out check has at least 10 sealed test takes and
SEALED precision ≥ 0.90 (`config.yaml` → `decision`).

Classify a saved file:

```bash
python -m ml.predict data/raw/loose/<file>.wav
```

---

## 11. Start the live dashboard

```bash
streamlit run app/dashboard.py
```

Opens http://localhost:8501 with: ESP32 and microphone status, Start/Stop
recording, live waveform and FFT, dominant frequency and RMS, the result card
(green / yellow / red / grey) with confidence, buzzer status, samples per
class, training and evaluation results with confusion matrices, and the
detection history.

## 12. Perform a real bottle detection

Dashboard: **Live inspection** → put the capped bottle in the chamber →
close it → **▶ Start recording** → the buzzer plays its bursts → result card +
result beeps.

Terminal alternative:

```bash
python -m app.live_detection
```

Every inspection is logged to `results/detection_history.csv` and its audio
saved in `recordings/live/` (not added to training data). The result beeps
are played only after the measurement has finished, so they are never
measured.

---

## How results are decided

| Result | When |
|---|---|
| SEALED (green) | top class sealed, probability ≥ 0.75, clear margin, sound within the training range, **and** model validated on held-out sessions |
| LOOSE (yellow) / UNSEALED (red) | top class, probability ≥ 0.60, margin ≥ 0.15, within training range |
| UNKNOWN (grey) | buzzer not heard clearly in the take, response unlike training data (Mahalanobis distance), low confidence, two classes close, or SEALED not validated |

All thresholds are in `config.yaml` → `decision`. The buzzer beep is flagged
by the ESP32 (`FLAG_BUZZER`) during the beep and 300 ms after; those frames
are replaced by silence and the next capture starts only after the pattern
finishes.

## Serial protocol (summary)

Device → Mac, everything framed: `A5 5A | type | seq u16 | len u16 | payload | CRC16-CCITT`.
Types: AUDIO (12-byte header: frame index, sample rate, sample count,
bytes/sample, flags; then int32 24-bit or int16 samples), STATUS, ACK, ERROR,
LOG, HELLO, MICTEST. Mac → device: ASCII lines `PING`, `STATUS`, `START`,
`STOP`, `MICTEST`, `CFG RATE=16000 FRAME=256 BPS=4 GAIN=0 GUARD=300 SLOT=L`,
`BUZZ_SEALED|LOOSE|UNSEALED|UNKNOWN|TEST|OFF`, `PATTERN <NAME> 90,140,90`,
`BUZZMODE ACTIVE|PASSIVE <hz>`, `EXCITE TONE <ms> | SWEEP <f0> <f1> <ms> | STEPS <ms> <f1,f2,…> | STOP`
(audio frames recorded while the stimulus plays carry `FLAG_EXCITE`). Full spec: `firmware/esp32_microphone/protocol.h`.
Audio packets are dropped whole (and counted) if USB is busy, never sent half.

## Project structure

```
bottle-seal-acoustic/
  config.yaml              all settings (sample rate, thresholds, buzzer patterns)
  config_loader.py
  firmware/esp32_microphone/  esp32_microphone.ino, protocol.h
  audio/  protocol.py  serial_receiver.py  audio_processing.py  feature_extraction.py  visualization.py
  ml/     dataset.py  model.py  train.py  evaluate.py  predict.py  separability.py  model/
  app/    dashboard.py  live_detection.py  data_collection.py  calibrate.py  check_device.py  common.py
  data/   raw/{sealed,loose,unsealed,background}/  processed/  features/  metadata.csv
  recordings/   test clips and live inspections      results/   reports, confusion matrices, history
  docs/RECORDING_GUIDE.md      tests/   unit tests (incl. C++ firmware protocol test)
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No ESP32 serial port found` | Use a USB **data** cable; try the other USB-C port; `ls /dev/cu.*` |
| `Cannot open … Resource busy` | Close Arduino Serial Monitor / other Python windows |
| Connected but `no reply to 'PING'` | Wrong firmware or USB CDC setting: re-upload with the table in step 3; press RST |
| Port disappears after upload | Native USB re-enumerates on reset: wait 2 s; tools reconnect automatically |
| Mic `SILENT` | SD→GPIO6, L/R→GND, VDD→3V3. If L/R is on 3V3 set `audio.mic_slot: R` |
| Mic `STUCK` / `NO_DATA` | SCK→GPIO4, WS→GPIO5 swapped or loose; keep mic wires < 15 cm |
| Fewer samples/s than expected, frame gaps | On the COM port set `bytes_per_sample: 2`; avoid USB hubs |
| Mic `CLIPPING` | Add foam between mic and buzzer or lower `CFG GAIN` |
| Buzzer silent or only clicks | Check polarity (+ to GPIO7); a click means passive → `buzzer.mode: passive`; try `tone_hz` 2000–4000 |
| Buzzer too quiet | Expected for a 5 V piezo on 3.3 V; for passive try other `tone_hz` values; louder needs 5V via a transistor |
| Take says "buzzer not heard clearly" (low SNR) | Close the chamber fully; check buzzer wiring/polarity; keep the room quiet; `python -m app.check_device` |
| Always UNKNOWN | Read the reason line: not validated → run `ml.evaluate`; unlike training data → setup changed since recording |
| `pip install` fails on librosa/numba | `pip install --upgrade pip` and retry; or create the venv with Python 3.12/3.13 |
| Arduino upload fails | Hold BOOT, tap RST, release BOOT, upload, then tap RST |


## Limitations (please keep these in your report)

- The chamber response does not measure sealing torque. The system
  recognises the responses it was trained on; it is a screening aid, not a
  seal or leak test.
- With a fixed 5 kHz active buzzer the chamber is probed at one frequency.
  Sealed vs loose may differ very little there; a passive piezo or speaker
  sweep is the main upgrade if the separability report shows weak pairs.
- Bottle position, bottle size and material, cap type, how the chamber is
  closed, foam placement and room noise all change the response. Keep them
  fixed; a model is valid only for the setup it was recorded in.
- No fixed frequency or level is treated as "the sealed value". Features and
  the decision come from your verified recordings, and the separability
  report shows whether the classes can actually be told apart.
