# Recording guide: chamber method

The model can only be as good as the recordings and labels you give it.
Everything here is about keeping takes **consistent**, so the sound changes
only because of the bottle's cap, and **honestly labelled**, so the model
learns the truth.

## 1. The chamber (your setup)

- The INMP441 microphone lies on foam at the bottom, the capped bottle stands
  in the middle layer and the buzzer is at the top.
- During a take nobody touches the bottle or the chamber. The ESP32 plays the
  buzzer in bursts and the microphone records the response.
- Put the bottle in the **same spot and the same way up** every time (mark
  the spot on the middle layer).
- Close the chamber the **same way** every time (fully shut, same lid
  position).
- Don't move the foam, mic or buzzer between takes. If you change any of them,
  start a new session.

## 2. What each class means, and how you verify it

Seal, loosen or open the bottle by hand **outside** the chamber before you put
it in. Check it in a way that does not depend on the sound. The recorder asks
for this check and stores it with every take.

| Class | Meaning | How to verify (examples) |
|---|---|---|
| sealed | Cap fully tightened | Firm hand check; squeeze the bottle and listen and feel for no hiss or leak |
| loose | Cap on the thread but not tight | Tighten fully, then back off a fixed amount (e.g. 1/4 turn); cap turns easily by hand |
| unsealed | Cap missing, or just resting on top | Visual check; the cap lifts off |
| reference (optional) | Empty chamber, no bottle | Look inside before closing |

If you are not sure about a take's label, **discard it** (answer `n` at
"Keep this take?"). A few wrong labels hurt more than a few missing takes.

## 3. Sessions and bottles

- A **session** is one sitting with one setup (same day, place, chamber
  arrangement). Use a new session id (`S01`, `S02`, …) whenever any of these
  change.
- Give each physical bottle an id (`B01`, `B02`, …) and mark it on the bottle.
  Bottles are cheap: several different bottles per class are better than one
  bottle recorded many times.
- The model is tested on **sessions it never saw** (or bottles, with
  `--group-by bottle`). You need at least **2 sessions** with every class
  before training, and 3 or more to get a meaningful test.

## 4. One take, step by step

1. Prepare the bottle outside the chamber (sealed, loose or unsealed) and
   check it.
2. Put it in its marked spot and close the chamber.
3. Press **Enter**. Hands off. The buzzer plays 3 bursts (about 6 s).
4. Read the quality line: if it says the buzzer was not heard clearly, answer
   `n` and repeat.
5. Open the chamber, take the bottle out, then put it back for the next take.
   Re-placing it every time teaches the model the small placement
   differences it will see in real use.

## 5. Commands

```bash
python -m app.data_collection --label sealed --session S01 --bottle B01 --count 10
```

```bash
python -m app.data_collection --label loose --session S01 --bottle B02 --count 10
```

```bash
python -m app.data_collection --label unsealed --session S01 --bottle B03 --count 10
```

Optional empty-chamber references (5 per session are enough):

```bash
python -m app.data_collection --label reference --session S01 --bottle none --count 5
```

Check what you have:

```bash
python -m app.data_collection --summary
```

```bash
python -m app.calibrate events
```

## 6. How much data

| Stage | Per class | Sessions |
|---|---|---|
| First look at separability | 15–20 takes | 2 |
| First real model | 30+ takes, 3+ bottles | 3+ |
| Trustworthy SEALED output | ≥10 sealed takes in the held-out test, precision ≥ 0.90 | 3+ |

Record the classes **mixed within a session** (for example 5 sealed, 5 loose,
5 unsealed, then repeat). This stops the model from learning "time of day"
instead of the cap.

## 7. Honest limits of this setup

- Your buzzer is **active** and always plays about 5 kHz, so the chamber is
  probed at one frequency only. A loose cap may change that response very
  little, and the separability report will show whether it does.
- A **passive** piezo disc or a small speaker with an amplifier lets the
  ESP32 play a sweep (set `measurement.stimulus: sweep`), which gives the
  model much more to work with.
