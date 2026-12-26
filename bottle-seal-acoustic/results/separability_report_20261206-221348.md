# Separability report (2026-12-06 22:13)

Usable takes: {'loose': 21, 'unsealed': 21, 'sealed': 20}. Skipped: 0.
Cross-validation grouped by **session** (a session is never in both train and validation).

## Can each pair of classes be told apart?

| Pair | Balanced accuracy | Verdict |
|---|---|---|
| sealed vs loose | 0.50 ± 0.00 | NOT reliably separable with the current setup |
| sealed vs unsealed | 0.50 ± 0.00 | NOT reliably separable with the current setup |
| loose vs unsealed | 0.52 ± 0.02 | NOT reliably separable with the current setup |

Bands (rules of thumb, not standards): >= 0.90 clear, 0.75-0.90 partial, < 0.75 not reliable.

## Features that differ most between classes (Kruskal-Wallis)

| Feature | H | p | median sealed | median loose | median unsealed |
|---|---|---|---|---|---|
| attack_s | 17.6 | 0.00015 | 0 | 0 | 0 |
| band_4000_4500_rel_db | 8.0 | 0.019 | -63.36 | -63.34 | -61.19 |
| band_3150_4000_rel_db | 6.3 | 0.043 | -61.18 | -61.08 | -58.7 |
| band_5600_6300_rel_db | 6.1 | 0.047 | -62.18 | -62.38 | -60.07 |
| stim_level_db | 6.0 | 0.051 | -33.63 | -33.7 | -36.32 |
| band_6300_7100_rel_db | 5.1 | 0.078 | -62.17 | -61.51 | -59.94 |
| mfcc10_mean | 4.3 | 0.12 | 16.87 | 17.21 | 16.73 |
| band_800_1250_rel_db | 3.8 | 0.15 | -51.03 | -48.59 | -47.84 |
| band_1250_1600_rel_db | 3.3 | 0.19 | -56.65 | -54.5 | -53.15 |
| band_4500_5000_rel_db | 3.3 | 0.19 | -26.62 | -26.32 | -26.36 |
| spectral_flux_mean | 3.3 | 0.19 | 0.1937 | 0.1784 | 0.1764 |
| band_1600_2000_rel_db | 3.2 | 0.2 | -59.57 | -58.22 | -57.51 |

A small p-value means the feature's distribution differs between classes in this data; it does not by itself mean single takes can be classified reliably (see the pair table).

![LDA](/Users/shivagrawal/Desktop/Chaitanya EDI/bottle-seal-acoustic/results/lda_20261206-221348.png)

## Limitations

- The chamber response does not measure sealing torque. These results only show whether the *recorded responses* differ between classes.
- With a fixed-tone buzzer the chamber is probed at one frequency only.
- Results hold only for the bottle type, cap, chamber arrangement and room used here.

## Suggested improvements (weak pairs: sealed vs loose, sealed vs unsealed, loose vs unsealed)

- Keep the microphone, foam and buzzer fixed in the chamber; start a new session whenever they move.
- Record in a quieter place or add foam around the inspection area; record more background takes.
- Place the bottle in exactly the same spot and close the chamber the same way every take; record more sessions per class.
- Replace the fixed-tone active buzzer with a passive piezo disc or small speaker and use a sweep stimulus (measurement.stimulus: sweep).
- Raise the sample rate (CFG RATE=32000 or 48000) if useful energy appears near the top of the spectrum.
- Add a second sensing method (torque driver, cap-height/angle camera check) for the final seal decision.