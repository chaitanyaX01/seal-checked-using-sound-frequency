# Separability report (2026-12-05 23:16)

Usable takes: {'sealed': 10, 'loose': 10, 'unsealed': 10}. Skipped: 0.
Cross-validation grouped by **session** (a session is never in both train and validation).

## Can each pair of classes be told apart?

| Pair | Balanced accuracy | Verdict |
|---|---|---|
| sealed vs loose | n/a | not testable yet: need takes from 2+ sessions per class |
| sealed vs unsealed | n/a | not testable yet: need takes from 2+ sessions per class |
| loose vs unsealed | n/a | not testable yet: need takes from 2+ sessions per class |

Bands (rules of thumb, not standards): >= 0.90 clear, 0.75-0.90 partial, < 0.75 not reliable.

## Features that differ most between classes (Kruskal-Wallis)

| Feature | H | p | median sealed | median loose | median unsealed |
|---|---|---|---|---|---|
| band_4500_5000_rel_db | 14.0 | 0.0009 | -25.15 | -23.3 | -23.36 |
| peak_rel_db | 10.8 | 0.0044 | -2.6 | -2.873 | -2.918 |
| mfcc11_mean | 9.9 | 0.0071 | -31.99 | -33.65 | -32.8 |
| attack_s | 8.9 | 0.012 | 0 | 0 | 0 |
| band_7100_7900_rel_db | 8.2 | 0.017 | -43.52 | -41.9 | -40.89 |
| band_4000_4500_rel_db | 7.3 | 0.025 | -60.88 | -61.44 | -60.48 |
| band_800_1250_rel_db | 6.8 | 0.033 | -45.92 | -46.84 | -44.82 |
| band_1250_1600_rel_db | 6.0 | 0.05 | -50.29 | -51.23 | -50.28 |
| band_2000_2500_rel_db | 5.8 | 0.054 | -25.34 | -23 | -22.48 |
| mfcc05_mean | 5.7 | 0.058 | -10.33 | -11.02 | -13.29 |
| band_5600_6300_rel_db | 4.8 | 0.089 | -59.77 | -60.23 | -59.54 |
| band_1600_2000_rel_db | 4.6 | 0.1 | -55.19 | -56.21 | -55.21 |

A small p-value means the feature's distribution differs between classes in this data; it does not by itself mean single takes can be classified reliably (see the pair table).

![LDA](/Users/shivagrawal/Desktop/EDI/bottle-seal-acoustic/results/lda_20261205-231643.png)

## Limitations

- The chamber response does not measure sealing torque. These results only show whether the *recorded responses* differ between classes.
- With a fixed-tone buzzer the chamber is probed at one frequency only.
- Results hold only for the bottle type, cap, chamber arrangement and room used here.
