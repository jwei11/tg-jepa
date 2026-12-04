## Measured on GoogleLocal (round 2, NVIDIA L40S, Sherlock, code c669e8a)

| run | attempts (killed) | epochs per seed | s/epoch median (min-max) | ms/step | s per 1M train events per epoch | final val / test eval s | GPU-h all attempts | peak GPU MiB | peak RSS MiB clean / resumed |
|---|---|---|---|---|---|---|---|---|---|
| pretrain_jepa | 8 (3) | [30, 30, 30, 30, 30] | 254.9 (242.2-272.2) | 28.28 | 141.4 | - | 10.96 | 3997 | 1964 / 3214 |
| pretrain_cpc | 8 (3) | [30, 30, 30, 30, 30] | 267.4 (249.8-277.7) | 29.67 | 148.3 | - | 11.29 | 3997 | 1967 / 3217 |
| A_scratch | 6 (1) | [40, 33, 50, 50, 42] | 166.5 (158.1-187.7) | 18.47 | 92.4 | 35.1 / 22.6 | 10.18 | 6999 | 1972 / 3187 |
| B_jepa_ft | 6 (1) | [41, 46, 36, 30, 38] | 163.5 (158.2-173.5) | 18.14 | 90.7 | 34.9 / 22.5 | 8.90 | 7329 | 1951 / 3201 |
| D_cpc_ft | 5 (0) | [25, 27, 30, 21, 14] | 170.1 (160.8-174.0) | 18.87 | 94.4 | 35.0 / 22.5 | 5.69 | 7329 | 1944 / 0 |

GoogleLocal total 47.01 GPU-h for the 25 learned runs (+0.002 EdgeBank); 6.35 GPU-h in killed attempts.

## Evaluation rate (full-split final evals, s per (event x candidate))

| source | runs | final test s (median) | us per event-candidate (test) | (val) |
|---|---|---|---|---|
| GoogleLocal L40S r2 | 15 | 22.5 | 5.11 | 5.12 |
| wiki L40S r2 (gate runs) | 1 | 119.9 | 5.08 | 5.06 |
| wiki L40S r1 (Modal) | 20 | 120.1 | 5.09 | 5.06 |
| uci L40S r1 (Modal) | 40 | 43.9 | 4.89 | 4.95 |
| wiki H100 r2 | 40 | 51.1 | 2.16 | 2.15 |
| uci A40 r2 | 25 | 62.5 | 6.96 | 7.03 |

L40S eval rate used: 5.07 us per (event x candidate).

## Cross-check: per-step time by dataset and GPU

| source | setup | s/epoch | ms/step | s per 1M train events per epoch | epochs |
|---|---|---|---|---|---|
| wiki L40S r2 (Sherlock, gate run) | A_scratch | 4.50 | 8.15 | 40.8 | [22] |
| wiki L40S r1 (Modal) | pretrain_jepa | 11.10 | 20.11 | 100.7 | [30, 30, 30, 30, 30] |
| wiki L40S r1 (Modal) | pretrain_cpc | 11.55 | 20.92 | 104.8 | [30, 30, 30, 30, 30] |
| wiki L40S r1 (Modal) | A_scratch | 4.00 | 7.25 | 36.3 | [15, 18, 20, 21, 30] |
| wiki L40S r1 (Modal) | B_jepa_ft | 4.80 | 8.70 | 43.5 | [26, 29, 29, 31, 42] |
| wiki L40S r1 (Modal) | D_cpc_ft | 4.90 | 8.88 | 44.5 | [30, 36, 36, 46, 47] |
| uci L40S r1 (Modal) | pretrain_jepa | 4.00 | 19.05 | 95.5 | [30, 30, 30, 30, 30, 30, 30, 30, 30, 30] |
| uci L40S r1 (Modal) | pretrain_cpc | 4.20 | 20.00 | 100.3 | [30, 30, 30, 30, 30, 30, 30, 30, 30, 30] |
| uci L40S r1 (Modal) | A_scratch | 1.80 | 8.57 | 43.0 | [9, 9, 14, 14, 15, 15, 18, 18, 19, 19] |
| uci L40S r1 (Modal) | B_jepa_ft | 1.80 | 8.57 | 43.0 | [10, 10, 13, 13, 14, 14, 19, 19, 28, 28] |
| uci L40S r1 (Modal) | D_cpc_ft | 1.60 | 7.62 | 38.2 | [8, 8, 12, 12, 18, 18, 18, 19, 19, 21, 21] |
| wiki H100 r2 | pretrain_jepa | 7.40 | 13.41 | 67.1 | [30, 30, 30, 30, 30] |
| wiki H100 r2 | pretrain_cpc | 7.70 | 13.95 | 69.9 | [30, 30, 30, 30, 30] |
| wiki H100 r2 | A_scratch | 4.10 | 7.43 | 37.2 | [14, 18, 22, 25, 30] |
| wiki H100 r2 | B_jepa_ft | 4.10 | 7.43 | 37.2 | [23, 23, 24, 29, 42, 49] |
| wiki H100 r2 | D_cpc_ft | 4.10 | 7.43 | 37.2 | [23, 32, 35, 39, 47] |
| uci A40 r2 | pretrain_jepa | 6.30 | 30.00 | 150.4 | [30, 30, 30, 30, 30] |
| uci A40 r2 | pretrain_cpc | 6.30 | 30.00 | 150.4 | [30, 30, 30, 30, 30, 30] |
| uci A40 r2 | A_scratch | 3.20 | 15.24 | 76.4 | [9, 15, 16, 16, 21] |
| uci A40 r2 | B_jepa_ft | 3.20 | 15.24 | 76.4 | [12, 15, 15, 17, 20, 24] |
| uci A40 r2 | D_cpc_ft | 3.30 | 15.71 | 78.8 | [8, 16, 17, 18, 19] |
| GoogleLocal L40S r1 (Modal) | pretrain_jepa | 290.10 | 32.18 | 160.9 | [30, 30] |
| GoogleLocal L40S r1 (Modal) | pretrain_cpc | 288.65 | 32.02 | 160.1 | [30] |
| GoogleLocal L40S r2 (Sherlock) | pretrain_jepa | 254.95 | 28.28 | 141.4 | [30, 30, 30, 30, 30, 30, 30, 30] |
| GoogleLocal L40S r2 (Sherlock) | pretrain_cpc | 267.45 | 29.67 | 148.3 | [30, 30, 30, 30, 30, 30, 30, 30] |
| GoogleLocal L40S r2 (Sherlock) | A_scratch | 166.50 | 18.47 | 92.4 | [33, 40, 40, 42, 50, 50] |
| GoogleLocal L40S r2 (Sherlock) | B_jepa_ft | 163.50 | 18.14 | 90.7 | [30, 36, 38, 41, 46, 46] |
| GoogleLocal L40S r2 (Sherlock) | D_cpc_ft | 170.10 | 18.87 | 94.4 | [14, 21, 25, 27, 30] |

Fine-tune step model (Sherlock L40S): a = 7.95 ms, b = 22.2 ns per id-table row; node share at GoogleLocal = 57%.
pretrain_jepa step model (Modal L40S fit, scaled x0.879 to Sherlock): a = 17.46 ms, b = 22.8 ns/row; node share at GoogleLocal = 38%.
pretrain_cpc step model (Modal L40S fit, scaled x0.927 to Sherlock): a = 19.18 ms, b = 22.1 ns/row; node share at GoogleLocal = 35%.
GoogleLocal id table = 326 MB fp32.

## Projection (5 seeds; pretrain_jepa + pretrain_cpc + A + B + D; one L40S per run)

| dataset | id rows N | train events | K | GPU-h linear | GPU-h node-aware | GPU-h range (low-high) | cap-50 ceiling | per seed-block GPU-h (low-high) | $ at $2.31-2.38 (low-high) | days on 4 GPUs | days on 10 GPUs | longest single run h (high) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GoogleLocal (check) | 473,581 | 1,802,833 | 100 | 47 | 47 | 47-47 | 58 | 9.4-9.4 | 108-112 | 0.5-0.5 | 0.2-0.2 | 2.3 |
| tgbl-review-v2 | 352,637 | 3,411,478 | 100 | 92 | 81 | 80-92 | 112 | 16.1-18.4 | 186-219 | 0.9-1.0 | 0.4-0.4 | 4.3 |
| tgbl-coin | 638,486 | 15,966,640 | 20 | 416 | 484 | 414-486 | 601 | 82.8-97.3 | 956-1,158 | 4.6-5.4 | 1.9-2.2 | 22.6 |
| tgbl-comment | 994,790 | 31,020,155 | 20 | 808 | 1226 | 804-1233 | 1535 | 160.8-246.5 | 1,857-2,933 | 8.9-13.8 | 3.7-6.6 | 57.2 |
| tgbl-flight | 18,143 | 47,018,699 | 20 | 1225 | 671 | 667-1231 | 1513 | 133.5-246.2 | 1,541-2,930 | 7.1-13.6 | 3.1-5.7 | 59.3 |
| ML-20M | 110,432 | 14.16-14.24M | 100 | 369 | 235 | 233-371 | 456 | 46.5-74.1 | 538-882 | 2.5-4.1 | 1.1-1.7 | 18.0 |
| Taobao | 1,623,634 | 12.60-14.04M | 100 | 374 | 791 | 338-795 | 996 | 67.5-159.1 | 780-1,893 | 3.8-8.7 | 1.6-4.1 | 38.4 |
| Yelp | 1,743,770 | 17.08-17.70M | 100 | 462 | 1044 | 445-1049 | 1317 | 89.0-209.8 | 1,028-2,496 | 4.9-11.4 | 2.1-5.5 | 50.7 |
| Flickr | 233,837 | 5.64-6.00M | 100 | 158 | 121 | 114-159 | 195 | 22.8-31.8 | 263-378 | 1.3-1.8 | 0.5-0.7 | 7.6 |
| YouTube | 402,423 | 2,730,407 | 100 | 72 | 67 | 67-72 | 89 | 13.3-14.5 | 154-172 | 0.7-0.8 | 0.3-0.3 | 3.4 |
| Patent | 2,241,785 | 10.97-11.38M | 100 | 297 | 818 | 286-822 | 1036 | 57.3-164.5 | 661-1,957 | 3.2-9.0 | 1.3-4.2 | 40.3 |
| WikiLink | 1,361,973 | 26.17-28.02M | 100 | 738 | 1382 | 691-1389 | 1736 | 138.1-277.8 | 1,595-3,305 | 7.7-15.5 | 3.2-7.3 | 66.1 |
| **all 11 unrun** | | | | | | **4,138-7,699** | 9,585 | | **9,560-18,324** | 43-80 (GPU-h/4/24) | 17-32 (GPU-h/10/24) | |

Per-run hours in the high case (pretrain_jepa / pretrain_cpc / A / B / D):

- GoogleLocal (check): 2.2 / 2.3 / 2.1 / 1.8 / 1.2 h; dearer model = linear; pretraining share 47%; final val+test eval for all 15 fine-tunes = 0.2 GPU-h
- tgbl-review-v2: 4.1 / 4.3 / 4.1 / 3.6 / 2.4 h; dearer model = linear; pretraining share 46%; final val+test eval for all 15 fine-tunes = 3.1 GPU-h
- tgbl-coin: 21.8 / 22.6 / 21.7 / 19.0 / 12.2 h; dearer model = step; pretraining share 46%; final val+test eval for all 15 fine-tunes = 3.0 GPU-h
- tgbl-comment: 53.0 / 54.3 / 57.2 / 50.0 / 32.0 h; dearer model = step; pretraining share 44%; final val+test eval for all 15 fine-tunes = 5.9 GPU-h
- tgbl-flight: 56.5 / 59.3 / 53.5 / 46.8 / 30.0 h; dearer model = linear; pretraining share 47%; final val+test eval for all 15 fine-tunes = 8.9 GPU-h
- ML-20M: 17.1 / 18.0 / 16.1 / 14.0 / 9.0 h; dearer model = linear; pretraining share 47%; final val+test eval for all 15 fine-tunes = 0.6 GPU-h
- Taobao: 32.6 / 32.9 / 38.4 / 33.6 / 21.6 h; dearer model = step; pretraining share 41%; final val+test eval for all 15 fine-tunes = 10.3 GPU-h
- Yelp: 43.1 / 43.5 / 50.7 / 44.2 / 28.3 h; dearer model = step; pretraining share 41%; final val+test eval for all 15 fine-tunes = 4.4 GPU-h
- Flickr: 7.2 / 7.6 / 6.9 / 6.1 / 3.9 h; dearer model = linear; pretraining share 47%; final val+test eval for all 15 fine-tunes = 2.6 GPU-h
- YouTube: 3.3 / 3.4 / 3.2 / 2.8 / 1.8 h; dearer model = linear; pretraining share 47%; final val+test eval for all 15 fine-tunes = 1.2 GPU-h
- Patent: 33.2 / 33.3 / 40.3 / 35.2 / 22.5 h; dearer model = step; pretraining share 40%; final val+test eval for all 15 fine-tunes = 2.9 GPU-h
- WikiLink: 57.9 / 58.8 / 66.1 / 57.8 / 37.2 h; dearer model = step; pretraining share 42%; final val+test eval for all 15 fine-tunes = 13.1 GPU-h

## Memory (rough; per run)

| dataset | id table GB fp32 | GPU peak GiB pretrain / fine-tune (L40S has 45 GiB) | RAM GiB pretrain | RAM GiB fine-tune (low-high, high incl. resume) | vs 32 GB Slurm request |
|---|---|---|---|---|---|
| GoogleLocal (check) | 0.33 | 3.9 / 7.2 | 1.9-1.9 | 2.1-3.5 | fits |
| tgbl-review-v2 | 0.24 | 3.8 / 7.1 | 2.6-2.7 | 7.7-11.2 | fits |
| tgbl-coin | 0.44 | 6.1 / 9.3 | 7.0-7.2 | 12.8-19.0 | fits |
| tgbl-comment | 0.68 | 9.3 / 12.2 | 12.6-13.6 | 23.8-36.0 | may exceed |
| tgbl-flight | 0.01 | 11.5 / 15.0 | 21.6-29.6 | 38.5-59.7 | exceeds |
| ML-20M | 0.08 | 3.8 / 7.3 | 4.9-4.9 | 5.4-6.0 | fits |
| Taobao | 1.12 | 8.9 / 11.4 | 6.0-6.0 | 13.6-24.9 | fits, little headroom |
| Yelp | 1.20 | 9.4 / 11.9 | 6.2-6.2 | 9.5-17.0 | fits |
| Flickr | 0.16 | 3.6 / 7.0 | 3.2-3.2 | 5.1-7.5 | fits |
| YouTube | 0.28 | 3.8 / 7.1 | 2.2-2.2 | 3.1-5.0 | fits |
| Patent | 1.54 | 10.4 / 12.6 | 4.5-4.5 | 6.7-14.5 | fits |
| WikiLink | 0.94 | 9.3 / 12.0 | 9.7-9.7 | 19.4-32.1 | may exceed |

## Compared with what was spent

- Round 1 (Modal L40S): 33.93 GPU-h, $80.71 (= $2.38/GPU-h). Round 2 (Sherlock): 60.62 GPU-h, of which GoogleLocal 47.01.
- tgbl-review-v2 lean block: 80-92 GPU-h = 1.7-2.0x GoogleLocal's block, 1.3-1.5x all of round 2, 2.4-2.7x all of round 1.
- All 11 unrun datasets: 4,138-7,699 GPU-h = 44-81x both rounds together (94.55 GPU-h).
