# Claim 2: B − A by source-node partner entropy (PREREG.md)

## tgbl-wiki-v2  (loader: csv (tgbl-wiki_edgelist_v2.csv, py-tgb 2.x preprocessing))
### test: seeds [5, 6, 7, 8, 9], 23621 events; stream checks: event_idx == split indices, max train t < min query t, t, repeated, low_history (<5)
#### entropy = training split; used 19731, no history 3890
| statistic | estimate | per-seed t 95% | block bootstrap 95% | verdict |
|---|---|---|---|---|
| slope of B − A on H (PRIMARY) | -0.0383 | t [-0.0620, -0.0145] p=0.0111 | boot [-0.0451, -0.0318] p=0.0002 | supported |
| H coef, controlled for log(1+n), repeated | -0.0350 | t [-0.0581, -0.0119] p=0.0136 | boot [-0.0419, -0.0289] p=0.0002 | supported |
| Q5 − Q1 (n 3951 / 0) | +nan | t [+nan, +nan] p=nan | boot [+nan, +nan] p=nan | indeterminate (undefined interval) |
| Q5 − Q2 (exploratory: Q1 empty) | -0.1139 | t [-0.1986, -0.0292] p=0.0202 | boot [-0.1411, -0.0870] p=0.0002 | supported |
| within-activity-quintile slope (avg) | -0.0383 | t [-0.0629, -0.0137] p=0.0124 | n/a | n/a |

activity control: **survives the activity control**; bootstrap resamples with undefined slope: 0

corr(H, log(1+n)): Pearson 0.365, Spearman 0.382; quintile edges (nats) [0.0, 0.336, 0.937, 1.615]

| bin | n | A MRR | B MRR | B − A |
|---|---|---|---|---|
| Q1 | 0 | nan | nan | +nan |
| Q2 | 7826 | 0.5273 | 0.6348 | +0.1075 |
| Q3 | 3997 | 0.4853 | 0.5497 | +0.0644 |
| Q4 | 3957 | 0.4674 | 0.4877 | +0.0203 |
| Q5 | 3951 | 0.3702 | 0.3638 | -0.0064 |
| no history | 3890 | 0.3639 | 0.2915 | -0.0724 |

#### entropy = all events strictly before t (sensitivity); used 19731, no history 3890
| statistic | estimate | per-seed t 95% | block bootstrap 95% | verdict |
|---|---|---|---|---|
| slope of B − A on H (secondary/sensitivity) | -0.0492 | t [-0.0779, -0.0204] p=0.00898 | boot [-0.0569, -0.0418] p=0.0002 | supported |
| H coef, controlled for log(1+n), repeated | -0.0489 | t [-0.0776, -0.0202] p=0.00911 | boot [-0.0556, -0.0427] p=0.0002 | supported |
| Q5 − Q1 (n 3947 / 0) | +nan | t [+nan, +nan] p=nan | boot [+nan, +nan] p=nan | indeterminate (undefined interval) |
| Q5 − Q2 (exploratory: Q1 empty) | -0.1411 | t [-0.2259, -0.0563] p=0.00988 | boot [-0.1643, -0.1178] p=0.0002 | supported |
| within-activity-quintile slope (avg) | -0.0467 | t [-0.0760, -0.0174] p=0.0115 | n/a | n/a |

activity control: **survives the activity control**; bootstrap resamples with undefined slope: 0

corr(H, log(1+n)): Pearson 0.345, Spearman 0.347; quintile edges (nats) [0.0, 0.586, 1.047, 1.741]

| bin | n | A MRR | B MRR | B − A |
|---|---|---|---|---|
| Q1 | 0 | nan | nan | +nan |
| Q2 | 7892 | 0.5390 | 0.6695 | +0.1305 |
| Q3 | 3946 | 0.4838 | 0.5181 | +0.0343 |
| Q4 | 3946 | 0.4588 | 0.4665 | +0.0076 |
| Q5 | 3947 | 0.3559 | 0.3453 | -0.0106 |
| no history | 3890 | 0.3639 | 0.2915 | -0.0724 |

### val (excl. early-stopping selection): seeds [5, 6, 7, 8, 9], 23621 events; stream checks: event_idx == split indices, max train t < min query t, t, repeated, low_history (<5)
#### entropy = training split; used 18544, no history 3077
| statistic | estimate | per-seed t 95% | block bootstrap 95% | verdict |
|---|---|---|---|---|
| slope of B − A on H (secondary/sensitivity) | -0.0506 | t [-0.0826, -0.0186] p=0.0118 | boot [-0.0577, -0.0439] p=0.0002 | supported |
| H coef, controlled for log(1+n), repeated | -0.0412 | t [-0.0667, -0.0156] p=0.011 | boot [-0.0515, -0.0313] p=0.0002 | supported |
| Q5 − Q1 (n 3717 / 0) | +nan | t [+nan, +nan] p=nan | boot [+nan, +nan] p=nan | indeterminate (undefined interval) |
| Q5 − Q2 (exploratory: Q1 empty) | -0.1533 | t [-0.2673, -0.0392] p=0.0203 | boot [-0.1770, -0.1296] p=0.0002 | supported |
| within-activity-quintile slope (avg) | -0.0467 | t [-0.0739, -0.0195] p=0.00889 | n/a | n/a |

activity control: **survives the activity control**; bootstrap resamples with undefined slope: 0

corr(H, log(1+n)): Pearson 0.369, Spearman 0.404; quintile edges (nats) [0.0, 0.291, 0.78, 1.613]

| bin | n | A MRR | B MRR | B − A |
|---|---|---|---|---|
| Q1 | 0 | nan | nan | +nan |
| Q2 | 7411 | 0.5824 | 0.7276 | +0.1452 |
| Q3 | 3680 | 0.5488 | 0.6381 | +0.0893 |
| Q4 | 3736 | 0.4744 | 0.5357 | +0.0613 |
| Q5 | 3717 | 0.3605 | 0.3524 | -0.0081 |
| no history | 3077 | 0.3793 | 0.3043 | -0.0750 |

## tgbl-uci  (loader: csv (tgbl-uci_edgelist.csv, py-tgb 2.x preprocessing))
### test: seeds [5, 6, 7, 8, 9], 8976 events; stream checks: event_idx == split indices, max train t < min query t, t, repeated, low_history (<5)
#### entropy = training split; used 5847, no history 3129
| statistic | estimate | per-seed t 95% | block bootstrap 95% | verdict |
|---|---|---|---|---|
| slope of B − A on H (PRIMARY) | -0.0036 | t [-0.0114, +0.0042] p=0.267 | boot [-0.0071, -0.0003] p=0.0316 | not robust |
| H coef, controlled for log(1+n), repeated | +0.0008 | t [-0.0089, +0.0105] p=0.833 | boot [-0.0045, +0.0064] p=0.762 | no effect |
| Q5 − Q1 (n 1182 / 1138) | -0.0118 | t [-0.0360, +0.0125] p=0.249 | boot [-0.0237, -0.0013] p=0.0256 | not robust |
| within-activity-quintile slope (avg) | -0.0041 | t [-0.0159, +0.0077] p=0.39 | n/a | n/a |

activity control: **explained by activity / pair novelty, not by entropy per se**; bootstrap resamples with undefined slope: 0

corr(H, log(1+n)): Pearson 0.912, Spearman 0.894; quintile edges (nats) [1.624, 2.535, 2.827, 3.675]

| bin | n | A MRR | B MRR | B − A |
|---|---|---|---|---|
| Q1 | 1138 | 0.2109 | 0.2106 | -0.0003 |
| Q2 | 1185 | 0.2336 | 0.2356 | +0.0020 |
| Q3 | 1046 | 0.1644 | 0.1726 | +0.0081 |
| Q4 | 1296 | 0.1971 | 0.1966 | -0.0005 |
| Q5 | 1182 | 0.2398 | 0.2277 | -0.0121 |
| no history | 3129 | 0.2588 | 0.2569 | -0.0019 |

#### entropy = all events strictly before t (sensitivity); used 5847, no history 3129
| statistic | estimate | per-seed t 95% | block bootstrap 95% | verdict |
|---|---|---|---|---|
| slope of B − A on H (secondary/sensitivity) | -0.0051 | t [-0.0152, +0.0049] p=0.229 | boot [-0.0093, -0.0011] p=0.0154 | not robust |
| H coef, controlled for log(1+n), repeated | -0.0030 | t [-0.0129, +0.0069] p=0.447 | boot [-0.0085, +0.0033] p=0.326 | no effect |
| Q5 − Q1 (n 1170 / 1170) | -0.0118 | t [-0.0404, +0.0168] p=0.315 | boot [-0.0235, -0.0005] p=0.042 | not robust |
| within-activity-quintile slope (avg) | -0.0037 | t [-0.0131, +0.0058] p=0.34 | n/a | n/a |

activity control: **explained by activity / pair novelty, not by entropy per se**; bootstrap resamples with undefined slope: 0

corr(H, log(1+n)): Pearson 0.809, Spearman 0.823; quintile edges (nats) [2.401, 2.864, 3.225, 4.008]

| bin | n | A MRR | B MRR | B − A |
|---|---|---|---|---|
| Q1 | 1170 | 0.2280 | 0.2276 | -0.0004 |
| Q2 | 1169 | 0.2009 | 0.2061 | +0.0052 |
| Q3 | 1169 | 0.1809 | 0.1901 | +0.0092 |
| Q4 | 1169 | 0.2166 | 0.2110 | -0.0056 |
| Q5 | 1170 | 0.2235 | 0.2113 | -0.0122 |
| no history | 3129 | 0.2588 | 0.2569 | -0.0019 |

### val (excl. early-stopping selection): seeds [5, 6, 7, 8, 9], 8975 events; stream checks: event_idx == split indices, max train t < min query t, t, repeated, low_history (<5)
#### entropy = training split; used 5177, no history 1798
| statistic | estimate | per-seed t 95% | block bootstrap 95% | verdict |
|---|---|---|---|---|
| slope of B − A on H (secondary/sensitivity) | +0.0046 | t [+0.0003, +0.0090] p=0.041 | boot [+0.0024, +0.0072] p=0.0002 | refuted (opposite sign) |
| H coef, controlled for log(1+n), repeated | +0.0053 | t [-0.0053, +0.0159] p=0.239 | boot [-0.0025, +0.0144] p=0.215 | no effect |
| Q5 − Q1 (n 1074 / 1020) | +0.0151 | t [+0.0000, +0.0302] p=0.0497 | boot [+0.0079, +0.0222] p=0.0002 | refuted (opposite sign) |
| within-activity-quintile slope (avg) | +0.0051 | t [-0.0065, +0.0166] p=0.292 | n/a | n/a |

activity control: **n/a (primary estimate not negative)**; bootstrap resamples with undefined slope: 0

corr(H, log(1+n)): Pearson 0.902, Spearman 0.901; quintile edges (nats) [1.624, 2.529, 2.973, 3.712]

| bin | n | A MRR | B MRR | B − A |
|---|---|---|---|---|
| Q1 | 1020 | 0.1930 | 0.1855 | -0.0075 |
| Q2 | 1046 | 0.1871 | 0.1918 | +0.0047 |
| Q3 | 1035 | 0.1880 | 0.1946 | +0.0066 |
| Q4 | 1002 | 0.2251 | 0.2380 | +0.0129 |
| Q5 | 1074 | 0.2141 | 0.2217 | +0.0076 |
| no history | 1798 | 0.2179 | 0.2176 | -0.0002 |

## Holm over datasets (primary: test slope, training entropy, bootstrap p)
- tgbl-wiki-v2: Holm p = 0.0004
- tgbl-uci: Holm p = 0.0316

## Claim-level decision (PREREG): **supported on tgbl-wiki-v2 (survives activity control on: tgbl-wiki-v2)**

verdicts {'tgbl-wiki-v2': 'supported', 'tgbl-uci': 'not robust'}; Holm p {'tgbl-wiki-v2': 0.00039996000399960006, 'tgbl-uci': 0.031596840315968405}; survives control {'tgbl-wiki-v2': True, 'tgbl-uci': False}
