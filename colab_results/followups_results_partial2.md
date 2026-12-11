# TG-JEPA Colab follow-ups: results (exploratory; FOLLOWUPS.md)

Code commit `64d9696c37213b8c0e6578289e3fa1c12a11592c`. Labels (FOLLOWUPS.md section 4, test): better / worse = both 95% intervals above / below 0; no effect = both inside ±0.01; inconclusive otherwise; pilot = fewer than 3 seeds. Val = events outside the early-stopping subsample. Each cell: diff, t[lo, hi], boot[lo, hi]. No multiplicity correction (20 comparisons).

## F0: B_jepa_ft − A_scratch (tgbl-wiki-v2)

Seeds: [5, 6, 7, 8, 9] (5).

| group | test diff | test t | test boot | **test label** | val diff | val label |
|---|---|---|---|---|---|---|
| overall | +0.0369 | [-0.0082, +0.0820] | [+0.0291, +0.0445] | **inconclusive** | +0.0635 | better |
| repeated | +0.0423 | [-0.0083, +0.0930] | [+0.0337, +0.0508] | **inconclusive** | +0.0698 | better |
| new | -0.0081 | [-0.0257, +0.0095] | [-0.0131, -0.0033] | **inconclusive** | +0.0010 | no effect |
| low_history | +0.0250 | [-0.0074, +0.0573] | [+0.0162, +0.0335] | **inconclusive** | +0.0523 | better |

## F0: B_jepa_ft − A_scratch (tgbl-uci)

Seeds: [5, 6, 7, 8, 9] (5).

| group | test diff | test t | test boot | **test label** | val diff | val label |
|---|---|---|---|---|---|---|
| overall | -0.0012 | [-0.0120, +0.0097] | [-0.0038, +0.0017] | **inconclusive** | +0.0036 | inconclusive |
| repeated | -0.0025 | [-0.0134, +0.0083] | [-0.0058, +0.0011] | **inconclusive** | +0.0050 | inconclusive |
| new | +0.0022 | [-0.0099, +0.0143] | [+0.0004, +0.0040] | **inconclusive** | +0.0012 | no effect |
| low_history | -0.0024 | [-0.0168, +0.0121] | [-0.0093, +0.0053] | **inconclusive** | +0.0006 | inconclusive |

## F1: B_jepa_ft_frac10_min50 − A_scratch_frac10_min50 (tgbl-wiki-v2)

Seeds: [5, 6, 7, 8, 9] (5).

| group | test diff | test t | test boot | **test label** | val diff | val label |
|---|---|---|---|---|---|---|
| overall | -0.0070 | [-0.0266, +0.0126] | [-0.0148, +0.0008] | **inconclusive** | +0.0074 | inconclusive |
| repeated | -0.0085 | [-0.0304, +0.0135] | [-0.0173, +0.0003] | **inconclusive** | +0.0077 | inconclusive |
| new | +0.0053 | [-0.0072, +0.0179] | [+0.0022, +0.0086] | **inconclusive** | +0.0035 | inconclusive |
| low_history | -0.0067 | [-0.0238, +0.0104] | [-0.0158, +0.0022] | **inconclusive** | -0.0022 | inconclusive |

## F2: B_jepa_ft_var01 − A_scratch (tgbl-uci)

Seeds: [5, 6, 7] (3).

| group | test diff | test t | test boot | **test label** | val diff | val label |
|---|---|---|---|---|---|---|
| overall | -0.0027 | [-0.0262, +0.0209] | [-0.0049, -0.0005] | **inconclusive** | -0.0002 | no effect |
| repeated | -0.0036 | [-0.0296, +0.0223] | [-0.0063, -0.0010] | **inconclusive** | +0.0004 | no effect |
| new | -0.0002 | [-0.0180, +0.0176] | [-0.0022, +0.0017] | **inconclusive** | -0.0011 | no effect |
| low_history | -0.0009 | [-0.0536, +0.0518] | [-0.0082, +0.0061] | **inconclusive** | +0.0015 | inconclusive |

## F2: B_jepa_ft_var01 − B_jepa_ft (tgbl-uci)

Seeds: [5, 6, 7] (3).

| group | test diff | test t | test boot | **test label** | val diff | val label |
|---|---|---|---|---|---|---|
| overall | -0.0051 | [-0.0311, +0.0208] | [-0.0095, -0.0007] | **inconclusive** | -0.0038 | inconclusive |
| repeated | -0.0049 | [-0.0299, +0.0202] | [-0.0101, +0.0006] | **inconclusive** | -0.0044 | inconclusive |
| new | -0.0058 | [-0.0341, +0.0225] | [-0.0086, -0.0030] | **inconclusive** | -0.0028 | inconclusive |
| low_history | -0.0018 | [-0.0308, +0.0272] | [-0.0096, +0.0064] | **inconclusive** | +0.0012 | inconclusive |

## F2: B_jepa_ft_var01 − A_scratch (tgbl-wiki-v2)

Seeds: [5, 6] (2).

| group | test diff | test t | test boot | **test label** | val diff | val label |
|---|---|---|---|---|---|---|
| overall | +0.0532 | [-0.1154, +0.2218] | [+0.0423, +0.0633] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |
| repeated | +0.0610 | [-0.1390, +0.2611] | [+0.0491, +0.0721] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |
| new | -0.0118 | [-0.1039, +0.0803] | [-0.0215, -0.0029] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |
| low_history | +0.0300 | [-0.0681, +0.1282] | [+0.0164, +0.0433] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |

## F2: B_jepa_ft_var01 − B_jepa_ft (tgbl-wiki-v2)

Seeds: [5, 6] (2).

| group | test diff | test t | test boot | **test label** | val diff | val label |
|---|---|---|---|---|---|---|
| overall | +0.0036 | [-0.1150, +0.1222] | [-0.0063, +0.0127] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |
| repeated | +0.0047 | [-0.1455, +0.1549] | [-0.0064, +0.0148] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |
| new | -0.0058 | [-0.1494, +0.1378] | [-0.0131, +0.0011] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |
| low_history | -0.0047 | [-0.1349, +0.1255] | [-0.0139, +0.0047] | **pilot** | – |   runs_colab/tgbl-wiki-v2/B_jepa_ft_var01/seed7: state running |

## F3: B_jepa_ft_pt60 − A_scratch (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_pt60: [], A_scratch: [5, 6, 7, 8, 9])

## F3: B_jepa_ft_pt60 − B_jepa_ft (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_pt60: [], B_jepa_ft: [5, 6, 7, 8, 9])

## F3: B_jepa_ft_h1 − A_scratch (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_h1: [], A_scratch: [5, 6, 7, 8, 9])

## F3: B_jepa_ft_h1 − B_jepa_ft (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_h1: [], B_jepa_ft: [5, 6, 7, 8, 9])

## F3: B_jepa_ft_predmlp − A_scratch (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_predmlp: [], A_scratch: [5, 6, 7, 8, 9])

## F3: B_jepa_ft_predmlp − B_jepa_ft (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_predmlp: [], B_jepa_ft: [5, 6, 7, 8, 9])

## F4: B_jepa_ft_ema − A_scratch (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_ema: [], A_scratch: [5, 6, 7, 8, 9])

## F4: B_jepa_ft_ema − B_jepa_ft (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (B_jepa_ft_ema: [], B_jepa_ft: [5, 6, 7, 8, 9])

## F5a: A_scratch_paths − A_scratch (tgbl-wiki-v2)

not available: stats.py: error: tgbl-wiki-v2 test: no seeds in common (A_scratch_paths: [], A_scratch: [5, 6, 7, 8, 9])

## F5b: A_scratch_paths − A_scratch (GoogleLocal)

not available: stats.py: error: GoogleLocal test: no seeds in common (A_scratch_paths: [], A_scratch: [])

## F5b: D_cpc_ft_paths − D_cpc_ft (GoogleLocal)

not available: stats.py: error: GoogleLocal test: no seeds in common (D_cpc_ft_paths: [], D_cpc_ft: [])

## F5b: D_cpc_ft_paths − A_scratch_paths (GoogleLocal)

not available: stats.py: error: GoogleLocal test: no seeds in common (D_cpc_ft_paths: [], A_scratch_paths: [])

## F5b: D_cpc_ft − A_scratch (GoogleLocal)

not available: stats.py: error: GoogleLocal test: no seeds in common (D_cpc_ft: [], A_scratch: [])

## F0: Colab vs round 2 (test MRR means, descriptive; never paired)

| dataset | setup | group | Colab (seeds) | round 2 |
|---|---|---|---|---|
| tgbl-wiki-v2 | A_scratch | overall | 0.4570 (5) | 0.4432 |
| tgbl-wiki-v2 | A_scratch | repeated | 0.5004 (5) | 0.4850 |
| tgbl-wiki-v2 | A_scratch | new | 0.0972 (5) | 0.0970 |
| tgbl-wiki-v2 | A_scratch | low_history | 0.2457 (5) | 0.2407 |
| tgbl-wiki-v2 | B_jepa_ft | overall | 0.4939 (5) | 0.4935 |
| tgbl-wiki-v2 | B_jepa_ft | repeated | 0.5427 (5) | 0.5427 |
| tgbl-wiki-v2 | B_jepa_ft | new | 0.0890 (5) | 0.0861 |
| tgbl-wiki-v2 | B_jepa_ft | low_history | 0.2707 (5) | 0.2640 |
| tgbl-uci | A_scratch | overall | 0.2270 (5) | 0.2301 |
| tgbl-uci | A_scratch | repeated | 0.2869 (5) | 0.2899 |
| tgbl-uci | A_scratch | new | 0.0782 (5) | 0.0815 |
| tgbl-uci | A_scratch | low_history | 0.1712 (5) | 0.1739 |
| tgbl-uci | B_jepa_ft | overall | 0.2258 (5) | 0.2268 |
| tgbl-uci | B_jepa_ft | repeated | 0.2844 (5) | 0.2852 |
| tgbl-uci | B_jepa_ft | new | 0.0804 (5) | 0.0819 |
| tgbl-uci | B_jepa_ft | low_history | 0.1688 (5) | 0.1663 |
| GoogleLocal | A_scratch | overall | – | 0.4215 |
| GoogleLocal | A_scratch | low_history | – | 0.2722 |
| GoogleLocal | D_cpc_ft | overall | – | 0.4373 |
| GoogleLocal | D_cpc_ft | low_history | – | 0.3061 |

## F2: collapse metrics at the last pretraining epoch

| dataset | setup | seed | ctx RankMe start | ctx RankMe end | per-dim std | mean cos | target RankMe | epoch |
|---|---|---|---|---|---|---|---|---|
| tgbl-uci | pretrain_jepa | seed5 | 92.977 | 50.699 | 0.707 | 0.290 | 43.627 | 30 |
| tgbl-uci | pretrain_jepa | seed6 | 95.450 | 51.940 | 0.654 | 0.412 | 44.059 | 30 |
| tgbl-uci | pretrain_jepa | seed7 | 94.525 | 62.580 | 0.726 | 0.262 | 53.998 | 30 |
| tgbl-uci | pretrain_jepa | seed8 | 94.002 | 52.230 | 0.725 | 0.216 | 44.177 | 30 |
| tgbl-uci | pretrain_jepa | seed9 | 95.463 | 78.511 | 0.680 | 0.361 | 69.690 | 30 |
| tgbl-uci | pretrain_jepa_var01 | seed5 | 92.977 | 21.063 | 1.043 | 0.001 | 19.552 | 30 |
| tgbl-uci | pretrain_jepa_var01 | seed6 | 95.450 | 16.765 | 1.041 | 0.005 | 16.418 | 30 |
| tgbl-uci | pretrain_jepa_var01 | seed7 | 94.525 | 35.003 | 1.048 | 0.003 | 32.232 | 30 |
| tgbl-uci | pretrain_jepa_var01 | seed8 | 94.002 | 24.066 | 1.045 | 0.001 | 22.254 | 30 |
| tgbl-wiki-v2 | pretrain_jepa | seed5 | 102.518 | 133.700 | 0.855 | 0.086 | 133.401 | 30 |
| tgbl-wiki-v2 | pretrain_jepa | seed6 | 104.264 | 133.928 | 0.857 | 0.082 | 133.647 | 30 |
| tgbl-wiki-v2 | pretrain_jepa | seed7 | 100.171 | 133.075 | 0.850 | 0.093 | 132.747 | 30 |
| tgbl-wiki-v2 | pretrain_jepa | seed8 | 103.511 | 133.968 | 0.858 | 0.082 | 133.682 | 30 |
| tgbl-wiki-v2 | pretrain_jepa | seed9 | 100.089 | 134.079 | 0.844 | 0.092 | 133.784 | 30 |
| tgbl-wiki-v2 | pretrain_jepa_var01 | seed5 | 102.518 | 119.768 | 1.102 | 0.008 | 119.052 | 30 |
| tgbl-wiki-v2 | pretrain_jepa_var01 | seed6 | 104.264 | 119.915 | 1.103 | 0.008 | 119.221 | 30 |
| tgbl-wiki-v2 | pretrain_jepa_var01 | seed7 | 100.171 | 118.154 | 1.101 | 0.006 | 117.303 | 30 |
| tgbl-wiki-v2 | pretrain_jepa_var01 | seed8 | 103.511 | 119.593 | 1.104 | 0.006 | 118.812 | 27 |
