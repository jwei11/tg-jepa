# TG-JEPA, round 2: final report

**Verdict: the hypothesis is not supported.** Self-supervised JEPA pretraining of the history encoder does not
improve future link prediction on new pairs or on low-history sources. On **GoogleLocal**, the one benchmark where
every test event is a new pair (43,546 events), JEPA pretraining followed by fine-tuning (B) is *worse* than training
the same model from scratch (A): test MRR 0.400 vs 0.422, B − A −0.021 with both 95% intervals below 0 (pre-registered
label "worse"); on its low-history sources the difference is −0.003 (inconclusive). On **tgbl-wiki-v2** pretraining
raises overall MRR by +0.050, but on repeated pairs and low-history sources, not on new pairs (−0.011), and three
quarters of the gain is extra training: A trained for as many epochs as pretraining plus fine-tuning (A_long) leaves
B − A_long at +0.013. On **tgbl-uci** there is no effect. After Holm correction over the 6 primary tests none reaches
p < 0.05 (smallest: wiki low-history, Holm p 0.093). Because no test is labelled supported, the pre-registered
question whether an effect is specific to JEPA does not arise. Descriptively, the CPC/InfoNCE control (same anchors,
targets and predictor, only the loss differs) matches JEPA on wiki and beats it on GoogleLocal (B − D −0.037 on new
pairs, −0.036 on low-history, both intervals below 0); it is the only pretraining that improves on A there (+0.016
on new pairs, +0.034 on low-history, both intervals above 0; secondary, uncorrected).

All numbers below come from runs at one frozen code commit, `c669e8a4b895a93ae9ff4f26dc47507886a96aac` (the last
commit touching `CODE_PATHS` in `scripts/run_plan.py`), 5 seeds (0–4), default hyperparameters, and are checked by
`collect_report.py --code-commit` (single-commit check passed on every dataset). "Both intervals" means the per-seed
paired 95% t-interval (df = 4) **and** the paired circular block-bootstrap 95% interval over events in time order
(10,000 resamples, blocks of 500 events, seed 0), as pre-registered in `HANDOFF.md` section 4. MRR is against each
benchmark's official negatives, on test unless stated. Groups: **new** = the unordered pair never interacted before,
**low-history** = the source has fewer than 5 earlier events, **repeated** = not new.

## 1. Verdict table (6 primary tests, B − A on test)

| dataset | test | B - A | boot 95% | t 95% | boot p | t p | Holm p | guard (repeated) | B - A_long | B - A_long boot 95% | B - A_long t 95% | label |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tgbl-wiki-v2 | H-new (new) | -0.0109 | [-0.0180, -0.0043] | [-0.0236, +0.0019] | 0.0002 | 0.0773 | 0.3092 | met (boot lo +0.0468, t lo +0.0494) | +0.0084 | [+0.0040, +0.0129] | [-0.0015, +0.0183] | inconclusive |
| tgbl-wiki-v2 | H-low (low_history) | +0.0233 | [+0.0125, +0.0342] | [+0.0073, +0.0394] | 0.0002 | 0.0155 | 0.0932 | met (boot lo +0.0468, t lo +0.0494) | +0.0124 | [+0.0039, +0.0213] | [+0.0084, +0.0163] | inconclusive |
| tgbl-uci | H-new (new) | +0.0004 | [-0.0023, +0.0031] | [-0.0087, +0.0095] | 0.7689 | 0.9056 | 1.0000 | not met (boot lo -0.0084, t lo -0.0208) | +0.0020 | [-0.0003, +0.0045] | [-0.0092, +0.0132] | no effect |
| tgbl-uci | H-low (low_history) | -0.0075 | [-0.0123, -0.0028] | [-0.0166, +0.0015] | 0.0026 | 0.0817 | 0.3092 | not met (boot lo -0.0084, t lo -0.0208) | -0.0059 | [-0.0106, -0.0010] | [-0.0162, +0.0043] | inconclusive |
| GoogleLocal | H-new (new) | -0.0212 | [-0.0235, -0.0189] | [-0.0378, -0.0046] | 0.0002 | 0.0240 | 0.1199 | n/a (no repeated pairs) | not run | - | - | worse |
| GoogleLocal | H-low (low_history) | -0.0025 | [-0.0068, +0.0020] | [-0.0328, +0.0279] | 0.2772 | 0.8337 | 1.0000 | n/a (no repeated pairs) | not run | - | - | inconclusive |

Each row: B − A on test with the bootstrap and t-intervals and their p-values; Holm p over the 6 tests (p per test =
max(bootstrap p, t p)); the guard (lower ends of both B − A intervals on repeated pairs above −0.01; n/a on GoogleLocal,
which has no repeated pairs); B − A_long with both intervals; the label (first rule that applies: supported / not
robust / worse / no effect / inconclusive).

- **H-new** takes GoogleLocal's label: **worse**. Weak evidence beside it: wiki inconclusive (−0.011), uci no effect.
- **H-low**: **not supported** (supported on no dataset; inconclusive on all three).
- **Research hypothesis: not supported.** JEPA specificity: not applicable (no supported test).
- GoogleLocal A_long was **not run**, as section 5e prescribes: B − A's bootstrap interval is not above 0 on overall
  ([−0.024, −0.019]) or low-history ([−0.007, +0.002]), so A_long could not change a GoogleLocal label.
- Wiki low-history passes the guard and compute matching (B − A_long both intervals above 0) but not the Holm step
  (p = max(0.0002, 0.0155) = 0.0155, Holm 0.093), hence inconclusive rather than supported.

## 2. Results per dataset

Setups: A `A_scratch` (supervised from scratch), A_long (A trained for N = pretraining epochs + B's median epochs,
early stopping blocked before N), B `B_jepa_ft` (JEPA pretraining, fine-tune all), C `C_jepa_frozen` (JEPA, frozen
encoder), D `D_cpc_ft` (CPC/InfoNCE pretraining, fine-tune all), `*_pairfeats` (3 pair co-occurrence counts in the
scorer), `*_frac10` (10% of the supervised positives). Each dataset ran on one GPU model (section 7). Full generated
tables (all setups, test / val / val outside the early-stopping subsample, paired tables, run table):
`docs/final_report_tables.md`.

### 2.1 tgbl-wiki-v2 (H100; edge features on, 172-dim)

Test MRR, mean ± 95% t-CI half-width over 5 seeds (events: 23,621; 21,077 repeated, 2,544 new, 2,493 low-history):

| setup | overall | repeated | new | low-history | epochs run |
|---|---|---|---|---|---|
| A_scratch | 0.4432 ± 0.0096 | 0.4850 ± 0.0111 | 0.0970 ± 0.0067 | 0.2407 ± 0.0158 | 22, 18, 14, 25, 30 |
| A_long (N = 59) | 0.4807 ± 0.0074 | 0.5293 ± 0.0094 | 0.0777 ± 0.0132 | 0.2517 ± 0.0084 | 59 × 5 |
| B_jepa_ft | 0.4935 ± 0.0112 | 0.5427 ± 0.0133 | 0.0861 ± 0.0152 | 0.2640 ± 0.0063 | 23, 42, 24, 29, 49 |
| C_jepa_frozen | 0.4446 ± 0.0109 | 0.4919 ± 0.0121 | 0.0529 ± 0.0070 | 0.1961 ± 0.0074 | 39, 19, 43, 36, 50 |
| D_cpc_ft | 0.4821 ± 0.0272 | 0.5290 ± 0.0305 | 0.0939 ± 0.0084 | 0.2689 ± 0.0167 | 47, 35, 32, 39, 23 |
| A_scratch_pairfeats | 0.8020 ± 0.0025 | 0.8892 ± 0.0030 | 0.0796 ± 0.0017 | 0.4225 ± 0.0275 | 8, 9, 10, 8, 8 |
| B_jepa_ft_pairfeats | 0.7987 ± 0.0031 | 0.8855 ± 0.0032 | 0.0798 ± 0.0044 | 0.4153 ± 0.0182 | 10, 9, 8, 9, 8 |
| C_jepa_frozen_pairfeats | 0.7741 ± 0.0017 | 0.8633 ± 0.0012 | 0.0350 ± 0.0061 | 0.4632 ± 0.0082 | 13, 16, 22, 13, 18 |
| D_cpc_ft_pairfeats | 0.8005 ± 0.0013 | 0.8877 ± 0.0018 | 0.0777 ± 0.0081 | 0.4161 ± 0.0174 | 10, 8, 8, 8, 9 |
| EdgeBank ∞ / tw | 0.5250 / 0.6440 | 0.5881 / 0.7214 | 0.0020 / 0.0020 | 0.4281 / 0.3867 | – |

- **B − A** is +0.050 overall, carried by repeated pairs (+0.058) and low-history sources (+0.023, both intervals
  above 0). On new pairs it is −0.011 (t [−0.024, +0.002], bootstrap [−0.018, −0.004]).
- **Most of B's gain is extra training.** A_long (59 epochs, best epochs 48–59) reaches 0.481; B − A_long is +0.013
  overall. On low-history B − A_long is +0.012 with both intervals above 0 (t [+0.008, +0.016], bootstrap
  [+0.004, +0.021]); on new pairs +0.008 (t [−0.002, +0.018]).
- **Not specific to JEPA.** B − D: +0.011 overall (t [−0.026, +0.049]), −0.005 on low-history (t [−0.027, +0.017]).
  D − A is +0.039 overall.
- **With pair features the gain is gone** (B_pf − A_pf −0.003 overall); A with pair features matches published
  DyGFormer (0.802 vs 0.798 ± 0.004).
- Published (TGB leaderboard, tgbl-wiki-v2 test; ± = SD over runs): DyGFormer 0.798 ± 0.004, TGN 0.396 ± 0.060,
  EdgeBank tw / ∞ 0.571 / 0.495 (TGB protocol, batch 200; ours: `--bs 200` gives exactly 0.5710 / 0.4947).

### 2.2 tgbl-uci (A40; edge feature off: uci's `msg` is the event index)

Test MRR (events: 8,976; 6,399 repeated, 2,577 new, 430 low-history):

| setup | overall | repeated | new | low-history | epochs run |
|---|---|---|---|---|---|
| A_scratch | 0.2301 ± 0.0084 | 0.2899 ± 0.0100 | 0.0815 ± 0.0056 | 0.1739 ± 0.0075 | 15, 21, 16, 16, 9 |
| A_long (N = 47) | 0.2287 ± 0.0080 | 0.2887 ± 0.0096 | 0.0798 ± 0.0054 | 0.1723 ± 0.0076 | 47 × 5 |
| B_jepa_ft | 0.2268 ± 0.0146 | 0.2852 ± 0.0177 | 0.0819 ± 0.0103 | 0.1663 ± 0.0081 | 20, 24, 12, 15, 17 |
| C_jepa_frozen | 0.1622 ± 0.0140 | 0.1987 ± 0.0188 | 0.0716 ± 0.0050 | 0.1088 ± 0.0139 | 50, 34, 48, 50, 50 |
| D_cpc_ft | 0.2175 ± 0.0150 | 0.2744 ± 0.0171 | 0.0760 ± 0.0108 | 0.1583 ± 0.0134 | 18, 19, 8, 17, 16 |
| A_scratch_pairfeats | 0.4450 ± 0.0040 | 0.6079 ± 0.0042 | 0.0405 ± 0.0039 | 0.3227 ± 0.0052 | 15, 17, 15, 14, 14 |
| B_jepa_ft_pairfeats | 0.4437 ± 0.0051 | 0.6054 ± 0.0057 | 0.0421 ± 0.0044 | 0.3201 ± 0.0070 | 13, 14, 13, 15, 13 |
| EdgeBank ∞ / tw | 0.1084 / 0.3234 | 0.1513 / 0.4528 | 0.0019 / 0.0020 | 0.2888 / 0.2497 | – |

- **No gain anywhere.** B − A: −0.003 overall, +0.0004 on new pairs (t [−0.009, +0.010], bootstrap
  [−0.002, +0.003]: inside ±0.01, "no effect"), −0.008 on low-history (t [−0.017, +0.002], bootstrap
  [−0.012, −0.003]). A_long equals A (0.229); B − A_long ≈ 0 in every group.
- JEPA pretraining partly collapses on uci again (section 4); CPC does not, yet D is not better than A (−0.013).
- uci has no official leaderboard. EdgeBank: ours 0.1084 / 0.3234 (strict time); TGB protocol `--bs 1` 0.1086 /
  0.3240 matches Qarkaxhija & Scholtes 2026 (arXiv:2609.35364v1, Tables 1 and 5) exactly. The only published
  learned-model number (TGTalker, arXiv:2506.05393v1, Table 3: TGN 0.051 ± 0.011) uses other negatives and is not
  comparable.

### 2.3 GoogleLocal (TGB-Seq; L40S; no edge features)

Test MRR (43,546 events, **all new pairs**, 0 repeated, 4,933 low-history: as expected; overall = new):

| setup | overall = new | low-history | epochs run | wall min (median) |
|---|---|---|---|---|
| A_scratch | 0.4215 ± 0.0127 | 0.2722 ± 0.0226 | 40, 33, 50, 50, 42 | 121 |
| B_jepa_ft | 0.4004 ± 0.0048 | 0.2697 ± 0.0093 | 41, 46, 36, 30, 38 | 109 |
| D_cpc_ft | 0.4373 ± 0.0054 | 0.3061 ± 0.0152 | 25, 27, 30, 21, 14 | 74 |
| EdgeBank ∞ / tw | 0.0196 / 0.0196 | 0.0196 / 0.0196 | – | – |

- **B − A = −0.021** on new pairs (t [−0.038, −0.005], bootstrap [−0.024, −0.019]); negative on all 5 seeds and in
  all 10 test time bins (−0.016 to −0.028). Low-history: −0.003 (t [−0.033, +0.028], bootstrap [−0.007, +0.002]).
- **CPC helps, JEPA does not**: D − A +0.016 on new pairs (t [+0.003, +0.029], bootstrap [+0.013, +0.018]) and +0.034
  on low-history (t [+0.010, +0.058], bootstrap [+0.029, +0.039]); B − D −0.037 / −0.036 (both intervals below 0).
- Validation (events outside the early-stopping subsample) gives the same order: A 0.462, B 0.444, D 0.477.
- A reached the 50-epoch cap on seeds 2 and 3 (still improving), so A is if anything undertrained; this can only
  make B − A more negative.
- Pretraining took 124–140 min per run, fine-tuning 40–144 min (L40S); peak GPU memory 7.3 GB, RSS 3.2 GB.
- Published (TGB-Seq, Yi et al., ICLR 2025, Table 3; leaderboard; test MRR, 3 seeds): TGN 54.13 ± 1.97%, JODIE
  41.86%, GraphMixer 21.31 ± 0.14%, DyGFormer 18.39 ± 0.02%, EdgeBank 1.96% (= ours, 1/51), best overall SGNN-HN
  62.88%. Ours: A 42.2%, D 43.7%, above DyGFormer and GraphMixer, below TGN. Same 100 official negatives and tie rule;
  their models are tuned and selected on val AP/AUC with batch-level history, ours untuned and selected on val MRR
  (details: `docs/published_googlelocal.md`).

## 3. Secondary results

Pre-registered secondary comparisons on test, all events (claimed only if both intervals exclude 0; no multiplicity
correction). GoogleLocal C and all GoogleLocal A_long comparisons were not run
(C is optional, A_long was not triggered). Pair-feature rows are exploratory.

Differences X - Y on test (all events): full-sample difference, t = per-seed paired 95% t-interval, b = paired circular block-bootstrap 95% interval (blocks of 500 events). **Bold**: both intervals exclude 0.

**tgbl-wiki-v2**

| comparison | seeds | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 | **+0.0503 t[+0.0429, +0.0577] b[+0.0405, +0.0599]** | **+0.0577 t[+0.0494, +0.0660] b[+0.0468, +0.0684]** | -0.0109 t[-0.0236, +0.0019] b[-0.0180, -0.0043] | **+0.0233 t[+0.0073, +0.0394] b[+0.0125, +0.0342]** |
| B_jepa_ft - A_long | 5 | **+0.0129 t[+0.0014, +0.0243] b[+0.0060, +0.0197]** | +0.0134 t[-0.0001, +0.0269] b[+0.0058, +0.0209] | +0.0084 t[-0.0015, +0.0183] b[+0.0040, +0.0129] | **+0.0124 t[+0.0084, +0.0163] b[+0.0039, +0.0213]** |
| B_jepa_ft - D_cpc_ft | 5 | +0.0114 t[-0.0260, +0.0488] b[+0.0068, +0.0162] | +0.0137 t[-0.0290, +0.0564] b[+0.0088, +0.0188] | -0.0078 t[-0.0311, +0.0155] b[-0.0126, -0.0034] | -0.0049 t[-0.0272, +0.0174] b[-0.0127, +0.0029] |
| D_cpc_ft - A_scratch | 5 | **+0.0389 t[+0.0028, +0.0750] b[+0.0310, +0.0465]** | **+0.0440 t[+0.0033, +0.0847] b[+0.0351, +0.0525]** | -0.0031 t[-0.0168, +0.0106] b[-0.0084, +0.0022] | **+0.0283 t[+0.0002, +0.0563] b[+0.0210, +0.0353]** |
| D_cpc_ft - A_long | 5 | +0.0015 t[-0.0261, +0.0291] b[-0.0045, +0.0073] | -0.0003 t[-0.0320, +0.0314] b[-0.0068, +0.0060] | +0.0162 t[-0.0045, +0.0369] b[+0.0108, +0.0218] | +0.0173 t[-0.0066, +0.0411] b[+0.0102, +0.0244] |
| C_jepa_frozen - A_scratch | 5 | +0.0014 t[-0.0066, +0.0094] b[-0.0153, +0.0177] | +0.0069 t[-0.0027, +0.0164] b[-0.0114, +0.0249] | **-0.0441 t[-0.0575, -0.0306] b[-0.0604, -0.0304]** | **-0.0446 t[-0.0653, -0.0238] b[-0.0722, -0.0179]** |
| B_jepa_ft_frac10 - A_scratch_frac10 | 5 | **+0.1407 t[+0.1277, +0.1538] b[+0.1299, +0.1510]** | **+0.1613 t[+0.1461, +0.1764] b[+0.1495, +0.1724]** | **-0.0292 t[-0.0393, -0.0192] b[-0.0518, -0.0114]** | **+0.0283 t[+0.0214, +0.0352] b[+0.0072, +0.0467]** |
| D_cpc_ft_frac10 - A_scratch_frac10 | 5 | **+0.0938 t[+0.0233, +0.1644] b[+0.0861, +0.1011]** | **+0.1085 t[+0.0273, +0.1897] b[+0.1006, +0.1161]** | **-0.0277 t[-0.0460, -0.0094] b[-0.0469, -0.0129]** | +0.0168 t[-0.0003, +0.0339] b[-0.0001, +0.0313] |
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 | **-0.0033 t[-0.0066, -0.0000] b[-0.0042, -0.0024]** | -0.0037 t[-0.0076, +0.0001] b[-0.0047, -0.0028] | +0.0002 t[-0.0057, +0.0062] b[-0.0021, +0.0025] | -0.0072 t[-0.0395, +0.0251] b[-0.0110, -0.0033] |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 | **-0.0279 t[-0.0296, -0.0262] b[-0.0324, -0.0237]** | **-0.0259 t[-0.0280, -0.0237] b[-0.0297, -0.0222]** | **-0.0447 t[-0.0524, -0.0369] b[-0.0604, -0.0311]** | **+0.0407 t[+0.0167, +0.0647] b[+0.0255, +0.0551]** |

**tgbl-uci**

| comparison | seeds | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 | -0.0032 t[-0.0151, +0.0087] b[-0.0061, -0.0004] | -0.0047 t[-0.0208, +0.0114] b[-0.0084, -0.0010] | +0.0004 t[-0.0087, +0.0095] b[-0.0023, +0.0031] | -0.0075 t[-0.0166, +0.0015] b[-0.0123, -0.0028] |
| B_jepa_ft - A_long | 5 | -0.0019 t[-0.0170, +0.0133] b[-0.0046, +0.0009] | -0.0034 t[-0.0224, +0.0155] b[-0.0070, +0.0003] | +0.0020 t[-0.0092, +0.0132] b[-0.0003, +0.0045] | -0.0059 t[-0.0162, +0.0043] b[-0.0106, -0.0010] |
| B_jepa_ft - D_cpc_ft | 5 | +0.0094 t[-0.0011, +0.0199] b[+0.0045, +0.0147] | +0.0108 t[-0.0036, +0.0252] b[+0.0044, +0.0177] | **+0.0058 t[+0.0037, +0.0080] b[+0.0034, +0.0084]** | +0.0080 t[-0.0009, +0.0168] b[+0.0017, +0.0147] |
| D_cpc_ft - A_scratch | 5 | -0.0126 t[-0.0268, +0.0016] b[-0.0182, -0.0069] | -0.0155 t[-0.0323, +0.0013] b[-0.0223, -0.0085] | -0.0054 t[-0.0156, +0.0048] b[-0.0086, -0.0024] | **-0.0155 t[-0.0256, -0.0055] b[-0.0227, -0.0085]** |
| D_cpc_ft - A_long | 5 | -0.0112 t[-0.0276, +0.0051] b[-0.0163, -0.0060] | -0.0142 t[-0.0329, +0.0044] b[-0.0204, -0.0077] | -0.0038 t[-0.0164, +0.0088] b[-0.0063, -0.0015] | **-0.0139 t[-0.0277, -0.0001] b[-0.0208, -0.0071]** |
| C_jepa_frozen - A_scratch | 5 | **-0.0678 t[-0.0796, -0.0561] b[-0.0771, -0.0580]** | **-0.0912 t[-0.1082, -0.0741] b[-0.1008, -0.0810]** | **-0.0099 t[-0.0142, -0.0055] b[-0.0174, -0.0014]** | **-0.0651 t[-0.0849, -0.0454] b[-0.0811, -0.0495]** |
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 | -0.0013 t[-0.0078, +0.0051] b[-0.0025, -0.0000] | -0.0025 t[-0.0099, +0.0048] b[-0.0041, -0.0008] | +0.0016 t[-0.0033, +0.0065] b[+0.0002, +0.0031] | -0.0026 t[-0.0071, +0.0019] b[-0.0076, +0.0022] |

**GoogleLocal**

| comparison | seeds | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 | **-0.0212 t[-0.0378, -0.0046] b[-0.0235, -0.0189]** | n/a | **-0.0212 t[-0.0378, -0.0046] b[-0.0235, -0.0189]** | -0.0025 t[-0.0328, +0.0279] b[-0.0068, +0.0020] |
| B_jepa_ft - D_cpc_ft | 5 | **-0.0369 t[-0.0422, -0.0316] b[-0.0392, -0.0346]** | n/a | **-0.0369 t[-0.0422, -0.0316] b[-0.0392, -0.0346]** | **-0.0364 t[-0.0515, -0.0213] b[-0.0411, -0.0315]** |
| D_cpc_ft - A_scratch | 5 | **+0.0157 t[+0.0025, +0.0290] b[+0.0131, +0.0183]** | n/a | **+0.0157 t[+0.0025, +0.0290] b[+0.0131, +0.0183]** | **+0.0339 t[+0.0099, +0.0579] b[+0.0285, +0.0391]** |

## 4. Pretraining collapse metrics (final epoch)

Context RankMe at initialisation → minimum (epoch) → final epoch; mean per-dim std and mean pairwise cosine at the
final epoch; ranges over the 5 seeds (per-run values in `docs/final_report_tables.md`):

| dataset | pretraining | ctx RankMe init | minimum (epoch) | final | ctx std | ctx mean cos | epochs |
|---|---|---|---|---|---|---|---|
| tgbl-wiki-v2 | JEPA | 100.8–103.8 | 54.3–64.4 (1) | 133.8–134.2 | 0.850–0.859 | 0.078–0.090 | 30/30 |
| tgbl-wiki-v2 | CPC | 100.8–103.8 | 110.5–112.6 (1) | 134.5–134.9 | 0.835–0.839 | 0.057–0.059 | 30/30 |
| tgbl-uci | JEPA | 90.2–96.3 | 35.9–41.3 (7–10) | **56.5–72.3** | 0.613–0.755 | **0.206–0.502** | 30/30 |
| tgbl-uci | CPC | 90.2–96.3 | 93.4–96.5 (1) | 124.1–125.0 | 0.660–0.669 | 0.062–0.070 | 30/30 |
| GoogleLocal | JEPA | 93.0–98.5 | 29.3–39.5 (1) | 108.7–114.8 | 0.538–0.592 | 0.173–0.218 | 30/30 |
| GoogleLocal | CPC | 93.0–98.5 | 93.7–97.3 (1) | 125.4–127.2 | 0.443–0.481 | 0.211–0.237 | 30/30 |

Same patterns as round 1: JEPA's RankMe dips sharply after epoch 1 and recovers on wiki and GoogleLocal; on uci JEPA
partly collapses (final RankMe below its initial value, mean cosine up to 0.50), CPC never does. The optional uci
`pretrain.var_weight=0.1` rerun was not run.

## 5. Exploratory

- **Why validation overstated the gain on wiki.** B − A is +0.088 on val and +0.050 on test. It is *not* selection
  bias: on the val events outside the 2,000-event early-stopping subsample it is +0.089. The time bins show a period
  effect: on val (outside the subsample) B − A is positive in all 10 bins (+0.05 to +0.15); on test it is positive in all 10 bins too but smaller (+0.014 to +0.078; new pairs negative in all 10 bins, −0.003 to −0.034). The gain shrinks from val to test across the board rather than in one period, i.e. val (the period right after training) favours B more than the later test period.
- **Pair features.** They lift A from 0.443 to 0.802 on wiki and from 0.230 to 0.445 on uci and remove every
  pretraining gain (B_pf − A_pf −0.003 on wiki, −0.001 on uci). As in round 1, the frozen JEPA encoder with pair
  features is best on wiki low-history (C_pf 0.463 vs B_pf 0.415).
- **A is undertrained on wiki.** A_long's best epochs are 48–59 of 59 (A stops at 14–30 by patience): longer
  supervised training alone gives +0.037 overall.
- **10% labels on wiki** (secondary, section 3): B_frac10 − A_frac10 +0.141 overall, +0.028 low-history, −0.029 new
  pairs; B_frac10 ran into the 50-epoch cap on every seed (D_frac10 on 4 of 5), so these runs are capped by
  `train.epochs`, not by early stopping.

## 6. Figures

- `docs/figures/b_minus_a_test.png`: B − A on test per group and dataset; dot = difference, thick bar = bootstrap
  95%, thin line = t 95%, grey band = ±0.01.
- `docs/figures/time_bins_b_minus_a.png` (exploratory): B − A in 10 equal-count time bins, wiki val (outside the
  early-stopping subsample) and test, GoogleLocal test.
- Made by `scripts/plot_report.py` from the JSONs in `docs/stats/` (`scripts/stats.py`, `scripts/time_bins.py`);
  tables by `scripts/report_tables.py` and `scripts/collect_report.py`.

## 7. Environment and validity

- Cluster: Stanford Sherlock (CentOS 7, Slurm), partitions `owners` (preemptible, requeue) and `gpu`; 1 GPU, 4 CPUs,
  16–24 GB RAM per runner job; runs driven by `scripts/run_plan.py` (one run per GPU, dependencies, skip-if-done,
  resume after preemption).
- GPU per dataset (one model per dataset, so every paired comparison shares hardware): tgbl-wiki-v2 NVIDIA H100 80GB
  HBM3 (70 learned runs), tgbl-uci NVIDIA A40 (55), GoogleLocal NVIDIA L40S (25 learned runs); EdgeBank gates on L40S / CPU.
  Driver 550.163.01 (CUDA 12.4) everywhere.
- Software: CPython 3.10.17 (uv-managed, inside the repo), torch 2.6.0+cu124, cuDNN 9.1.0, numpy 2.2.6, scipy 1.15.3,
  torch_geometric 2.8.1, py-tgb 2.3.0: the same versions as round 1 (`.cache/setup/freeze.txt`); pandas 2.3.3 built
  from source (no glibc-2.17 wheel), same version.
- Per-run wall-clock, GPU memory, RSS, resumes: run table in `docs/final_report_tables.md`
  (`python scripts/collect_report.py --runs runs --logs logs --code-commit c669e8a4b895`).
- Failures: none. Preemptions: 14 attempts were killed by preemption or by our own job reshuffle and resumed
  from their last finished epoch (listed in the tables file); one uci pretraining run was killed in its first epoch
  and restarted.
- Gates (section 5a): (1) EdgeBank: wiki `run_edgebank.py` 0.5250 / 0.6440 = `--bs 1`; `--bs 200` 0.4947 / 0.5710
  (val 0.5267 / 0.5997) = leaderboard; uci 0.1084 / 0.3234 (val 0.1143 / 0.2300) = round 1; uci TGB protocol
  `--bs 1` 0.1086 / 0.3240, `--bs 200` 0.0785 / 0.2216 = round 1; GoogleLocal 0.0196 both modes (= 1/51, expected).
  (2) wiki seed 0 on L40S: A 0.4453, A_pf 0.8024 (round 1: 0.4376, 0.7988; within 0.02). (3) collapse: section 4.
- Single-commit check: passed (every run dir at `c669e8a4b895`).

### Deviations from HANDOFF.md

1. **Resume after preemption** (section 5 says "no resume"): user decision. Jobs ran on the preemptible `owners`
   partition with requeue; an interrupted run continues after its last finished epoch from a full training state
   (weights, optimizer, scaler, LR schedule, all RNG states, early-stopping state, log). Tests show a resumed run is
   bit-identical to an uninterrupted one on CPU and sees the same negatives on GPU.
2. **One GPU model per dataset instead of one for the round**: owners had too few free L40S, so the user allowed any
   GPU; wiki ran on H100, uci on A40, GoogleLocal on L40S. Round 1 was all L40S. Paired comparisons never mix
   hardware.
3. **All blocks launched at once** (gates, 5b, 5c, and 5d together with 5e): the user chose speed; CHECK-IN 2 became a
   progress report. The gates were checked within minutes and passed.
4. **Negative redraws** (fix 3.1.3) use a second generator seeded from the run seed instead of `gen` (user decision):
   every non-colliding negative is identical to round 1's draw.
5. **Extra code changes, approved by the user before the freeze**: evaluation fails on non-finite scores (a NaN
   positive used to rank first), `edge_dim` recorded per run, event times saved in `groups_<split>.npz`.
6. **Tests**: four agents worked in parallel, so each commit got its targeted tests and the full suite ran before
   each batch of commits, not literally before every commit. The final code passes the full suite on CPU (210 + 2
   GPU-only skipped) and on an L40S (213 passed).
7. **Archive inside the repo folder** (`archive/`, git-ignored) instead of "a path outside the repo": the user asked
   that nothing be written outside the project folder.
8. **Statistics choices not fixed by section 4**: the reported difference is the full-sample estimate (equal to the
   per-seed mean difference); "val outside the selection subsample" is a filter on the full val timeline (same block
   starts as all-val); a NaN t-test p (no seed-to-seed variance) would count as p = 1 in Holm (did not occur).
9. The wiki gate-2 seed-0 runs ran on L40S; the results use the H100 reruns of the same runs.
10. **Optional runs** (GoogleLocal C; uci `pretrain.var_weight=0.1`) were not offered at CHECK-IN 2, which became a
    progress report; none was run, so GoogleLocal has no C − A.
11. The user approved starting GoogleLocal A_long early (as soon as N was fixed, before the trigger could be
    checked); it was never started, because the trigger failed once all B runs had finished.
12. GPU use: about 61 GPU-hours inside runs (GoogleLocal L40S ~47, wiki H100 ~6, uci A40 ~7.5), including attempts
    that were later resumed.

### What changed since round 1

Code: strict config keys (3.1.8), deterministic switch (3.1.6, off), TGB EdgeBank name (3.1.5), fail-fast early
stopping (3.1.4), val outside the selection subsample (3.1.2), training negatives never equal the positive (3.1.3),
`train.min_epochs` (3.2.1), non-finite-score guard, resume. Effect on the gate-2 seed-0 numbers (wiki test): A
0.4376 → 0.4453 (L40S) / 0.4342 (H100), A_pf 0.7988 → 0.8024 / 0.7990; 5-seed means A 0.4456 → 0.4432, A_pf 0.8009 →
0.8020, B 0.4943 → 0.4935; uci A 0.2318 → 0.2301, B 0.2242 → 0.2268. The conclusions of round 1 on wiki and uci are
unchanged; A_long is new and removes most of wiki's B − A gain.

## 8. Archive

`/scratch/users/maleeka/TG_JEPA/tg-jepa-lean/archive/round2_runs_logs_no_ckpt.tar.gz` (31 MB, 2,175 files, every run's
`metrics.json`, `config.yaml`, `rr_*.npy`, `groups_*.npz` and every attempt log/record; no checkpoints), made with
`tar --exclude='*.pt' --exclude='*.pt.tmp' -czf archive/round2_runs_logs_no_ckpt.tar.gz runs/ logs/`. It sits inside
the project folder (git-ignored) as the user asked. Every table here can be recomputed from it with
`scripts/collect_report.py`, `scripts/stats.py`, `scripts/time_bins.py` and `scripts/report_tables.py`; the stats
JSONs behind the report are committed in `docs/stats/`.
