# TG-JEPA experiment report: tgbl-wiki-v2 and tgbl-uci

Branch `experiments` (local only, not pushed). All compute and storage on Modal (Volume `tgjepa-store`: `runs/`,
`logs/`, `data/`, `reports/`, `archives/`). Every learned-model and pretraining number is from runs at code commit
`9874b7c` (tgbl-wiki-v2) or `4208591` (tgbl-uci; adds the `use_edge_feat` switch, section 5; wiki behaviour
unchanged) on one NVIDIA L40S per run (10 GPUs in parallel); the wiki EdgeBank gate runs ran at `7ae4904`, which
differs only by an unrelated dataset loader. Generated 2026-11-12.

**In short.** On tgbl-wiki-v2, pretraining (JEPA or CPC) raises test MRR by ~0.05, mostly on repeated pairs and
low-history sources, not on new pairs. On tgbl-uci, pretraining does not help at all. On neither dataset is the
effect specific to JEPA (CPC does the same), and with pair co-occurrence features pretraining adds nothing.

## 1. Answer to the question

### tgbl-wiki-v2

Groups: *repeated* = the unordered pair occurred strictly earlier (including earlier val/test events, streaming
setting); *new* = otherwise; *low-history* = the source has fewer than 5 strictly earlier events (overlaps both).
Paired test-MRR differences, one per seed (seeds 0–4), mean ± half-width of the 95% Student-t interval over the 5
differences (t₄ = 2.776). Validation in parentheses.

| comparison | new pairs | low-history | repeated | overall |
|---|---|---|---|---|
| B_jepa_ft − A_scratch | −0.0099 ± 0.0086 (val +0.0070 ± 0.0041) | +0.0317 ± 0.0112 (val +0.0609 ± 0.0134) | +0.0558 ± 0.0179 | +0.0488 ± 0.0160 (val +0.0849 ± 0.0077) |
| D_cpc_ft − A_scratch | −0.0087 ± 0.0076 | +0.0240 ± 0.0205 | +0.0500 ± 0.0143 | +0.0436 ± 0.0135 |
| B_jepa_ft − D_cpc_ft | −0.0012 ± 0.0128 | +0.0076 ± 0.0163 | +0.0059 ± 0.0259 | +0.0051 ± 0.0239 |
| C_jepa_frozen − A_scratch | −0.0462 ± 0.0081 | −0.0455 ± 0.0172 (val +0.0385 ± 0.0168) | +0.0041 ± 0.0081 | −0.0013 ± 0.0073 (val +0.0519 ± 0.0138) |

- **New pairs: not supported.** B − A is −0.0099 on test and +0.0070 on validation; both intervals exclude 0 with
  opposite signs, so the seed-level intervals do not capture split-to-split variation, and the test result (p ≈ 0.03)
  would not survive a correction over the 4 groups. The defensible reading is *no improvement on new pairs*: test
  new-pair MRR is 0.08–0.10 for A, B and D (0.04–0.05 for frozen C).
- **Low-history sources: supported** (+0.032 test, +0.061 val, both intervals > 0). The gain is not specific to this
  group: relative to A it is +13%, about the same as overall (+11%) and on repeated pairs (+11%).
- **Repeated pairs (no loss > 0.01): satisfied** — this is where most of the gain is (+0.056).
- **Is it JEPA? Not shown.** The CPC/InfoNCE control D reproduces most of the gain and B − D is indistinguishable
  from 0 on every group and split. The data are consistent with the effect coming from pretraining on future-partner
  prediction in general; with 5 seeds, though, B − D overall is [−0.019, +0.029], so a JEPA-specific advantage of
  up to ~0.03 (more than half of B − A) cannot be ruled out.
- **Pretraining alone (C, frozen).** Split-dependent: on test, frozen features + a trained scorer tie A overall and
  lose on new pairs and low-history; on validation they beat A overall and on low-history. Only the new-pair deficit
  is consistent across splits (val −0.013 ± 0.006). Fine-tuning beats frozen by ~0.05 overall on test (difference of
  means 0.4943 vs 0.4443), the expected direction.
- **With pair co-occurrence features** (`scorer.pair_feats=true`, diagnostic): fine-tuning from JEPA gives no gain
  and a small loss (B_pf − A_pf = −0.0030 ± 0.0030 test, −0.0025 ± 0.0013 val; within the 0.01 tolerance);
  D_pf − A_pf ≈ 0. The frozen variant differs: C_pf − A_pf = −0.028 overall but +0.047 ± 0.010 on low-history
  (val +0.071 ± 0.013) — see the frozen-vs-fine-tune check in section 4.
- **Main finding:** pretraining (JEPA or CPC) raises test MRR by ~0.05 (+11%) with a roughly uniform relative gain
  across repeated and low-history events and none on new pairs; JEPA ≈ CPC; no gain once pair features are present.
  This is not the pattern the proposal predicted (gains concentrated on new pairs and low-history nodes).
- **Strength of the test:** test events are 89% repeated pairs, so the new-pair claim rests on 2,544 events; the
  new-pair part of the hypothesis is tested only weakly by this dataset.

### tgbl-uci

| comparison | new pairs | low-history | repeated | overall |
|---|---|---|---|---|
| B_jepa_ft − A_scratch | −0.0033 ± 0.0128 (val +0.0018 ± 0.0029) | −0.0079 ± 0.0150 (val −0.0004 ± 0.0061) | −0.0093 ± 0.0162 | −0.0076 ± 0.0143 (val +0.0044 ± 0.0104) |
| D_cpc_ft − A_scratch | −0.0066 ± 0.0104 | −0.0146 ± 0.0081 | −0.0114 ± 0.0086 | −0.0101 ± 0.0089 (val +0.0028 ± 0.0109) |
| B_jepa_ft − D_cpc_ft | +0.0033 ± 0.0051 | +0.0066 ± 0.0141 | +0.0021 ± 0.0104 | +0.0025 ± 0.0079 |
| C_jepa_frozen − A_scratch | −0.0105 ± 0.0074 | −0.0636 ± 0.0159 | −0.0913 ± 0.0174 | −0.0681 ± 0.0129 |

- **No gain anywhere.** B − A is indistinguishable from 0 on every group, on test and validation. New pairs and
  low-history sources: **not supported**. Repeated pairs: the mean loss is 0.009 and the interval reaches −0.025,
  so a loss above 0.01 cannot be ruled out.
- **JEPA vs CPC:** no difference (B − D ≈ 0). D − A is slightly negative on test (−0.010, low-history −0.015) but
  positive on validation, so not a reliable effect.
- **Frozen JEPA features (C)** are clearly worse than scratch (−0.068 overall), on both splits.
- **With pair features:** B_pf − A_pf = −0.0015 ± 0.0063, D_pf − A_pf = −0.0045 ± 0.0055 (no gain); the frozen
  variant is again worse overall (−0.032) but better on low-history (+0.027 ± 0.009), as on wiki.
- Test events: 71% repeated (6,399 / 8,976), 29% new (2,577), 4.8% low-history (430).

## 2. Scope

| item (handoff) | status |
|---|---|
| Environment, pytest | done: 49 tests pass on Modal L40S at `098f232` |
| Gates 1–4 | passed (section 3) |
| Main sweep tgbl-wiki-v2, 5 seeds × 10 runs | **done, 50/50, no failures** |
| Main sweep tgbl-uci, 5 seeds × 10 runs | **done, 50/50, no failures**, after fixing a data problem (section 5) |
| Ablations (L, predictor, 10% fine-tune, d, horizons) | **deferred by your decision**; `train.train_frac` implemented and tested (`7ae4904`); plans ready (`sweeps/ablations_wiki.json`, 125 runs) |
| `pretrain.var_weight=0.1` | not run. No collapse on wiki; on uci the JEPA embeddings partly collapse (section 6), so this fallback applies there and is pending your decision |
| Seeds 5–9 | not run (your decision); B − D stays unresolved (±0.024) |
| EMA-target fine-tune diagnostic | not run |

The handoff says "10 supervised runs and 2 pretraining runs per seed"; the README sweep it points to has 8
supervised + 2 pretraining = 10 runs per seed, which is what ran.

## 3. Sanity gates and baseline comparison

**Gates 1–2 (evaluation pipeline), EdgeBank:**

| | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 1` | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 200` | 0.5267 | 0.5997 | 0.4947 | 0.5710 |
| TGB leaderboard tgbl-wiki-v2 [1] | 0.527 | 0.600 | 0.495 | 0.571 |

`--bs 1` matches `run_edgebank.py` to 4 decimals and `--bs 200` reproduces the leaderboard: the evaluation
pipeline (official negatives, tie handling, MRR) is correct.

**Gate 3.** Run before the sweep (seed 0, `/vol/runs_bench/`, code `7ae4904`): A_scratch test 0.4366 (loss
0.62 → 0.23, subsampled val MRR 0.19 → 0.48), A_scratch_pairfeats test 0.7989 (loss 0.53 → 0.21, val 0.73 → 0.80);
group sizes add up (21,077 repeated + 2,544 new = 23,621; 2,493 low-history). The sweep's seed-0 A_scratch gave
0.4376, so runs are not bit-reproducible at a fixed seed (GPU nondeterminism). 5-seed sweep values vs published:

| model | val MRR | test MRR | source |
|---|---|---|---|
| A_scratch (ours) | 0.4731 ± 0.0073 | 0.4456 ± 0.0094 | this report (± = 95% t-CI half-width; SD 0.0059 / 0.0076) |
| A_scratch_pairfeats (ours) | 0.8176 ± 0.0014 | 0.8009 ± 0.0015 | this report (SD 0.0011 / 0.0012) |
| DyGFormer | 0.816 ± 0.005 | 0.798 ± 0.004 | TGB leaderboard [1] (± = SD over runs) |
| TGN | 0.435 ± 0.069 | 0.396 ± 0.060 | TGB leaderboard [1], TGB paper Table 2a [2] |
| EdgeBank tw / ∞ | 0.600 / 0.527 | 0.571 / 0.495 | [1], [2] |

A_scratch_pairfeats matches DyGFormer. Plain A_scratch is 0.35 below DyGFormer, below EdgeBank, and above TGN's mean
(within one of TGN's SDs). The gap is entirely on repeated pairs (0.488 vs 0.888 with pair features; new-pair MRR
0.08–0.10 for both): a per-node encoder scored by an MLP on [z_u; z_v] cannot see whether v already appears in u's
history, the signal EdgeBank and DyGFormer's co-occurrence encoding exploit; three co-occurrence counts close the
whole gap. Architectural, not a bug. Nothing was tuned.

**Gate 4 (collapse).** No collapse (section 6). The gate run showed a transient, recovered dip: context RankMe 102
(init) → 54 (epoch 1), mean cosine 0.93 at epochs 1–2, back to 113 by epoch 5 and 134 at epoch 30
(`/vol/runs_bench/l40s_k3/tgbl-wiki-v2/pretrain_jepa/seed0/metrics.json`).

**tgbl-uci EdgeBank** (no official leaderboard; py-tgb ships tgbl-uci as a supplementary dataset):

| | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.1143 | 0.2300 | 0.1084 | 0.3234 |
| `edgebank_tgb_reference.py --bs 1` | 0.1143 | 0.2300 | 0.1086 | 0.3240 |
| `edgebank_tgb_reference.py --bs 200` | 0.0817 | 0.1601 | 0.0785 | 0.2216 |
| Qarkaxhija & Scholtes 2026 [3] (stronger variant, shipped candidates) | – | – | – | 0.3240 event-wise, 0.2216 batch-200 |

[3] matches our TGB-protocol EdgeBank exactly. `--bs 1` and strict time differ slightly on test because 144 of 8,976
uci test events share a timestamp with the previous event (TGB's per-event update lets them see it; strict time does
not). The only published learned-model reference, TGTalker [4], reports TGN 0.051 ± 0.011 with its own negatives.

## 4. Results: tgbl-wiki-v2

`scripts/summarize.py` output as printed (via `scripts/collect_report.py`). No `!T`, `!I` or `!S` flags; in addition,
every B/C/D `metrics.json` records `pretrain_completed: true` and `pretrain_seed` equal to its own seed (checked).

#### tgbl-wiki-v2 (test MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.4456 ± 0.0094 | 0.4876 ± 0.0107 | 0.0973 ± 0.0033 | 0.2408 ± 0.0118 | 23621 / 21077 / 2544 / 2493 | 20,18,15,21,30 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.8009 ± 0.0015 | 0.8880 ± 0.0015 | 0.0793 ± 0.0038 | 0.4125 ± 0.0057 | 23621 / 21077 / 2544 / 2493 | 8,9,8,9,8 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.4943 ± 0.0138 | 0.5435 ± 0.0153 | 0.0874 ± 0.0108 | 0.2724 ± 0.0077 | 23621 / 21077 / 2544 / 2493 | 42,31,26,29,29 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.7980 ± 0.0022 | 0.8848 ± 0.0023 | 0.0789 ± 0.0042 | 0.4153 ± 0.0180 | 23621 / 21077 / 2544 / 2493 | 10,9,9,9,8 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.4443 ± 0.0127 | 0.4918 ± 0.0140 | 0.0511 ± 0.0070 | 0.1953 ± 0.0095 | 23621 / 21077 / 2544 / 2493 | 39,29,48,29,40 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.7733 ± 0.0021 | 0.8622 ± 0.0016 | 0.0364 ± 0.0071 | 0.4593 ± 0.0097 | 23621 / 21077 / 2544 / 2493 | 14,16,24,32,15 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.4892 ± 0.0127 | 0.5376 ± 0.0142 | 0.0886 ± 0.0076 | 0.2648 ± 0.0107 | 23621 / 21077 / 2544 / 2493 | 30,47,36,46,36 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.8001 ± 0.0012 | 0.8873 ± 0.0014 | 0.0781 ± 0.0066 | 0.4132 ± 0.0074 | 23621 / 21077 / 2544 / 2493 | 8,9,8,9,8 | yes |
| edgebank_tw | 1 (0) | 0.6440 | 0.7214 | 0.0020 | 0.3867 | 23621 / 21077 / 2544 / 2493 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.5250 | 0.5881 | 0.0020 | 0.4281 | 23621 / 21077 / 2544 / 2493 | 0 | yes |

#### tgbl-wiki-v2: paired test MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0488 ± 0.0160 | 0.0558 ± 0.0179 | -0.0099 ± 0.0086 | 0.0317 ± 0.0112 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | -0.0013 ± 0.0073 | 0.0041 ± 0.0081 | -0.0462 ± 0.0081 | -0.0455 ± 0.0172 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0436 ± 0.0135 | 0.0500 ± 0.0143 | -0.0087 ± 0.0076 | 0.0240 ± 0.0205 |
#### tgbl-wiki-v2: paired test MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0030 ± 0.0030 | -0.0033 ± 0.0031 | -0.0004 ± 0.0068 | 0.0028 ± 0.0193 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0277 ± 0.0023 | -0.0258 ± 0.0019 | -0.0430 ± 0.0079 | 0.0467 ± 0.0103 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0008 ± 0.0025 | -0.0008 ± 0.0026 | -0.0012 ± 0.0049 | 0.0007 ± 0.0086 |
#### tgbl-wiki-v2: paired test MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0051 ± 0.0239 | 0.0059 ± 0.0259 | -0.0012 ± 0.0128 | 0.0076 ± 0.0163 |
#### tgbl-wiki-v2 (val MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.4731 ± 0.0073 | 0.5138 ± 0.0080 | 0.0710 ± 0.0011 | 0.2197 ± 0.0103 | 23621 / 21453 / 2168 / 2350 | 20,18,15,21,30 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.8176 ± 0.0014 | 0.8943 ± 0.0016 | 0.0586 ± 0.0042 | 0.4354 ± 0.0121 | 23621 / 21453 / 2168 / 2350 | 8,9,8,9,8 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.5580 ± 0.0064 | 0.6065 ± 0.0073 | 0.0780 ± 0.0032 | 0.2806 ± 0.0045 | 23621 / 21453 / 2168 / 2350 | 42,31,26,29,29 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.8151 ± 0.0015 | 0.8913 ± 0.0016 | 0.0614 ± 0.0019 | 0.4386 ± 0.0192 | 23621 / 21453 / 2168 / 2350 | 10,9,9,9,8 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.5250 ± 0.0115 | 0.5723 ± 0.0124 | 0.0579 ± 0.0065 | 0.2583 ± 0.0099 | 23621 / 21453 / 2168 / 2350 | 39,29,48,29,40 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.7903 ± 0.0013 | 0.8663 ± 0.0010 | 0.0382 ± 0.0077 | 0.5060 ± 0.0059 | 23621 / 21453 / 2168 / 2350 | 14,16,24,32,15 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.5409 ± 0.0292 | 0.5879 ± 0.0324 | 0.0751 ± 0.0030 | 0.2816 ± 0.0212 | 23621 / 21453 / 2168 / 2350 | 30,47,36,46,36 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.8176 ± 0.0011 | 0.8942 ± 0.0015 | 0.0591 ± 0.0041 | 0.4371 ± 0.0114 | 23621 / 21453 / 2168 / 2350 | 8,9,8,9,8 | yes |
| edgebank_tw | 1 (0) | 0.6660 | 0.7331 | 0.0020 | 0.4292 | 23621 / 21453 / 2168 / 2350 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.5613 | 0.6178 | 0.0020 | 0.4740 | 23621 / 21453 / 2168 / 2350 | 0 | yes |

#### tgbl-wiki-v2: paired val MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0849 ± 0.0077 | 0.0928 ± 0.0087 | 0.0070 ± 0.0041 | 0.0609 ± 0.0134 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | 0.0519 ± 0.0138 | 0.0585 ± 0.0149 | -0.0131 ± 0.0060 | 0.0385 ± 0.0168 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0678 ± 0.0299 | 0.0742 ± 0.0330 | 0.0042 ± 0.0031 | 0.0619 ± 0.0218 |
#### tgbl-wiki-v2: paired val MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0025 ± 0.0013 | -0.0030 ± 0.0018 | 0.0028 ± 0.0053 | 0.0033 ± 0.0225 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0273 ± 0.0017 | -0.0280 ± 0.0015 | -0.0203 ± 0.0047 | 0.0706 ± 0.0132 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0000 ± 0.0012 | -0.0001 ± 0.0015 | 0.0005 ± 0.0021 | 0.0017 ± 0.0109 |
#### tgbl-wiki-v2: paired val MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0171 ± 0.0308 | 0.0186 ± 0.0339 | 0.0029 ± 0.0034 | -0.0010 ± 0.0208 |

### Reading

- Test events: 89% repeated (21,077), 10.8% new (2,544), 10.6% low-history (2,493).
- Supported by the paired intervals on both splits: B − A and D − A > 0 overall, on repeated pairs and on
  low-history sources; C − A < 0 on new pairs; C_pf − A_pf < 0 overall, on repeated and new pairs, > 0 on
  low-history; B_pf − A_pf < 0 on repeated pairs (−0.003, within tolerance). Not supported or split-dependent: any
  B − A or D − A effect on new pairs; C − A overall and on low-history; any B − D or D_pf − A_pf difference.
- After a Bonferroni correction over the 4 groups, B − A overall, repeated and low-history remain significant;
  B − A on new pairs (test) and D − A on low-history do not.
- Validation vs test: the val − test drop in overall MRR is 0.017–0.028 for A and all pair-feature setups but
  0.052–0.081 for B, C and D, so validation overstates the pretraining gain (B − A +0.085 val vs +0.049 test), and
  two group differences change sign (B − A new pairs; C − A low-history). Cause not established (one candidate:
  pretraining targets come only from the training period, which validation directly follows). Conclusions use test.
- Training length: B fine-tunes ran 26–42 epochs before early stopping, D 30–47, C 29–48, A 15–30 (of max 50).
- **Handoff check "frozen encoder beating fine-tuning by a wide margin":** on low-history sources C_jepa_frozen_pairfeats
  beats B_jepa_ft_pairfeats by 0.044 on test (0.4593 vs 0.4153) and 0.067 on validation, while losing overall and on
  new pairs; it holds on both splits. Checked: C_pf runs have `freeze_encoder: true` and load `pretrain_jepa/seed<k>`;
  not investigated further. Without pair features, frozen C does not beat fine-tuned B on any group.
- D_cpc_ft_pairfeats and A_scratch_pairfeats stop at the same epochs and differ by ≤ 0.003 per seed, but are not
  identical (e.g. seed 0: 0.8012 vs 0.7988) and D_pf records `pretrain_seed = k`: with pair features the scorer
  converges in a few epochs regardless of the encoder initialisation.

## 5. Results: tgbl-uci

**Data problem found and fixed.** py-tgb's tgbl-uci stores a 1-d `msg` that is the event index (1…59,835), not a
feature. Our first uci sweep fed it raw into the encoder, which made every history token nearly identical (encoder
outputs degenerate already at initialisation, RankMe ≈ 3 of 172). Fix (`4208591`, with a test): a config switch
`use_edge_feat`, set to false in `configs/uci.yaml` (default true, so wiki is unchanged). All 50 uci runs were then
rerun from scratch; the earlier uci results were overwritten and are not used anywhere in this report. After the fix
the encoder starts healthy (RankMe 90–96 at initialisation).

`scripts/summarize.py` output as printed. No `!T`, `!I` or `!S` flags.

#### tgbl-uci (test MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.2318 ± 0.0115 | 0.2915 ± 0.0127 | 0.0835 ± 0.0098 | 0.1735 ± 0.0036 | 8976 / 6399 / 2577 / 430 | 14,19,15,18,9 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.4449 ± 0.0037 | 0.6077 ± 0.0038 | 0.0409 ± 0.0038 | 0.3226 ± 0.0045 | 8976 / 6399 / 2577 / 430 | 15,17,15,14,14 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.2242 ± 0.0115 | 0.2822 ± 0.0130 | 0.0802 ± 0.0097 | 0.1656 ± 0.0180 | 8976 / 6399 / 2577 / 430 | 10,28,13,19,14 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.4435 ± 0.0040 | 0.6047 ± 0.0047 | 0.0430 ± 0.0041 | 0.3177 ± 0.0096 | 8976 / 6399 / 2577 / 430 | 13,14,13,15,13 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.1637 ± 0.0143 | 0.2002 ± 0.0190 | 0.0730 ± 0.0038 | 0.1099 ± 0.0163 | 8976 / 6399 / 2577 / 430 | 35,48,45,50,50 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.4133 ± 0.0031 | 0.5691 ± 0.0050 | 0.0264 ± 0.0036 | 0.3499 ± 0.0093 | 8976 / 6399 / 2577 / 430 | 22,24,30,24,50 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.2217 ± 0.0126 | 0.2801 ± 0.0139 | 0.0769 ± 0.0097 | 0.1589 ± 0.0091 | 8976 / 6399 / 2577 / 430 | 18,21,12,8,19 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.4404 ± 0.0061 | 0.6018 ± 0.0068 | 0.0399 ± 0.0044 | 0.3088 ± 0.0198 | 8976 / 6399 / 2577 / 430 | 15,13,14,14,14 | yes |
| edgebank_tw | 1 (0) | 0.3234 | 0.4528 | 0.0020 | 0.2497 | 8976 / 6399 / 2577 / 430 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.1084 | 0.1513 | 0.0019 | 0.2888 | 8976 / 6399 / 2577 / 430 | 0 | yes |

#### tgbl-uci: paired test MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | -0.0076 ± 0.0143 | -0.0093 ± 0.0162 | -0.0033 ± 0.0128 | -0.0079 ± 0.0150 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | -0.0681 ± 0.0129 | -0.0913 ± 0.0174 | -0.0105 ± 0.0074 | -0.0636 ± 0.0159 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | -0.0101 ± 0.0089 | -0.0114 ± 0.0086 | -0.0066 ± 0.0104 | -0.0146 ± 0.0081 |

#### tgbl-uci: paired test MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0015 ± 0.0063 | -0.0029 ± 0.0075 | 0.0021 ± 0.0053 | -0.0049 ± 0.0096 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0317 ± 0.0037 | -0.0386 ± 0.0038 | -0.0144 ± 0.0069 | 0.0273 ± 0.0090 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0045 ± 0.0055 | -0.0059 ± 0.0059 | -0.0010 ± 0.0051 | -0.0138 ± 0.0200 |

#### tgbl-uci: paired test MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0025 ± 0.0079 | 0.0021 ± 0.0104 | 0.0033 ± 0.0051 | 0.0066 ± 0.0141 |

#### tgbl-uci (val MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.2036 ± 0.0039 | 0.2762 ± 0.0058 | 0.0815 ± 0.0021 | 0.1134 ± 0.0082 | 8975 / 5630 / 3345 / 742 | 14,19,15,18,9 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.3691 ± 0.0036 | 0.5621 ± 0.0039 | 0.0443 ± 0.0033 | 0.2209 ± 0.0117 | 8975 / 5630 / 3345 / 742 | 15,17,15,14,14 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.2080 ± 0.0076 | 0.2820 ± 0.0104 | 0.0833 ± 0.0028 | 0.1130 ± 0.0055 | 8975 / 5630 / 3345 / 742 | 10,28,13,19,14 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.3702 ± 0.0008 | 0.5623 ± 0.0011 | 0.0469 ± 0.0028 | 0.2132 ± 0.0102 | 8975 / 5630 / 3345 / 742 | 13,14,13,15,13 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.1380 ± 0.0116 | 0.1790 ± 0.0168 | 0.0689 ± 0.0048 | 0.0599 ± 0.0088 | 8975 / 5630 / 3345 / 742 | 35,48,45,50,50 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.3346 ± 0.0060 | 0.5191 ± 0.0096 | 0.0242 ± 0.0018 | 0.2621 ± 0.0154 | 8975 / 5630 / 3345 / 742 | 22,24,30,24,50 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.2064 ± 0.0086 | 0.2790 ± 0.0119 | 0.0843 ± 0.0039 | 0.1098 ± 0.0071 | 8975 / 5630 / 3345 / 742 | 18,21,12,8,19 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.3685 ± 0.0026 | 0.5604 ± 0.0033 | 0.0455 ± 0.0035 | 0.2107 ± 0.0061 | 8975 / 5630 / 3345 / 742 | 15,13,14,14,14 | yes |
| edgebank_tw | 1 (0) | 0.2300 | 0.3654 | 0.0020 | 0.2288 | 8975 / 5630 / 3345 / 742 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.1143 | 0.1810 | 0.0019 | 0.2379 | 8975 / 5630 / 3345 / 742 | 0 | yes |

#### tgbl-uci: paired val MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0044 ± 0.0104 | 0.0058 ± 0.0151 | 0.0018 ± 0.0029 | -0.0004 ± 0.0061 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | -0.0656 ± 0.0149 | -0.0972 ± 0.0213 | -0.0125 ± 0.0062 | -0.0536 ± 0.0131 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0028 ± 0.0109 | 0.0028 ± 0.0156 | 0.0028 ± 0.0042 | -0.0036 ± 0.0107 |

#### tgbl-uci: paired val MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.0011 ± 0.0034 | 0.0002 ± 0.0045 | 0.0026 ± 0.0024 | -0.0076 ± 0.0087 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0345 ± 0.0054 | -0.0430 ± 0.0092 | -0.0202 ± 0.0041 | 0.0413 ± 0.0224 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0006 ± 0.0042 | -0.0017 ± 0.0042 | 0.0012 ± 0.0058 | -0.0102 ± 0.0142 |

#### tgbl-uci: paired val MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0016 ± 0.0097 | 0.0030 ± 0.0134 | -0.0010 ± 0.0044 | 0.0032 ± 0.0062 |

### Reading (uci)

- Pretraining does not help: B − A and D − A are ≈ 0 (within ±0.015) on every group; validation agrees.
- The supervised baseline is weak on uci: A_scratch 0.232 test is below EdgeBank tw (0.323); with pair features it
  reaches 0.445. As on wiki, the per-node encoder misses the pair-recurrence signal.
- Frozen JEPA features lose 0.068 overall, much more than on wiki, consistent with the partial collapse of the uci
  JEPA embeddings (section 6).
- Training length: A 9–19 epochs, B 10–28, D 8–21, frozen C 35–50 (of 50).

## 6. Pretraining collapse metrics, final epoch (all runs completed 30/30 epochs)

Fixed probe set of 4,096 (node, time) anchors from training events; ctx = context encoder, tgt = EMA target;
RankMe ≤ min(4096, d = 172). The valid-target fraction per horizon is a data property (identical across seeds and
losses).

#### tgbl-wiki-v2: pretraining collapse metrics, final epoch

| setup | seed | epoch | loss | ctx RankMe (init) | ctx RankMe | ctx mean std | ctx mean cos | tgt RankMe | valid-target frac per horizon | train min |
|---|---|---|---|---|---|---|---|---|---|---|
| pretrain_cpc | 0 | 30/30 | 1.6956 | 102.0 | 134.7 | 0.838 | 0.058 | 134.5 | 1:1.000 2:0.966 4:0.925 8:0.868 | 5.9 |
| pretrain_cpc | 1 | 30/30 | 1.6940 | 103.4 | 135.0 | 0.837 | 0.058 | 134.7 | 1:1.000 2:0.966 4:0.925 8:0.868 | 5.8 |
| pretrain_cpc | 2 | 30/30 | 1.7076 | 100.8 | 134.7 | 0.839 | 0.060 | 134.5 | 1:1.000 2:0.966 4:0.925 8:0.868 | 5.9 |
| pretrain_cpc | 3 | 30/30 | 1.6986 | 101.3 | 134.4 | 0.838 | 0.057 | 134.1 | 1:1.000 2:0.966 4:0.925 8:0.868 | 4.4 |
| pretrain_cpc | 4 | 30/30 | 1.7012 | 103.8 | 134.9 | 0.835 | 0.058 | 134.7 | 1:1.000 2:0.966 4:0.925 8:0.868 | 5.9 |
| pretrain_jepa | 0 | 30/30 | 0.1507 | 102.0 | 134.0 | 0.850 | 0.086 | 133.7 | 1:1.000 2:0.966 4:0.925 8:0.868 | 5.7 |
| pretrain_jepa | 1 | 30/30 | 0.1521 | 103.4 | 134.0 | 0.849 | 0.092 | 133.7 | 1:1.000 2:0.966 4:0.925 8:0.868 | 5.9 |
| pretrain_jepa | 2 | 30/30 | 0.1535 | 100.8 | 133.7 | 0.852 | 0.086 | 133.4 | 1:1.000 2:0.966 4:0.925 8:0.868 | 4.2 |
| pretrain_jepa | 3 | 30/30 | 0.1529 | 101.3 | 133.8 | 0.860 | 0.075 | 133.5 | 1:1.000 2:0.966 4:0.925 8:0.868 | 4.3 |
| pretrain_jepa | 4 | 30/30 | 0.1512 | 103.8 | 134.3 | 0.854 | 0.078 | 134.0 | 1:1.000 2:0.966 4:0.925 8:0.868 | 5.8 |

Wiki: no collapse (final context RankMe 133.7–135.0, mean cosine ≤ 0.092, per-dimension std 0.835–0.860).

#### tgbl-uci: pretraining collapse metrics, final epoch

| setup | seed | epoch | loss | ctx RankMe (init) | ctx RankMe | ctx mean std | ctx mean cos | tgt RankMe | valid-target frac per horizon | train min |
|---|---|---|---|---|---|---|---|---|---|---|
| pretrain_cpc | 0 | 30/30 | 4.2218 | 90.2 | 125.0 | 0.661 | 0.069 | 124.5 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.3 |
| pretrain_cpc | 1 | 30/30 | 4.2332 | 96.3 | 124.2 | 0.662 | 0.064 | 123.7 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.3 |
| pretrain_cpc | 2 | 30/30 | 4.2357 | 93.1 | 124.1 | 0.665 | 0.063 | 123.6 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.8 |
| pretrain_cpc | 3 | 30/30 | 4.2275 | 95.6 | 124.9 | 0.661 | 0.063 | 124.4 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.3 |
| pretrain_cpc | 4 | 30/30 | 4.2390 | 90.7 | 124.5 | 0.669 | 0.069 | 124.0 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.6 |
| pretrain_jepa | 0 | 30/30 | 0.0820 | 90.2 | 71.4 | 0.616 | 0.498 | 62.1 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.6 |
| pretrain_jepa | 1 | 30/30 | 0.0667 | 96.3 | 63.2 | 0.752 | 0.207 | 53.4 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.3 |
| pretrain_jepa | 2 | 30/30 | 0.0706 | 93.1 | 68.9 | 0.698 | 0.322 | 58.5 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.5 |
| pretrain_jepa | 3 | 30/30 | 0.0532 | 95.6 | 55.9 | 0.692 | 0.360 | 48.3 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.2 |
| pretrain_jepa | 4 | 30/30 | 0.0804 | 90.7 | 72.4 | 0.713 | 0.305 | 63.1 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.3 |

uci: **CPC is healthy** (RankMe 124–125, mean cosine ≈ 0.065). **JEPA partly collapses**: RankMe drops from 90–96 at
initialisation to 56–72 (target encoder 48–63) and mean pairwise cosine rises to 0.21–0.50. Not a full collapse, but
the handoff's fallback (`pretrain.var_weight=0.1`) applies here; it was not run.

## 7. Environment, validity, commits, wall-clock, launcher

**Environment** (all runs): Modal, NVIDIA L40S 46 GB, driver 610.57.04 (CUDA UMD 13.3), 1 GPU per run, Linux 4.19
(gVisor), Python 3.10.17, torch 2.6.0+cu124 (CUDA 12.4, cuDNN 9.1.0.70), torch_geometric 2.8.1, py-tgb 2.3.0,
numpy 2.2.6, pandas 2.3.3, PyYAML 6.0.3, tqdm 4.70.1, scipy 1.15.3, pytest 9.2.0. **Deviations from the pins in
`pyproject.toml`: none.** Differences from the development machine (not pins): Python 3.10.17 (dev 3.10.11), Linux,
L40S instead of RTX 2070 SUPER. Full `pip freeze` / `nvidia-smi`: `/vol/logs/env/098f23286e_L40S.txt`. H100 and L4
had no capacity on this account; L40S was used throughout. One run per GPU: a supervised run already keeps the L40S
at ~92% utilisation (pretraining 47–75%), and three runs per GPU gave only ~1.25x throughput in the benchmark.

**Validity constraints from the handoff:** (1) default hyperparameters — the only `--set` overrides in
`sweeps/main_wiki.json` and `sweeps/main_uci.json` are `scorer.pair_feats=true` and `pretrain.loss=infonce` (uci's `use_edge_feat: false` lives in `configs/uci.yaml` and applies to every uci run equally); (2) `train.max_minutes` and
`pretrain.max_minutes` are null in `configs/base.yaml` and never overridden; (3) A, B, C, D ran interleaved in the
same launches, same GPU type and container image (env key `4092cb1b91c56a69` = Python, torch build, pins, GPU type);
(4) fine-tune seed k loaded pretraining seed k (`--init-encoder runs/<dataset>/pretrain_*/seed<k>/ckpt.pt` in
every argv; `pretrain_seed` checked); (5) nothing selected on test: early stopping uses the validation subsample,
GPU setup chosen on benchmark throughput, scope decisions were yours.

**Commits per run:** all tgbl-uci learned-model and pretraining runs used code commit `4208591`. All tgbl-wiki-v2
learned-model and pretraining runs used code commit `9874b7c` (last commit touching
`tgjepa/`, `configs/`, `pyproject.toml` and the run scripts; `CODE_PATHS` in `scripts/modal_sweep.py`) and env key
`4092cb1b91c56a69` (same for uci). The wiki EdgeBank runs used `7ae4904` (launcher `99230d6`), the uci EdgeBank runs `9874b7c` (EdgeBank never uses edge features). Launcher commits differ between launches
only in launcher and plan-generator code. Per run: section 9 and `/vol/logs/<run dir>/attempt<n>.json` (argv,
commits, GPU, wall-clock, utilisation, memory).

**Wall-clock per run** (L40S, minutes, mean [min–max] over 5 seeds; includes data loading and the final full val +
test evaluation):

| setup | tgbl-wiki-v2 | tgbl-uci |
|---|---|---|
| A_scratch | 9.2 [7.7–11.5] | 4.4 [2.9–5.4] |
| A_scratch_pairfeats | 6.7 [6.5–6.9] | 4.6 [3.8–5.2] |
| pretrain_jepa | 5.3 [4.4–6.1] | 2.1 [1.7–2.5] |
| pretrain_cpc | 5.7 [4.5–6.1] | 2.2 [1.7–2.5] |
| B_jepa_ft | 12.3 [10.5–15.0] | 4.7 [3.0–7.2] |
| B_jepa_ft_pairfeats | 6.7 [6.1–7.1] | 4.3 [3.7–4.6] |
| C_jepa_frozen | 12.1 [10.1–14.5] | 9.9 [8.0–10.8] |
| C_jepa_frozen_pairfeats | 8.8 [7.3–10.8] | 7.0 [5.2–10.7] |
| D_cpc_ft | 14.1 [11.3–16.6] | 4.4 [3.3–5.5] |
| D_cpc_ft_pairfeats | 6.6 [6.5–6.8] | 4.4 [3.8–4.7] |

**Launcher:** `scripts/modal_sweep.py` (Modal app: image from `git archive` of HEAD, Volume, run-dir leases,
dependency scheduler, per-attempt logs), `scripts/sweep_plan.py` (writes `sweeps/*.json`; every job is one README
command line), `scripts/collect_report.py` (these tables). Exact command of every run: `argv` in
`/vol/logs/<run dir>/attempt<n>.json`.

**Code changes (commits on `experiments`, oldest first):**

| commit | change |
|---|---|
| `7ae4904` | `train.train_frac`: fixed-seed subsample of supervised positives (10% ablation), with tests |
| `5e192cc` | Modal launcher and plan generator |
| `dd2169c` | launcher: drop an invalid ephemeral-disk request |
| `ebc40e1` | plan generator: ablation plans, plan merging, priorities |
| `99230d6` | benchmark plans for H100 / L40S |
| `9874b7c` | additional dataset loader (TGB-Seq, GoogleLocal), with tests; not used in this report |
| `098f232` | test fix for that loader |
| `0c38932` | launcher: fixes from an adversarial review (leases, poll errors, attempt records, dependency checks) |
| `46bf6c7` | report collector and archive entrypoints |
| `b714d29` | launcher: spawn the scheduler instead of awaiting it; wait on live leases |
| `5715c06` | plans: EdgeBank references for tgbl-uci |
| `91ed2e7`, `36b12f5` | first report versions |
| `4208591` | `use_edge_feat` switch; turned off for tgbl-uci (its edge feature is the event index), with a test |
| (this commit) | this report |

Changes to experiment code: `7ae4904` adds `train.train_frac` to `tgjepa/train/supervised.py` (default null, not set
in any reported run; two extra `metrics.json` keys), `9874b7c` adds a dataset branch to `load_dataset` that
tgbl-wiki-v2 does not take, and `4208591` adds the `use_edge_feat` switch (default true) used for tgbl-uci. The
model, pretraining, evaluation, grouping and summarize code are unchanged; no bug was found in them.

## 8. Failures, reruns, skipped, caveats

- **No run exited non-zero.** All 50 wiki runs and all 50 (fixed) uci runs succeeded on their first attempt in their
  final launch (`main_all_v1`/`main_all_v2` for wiki, `uci_fix_v1` for uci).
- **tgbl-uci data problem** (section 5): the first uci sweep (launches `main_all_v2`, `uci_v3`, code `9874b7c`) used
  the event index as an edge feature; found while writing the report, fixed in `4208591`, all 50 uci runs rerun. In
  that first sweep, 4 uci attempts were killed when the scheduler apps were stopped and were rerun; this no longer
  matters since the whole uci sweep was redone.
- **Scheduler loss (`main_all_v1`)**: at ~03:19 UTC the scheduler call died when the local Modal client's auth token
  expired while waiting on it (`AuthError: Jwt is expired`). Started runs finished normally; nothing new started for
  ~1 h. Fixed in `b714d29`, relaunched as `main_all_v2` (skipped the 15 completed runs). No result affected.
- **Skipped by your decision**: tgbl-review, GoogleLocal (loader ready, 3 pretraining runs done, stopped before any fine-tune), ablations, seeds 5–9, EMA-encoder diagnostic, `var_weight` rerun for uci.
- **Benchmark runs** (`/vol/runs_bench/`, not part of the results): seed-0 A, A_pf, pretrain_jepa on L40S, alone
  and three to a GPU.
- **Statistical caveats**: 5 seeds; t-intervals over per-seed differences (df = 4) capture training randomness, not
  test-set sampling. Pairing is by seed index only (shared run seed, not shared encoder initialisation); the implied
  A–B correlation across seeds is small, so pairing barely narrows the intervals. Early stopping uses a 2,000-event
  validation subsample. Validation overstates the pretraining gain (section 4). The comparison is not
  compute-matched: B, C, D get 30 pretraining epochs (4–6 min) on top of fine-tuning; A early-stopped on its own
  (15–30 of 50 epochs).

## 9. Archive and per-run table

Archive of `runs/` + `logs/` without checkpoints: Volume `tgjepa-store`,
`archives/runs_no_ckpt_20261112-234822.tar.gz` (9.1 MB, 1,061 files; made after the uci fix). The results of this
report are under `runs/tgbl-wiki-v2/` and `runs/tgbl-uci/` (every `rr_*.npy`, `groups_*.npz`, `metrics.json`,
`config.yaml`), with logs under `logs/runs/`. Checkpoints stay on the Volume. Download:
`modal volume get tgjepa-store archives/runs_no_ckpt_20261112-234822.tar.gz .`

### Per-run table (latest attempt per run dir)

| run dir | state | attempts | wall min | GPU | code commit | launcher commit | env key | GPU util % | GPU mem MiB | RSS MiB | runs in container |
|---|---|---|---|---|---|---|---|---|---|---|---|
| runs/tgbl-wiki-v2/A_scratch/seed0 | succeeded | 1 | 8.89 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 95.9 | 6441.0 | 6352.2 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed1 | succeeded | 1 | 8.77 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 92.2 | 6441.0 | 5958.1 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed2 | succeeded | 1 | 7.73 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 95.5 | 6443.0 | 6342.0 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed3 | succeeded | 1 | 9.22 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 94.9 | 6441.0 | 5852.1 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed4 | succeeded | 1 | 11.46 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 94.1 | 6441.0 | 5807.7 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed0 | succeeded | 1 | 6.47 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 94.3 | 6444.0 | 5828.8 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed1 | succeeded | 1 | 6.82 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 91.2 | 6441.0 | 5918.6 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed2 | succeeded | 1 | 6.59 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 94.4 | 6442.0 | 5888.3 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed3 | succeeded | 1 | 6.86 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.0 | 6442.0 | 5869.8 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed4 | succeeded | 1 | 6.66 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.0 | 6442.0 | 6191.1 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed0 | succeeded | 1 | 15.02 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.8 | 6441.0 | 5837.6 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed1 | succeeded | 1 | 12.29 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.7 | 6441.0 | 6696.2 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed2 | succeeded | 1 | 10.46 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.3 | 6441.0 | 5886.4 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed3 | succeeded | 1 | 11.76 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.3 | 6442.0 | 5804.5 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed4 | succeeded | 1 | 11.74 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.1 | 6441.0 | 5960.8 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed0 | succeeded | 1 | 7.07 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.8 | 6442.0 | 5793.5 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed1 | succeeded | 1 | 6.84 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.3 | 6442.0 | 5825.4 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed2 | succeeded | 1 | 6.85 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.2 | 6442.0 | 5834.7 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed3 | succeeded | 1 | 6.8 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.0 | 6442.0 | 5829.5 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed4 | succeeded | 1 | 6.14 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 95.9 | 6441.0 | 6017.4 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed0 | succeeded | 1 | 12.77 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.2 | 5992.0 | 5754.9 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed1 | succeeded | 1 | 10.06 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.1 | 5991.0 | 5952.2 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed2 | succeeded | 1 | 14.5 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.0 | 5991.0 | 5842.5 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed3 | succeeded | 1 | 10.48 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.5 | 5991.0 | 6123.2 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed4 | succeeded | 1 | 12.8 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.5 | 5992.0 | 6292.8 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed0 | succeeded | 1 | 7.6 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.3 | 5992.0 | 6632.3 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed1 | succeeded | 1 | 8.2 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 89.0 | 5992.0 | 5910.9 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed2 | succeeded | 1 | 10.03 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.3 | 5992.0 | 5884.3 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed3 | succeeded | 1 | 10.8 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.4 | 5991.0 | 5790.0 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed4 | succeeded | 1 | 7.29 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.6 | 5991.0 | 5732.5 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed0 | succeeded | 1 | 11.26 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.3 | 6441.0 | 6340.4 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed1 | succeeded | 1 | 16.64 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 89.9 | 6442.0 | 5816.7 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed2 | succeeded | 1 | 12.7 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 95.4 | 6441.0 | 5931.7 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed3 | succeeded | 1 | 16.2 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 89.7 | 6442.0 | 5839.3 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed4 | succeeded | 1 | 13.64 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.5 | 6442.0 | 5813.6 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed0 | succeeded | 1 | 6.53 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.1 | 6442.0 | 5839.8 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed1 | succeeded | 1 | 6.8 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.7 | 6441.0 | 5830.6 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed2 | succeeded | 1 | 6.48 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 94.4 | 6442.0 | 5837.2 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed3 | succeeded | 1 | 6.77 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.0 | 6442.0 | 6381.8 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed4 | succeeded | 1 | 6.46 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.6 | 6441.0 | 5829.1 | 1 |
| runs/tgbl-wiki-v2/edgebank_tgb_reference_bs1/seed0 | succeeded | 1 | 0.75 |  | 7ae4904b18 | 99230d671e | None | None | None | 4555.1 | 1 |
| runs/tgbl-wiki-v2/edgebank_tgb_reference_bs200/seed0 | succeeded | 1 | 0.67 |  | 7ae4904b18 | 99230d671e | None | None | None | 4597.4 | 1 |
| runs/tgbl-wiki-v2/edgebank_unlimited/seed0 | succeeded | 1 | 0.28 | NVIDIA L40S | 7ae4904b18 | 99230d671e | None | 0.0 | 529.0 | 5398.7 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed0 | succeeded | 1 | 6.07 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 56.5 | 2047.0 | 5254.0 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed1 | succeeded | 1 | 5.99 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 55.5 | 2052.0 | 5248.4 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed2 | succeeded | 1 | 6.12 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 54.4 | 2047.0 | 5251.7 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed3 | succeeded | 1 | 4.52 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 73.8 | 2049.0 | 5251.7 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed4 | succeeded | 1 | 6.01 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 55.6 | 2052.0 | 5243.4 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed0 | succeeded | 1 | 5.86 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 57.7 | 2047.0 | 5258.9 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed1 | succeeded | 1 | 6.06 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 56.4 | 2050.0 | 5241.8 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed2 | succeeded | 1 | 4.41 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 75.2 | 2049.0 | 5242.9 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed3 | succeeded | 1 | 4.44 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 74.0 | 2047.0 | 5239.6 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed4 | succeeded | 1 | 5.89 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 54.1 | 2047.0 | 5233.8 | 1 |
| runs/tgbl-uci/A_scratch/seed0 | succeeded | 2 | 3.73 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 99.7 | 6540.0 | 5201.4 | 1 |
| runs/tgbl-uci/A_scratch/seed1 | succeeded | 2 | 5.43 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 93.0 | 6543.0 | 5215.0 | 1 |
| runs/tgbl-uci/A_scratch/seed2 | succeeded | 2 | 4.74 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 93.0 | 6537.0 | 4945.2 | 1 |
| runs/tgbl-uci/A_scratch/seed3 | succeeded | 2 | 5.3 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 91.9 | 6535.0 | 4960.6 | 1 |
| runs/tgbl-uci/A_scratch/seed4 | succeeded | 2 | 2.86 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 99.8 | 6539.0 | 5230.7 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed0 | succeeded | 2 | 4.58 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 96.2 | 6535.0 | 5267.6 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed1 | succeeded | 2 | 5.16 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 92.5 | 6537.0 | 5226.1 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed2 | succeeded | 2 | 4.74 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 92.8 | 6536.0 | 5216.9 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed3 | succeeded | 2 | 4.67 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 91.7 | 6535.0 | 4953.5 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed4 | succeeded | 3 | 3.78 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 99.7 | 6540.0 | 5219.4 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed0 | succeeded | 2 | 3.05 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 99.7 | 6539.0 | 5212.0 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed1 | succeeded | 2 | 7.19 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 95.7 | 6537.0 | 5217.8 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed2 | succeeded | 2 | 4.25 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 94.6 | 6536.0 | 5200.7 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed3 | succeeded | 2 | 5.42 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 93.4 | 6537.0 | 5206.0 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed4 | succeeded | 2 | 3.72 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 99.8 | 6539.0 | 5222.9 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed0 | succeeded | 3 | 4.21 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 96.1 | 6537.0 | 5226.6 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed1 | succeeded | 2 | 4.54 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 94.1 | 6543.0 | 5218.1 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed2 | succeeded | 2 | 4.35 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 94.0 | 6537.0 | 4952.5 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed3 | succeeded | 2 | 4.58 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 96.1 | 6535.0 | 5223.7 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed4 | succeeded | 2 | 3.69 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 87.3 | 6542.0 | 5493.3 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed0 | succeeded | 2 | 8.03 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 92.5 | 6099.0 | 5147.8 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed1 | succeeded | 2 | 10.33 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 93.8 | 6099.0 | 5076.0 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed2 | succeeded | 2 | 9.83 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 93.7 | 6105.0 | 5280.3 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed3 | succeeded | 2 | 10.75 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 95.1 | 6099.0 | 5157.2 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed4 | succeeded | 2 | 10.68 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 92.8 | 6099.0 | 5245.2 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed0 | succeeded | 3 | 5.81 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 92.1 | 6099.0 | 4913.0 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed1 | succeeded | 2 | 5.15 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 96.5 | 6104.0 | 5176.3 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed2 | succeeded | 2 | 7.35 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 94.0 | 6099.0 | 4918.3 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed3 | succeeded | 2 | 6.17 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 94.6 | 6099.0 | 4913.1 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed4 | succeeded | 2 | 10.73 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 95.9 | 6099.0 | 5177.5 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed0 | succeeded | 3 | 5.18 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 95.4 | 6535.0 | 4943.5 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed1 | succeeded | 2 | 4.9 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 99.8 | 6539.0 | 5213.8 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed2 | succeeded | 2 | 3.44 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 99.8 | 6542.0 | 5200.8 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed3 | succeeded | 2 | 3.26 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 91.4 | 6536.0 | 5300.0 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed4 | succeeded | 2 | 5.45 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 91.9 | 6536.0 | 5209.3 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed0 | succeeded | 2 | 4.74 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 93.0 | 6536.0 | 5229.0 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed1 | succeeded | 2 | 4.18 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 97.1 | 6537.0 | 5235.3 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed2 | succeeded | 2 | 3.81 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 92.4 | 6537.0 | 5243.6 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed3 | succeeded | 2 | 4.5 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 94.9 | 6535.0 | 4946.6 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed4 | succeeded | 2 | 4.56 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 95.2 | 6535.0 | 4977.4 | 1 |
| runs/tgbl-uci/edgebank_tgb_reference_bs1/seed0 | succeeded | 1 | 0.49 |  | 9874b7c7c0 | 5715c06a3c | 4092cb1b91c56a69 | None | None | 3975.7 | 1 |
| runs/tgbl-uci/edgebank_tgb_reference_bs200/seed0 | succeeded | 1 | 0.45 |  | 9874b7c7c0 | 5715c06a3c | 4092cb1b91c56a69 | None | None | 3957.3 | 1 |
| runs/tgbl-uci/edgebank_unlimited/seed0 | succeeded | 1 | 0.29 | NVIDIA L40S | 9874b7c7c0 | 5715c06a3c | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/tgbl-uci/pretrain_cpc/seed0 | succeeded | 2 | 2.5 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 49.7 | 1968.0 | 5130.9 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed1 | succeeded | 2 | 2.44 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 50.9 | 1967.0 | 5125.8 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed2 | succeeded | 2 | 2.0 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 63.7 | 1967.0 | 5147.9 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed3 | succeeded | 2 | 2.49 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 54.4 | 1967.0 | 4873.7 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed4 | succeeded | 2 | 1.67 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 77.3 | 1969.0 | 5146.4 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed0 | succeeded | 2 | 1.68 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 71.8 | 1969.0 | 5127.4 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed1 | succeeded | 2 | 2.44 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 50.4 | 1973.0 | 5124.8 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed2 | succeeded | 2 | 1.67 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 74.7 | 1972.0 | 5117.4 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed3 | succeeded | 2 | 2.42 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 47.1 | 1967.0 | 4841.6 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed4 | succeeded | 2 | 2.45 | NVIDIA L40S | 4208591de1 | 4208591de1 | 4092cb1b91c56a69 | 49.8 | 1967.0 | 4860.8 | 1 |

## References

[1] TGB leaderboard, tgbl-wiki-v2: https://tgb.complexdatalab.com/docs/leader_linkprop/ (read 2026-11-11).
[2] Huang et al., Temporal Graph Benchmark for Machine Learning on Temporal Graphs, arXiv:2307.01026v2, Table 2a.
[3] Qarkaxhija & Scholtes, Do Temporal Link Predictors Need Learned Memory?, arXiv:2609.35364v1, Tables 1 and 5.
[4] Huang et al., Are Large Language Models Good Temporal Graph Learners? (TGTalker), arXiv:2506.05393v1, Table 3.
