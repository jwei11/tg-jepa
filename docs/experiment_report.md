# TG-JEPA experiment report: tgbl-wiki-v2 and tgbl-uci

Branch `experiments` (local only, not pushed). All compute and storage on Modal (Volume `tgjepa-store`: `runs/`,
`logs/`, `data/`, `reports/`, `archives/`). Every learned-model and pretraining number is from runs at code commit
`9874b7c` on one NVIDIA L40S per run (10 GPUs in parallel); the tgbl-wiki-v2 EdgeBank gate runs ran at `7ae4904`,
which differs only by the GoogleLocal loader. Generated 2026-11-12.

**Two headline facts before the tables.** (1) On tgbl-wiki-v2, pretraining (JEPA or CPC) improves test MRR by
~0.05, but not on new pairs, and JEPA is not distinguishable from the CPC control. (2) **The tgbl-uci learned-model
results are invalid** because of a data problem found while writing this report: py-tgb's tgbl-uci `msg` column,
which our loader uses as the edge feature, is the event index 1…59,835, fed unnormalised into the encoder
(section 5). The uci numbers are reported as printed but must not be used to test the hypothesis until the fix and
rerun (not done; needs your approval).

## 1. Answer to the question (tgbl-wiki-v2)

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
- **Main finding:** pretraining (JEPA or CPC) raises wiki test MRR by ~0.05 (+11%) with a roughly uniform relative
  gain across repeated and low-history events and none on new pairs; JEPA ≈ CPC; no gain once pair features are
  present. This is not the pattern the proposal predicted (gains concentrated on new pairs and low-history nodes).
- **Strength of the test:** wiki test events are 89% repeated pairs, so the new-pair claim rests on 2,544 events.
  The dataset chosen for this test (tgbl-review-v2, almost all new pairs) was skipped by your decision, GoogleLocal
  (only new pairs) was stopped before any fine-tune, and uci is invalid (section 5). The new-pair part of the
  hypothesis is therefore tested only weakly here.

## 2. Scope: what ran, what did not

| item (handoff) | status |
|---|---|
| Environment, pytest | done: 49 tests pass on Modal L40S at `098f232` (41 original + 3 for `train.train_frac` + 5 for the GoogleLocal loader) |
| Gates 1–4 on wiki | passed (section 3) |
| Main sweep wiki, 5 seeds × 10 runs | **done, 50/50, no failures** |
| Main sweep uci, 5 seeds × 10 runs | **done, 50/50, no failures — results invalid (edge-feature problem, section 5)** |
| tgbl-uci loads with py-tgb 2.3.0 | yes (59,835 events; 1,899 sources/destinations in the raw edge list, 3,799 node ids after py-tgb's id mapping; 1,000 negatives per event) |
| 1. tgbl-review-v2 | **skipped by your decision** (cost) |
| 2. Ablations on wiki | **deferred by your decision**; `train.train_frac` implemented and tested (`7ae4904`); plans ready (`sweeps/ablations_wiki.json`, 125 runs) |
| 3. GoogleLocal loader | written and verified (section 7); you approved A–D after it was described; **you stopped it** at ~06:25 UTC 2026-11-12 before any fine-tune |
| 4. `pretrain.var_weight=0.1` | not needed on wiki (no collapse, section 6); on uci the degenerate representations come from the input, not from pretraining (section 5), so var_weight is not the fix |
| 5. Seeds 5–9 | not run (your decision); B − D on wiki stays unresolved (±0.024) |
| EMA-target fine-tune diagnostic | not run |

The handoff says "10 supervised runs and 2 pretraining runs per seed"; the README sweep it points to has 8
supervised + 2 pretraining = 10 runs per seed, which is what ran.

## 3. Sanity gates and baseline comparison

**Gates 1–2 (evaluation pipeline), EdgeBank on tgbl-wiki-v2:**

| | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 1` | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 200` | 0.5267 | 0.5997 | 0.4947 | 0.5710 |
| TGB leaderboard tgbl-wiki-v2 [1] | 0.527 | 0.600 | 0.495 | 0.571 |

`--bs 1` matches `run_edgebank.py` to 4 decimals and `--bs 200` reproduces the leaderboard: the evaluation
pipeline (official negatives, tie handling, MRR) is correct.

**Gate 3, tgbl-wiki-v2.** Run before the sweep (seed 0, `/vol/runs_bench/`, code `7ae4904`): A_scratch test 0.4366
(loss 0.62 → 0.23, subsampled val MRR 0.19 → 0.48), A_scratch_pairfeats test 0.7989 (loss 0.53 → 0.21, val
0.73 → 0.80); group sizes add up (21,077 repeated + 2,544 new = 23,621; 2,493 low-history). The sweep's seed-0
A_scratch gave 0.4376, so runs are not bit-reproducible at a fixed seed (GPU nondeterminism). 5-seed sweep values
vs published:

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

**Gate 4 (collapse), wiki.** No collapse (section 6). The gate run showed a transient, recovered dip: context RankMe
102 (init) → 54 (epoch 1), mean cosine 0.93 at epochs 1–2, back to 113 by epoch 5 and 134 at epoch 30
(`/vol/runs_bench/l40s_k3/tgbl-wiki-v2/pretrain_jepa/seed0/metrics.json`).

**tgbl-uci EdgeBank** (no official leaderboard; py-tgb ships tgbl-uci as a supplementary dataset since 2.1.0):

| | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.1143 | 0.2300 | 0.1084 | 0.3234 |
| `edgebank_tgb_reference.py --bs 1` | 0.1143 | 0.2300 | 0.1086 | 0.3240 |
| `edgebank_tgb_reference.py --bs 200` | 0.0817 | 0.1601 | 0.0785 | 0.2216 |
| Qarkaxhija & Scholtes 2026 [3] (stronger variant, shipped candidates) | – | – | – | 0.3240 event-wise, 0.2216 batch-200 |

[3] matches our TGB-protocol EdgeBank exactly. On uci test, `--bs 1` and strict time differ (0.1086 vs 0.1084;
0.3240 vs 0.3234): 144 of 8,976 uci test events share a timestamp with the previous event, which TGB's per-event
update lets them see and strict-time evaluation does not (validation agrees exactly). TGTalker [4] reports TGN
0.051 ± 0.011 on UCI with its own negatives; its EdgeBank values (∞ 0.079, tw 0.222) match our batch-200 EdgeBank,
suggesting the same candidates.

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

### Reading (wiki)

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

## 5. Results: tgbl-uci — INVALID (edge-feature problem)

**What is wrong.** py-tgb 2.3.0's tgbl-uci stores a 1-dimensional `msg` that is the event index: values 1, 2, …,
59,835 (min 1, max 59,835, all distinct; checked on the Volume's `ml_tgbl-uci_edge.pkl`). Our loader treats any
non-empty `msg` as an edge feature, so every history token of the encoder receives a raw value up to ~6·10⁴ through
`in_proj`. That one input dominates the tokens: the representations are degenerate **already at initialisation**
(context RankMe 3.3–3.5 of 172 at init for every uci pretraining run; wiki ≈ 100) and stay so (final RankMe 3.1–4.5,
mean cosine 0.85–0.94). This affects every uci learned-model run equally (A, B, C, D, with and without pair
features); EdgeBank is unaffected. It is a data/loader problem, not representation collapse caused by pretraining.
Symptoms visible in the numbers: A_scratch (0.18 test) far below EdgeBank tw (0.32); D_cpc_ft unstable across seeds
(epochs 50, 6, 8, 41, 49; ± 0.039). Wiki is unaffected (its 172-d features are standardised: mean 0, SD 0.99).

**Proposed fix (not applied):** do not use tgbl-uci's `msg` as a feature (it is an id, not a feature), e.g. a config
key `data.use_edge_feat: false` set in `configs/uci.yaml`, as a separate commit with a test; then rerun all 50 uci
runs (≈ 35 min on 10 L40S, ≈ $5–10). Needs your approval.

The tables below are as printed; **do not draw conclusions from them.** For the record, B − A on test is null on
every group (overall +0.0029 ± 0.0048, new +0.0003 ± 0.0022, low-history +0.0019 ± 0.0066).

#### tgbl-uci (test MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.1823 ± 0.0031 | 0.2202 ± 0.0035 | 0.0882 ± 0.0027 | 0.1546 ± 0.0062 | 8976 / 6399 / 2577 / 430 | 25,9,8,9,9 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.4084 ± 0.0096 | 0.5597 ± 0.0125 | 0.0327 ± 0.0057 | 0.3750 ± 0.0186 | 8976 / 6399 / 2577 / 430 | 50,39,45,26,49 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.1852 ± 0.0018 | 0.2241 ± 0.0026 | 0.0885 ± 0.0005 | 0.1565 ± 0.0051 | 8976 / 6399 / 2577 / 430 | 9,18,7,8,8 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.4116 ± 0.0066 | 0.5648 ± 0.0059 | 0.0311 ± 0.0085 | 0.3664 ± 0.0285 | 8976 / 6399 / 2577 / 430 | 40,50,50,50,50 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.1788 ± 0.0057 | 0.2165 ± 0.0076 | 0.0851 ± 0.0029 | 0.1487 ± 0.0119 | 8976 / 6399 / 2577 / 430 | 16,15,11,6,13 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.3920 ± 0.0012 | 0.5380 ± 0.0018 | 0.0293 ± 0.0009 | 0.3751 ± 0.0032 | 8976 / 6399 / 2577 / 430 | 43,41,38,43,35 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.2171 ± 0.0392 | 0.2677 ± 0.0533 | 0.0913 ± 0.0082 | 0.1773 ± 0.0252 | 8976 / 6399 / 2577 / 430 | 50,6,8,41,49 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.4114 ± 0.0043 | 0.5630 ± 0.0047 | 0.0348 ± 0.0035 | 0.3827 ± 0.0126 | 8976 / 6399 / 2577 / 430 | 50,50,37,50,50 | yes |
| edgebank_tw | 1 (0) | 0.3234 | 0.4528 | 0.0020 | 0.2497 | 8976 / 6399 / 2577 / 430 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.1084 | 0.1513 | 0.0019 | 0.2888 | 8976 / 6399 / 2577 / 430 | 0 | yes |

#### tgbl-uci: paired test MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0029 ± 0.0048 | 0.0040 ± 0.0060 | 0.0003 ± 0.0022 | 0.0019 ± 0.0066 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | -0.0035 ± 0.0078 | -0.0036 ± 0.0102 | -0.0031 ± 0.0036 | -0.0059 ± 0.0099 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0348 ± 0.0375 | 0.0476 ± 0.0519 | 0.0031 ± 0.0072 | 0.0226 ± 0.0260 |

#### tgbl-uci: paired test MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.0032 ± 0.0159 | 0.0052 ± 0.0181 | -0.0016 ± 0.0118 | -0.0086 ± 0.0352 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0164 ± 0.0092 | -0.0216 ± 0.0123 | -0.0034 ± 0.0062 | 0.0001 ± 0.0206 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.0030 ± 0.0105 | 0.0033 ± 0.0134 | 0.0021 ± 0.0071 | 0.0077 ± 0.0270 |

#### tgbl-uci: paired test MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | -0.0319 ± 0.0398 | -0.0436 ± 0.0543 | -0.0028 ± 0.0080 | -0.0208 ± 0.0250 |

#### tgbl-uci (val MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.0762 ± 0.0016 | 0.0991 ± 0.0010 | 0.0376 ± 0.0028 | 0.0314 ± 0.0008 | 8975 / 5630 / 3345 / 742 | 25,9,8,9,9 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.3163 ± 0.0069 | 0.4937 ± 0.0100 | 0.0178 ± 0.0020 | 0.2788 ± 0.0069 | 8975 / 5630 / 3345 / 742 | 50,39,45,26,49 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.0774 ± 0.0012 | 0.1008 ± 0.0013 | 0.0381 ± 0.0020 | 0.0313 ± 0.0009 | 8975 / 5630 / 3345 / 742 | 9,18,7,8,8 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.3192 ± 0.0021 | 0.4979 ± 0.0028 | 0.0184 ± 0.0010 | 0.2797 ± 0.0023 | 8975 / 5630 / 3345 / 742 | 40,50,50,50,50 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.0805 ± 0.0025 | 0.1060 ± 0.0035 | 0.0375 ± 0.0016 | 0.0306 ± 0.0012 | 8975 / 5630 / 3345 / 742 | 16,15,11,6,13 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.3018 ± 0.0003 | 0.4728 ± 0.0003 | 0.0139 ± 0.0003 | 0.2717 ± 0.0014 | 8975 / 5630 / 3345 / 742 | 43,41,38,43,35 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.1426 ± 0.0766 | 0.1913 ± 0.1066 | 0.0606 ± 0.0261 | 0.0685 ± 0.0409 | 8975 / 5630 / 3345 / 742 | 50,6,8,41,49 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.3169 ± 0.0018 | 0.4948 ± 0.0028 | 0.0176 ± 0.0004 | 0.2775 ± 0.0020 | 8975 / 5630 / 3345 / 742 | 50,50,37,50,50 | yes |
| edgebank_tw | 1 (0) | 0.2300 | 0.3654 | 0.0020 | 0.2288 | 8975 / 5630 / 3345 / 742 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.1143 | 0.1810 | 0.0019 | 0.2379 | 8975 / 5630 / 3345 / 742 | 0 | yes |

#### tgbl-uci: paired val MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0012 ± 0.0025 | 0.0017 ± 0.0023 | 0.0005 ± 0.0035 | -0.0001 ± 0.0007 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | 0.0043 ± 0.0027 | 0.0069 ± 0.0039 | -0.0001 ± 0.0024 | -0.0008 ± 0.0014 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0664 ± 0.0759 | 0.0921 ± 0.1061 | 0.0230 ± 0.0252 | 0.0371 ± 0.0413 |

#### tgbl-uci: paired val MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.0028 ± 0.0089 | 0.0042 ± 0.0125 | 0.0006 ± 0.0030 | 0.0009 ± 0.0087 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0146 ± 0.0070 | -0.0209 ± 0.0101 | -0.0039 ± 0.0020 | -0.0071 ± 0.0081 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.0006 ± 0.0075 | 0.0010 ± 0.0108 | -0.0002 ± 0.0021 | -0.0013 ± 0.0075 |

#### tgbl-uci: paired val MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | -0.0651 ± 0.0777 | -0.0905 ± 0.1076 | -0.0225 ± 0.0275 | -0.0372 ± 0.0411 |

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
| pretrain_cpc | 0 | 30/30 | 6.9409 | 3.4 | 4.3 | 0.319 | 0.862 | 4.1 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.3 |
| pretrain_cpc | 1 | 30/30 | 6.9506 | 3.5 | 4.3 | 0.330 | 0.859 | 4.1 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.6 |
| pretrain_cpc | 2 | 30/30 | 6.9494 | 3.4 | 4.4 | 0.330 | 0.856 | 4.3 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.4 |
| pretrain_cpc | 3 | 30/30 | 6.9533 | 3.3 | 4.5 | 0.330 | 0.855 | 4.3 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.6 |
| pretrain_cpc | 4 | 30/30 | 6.9316 | 3.4 | 4.4 | 0.336 | 0.853 | 4.3 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.2 |
| pretrain_jepa | 0 | 30/30 | 0.0251 | 3.4 | 3.3 | 0.193 | 0.941 | 3.2 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.6 |
| pretrain_jepa | 1 | 30/30 | 0.0267 | 3.5 | 3.7 | 0.217 | 0.933 | 3.6 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.2 |
| pretrain_jepa | 2 | 30/30 | 0.0254 | 3.4 | 3.4 | 0.200 | 0.938 | 3.3 | 1:1.000 2:0.970 4:0.921 8:0.847 | 1.6 |
| pretrain_jepa | 3 | 30/30 | 0.0251 | 3.3 | 3.1 | 0.202 | 0.940 | 3.0 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.2 |
| pretrain_jepa | 4 | 30/30 | 0.0275 | 3.4 | 3.8 | 0.223 | 0.929 | 3.7 | 1:1.000 2:0.970 4:0.921 8:0.847 | 2.1 |

uci: degenerate from initialisation because of the edge-feature problem (section 5), not a pretraining collapse.

GoogleLocal (3 completed runs, unused): pretrain_jepa seed 0 — loss 0.3404, ctx RankMe 108.3 (init 93.2), std
0.584, mean cos 0.173, tgt RankMe 108.3; pretrain_jepa seed 1 — 0.3148, 114.5 (93.0), 0.540, 0.185, 114.4;
pretrain_cpc seed 0 — 4.8848, 126.1 (93.2), 0.452, 0.226, 126.0. Valid-target fraction h1/2/4/8: 1.000 / 0.870 /
0.609 / 0.376. No collapse.

## 7. GoogleLocal loader (TGB-Seq), for your review

`tgjepa/data/tgbseq.py` (dispatched from `load_dataset("GoogleLocal")`), `configs/googlelocal.yaml`,
`tests/test_tgbseq.py` (commits `9874b7c`, `098f232`).

- **Files**: official HuggingFace files of TGB-Seq/GoogleLocal at pinned revision `c8181335…`, sha256-checked:
  `GoogleLocal.csv` (src, dst, time, split) and `GoogleLocal_test_ns.npy` (43,546 × 100). A mismatch is an error.
- **Split**: the CSV's `split` column, exactly what TGB-Seq's loader uses (train/val/test 1,802,833 / 67,588 /
  43,546; the 70/15/15 time cut was made before degree filtering, hence 94 / 3.5 / 2.3%).
- **Test negatives**: the official file, row k = k-th test event, ids as published (places 1..267,336, users
  267,337..473,580; id 0 unused) — no remapping.
- **Validation negatives**: not published; regenerated with TGB-Seq's own sampler (seed 0, val draw then test draw,
  `randint(dst.min(), dst.max())` with exclusive high, whole-row resampling on collision). Loading fails unless the
  recipe reproduces the published test file bit-exactly, which it does on the real data (verified on Modal). TGB-Seq's
  example scripts validate with 1 random negative and AP; 100 regenerated negatives + MRR is our choice.
- **Metric**: same tie handling as TGB-Seq's evaluator (rank = 1 + #greater + 0.5·#equal over all 100 columns;
  duplicates within a row counted, as theirs). **No features** (as the TGB-Seq leaderboard). Every val/test edge is
  a new pair, so the repeated group is empty. Published test MRR without features [5]: TGN 54.13 ± 1.97 %,
  DyGFormer 18.39 ± 0.02 %.
- **Runs**: 3 pretraining runs completed (pretrain_jepa seeds 0–1, pretrain_cpc seed 0; 145–150 min each); 6 more
  (pretrain_cpc seeds 1–3, pretrain_jepa seeds 2–4) were killed when you stopped GoogleLocal, and pretrain_cpc seed 4
  never started. No fine-tune ran.

## 8. Environment, validity, commits, wall-clock, launcher

**Environment** (all runs): Modal, NVIDIA L40S 46 GB, driver 610.57.04 (CUDA UMD 13.3), 1 GPU per run, Linux 4.19
(gVisor), Python 3.10.17, torch 2.6.0+cu124 (CUDA 12.4, cuDNN 9.1.0.70), torch_geometric 2.8.1, py-tgb 2.3.0,
numpy 2.2.6, pandas 2.3.3, PyYAML 6.0.3, tqdm 4.70.1, scipy 1.15.3, pytest 9.2.0. **Deviations from the pins in
`pyproject.toml`: none.** Differences from the development machine (not pins): Python 3.10.17 (dev 3.10.11), Linux,
L40S instead of RTX 2070 SUPER. Full `pip freeze` / `nvidia-smi`: `/vol/logs/env/098f23286e_L40S.txt`. H100 and L4
had no capacity on this account; L40S was used throughout. One run per GPU: a supervised run already keeps the L40S
at ~92% utilisation (pretraining 47–75%), and three runs per GPU gave only ~1.25x throughput in the benchmark.

**Validity constraints from the handoff:** (1) default hyperparameters — the only `--set` overrides in
`sweeps/main_wiki.json` / `sweeps/main_uci.json` are `scorer.pair_feats=true` and `pretrain.loss=infonce`;
(2) `train.max_minutes` and `pretrain.max_minutes` are null in `configs/base.yaml` and never overridden; (3) A, B,
C, D ran interleaved in the same launches, same GPU type and container image (env key `4092cb1b91c56a69` = Python,
torch build, pins, GPU type); (4) fine-tune seed k loaded pretraining seed k (`--init-encoder
runs/<ds>/pretrain_*/seed<k>/ckpt.pt` in every argv; `pretrain_seed` checked); (5) nothing selected on test: early
stopping uses the validation subsample, GPU setup chosen on benchmark throughput, scope decisions were yours.

**Commits per run:** all learned-model and pretraining runs and the uci EdgeBank runs used code commit `9874b7c`
(last commit touching `tgjepa/`, `configs/`, `pyproject.toml` and the run scripts; `CODE_PATHS` in
`scripts/modal_sweep.py`) and env key `4092cb1b91c56a69`. The wiki EdgeBank runs used `7ae4904` (launcher `99230d6`,
no env key). Launcher commits differ between launches (`99230d6`, `0c38932`, `b714d29`, `5715c06`) only in launcher
and plan-generator code. Per run: section 10 and `/vol/logs/<run dir>/attempt<n>.json` (argv, commits, GPU,
wall-clock, utilisation, memory).

**Wall-clock per run** (L40S, minutes, mean [min–max] over 5 seeds):

| setup | tgbl-wiki-v2 | tgbl-uci |
|---|---|---|
| A_scratch | 9.2 [7.7–11.5] | 3.9 [3.2–6.3] |
| A_scratch_pairfeats | 6.7 [6.5–6.9] | 10.0 [7.0–12.0] |
| pretrain_jepa | 5.3 [4.4–6.1] | 2.1 [1.7–2.3] |
| pretrain_cpc | 5.7 [4.5–6.1] | 2.1 [1.7–2.5] |
| B_jepa_ft | 12.3 [10.5–15.0] | 3.6 [3.0–5.5] |
| B_jepa_ft_pairfeats | 6.7 [6.1–7.1] | 11.3 [10.0–12.1] |
| C_jepa_frozen | 12.1 [10.1–14.5] | 3.8 [2.7–4.5] |
| C_jepa_frozen_pairfeats | 8.8 [7.3–10.8] | 9.3 [8.3–10.1] |
| D_cpc_ft | 14.1 [11.3–16.6] | 7.6 [2.9–11.4] |
| D_cpc_ft_pairfeats | 6.6 [6.5–6.8] | 11.3 [9.4–12.0] |

GoogleLocal pretraining: 145–150 min. Wall-clock includes data loading and the final full val + test evaluation.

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
| `ebc40e1` | plan generator: wiki ablation plans, plan merging, priorities |
| `99230d6` | benchmark plans for H100 / L40S |
| `9874b7c` | TGB-Seq loader (GoogleLocal) with official split and negatives, with tests |
| `098f232` | test fix: the corrupted-file test now really changes the file |
| `0c38932` | launcher: fixes from an adversarial review (leases, poll errors, attempt records, dependency checks); GoogleLocal plan |
| `46bf6c7` | report collector and archive entrypoints |
| `b714d29` | launcher: spawn the scheduler instead of awaiting it; wait on live leases |
| `5715c06` | plans: EdgeBank references for tgbl-uci |
| (this commit) | this report |

Changes to experiment code: `7ae4904` adds `train.train_frac` to `tgjepa/train/supervised.py` (default null, not set
in any reported run; two extra `metrics.json` keys), `9874b7c` adds a TGB-Seq branch to `load_dataset`. The model,
pretraining, evaluation, grouping and summarize code are unchanged. The uci edge-feature problem (section 5) is not
yet fixed.

## 9. Failures, reruns, skipped, caveats

- **No run exited non-zero** in any launch.
- **Scheduler loss (`main_all_v1`)**: at ~03:19 UTC the scheduler call died when the local Modal client's auth token
  expired while waiting on it (`AuthError: Jwt is expired`). Started runs finished normally; nothing new started for
  ~1 h. Fixed in `b714d29`, relaunched as `main_all_v2` (skipped the 15 completed runs). No result affected.
- **GoogleLocal stopped (your decision, ~06:25 UTC)**: both scheduler apps were stopped, killing 6 GoogleLocal
  pretraining runs and the 4 uci runs in flight (A_scratch_pairfeats seed 4, B_jepa_ft_pairfeats seed 0,
  C_jepa_frozen_pairfeats seed 0, D_cpc_ft seed 0). Those 4 were rerun from scratch by `uci_v3` (attempt 2; attempt 1
  recorded as lost). The 6 killed GoogleLocal attempts still show state `running` in their logs.
- **Found, not fixed: tgbl-uci edge feature = event index** (section 5). All 50 uci learned-model runs affected.
- **Skipped by your decision**: tgbl-review, wiki ablations, GoogleLocal sweep, seeds 5–9, EMA-encoder diagnostic.
- **Benchmark runs** (`/vol/runs_bench/`, not part of the results): seed-0 A, A_pf, pretrain_jepa on L40S, alone
  and three to a GPU.
- **Statistical caveats**: 5 seeds; t-intervals over per-seed differences (df = 4) capture training randomness, not
  test-set sampling. Pairing is by seed index only (shared run seed, not shared encoder initialisation); the implied
  A–B correlation across seeds is small, so pairing barely narrows the intervals. Early stopping uses a 2,000-event
  validation subsample. Validation overstates the pretraining gain (section 4). The comparison is not
  compute-matched: B, C, D get 30 pretraining epochs (4–6 min) on top of fine-tuning; A early-stopped on its own
  (15–30 of 50 epochs).

## 10. Archive and per-run table

`runs/` + `logs/` without checkpoints: Volume `tgjepa-store`, `archives/runs_no_ckpt_20261112-071118.tar.gz` (9.1 MB, 956 files; includes every `rr_*.npy`, `groups_*.npz`, `metrics.json`, `config.yaml` and all attempt logs). Checkpoints stay on the Volume under `runs/`. Download: `modal volume get tgjepa-store archives/runs_no_ckpt_20261112-071118.tar.gz .`

### Per-run table (latest attempt per run dir)

| run dir | state | attempts | wall min | GPU | code commit | launcher commit | env key | GPU util % | GPU mem MiB | RSS MiB | runs in container |
|---|---|---|---|---|---|---|---|---|---|---|---|
| runs/GoogleLocal/pretrain_cpc/seed0 | succeeded | 1 | 150.09 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 70.7 | 4005.0 | 5559.7 | 1 |
| runs/GoogleLocal/pretrain_cpc/seed1 | running | 1 | None | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/GoogleLocal/pretrain_cpc/seed2 | running | 1 | None | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/GoogleLocal/pretrain_cpc/seed3 | running | 1 | None | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/GoogleLocal/pretrain_jepa/seed0 | succeeded | 1 | 144.81 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 72.8 | 4006.0 | 5470.0 | 1 |
| runs/GoogleLocal/pretrain_jepa/seed1 | succeeded | 1 | 148.67 | NVIDIA L40S | 9874b7c7c0 | 0c38932274 | 4092cb1b91c56a69 | 72.0 | 4005.0 | 5271.1 | 1 |
| runs/GoogleLocal/pretrain_jepa/seed2 | running | 1 | None | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/GoogleLocal/pretrain_jepa/seed3 | running | 1 | None | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/GoogleLocal/pretrain_jepa/seed4 | running | 1 | None | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/tgbl-uci/A_scratch/seed0 | succeeded | 1 | 6.31 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 98.3 | 6539.0 | 5218.0 | 1 |
| runs/tgbl-uci/A_scratch/seed1 | succeeded | 1 | 3.4 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.9 | 6541.0 | 5217.3 | 1 |
| runs/tgbl-uci/A_scratch/seed2 | succeeded | 1 | 3.19 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 89.1 | 6541.0 | 5215.1 | 1 |
| runs/tgbl-uci/A_scratch/seed3 | succeeded | 1 | 3.39 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.0 | 6541.0 | 5215.6 | 1 |
| runs/tgbl-uci/A_scratch/seed4 | succeeded | 1 | 3.38 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 95.3 | 6539.0 | 5211.5 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed0 | succeeded | 1 | 12.01 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.9 | 6542.0 | 5225.1 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed1 | succeeded | 1 | 9.62 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 94.3 | 6542.0 | 5221.1 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed2 | succeeded | 1 | 10.28 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.6 | 6541.0 | 5221.2 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed3 | succeeded | 1 | 7.01 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.0 | 6540.0 | 5226.4 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed4 | succeeded | 2 | 11.28 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.0 | 6541.0 | 5229.6 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed0 | succeeded | 1 | 3.4 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 95.0 | 6541.0 | 5204.7 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed1 | succeeded | 1 | 5.48 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.2 | 6541.0 | 5201.5 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed2 | succeeded | 1 | 2.95 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 98.4 | 6543.0 | 5213.4 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed3 | succeeded | 1 | 3.12 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.3 | 6543.0 | 5250.5 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed4 | succeeded | 1 | 3.18 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 98.7 | 6541.0 | 5205.5 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed0 | succeeded | 2 | 9.99 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.5 | 6539.0 | 5225.3 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed1 | succeeded | 1 | 11.37 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.9 | 6543.0 | 5230.5 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed2 | succeeded | 1 | 12.13 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.1 | 6541.0 | 5242.8 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed3 | succeeded | 1 | 11.62 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.5 | 6541.0 | 5224.6 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed4 | succeeded | 1 | 11.31 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.7 | 6541.0 | 5225.3 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed0 | succeeded | 1 | 4.51 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 97.5 | 6105.0 | 5153.8 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed1 | succeeded | 1 | 4.3 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.7 | 6105.0 | 5426.9 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed2 | succeeded | 1 | 3.69 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.3 | 6105.0 | 5154.6 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed3 | succeeded | 1 | 2.7 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.4 | 6103.0 | 5155.9 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed4 | succeeded | 1 | 3.96 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 94.4 | 6103.0 | 5163.0 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed0 | succeeded | 2 | 10.05 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 90.1 | 6101.0 | 5444.1 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed1 | succeeded | 1 | 9.12 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 97.0 | 6103.0 | 5169.8 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed2 | succeeded | 1 | 8.96 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 93.3 | 6103.0 | 5193.5 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed3 | succeeded | 1 | 9.99 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.5 | 6103.0 | 5173.6 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed4 | succeeded | 1 | 8.26 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.8 | 6102.0 | 5166.2 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed0 | succeeded | 2 | 11.14 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 97.1 | 6543.0 | 5198.5 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed1 | succeeded | 1 | 2.86 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 97.8 | 6539.0 | 5218.3 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed2 | succeeded | 1 | 3.16 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 98.3 | 6543.0 | 5233.7 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed3 | succeeded | 1 | 9.45 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 97.6 | 6543.0 | 5208.7 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed4 | succeeded | 1 | 11.38 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 95.2 | 6541.0 | 5238.7 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed0 | succeeded | 1 | 11.65 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.4 | 6541.0 | 5225.2 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed1 | succeeded | 1 | 12.02 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 91.7 | 6542.0 | 5252.3 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed2 | succeeded | 1 | 9.36 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 92.2 | 6541.0 | 5233.1 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed3 | succeeded | 1 | 11.4 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 96.0 | 6543.0 | 5251.8 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed4 | succeeded | 1 | 12.01 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 89.3 | 6541.0 | 5489.9 | 1 |
| runs/tgbl-uci/edgebank_tgb_reference_bs1/seed0 | succeeded | 1 | 0.49 |  | 9874b7c7c0 | 5715c06a3c | 4092cb1b91c56a69 | None | None | 3975.7 | 1 |
| runs/tgbl-uci/edgebank_tgb_reference_bs200/seed0 | succeeded | 1 | 0.45 |  | 9874b7c7c0 | 5715c06a3c | 4092cb1b91c56a69 | None | None | 3957.3 | 1 |
| runs/tgbl-uci/edgebank_unlimited/seed0 | succeeded | 1 | 0.29 | NVIDIA L40S | 9874b7c7c0 | 5715c06a3c | 4092cb1b91c56a69 | None | None | None | 1 |
| runs/tgbl-uci/pretrain_cpc/seed0 | succeeded | 1 | 2.42 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 50.0 | 1971.0 | 5131.8 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed1 | succeeded | 1 | 1.7 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 74.4 | 1973.0 | 5151.0 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed2 | succeeded | 1 | 2.5 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 47.2 | 1971.0 | 5145.2 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed3 | succeeded | 1 | 1.69 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 72.6 | 1971.0 | 5132.5 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed4 | succeeded | 1 | 2.39 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 54.1 | 1972.0 | 5159.4 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed0 | succeeded | 1 | 1.71 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 72.7 | 1971.0 | 5124.7 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed1 | succeeded | 1 | 2.31 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 56.8 | 1972.0 | 5120.1 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed2 | succeeded | 1 | 1.67 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 73.9 | 1971.0 | 5127.0 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed3 | succeeded | 1 | 2.33 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 52.0 | 1972.0 | 5125.7 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed4 | succeeded | 1 | 2.25 | NVIDIA L40S | 9874b7c7c0 | b714d29297 | 4092cb1b91c56a69 | 53.9 | 1973.0 | 5121.6 | 1 |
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

### Non-succeeded attempts as recorded (GoogleLocal `running` = killed when stopped; uci `lost` = killed, rerun)

- runs/GoogleLocal/pretrain_cpc/seed1 attempt 1: running (exit None, launch main_all_v2, 2026-11-12 04:25:50 UTC) 
- runs/GoogleLocal/pretrain_cpc/seed2 attempt 1: running (exit None, launch main_all_v2, 2026-11-12 04:34:47 UTC) 
- runs/GoogleLocal/pretrain_cpc/seed3 attempt 1: running (exit None, launch gl_assist_v1, 2026-11-12 05:40:02 UTC) 
- runs/GoogleLocal/pretrain_jepa/seed2 attempt 1: running (exit None, launch main_all_v2, 2026-11-12 04:27:15 UTC) 
- runs/GoogleLocal/pretrain_jepa/seed3 attempt 1: running (exit None, launch gl_assist_v1, 2026-11-12 05:39:55 UTC) 
- runs/GoogleLocal/pretrain_jepa/seed4 attempt 1: running (exit None, launch gl_assist_v1, 2026-11-12 05:40:02 UTC) 
- runs/tgbl-uci/A_scratch_pairfeats/seed4 attempt 1: lost (exit None, launch main_all_v2, 2026-11-12 06:14:33 UTC) 
- runs/tgbl-uci/B_jepa_ft_pairfeats/seed0 attempt 1: lost (exit None, launch main_all_v2, 2026-11-12 06:19:06 UTC) 
- runs/tgbl-uci/C_jepa_frozen_pairfeats/seed0 attempt 1: lost (exit None, launch main_all_v2, 2026-11-12 06:20:52 UTC) 
- runs/tgbl-uci/D_cpc_ft/seed0 attempt 1: lost (exit None, launch main_all_v2, 2026-11-12 06:25:23 UTC)

## References

[1] TGB leaderboard, tgbl-wiki-v2: https://tgb.complexdatalab.com/docs/leader_linkprop/ (read 2026-11-11).
[2] Huang et al., Temporal Graph Benchmark for Machine Learning on Temporal Graphs, arXiv:2307.01026v2, Table 2a.
[3] Qarkaxhija & Scholtes, Do Temporal Link Predictors Need Learned Memory?, arXiv:2609.35364v1, Tables 1 and 5.
[4] Huang et al., Are Large Language Models Good Temporal Graph Learners? (TGTalker), arXiv:2506.05393v1, Table 3.
[5] Yi et al., TGB-Seq Benchmark, ICLR 2025, arXiv:2502.02975v3, Table 3; https://tgb-seq.github.io/leaderboard/.
