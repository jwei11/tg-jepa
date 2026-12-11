# TG-JEPA follow-ups on Colab (plan fixed before any run)

Written 2026-12-09, after the round-2 report (`docs/final_report.md`, branch `round2-lean`) and the failure analysis
(`docs/failure_analysis_report.md`, branch `main`). This file is committed **before** the code and the runs it
describes; the run plan JSONs are generated from `scripts/sweep_plan.py followups` and committed with the code.
Any later change to this plan goes into a dated "Changes" section at the end, with the reason, before the affected
runs start.

## 0. Status of these runs

- **Exploratory follow-ups, not part of the pre-registered analysis** (`HANDOFF.md` section 4). Nothing here can
  change the round-2 verdict ("research hypothesis not supported"; H-new "worse" on GoogleLocal). The paper reports
  them in a separate, clearly labelled section.
- Every comparison listed in section 3 is reported, whatever it shows. No variant is selected, on val or on test;
  all variants are fixed below. There is no multiplicity correction; the number of comparisons is stated with the
  results.

## 1. Setting

- **Hardware:** one Google Colab A100 runtime. Runs share the GPU (`run_plan.py --slots-per-gpu`), one process per
  run. All runs of a comparison are on Colab, so paired deltas never mix hardware. Round-2 runs (Sherlock) are
  never paired with Colab runs; they are only shown side by side, descriptively (section 3, F0).
- **Code:** branch `followups` of the round-2 code (`c669e8a` + the follow-up commits). Default behaviour is
  unchanged by those commits (tests). Every run records its code commit; all runs of one comparison must share it
  (`scripts/stats.py --code-commit`).
- **Runs root:** `runs_colab/` (logs in `logs/`), so nothing mixes with round-2 `runs/`.
- **Seeds:** 0-4 for every setup, fine-tune seed k loads pretraining seed k. Default hyperparameters except the one
  setting each variant changes. No wall-clock caps. Early stopping as in round 2 (val subsample, patience 5).
- **Stopping rule:** if time or Colab compute runs out, blocks are cut in the reverse of the priority order in
  section 2, and within a block whole seeds are cut from the top (seed 4 first). The cut is decided by time only,
  never by results, and the report states which seeds each comparison has.

## 2. Blocks (priority order)

| block | dataset | setups (5 seeds each) | changed setting | question |
|---|---|---|---|---|
| F0 | wiki, uci | `pretrain_jepa`, `A_scratch`, `B_jepa_ft` | none (round-2 defaults) | references for F1-F4 on Colab; does Colab reproduce round 2? |
| F1 | wiki | `A_scratch_frac10_min50`, `B_jepa_ft_frac10_min50` (B loads F0 `pretrain_jepa`) | `train.train_frac=0.1 train.min_epochs=50` (both) | is the 10%-label gain (+0.141 in round 2) real once scratch cannot stop on the plateau? |
| F2 | uci, wiki | `pretrain_jepa_var01`, `B_jepa_ft_var01` | `pretrain.var_weight=0.1` (pretraining only) | does preventing JEPA's (partial) collapse change B − A? |
| F3 | wiki | `pretrain_jepa_pt60` + `B_jepa_ft_pt60`; `pretrain_jepa_h1` + `B_jepa_ft_h1`; `pretrain_jepa_predmlp` + `B_jepa_ft_predmlp` | `pretrain.epochs=60`; `pretrain.horizons=[1]`; `predictor.type=mlp` | is the null result sensitive to the default pretraining settings? |
| F4 | wiki | `B_jepa_ft_ema` (loads F0 `pretrain_jepa`, `--init-encoder-key target_encoder`) | fine-tune from the EMA target encoder | does the standard JEPA practice of using the target encoder change B − A? |
| F5a | wiki | `A_scratch_paths` | `scorer.path_feats=true` | do three-hop path features help new pairs inside a trained model? |
| F5b | GoogleLocal | `A_scratch`, `A_scratch_paths`, `pretrain_cpc`, `D_cpc_ft`, `D_cpc_ft_paths` | `scorer.path_feats=true` | does the failure analysis's best probe (frozen CPC + paths) carry over to fully trained models? |

Not run (decided now): D at 10% labels; JEPA + paths on GoogleLocal (the failure analysis found frozen JEPA adds
+0.002 over the path features alone); ablations of `model.L` and `model.d` (they need their own A references);
`tgbl-review-v2`; any learning-rate search.

F5b is the most expensive block (about 10 GPU-hours per seed at round-2 speeds). It runs seeds in order 0, 1, 2, 3,
4 alongside the other blocks and is the first block cut by the stopping rule (section 1). With fewer than 3 seeds it
is reported as a **pilot**: per-seed numbers and the bootstrap interval only, no label (section 4).

## 3. Comparisons (all paired by seed, same dataset, same code commit, test and val)

| id | X − Y | dataset |
|---|---|---|
| F0 | `B_jepa_ft − A_scratch` (Colab); Colab vs round-2 means of A and B, side by side, descriptive | wiki, uci |
| F1 | `B_jepa_ft_frac10_min50 − A_scratch_frac10_min50` | wiki |
| F2 | `B_jepa_ft_var01 − A_scratch`; `B_jepa_ft_var01 − B_jepa_ft`; collapse metrics of `pretrain_jepa_var01` vs `pretrain_jepa` | uci, wiki |
| F3 | for v in {pt60, h1, predmlp}: `B_jepa_ft_v − A_scratch`; `B_jepa_ft_v − B_jepa_ft` | wiki |
| F4 | `B_jepa_ft_ema − A_scratch`; `B_jepa_ft_ema − B_jepa_ft` | wiki |
| F5a | `A_scratch_paths − A_scratch` | wiki |
| F5b | `A_scratch_paths − A_scratch`; `D_cpc_ft_paths − D_cpc_ft`; `D_cpc_ft_paths − A_scratch_paths`; `D_cpc_ft − A_scratch` (Colab reproduction of round 2's D − A) | GoogleLocal |

Groups: overall, repeated, new, low-history (GoogleLocal: overall = new; no repeated pairs). Statistics:
`scripts/stats.py` exactly as in round 2 (per-seed paired t-interval and the event-level circular block bootstrap,
blocks of 500, 10,000 resamples). Val is reported on the events outside the early-stopping subsample
(`excl_selection`). Total: 24 comparisons, each in 3-4 groups.

## 4. Labels (fixed now; test split, val shown beside it)

For each comparison and group, the first that applies:
1. **better**: both 95% intervals above 0.
2. **worse**: both below 0.
3. **no effect**: both inside [−0.01, +0.01].
4. **inconclusive**: otherwise.

With fewer than 3 seeds, no label: the bootstrap interval and per-seed values only ("pilot").

**What each outcome means for the paper (fixed now):**
- **F1.** "better" overall → report the size of the 10%-label gain with `min_epochs` (it replaces the round-2 +0.141,
  which stays in the appendix with its caveat). Otherwise → the round-2 10%-label gain is reported as an
  early-stopping artifact.
- **F2-F4.** If any variant is "better" than `A_scratch` on wiki or uci **new pairs** or **low-history sources**, the
  paper says: "a JEPA setting that helps on <dataset> <group> exists; it was not tested on GoogleLocal". If none is
  → "the null result on wiki and uci is robust to preventing collapse, longer pretraining, a single horizon, an MLP
  predictor and fine-tuning from the EMA encoder". F2 additionally reports whether the final context RankMe of
  `pretrain_jepa_var01` on uci is above its starting value (collapse prevented) or not.
- **F5.** "better" for `A_scratch_paths − A_scratch` on new pairs (wiki) or overall (GoogleLocal) → "pair-level path
  features help trained models on new pairs", with the size. The F5b pilot (if fewer than 3 seeds) supports only
  "a pilot suggests ...".
- **F0.** If Colab `B_jepa_ft − A_scratch` on wiki differs in sign from round 2 on overall or low-history, say so
  next to every F1-F4 result (they use Colab references).

## 5. Path features (F5): definition, fixed now

`scorer.path_feats=true` appends three pair features to the scorer input, computed from the same strictly-earlier
histories as the encoder (`HistoryIndex.query`, time strictly before the query time t). With `K = scorer.path_L`
(default: `model.L` = 32):

- hop 1: the K most recent events of u before t give intermediate nodes p (with multiplicity);
- hop 2: for each p, the K most recent events of p before t give nodes w, **excluding w = u**;
- hop 3: for each w, the K most recent events of w before t give end nodes x.

For a candidate v: `c` = number of (hop-1 slot, hop-2 slot, hop-3 slot) walks ending at x = v;
`r` = sum over those walks of 1 / (n_p · n_w), with n_p, n_w the number of valid history slots of p and w (at most
K; resource-allocation weighting). Features: `log1p(c)`, `r`, `1[c > 0]`.

These definitions are ours. The failure analysis's code (`fa_core.py`) is not in the repository, so its path
features may differ, and its numbers (0.537 path scorer, 0.565 frozen CPC + paths) are not directly comparable.

## 6. Outputs

`runs_colab/` and `logs/` (copied to Google Drive), `stats_colab/*.json` from `scripts/stats.py`, the
`summarize.py --runs runs_colab` tables, and a short results note `docs/followups_results.md` that lists every
comparison of section 3 with its label, the seeds behind it, the code commit and the GPU.

## Changes

- 2026-12-09, before any run: section 3 said "Total: 24 comparisons"; the table lists **20** (F0 2, F1 1, F2 4,
  F3 6, F4 2, F5a 1, F5b 4). The count is corrected here; the comparisons themselves are unchanged.
- 2026-12-09, before any run (evidence audit, `docs/evidence_audit.md` section 4, changes 2 and 3):
  1. **Seeds 5-9 replace 0-4 everywhere** (section 1). Fine-tune seed k still loads pretraining seed k. F0 is then an
     independent replication of round 2's wiki and uci B − A, not a re-measurement of the same seeds on other hardware.
     Priorities use the seed's position (5 = first), so the stopping rule still cuts the last seeds first.
  2. **One confirmatory test, fixed now:** F0 on wiki, group **low-history**, `B_jepa_ft − A_scratch` (Colab, test
     split, seeds 5-9). It **replicates** round 2's lead (+0.0233, Holm p 0.093) if the mean difference is > 0 and
     both 95% intervals (per-seed t and block bootstrap) lie above 0. Single test, α = 0.05, no other test is
     confirmatory. Any other outcome is reported as "did not replicate", with the numbers.
  3. **First Colab budget (about 52 compute units): blocks F0, F1 and F2 only, on wiki and uci**
     (`sweeps/followups_budget.json`, 60 runs; `scripts/sweep_plan.py followups-budget`). These are the same jobs, run
     dirs and priorities as `sweeps/followups.json`, so later budgets add to them. F3, F4, F5a and all GoogleLocal runs
     wait for more units. F5b is expected to be replaced by a fixed-length GoogleLocal A vs B check (audit change 3);
     that replacement will be written here, before it runs.
- 2026-12-09, before any result was seen (runs launched 15:08 UTC): **hardware is one Colab L4, not an A100.** No A100 was
  available all day ("Service Unavailable" on every request). Every run of the first budget (`sweeps/followups_budget.json`)
  runs on the same L4 runtime, 3 runs at a time, so paired comparisons still never mix hardware. Software on the runtime:
  Python 3.13.16 and torch 2.6.0+cu124 (round 2 used Python 3.10.17 with the same torch). Pre-launch checks: tests
  234 passed, 1 skipped, 1 failed under load (`test_closed_stdout_and_sighup_still_kill_every_run`, a launcher
  signal-timing test; passed when rerun alone); wiki EdgeBank test 0.5250 / 0.6440, equal to round 2.
