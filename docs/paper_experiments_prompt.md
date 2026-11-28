# Prompt: paper-grade experiments for TG-JEPA

You are running the experiments for TG-JEPA, a CS224W project that we want to turn into a publishable paper. You have plenty of GPU compute. A first round of experiments is done; your job is to fix the problems found since, then run the larger, more rigorous study that a paper needs. Work carefully: every number you produce should be able to go straight into the paper, and a null or negative result is as acceptable as a positive one. I want to know what is true.

## 1. Background you need

### The question

Does self-supervised pretraining of a temporal-graph history encoder improve future link prediction over training the same backbone from scratch, and specifically on **new pairs** (pairs that never interacted before) and **low-history nodes** (source has fewer than 5 earlier events)? Metric: MRR against each benchmark's official negatives, overall and per group (repeated / new / low-history).

Setups (all share the encoder and scorer):
- **A** scratch: supervised only (reference)
- **B** JEPA pretrain, then fine-tune
- **C** JEPA pretrain, encoder frozen, scorer only
- **D** CPC-style InfoNCE pretrain, then fine-tune (control: same anchors, targets and predictor; only the loss differs)
- each also with `scorer.pair_feats=true` (three pair co-occurrence counts added to the scorer; makes the model match DyGFormer on tgbl-wiki)

### Read first

1. `README.md`: commands, run-dir layout, design notes.
2. `docs/experiment_report.md`: the first round of results. Read all of it. Key facts:
   - The evaluation pipeline is verified: EdgeBank reproduces the TGB leaderboard exactly.
   - tgbl-wiki-v2: B − A = +0.049 test MRR overall, but the gain is on repeated pairs (+0.056) and low-history (+0.032), not new pairs (−0.010). CPC gives the same gain (B − D ≈ 0). With `pair_feats` the gain disappears.
   - tgbl-uci: no effect anywhere. JEPA partly collapses on uci (RankMe 90 → 56–72).
   - Validation overstates the pretraining gain relative to test.
   - Plain A (0.446) is below EdgeBank; A with pair features (0.801) matches DyGFormer (0.798).
3. `docs/experiment_handoff_prompt.md`: the instructions the first round followed. Its run-hygiene rules still apply unless this prompt overrides them.
4. `configs/base.yaml`, `tgjepa/train/pretrain.py`, `tgjepa/train/supervised.py`, `tgjepa/eval/evaluate.py`.

### Code that is not on main

The first round's code changes were made on a branch called `experiments` that was **never pushed** (see the report's section 7): `train.train_frac`, the `use_edge_feat` switch for uci, a TGB-Seq/GoogleLocal loader, and the Modal launcher, plan generator and report collector. Check `git branch -r` for it. If it is not on origin and you cannot reach it, stop and tell me; do not rewrite that code from scratch without asking. When you have it, merge it into main through a pull request, with the test suite passing.

## 2. Phase 0: fix the code (before any new run)

A code review of `tgjepa/` and `scripts/` on main found the following. Fix each one as its own commit with a test, unless marked otherwise:

1. **tgbl-uci edge feature (critical).** On main, `load_dataset` feeds tgbl-uci's `msg` (the event index) into the encoder. This is fixed only on the `experiments` branch (`use_edge_feat`); make sure the fix is on main after the merge. Then inspect `msg` for every dataset you add and record what it is.
2. **Validation selection bias.** Early stopping selects on a fixed 2,000-event subsample of val, then the full val split (containing it) is reported. Add an option to report val metrics excluding the selection subsample, and use test as the primary result throughout.
3. **Training negatives can equal the positive.** `train_supervised` samples the negative uniformly from `[dst_min, dst_max]` without excluding the true destination. Resample when `neg == dst`.
4. **Crash when val MRR is always NaN.** `best["state"]` stays None and `load_state_dict(None)` raises after training. Fail fast instead.
5. **`edgebank_tgb_reference.py` hard-codes `Evaluator(name="tgbl-wiki")`.** Use the dataset's py-tgb name.
6. **No deterministic mode.** Add a config key wired to `seed_everything(deterministic=...)` and `torch.use_deterministic_algorithms(True, warn_only=True)`. Keep it off for the sweeps (it is slower); use it only to re-check single runs.
7. **`summarize.py --delta` silently skips** a setup with no seeds in common with the reference. Print a warning.

Fixes 3 and 2 change training or reported numbers, so **every result in the paper must come from runs at the final Phase-0/1 code commit**. Rerun tgbl-wiki-v2 and tgbl-uci too; do not mix in first-round numbers.

## 3. Phase 1: new code the paper needs

Each item needs tests on synthetic data and its own commit. Keep defaults so that existing configs reproduce the current behaviour exactly.

1. **Compute-matched scratch baseline (`A_long`).** B, C and D get 30 pretraining epochs on top of fine-tuning; A does not. Add a way to give A the same total number of gradient steps on the encoder (pretraining steps + B's median fine-tune steps), e.g. a minimum epoch count before early stopping can trigger, or extra supervised epochs. This rules out "pretraining helps only because it trains longer".
2. **Target-type variants for the mechanism study.** The first round's gain landed on repeated pairs. The hypothesis to test is that this is because most future partners in pretraining targets are repeat partners. Add `pretrain.target_filter` with values:
   - `all` (default, current behaviour)
   - `new_only`: a target counts only if the anchor had no interaction with that partner strictly before the target time
   - `repeat_only`: the complement
   The filter must use only events strictly before the target time (no leakage). Log the fraction of targets of each type per horizon in `metrics.json`.
3. **Low-label regime.** `train.train_frac` exists on the `experiments` branch; make sure it subsamples supervised positives only, never pretraining events. Add 1% as well as 10%.
4. **Event-level statistics.** Add a script that, from the saved `rr_*.npy` and `groups_*.npz`, computes for any two setups:
   - the paired per-seed difference with a 95% t-interval (what `summarize.py` does now),
   - a paired bootstrap over test events for a 95% interval that also covers test-set sampling. Use the same resampled event indices for both setups, and average over seeds within each resample;
   - Holm-corrected p-values over the four groups.
5. **TGB-Seq datasets.** The loader exists on the `experiments` branch for GoogleLocal. Extend it to the other TGB-Seq link-prediction datasets that fit in memory (look up the current list and their official negatives), with tests. These are the datasets dominated by new pairs, which is where the hypothesis is actually tested.
6. **tgbl-review-v2 config.** Add `configs/review.yaml`. Check memory, pretraining time and evaluation time on one seed of A, B and pretraining first; if anything does not fit, tell me what you propose before changing the method.
7. **Tighter pairing.** Check whether, for a given seed, A and B see the same training batch order and the same training negatives. If they do not, give data order and negative sampling their own RNG streams derived from the seed, so that within a seed the only differences between setups are the encoder initialisation and pretraining. The first round found that pairing by seed barely narrowed the intervals.
8. **Time-binned evaluation.** Add an analysis script that splits the per-event reciprocal ranks of val and test into bins by event time (for example deciles of time since the end of training) and reports B − A per bin and per group. This is to explain why validation overstated the gain on wiki and why the sign on new pairs flipped between val and test.

### Analysis plan (before any Phase-2 result)

Before launching Phase 2, write `docs/paper_analysis_plan.md` and commit it. It fixes the following in advance:
- the primary hypotheses: B − A > 0 on new pairs and on low-history nodes, test MRR, per dataset, with no loss above 0.01 on repeated pairs;
- the primary comparisons and the family over which p-values are Holm-corrected (all datasets × the groups in the hypothesis);
- the decision rule: which interval must exclude 0 for a claim to count;
- which results are secondary or exploratory.

Report every primary result whatever it shows. Label anything not in the plan as exploratory.

Open one pull request for Phase 0 + Phase 1, run `python -m pytest -q`, and **show me the PR before launching Phase 2**. Note the commit hash every Phase-2 run will use.

## 4. Phase 2: experiments

All runs: 10 seeds (0–9), default hyperparameters unless the experiment varies one, every variant under its own setup name, fine-tune seed k uses pretrain seed k, no wall-clock caps, nothing selected on test.

### 2a. Sanity gates (repeat after the code changes)

1. EdgeBank: `run_edgebank.py` equals `edgebank_tgb_reference.py --bs 1`, and `--bs 200` reproduces the leaderboard on tgbl-wiki-v2 (and tgbl-review-v2 if it has a leaderboard entry).
2. One seed of A and A with pair features on tgbl-wiki-v2 lands close to the first round (0.446 and 0.801 test MRR); a large shift means a fix changed more than expected, so stop and explain.
3. One seed of each pretraining run per dataset: check collapse metrics before fine-tuning from it.
4. **Tuning parity.** Reviewers will ask whether the scratch baseline was under-tuned; plain A is below EdgeBank on both datasets. On each dataset, give A, B, A_pf and B_pf the same small budget:
   - learning rate in {3e-5, 1e-4, 3e-4};
   - 3 seeds per value;
   - select the learning rate on full validation, excluding the early-stopping subsample.

   Use each setup's selected value in 2b, with C and D taking B's value. Report the whole grid. If the selection changes the picture compared with the defaults, tell me.

### 2b. Main comparison (all datasets)

Datasets, in this order: tgbl-wiki-v2, tgbl-uci, tgbl-review-v2, then the TGB-Seq datasets (GoogleLocal first). For each: EdgeBank (both modes), and A, A_long, B, C, D, each with and without pair features.

Before the full sweep on any dataset larger than tgbl-wiki, run a one-seed pilot of A, pretraining and B, and send me the measured wall-clock and memory per run with the projected cost of the full sweep.

### 2c. Mechanism (tgbl-wiki-v2 and the two TGB-Seq datasets with the most new pairs)

- B with `target_filter` = `all`, `new_only`, `repeat_only` (and the CPC equivalents, D), each against A, per group.
- Report the fraction of new-partner targets per horizon next to each dataset's fraction of new pairs in test.
- The prediction to test: `new_only` targets move the gain from repeated pairs towards new pairs. Say plainly whether that happens.
- The time-binned B − A (Phase 1, item 8) on val and test for every 2b dataset: does the gain decay with distance from the training period?
- The first round found that frozen C_pf beat fine-tuned B_pf on low-history sources on wiki (+0.044 test). Check whether this holds on the other datasets, and report it.

### 2d. Ablations (tgbl-wiki-v2; repeat the two most informative on one TGB-Seq dataset)

Each compares B against A under the same setting, with its own pretraining run and its own A reference whenever the encoder config changes:
- `train.train_frac` in {0.01, 0.1, 1.0} (A, B, D)
- `model.L` in {16, 32, 64, 128}
- `pretrain.horizons`: [1], [1, 2], [1, 2, 4, 8]
- predictor: `predictor.type=mlp`; `predictor.n_layers` 2 vs 4
- `model.d` in {128, 172, 256}
- `pretrain.var_weight=0.1` on tgbl-uci and any dataset where JEPA RankMe drops below its initial value
- fine-tuning from the EMA encoder (`--init-encoder-key target_encoder`)

### Run hygiene (unchanged from the first round)

One single-GPU process per run, pinned with `CUDA_VISIBLE_DEVICES` (or one Modal container per run). Never two processes on the same run directory. No resume: a run that dies is rerun from the start, and fine-tuning never uses `--allow-incomplete-pretrain`. Keep the launcher in the repo, keep per-run logs with argv, commit, GPU and wall-clock.

If compute or time runs short, finish the current block at full seed count and stop; never cut seeds to cover more blocks. Priority order:
1. 2a, including tuning parity;
2. 2b on wiki, uci, review and GoogleLocal;
3. 2c;
4. the `train_frac` ablation;
5. the rest of 2b;
6. the rest of 2d.

## 5. If something looks wrong

Investigate before continuing: a setup far above published numbers, identical metrics across seeds, a frozen encoder beating fine-tuning by a wide margin, large val/test disagreements, a pretraining loss near zero, a dataset whose edge features look like ids or indices. Any code fix: separate commit with a test, rerun every affected run, and tell me what changed. Never commit `runs/` or `data/`.

## 6. What I want back

1. **A report** at `docs/paper_experiment_report.md`, in the same style as `docs/experiment_report.md`, containing:
   - environment, commit hashes, the launcher, per-run wall-clock, and every deviation from this prompt;
   - per dataset: the `summarize.py` tables (test and val), and the paired tables against A, A_long and A with pair features, with both the per-seed t-intervals and the event-level bootstrap intervals and Holm-corrected p-values;
   - per dataset, a table of A, A_pf, B and B_pf next to the published leaderboard numbers (TGB or TGB-Seq: DyGFormer, TGN, GraphMixer, EdgeBank and the current best), with sources;
   - the tuning-parity grid (2a.4);
   - the hypothesis tested directly per dataset, following `docs/paper_analysis_plan.md`: is B − A > 0 on new pairs and on low-history nodes, with no loss above 0.01 MRR on repeated pairs? Is B − D ≠ 0? Does the effect survive A_long?
   - the mechanism results (2c) and every ablation as its own table;
   - collapse metrics at the final epoch for every pretraining run;
   - every failure, rerun and skip with the reason.
2. **Figures** (PNG + the script that makes them, in `scripts/`): B − A per group per dataset with intervals; B − A against each dataset's fraction of new pairs; the `train_frac` curve; the `target_filter` comparison; B − A by time bin on val and test.
3. **All code** merged to main through reviewed pull requests, pushed to origin. Nothing important left on local-only branches.
4. **The `runs/` archive** without checkpoints, with its location, so every table can be recomputed from `rr_*.npy`.

Check in with me at these points and wait for an answer: if the `experiments` branch is unreachable; after the Phase 0 + 1 pull request and the analysis plan; after tuning parity; after each large-dataset pilot; and whenever a finding would change the plan (for example, collapse on a new dataset, or a gate failing).
