# TG-JEPA: lean final round (handout for the next agent)

You are picking up a research project mid-way. The first round of experiments is done. Your job is to fix the known
bugs, add a small amount of new code, run a **lean** final set of experiments on the user's private GPU cluster,
and write **the final verdict** on the research question. Everything you need is in this repo.

This file is the task. Where it disagrees with `docs/paper_experiments_prompt.md` (a longer, more expensive version
the user rejected) or `docs/experiment_handoff_prompt.md` (the first round), **this file wins**.

## 0. Rules (read first)

- **No pushing, no PRs, no remotes.** This repo has no git remote on purpose. Commit locally only. Do not add a
  remote, push, or open a pull request unless the user explicitly tells you to in this session.
- **One commit per fix, each with a test.** Run `python -m pytest -q` before every commit. Never commit `runs/`,
  `data/`, `logs/` or checkpoints.
- **Every number in the final report must come from runs at one code commit**, the one fixed at CHECK-IN 1
  (section 3.3), or its replacement after a section 7 fix. Do not mix in first-round numbers; they are in `reference/` only for comparison and for testing
  analysis scripts.
- **Talk to the user in short, simple language.** Give durations in minutes or hours (not UTC timestamps). When you
  produce a file the user should look at, give its full absolute path.
- **Stop and check in** at the points marked **CHECK-IN** below, and whenever something looks wrong (section 7).
  Wait for an answer before continuing.
- **Scope is fixed.** Do not run anything that is not in section 5, even if it looks useful. If you think something
  else is needed, ask first. The user cut the plan deliberately (section 8, "Not in scope").

## 1. The research question

Does self-supervised pretraining of a temporal-graph history encoder improve future link prediction over training
the same model from scratch, and specifically on

- **new pairs**: the (unordered) pair never interacted before, and
- **low-history nodes**: the source has fewer than 5 earlier events?

Metric: MRR against each benchmark's official negatives, on test, overall and per group (repeated / new /
low-history). Setups (same encoder + scorer everywhere):

| name | what it is |
|---|---|
| A `A_scratch` | supervised from scratch (reference) |
| B `B_jepa_ft` | JEPA pretraining (`pretrain_jepa`), then fine-tune everything |
| C `C_jepa_frozen` | JEPA pretraining, encoder frozen, train the scorer only |
| D `D_cpc_ft` | CPC/InfoNCE pretraining (`pretrain_cpc`), then fine-tune (control: same anchors, targets, predictor; only the loss differs) |
| `*_pairfeats` | same, with `scorer.pair_feats=true` (3 pair co-occurrence counts in the scorer; makes A match DyGFormer on wiki) |
| A_long `A_long` | **new**: A trained for as many epochs as pretraining + B's fine-tuning (section 3.2) |

## 2. Where we are (first round, 5 seeds, all on Modal L40S)

Full details: `docs/experiment_report.md`. Raw results (no checkpoints): `reference/` (see `reference/README.md`).

- **Evaluation is verified.** EdgeBank reproduces the TGB leaderboard for tgbl-wiki-v2 exactly (batch 200, test:
  0.4947 unlimited, 0.5710 time-window). A with pair features gets 0.801 on wiki, matching published DyGFormer
  (0.798). Plain A gets 0.446.
- **tgbl-wiki-v2:** B − A = +0.049 test MRR overall, but the gain is on repeated pairs (+0.056) and low-history
  (+0.032), **not on new pairs (−0.010)**. CPC gives the same gain (B − D ≈ 0). With pair features the gain is gone.
  Wiki test is 89% repeated pairs, so it can only weakly test the new-pair claim.
- **tgbl-uci:** no significant difference in any group (B − A = −0.008 ± 0.014 overall; new −0.003 ± 0.013,
  low-history −0.008 ± 0.015). These intervals are wider than ±0.01, so under section 4 this would be
  "inconclusive", not "no effect". JEPA pretraining partly collapses on uci (final-epoch context RankMe 56–72 vs
  90–96 at init); CPC does not.
- **Validation overstated the gain** compared with test on wiki (overall +0.085 val vs +0.049 test).
- **GoogleLocal (TGB-Seq):** loader done and tested. **Every (user, place) pair occurs exactly once**, so all val and
  test events are new pairs (test: 43,546 events, 0 repeated; 4,933 = 11.3% low-history, all with 2–4 earlier
  source events, so no cold-start sources). On GoogleLocal, new-pair MRR **is** overall MRR, and it is the one
  dataset that really tests the new-pair claim. Round 1 ran 3 pretraining runs there (no collapse at the final
  epoch: context RankMe 93 at init → 108–115 JEPA, 126 CPC; JEPA dips to 34–40 after epoch 1 and recovers by
  epoch ~8) and no fine-tuning.

So far the hypothesis is **not supported**: pretraining helps on wiki, but in the wrong place (repeated pairs), it is
not specific to JEPA, and it may just be extra training. This round settles it.

## 3. Step 1: code (before any run)

Read first: `README.md`, `configs/base.yaml`, `tgjepa/train/supervised.py`, `tgjepa/train/pretrain.py`,
`tgjepa/eval/evaluate.py`, `tgjepa/data/groups.py`, `scripts/summarize.py`, `scripts/sweep_plan.py`,
`scripts/run_plan.py`.

Repo state: `main` = upstream main + the first round's `experiments` branch merged (`c6380f0`), plus
`scripts/run_plan.py`, this handout and the round-1 archive (see `git log`). The test suite passes on CPU
(83 passed, 2 GPU-only skipped; about 3–6 minutes on a laptop CPU, mostly `tests/test_pretrain.py` and
`tests/test_run_plan.py`).

Before writing code, ask the user how their cluster runs jobs (SLURM or a plain multi-GPU machine), the GPU model and
count, and whether compute nodes have internet. Set up the environment as in `README.md`.

### 3.1 Bug fixes (each its own commit + test)

1. **tgbl-uci edge feature.** Already fixed (`use_edge_feat: false` in `configs/uci.yaml`; uci's `msg` is the event
   index). Just confirm it is in effect. GoogleLocal loads no edge features (by design); wiki's `msg` is a real
   172-dim feature. Record this in the report.
2. **Validation selection bias.** Early stopping picks the best epoch on a fixed 2,000-event val subsample
   (`train.val_max_events`; positions `subsample_positions(n_val, train.val_max_events, eval.subsample_seed)` in
   `tgjepa/eval/evaluate.py`, the same for every run), then the full val split (which contains it) is reported. Add
   val metrics that **exclude** the selection subsample (keep the old ones too) and make `summarize.py` able to show
   them. Test stays the primary result everywhere.
3. **Training negative can equal the positive.** In `train_supervised`, `neg = torch.randint(dst_min, dst_max+1, ...)`
   does not exclude the true `dst`. Resample where `neg == dst`, using the same seeded generator `gen` so negatives
   stay identical across setups within a seed.
4. **Crash when val MRR is always NaN.** `best["state"]` stays `None` and `load_state_dict(None)` fails at the end.
   Fail fast with a clear error instead.
5. **`scripts/edgebank_tgb_reference.py` hard-codes `Evaluator(name="tgbl-wiki")`.** Use the dataset's py-tgb name
   (`tgbl-uci` for uci). This script is for py-tgb datasets only; make it refuse others clearly. (`sweep_plan.py
   gates --edgebank` already emits it only for `tgbl-*` datasets.)
6. **No deterministic mode.** Add a config key (e.g. `deterministic: false`) wired to
   `seed_everything(deterministic=...)` and `torch.use_deterministic_algorithms(True, warn_only=True)`. Keep it
   **off** for every run in section 5; use it only in a section 7 investigation, after asking the user.
7. **`summarize.py --delta` silently skips** a setup with no seeds in common with the reference. Print a warning.
8. **`--set` accepts unknown keys silently** (`tgjepa/utils/config.py` `apply_overrides`): a typo such as
   `train.min_epoch=59` would quietly run a normal A. Make an unknown key an error (new keys must first be added to
   `configs/base.yaml` with their default).

### 3.2 New code (each its own commit + tests on synthetic data; defaults must reproduce current behaviour)

1. **A_long, the compute-matched baseline.** B gets 30 pretraining epochs plus fine-tuning; A gets only
   fine-tuning. Pretraining and supervised training both take `ceil(n_train / 200)` steps per epoch, so "same number
   of encoder gradient steps" means "same number of epochs". Add `train.min_epochs` (default `null` = current
   behaviour): early stopping cannot trigger before it. Then `A_long` = A with
   `train.epochs = train.min_epochs = N`, where `N = pretrain.epochs + median(epochs_run of B_jepa_ft)` on the same
   dataset, taken from **this round's** 5 B runs. Best-epoch selection on the val subsample stays as it is. (Round 1
   for orientation: B's median epochs_run was 29 on wiki and 14 on uci, so N would be 59 and 44.) After the runs,
   check that every A_long `metrics.json` has `epochs_run == N`; record N in the report.
2. **Low-label setting.** `train.train_frac` already exists (fixed-seed subsample of the supervised positives only;
   histories and pretraining still use every event). Add a test that it never changes pretraining, if one is
   missing. Only 10% (`0.1`) is run in this round.
3. **Pairing check.** Supervised batches are chronological (no shuffle) and negatives come from a generator seeded
   with the run seed, so for a given seed A, A_long, B, C, D should see the same batch order and the same negatives.
   Add a test that confirms this (after fix 3). Do not rebuild anything if it holds.
4. **Event-level statistics** (`scripts/stats.py`, CPU only; reads `rr_<split>.npy` and `groups_<split>.npz`;
   `rr_*.npy` are aligned to the split's events, NaN = not evaluated). For two setups X, Y on one dataset and split,
   per group (overall, repeated, new, low-history), compute:
   - the **paired per-seed difference** X − Y over common seeds: mean, 95% t-interval and the two-sided paired
     t-test p-value (df = seeds − 1);
   - a **paired circular block bootstrap over events in time order**: 10,000 resamples, seed 0, blocks of 500
     consecutive events (events are correlated in time; round-1 checks showed i.i.d. resampling gives intervals
     about 3× too narrow on wiki). Draw block starts once per resample and use the same events for both setups and
     every group. In each resample, a setup's group MRR = mean of its seed-averaged reciprocal ranks over the drawn
     events in that group. Report the difference's mean, 95% percentile interval and two-sided p-value
     `p = min(1, 2·min(1 + #{d* ≤ 0}, 1 + #{d* ≥ 0}) / (10,000 + 1))`;
   - write all results to JSON, and provide a `--holm` step that reads several such JSONs (different datasets) and
     Holm-adjusts a family you name (section 4's primary family spans 3 datasets).
   An empty group (n = 0, e.g. repeated pairs on GoogleLocal) is reported as n = 0 / NaN, never a crash. On val,
   report both all events and events outside the early-stopping subsample (fix 2). Test it on synthetic data with a
   known answer. Then run it on `reference/` (round 1): its t-intervals must equal `summarize.py --delta` to 4
   decimals and its full-sample point estimate must equal the per-seed mean difference. The bootstrap intervals will
   be narrower than the t-intervals (they hold the trained models fixed); that is expected.
5. **Time-binned analysis** (`scripts/time_bins.py`, CPU only): split val and test events into 10 equal-count bins
   by event time and report B − A per bin and per group, with bootstrap intervals (same method as item 4, within
   each bin). On val, use only events outside the early-stopping subsample and say so. Exploratory: it is meant to
   explain why validation overstated the gain on wiki.
6. **Plans.** Add a `lean` subcommand (or equivalent) to `scripts/sweep_plan.py` that writes the plans for
   section 5, using the existing setup names (`A_scratch`, `pretrain_jepa`, `B_jepa_ft`, ...). Fine-tune seed k
   always loads pretrain seed k.
   - 10% runs use the `_frac10` suffix of the existing `frac` ablation (`ABLATIONS["frac"]` emits only
     `A_scratch_frac10` and `B_jepa_ft_frac10`; add `"D"` to its setups so it also emits `D_cpc_ft_frac10`). They load
     the main `pretrain_*` run of the same seed (pretrain suffix `""`).
   - A_long's plan is written in a second step, after B: e.g. `sweep_plan.py lean --a-long --config <cfg>` reads
     `epochs_run` from `runs/<dataset>/B_jepa_ft/seed{0..4}/metrics.json`, refuses unless all 5 exist and their
     `logs/.../status.json` say succeeded at the frozen code commit, computes N (item 1), writes
     `sweeps/lean_<dataset>_along.json` with `--set train.epochs=N train.min_epochs=N`, and prints N.

`scripts/run_plan.py` (already in the repo) runs a plan on local GPUs, one process per GPU, with dependencies,
skip-if-done, per-run and per-GPU locks, a dataset prepare step and per-run logs (`logs/<run_dir>/attempt<n>.{log,json}`,
`status.json`). Its docstring and the README section "Running a plan on a GPU cluster" explain plain-box and SLURM
use (`scripts/slurm/run_plan.sbatch`). Adapt the template to the user's cluster. `scripts/modal_sweep.py` is the old
Modal launcher; do not use it.

### 3.3 Freeze the code, then CHECK-IN 1

`run_plan.py` identifies the code of a run by its **code commit** = the last commit touching `CODE_PATHS` in
`scripts/run_plan.py` (`tgjepa/`, `configs/`, `pyproject.toml`, `scripts/train_supervised.py`, `scripts/pretrain.py`,
`scripts/run_edgebank.py`, `scripts/edgebank_tgb_reference.py`), not HEAD:

```bash
git log -1 --format=%h -- tgjepa configs pyproject.toml scripts/train_supervised.py scripts/pretrain.py \
    scripts/run_edgebank.py scripts/edgebank_tgb_reference.py
```

Any later commit or uncommitted edit under those paths makes every finished run "not done" (the next launch reruns
it), and a change during a launch stops the launch (exit 3). So finish **every** change under those paths before
CHECK-IN 1. Analysis and report code (`scripts/stats.py`, `scripts/time_bins.py`, `scripts/summarize.py`,
`scripts/collect_report.py`, `scripts/sweep_plan.py`, the figure script, `sweeps/`, `docs/`) is outside `CODE_PATHS`
and can change later. Never edit, pull or check out code in the checkout a launch is running from.

**CHECK-IN 1.** Show the user: the list of commits (one line each), the test result, and the frozen code commit (the
command above) that every run in section 5 will use. Wait for a go-ahead.

## 4. Analysis plan (pre-registered; fixed before any new run)

This section was committed before any run of this round. Do not change it. If you must deviate, say so in the
report's **Deviations** section.

All intervals are 95%. "Both intervals" means the event-level block-bootstrap interval **and** the per-seed
t-interval (section 3.2 item 4), for test MRR.

**Primary hypotheses** (B − A, per dataset ∈ {tgbl-wiki-v2, tgbl-uci, GoogleLocal}):
- **H-new:** B − A > 0 on new pairs.
- **H-low:** B − A > 0 on low-history sources.
- **Guard:** no loss above 0.01 on repeated pairs: the lower ends of both intervals of B − A on repeated pairs are
  above −0.01. On a dataset with no repeated test events the guard does not apply and counts as met: this is
  GoogleLocal (write "n/a (no repeated pairs)" in the verdict table).

**Primary family for Holm correction:** the 6 tests {wiki, uci, GoogleLocal} × {new, low-history}. One p-value per
test: `p = max(bootstrap p, paired t-test p)` (the bootstrap holds the 5 trained models fixed and ignores
seed-to-seed variance; the t-test covers it). Holm at α = 0.05.

**Decision rule.** A primary test is labelled with the **first** label that applies:
1. **supported** if all of these hold: (a) mean B − A > 0; (b) both intervals exclude 0; (c) the Holm-adjusted
   p < 0.05; (d) the guard holds on that dataset; (e) it survives compute matching: both intervals of B − A_long on
   the same group are above 0.
2. **not robust** if (a)–(c) hold but (d) or (e) fails (say which).
3. **worse** if both intervals of B − A lie entirely below 0.
4. **no effect** if both intervals of B − A lie inside [−0.01, +0.01].
5. **inconclusive** otherwise.

**Overall verdict (fixed now).**
- **H-new** takes GoogleLocal's label. Wiki and uci are reported beside it as weak evidence; a disagreement is
  explained, not used to override GoogleLocal.
- **H-low** is supported if it is labelled "supported" on at least one dataset and "worse" on none; the report names
  the dataset(s).
- The research hypothesis is **supported** if H-new and H-low are both supported, **partly supported** if exactly
  one is, and **not supported** otherwise.
- **Specific to JEPA** (only for a test labelled supported): compare both intervals of B − D on the same dataset
  and group and use the **first** that applies: (1) both above 0 → the effect is specific to JEPA; (2) both inside
  [−0.01, +0.01] → CPC gives the same gain; (3) otherwise → specificity is unresolved.
- **If 5e is not completed at 5 seeds** (the user declines at CHECK-IN 2, or compute runs out): GoogleLocal's two
  primary tests are labelled "not run" and count as p = 1 in the Holm family (the family size stays 6). H-new is
  then "not tested", so the hypothesis can be at most partly supported. Wiki and uci new-pair labels are still
  reported as weak evidence. Say this in the verdict and under Deviations.

**Secondary** (reported with both intervals, no multiplicity correction, claimed only if both intervals exclude 0):
overall MRR B − A; B − A_long; B − D; D − A; B − A at 10% labels on wiki (`B_jepa_ft_frac10 − A_scratch_frac10`, and
the same for D); C − A.

**Exploratory** (label as such): pair-feature variants, time-binned results, collapse metrics, val-vs-test gaps,
anything not listed above.

Every primary and secondary result is reported, whatever it shows.

## 5. Step 2: runs

Seeds 0–4 for everything. Default hyperparameters (no tuning). Fine-tune seed k loads pretrain seed k. No
wall-clock caps (`train.max_minutes` / `pretrain.max_minutes` stay null). No resume: a run that dies is rerun from
the start; never use `--allow-incomplete-pretrain`. One single-GPU process per run.

Run in this order (priority order if compute is short: finish a block at full seed count before starting the next;
never cut seeds):

**5a. Gates (one seed, at the frozen code commit).**
1. **EdgeBank.** Wiki: `run_edgebank.py` (unlimited and time-window) equals `edgebank_tgb_reference.py --bs 1` to 4
   decimals (test 0.5250 / 0.6440), and `--bs 200` reproduces the leaderboard (test 0.4947 unlimited / 0.5710
   time-window; val 0.5267 / 0.5997). uci: `run_edgebank.py` must give round 1's values exactly (EdgeBank has no
   randomness): test 0.1084 unlimited / 0.3234 time-window, val 0.1143 / 0.2300. The uci TGB-protocol runs are not a
   gate and need not equal `run_edgebank.py` (144 uci test events share a timestamp with the previous event;
   `docs/experiment_report.md` section 3); round 1 gave `--bs 1` test 0.1086 / 0.3240, val 0.1143 / 0.2300 and
   `--bs 200` test 0.0785 / 0.2216, val 0.0817 / 0.1601. Report them; stop only if they differ. GoogleLocal: `run_edgebank.py` only;
   both modes give 0.0196 (= 1/51: no pair repeats, so EdgeBank scores all 101 candidates 0 and they tie). That is
   expected, not a failed gate.
2. Seed 0 of `A_scratch` and `A_scratch_pairfeats` on wiki land close to round 1 (seed 0: 0.4376 and 0.7988 test;
   5-seed means 0.446 and 0.801). The negative fix may move them slightly; a shift of more than ~0.02 means
   something else changed: stop and explain.
3. For each pretraining run, check the final-epoch collapse metrics in its `metrics.json` (context RankMe, per-dim
   std, mean pairwise cosine) before relying on the fine-tunes. Known patterns are listed in section 7.

**5b. tgbl-wiki-v2 and tgbl-uci, 5 seeds:** `pretrain_jepa`, `pretrain_cpc`, A, B, C, D, each with and without
pair features (the same 50 runs per dataset as round 1, now at the frozen commit). Then `A_long` (no pair features)
once B is done on that dataset.

**5c. Wiki at 10% labels, 5 seeds:** `A_scratch_frac10`, `B_jepa_ft_frac10`, `D_cpc_ft_frac10`
(`train.train_frac=0.1`).

**5d. GoogleLocal pilot (seed 0):** `pretrain_jepa`, A, B. These run at the frozen commit, so they become seed 0 of
5e (not wasted).

**CHECK-IN 2.** Send the user: the measured wall-clock, GPU memory and RAM per run; the GoogleLocal test group counts
(expected 43,546 events, all new, 4,933 low-history); the pilot's B − A (say it is one seed only); and the projected
time for 5e on their GPUs. Offer the optional runs below once, with their projected GPU-hours. Wait for a go-ahead.

**5e. GoogleLocal, 5 seeds:** `pretrain_jepa`, `pretrain_cpc`, A, B, D (no pair features, no C). Then `A_long`,
**only if** B − A on GoogleLocal has a bootstrap 95% interval above 0 on overall or low-history (overall = new pairs
here). Otherwise A_long cannot change any GoogleLocal label; say that you skipped it and why.

**Optional, only if the user says yes at CHECK-IN 2:** GoogleLocal C; uci JEPA with `pretrain.var_weight=0.1`.
(Pair features are not useful on GoogleLocal: the positive pair never has any earlier co-occurrence.)

Data: tgbl-wiki-v2 and tgbl-uci are downloaded by py-tgb into `data/` on first use; GoogleLocal is downloaded by
`tgjepa/data/tgbseq.py` from HuggingFace at a pinned revision and sha256-checked. `run_plan.py run` loads each
dataset of a plan once before its runs start; if compute nodes have no internet, do it on a login node first:
`python scripts/run_plan.py prepare --plan sweeps/<plan>.json`.

**Rough size** (measured on one L40S in round 1; your GPUs may differ):

| block | runs | GPU-hours (L40S) | notes |
|---|---|---|---|
| 5a gates | ~8 | < 1 | |
| 5b wiki | 50 + 5 A_long | ~9 | A ≈ 9 min, B ≈ 12, D ≈ 14, pretrain ≈ 5–6 per run |
| 5b uci | 50 + 5 A_long | ~5 | ≈ 2–10 min per run |
| 5c wiki 10% | 15 | ~1–2 | |
| 5d + 5e GoogleLocal | 25 (+5 A_long) | ~50–110 (+~40) | pretrain measured: 145–150 min, 4 GB GPU, 5.5 GB RAM; fine-tune not yet measured |

GoogleLocal size: 1,913,967 events (train 1,802,833 / val 67,588 / test 43,546), 100 official negatives per test
event, no edge features.

## 6. Step 3: final report ("the final word")

Write `docs/final_report.md` in the style of `docs/experiment_report.md` but shorter. Start with a one-paragraph
**verdict** in plain language, following section 4's overall-verdict rule: is the hypothesis supported, on which
dataset and group, and is the effect specific to JEPA. Then:

1. **Verdict table**: for each of the 6 primary tests: B − A with both intervals, bootstrap p, t-test p, Holm p,
   guard, B − A_long with both intervals, and the label (supported / not robust / worse / no effect / inconclusive).
2. **Per dataset**: `summarize.py` tables (test; val, including the val-excluding-selection numbers); paired tables
   vs A, A_long and (wiki/uci) vs A with pair features; EdgeBank; published numbers for comparison with sources
   (wiki: TGB leaderboard; uci has no official leaderboard: reuse the references in `docs/experiment_report.md`
   section 3 and say so; GoogleLocal: TGB-Seq paper/leaderboard, e.g. DyGFormer, TGN, GraphMixer).
3. **Secondary results** (section 4), including the 10%-label results.
4. **Collapse metrics** at the final epoch for every pretraining run.
5. **Exploratory**: time-binned B − A (val and test), pair-feature variants.
6. **One figure** (PNG + the script in `scripts/` that makes it; `matplotlib` is in the `dev` extra): B − A per group
   per dataset with both intervals. A second figure for the time bins if it helps.
7. **Environment and validity**: cluster, GPU type, driver, Python/torch versions, the frozen code commit, per-run
   wall-clock (`python scripts/collect_report.py --runs runs --logs logs` builds the run table), every failure, rerun
   and skip with the reason. A **Deviations** section listing every deviation from this file. A short **What changed
   since round 1** note (the code fixes and their effect on the gate-2 seed-0 numbers); round-1 numbers may appear
   only there, never in result tables.
8. **Archive**: `runs/` and `logs/` without checkpoints (`tar --exclude='*.pt' -czf <path outside the repo>.tar.gz
   runs logs`), with its path, so every table, including the run table, can be recomputed.

Commit the report locally and give the user its full path.

## 7. If something looks wrong

Stop and investigate before continuing: a setup far above published numbers; identical metrics across seeds; a frozen
encoder beating fine-tuning by a wide margin; large val/test disagreements; a pretraining loss near zero; a
final-epoch RankMe well below its initial value (collapse); a dataset whose edge features look like ids or indices;
a gate that fails. A code fix after CHECK-IN 1: ask the user first. If it touches `CODE_PATHS`, it gets its own
commit with a test and becomes the new frozen code commit; every section-5 run is then rerun at it (`run_plan.py`
treats all earlier runs as not done, and the report never mixes commits). Give the user the projected GPU-hours
before relaunching, and record the old and new commit and the reason under Deviations. A fix outside `CODE_PATHS`
(analysis, plans, report) needs no rerun.

Known from round 1; report these, do not stop for them unless they are clearly worse:
- uci JEPA: context RankMe 90–96 at init, minimum ~36–41, final 56–72 (partial collapse; the `var_weight` rerun is
  optional, section 5).
- JEPA RankMe dips sharply in the first epochs and recovers: wiki ~102 → 54–64 at epoch 1, back by epoch ~5, final
  ~134; GoogleLocal 93 → 34–40, back by epoch ~8, final 108–115.
- Wiki validation B − A larger than test (+0.085 vs +0.049 overall).
- On wiki low-history, `C_jepa_frozen_pairfeats` beats `B_jepa_ft_pairfeats` (test 0.459 vs 0.415).

## 8. Not in scope (the user decided; do not run)

tgbl-review-v2; other TGB-Seq datasets; 10 seeds; learning-rate search; the `target_filter` mechanism study;
ablations of history length (`model.L`), width (`model.d`), predictor, horizons; 1% labels; the EMA-encoder
fine-tune; any Modal use. If results make one of these look necessary, explain why in one or two sentences and ask.

## 9. Map of the repo

| path | what |
|---|---|
| `HANDOFF.md` | this file (the task) |
| `docs/experiment_report.md` | round-1 report (wiki + uci) |
| `docs/paper_experiments_prompt.md` | the long plan the user rejected; background only |
| `docs/experiment_handoff_prompt.md` | round-1 instructions; background only |
| `reference/` | round-1 runs and logs, no checkpoints (`reference/README.md`) |
| `configs/` | `base.yaml` (all defaults), `wiki.yaml`, `uci.yaml`, `googlelocal.yaml` |
| `tgjepa/` | package: data (TGB + TGB-Seq loaders, history index, groups), models, training, evaluation |
| `scripts/train_supervised.py`, `scripts/pretrain.py` | one run each (see README) |
| `scripts/run_edgebank.py`, `scripts/edgebank_tgb_reference.py` | EdgeBank, ours and TGB's protocol |
| `scripts/summarize.py` | tables and paired per-seed deltas |
| `scripts/sweep_plan.py` | writes plan JSON files (`sweeps/`) |
| `scripts/run_plan.py`, `scripts/slurm/` | runs a plan on local GPUs / inside a SLURM allocation |
| `scripts/collect_report.py` | run table, failures, collapse table from `runs/` + `logs/` |
| `scripts/modal_sweep.py` | round-1 Modal launcher (do not use) |
