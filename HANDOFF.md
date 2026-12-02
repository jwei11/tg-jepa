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
- **Every number in the final report must come from runs at the final code commit** (section 4). Do not mix in
  first-round numbers; they are in `reference/` only for comparison and for testing analysis scripts.
- **Talk to the user in short, simple language.** Give durations in minutes or hours (not UTC timestamps). When you
  produce a file the user should look at, give its full absolute path.
- **Stop and check in** at the points marked **CHECK-IN** below, and whenever something looks wrong (section 7).
  Wait for an answer before continuing.
- **Scope is fixed.** Do not run anything that is not in section 5, even if it looks useful. If you think something
  else is needed, ask first. The user cut the plan deliberately (see section 8, "Not in scope").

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

- **Evaluation is verified.** EdgeBank reproduces the TGB leaderboard exactly (tgbl-wiki-v2 test 0.5710 with
  batch 200). A with pair features gets 0.801 on wiki, matching published DyGFormer (0.798). Plain A gets 0.446.
- **tgbl-wiki-v2:** B − A = +0.049 test MRR overall, but the gain is on repeated pairs (+0.056) and low-history
  (+0.032), **not on new pairs (−0.010)**. CPC gives the same gain (B − D ≈ 0). With pair features the gain is gone.
  Wiki test is 89% repeated pairs, so it cannot really test the new-pair claim.
- **tgbl-uci:** no effect anywhere (B − A = −0.008 ± 0.014). JEPA pretraining partly collapses on uci (RankMe
  drops from ~90 at init to 56–72); CPC does not.
- **Validation overstated the gain** compared with test on wiki (overall +0.085 val vs +0.049 test).
- **GoogleLocal (TGB-Seq):** loader done and tested; 3 pretraining runs finished in round 1 (no collapse: RankMe
  93 → 108–126), no fine-tuning. It is the dataset where most test edges should be new pairs, so it is the one that
  actually tests the hypothesis.

So far the hypothesis is **not supported**: pretraining helps on wiki, but in the wrong place (repeated pairs), it is
not specific to JEPA, and it may just be extra training. This round settles it.

## 3. Step 1: code (before any run)

Read first: `README.md`, `configs/base.yaml`, `tgjepa/train/supervised.py`, `tgjepa/train/pretrain.py`,
`tgjepa/eval/evaluate.py`, `scripts/summarize.py`, `scripts/sweep_plan.py`, `scripts/run_plan.py`.

The repo state: `main` = upstream main + the first round's `experiments` branch merged (commit `c6380f0`), plus
this handout. The test suite passes on CPU (48 passed, 2 GPU-only skipped).

### 3.1 Bug fixes (each its own commit + test)

1. **tgbl-uci edge feature.** Already fixed (`use_edge_feat: false` in `configs/uci.yaml`; uci's `msg` is the event
   index). Just confirm it is in effect. GoogleLocal loads no edge features (by design); wiki's `msg` is a real
   172-dim feature. Record this in the report.
2. **Validation selection bias.** Early stopping picks the best epoch on a fixed 2,000-event val subsample
   (`train.val_max_events`), then the full val split (which contains it) is reported. Add val metrics that
   **exclude** the selection subsample (keep the old ones too). Test stays the primary result everywhere.
3. **Training negative can equal the positive.** In `train_supervised`, `neg = torch.randint(dst_min, dst_max+1, ...)`
   does not exclude the true `dst`. Resample where `neg == dst`, using the same seeded generator `gen` so negatives
   stay identical across setups within a seed.
4. **Crash when val MRR is always NaN.** `best["state"]` stays `None` and `load_state_dict(None)` fails at the end.
   Fail fast with a clear error instead.
5. **`scripts/edgebank_tgb_reference.py` hard-codes `Evaluator(name="tgbl-wiki")`.** Use the dataset's py-tgb name
   (`tgbl-uci` for uci). This script is for py-tgb datasets only (not GoogleLocal); make it refuse others clearly.
6. **No deterministic mode.** Add a config key (e.g. `deterministic: false`) wired to
   `seed_everything(deterministic=...)` and `torch.use_deterministic_algorithms(True, warn_only=True)`. Keep it
   **off** for the sweeps; use it only to re-check single runs.
7. **`summarize.py --delta` silently skips** a setup with no seeds in common with the reference. Print a warning.

### 3.2 New code (each its own commit + tests on synthetic data; defaults must reproduce current behaviour)

1. **A_long, the compute-matched baseline.** B gets 30 pretraining epochs plus fine-tuning; A gets only
   fine-tuning. Pretraining and supervised training both take `ceil(n_train / 200)` steps per epoch, so "same number
   of encoder gradient steps" means "same number of epochs". Add `train.min_epochs` (default `null` = current
   behaviour): early stopping cannot trigger before it. Then
   `A_long` = A with `train.min_epochs = train.epochs = pretrain.epochs + median(epochs_run of B_jepa_ft)` on the same
   dataset, taken from **this round's** B runs (all 5 seeds). Best-epoch selection on the val subsample stays as it
   is. (Round 1 for orientation: B's median epochs_run was 29 on wiki, 14 on uci, so A_long would be 59 and 44
   epochs.) Record the number used in the report.
2. **Low-label setting.** `train.train_frac` already exists (fixed-seed subsample of the supervised positives only;
   histories and pretraining still use every event). Add a test that it never changes pretraining, if one is
   missing. Only 10% (`0.1`) is run in this round.
3. **Pairing check.** Supervised batches are chronological (no shuffle) and negatives come from a generator seeded
   with the run seed, so for a given seed A, A_long, B, C, D should see the same batch order and the same negatives.
   Add a test that confirms this (after fix 3). Do not rebuild anything if it holds.
4. **Event-level statistics** (`scripts/stats.py`, CPU only, reads `rr_test.npy` / `groups_test.npz`; also `val`):
   for any two setups on one dataset,
   - the paired per-seed difference with a 95% t-interval (what `summarize.py --delta` does);
   - a **paired bootstrap over test events** (10,000 resamples, fixed seed): resample event indices once per
     resample and use the same indices for both setups; within each resample average each setup's MRR over seeds,
     then take the difference. Report the mean, the 95% percentile interval and a two-sided bootstrap p-value;
   - **Holm-corrected** p-values over a family you pass in (section 4 defines the primary family).
   Groups: overall, repeated, new, low-history (masks from `groups_*.npz`; `rr_*.npy` are aligned to the split's
   events; NaN = not evaluated). Test it on synthetic data with a known answer, and run it once on
   `reference/` (round 1) to check it agrees with the round-1 t-intervals.
5. **Time-binned analysis** (`scripts/time_bins.py`, CPU only): split val and test events into time bins (e.g. 10
   equal-count bins over event time) and report B − A per bin and per group, with bootstrap intervals. Exploratory:
   it is meant to explain why validation overstated the gain on wiki.
6. **Plans.** Add a `lean` subcommand (or equivalent) to `scripts/sweep_plan.py` that writes the plans for
   section 5, using the existing setup names (`A_scratch`, `pretrain_jepa`, `B_jepa_ft`, ...; 10% runs use the
   existing `_frac10` suffix: `A_scratch_frac10`, `B_jepa_ft_frac10`, `D_cpc_ft_frac10`; fine-tunes at 10% load
   the main `pretrain_*` run of the same seed). Fine-tune seed k always loads pretrain seed k.

`scripts/run_plan.py` (already in the repo) runs a plan on local GPUs, one process per GPU, with dependencies,
skip-if-done, per-run locks and per-run logs (`logs/<run_dir>/attempt<n>.{log,json}`, `status.json`). Its
docstring and the README section "Running a plan on a GPU cluster" explain SLURM use
(`scripts/slurm/run_plan.sbatch`). Adapt the template to the user's cluster; ask the user how their cluster
schedules jobs if it is not obvious. `scripts/modal_sweep.py` is the old Modal launcher; do not use it.

**CHECK-IN 1.** Show the user: the list of commits (one line each), the test result, and the final code commit hash
that every run in section 5 will use. Wait for a go-ahead.

## 4. Analysis plan (pre-registered; fixed before any new run)

This section was committed before any run of this round. Do not change it. If you must deviate, say so in the
report's "Deviations" section.

**Primary hypotheses** (test MRR, B − A, per dataset ∈ {tgbl-wiki-v2, tgbl-uci, GoogleLocal}):
- **H-new:** B − A > 0 on new pairs.
- **H-low:** B − A > 0 on low-history sources.
- **Guard:** no loss above 0.01 on repeated pairs (lower end of the bootstrap 95% interval of B − A on repeated
  pairs > −0.01).

**Primary family for Holm correction:** the 6 tests {wiki, uci, GoogleLocal} × {new, low-history}, two-sided
bootstrap p-values, α = 0.05.

**Decision rule.** A primary hypothesis counts as **supported** on a dataset only if all of these hold:
1. mean B − A > 0;
2. the event-level bootstrap 95% interval excludes 0;
3. the per-seed 95% t-interval (5 seeds) excludes 0;
4. the Holm-adjusted p-value < 0.05;
5. the guard holds on that dataset;
6. it survives compute matching: B − A_long on the same group also has a bootstrap 95% interval above 0.

Otherwise it is **not supported**. Within "not supported", say **"no effect"** if the bootstrap 95% interval of
B − A lies inside [−0.01, +0.01], and **"inconclusive"** if it is wider than that.

**GoogleLocal decides H-new.** Wiki and uci have few new-pair test events, so they test H-new only weakly. If
GoogleLocal and wiki disagree on H-new, GoogleLocal's result is the headline, and the report says why.

**Secondary** (reported with intervals, no multiplicity correction, claimed only if both the bootstrap and the
t-interval exclude 0): overall MRR B − A; B − A_long; **B − D** (is the effect specific to JEPA?); D − A; B − A at
10% labels on wiki (`B_jepa_ft_frac10 − A_scratch_frac10`); C − A.

**Exploratory** (label as such): pair-feature variants, time-binned results, collapse metrics, val-vs-test gaps,
anything not listed above.

Every primary and secondary result is reported, whatever it shows.

## 5. Step 2: runs

Seeds 0–4 for everything. Default hyperparameters (no tuning). Fine-tune seed k loads pretrain seed k. No
wall-clock caps (`train.max_minutes` / `pretrain.max_minutes` stay null). No resume: a run that dies is rerun from
the start; never use `--allow-incomplete-pretrain`. One single-GPU process per run.

Run in this order (priority order if compute is short: finish a block at full seed count before starting the next;
never cut seeds):

**5a. Gates (one seed, at the final code commit).**
1. EdgeBank on wiki: `run_edgebank.py` (unlimited and time-window) equals `edgebank_tgb_reference.py --bs 1`, and
   `--bs 200` reproduces the leaderboard (0.5710 test). Same two EdgeBank modes on uci and GoogleLocal
   (`run_edgebank.py` only).
2. Seed 0 of `A_scratch` and `A_scratch_pairfeats` on wiki land close to round 1 (seed 0: 0.4376 and 0.7988 test;
   5-seed means 0.446 and 0.801). The negative fix may move them slightly; a shift of more than ~0.02 means
   something else changed: stop and explain.
3. For each pretraining run you use, check the collapse metrics in its `metrics.json` (context RankMe, per-dim std,
   mean pairwise cosine) before relying on the fine-tunes. uci JEPA is known to partly collapse; report it, do not
   fix it (the `var_weight` rerun is out of scope unless the user asks).

**5b. tgbl-wiki-v2 and tgbl-uci, 5 seeds:** `pretrain_jepa`, `pretrain_cpc`, A, B, C, D, each with and without
pair features (the same 50 runs per dataset as round 1, now at the new commit). Then `A_long` (no pair features)
once B is done on that dataset.

**5c. Wiki at 10% labels, 5 seeds:** `A_scratch_frac10`, `B_jepa_ft_frac10`, `D_cpc_ft_frac10`
(`train.train_frac=0.1`).

**5d. GoogleLocal pilot (seed 0):** `pretrain_jepa`, A, B. These run at the final commit, so they become seed 0 of
5e (not wasted).

**CHECK-IN 2.** Send the user the measured wall-clock, GPU memory and RAM per run, the test fraction of new pairs and
low-history events on GoogleLocal, the pilot's B − A (one seed, say it is only one seed), and the projected time
for 5e on their GPUs. Wait for a go-ahead.

**5e. GoogleLocal, 5 seeds:** `pretrain_jepa`, `pretrain_cpc`, A, B, D (no pair features, no C). Then `A_long`,
**only if** B − A on GoogleLocal has a bootstrap 95% interval above 0 on overall, new or low-history (otherwise it
cannot change the verdict; say that you skipped it and why).

**Optional, only if the user says yes:** GoogleLocal `A_scratch_pairfeats` / `B_jepa_ft_pairfeats` and C; uci JEPA
with `pretrain.var_weight=0.1`.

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
**verdict** in plain language: is the hypothesis supported, on which dataset and group, and is the effect specific
to JEPA. Then:

1. **Verdict table**: for each of the 6 primary tests: B − A, bootstrap 95% interval, t-interval, Holm p, guard,
   B − A_long, and the label (supported / no effect / inconclusive) from the section 4 rule.
2. **Per dataset**: `summarize.py` tables (test; val, including the new val-excluding-selection numbers); paired
   tables vs A, A_long and (wiki/uci) vs A with pair features; EdgeBank; published numbers for comparison
   (TGB leaderboard for wiki/uci, TGB-Seq paper/leaderboard for GoogleLocal: DyGFormer, TGN, GraphMixer, EdgeBank),
   with sources.
3. **Secondary results** (section 4) and the 10%-label result.
4. **Collapse metrics** at the final epoch for every pretraining run.
5. **Exploratory**: time-binned B − A (val and test), pair-feature variants.
6. **One figure** (PNG + the script in `scripts/` that makes it): B − A per group per dataset with bootstrap
   intervals. A second figure for the time bins if it helps.
7. **Environment and validity**: cluster, GPU type, driver, Python/torch versions, code commit of every run,
   per-run wall-clock (`scripts/collect_report.py --runs runs --logs logs` builds the run table), every failure,
   rerun and skip with the reason, and every deviation from this file.
8. **Archive**: a `runs/` archive without checkpoints (`tar --exclude='*.pt' -czf ...`), with its path, so every
   table can be recomputed from `rr_*.npy`.

Commit the report locally and give the user its full path.

## 7. If something looks wrong

Stop and investigate before continuing: a setup far above published numbers; identical metrics across seeds; a frozen
encoder beating fine-tuning by a wide margin; large val/test disagreements; a pretraining loss near zero or RankMe
falling well below its initial value (collapse); a dataset whose edge features look like ids or indices; a gate
that fails. Any code fix: its own commit with a test, rerun every affected run, and tell the user what changed.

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
