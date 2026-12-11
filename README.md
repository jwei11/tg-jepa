# TG-JEPA: does JEPA pretraining help temporal graphs predict new links?

Peem Puangmaha, Maleeka Raddygala, Jackie Wei. Stanford CS224W course project (Fall 2026).

## Summary

**Task.** Future link prediction on temporal graphs. The data is a stream of timestamped interactions
(*u*, *v*, *t*): a Wikipedia editor edits a page, a UC Irvine student messages another student, a Google Maps user
reviews a place. For each event, the model sees only what happened before *t* and must rank the true destination *v*
above the benchmark's fixed list of wrong candidates (official negatives). The metric is mean reciprocal rank (MRR).
We report it on three test groups: **new pairs** (*u* and *v* never interacted), **repeated pairs**, and
**low-history sources** (*u* has fewer than 5 earlier events).

**Data.** `tgbl-wiki-v2` and `tgbl-uci` from the Temporal Graph Benchmark (TGB), and `GoogleLocal` from TGB-Seq, where
every test link is a new pair. All three download automatically on first use, with the official chronological
train/validation/test splits and negatives.

**Model.** Each node is represented by its own recent history: its last *L* = 32 interactions before *t*. A 2-layer
Transformer (the history encoder) turns that sequence into an embedding *z_u(t)*, and an MLP scores the pair
[*z_u(t)*; *z_v(t)*]. JEPA pretraining trains the encoder without labels: from *u*'s history, a predictor guesses the
embedding (computed by an EMA copy of the encoder) of *u*'s 1st, 2nd, 4th and 8th future neighbor.

**Setups.** A = supervised from scratch. A_long = A, trained for as many epochs as B in total. B = JEPA pretraining,
then supervised fine-tuning. C = JEPA pretraining, encoder frozen, only the scorer trained. D = the same pretraining
with a contrastive (CPC/InfoNCE) loss instead of JEPA's. Five seeds per setup; the analysis plan and decision rules
were fixed before the final runs.

**Findings.**
- JEPA pretraining does not improve new-pair or low-history prediction on any dataset. On GoogleLocal it lowers test
  MRR on all five seeds (0.422 to 0.400).
- On Wikipedia, about three quarters of JEPA's overall gain (+0.050) comes from training longer (A_long).
- The same pipeline with a contrastive loss (D) beats both scratch and JEPA on GoogleLocal, so the problem lies in
  JEPA's objective rather than in pretraining.
- Our best explanation is averaging: one predicted embedding drifts to the mean of a user's many plausible futures.
  A synthetic test and two pre-registered tests on Wikipedia support it; UCI does not.

## Repository map

| Path | What it contains |
|---|---|
| [`notebook/TG_JEPA_CS224W.ipynb`](notebook/TG_JEPA_CS224W.ipynb) | Self-contained walkthrough: data loading, model, pretraining, training, evaluation and statistics, with an explanation above every cell. Runs on a free Colab T4 in about 12 minutes (quick mode). |
| [`tgjepa/data/`](tgjepa/data/) | Data preprocessing: dataset loaders (TGB, TGB-Seq GoogleLocal), chronological splits, per-node history index (strictly past events only), test groups. |
| [`tgjepa/models/`](tgjepa/models/) | Model definition: time encoding, history encoder, link scorer (with optional pair counts), JEPA predictor, JEPA and InfoNCE losses. |
| [`tgjepa/train/`](tgjepa/train/), [`tgjepa/eval/`](tgjepa/eval/) | Training and evaluation: supervised training with early stopping, pretraining loop, ranking against official negatives, MRR per group. |
| [`scripts/`](scripts/) | Command-line entry points: `train_supervised.py`, `pretrain.py`, `run_edgebank.py`, `stats.py` (paired intervals, Holm correction, verdicts), `run_plan.py` (runs a whole plan on one or more GPUs). |
| [`configs/`](configs/), [`sweeps/`](sweeps/) | Hyperparameters (`configs/base.yaml` plus one file per dataset) and the exact run plans we executed. |
| [`tests/`](tests/) | Unit tests (`python -m pytest -q`; synthetic data, no downloads). |
| [`HANDOFF.md`](HANDOFF.md) | The round-2 analysis plan, fixed before the final runs (sections 3-4: hypotheses, statistics, decision rules). |
| [`docs/final_report.md`](docs/final_report.md) | Main results (3 datasets x 5 seeds x setups A, A_long, B, C, D), with tables in [`docs/final_report_tables.md`](docs/final_report_tables.md) and per-test statistics in [`docs/stats/`](docs/stats/). |
| [`docs/failure_analysis_report.md`](docs/failure_analysis_report.md) | Where JEPA falls behind: label-free, frozen-encoder and fine-tuned comparisons with CPC on GoogleLocal. |
| [`FOLLOWUPS.md`](FOLLOWUPS.md), [`submission/results_seeds5_9/`](submission/results_seeds5_9/), [`colab_results/`](colab_results/) | Follow-up runs on seeds 5-9 (replication, 10% labels, variance penalty): plan, results and per-run metrics. |
| [`submission/e1_synthetic/`](submission/e1_synthetic/) | Synthetic test of the averaging explanation. |
| [`submission/claim2_entropy/`](submission/claim2_entropy/), [`submission/e2_shared_direction/`](submission/e2_shared_direction/) | Two pre-registered real-data tests of the averaging explanation. |
| [`submission/false_negatives/`](submission/false_negatives/) | How often sampled negatives later become real links. |
| [`submission/figs_paper/`](submission/figs_paper/) | Blog figures and GIFs, each with the script that draws it. |
| [`reference/`](reference/) | Archived raw outputs (per-event ranks, logs) of the follow-up runs and round 1. |

Each experiment folder under `submission/` has a `PREREG.md` written before its results existed, the analysis code,
unit tests and the results it produced.

## Reproducing the results

**1. Install** (Python 3.10, CUDA 12.x):

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .[dev]
python -m pytest -q          # unit tests, synthetic data, no downloads
```

**2. Quick look:** open `notebook/TG_JEPA_CS224W.ipynb` (Colab or Jupyter) and run all cells.

**3. Main results** (blog Section 5; Figures 3-6, Tables 2-3). For one dataset and seed:

```bash
CFG=configs/wiki.yaml; P=runs/tgbl-wiki-v2; k=0          # also configs/uci.yaml, configs/googlelocal.yaml
python scripts/train_supervised.py --config $CFG --seed $k --setup-name A_scratch
python scripts/pretrain.py         --config $CFG --seed $k --setup-name pretrain_jepa
python scripts/pretrain.py         --config $CFG --seed $k --setup-name pretrain_cpc --set pretrain.loss=infonce
python scripts/train_supervised.py --config $CFG --seed $k --setup-name B_jepa_ft     --init-encoder $P/pretrain_jepa/seed$k/ckpt.pt
python scripts/train_supervised.py --config $CFG --seed $k --setup-name C_jepa_frozen --init-encoder $P/pretrain_jepa/seed$k/ckpt.pt --freeze-encoder
python scripts/train_supervised.py --config $CFG --seed $k --setup-name D_cpc_ft      --init-encoder $P/pretrain_cpc/seed$k/ckpt.pt
python scripts/run_edgebank.py     --config $CFG
```

Seeds 0-4, A_long and the pair-count variants are in the full loop under "Pretraining (setups B, C, D)" below; the exact
plans we ran are `sweeps/lean_*.json` (`python scripts/run_plan.py run --plan sweeps/lean_tgbl-wiki-v2.json --gpus 0`).
Statistics and verdicts: `scripts/stats.py` (usage in its header) writes `docs/stats/`, and
`scripts/report_tables.py --stats docs/stats` writes the secondary tables.

**4. Follow-ups on seeds 5-9** (replication, 10% labels, variance penalty):
`python scripts/run_plan.py run --plan sweeps/followups_budget.json --gpus 0`, then
`python scripts/followups_report.py --runs colab_results/runs_colab --stats-dir colab_results/stats_colab`.

**5. Why JEPA fails** (blog Section 6):

```bash
python submission/e1_synthetic/e1.py --geom iid --out submission/e1_synthetic/results_iid.json   # Figure 9
python submission/e1_synthetic/e1.py --geom hub --out submission/e1_synthetic/results_hub.json   # (CPU, ~5 min)
PYTHONPATH=. python submission/e2_shared_direction/e2.py --runs-root runs_colab \     # Figure 10 (needs the
  --datasets tgbl-wiki-v2 tgbl-uci --seeds 5 6 7 8 9 --n-val 5000 --n-fit 20000        #  pretraining checkpoints)
PYTHONPATH=. python submission/claim2_entropy/analyze_entropy.py --runs-root colab_results/runs_colab \
  --data-root data/tgb --download --datasets tgbl-wiki-v2 tgbl-uci --seeds 5 6 7 8 9 \
  --out submission/claim2_entropy/results                                               # entropy test
python submission/false_negatives/measure.py --data-root data/tgb \
  --out submission/false_negatives/results.json                                         # Figure 12
```

The exact E2 run is `submission/e2_shared_direction/run_on_colab.sh`; each folder's README and `PREREG.md` give details.

**6. Figures.** Each script in `submission/figs_paper/scripts/` and `submission/figs_paper/gif/scripts/` redraws its
figure from the saved results (`cd` into the script's folder, then `python <script>.py`):

| Blog figure | Script |
|---|---|
| Fig. 1 (event-stream GIF), Fig. 8 (averaging GIF), Fig. 11 (false-negative GIF) | `gif/scripts/gif_events.py`, `gif_averaging.py`, `gif_negative_sampling.py` |
| Fig. 2 (TG-JEPA architecture) | `svg/fig_jepa_arch.svg` |
| Fig. 7 (three training stages) | `scripts/charts.py` |
| Fig. 9 (synthetic test) | `scripts/analyze.py` |
| Fig. 10 (shared direction), Fig. 12 (false negatives) | `scripts/make_new.py` |
| Entropy and replication figures (not in the blog) | `scripts/entropy.py`, `scripts/replication.py` |

Figures 3-6 and Tables 1-3 plot numbers from `docs/stats/` and `docs/final_report_tables.md`.

---

## Engineering notes

Does JEPA-style self-supervised pretraining of a temporal-graph history encoder improve
future link prediction (TGB, MRR against official negatives) over training the same
backbone from scratch, especially on new node pairs and low-history nodes?
This repo has the data layer, EdgeBank, the per-node `HistoryEncoder` + `LinkScorer`,
supervised training (setup A), grouped evaluation, aggregation, and self-supervised
pretraining (JEPA for setups B/C, CPC-style InfoNCE control for D).

## Setup (Python 3.10, CUDA 12.x driver; Linux or Windows)

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows (Git Bash): source .venv/Scripts/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .[dev]
python -m pytest -q                       # fast, synthetic data, no downloads
```

All commands below assume the activated venv and the repo root as working directory
(every path is relative). Developed on Windows with one 8 GB RTX 2070 SUPER.

On Stanford Sherlock (CentOS 7, glibc 2.17; round 2) the environment lives inside the repo, as the user asked:
`.cache/setup/setup_env.sh` installs uv's Python 3.10.17 (same as round 1) into `.cache/python`, creates `.venv`,
installs torch 2.6.0+cu124 and the pins with round 1's exact transitive versions (`.cache/setup/constraints-round1.txt`),
binary wheels only. `pandas==2.3.3` has no glibc-2.17 wheel and was built from source with `ml gcc/12.4.0` and
`LDFLAGS="-static-libstdc++ -static-libgcc"`; `clint`/`args` (py-tgb, pure Python) come as sdists. That Python does not
find CentOS's CA bundle: `export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt` before any download (the sbatch
template does). Tests need `ml system git/2.45.1` only for `git worktree`; they run with the system git 1.8.3.

Datasets are downloaded by py-tgb on first use into `data/` (git-ignored).
Names: `tgbl-wiki-v2` (py-tgb serves it as `tgbl-wiki`, version 2) and `tgbl-uci`.

## Running

```bash
# EdgeBank (unlimited + time-window), full val/test, through the shared evaluate()
python scripts/run_edgebank.py --config configs/wiki.yaml
# TGB's own EdgeBank protocol (per-batch memory updates) for comparison; py-tgb (tgbl-*) datasets only
python scripts/edgebank_tgb_reference.py --config configs/wiki.yaml

# Setup A: supervised from scratch
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name A_scratch
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name A_scratch_pairfeats \
    --set scorer.pair_feats=true
# any config key in configs/base.yaml can be overridden: --set model.L=64 train.lr=3e-4 ... (unknown keys are errors;
# add a new key to base.yaml with its default first). train.min_epochs=N: early stopping cannot trigger before epoch N
# train.max_minutes (default null) optionally caps wall-clock time; summarize.py flags runs it stopped (!T)
# train.train_frac=0.1 fine-tunes on a fixed-seed 10% of the training events (positives only; histories and
# pretraining still use every event; train.train_frac_seed picks the subset, the same for every run)

# Aggregate: markdown table per dataset, mean ± 95% t-CI over seeds
python scripts/summarize.py            # --split val for validation numbers
# paired per-seed deltas vs a reference setup (mean ± 95% t-CI over common seeds)
python scripts/summarize.py --delta A_scratch_pairfeats --ref A_scratch
```

Configs: `configs/base.yaml` holds all defaults; `configs/<dataset>.yaml` overrides it.

## Run-dir layout

```
runs/<dataset>/<setup_name>/seed<k>/
  config.yaml        resolved config
  metrics.json       per-epoch log (loss, subsampled val MRR, timings) + final full
                     val/test metrics: overall and per group (repeated/new/low_history), with sizes
                     + val_excl_sel: val metrics over the events outside the early-stopping subsample
  rr_val.npy         per-event reciprocal ranks, aligned to the split's events (NaN = not evaluated)
  rr_test.npy
  groups_{val,test}.npz   global event_idx, event times t, boolean group labels, aligned with rr_*.npy;
                     groups_val.npz also holds `selection` (True = event in the early-stopping subsample)
  train_state.pt     while a run is in progress: everything needed to resume it (deleted when it succeeds)
  ckpt.pt            {"encoder": state_dict, "scorer": state_dict, "config": ..., "epoch", "val_mrr"}
```

Starting a run deletes the previous run's result files in its dir (`metrics.json`, `ckpt.pt`,
`rr_*.npy`, `groups_*.npz`; for pretraining `ckpt.pt`, `metrics.json`) before writing the new
`config.yaml`, so a crashed rerun never leaves old results next to a new config. Checkpoints are
written atomically (temp file + `os.replace`). `summarize.py` skips seed dirs not named `seed<int>`,
lists the seeds behind every row, flags runs stopped by the time budget (!T), fine-tuned from an
incomplete pretraining checkpoint (!I) or from a different pretrain seed (!S), and warns when a
`--delta` setup and the reference cover different seeds.

Deltas/CIs between setups are meant to be computed offline from `rr_*.npy` (same event order
for every setup).

## Design notes

- `HistoryIndex` (`tgjepa/data/history.py`): CSR over (node, time) of all events, each event
  stored in both endpoints' histories. `query(nodes, times, L)` returns the L most recent events
  with time **strictly** before the query time (one `searchsorted` per query, GPU-friendly).
  Streaming setting: earlier val/test events are visible at val/test time.
- Groups (`tgjepa/data/groups.py`): `repeated` (unordered pair seen strictly earlier), `new`,
  `low_history` (source has < 5 strictly-earlier events; `groups.low_history_threshold`).
- `HistoryEncoder` is per-node (no pair-dependent input); it returns per-token outputs, a mask, and
  the pooled `z`. `LinkScorer` is an MLP on `[z_u; z_v]`; `scorer.pair_feats=true` adds three
  co-occurrence counts as a diagnostic.
- Evaluation encodes each distinct (node, time) once per batch, in chunks, with AMP.
- EdgeBank here uses strict-time memory (every event with time < t). TGB's leaderboard protocol
  updates memory once per batch of 200, so the events in a batch cannot see each other. That
  difference is the only reason our wiki EdgeBank numbers are higher than the leaderboard's:
  `edgebank_tgb_reference.py` gives the leaderboard values with `--bs 200`, and with `--bs 1` it
  matches `run_edgebank.py` to 4 decimals.

## Pretraining (setups B, C, D)

`scripts/pretrain.py` (`tgjepa/train/pretrain.py`; config sections `pretrain`, `predictor`).
Each training event (u, v, t) gives anchors (u, t) and (v, t). Context = H_anchor(t) through the
context encoder + predictor (`tgjepa/models/predictor.py`) -> one prediction per horizon
j in `pretrain.horizons`. Target = pooled z of the EMA target encoder on H_p(t_j), where p, t_j are
partner/time of the anchor's j-th event with time >= t (`HistoryIndex.future`; j=1 is the anchor
event itself or a same-timestamp sibling), restricted to training-period events (train events are
asserted to be the first chronological block). `pretrain.loss=cosine` (JEPA) or `infonce`
(CPC control: same anchors/targets/predictor, positives vs all other valid targets in the batch,
same-partner-node targets masked). No label-based selection: the final `ckpt.pt` is the result.

Pretrain run dir: `config.yaml`, `metrics.json` (per epoch: loss, valid-target fraction per
horizon, collapse metrics on a fixed probe set -- context RankMe / mean per-dim std / mean pairwise
cosine, target RankMe -- epoch time), `ckpt.pt` = `{encoder, target_encoder, predictor, config, epoch,
completed}` (saved every epoch; `completed` is true only after the last epoch).
Fine-tuning loads `encoder` (context encoder) strictly; `--init-encoder-key target_encoder` loads the
EMA encoder instead. `--freeze-encoder`: no grad, not in the optimizer, locked in eval mode.
Loading fails if the checkpoint is not `completed` (or has no such flag) unless
`--allow-incomplete-pretrain` is given (then it warns), and always fails if the checkpoint's `model`
config differs from the fine-tune run's in any key (L, num_heads, dropout, ... do not change tensor
shapes). The fine-tune `metrics.json` records `pretrain_completed`, `pretrain_epoch`, `pretrain_seed`.
InfoNCE additionally masks pairs of targets whose partners both have an empty history at the target
time (identical CLS-only embeddings).

Full sweep, bash, from the repo root (fine-tune seed k uses pretrain seed k; the
pretrain checkpoint is shared by the pair_feats on/off runs). Re-running setup A on the same
machine keeps the paired A-vs-B/C/D deltas free of hardware/software differences.

```bash
set -e   # a failed step stops the sweep
CFG=configs/wiki.yaml
P=runs/tgbl-wiki-v2
for k in 0 1 2 3 4; do
  # A: scratch (reference)
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name A_scratch --no-progress
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name A_scratch_pairfeats --set scorer.pair_feats=true --no-progress
  # pretraining
  python scripts/pretrain.py --config $CFG --seed $k --setup-name pretrain_jepa --no-progress
  python scripts/pretrain.py --config $CFG --seed $k --setup-name pretrain_cpc --set pretrain.loss=infonce --no-progress
  # B: JEPA -> fine-tune
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name B_jepa_ft --init-encoder $P/pretrain_jepa/seed$k/ckpt.pt --no-progress
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name B_jepa_ft_pairfeats --init-encoder $P/pretrain_jepa/seed$k/ckpt.pt --set scorer.pair_feats=true --no-progress
  # C: JEPA -> frozen encoder, scorer only
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name C_jepa_frozen --init-encoder $P/pretrain_jepa/seed$k/ckpt.pt --freeze-encoder --no-progress
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name C_jepa_frozen_pairfeats --init-encoder $P/pretrain_jepa/seed$k/ckpt.pt --freeze-encoder --set scorer.pair_feats=true --no-progress
  # D: CPC (InfoNCE) -> fine-tune
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name D_cpc_ft --init-encoder $P/pretrain_cpc/seed$k/ckpt.pt --no-progress
  python scripts/train_supervised.py --config $CFG --seed $k --setup-name D_cpc_ft_pairfeats --init-encoder $P/pretrain_cpc/seed$k/ckpt.pt --set scorer.pair_feats=true --no-progress
done

python scripts/summarize.py --delta B_jepa_ft C_jepa_frozen D_cpc_ft --ref A_scratch
python scripts/summarize.py --delta B_jepa_ft_pairfeats C_jepa_frozen_pairfeats D_cpc_ft_pairfeats --ref A_scratch_pairfeats
```

Optional variants: `--init-encoder-key target_encoder` (fine-tune from the EMA encoder),
`--set predictor.type=mlp` or `predictor.n_layers=4` (predictor ablations), `pretrain.var_weight=0.1`
(collapse fallback; off by default). Pretraining on wiki took ~28 s/epoch (~15 min for 30 epochs)
on the 2070 SUPER. `pretrain.max_minutes` (default null = no cap) optionally caps wall-clock time;
a capped run stops before the LR/EMA schedules finish, leaves `completed: false`, and fine-tuning from
it then needs `--allow-incomplete-pretrain`.

## Running a plan on a GPU cluster

Round 2 on Sherlock: the `lean` plans of HANDOFF.md section 5 (`python scripts/sweep_plan.py lean`, then
`lean --a-long --config configs/<x>.yaml` once a dataset's 5 B runs succeeded) run as an array of 1-GPU runner jobs
on the preemptible `owners` partition (`-C GPU_SKU:L40S`, `--requeue`), all on the same plans; locks keep them apart
and `--exit-when-idle` releases a runner's GPU when nothing is left for it:

```bash
mkdir -p logs/slurm
sbatch --array=0-39 scripts/slurm/run_plan.sbatch --plan sweeps/lean_gates.json --plan sweeps/lean_GoogleLocal.json \
    --plan sweeps/lean_tgbl-wiki-v2.json --plan sweeps/lean_tgbl-uci.json --plan sweeps/lean_tgbl-wiki-v2_frac10.json
```

`scripts/sweep_plan.py` writes the sweep as a plan (`sweeps/*.json`: one job per run dir with its README command,
GPU/CPU kind, dependencies, priority); `scripts/run_plan.py` (standard library only) runs plans on one machine's
GPUs, one single-GPU process per run pinned with `CUDA_VISIBLE_DEVICES`, dependencies first, higher priority first.
Use it from the project's environment with `pip install -e .` done in this checkout (it refuses to start if the runs
would import `tgjepa` from another checkout).

```bash
python scripts/run_plan.py run --plan sweeps/main_wiki.json --dry-run        # order; skipped (done) and blocked runs
python scripts/run_plan.py run --plan sweeps/main_wiki.json --gpus 0,1,2,3   # a plain multi-GPU box
sbatch scripts/slurm/run_plan.sbatch --plan sweeps/main_wiki.json            # SLURM: one node, its allocated GPUs
python scripts/run_plan.py status --plan sweeps/main_wiki.json               # done / running / failed / blocked
python scripts/run_plan.py prepare --plan sweeps/main_all.json               # datasets only (login node)
python scripts/collect_report.py > report.md                                 # tables + per-run log table
```

- Rerunning the same command continues the plan: a run is skipped if it already succeeded at the same code commit
  (last commit touching `tgjepa/`, `configs/`, `pyproject.toml`, the run scripts) and environment (Python, torch,
  GPU model), its outputs exist and its dependencies were not rerun since. `--force GLOB` reruns runs,
  `--only GLOB` restricts the launch; the runner refuses uncommitted changes to the code unless `--allow-dirty`.
- Runs execute this checkout as it is when they start. Do not edit, commit, pull or check out code here while a
  launch runs (develop in another clone): if the code changes, the runner starts nothing new, lets running runs
  finish, does not reuse runs that saw the change, and exits with code 3. Rerun the command to continue.
- Datasets: before the first run, the runner loads each dataset once (download + preprocessing into `data/`), one
  process at a time, so parallel runs never download the same files; if that fails, that dataset's runs are
  blocked. Compute nodes without internet: run `prepare` on a login node first.
- Resume (round 2, user decision): a plan job marked `"resumable": true` (training jobs in the `lean` plans) whose
  previous attempt was killed or lost (preemption, time limit, node failure) at the same code commit, environment,
  argv and dependencies continues after its last finished epoch (`train_state.pt`, see `tgjepa/train/state.py`);
  anything else starts from scratch with its run dir cleared. `--retries R` retries failed runs; dependents of a
  failed run are blocked, the rest continue.
- `logs/<run dir>/attempt<n>.{log,json}` hold each attempt's output and record (argv, commit, host, GPU, wall-clock,
  exit code, GPU utilisation / memory, peak RSS); `status.json` is the latest attempt; `logs/launches/<id>/` has the
  launch's event log and live status.
- `logs/<run dir>/.lock` (atomic create) keeps two processes off one run dir, also across runners on different nodes
  sharing the filesystem: start one runner per node with the same plans (merge plans with repeated `--plan` rather
  than starting several runners on one machine; if you do, `logs/gpus/<host>/` locks keep them off each other's
  GPUs). SIGTERM / SIGINT / SIGHUP (e.g. the SLURM time limit, see the template) kills the runs cleanly and marks
  them `killed`. Run the runner in `tmux`/`screen` or with `nohup` on a plain box: closing the SSH session stops it.
- Plan commands start with `python`; the runner substitutes its own interpreter. See the docstring of
  `scripts/run_plan.py` for every option and for how locks left by dead runners are handled.
