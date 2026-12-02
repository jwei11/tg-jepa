# TG-JEPA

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

Datasets are downloaded by py-tgb on first use into `data/` (git-ignored).
Names: `tgbl-wiki-v2` (py-tgb serves it as `tgbl-wiki`, version 2) and `tgbl-uci`.

## Running

```bash
# EdgeBank (unlimited + time-window), full val/test, through the shared evaluate()
python scripts/run_edgebank.py --config configs/wiki.yaml
# TGB's own EdgeBank protocol (per-batch memory updates) for comparison
python scripts/edgebank_tgb_reference.py --config configs/wiki.yaml

# Setup A: supervised from scratch
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name A_scratch
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name A_scratch_pairfeats \
    --set scorer.pair_feats=true
# any config key can be overridden: --set model.L=64 train.lr=3e-4 ...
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
  rr_val.npy         per-event reciprocal ranks, aligned to the split's events (NaN = not evaluated)
  rr_test.npy
  groups_{val,test}.npz   global event_idx + boolean group labels, aligned with rr_*.npy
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
