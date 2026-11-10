# TG-JEPA (baseline stage)

Does JEPA-style self-supervised pretraining of a temporal-graph history encoder improve
future link prediction (TGB, MRR against official negatives) over training the same
backbone from scratch, especially on new node pairs and low-history nodes?
This repo currently has the baseline stage: data layer, EdgeBank, the per-node
`HistoryEncoder` + `LinkScorer`, supervised training (setup A), grouped evaluation,
and aggregation.

## Setup (Windows, Python 3.10, CUDA 12.x driver)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/Scripts/python -m pip install -e .[dev]
.venv/Scripts/python -m pytest -q          # fast, synthetic data, no downloads
```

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
# any config key can be overridden: --set model.L=64 train.max_minutes=20 ...

# Aggregate: markdown table per dataset, mean ± 95% t-CI over seeds
python scripts/summarize.py            # --split val for validation numbers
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

## Next: pretraining

The hooks for setups B/C/D are in place:
- `--init-encoder <ckpt>` loads only the `encoder` state dict (from a pretraining checkpoint
  saved with the same `{"encoder": ...}` key), then fine-tunes encoder + scorer (B, D).
- `--freeze-encoder` trains only the scorer on top of a frozen encoder (C).
- `HistoryEncoder.forward` returns per-token outputs `tokens (N, 1+L, d)` + `mask`, which the
  JEPA predictor will consume; the encoder holds no data (the `HistoryIndex` is a forward
  argument, and `HistoryIndex.__deepcopy__` returns itself), so `copy.deepcopy(encoder)` gives an
  EMA target encoder without duplicating the index.
- Future-event targets: the j-th event of node u after time t is CSR slot
  `searchsorted(key, u*T + (t - t0), side="right") + j` (valid while `< ptr[u+1]`), i.e. a constant
  offset from the same search used by `query`; restrict to training-period events by checking that
  slot's time/edge index. See the docstring in `history.py`.
