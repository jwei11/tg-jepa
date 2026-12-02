"""Reference check: TGB's own EdgeBank protocol, run through TGB's loop.

EdgeBankPredictor lives in TGB's GitHub repo (modules/edgebank_predictor.py), not in
the py-tgb wheel, so its logic is ported here line-for-line (dict memory, window
prev_t/cur_t/duration) and run exactly like examples/linkproppred/tgbl-wiki/edgebank.py:
memory initialised with train edges; for each batch of 200 positives, score against
the official negatives with TGB's Evaluator, THEN add the batch to memory; val then
test with the same (growing) memory.

This differs from scripts/run_edgebank.py only in memory-update granularity
(per batch vs. strictly-earlier-in-time), which this script quantifies.

py-tgb datasets only (``tgbl-*``): the Evaluator gets the dataset's py-tgb name (tgbl-wiki-v2 -> tgbl-wiki,
tgbl-uci -> tgbl-uci); any other dataset (e.g. GoogleLocal, TGB-Seq) is refused before loading data.

python scripts/edgebank_tgb_reference.py --config configs/wiki.yaml [--bs 200]
"""
import argparse
import time

import numpy as np

from tgjepa.data.datasets import TGB_NAME, load_dataset
from tgjepa.utils import load_config


def tgb_name(dataset) -> str:
    """py-tgb name of one of our dataset names (the Evaluator's `name`); refuses non-py-tgb datasets."""
    if not str(dataset).startswith("tgbl-"):
        raise SystemExit(f"edgebank_tgb_reference.py is for py-tgb (tgbl-*) datasets only, got dataset={dataset!r}; "
                         "use scripts/run_edgebank.py for the others")
    return TGB_NAME.get(dataset, dataset)


class EdgeBankPredictorPort:
    def __init__(self, src, dst, ts, memory_mode="unlimited", time_window_ratio=0.15, pos_prob=1.0):
        assert memory_mode in ("unlimited", "fixed_time_window")
        self.memory_mode = memory_mode
        if memory_mode == "fixed_time_window":
            self.time_window_ratio = time_window_ratio
            duration = ts.max() - ts.min()
            self.prev_t = ts.min() + duration * (1 - time_window_ratio)
            self.cur_t = ts.max()
            self.duration = self.cur_t - self.prev_t
        else:
            self.prev_t = self.cur_t = self.duration = -1
        self.memory = {}
        self.pos_prob = pos_prob
        self.update_memory(src, dst, ts)

    def update_memory(self, src, dst, ts):
        if self.memory_mode == "unlimited":
            for s, d in zip(src, dst):
                self.memory[(s, d)] = 1
        else:
            if len(self.memory) == 0:
                for s, d, t in zip(src, dst, ts):
                    self.memory[(s, d)] = t
                return
            if ts.max() > self.cur_t:
                self.cur_t = ts.max()
                self.prev_t = self.cur_t - self.duration
            for s, d, t in zip(src, dst, ts):
                self.memory[(s, d)] = t

    def predict_link(self, qs, qd):
        pred = np.zeros(len(qs))
        for i, (s, d) in enumerate(zip(qs, qd)):
            v = self.memory.get((s, d))
            if v is None:
                continue
            if self.memory_mode == "fixed_time_window":
                if v >= self.prev_t:
                    pred[i] = self.pos_prob
            else:
                pred[i] = self.pos_prob
        return pred


def main():
    from tgb.linkproppred.evaluate import Evaluator

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--bs", type=int, default=200)
    args = ap.parse_args()
    cfg = load_config(args.config)
    name = tgb_name(cfg["dataset"])  # before loading any data
    data = load_dataset(cfg["dataset"], root=cfg.get("data_root", "data"))
    src, dst, t = data.src.numpy(), data.dst.numpy(), data.t.numpy()
    tr = data.train_mask.numpy()
    ev = Evaluator(name=name)
    for mode in ["unlimited", "fixed_time_window"]:
        eb = EdgeBankPredictorPort(src[tr], dst[tr], t[tr], memory_mode=mode, time_window_ratio=cfg["edgebank"]["time_window_ratio"])
        for split in ["val", "test"]:
            t0 = time.time()
            idx = data.split_indices(split).numpy()
            neg, nmask = data.negatives(split)
            neg, nmask = neg.numpy(), nmask.numpy()
            mrrs = []
            for s in range(0, len(idx), args.bs):
                b = idx[s : s + args.bs]
                for j, e in enumerate(b):
                    negs = neg[s + j][nmask[s + j]]
                    qd = np.concatenate([[dst[e]], negs])
                    qs = np.full(len(qd), src[e])
                    y = eb.predict_link(qs.tolist(), qd.tolist())
                    mrrs.append(ev.eval({"y_pred_pos": np.array([y[0]]), "y_pred_neg": np.array(y[1:]), "eval_metric": ["mrr"]})["mrr"])
                eb.update_memory(src[b].tolist(), dst[b].tolist(), t[b])
            print(f"[tgb-protocol edgebank {mode} {split}] mrr={np.mean(mrrs):.4f} (n={len(mrrs)}, bs={args.bs}) [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
