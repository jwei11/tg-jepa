"""Time the three-hop path features at a dataset's real scale (run before launching F5; FOLLOWUPS.md section 5).

python scripts/bench_paths.py --config configs/googlelocal.yaml [--device cuda] [--reps 20]

Training-like call: 200 training events, positives + uniform negatives together (as supervised.py does).
Eval-like call: 100 val events x (1 + C) candidates through make_score_fn's pair chunking.
Prints ms per call and the projected extra minutes per training epoch and per full val+test evaluation.
"""
from __future__ import annotations

import argparse
import time

import torch

from tgjepa.data.datasets import edge_features_for, load_dataset
from tgjepa.data.history import HistoryIndex
from tgjepa.models.paths import path_features
from tgjepa.utils.config import apply_overrides, load_config


def timed(fn, reps, device):
    fn()  # warm-up
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(reps):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t0) / reps * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    dev = torch.device(args.device)
    data = load_dataset(cfg["dataset"], root=cfg["data_root"])
    hist = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, edge_features_for(cfg, data)).to(dev)
    K = cfg["scorer"].get("path_L") or cfg["model"]["L"]
    g = torch.Generator().manual_seed(0)
    tr = data.split_indices("train")
    bs = cfg["train"]["batch_size"]
    ev = tr[torch.randint(len(tr) // 2, len(tr), (bs,), generator=g)]
    src, dst, t = data.src[ev].to(dev), data.dst[ev].to(dev), data.t[ev].to(dev)
    neg = torch.randint(data.dst_min, data.dst_max + 1, (bs,), generator=g).to(dev)
    train_ms = timed(lambda: path_features(hist, torch.cat([src, src]), torch.cat([dst, neg]), torch.cat([t, t]), K),
                     args.reps, dev)
    va = data.split_indices("val")
    nb = cfg["eval"]["batch_events"]
    ve = va[torch.randint(0, len(va), (nb,), generator=g)]
    C = 100 if cfg["dataset"] == "GoogleLocal" else 999
    vs, vt = data.src[ve].to(dev), data.t[ve].to(dev)
    cand = torch.randint(data.dst_min, data.dst_max + 1, (nb, C + 1), generator=g).to(dev)
    u, v, tt = vs.repeat_interleave(C + 1), cand.reshape(-1), vt.repeat_interleave(C + 1)
    pc = cfg["eval"]["pair_chunk"]
    eval_ms = timed(lambda: [path_features(hist, u[s:s + pc], v[s:s + pc], tt[s:s + pc], K)
                             for s in range(0, u.numel(), pc)], max(3, args.reps // 4), dev)
    steps = (len(tr) + bs - 1) // bs
    n_eval = len(va) + len(data.split_indices("test"))
    print(f"{cfg['dataset']}: K={K}, {steps} steps/epoch, device {dev}"
          + (f" ({torch.cuda.get_device_name(dev)})" if dev.type == "cuda" else ""))
    print(f"  training call ({2 * bs} pairs): {train_ms:.1f} ms -> +{train_ms * steps / 60000:.1f} min per epoch")
    print(f"  eval call ({nb} events x {C + 1} candidates): {eval_ms:.1f} ms -> "
          f"+{eval_ms * n_eval / nb / 60000:.1f} min per full val+test evaluation")
    if dev.type == "cuda":
        print(f"  peak CUDA memory {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
