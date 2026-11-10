"""EdgeBank reference baseline through the shared evaluate().

python scripts/run_edgebank.py --config configs/wiki.yaml [--modes unlimited tw]
Writes runs/<dataset>/edgebank_<mode>/seed0/{config.yaml,metrics.json,rr_*.npy,groups_*.npz}.
"""
import argparse
import time

import torch

from tgjepa.data.datasets import load_dataset
from tgjepa.data.groups import compute_groups
from tgjepa.data.history import HistoryIndex
from tgjepa.eval.evaluate import evaluate
from tgjepa.models.edgebank import EdgeBank
from tgjepa.utils import apply_overrides, load_config, make_run_dir, save_config, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--modes", nargs="*", default=["unlimited", "tw"])
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = apply_overrides(load_config(args.config), args.set)
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    data = load_dataset(cfg["dataset"], root=cfg.get("data_root", "data"))
    hist = HistoryIndex(data.src, data.dst, data.t, data.num_nodes).to(device)
    groups = compute_groups(data.src, data.dst, data.t, data.num_nodes, hist, cfg["groups"]["low_history_threshold"])
    train_t = data.t[data.split_indices("train")]
    window = EdgeBank.tgb_window(train_t, cfg["edgebank"]["time_window_ratio"])

    for mode in args.modes:
        eb = EdgeBank(data.src, data.dst, data.t, data.num_nodes, mode=mode, window=window if mode == "tw" else None).to(device)
        c = dict(cfg, setup_name=f"edgebank_{mode}", seed=0)
        c["edgebank"] = dict(cfg["edgebank"], mode=mode, window=window if mode == "tw" else None)
        run_dir = make_run_dir(cfg.get("runs_root", "runs"), data.name, c["setup_name"], 0)
        save_config(c, run_dir / "config.yaml")
        log = {"dataset": data.name, "setup_name": c["setup_name"], "seed": 0, "epochs_run": 0}
        for split in ["val", "test"]:
            t0 = time.time()
            r = evaluate(eb.score, data, split, groups, batch_events=cfg["eval"]["batch_events"], device=device, save_dir=run_dir)
            log[split] = r["metrics"]
            m = r["metrics"]
            print(
                f"[{c['setup_name']} {split}] mrr={m['mrr']:.4f} (n={m['n']}) "
                f"repeated={m['mrr_repeated']:.4f} (n={m['n_repeated']}) new={m['mrr_new']:.4f} (n={m['n_new']}) "
                f"low_hist={m['mrr_low_history']:.4f} (n={m['n_low_history']}) [{time.time() - t0:.1f}s]",
                flush=True,
            )
        save_json(log, run_dir / "metrics.json")


if __name__ == "__main__":
    main()
