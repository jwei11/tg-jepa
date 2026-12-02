"""Self-supervised pretraining (JEPA: pretrain.loss=cosine; CPC control: pretrain.loss=infonce).

python scripts/pretrain.py --config configs/wiki.yaml --seed 0 --setup-name pretrain_jepa [--set key=value ...]
"""
import argparse

from tgjepa.data.datasets import load_dataset
from tgjepa.train.pretrain import pretrain
from tgjepa.train.state import resume_requested
from tgjepa.utils import apply_overrides, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--setup-name", default="pretrain_jepa")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. pretrain.loss=infonce")
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["setup_name"] = args.setup_name
    data = load_dataset(cfg["dataset"], root=cfg.get("data_root", "data"), load_negatives=False)
    log = pretrain(cfg, data, progress=not args.no_progress, resume=resume_requested())
    print("epochs run", log["epochs_run"], f"({log['train_minutes']:.1f} min)")


if __name__ == "__main__":
    main()
