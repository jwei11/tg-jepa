"""Supervised training (setup A, or fine-tune stage of B/C/D).

python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 \
    [--setup-name A_scratch] [--init-encoder ckpt.pt] [--freeze-encoder] [--allow-incomplete-pretrain] [--set key=value ...]
"""
import argparse

from tgjepa.data.datasets import load_dataset
from tgjepa.train.state import resume_requested
from tgjepa.train.supervised import train_supervised
from tgjepa.utils import apply_overrides, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--setup-name", default=None)
    ap.add_argument("--init-encoder", default=None, help="checkpoint whose 'encoder' state dict initialises the encoder")
    ap.add_argument("--init-encoder-key", default=None, choices=["encoder", "target_encoder"],
                    help="which state dict of the pretraining ckpt to load (default: encoder = context encoder)")
    ap.add_argument("--freeze-encoder", action="store_true", help="train only the scorer")
    ap.add_argument("--allow-incomplete-pretrain", action="store_true",
                    help="accept a pretraining ckpt that is not marked completed (warns instead of failing)")
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. scorer.pair_feats=true")
    ap.add_argument("--no-progress", action="store_true")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.setup_name:
        cfg["setup_name"] = args.setup_name
    if args.init_encoder:
        cfg["init_encoder"] = args.init_encoder
    if args.init_encoder_key:
        cfg["init_encoder_key"] = args.init_encoder_key
    if args.freeze_encoder:
        cfg["freeze_encoder"] = True
    if args.allow_incomplete_pretrain:
        cfg["allow_incomplete_pretrain"] = True

    data = load_dataset(cfg["dataset"], root=cfg.get("data_root", "data"))
    log = train_supervised(cfg, data, progress=not args.no_progress, resume=resume_requested())
    print("best epoch", log["best_epoch"], "of", log["epochs_run"])


if __name__ == "__main__":
    main()
