"""Supervised link-prediction training (setup A; also the fine-tune stage of B/C/D).

Chronological mini-batches over training events, one uniformly random negative
destination per positive from [dst_min, dst_max] (TGB baseline convention), loss
    L_sup = -log sigma(s(u, v, t)) - log(1 - sigma(s(u, v', t)))
(BCE-with-logits, each term averaged over the batch). Early stopping on (optionally
subsampled) validation MRR; the best checkpoint is restored for the final full
val + test evaluation.
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.datasets import TGData
from ..data.groups import compute_groups
from ..data.history import HistoryIndex
from ..eval.evaluate import evaluate
from ..models.link_model import LinkPredModel
from ..utils import make_run_dir, save_config, save_json, seed_everything


def load_encoder_weights(model: LinkPredModel, path: str) -> None:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck["encoder"] if isinstance(ck, dict) and "encoder" in ck else ck
    missing, unexpected = model.encoder.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[init-encoder] missing={missing} unexpected={unexpected}")


def save_checkpoint(model: LinkPredModel, cfg: dict, path: Path, **extra) -> None:
    torch.save(
        {"encoder": model.encoder.state_dict(), "scorer": model.scorer.state_dict(), "config": cfg, **extra},
        path,
    )


def run_eval(model, hist, data, groups, split, cfg, device, max_events=None, save_dir=None, progress=False):
    model.eval()
    ec = cfg["eval"]
    fn = model.make_score_fn(hist, chunk=ec["eval_chunk"], pair_chunk=ec.get("pair_chunk", 32768), amp=ec.get("amp", True))
    return evaluate(
        fn,
        data,
        split,
        groups,
        batch_events=ec["batch_events"],
        max_events=max_events,
        subsample_seed=ec.get("subsample_seed", 0),
        device=device,
        save_dir=save_dir,
        progress=progress,
    )


def train_supervised(
    cfg: dict,
    data: TGData,
    hist: HistoryIndex | None = None,
    groups: dict | None = None,
    run_dir: str | Path | None = None,
    progress: bool = True,
) -> dict:
    seed = int(cfg["seed"])
    seed_everything(seed)
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    tc = cfg["train"]
    amp = bool(tc.get("amp", True)) and device.type == "cuda"

    if run_dir is None:
        run_dir = make_run_dir(cfg.get("runs_root", "runs"), data.name, cfg["setup_name"], seed)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")

    if hist is None:
        hist = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    hist.to(device)
    if groups is None:
        groups = compute_groups(data.src, data.dst, data.t, data.num_nodes, hist, cfg["groups"]["low_history_threshold"])

    model = LinkPredModel.from_config(cfg, data.num_nodes, hist.edge_dim).to(device)
    if cfg.get("init_encoder"):
        load_encoder_weights(model, cfg["init_encoder"])
    freeze = bool(cfg.get("freeze_encoder", False))
    if freeze:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(tc["lr"]), weight_decay=float(tc.get("weight_decay", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    train_idx = data.split_indices("train")
    tr_src = data.src[train_idx].to(device)
    tr_dst = data.dst[train_idx].to(device)
    tr_t = data.t[train_idx].to(device)
    n_train = train_idx.numel()
    bs = int(tc["batch_size"])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    log = {"dataset": data.name, "setup_name": cfg["setup_name"], "seed": seed, "epochs": []}
    best = {"val_mrr": -1.0, "epoch": -1, "state": None}
    bad = 0
    t_start = time.time()
    max_minutes = tc.get("max_minutes")
    for epoch in range(1, int(tc["epochs"]) + 1):
        model.train()
        if freeze:
            model.encoder.eval()
        t_ep = time.time()
        losses = []
        steps = range(0, n_train, bs)
        if progress:
            from tqdm import tqdm

            steps = tqdm(steps, desc=f"epoch {epoch}", mininterval=10, leave=False)
        for s in steps:
            src, dst, t = tr_src[s : s + bs], tr_dst[s : s + bs], tr_t[s : s + bs]
            neg = torch.randint(data.dst_min, data.dst_max + 1, src.shape, device=device, generator=gen)
            B = src.numel()
            out = model.encode(hist, torch.cat([src, dst, neg]), torch.cat([t, t, t]), amp=amp)
            z = out["z"].float()
            z_s, z_d, z_n = z[:B], z[B : 2 * B], z[2 * B :]
            if model.scorer.pair_feats:
                pf_p = model._pf(hist, src, dst, t)
                pf_n = model._pf(hist, src, neg, t)
            else:
                pf_p = pf_n = None
            lp = model.scorer(z_s, z_d, pf_p)
            ln = model.scorer(z_s, z_n, pf_n)
            loss = F.binary_cross_entropy_with_logits(lp, torch.ones_like(lp)) + F.binary_cross_entropy_with_logits(
                ln, torch.zeros_like(ln)
            )
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if tc.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, float(tc["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_secs = time.time() - t_ep

        v = run_eval(model, hist, data, groups, "val", cfg, device, max_events=tc.get("val_max_events"))
        vm = v["metrics"]
        entry = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "train_secs": train_secs,
            "val_mrr": vm["mrr"],
            "val_n": vm["n"],
            "val_secs": vm["seconds"],
        }
        log["epochs"].append(entry)
        print(
            f"[epoch {epoch}] loss={entry['loss']:.4f} val_mrr={vm['mrr']:.4f} (n={vm['n']}) "
            f"train {train_secs:.1f}s val {vm['seconds']:.1f}s",
            flush=True,
        )
        if vm["mrr"] > best["val_mrr"]:
            best = {"val_mrr": vm["mrr"], "epoch": epoch, "state": copy.deepcopy(model.state_dict())}
            save_checkpoint(model, cfg, run_dir / "ckpt.pt", epoch=epoch, val_mrr=vm["mrr"])
            bad = 0
        else:
            bad += 1
        save_json(log, run_dir / "metrics.json")
        if bad >= int(tc["patience"]):
            print(f"early stop at epoch {epoch} (best epoch {best['epoch']})", flush=True)
            break
        if max_minutes is not None and (time.time() - t_start) / 60 > float(max_minutes):
            print(f"time budget of {max_minutes} min reached after epoch {epoch}", flush=True)
            log["stopped_by_time_budget"] = True
            break

    model.load_state_dict(best["state"])
    log["best_epoch"] = best["epoch"]
    log["epochs_run"] = len(log["epochs"])
    log["train_minutes"] = (time.time() - t_start) / 60
    for split in ["val", "test"]:
        r = run_eval(model, hist, data, groups, split, cfg, device, max_events=None, save_dir=run_dir, progress=progress)
        log[split] = r["metrics"]
        print(f"[final {split}] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r["metrics"].items()), flush=True)
        save_json(log, run_dir / "metrics.json")
    return log
