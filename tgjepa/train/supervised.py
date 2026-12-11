"""Supervised link-prediction training (setup A; also the fine-tune stage of B/C/D).

Chronological mini-batches over training events, one uniformly random negative
destination per positive from [dst_min, dst_max] (TGB baseline convention), never the
positive's own destination (see sample_negatives), loss
    L_sup = -log sigma(s(u, v, t)) - log(1 - sigma(s(u, v', t)))
(BCE-with-logits, each term averaged over the batch). Early stopping on (optionally
subsampled) validation MRR; the best checkpoint is restored for the final full
val + test evaluation. A run killed mid-way can resume after its last finished epoch
(train/state.py).
"""
from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..data.datasets import TGData, edge_features_for
from ..data.groups import compute_groups
from ..data.history import HistoryIndex
from ..eval.evaluate import evaluate, group_metrics, subsample_positions
from ..models.link_model import LinkPredModel
from ..models.ssl import lock_eval
from ..utils import clear_run_outputs, make_run_dir, save_config, save_json, seed_everything, torch_save_atomic
from .state import STATE_OUTPUTS, drop_state, file_identity, load_state, rng_states, save_state, set_rng_states

# result files of a supervised run; removed at the start of a (re)run in the same dir
RUN_OUTPUTS = ["metrics.json", "ckpt.pt", "ckpt.pt.tmp", "rr_*.npy", "groups_*.npz"] + STATE_OUTPUTS


def subsample_train_events(train_idx: torch.Tensor, frac: float | None, seed: int = 0) -> torch.Tensor:
    """Fixed-seed subsample of the training events used as supervised positives (``train.train_frac``).

    Keeps round(frac * n) events (at least 1), in chronological order. The generator is seeded by
    ``train.train_frac_seed`` alone, not by the run seed, so every setup and seed fine-tunes on the
    same subset. Only the positives are subsampled: the HistoryIndex still holds every event, so the
    encoder's input histories are unchanged, and pretraining never reads this key.
    """
    if frac is None:
        return train_idx
    frac = float(frac)
    if not 0.0 < frac <= 1.0:
        raise ValueError(f"train.train_frac must be in (0, 1], got {frac}")
    n = train_idx.numel()
    if frac == 1.0:
        return train_idx
    k = max(1, int(round(frac * n)))
    g = torch.Generator().manual_seed(int(seed))
    keep = torch.randperm(n, generator=g)[:k].sort().values
    return train_idx[keep.to(train_idx.device)]


# the redraw generator of sample_negatives is seeded with run seed + this offset
REDRAW_SEED_OFFSET = 2654435769


def sample_negatives(dst: torch.Tensor, lo: int, hi: int, gen: torch.Generator, redraw_gen: torch.Generator):
    """One uniform negative destination in [lo, hi] per positive, never equal to that positive's dst.

    The first draw comes from ``gen`` exactly as before this fix (same stream, same values); only the
    draws that hit the positive's own dst are redrawn, from ``redraw_gen`` (seeded from the run seed).
    So every non-colliding negative is identical to round 1, and both generators advance the same
    way in every setup of a seed (A, A_long, B, C, D): the redraws depend only on the positives and
    the two generators. Returns (negatives, number of first draws that were redrawn).
    """
    if hi <= lo:
        raise ValueError(f"need at least two candidate destinations to draw a negative != dst, got [{lo}, {hi}]")
    neg = torch.randint(lo, hi + 1, dst.shape, device=dst.device, generator=gen)
    clash = neg == dst
    k = n_clash = int(clash.sum())
    while k:
        neg[clash] = torch.randint(lo, hi + 1, (k,), device=dst.device, generator=redraw_gen)
        clash = neg == dst
        k = int(clash.sum())
    return neg, n_clash


def check_model_config(ck_model: dict, model_cfg: dict, path) -> None:
    """Raise if the checkpoint's model config differs from the fine-tune run's in any key.

    L, num_heads, dropout, ... do not change tensor shapes, so a strict state-dict load
    cannot catch them.
    """
    diff = [
        f"{k}: ckpt={ck_model.get(k, '<missing>')!r} run={model_cfg.get(k, '<missing>')!r}"
        for k in sorted(set(ck_model) | set(model_cfg))
        if k not in ck_model or k not in model_cfg or ck_model[k] != model_cfg[k]
    ]
    if diff:
        raise ValueError(f"[init-encoder] model config of {path} differs from this run's: " + "; ".join(diff))


def load_encoder_weights(
    model: LinkPredModel, path: str, key: str = "encoder", model_cfg: dict | None = None, allow_incomplete: bool = False
) -> dict:
    """Strict load of ck[key] into model.encoder; any missing/unexpected key or shape mismatch raises.

    Also raises when the checkpoint is not a completed pretraining run (``completed`` false or
    absent) unless ``allow_incomplete``, and (with ``model_cfg``) when its stored model config
    differs from ``model_cfg``. Returns {pretrain_completed, pretrain_epoch, pretrain_seed}.
    """
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(ck, dict) or key not in ck:
        raise KeyError(f"[init-encoder] {path} has no {key!r} state dict (keys: {list(ck) if isinstance(ck, dict) else type(ck)})")
    completed = ck.get("completed")
    if completed is not True:
        what = "has no 'completed' flag (not written by pretrain.py)" if completed is None else f"is incomplete (epoch {ck.get('epoch')})"
        if not allow_incomplete:
            raise RuntimeError(f"[init-encoder] pretraining checkpoint {path} {what}; pass --allow-incomplete-pretrain to use it anyway")
        print(f"[warn] [init-encoder] pretraining checkpoint {path} {what}; loading it because allow_incomplete_pretrain is set", flush=True)
    ck_cfg = ck.get("config") if isinstance(ck.get("config"), dict) else {}
    if model_cfg is not None:
        if "model" in ck_cfg:
            check_model_config(ck_cfg["model"], model_cfg, path)
        elif not allow_incomplete:
            raise KeyError(f"[init-encoder] {path} stores no model config to compare against")
        else:
            print(f"[warn] [init-encoder] {path} stores no model config; cannot verify it matches this run", flush=True)
    model.encoder.load_state_dict(ck[key], strict=True)
    print(f"[init-encoder] loaded {key!r} from {path}", flush=True)
    return {"pretrain_completed": completed, "pretrain_epoch": ck.get("epoch"), "pretrain_seed": ck_cfg.get("seed")}


def save_checkpoint(model: LinkPredModel, cfg: dict, path: Path, **extra) -> None:
    torch_save_atomic(
        {"encoder": model.encoder.state_dict(), "scorer": model.scorer.state_dict(), "config": cfg, **extra},
        path,
    )


def save_state_checkpoint(state: dict, cfg: dict, path: Path, **extra) -> None:
    """save_checkpoint for a LinkPredModel state dict (the restored best weights of a resumed run)."""
    part = {m: {k[len(m) + 1 :]: v for k, v in state.items() if k.startswith(m + ".")} for m in ["encoder", "scorer"]}
    torch_save_atomic({**part, "config": cfg, **extra}, path)


def selection_positions(cfg: dict, n_val: int) -> np.ndarray:
    """Positions (within the val split) of the fixed early-stopping subsample: exactly the call
    evaluate() makes for the per-epoch val eval (run_eval with max_events=train.val_max_events)."""
    return subsample_positions(n_val, cfg["train"].get("val_max_events"), cfg["eval"].get("subsample_seed", 0))


def excl_selection_metrics(rr: np.ndarray, groups: dict[str, np.ndarray], selection: np.ndarray) -> dict:
    """Val metrics over the events OUTSIDE the early-stopping subsample (HANDOFF 3.1.2): the reported
    full-split val contains the 2,000 events the best epoch was picked on, which biases it upward.
    rr and groups are aligned to the full val split; selection is True on the subsample."""
    keep = ~selection
    m = group_metrics(rr[keep], {g: v[keep] for g, v in groups.items()})
    m["full_split"] = False
    m["n_selection"] = int(selection.sum())
    return m


def run_eval(model, hist, data, groups, split, cfg, device, max_events=None, save_dir=None, progress=False, save_extra=None):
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
        save_extra=save_extra,
    )


def train_supervised(
    cfg: dict,
    data: TGData,
    hist: HistoryIndex | None = None,
    groups: dict | None = None,
    run_dir: str | Path | None = None,
    progress: bool = True,
    resume: bool = False,
) -> dict:
    """Train one run. resume=True (scripts/train_supervised.py passes TGJEPA_RESUME, set by
    scripts/run_plan.py) continues from <run_dir>/train_state.pt when it belongs to this run."""
    seed = int(cfg["seed"])
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", False)))
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    tc = cfg["train"]
    amp = bool(tc.get("amp", True)) and device.type == "cuda"

    if run_dir is None:
        run_dir = make_run_dir(cfg.get("runs_root", "runs"), data.name, cfg["setup_name"], seed)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = {"dataset": data.name, "num_events": int(data.num_events), "num_nodes": int(data.num_nodes),
                "init_encoder": file_identity(cfg.get("init_encoder"))}
    st = load_state(run_dir, "supervised", cfg, identity) if resume else None
    if st is None:
        clear_run_outputs(run_dir, RUN_OUTPUTS)
    save_config(cfg, run_dir / "config.yaml")
    n_val = int(data.split_indices("val").numel())
    sel_pos = selection_positions(cfg, n_val)
    if len(sel_pos) == 0 or int(tc["epochs"]) < 1:
        raise ValueError(
            f"early stopping needs val events and at least one epoch: {len(sel_pos)} of {n_val} val events selected "
            f"(train.val_max_events={tc.get('val_max_events')}), train.epochs={tc['epochs']}"
        )
    min_epochs = tc.get("min_epochs")
    if min_epochs is not None:
        min_epochs = int(min_epochs)
        if not 1 <= min_epochs <= int(tc["epochs"]):
            raise ValueError(f"train.min_epochs={min_epochs} must be in [1, train.epochs={tc['epochs']}]")

    if hist is None:
        hist = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, edge_features_for(cfg, data))
    hist.to(device)
    if groups is None:
        groups = compute_groups(data.src, data.dst, data.t, data.num_nodes, hist, cfg["groups"]["low_history_threshold"])

    model = LinkPredModel.from_config(cfg, data.num_nodes, hist.edge_dim).to(device)
    pre_info = {}
    if cfg.get("init_encoder"):
        pre_info = load_encoder_weights(
            model,
            cfg["init_encoder"],
            cfg.get("init_encoder_key", "encoder"),
            model_cfg=cfg["model"],
            allow_incomplete=bool(cfg.get("allow_incomplete_pretrain", False)),
        )
    freeze = bool(cfg.get("freeze_encoder", False))
    if freeze:
        if not cfg.get("init_encoder"):
            print("[warn] --freeze-encoder without --init-encoder: training a scorer on a random encoder", flush=True)
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        lock_eval(model.encoder)  # dropout off even when model.train() is called
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(tc["lr"]), weight_decay=float(tc.get("weight_decay", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    train_idx = subsample_train_events(data.split_indices("train"), tc.get("train_frac"), int(tc.get("train_frac_seed", 0)))
    tr_src = data.src[train_idx].to(device)
    tr_dst = data.dst[train_idx].to(device)
    tr_t = data.t[train_idx].to(device)
    n_train = train_idx.numel()
    bs = int(tc["batch_size"])
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    redraw_gen = torch.Generator(device=device)
    redraw_gen.manual_seed(seed + REDRAW_SEED_OFFSET)

    log = {
        "dataset": data.name,
        "setup_name": cfg["setup_name"],
        "seed": seed,
        "init_encoder": cfg.get("init_encoder"),
        "init_encoder_key": cfg.get("init_encoder_key", "encoder") if cfg.get("init_encoder") else None,
        "freeze_encoder": freeze,
        **pre_info,  # pretrain_completed / pretrain_epoch / pretrain_seed when fine-tuning
        "train_frac": tc.get("train_frac"),
        "min_epochs": min_epochs,
        "n_train_events": int(n_train),  # supervised positives per epoch (after train_frac)
        "edge_dim": int(hist.edge_dim),  # edge-feature width the encoder sees (0 with use_edge_feat: false)
        "epochs": [],
    }
    best = {"val_mrr": -1.0, "epoch": -1, "state": None}
    bad = 0
    start_epoch, prior_secs, loop_done = 1, 0.0, False
    if st is not None:  # everything below is built exactly as in a fresh run, then overwritten
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        set_rng_states(st["rng"], gen=gen, redraw_gen=redraw_gen)
        log, bad = st["log"], st["bad"]
        b = st["best"]
        best_state = b["state"] if b["state"] is not None else (copy.deepcopy(model.state_dict()) if b["epoch"] == st["epoch"] else None)
        best = {"val_mrr": b["val_mrr"], "epoch": b["epoch"], "state": best_state}
        if best_state is not None:  # ckpt.pt may be from a later epoch the killed attempt did not finish
            save_state_checkpoint(best_state, cfg, run_dir / "ckpt.pt", epoch=b["epoch"], val_mrr=b["val_mrr"])
        start_epoch, prior_secs, loop_done = st["epoch"] + 1, st["train_seconds"], st["loop_done"]
        log.setdefault("resumes", []).append({"after_epoch": st["epoch"], "loop_done": loop_done})
        save_json(log, run_dir / "metrics.json")
    t_start = time.time()
    max_minutes = tc.get("max_minutes")
    for epoch in range(start_epoch, int(tc["epochs"]) + 1) if not loop_done else []:
        model.train()
        if freeze:
            model.encoder.eval()
        t_ep = time.time()
        losses = []
        n_redrawn = 0
        steps = range(0, n_train, bs)
        if progress:
            from tqdm import tqdm

            steps = tqdm(steps, desc=f"epoch {epoch}", mininterval=10, leave=False)
        for s in steps:
            src, dst, t = tr_src[s : s + bs], tr_dst[s : s + bs], tr_t[s : s + bs]
            neg, k = sample_negatives(dst, data.dst_min, data.dst_max, gen, redraw_gen)
            n_redrawn += k
            B = src.numel()
            out = model.encode(hist, torch.cat([src, dst, neg]), torch.cat([t, t, t]), amp=amp)
            z = out["z"].float()
            z_s, z_d, z_n = z[:B], z[B : 2 * B], z[2 * B :]
            # positive and negative pairs together: they share (src, t), so path walks are enumerated once
            pf, paf = model.extra_feats(hist, torch.cat([src, src]), torch.cat([dst, neg]), torch.cat([t, t]))
            pf_p, pf_n = pf.chunk(2) if pf is not None else (None, None)
            pa_p, pa_n = paf.chunk(2) if paf is not None else (None, None)
            lp = model.scorer(z_s, z_d, pf_p, pa_p)
            ln = model.scorer(z_s, z_n, pf_n, pa_n)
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
            "neg_redrawn": n_redrawn,  # training negatives that hit the positive's dst and were redrawn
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
        stop = bad >= int(tc["patience"]) and (min_epochs is None or epoch >= min_epochs)
        if stop:
            print(f"early stop at epoch {epoch} (best epoch {best['epoch']})", flush=True)
        elif max_minutes is not None and (prior_secs + time.time() - t_start) / 60 > float(max_minutes):
            print(f"time budget of {max_minutes} min reached after epoch {epoch}", flush=True)
            log["stopped_by_time_budget"] = stop = True
        loop_done = stop or epoch == int(tc["epochs"])
        save_state(
            run_dir, "supervised", cfg, identity, epoch,
            model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
            rng=rng_states(gen=gen, redraw_gen=redraw_gen),
            # the best weights are the current ones when this epoch is the best: not stored twice
            best={"val_mrr": best["val_mrr"], "epoch": best["epoch"], "state": None if best["epoch"] == epoch else best["state"]},
            bad=bad, log=log, train_seconds=prior_secs + time.time() - t_start, loop_done=loop_done,
        )
        if stop:
            break

    if best["state"] is None:
        raise RuntimeError(
            f"no epoch gave a finite val MRR ({len(log['epochs'])} epochs, val n={len(sel_pos)}, "
            f"last val_mrr={log['epochs'][-1]['val_mrr'] if log['epochs'] else None}); nothing to restore"
        )
    model.load_state_dict(best["state"])
    log["best_epoch"] = best["epoch"]
    log["epochs_run"] = len(log["epochs"])
    log["train_minutes"] = (prior_secs + time.time() - t_start) / 60  # training loop only, summed over resumed attempts
    selection = np.zeros(n_val, dtype=bool)
    selection[sel_pos] = True
    for split in ["val", "test"]:
        extra = {"selection": selection} if split == "val" else None
        r = run_eval(model, hist, data, groups, split, cfg, device, max_events=None, save_dir=run_dir, progress=progress, save_extra=extra)
        log[split] = r["metrics"]
        print(f"[final {split}] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r["metrics"].items()), flush=True)
        if split == "val":
            log["val_excl_sel"] = excl_selection_metrics(r["rr"], r["groups"], selection)
            print("[final val_excl_sel] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                                     for k, v in log["val_excl_sel"].items()), flush=True)
        save_json(log, run_dir / "metrics.json")
    drop_state(run_dir)
    return log
