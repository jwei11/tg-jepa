"""Self-supervised pretraining of the HistoryEncoder (setups B/C: JEPA, D: CPC-style InfoNCE).

Every training event (u, v, t) gives two anchors (u, t), (v, t). Context = H_anchor(t)
(strictly before t) through the context encoder f_theta + predictor g_phi -> one prediction
per horizon j. Target y_j = pooled z of the EMA target encoder f_xi on H_p(t_j), where p / t_j
are the partner / time of the anchor's j-th event with time >= t (HistoryIndex.future),
restricted to training-period events. Loss: cosine (JEPA) or InfoNCE (CPC control);
everything else identical. No labels, no model selection: the final checkpoint is the result.

A run killed mid-way can resume after its last finished epoch (train/state.py).

Leakage: train events are asserted to be the chronologically first block, so every context
and target history (strictly before a training-event time) and every target event
(edge_idx < n_train) lies in the training period.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from ..data.datasets import TGData, edge_features_for
from ..data.history import HistoryIndex
from ..models.encoder import HistoryEncoder
from ..models.predictor import build_predictor
from ..models.ssl import cosine_loss, ema_update, infonce_loss, make_target_encoder, momentum_at, variance_penalty
from ..utils import clear_run_outputs, make_run_dir, save_config, save_json, seed_everything, torch_save_atomic
from ..utils.collapse import embedding_stats, rankme
from .state import STATE_OUTPUTS, drop_state, load_state, rng_states, save_state, set_rng_states


def train_period_cut(data: TGData) -> int:
    """n_train, after verifying train events are exactly global indices [0, n_train) and precede val/test in time."""
    tr = data.split_indices("train")
    n = tr.numel()
    assert torch.equal(tr, torch.arange(n)), "train events must be the first block of the event list"
    if n < data.num_events:
        assert int(data.t[n:].min()) >= int(data.t[:n].max()), "val/test events must not precede train events"
    return n


def _autocast(device, amp):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda")


@torch.no_grad()
def encode_targets(target_enc, hist, partner, ftime, valid, amp, chunk=16384):
    """Pooled target-encoder z for each valid (partner, t_j), deduplicated. Returns (N, H, d) fp32 (0 where invalid)."""
    N, H = partner.shape
    out = torch.zeros(N, H, target_enc.d, device=partner.device)
    if not bool(valid.any()):
        return out
    key = partner[valid] * hist.T + (ftime[valid] - hist.t0)
    uniq, inv = torch.unique(key, return_inverse=True)
    zs = []
    for s in range(0, uniq.numel(), chunk):
        u = uniq[s : s + chunk]
        with _autocast(partner.device, amp):
            zs.append(target_enc(hist, u // hist.T, u % hist.T + hist.t0)["z"].float())
    out[valid] = torch.cat(zs)[inv]
    return out


@torch.no_grad()
def probe_metrics(enc, target_enc, hist, nodes, times, amp, chunk=4096) -> dict:
    was_training = enc.training
    enc.eval()
    zc, zt = [], []
    for s in range(0, nodes.numel(), chunk):
        with _autocast(nodes.device, amp):
            zc.append(enc(hist, nodes[s : s + chunk], times[s : s + chunk])["z"].float())
            zt.append(target_enc(hist, nodes[s : s + chunk], times[s : s + chunk])["z"].float())
    enc.train(was_training)
    st = embedding_stats(torch.cat(zc))
    return {
        "ctx_rankme": st["rankme"],
        "ctx_std": st["std"],
        "ctx_mean_cos": st["mean_cos"],
        "tgt_rankme": rankme(torch.cat(zt)),
    }


# result files of a pretraining run; removed at the start of a (re)run in the same dir
RUN_OUTPUTS = ["ckpt.pt", "ckpt.pt.tmp", "metrics.json"] + STATE_OUTPUTS


def save_pretrain_ckpt(path, enc, target_enc, predictor, cfg, **extra):
    torch_save_atomic(
        {
            "encoder": enc.state_dict(),
            "target_encoder": target_enc.state_dict(),
            "predictor": predictor.state_dict(),
            "config": cfg,
            **extra,
        },
        path,
    )


def pretrain(cfg: dict, data: TGData, hist: HistoryIndex | None = None, run_dir=None, progress: bool = True,
             resume: bool = False) -> dict:
    """Pretrain one run. resume=True (scripts/pretrain.py passes TGJEPA_RESUME, set by
    scripts/run_plan.py) continues from <run_dir>/train_state.pt when it belongs to this run."""
    seed = int(cfg["seed"])
    seed_everything(seed, deterministic=bool(cfg.get("deterministic", False)))
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    pc = cfg["pretrain"]
    amp = bool(pc.get("amp", True)) and device.type == "cuda"
    horizons = [int(h) for h in pc["horizons"]]
    H = len(horizons)
    loss_kind = pc.get("loss", "cosine")
    assert loss_kind in ("cosine", "infonce"), loss_kind
    var_w = float(pc.get("var_weight", 0.0))

    if run_dir is None:
        run_dir = make_run_dir(cfg.get("runs_root", "runs"), data.name, cfg["setup_name"], seed)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = {"dataset": data.name, "num_events": int(data.num_events), "num_nodes": int(data.num_nodes)}
    st = load_state(run_dir, "pretrain", cfg, identity) if resume else None
    if st is None:
        clear_run_outputs(run_dir, RUN_OUTPUTS)
    save_config(cfg, run_dir / "config.yaml")

    if hist is None:
        hist = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, edge_features_for(cfg, data))
    hist.to(device)
    n_train = train_period_cut(data)

    enc = HistoryEncoder(num_nodes=data.num_nodes, edge_dim=hist.edge_dim, **HistoryEncoder.config_kwargs(cfg["model"])).to(device)
    predictor = build_predictor(cfg["predictor"], enc.d, H).to(device)
    target_enc = make_target_encoder(enc)

    params = list(enc.parameters()) + list(predictor.parameters())
    params = [p for p in params if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(pc["lr"]), weight_decay=float(pc.get("weight_decay", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    tr_src = data.src[:n_train].to(device)
    tr_dst = data.dst[:n_train].to(device)
    tr_t = data.t[:n_train].to(device)
    bs = int(pc["batch_size"])
    epochs = int(pc["epochs"])
    steps_per_epoch = math.ceil(n_train / bs)
    total_steps = epochs * steps_per_epoch
    warmup = int(round(float(pc.get("warmup_epochs", 1)) * steps_per_epoch))

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / max(warmup, 1)
        frac = (step - warmup) / max(total_steps - warmup, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(frac, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # fixed probe set for collapse metrics: (node, time) anchors from training events
    pg = torch.Generator().manual_seed(int(pc.get("probe_seed", 0)))
    n_probe = min(int(pc.get("probe_size", 4096)), 2 * n_train)
    pidx = torch.randperm(2 * n_train, generator=pg)[:n_probe]
    all_nodes = torch.cat([data.src[:n_train], data.dst[:n_train]])
    all_times = torch.cat([data.t[:n_train], data.t[:n_train]])
    probe_nodes, probe_times = all_nodes[pidx].to(device), all_times[pidx].to(device)

    log = {"dataset": data.name, "setup_name": cfg["setup_name"], "seed": seed, "loss_kind": loss_kind,
           "horizons": horizons, "n_train_events": n_train, "steps_per_epoch": steps_per_epoch,
           "edge_dim": int(hist.edge_dim), "epochs": []}
    step, start_epoch, prior_secs, loop_done = 0, 1, 0.0, False
    if st is None:
        init = probe_metrics(enc, target_enc, hist, probe_nodes, probe_times, amp)
        log["init_probe"] = init
        print("[init] " + " ".join(f"{k}={v:.4f}" for k, v in init.items()), flush=True)
    else:  # everything above is built exactly as in a fresh run, then overwritten
        enc.load_state_dict(st["encoder"])
        target_enc.load_state_dict(st["target_encoder"])
        predictor.load_state_dict(st["predictor"])
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        sched.load_state_dict(st["sched"])
        set_rng_states(st["rng"], gen=gen)
        log, step = st["log"], st["step"]
        start_epoch, prior_secs, loop_done = st["epoch"] + 1, st["train_seconds"], st["loop_done"]
        log.setdefault("resumes", []).append({"after_epoch": st["epoch"], "loop_done": loop_done})
        # ckpt.pt may be from a later epoch the killed attempt did not finish
        save_pretrain_ckpt(run_dir / "ckpt.pt", enc, target_enc, predictor, cfg, epoch=st["epoch"], completed=st["epoch"] == epochs)
        save_json(log, run_dir / "metrics.json")

    t_start = time.time()
    max_minutes = pc.get("max_minutes")
    for epoch in range(start_epoch, epochs + 1) if not loop_done else []:
        enc.train()
        predictor.train()
        t_ep = time.time()
        sums = {"loss": 0.0, "main": 0.0, "var": 0.0}
        n_steps = 0
        valid_cnt = torch.zeros(H, device=device)
        anchor_cnt = 0
        perm = torch.randperm(n_train, device=device, generator=gen)
        it = range(0, n_train, bs)
        if progress:
            from tqdm import tqdm

            it = tqdm(it, desc=f"pretrain epoch {epoch}", mininterval=10, leave=False)
        for s in it:
            ev = perm[s : s + bs]
            nodes = torch.cat([tr_src[ev], tr_dst[ev]])
            times = torch.cat([tr_t[ev], tr_t[ev]])
            partner, ftime, valid = hist.future(nodes, times, horizons, max_edge_idx=n_train)
            y = encode_targets(target_enc, hist, partner, ftime, valid, amp)
            with _autocast(device, amp):
                out = enc(hist, nodes, times)
                pred = predictor(out["tokens"], out["mask"], out["z"])
            if loss_kind == "cosine":
                main = cosine_loss(pred, y, valid)
            else:
                # partners with no events before t_j all encode to the same CLS-only target
                empty = hist.num_past_events(partner.reshape(-1), ftime.reshape(-1)).view_as(partner) == 0
                main = infonce_loss(pred, y, valid, partner, float(pc.get("temperature", 0.1)), empty=empty)
            loss = main
            vp = None
            if var_w > 0:
                vp = variance_penalty(out["z"])
                loss = loss + var_w * vp
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if pc.get("grad_clip"):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, float(pc["grad_clip"]))
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            ema_update(target_enc, enc, momentum_at(step, total_steps, float(pc.get("ema_start", 0.996))))
            sums["loss"] += loss.item()
            sums["main"] += main.item()
            sums["var"] += vp.item() if vp is not None else 0.0
            n_steps += 1
            valid_cnt += valid.sum(0)
            anchor_cnt += nodes.numel()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_secs = time.time() - t_ep
        pm = probe_metrics(enc, target_enc, hist, probe_nodes, probe_times, amp)
        entry = {
            "epoch": epoch,
            "loss": sums["loss"] / n_steps,
            "main_loss": sums["main"] / n_steps,
            "var_penalty": sums["var"] / n_steps,
            "valid_frac": {str(h): float(c) / anchor_cnt for h, c in zip(horizons, valid_cnt.tolist())},
            "lr": sched.get_last_lr()[0],
            "ema_m": momentum_at(step, total_steps, float(pc.get("ema_start", 0.996))),
            "train_secs": train_secs,
            **pm,
        }
        log["epochs"].append(entry)
        print(
            f"[epoch {epoch}] loss={entry['loss']:.4f} ctx_rankme={pm['ctx_rankme']:.1f} ctx_std={pm['ctx_std']:.3f} "
            f"ctx_cos={pm['ctx_mean_cos']:.3f} tgt_rankme={pm['tgt_rankme']:.1f} {train_secs:.1f}s",
            flush=True,
        )
        save_pretrain_ckpt(run_dir / "ckpt.pt", enc, target_enc, predictor, cfg, epoch=epoch, completed=epoch == epochs)
        save_json(log, run_dir / "metrics.json")
        stop = max_minutes is not None and (prior_secs + time.time() - t_start) / 60 > float(max_minutes)
        if stop:
            print(f"time budget of {max_minutes} min reached after epoch {epoch}", flush=True)
            log["stopped_by_time_budget"] = True
        loop_done = stop or epoch == epochs
        save_state(
            run_dir, "pretrain", cfg, identity, epoch,
            encoder=enc.state_dict(), target_encoder=target_enc.state_dict(), predictor=predictor.state_dict(),
            opt=opt.state_dict(), scaler=scaler.state_dict(), sched=sched.state_dict(), step=step,
            rng=rng_states(gen=gen), log=log, train_seconds=prior_secs + time.time() - t_start, loop_done=loop_done,
        )
        if stop:
            break

    log["epochs_run"] = len(log["epochs"])
    log["train_minutes"] = (prior_secs + time.time() - t_start) / 60  # summed over resumed attempts
    save_json(log, run_dir / "metrics.json")
    drop_state(run_dir)
    return log
