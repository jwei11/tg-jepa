"""Shared evaluation: per-event reciprocal ranks against the official TGB negatives.

score_fn(src (B,), cand (B, C), t (B,)) -> (B, C) scores, where cand[:, 0] is the
true destination and cand[:, 1:] the official negatives (padded with arbitrary ids
where cand_mask is False; those columns are ignored). All tensors on `device`.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .ranking import reciprocal_ranks

ScoreFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]

GROUP_NAMES = ["repeated", "new", "low_history"]


def subsample_positions(n: int, max_events: int | None, seed: int = 0) -> np.ndarray:
    if max_events is None or max_events >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=max_events, replace=False))


def group_metrics(rr: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    out = {"mrr": float(np.mean(rr)) if rr.size else float("nan"), "n": int(rr.size)}
    for g in GROUP_NAMES:
        m = groups[g]
        out[f"mrr_{g}"] = float(np.mean(rr[m])) if m.any() else float("nan")
        out[f"n_{g}"] = int(m.sum())
    return out


@torch.inference_mode()
def evaluate(
    score_fn: ScoreFn,
    data,
    split: str,
    groups: dict[str, torch.Tensor],
    batch_events: int = 100,
    max_events: int | None = None,
    subsample_seed: int = 0,
    device: str | torch.device = "cuda",
    save_dir: str | Path | None = None,
    progress: bool = False,
    save_extra: dict[str, np.ndarray] | None = None,
) -> dict:
    """Evaluate on `split` ('val' | 'test').

    Returns dict with metrics (overall + per group, with group sizes), per-event
    reciprocal ranks `rr` aligned to `event_idx` (global event indices of the split
    events evaluated), the split's group labels `groups` (full split), and wall-clock
    seconds. If save_dir is given, writes rr_<split>.npy (aligned to the FULL split; NaN
    where not evaluated) and groups_<split>.npz (event_idx + boolean group labels for the
    full split, event times `t`, plus the arrays in save_extra, e.g. the early-stopping
    selection mask).
    """
    device = torch.device(device)
    split_idx = data.split_indices(split)  # (n_split,) global event indices, torch long
    n_split = split_idx.numel()
    neg, neg_mask = data.negatives(split)  # (n_split, K), (n_split, K) on CPU
    positions = subsample_positions(n_split, max_events, subsample_seed)

    rr_all = np.full(n_split, np.nan, dtype=np.float64)
    t0 = time.time()
    it = range(0, len(positions), batch_events)
    if progress:
        from tqdm import tqdm

        it = tqdm(it, desc=f"eval {split}", mininterval=10)
    for s in it:
        pos_b = torch.from_numpy(positions[s : s + batch_events])
        ev = split_idx[pos_b]
        src = data.src[ev].to(device)
        dst = data.dst[ev].to(device)
        t = data.t[ev].to(device)
        nb = neg[pos_b].to(device)
        nm = neg_mask[pos_b].to(device)
        # keep only as many negative columns as this batch needs
        kmax = int(nm.sum(1).max().item()) if nm.numel() else 0
        nb, nm = nb[:, :kmax], nm[:, :kmax]
        cand = torch.cat([dst.unsqueeze(1), nb], dim=1)
        scores = score_fn(src, cand, t).float()
        # a NaN positive would rank first (every comparison is False) and score rr = 1: fail loudly
        bad = ~torch.isfinite(scores[:, 0]) | (~torch.isfinite(scores[:, 1:]) & nm).any(1)
        if bool(bad.any()):
            raise FloatingPointError(
                f"non-finite scores for {int(bad.sum())} {split} events (first: global event {int(ev[bad.cpu()][0])}); "
                "NaN/inf would corrupt the reciprocal ranks"
            )
        rr = reciprocal_ranks(scores[:, 0], scores[:, 1:], nm)
        rr_all[pos_b.numpy()] = rr.cpu().numpy()
    if device.type == "cuda":
        torch.cuda.synchronize()
    secs = time.time() - t0

    ev_np = split_idx.numpy()
    g_split = {g: groups[g][split_idx].cpu().numpy().astype(bool) for g in GROUP_NAMES}
    rr_eval = rr_all[positions]
    g_eval = {g: v[positions] for g, v in g_split.items()}
    metrics = group_metrics(rr_eval, g_eval)
    metrics["seconds"] = secs
    metrics["full_split"] = bool(len(positions) == n_split)

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        np.save(save_dir / f"rr_{split}.npy", rr_all)
        np.savez(save_dir / f"groups_{split}.npz", event_idx=ev_np, t=data.t[split_idx].cpu().numpy(), **g_split, **(save_extra or {}))
    return {"metrics": metrics, "rr": rr_eval, "event_idx": ev_np[positions], "groups": g_split}
