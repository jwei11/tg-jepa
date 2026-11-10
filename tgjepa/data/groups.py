"""Per-event group labels used to split MRR.

For event i = (u, v, t):
  repeated[i]    : the unordered pair {u, v} has an event at a strictly earlier time
                   anywhere in the stream (train/val/test alike)
  new[i]         : not repeated   (repeated / new partition the events)
  low_history[i] : u has fewer than `threshold` strictly-earlier events (either role)
"""
from __future__ import annotations

import torch

from .history import HistoryIndex


def pair_repeated(src: torch.Tensor, dst: torch.Tensor, t: torch.Tensor, num_nodes: int) -> torch.Tensor:
    src, dst, t = src.long().cpu(), dst.long().cpu(), t.long().cpu()
    lo = torch.minimum(src, dst)
    hi = torch.maximum(src, dst)
    pair = lo * num_nodes + hi
    uniq, inv = torch.unique(pair, return_inverse=True)
    first_t = torch.full((uniq.numel(),), torch.iinfo(torch.long).max, dtype=torch.long)
    first_t = first_t.scatter_reduce(0, inv, t, reduce="amin")
    return t > first_t[inv]


def compute_groups(
    src: torch.Tensor,
    dst: torch.Tensor,
    t: torch.Tensor,
    num_nodes: int,
    hist: HistoryIndex,
    low_history_threshold: int = 5,
) -> dict[str, torch.Tensor]:
    repeated = pair_repeated(src, dst, t, num_nodes)
    n_past = hist.num_past_events(src, t).cpu()
    return {
        "repeated": repeated,
        "new": ~repeated,
        "low_history": n_past < low_history_threshold,
        "src_num_past": n_past,
    }
