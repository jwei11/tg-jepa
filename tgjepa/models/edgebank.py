"""EdgeBank (Poursafaei et al. 2022), strict-time streaming version.

score(u, v, t) = 1 if the directed pair (u, v) occurred at a time strictly < t
(and, for the time-window variant, its most recent such occurrence is within the
trailing window), else 0. Directed pairs mirror TGB's EdgeBankPredictor, whose
memory is keyed by (src, dst).

Window definition (mirrors TGB's modules/edgebank_predictor.py EdgeBankPredictor,
memory_mode='fixed_time_window', which is in the TGB GitHub repo, not in py-tgb):
    duration = time_window_ratio * (max_t - min_t of the training events)
(TGB: prev_t = min + span * (1 - ratio), duration = max - prev_t), ratio = 0.15,
and a pair counts iff its last-seen time >= cur_t - duration, where cur_t is the
latest timestamp in memory. With strict-time semantics memory holds every event
with time < t, so here cur_t = the latest event time strictly before the query
time t. (TGB updates memory once per batch of 200, so its cur_t is the max time of
the previous batch.)

Lookup is fully vectorised: pairs are mapped to dense ranks among observed pairs and
a composite key rank * (T + 2) + time is binary-searched, so it runs on GPU for the
~24M (event, candidate) pairs of a wiki evaluation pass.
"""
from __future__ import annotations

import torch


class EdgeBank:
    def __init__(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        t: torch.Tensor,
        num_nodes: int,
        mode: str = "unlimited",
        window: float | None = None,
    ):
        assert mode in ("unlimited", "tw")
        if mode == "tw":
            assert window is not None and window >= 0
        self.mode = mode
        self.window = window
        self.N = int(num_nodes)
        src, dst, t = src.long().cpu(), dst.long().cpu(), t.long().cpu()
        self.t0 = int(t.min())
        self.T = int(t.max()) - self.t0 + 2
        pair = src * self.N + dst
        self.pairs, rank = torch.unique(pair, return_inverse=True)  # sorted unique pairs
        assert (self.pairs.numel() + 1) * self.T < 2**62, "int64 overflow in EdgeBank key"
        key = rank * self.T + (t - self.t0)
        self.all_t = torch.sort(t).values
        self.key, order = torch.sort(key)
        self.time = t[order]
        self.rank = rank[order]
        self.device = torch.device("cpu")

    @staticmethod
    def tgb_window(train_t: torch.Tensor, time_window_ratio: float = 0.15) -> float:
        lo, hi = float(train_t.min()), float(train_t.max())
        prev_t = lo + (hi - lo) * (1 - time_window_ratio)
        return hi - prev_t

    def to(self, device) -> "EdgeBank":
        self.device = torch.device(device)
        for n in ["pairs", "key", "time", "rank", "all_t"]:
            setattr(self, n, getattr(self, n).to(self.device))
        return self

    def last_seen(self, u: torch.Tensor, v: torch.Tensor, t: torch.Tensor):
        """Most recent time (u, v) occurred strictly before t; returns (seen, time)."""
        shape = u.shape
        u, v, t = u.reshape(-1).long(), v.reshape(-1).long(), t.reshape(-1).long()
        pair = u * self.N + v
        r = torch.searchsorted(self.pairs, pair).clamp_max(max(self.pairs.numel() - 1, 0))
        exists = self.pairs[r] == pair
        trel = (t - self.t0).clamp(0, self.T - 1)
        pos = torch.searchsorted(self.key, r * self.T + trel, side="left") - 1
        pos_c = pos.clamp_min(0)
        seen = exists & (pos >= 0) & (self.rank[pos_c] == r)
        last = torch.where(seen, self.time[pos_c], torch.full_like(t, -1))
        return seen.reshape(shape), last.reshape(shape)

    def score(self, src: torch.Tensor, cand: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """src (B,), cand (B, C), t (B,) -> (B, C) float scores in {0, 1}."""
        B, C = cand.shape
        u = src.unsqueeze(1).expand(B, C)
        tt = t.unsqueeze(1).expand(B, C)
        seen, last = self.last_seen(u, cand, tt)
        if self.mode == "tw":
            # cur_t = latest event time strictly before t (the newest time "in memory")
            p = torch.searchsorted(self.all_t, t.long(), side="left") - 1
            cur_t = torch.where(p >= 0, self.all_t[p.clamp_min(0)], t.long()).unsqueeze(1)
            seen = seen & (last.double() >= cur_t.double() - self.window)
        return seen.float()
