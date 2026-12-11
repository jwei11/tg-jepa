"""Encoder + scorer glue: training-time pair scoring and the eval-time score_fn."""
from __future__ import annotations

import torch
from torch import nn

from ..data.history import HistoryIndex
from .encoder import HistoryEncoder
from .paths import path_features
from .scorer import LinkScorer, pair_features


class LinkPredModel(nn.Module):
    def __init__(self, encoder: HistoryEncoder, scorer: LinkScorer, path_L: int | None = None):
        super().__init__()
        self.encoder = encoder
        self.scorer = scorer
        self.path_L = path_L  # walk history length of the path features; None = encoder.L

    @classmethod
    def from_config(cls, cfg: dict, num_nodes: int, edge_dim: int) -> "LinkPredModel":
        enc = HistoryEncoder(num_nodes=num_nodes, edge_dim=edge_dim, **HistoryEncoder.config_kwargs(cfg["model"]))
        sc = LinkScorer(
            d=cfg["model"]["d"],
            hidden=cfg["scorer"].get("hidden"),
            pair_feats=bool(cfg["scorer"].get("pair_feats", False)),
            path_feats=bool(cfg["scorer"].get("path_feats", False)),
        )
        return cls(enc, sc, path_L=cfg["scorer"].get("path_L"))

    # ----------------------------------------------------------- helpers
    def _pf(self, hist: HistoryIndex, u, v, t):
        L = self.encoder.L
        nu, _, _, _, vu = hist.query(u, t, L)
        nv, _, _, _, vv = hist.query(v, t, L)
        return pair_features(u, v, nu, vu, nv, vv)

    def _paths(self, hist: HistoryIndex, u, v, t):
        return path_features(hist, u, v, t, self.encoder.L if self.path_L is None else int(self.path_L))

    def extra_feats(self, hist: HistoryIndex, u, v, t):
        """(pair features or None, path features or None) for the scorer, as configured."""
        pf = self._pf(hist, u, v, t) if self.scorer.pair_feats else None
        paf = self._paths(hist, u, v, t) if self.scorer.path_feats else None
        return pf, paf

    def score_pairs(self, hist: HistoryIndex, src, dst, t, amp: bool = True) -> torch.Tensor:
        """Training-time: logits for a batch of (src, dst, t) triples, (B,)."""
        out = self.encode(hist, torch.cat([src, dst]), torch.cat([t, t]), amp=amp)
        z = out["z"].float()
        z_s, z_d = z.chunk(2)
        return self.scorer(z_s, z_d, *self.extra_feats(hist, src, dst, t))

    def encode(self, hist, nodes, times, amp: bool = True):
        with torch.autocast(device_type=nodes.device.type, dtype=torch.float16, enabled=amp and nodes.is_cuda):
            return self.encoder(hist, nodes, times)

    @torch.inference_mode()
    def embed_unique(self, hist, nodes, times, chunk: int, amp: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Dedupe (node, time) pairs and encode once each. Returns (z_unique fp32, inverse)."""
        key = nodes.long() * hist.T + (times.long() - hist.t0).clamp(0, hist.T - 1)
        uniq, inv = torch.unique(key, return_inverse=True)
        un = uniq // hist.T
        ut = uniq % hist.T + hist.t0
        zs = []
        for s in range(0, uniq.numel(), chunk):
            zs.append(self.encode(hist, un[s : s + chunk], ut[s : s + chunk], amp=amp)["z"].float())
        z = torch.cat(zs) if zs else torch.zeros(0, self.encoder.d, device=nodes.device)
        return z, inv

    def make_score_fn(self, hist: HistoryIndex, chunk: int = 8192, pair_chunk: int = 32768, amp: bool = True):
        """score_fn(src (B,), cand (B, C), t (B,)) -> (B, C) for eval.evaluate."""

        @torch.inference_mode()
        def score_fn(src, cand, t):
            B, C = cand.shape
            nodes = torch.cat([src, cand.reshape(-1)])
            times = torch.cat([t, t.repeat_interleave(C)])
            z, inv = self.embed_unique(hist, nodes, times, chunk, amp)
            z_s = z[inv[:B]].unsqueeze(1).expand(B, C, -1).reshape(B * C, -1)
            z_c = z[inv[B:]]
            u = src.repeat_interleave(C)
            v = cand.reshape(-1)
            tt = times[B:]
            out = torch.empty(B * C, device=src.device)
            for s in range(0, B * C, pair_chunk):
                sl = slice(s, s + pair_chunk)
                out[sl] = self.scorer(z_s[sl], z_c[sl], *self.extra_feats(hist, u[sl], v[sl], tt[sl])).float()
            return out.view(B, C)

        return score_fn
