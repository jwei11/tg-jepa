"""Three-hop temporal path features for a (u, v) pair at time t (FOLLOWUPS.md section 5).

Walks u -> p -> w -> x through strictly-earlier histories (``HistoryIndex.query`` at the query time t, so the
event being predicted and every same-timestamp event are invisible, as for the encoder):

    hop 1: the K most recent events of u before t      -> intermediate nodes p (with multiplicity)
    hop 2: the K most recent events of each p before t -> nodes w, excluding w == u
    hop 3: the K most recent events of each w before t -> end nodes x

For a candidate v: c = number of walks with x == v; r = sum over those walks of 1 / (n_p * n_w), where n_p, n_w are
the numbers of valid history slots of p and w (at most K; resource-allocation weighting).
Features: [log1p(c), r, 1[c > 0]].

Work is per distinct (u, t) source, so the C candidates of one evaluation query (and, in training, the positive
and the negative of one event) share one walk enumeration. Only valid history slots are expanded at each hop, so a
source costs at most K**3 walks and usually far fewer; chunked over sources by ``src_chunk``.
"""
from __future__ import annotations

import torch

from ..data.history import HistoryIndex

N_PATH_FEATS = 3


def _walk_ends(hist: HistoryIndex, uq: torch.Tensor, tq: torch.Tensor, K: int):
    """Every valid walk of the sources (uq, tq): (source index, end node x, weight 1/(n_p n_w)), each (n_walks,).
    Only valid slots are expanded at each hop (padded slots and walks back through the source are dropped first)."""
    p, _, _, _, v1 = hist.query(uq, tq, K)  # (Q, K)
    q1, s1 = v1.nonzero(as_tuple=True)
    t1 = tq[q1]
    w, _, _, _, v2 = hist.query(p[q1, s1], t1, K)  # (n1, K)
    n_p = v2.sum(-1).clamp_min(1)  # valid slots in p's history (before excluding u)
    i2, s2 = (v2 & (w != uq[q1].unsqueeze(1))).nonzero(as_tuple=True)
    q2, np2 = q1[i2], n_p[i2]
    x, _, _, _, v3 = hist.query(w[i2, s2], t1[i2], K)  # (n2, K)
    n_w = v3.sum(-1).clamp_min(1)  # valid slots in w's history
    i3, s3 = v3.nonzero(as_tuple=True)
    return q2[i3], x[i3, s3], 1.0 / (np2[i3] * n_w[i3]).double()


@torch.no_grad()
def path_features(
    hist: HistoryIndex, u: torch.Tensor, v: torch.Tensor, t: torch.Tensor, K: int, src_chunk: int = 64
) -> torch.Tensor:
    """u, v, t: (P,). Returns (P, 3) float32 on u's device: [log1p(c), r, 1[c > 0]]."""
    dev = u.device
    P = u.numel()
    out = torch.zeros(P, N_PATH_FEATS, dtype=torch.float32, device=dev)
    if P == 0 or K <= 0 or hist.key.numel() == 0:
        return out
    u, v, t = u.long().to(hist.device), v.long().to(hist.device), t.long().to(hist.device)
    trel = (t - hist.t0).clamp(0, hist.T - 1)
    src_key, inv = torch.unique(u * hist.T + trel, return_inverse=True)  # distinct (u, t) sources
    uq, tq = src_key // hist.T, src_key % hist.T + hist.t0
    n_nodes = hist.num_nodes
    c = torch.zeros(P, dtype=torch.long, device=hist.device)
    r = torch.zeros(P, dtype=torch.float64, device=hist.device)
    for s in range(0, uq.numel(), src_chunk):
        e = min(s + src_chunk, uq.numel())
        q, x, wt = _walk_ends(hist, uq[s:e], tq[s:e], K)
        ids = q * n_nodes + x  # (source in chunk, end node) of every valid walk
        ids, order = torch.sort(ids)
        cw = torch.cat([torch.zeros(1, dtype=torch.float64, device=hist.device), torch.cumsum(wt[order], 0)])
        sel = (inv >= s) & (inv < e)
        target = (inv[sel] - s) * n_nodes + v[sel]
        lo = torch.searchsorted(ids, target, side="left")
        hi = torch.searchsorted(ids, target, side="right")
        c[sel] = hi - lo
        r[sel] = cw[hi] - cw[lo]
    out[:, 0] = torch.log1p(c.float()).to(dev)
    out[:, 1] = r.float().to(dev)
    out[:, 2] = (c > 0).float().to(dev)
    return out
