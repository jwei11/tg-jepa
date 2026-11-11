"""HistoryIndex: vectorised "last L events of node u strictly before time t" lookups.

Layout (CSR by node, sorted by (node, time, edge_idx)):

    key[i]      = node[i] * (T + 2) + (time[i] - t0)     int64, sorted ascending
    neighbor[i] = the other endpoint of the event
    time[i]     = event time
    edge_idx[i] = index of the event in the global event list
    role[i]     = 0 if the node was the source, 1 if it was the destination
    ptr[u]      = first CSR position of node u (ptr has num_nodes + 1 entries)

Every event (u, v, t) is stored twice: once in u's history (role 0) and once in
v's history (role 1). A self-loop (u == u) therefore appears twice in u's history.

For a query (u, t), ``pos = searchsorted(key, u*(T+2) + (t - t0), side='left')`` is
the first CSR slot of u with time >= t, so slots ``ptr[u] .. pos-1`` are exactly the
events of u with time strictly less than t. This strictness is the leakage guard:
the event being predicted and any event sharing its timestamp are never visible.

Future lookup (JEPA targets): ``future`` returns, for horizon j >= 1, CSR slot
``pos + j - 1`` -- the node's j-th event with time >= t, i.e. j=1 is the first event
NOT visible to ``query`` at the same (u, t) (for an anchor event: the event itself or
a same-timestamp sibling). Valid while < ptr[u+1] and, optionally, while the slot's
edge_idx < max_edge_idx (restricts targets to training-period events).
"""
from __future__ import annotations

import torch


class HistoryIndex:
    def __init__(
        self,
        src: torch.Tensor,
        dst: torch.Tensor,
        t: torch.Tensor,
        num_nodes: int,
        edge_feat: torch.Tensor | None = None,
    ):
        src = src.long().cpu()
        dst = dst.long().cpu()
        t = t.long().cpu()
        E = src.numel()
        assert dst.numel() == E and t.numel() == E
        self.num_nodes = int(num_nodes)
        self.num_events = E
        self.t0 = int(t.min()) if E > 0 else 0
        t_max_rel = (int(t.max()) - self.t0) if E > 0 else 0
        # +2: relative times live in [0, t_max_rel]; query times are clamped to
        # [0, t_max_rel + 1] so a query after the last event sees everything.
        self.T = t_max_rel + 2
        assert self.num_nodes * self.T < 2**62, (
            f"int64 overflow risk in composite key: num_nodes={self.num_nodes}, T={self.T}"
        )

        node = torch.cat([src, dst])
        nbr = torch.cat([dst, src])
        time = torch.cat([t, t])
        eidx = torch.cat([torch.arange(E), torch.arange(E)])
        role = torch.cat([torch.zeros(E, dtype=torch.long), torch.ones(E, dtype=torch.long)])

        key = node * self.T + (time - self.t0)
        # stable sort on key, ties broken by edge index (then role) for determinism
        order = torch.argsort(eidx * 2 + role, stable=True)
        order = order[torch.argsort(key[order], stable=True)]

        self.key = key[order].contiguous()
        self.neighbor = nbr[order].contiguous()
        self.time = time[order].contiguous()
        self.edge_idx = eidx[order].contiguous()
        self.role = role[order].to(torch.int8).contiguous()
        counts = torch.bincount(node, minlength=self.num_nodes)
        self.ptr = torch.zeros(self.num_nodes + 1, dtype=torch.long)
        self.ptr[1:] = torch.cumsum(counts, 0)
        self.edge_feat = edge_feat  # (E, d_e) or None; gathered by the encoder
        self.device = torch.device("cpu")

    # ------------------------------------------------------------------ utils
    def to(self, device) -> "HistoryIndex":
        device = torch.device(device)
        for name in ["key", "neighbor", "time", "edge_idx", "role", "ptr"]:
            setattr(self, name, getattr(self, name).to(device))
        if self.edge_feat is not None:
            self.edge_feat = self.edge_feat.to(device)
        self.device = device
        return self

    def __deepcopy__(self, memo):
        # The index is immutable shared data: an EMA/target copy of a module that
        # holds a reference must not duplicate it.
        return self

    @property
    def edge_dim(self) -> int:
        if self.edge_feat is None or self.edge_feat.dim() < 2:
            return 0
        return int(self.edge_feat.shape[1])

    def _search(self, nodes: torch.Tensor, times: torch.Tensor):
        nodes = nodes.long().to(self.device)
        trel = (times.long().to(self.device) - self.t0).clamp(0, self.T - 1)
        q = nodes * self.T + trel
        pos = torch.searchsorted(self.key, q, side="left")
        start = self.ptr[nodes]
        return nodes, pos, start

    # ---------------------------------------------------------------- queries
    def num_past_events(self, nodes: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """Number of events of each node (either role) with time strictly < query time."""
        _, pos, start = self._search(nodes, times)
        return pos - start

    def query(self, nodes: torch.Tensor, times: torch.Tensor, L: int):
        """L most recent strictly-earlier events per (node, time), most recent last.

        Returns (neighbor, delta_t, edge_idx, role, valid), each (N, L); padded
        slots are on the left, have valid=False and are filled with 0.
        delta_t = t_query - t_event (> 0 for valid slots).
        """
        times = times.long().to(self.device)
        nodes, pos, start = self._search(nodes, times)
        N = nodes.numel()
        if N == 0 or L == 0:
            z = torch.zeros(N, L, dtype=torch.long, device=self.device)
            return z, z.clone(), z.clone(), z.clone(), z.bool()
        offs = torch.arange(L, device=self.device) - L  # -L .. -1
        idx = pos.unsqueeze(1) + offs.unsqueeze(0)  # (N, L)
        valid = idx >= start.unsqueeze(1)
        idx_c = idx.clamp_min(0)
        if self.key.numel() > 0:
            idx_c = idx_c.clamp_max(self.key.numel() - 1)
            neighbor = torch.where(valid, self.neighbor[idx_c], 0)
            ev_t = self.time[idx_c]
            edge_idx = torch.where(valid, self.edge_idx[idx_c], 0)
            role = torch.where(valid, self.role[idx_c].long(), 0)
        else:
            neighbor = edge_idx = role = ev_t = torch.zeros_like(idx)
        delta_t = torch.where(valid, times.unsqueeze(1) - ev_t, 0)
        return neighbor, delta_t, edge_idx, role, valid

    def future(self, nodes: torch.Tensor, times: torch.Tensor, horizons, max_edge_idx: int | None = None):
        """j-th event of each node with time >= query time, for j in ``horizons`` (all >= 1).

        Returns (partner, time, valid), each (N, H). Slot = pos + j - 1 with ``pos`` the
        same search-left position ``query`` uses, so j=1 is never in ``query``'s history.
        Invalid when the slot runs past the node's segment or its edge_idx >= max_edge_idx.
        """
        h = torch.as_tensor(list(horizons), dtype=torch.long, device=self.device)
        assert h.numel() > 0 and bool((h >= 1).all()), "horizons must be >= 1"
        nodes, pos, _ = self._search(nodes, times)
        N, H = nodes.numel(), h.numel()
        if N == 0 or self.key.numel() == 0:
            z = torch.zeros(N, H, dtype=torch.long, device=self.device)
            return z, z.clone(), z.bool()
        end = self.ptr[nodes + 1]
        idx = pos.unsqueeze(1) + h.unsqueeze(0) - 1
        valid = idx < end.unsqueeze(1)
        idx_c = idx.clamp_max(self.key.numel() - 1)
        if max_edge_idx is not None:
            valid = valid & (self.edge_idx[idx_c] < int(max_edge_idx))
        partner = torch.where(valid, self.neighbor[idx_c], 0)
        ev_t = torch.where(valid, self.time[idx_c], 0)
        return partner, ev_t, valid
