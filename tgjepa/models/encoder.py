"""HistoryEncoder f_theta: encodes ONE node's recent history (no pair-dependent input).

Token per past event e = (other node w, edge feature x_e, dt = t_query - t_e, role r):
    Linear([ID(w) ; x_e ; cos(w_t * dt + b_t) ; RoleEmb(r)]) -> d
A learned [CLS] token is prepended (so empty histories are well defined), then a
pre-norm Transformer encoder with a key-padding mask. forward() returns both the
per-token outputs (N, 1+L, d) + validity mask (the JEPA predictor will consume
these) and the pooled z (N, d) = mean over valid positions (CLS included).

The module owns no data: the HistoryIndex is passed to forward(), so
copy.deepcopy(encoder) (e.g. for an EMA target encoder) copies only parameters.
"""
from __future__ import annotations

import torch
from torch import nn

from ..data.history import HistoryIndex
from .time_encoding import TimeEncoding


class HistoryEncoder(nn.Module):
    def __init__(
        self,
        num_nodes: int,
        edge_dim: int,
        d: int = 172,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        L: int = 32,
        d_time: int = 100,
        time_trainable: bool = False,
        id_dim: int = 172,
        role_dim: int = 8,
        use_self_id: bool = False,
    ):
        super().__init__()
        self.num_nodes = num_nodes
        self.edge_dim = edge_dim
        self.d = d
        self.L = L
        self.use_self_id = use_self_id
        self.node_emb = nn.Embedding(num_nodes, id_dim)
        self.role_emb = nn.Embedding(2, role_dim)
        self.time_enc = TimeEncoding(d_time, trainable=time_trainable)
        self.in_proj = nn.Linear(id_dim + edge_dim + d_time + role_dim, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.normal_(self.cls, std=0.02)
        if use_self_id:
            self.self_proj = nn.Linear(id_dim, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=num_heads,
            dim_feedforward=4 * d,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d)

    @staticmethod
    def config_kwargs(cfg_model: dict) -> dict:
        keys = ["d", "num_layers", "num_heads", "dropout", "L", "d_time", "time_trainable", "id_dim", "role_dim", "use_self_id"]
        return {k: cfg_model[k] for k in keys if k in cfg_model}

    def tokenize(self, hist: HistoryIndex, nodes: torch.Tensor, times: torch.Tensor, L: int | None = None):
        """Builds the (N, 1+L, d) input sequence and (N, 1+L) validity mask."""
        L = self.L if L is None else L
        nbr, dt, eidx, role, valid = hist.query(nodes, times, L)
        parts = [self.node_emb(nbr)]
        if self.edge_dim > 0:
            parts.append(hist.edge_feat[eidx].to(parts[0].dtype))
        parts.append(self.time_enc(dt))
        parts.append(self.role_emb(role))
        x = self.in_proj(torch.cat([p.float() for p in parts], dim=-1))
        x = x * valid.unsqueeze(-1).to(x.dtype)
        cls = self.cls.expand(x.shape[0], 1, -1).to(x.dtype)
        if self.use_self_id:
            cls = cls + self.self_proj(self.node_emb(nodes.to(nbr.device).long())).unsqueeze(1).to(x.dtype)
        x = torch.cat([cls, x], dim=1)
        mask = torch.cat([torch.ones_like(valid[:, :1]), valid], dim=1)
        return x, mask

    def forward(self, hist: HistoryIndex, nodes: torch.Tensor, times: torch.Tensor, L: int | None = None):
        """Returns dict(tokens=(N,1+L,d), mask=(N,1+L) bool [True=real], z=(N,d))."""
        x, mask = self.tokenize(hist, nodes, times, L)
        h = self.transformer(x, src_key_padding_mask=~mask)
        h = self.out_norm(h)
        m = mask.unsqueeze(-1).to(h.dtype)
        z = (h * m).sum(1) / m.sum(1)
        return {"tokens": h, "mask": mask, "z": z}
