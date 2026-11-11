"""JEPA predictor g_phi: context-encoder outputs of H_u(t) -> one prediction per horizon.

``transformer`` (default): project the per-token outputs d -> d_pred, append one learned
query token per horizon, run n_layers pre-norm Transformer layers with the key-padding
mask (queries always unmasked), read the query positions, LayerNorm, Linear back to d.
``mlp`` (ablation): MLP on [pooled z ; horizon embedding].
Both return (N, H, d).
"""
from __future__ import annotations

import torch
from torch import nn


class TransformerPredictor(nn.Module):
    def __init__(self, d: int, num_horizons: int, d_pred: int = 96, n_layers: int = 2, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.num_horizons = num_horizons
        self.in_proj = nn.Linear(d, d_pred)
        self.queries = nn.Parameter(torch.zeros(1, num_horizons, d_pred))
        nn.init.normal_(self.queries, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_pred,
            nhead=n_heads,
            dim_feedforward=4 * d_pred,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_pred)
        self.out_proj = nn.Linear(d_pred, d)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        N = tokens.shape[0]
        x = self.in_proj(tokens)
        q = self.queries.expand(N, -1, -1).to(x.dtype)
        x = torch.cat([x, q], dim=1)
        m = torch.cat([mask, torch.ones(N, self.num_horizons, dtype=torch.bool, device=mask.device)], dim=1)
        h = self.transformer(x, src_key_padding_mask=~m)
        h = h[:, -self.num_horizons :]
        return self.out_proj(self.out_norm(h))


class MLPPredictor(nn.Module):
    def __init__(self, d: int, num_horizons: int, d_pred: int = 96):
        super().__init__()
        self.num_horizons = num_horizons
        self.h_emb = nn.Embedding(num_horizons, d_pred)
        self.net = nn.Sequential(nn.Linear(d + d_pred, 2 * d_pred), nn.GELU(), nn.Linear(2 * d_pred, d))

    def forward(self, tokens: torch.Tensor | None, mask: torch.Tensor | None, z: torch.Tensor) -> torch.Tensor:
        N, H = z.shape[0], self.num_horizons
        he = self.h_emb.weight.unsqueeze(0).expand(N, -1, -1).to(z.dtype)
        x = torch.cat([z.unsqueeze(1).expand(-1, H, -1), he], dim=-1)
        return self.net(x)


def build_predictor(cfg_pred: dict, d: int, num_horizons: int) -> nn.Module:
    kind = cfg_pred.get("type", "transformer")
    d_pred = int(cfg_pred.get("d_pred", 96))
    if kind == "transformer":
        return TransformerPredictor(
            d,
            num_horizons,
            d_pred=d_pred,
            n_layers=int(cfg_pred.get("n_layers", 2)),
            n_heads=int(cfg_pred.get("n_heads", 4)),
            dropout=float(cfg_pred.get("dropout", 0.0)),
        )
    if kind == "mlp":
        return MLPPredictor(d, num_horizons, d_pred=d_pred)
    raise ValueError(f"unknown predictor.type {kind!r}")
