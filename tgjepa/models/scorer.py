"""LinkScorer: 2-layer MLP on [z_u ; z_v] (DyGLib MergeLayer), optional pair features.

pair_feats (default OFF) appends three cheap, pair-dependent features computed from
the raw neighbor lists of the two L-length histories:
  log1p(#times v appears among u's history neighbors)
  log1p(#times u appears among v's history neighbors)
  log1p(#distinct nodes appearing in both histories)
It is a diagnostic for how much of the gap to DyGFormer comes from neighbor
co-occurrence, which a per-node encoder cannot see.

path_feats (default OFF; FOLLOWUPS.md section 5) appends the three three-hop path features of
``tgjepa.models.paths`` after the pair features. With both off the scorer is unchanged.
"""
from __future__ import annotations

import torch
from torch import nn

from .paths import N_PATH_FEATS


def pair_features(
    u: torch.Tensor,
    v: torch.Tensor,
    nbr_u: torch.Tensor,
    valid_u: torch.Tensor,
    nbr_v: torch.Tensor,
    valid_v: torch.Tensor,
) -> torch.Tensor:
    """u, v: (P,), nbr_*/valid_*: (P, L). Returns (P, 3) float32."""
    c_uv = ((nbr_u == v.unsqueeze(1)) & valid_u).sum(1)
    c_vu = ((nbr_v == u.unsqueeze(1)) & valid_v).sum(1)
    L = nbr_u.shape[1]
    # first occurrence of each valid neighbor of u inside u's history
    same_u = (nbr_u.unsqueeze(2) == nbr_u.unsqueeze(1)) & valid_u.unsqueeze(1)  # (P, i, j)
    earlier = torch.ones(L, L, dtype=torch.bool, device=nbr_u.device).tril(-1)  # j < i
    first_u = valid_u & ~(same_u & earlier).any(2)
    in_v = ((nbr_u.unsqueeze(2) == nbr_v.unsqueeze(1)) & valid_v.unsqueeze(1)).any(2)
    common = (first_u & in_v).sum(1)
    return torch.log1p(torch.stack([c_uv, c_vu, common], dim=1).float())


class LinkScorer(nn.Module):
    def __init__(self, d: int, hidden: int | None = None, pair_feats: bool = False, path_feats: bool = False):
        super().__init__()
        hidden = hidden or d
        self.pair_feats = pair_feats
        self.path_feats = path_feats
        in_dim = 2 * d + (3 if pair_feats else 0) + (N_PATH_FEATS if path_feats else 0)
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 1)

    def forward(
        self, z_u: torch.Tensor, z_v: torch.Tensor, pf: torch.Tensor | None = None, paf: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = [z_u, z_v]
        if self.pair_feats:
            assert pf is not None, "pair_feats=True requires pair features"
            x.append(pf.to(z_u.dtype))
        if self.path_feats:
            assert paf is not None, "path_feats=True requires path features"
            x.append(paf.to(z_u.dtype))
        return self.fc2(self.act(self.fc1(torch.cat(x, dim=-1)))).squeeze(-1)
