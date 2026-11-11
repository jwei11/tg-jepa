"""Representation-collapse diagnostics for a batch of embeddings Z (n, d)."""
from __future__ import annotations

import torch


@torch.no_grad()
def rankme(z: torch.Tensor, eps: float = 1e-7) -> float:
    """RankMe (Garrido et al. 2023): exp(entropy of the L1-normalised singular values). In [1, min(n, d)]."""
    s = torch.linalg.svdvals(z.double())
    p = s / s.sum() + eps
    return float(torch.exp(-(p * torch.log(p)).sum()))


@torch.no_grad()
def embedding_stats(z: torch.Tensor) -> dict:
    """rankme, mean per-dimension std, mean pairwise cosine similarity (off-diagonal)."""
    z = z.double()
    n = z.shape[0]
    zn = torch.nn.functional.normalize(z, dim=-1)
    s = zn.sum(0)
    mean_cos = float((s @ s - n) / (n * (n - 1))) if n > 1 else float("nan")
    return {"rankme": rankme(z), "std": float(z.std(dim=0).mean()), "mean_cos": mean_cos}
