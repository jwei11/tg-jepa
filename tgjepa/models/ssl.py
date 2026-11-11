"""Self-supervised pieces: EMA target encoder, momentum schedule, losses, eval-locking."""
from __future__ import annotations

import copy
import math
import types

import torch
import torch.nn.functional as F
from torch import nn


def _always_eval(self, mode: bool = True):
    return nn.Module.train(self, False)


def lock_eval(module: nn.Module) -> nn.Module:
    """Keep `module` (and its children) in eval mode even when a parent calls .train()."""
    module.train = types.MethodType(_always_eval, module)
    module.eval()
    return module


def make_target_encoder(encoder: nn.Module) -> nn.Module:
    """Deep copy, no gradients, permanently in eval mode (no dropout)."""
    tgt = copy.deepcopy(encoder)
    for p in tgt.parameters():
        p.requires_grad_(False)
    return lock_eval(tgt)


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, m: float) -> None:
    """xi <- m * xi + (1 - m) * theta over all parameters (incl. the ID table); buffers copied."""
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(m).add_(po.detach(), alpha=1.0 - m)
    for bt, bo in zip(target.buffers(), online.buffers()):
        bt.copy_(bo)


def momentum_at(step: int, total_steps: int, m0: float) -> float:
    """Cosine schedule m0 -> 1.0 over total_steps."""
    frac = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return 1.0 - (1.0 - m0) * (math.cos(math.pi * frac) + 1.0) / 2.0


def cosine_loss(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Mean over valid (anchor, horizon) of 1 - cos(pred, sg(target)). pred/target (N, H, d)."""
    if not bool(valid.any()):
        return pred.sum() * 0.0
    p = pred[valid].float()
    y = target[valid].float().detach()
    return (1.0 - F.cosine_similarity(p, y, dim=-1)).mean()


def infonce_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    partner: torch.Tensor,
    temperature: float = 0.1,
    empty: torch.Tensor | None = None,
) -> torch.Tensor:
    """CPC-style InfoNCE over all valid (anchor, horizon) cells of the batch.

    Positive = own target; negatives = every other valid target, except false negatives
    (masked out): those whose partner node id equals the positive's partner, and, given
    ``empty`` ((N, H) bool: the target's partner has no events before the target time),
    pairs where both targets are empty-history (identical CLS-only embeddings).
    """
    if not bool(valid.any()):
        return pred.sum() * 0.0
    p = F.normalize(pred[valid].float(), dim=-1)
    y = F.normalize(target[valid].float().detach(), dim=-1)
    ids = partner[valid]
    logits = p @ y.t() / temperature
    same = ids.unsqueeze(0) == ids.unsqueeze(1)
    if empty is not None:
        e = empty[valid].to(same.device)
        same = same | (e.unsqueeze(0) & e.unsqueeze(1))
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    labels = torch.arange(logits.shape[0], device=logits.device)
    return F.cross_entropy(logits, labels)


def variance_penalty(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """VICReg-style hinge: mean_k relu(1 - std_k(z)) over the batch."""
    std = torch.sqrt(z.float().var(dim=0) + eps)
    return F.relu(1.0 - std).mean()
