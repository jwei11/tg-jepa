import torch


def reciprocal_ranks(pos: torch.Tensor, neg: torch.Tensor, neg_mask: torch.Tensor | None = None) -> torch.Tensor:
    """pos: (B,), neg: (B, K), neg_mask: (B, K) bool (True = real negative).

    rank = 1 + #{neg > pos} + 0.5 * #{neg == pos}   (TGB Evaluator convention:
    mean of optimistic and pessimistic rank). Returns 1 / rank, shape (B,).
    """
    pos = pos.float().unsqueeze(1)
    neg = neg.float()
    gt = neg > pos
    eq = neg == pos
    if neg_mask is not None:
        gt = gt & neg_mask
        eq = eq & neg_mask
    rank = 1.0 + gt.sum(1).float() + 0.5 * eq.sum(1).float()
    return 1.0 / rank
