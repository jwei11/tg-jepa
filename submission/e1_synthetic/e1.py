"""E1: controlled synthetic test of the averaging hypothesis (see PREREG.md).

Usage: python e1.py [--quick] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch import nn

from tgjepa.models.ssl import cosine_loss, infonce_loss

N_NODES = 5000
D = 32
N_CTX = 1000
CTX_DIM = 64
HIDDEN = 256
M_HEADS = 8
TAU = 0.1
LR = 1e-3
BATCH = 512
STEPS = 1500
N_EVAL = 5000
N_NEG = 100
TIE_EPS = 1e-6
KS = [1, 2, 4, 8, 16, 32]
SEEDS = [0, 1, 2, 3, 4]
GEOMS = ["iid", "hub"]
ARMS = ["jepa", "cpc", "wta8"]


def make_world(geom: str, k: int, gen: torch.Generator):
    z = torch.randn(N_NODES, D, generator=gen)
    if geom == "iid":
        y = F.normalize(z, dim=-1)
    elif geom == "hub":
        g = F.normalize(torch.randn(D, generator=gen), dim=0)
        a = 2.0 * torch.rand(N_NODES, 1, generator=gen)
        y = F.normalize(z / math.sqrt(D) + a * g, dim=-1)
    else:
        raise ValueError(geom)
    # plausible sets: k distinct nodes per context
    sets = torch.stack([torch.randperm(N_NODES, generator=gen)[:k] for _ in range(N_CTX)])  # (C, k)
    return y, sets


def sample(sets: torch.Tensor, n: int, gen: torch.Generator):
    c = torch.randint(0, N_CTX, (n,), generator=gen)
    j = torch.randint(0, sets.shape[1], (n,), generator=gen)
    return c, sets[c, j]


class Predictor(nn.Module):
    def __init__(self, heads: int = 1):
        super().__init__()
        self.heads = heads
        self.emb = nn.Embedding(N_CTX, CTX_DIM)
        self.mlp = nn.Sequential(
            nn.Linear(CTX_DIM, HIDDEN), nn.GELU(),
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
            nn.Linear(HIDDEN, heads * D),
        )

    def forward(self, c):  # (B,) -> (B, heads, D)
        return self.mlp(self.emb(c)).view(-1, self.heads, D)


def wta_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """pred (B, M, D), target (B, D): mean over samples of 1 - max_m cos(pred_m, sg(target))."""
    cos = F.cosine_similarity(pred.float(), target.float().detach().unsqueeze(1), dim=-1)  # (B, M)
    return (1.0 - cos.max(dim=1).values).mean()


def arm_loss(arm: str, pred: torch.Tensor, y: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    if arm == "jepa":
        valid = torch.ones(pred.shape[0], 1, dtype=torch.bool)
        return cosine_loss(pred, y.unsqueeze(1), valid)
    if arm == "cpc":
        valid = torch.ones(pred.shape[0], 1, dtype=torch.bool)
        return infonce_loss(pred, y.unsqueeze(1), valid, ids.unsqueeze(1), temperature=TAU)
    if arm == "wta8":
        return wta_loss(pred, y)
    raise ValueError(arm)


def draw_negatives(sets, c, pos, filtered: bool, gen):
    """(n, N_NEG) negatives uniform without replacement from nodes not in S_c (filtered) or != pos."""
    n = c.shape[0]
    w = torch.ones(n, N_NODES)
    if filtered:
        w.scatter_(1, sets[c], 0.0)
    w.scatter_(1, pos.unsqueeze(1), 0.0)
    return torch.multinomial(w, N_NEG, replacement=False, generator=gen)


def mrr(scores_pos: torch.Tensor, scores_neg: torch.Tensor) -> float:
    """scores_pos (n,), scores_neg (n, N_NEG). rank = 1 + #greater + 0.5 * #equal."""
    diff = scores_neg - scores_pos.unsqueeze(1)
    gt = (diff > TIE_EPS).sum(1).float()
    eq = (diff.abs() <= TIE_EPS).sum(1).float()  # float32 noise tolerance for genuine ties
    return (1.0 / (1.0 + gt + 0.5 * eq)).mean().item()


def score(pred: torch.Tensor, y: torch.Tensor, cand: torch.Tensor) -> torch.Tensor:
    """pred (n, M, D); cand (n,) or (n, K) node ids -> max over heads of cosine, shape cand.shape.
    Always uses the same (n, K) code path so positives and negatives are computed identically."""
    p = F.normalize(pred, dim=-1)
    squeeze = cand.dim() == 1
    c2 = cand.unsqueeze(1) if squeeze else cand
    out = torch.einsum("nmd,nkd->nkm", p, y[c2]).max(-1).values
    return out[:, 0] if squeeze else out


def run_one(geom: str, k: int, seed: int, arms, steps: int):
    gen = torch.Generator().manual_seed(1000 * seed + 17 * k + (0 if geom == "iid" else 7))
    y, sets = make_world(geom, k, gen)
    # held-out evaluation set + negatives, fixed per (geom, k, seed) and shared by all arms
    egen = torch.Generator().manual_seed(10_000 + 1000 * seed + 17 * k + (0 if geom == "iid" else 7))
    ec, ey = sample(sets, N_EVAL, egen)
    neg_f = draw_negatives(sets, ec, ey, True, egen)
    neg_u = draw_negatives(sets, ec, ey, False, egen)
    out = {}
    # analytic oracle-mean predictor
    mu = y[sets].mean(1)  # (C, D), mean of unit targets
    mu_pred = mu[ec].unsqueeze(1)
    sp = score(mu_pred, y, ey)
    out["oracle_mean"] = {
        "mrr_filtered": mrr(sp, score(mu_pred, y, neg_f)),
        "mrr_unfiltered": mrr(sp, score(mu_pred, y, neg_u)),
        "cos_true": sp.mean().item(),
        "cos_neg": score(mu_pred, y, neg_f).mean().item(),
        "mu_norm": mu.norm(dim=-1).mean().item(),
    }
    for arm in arms:
        torch.manual_seed(seed)
        tgen = torch.Generator().manual_seed(20_000 + seed)
        model = Predictor(M_HEADS if arm == "wta8" else 1)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        for _ in range(steps):
            c, ids = sample(sets, BATCH, tgen)
            loss = arm_loss(arm, model(c), y[ids], ids)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(ec)
            sp = score(pred, y, ey)
            sn_f = score(pred, y, neg_f)
            sn_u = score(pred, y, neg_u)
            # cosine between (head-0 / single) prediction and oracle mean, for diagnosis
            cos_mu = F.cosine_similarity(pred[:, 0], mu[ec], dim=-1).mean().item()
        out[arm] = {
            "mrr_filtered": mrr(sp, sn_f),
            "mrr_unfiltered": mrr(sp, sn_u),
            "cos_true": sp.mean().item(),
            "cos_neg": sn_f.mean().item(),
            "cos_head0_to_mu": cos_mu,
            "final_train_loss": loss.item(),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--geom", choices=GEOMS, default=None, help="run one geometry only (for parallel jobs)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    geoms = [args.geom] if args.geom else GEOMS
    steps = 50 if args.quick else STEPS
    ks = [1, 8] if args.quick else KS
    seeds = [0] if args.quick else SEEDS
    runs = []
    t0 = time.time()
    for geom in geoms:
        for k in ks:
            for seed in seeds:
                r = run_one(geom, k, seed, ARMS, steps)
                runs.append({"geom": geom, "k": k, "seed": seed, **r})
                print(f"[{time.time()-t0:6.0f}s] {geom} k={k} seed={seed} "
                      + " ".join(f"{a}={r[a]['mrr_filtered']:.3f}" for a in ["oracle_mean"] + ARMS), flush=True)
    cfg = dict(N_NODES=N_NODES, D=D, N_CTX=N_CTX, CTX_DIM=CTX_DIM, HIDDEN=HIDDEN, M_HEADS=M_HEADS, TAU=TAU,
               LR=LR, BATCH=BATCH, STEPS=steps, N_EVAL=N_EVAL, N_NEG=N_NEG, KS=ks, SEEDS=seeds, GEOMS=geoms)
    with open(args.out, "w") as f:
        json.dump({"config": cfg, "runs": runs, "wall_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
