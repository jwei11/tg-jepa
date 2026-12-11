"""E2: measure direct-ranking MRR after removing training-fitted shared directions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from tgjepa.data.datasets import edge_features_for, load_dataset, synthetic_data
from tgjepa.data.history import HistoryIndex
from tgjepa.eval.evaluate import subsample_positions
from tgjepa.eval.ranking import reciprocal_ranks
from tgjepa.models.encoder import HistoryEncoder
from tgjepa.models.predictor import build_predictor
from tgjepa.models.ssl import make_target_encoder
from tgjepa.train.pretrain import encode_targets, pretrain, train_period_cut
from tgjepa.utils import seed_everything


DATASETS = ("tgbl-wiki-v2", "tgbl-uci")
REGISTERED_SEEDS = tuple(range(5, 10))
ARMS = {
    "random": {"raw": "arm0", "mean": "random/mean", "pc1": "random/pc1", "pc3": "random/pc3"},
    "jepa": {"raw": "arm1", "mean": "arm2", "pc1": "arm3", "pc3": "arm4"},
}
EPS = 1e-8


def remove_directions(x, U):
    return x - (x @ U) @ U.T if U.shape[1] else x


def _project_and_normalize(x, U, original_norm):
    residual = remove_directions(x, U)
    norm = residual.norm(dim=-1)
    annihilated = norm < 1e-4 * original_norm
    residual = residual.masked_fill(annihilated.unsqueeze(-1), 0)
    return residual / norm.clamp_min(EPS).unsqueeze(-1), annihilated


def orthonormal_basis(Zhat, kind, k):
    if kind == "none":
        return Zhat.new_empty(Zhat.shape[1], 0)
    if kind == "mean":
        m = Zhat.mean(0)
        norm = m.norm()
        if not norm.isfinite() or norm == 0:
            raise ValueError("undefined mean direction")
        return (m / norm)[:, None]
    if kind != "pc" or not 0 <= k <= Zhat.shape[1]:
        raise ValueError(f"invalid basis kind={kind!r}, k={k}")
    # The CPU LAPACK SVD also avoids approximate tall-matrix CUDA drivers.
    z = Zhat.to(device="cpu", dtype=torch.float64)
    _, _, vh = torch.linalg.svd(z - z.mean(0), full_matrices=k > len(z))
    return vh[:k].T.contiguous().to(Zhat)


def fit_event_indices(n_train, n_fit=20000, seed=0):
    return np.sort(np.random.default_rng(seed).choice(n_train, size=min(n_fit, n_train), replace=False))


@torch.inference_mode()
def fit_embeddings(target_enc, hist, data, n_train, n_fit, seed, device, chunk):
    idx = torch.from_numpy(fit_event_indices(n_train, n_fit, seed))
    if idx.numel() == 0:
        raise ValueError("empty training fit sample")
    assert bool(((idx >= 0) & (idx < n_train)).all())
    assert data.t[idx].max() <= data.t[:n_train].max()
    zs = []
    for events in idx.split(chunk):
        z = target_enc(hist, data.dst[events].to(device), data.t[events].to(device))["z"]
        zs.append(F.normalize(z.float(), dim=-1))
    return torch.cat(zs)


def direction_stats(Zhat, U_mean, U_pc1):
    """Evaluate the supplied training axes using this sample's mean and centred variance."""
    z = Zhat.double()
    mean = z.mean(0)
    centered = z - mean
    variance = centered.square().sum()
    return {
        "n": len(z),
        "mean_direction_second_moment": (z @ U_mean.double()).square().mean().item(),
        "pc1_centered_variance_share": (
            ((centered @ U_pc1.double()).square().sum() / variance).item() if variance > 0 else None
        ),
        "mean_norm": mean.norm().item(),
    }


class CandidateMoments:
    """Additive moments of validation candidates along fixed training axes."""

    def __init__(self, mean_axis, pc1):
        self.mean_axis = mean_axis[:, 0].double()
        self.pc1 = pc1[:, 0].double()
        self.n = 0
        self.vector_sum = torch.zeros_like(self.mean_axis)
        self.norm_sq_sum = self.mean_sq_sum = self.pc_sum = self.pc_sq_sum = 0.

    def update(self, embeddings):
        z = F.normalize(embeddings, dim=-1).double()
        pc = z @ self.pc1
        self.n += len(z)
        self.vector_sum += z.sum(0)
        self.norm_sq_sum += z.square().sum()
        self.mean_sq_sum += (z @ self.mean_axis).square().sum()
        self.pc_sum += pc.sum()
        self.pc_sq_sum += pc.square().sum()

    def stats(self):
        centered = self.norm_sq_sum - self.vector_sum.square().sum() / self.n
        pc_centered = self.pc_sq_sum - self.pc_sum.square() / self.n
        return dict(n=self.n, mean_direction_second_moment=(self.mean_sq_sum / self.n).item(),
                    pc1_centered_variance_share=(pc_centered.clamp_min(0) / centered).item() if centered > 0 else None,
                    mean_norm=(self.vector_sum.norm() / self.n).item())


class ScoredQueries(NamedTuple):
    scores: dict
    diagnostics: dict
    true_zhat: torch.Tensor


@torch.inference_mode()
def score_queries(enc, predictor, target_enc, hist, src, cand, cand_mask, t, h_idx, bases, chunk,
                  candidate_moments=None):
    """Return arm scores, additive diagnostic totals, and unprojected unit validation targets.

    cand_mask includes the true column. Queries without negatives still have a rank
    and a true cosine, but supply neither a standardised margin nor a candidate pair.
    """
    out = enc(hist, src, t)
    prediction = predictor(out["tokens"], out["mask"], out["z"])[:, h_idx].float()
    times = t[:, None].expand_as(cand)
    z = encode_targets(target_enc, hist, cand, times, cand_mask, amp=False, chunk=chunk)
    if candidate_moments is not None:
        for embeddings in z[cand_mask].split(chunk):
            candidate_moments.update(embeddings)
    empty = (hist.num_past_events(cand[cand_mask], times[cand_mask]) == 0).sum().item()
    neg_mask = cand_mask[:, 1:]
    n_neg = neg_mask.sum(1)
    has_neg = n_neg > 0
    n_cand = n_neg + 1
    counts = dict(n=len(t), n_neg=n_neg.sum().item(), n_with_neg=has_neg.sum().item(),
                  n_candidates=n_cand.sum().item(), n_empty=empty)
    scores, diagnostics = {}, {}
    pred_norm, cand_norm = prediction.norm(dim=-1), z.norm(dim=-1)
    for name, U in bases.items():
        p, zero_pred = _project_and_normalize(prediction, U, pred_norm)
        c, zero_cand = _project_and_normalize(z, U, cand_norm)
        score = (p[:, None] * c).sum(-1)
        if not torch.isfinite(score).all():
            raise FloatingPointError(f"non-finite cosine scores for {name}")
        scores[name] = score
        # Reduce fp32 scores in double precision. A query with identical negatives
        # must have zero variance even when its fp32 sum would round.
        true, neg = score[:, 0].double(), score[:, 1:].double()
        neg_sum = (neg * neg_mask).sum(1)
        mean_neg = neg_sum / n_neg.clamp_min(1)
        var_neg = ((neg - mean_neg[:, None]).square() * neg_mask).sum(1) / n_neg.clamp_min(1)
        std_neg = var_neg.sqrt()
        use_margin = has_neg & (std_neg >= 1e-6)
        margin = (true - mean_neg)[use_margin] / std_neg[use_margin]
        # Subtract the actual diagonal for vectors that become zero under projection.
        c = c * cand_mask[:, :, None]
        off_diag = c.sum(1).square().sum(1) - c.square().sum((1, 2))
        pairs = (n_cand * n_neg).clamp_min(1)
        diagnostics[name] = dict(
            **counts, cos_true_sum=true.sum(dtype=torch.float64).item(),
            cos_neg_sum=neg_sum.sum(dtype=torch.float64).item(),
            n_margin=margin.numel(), n_margin_excluded=len(t) - margin.numel(),
            n_annihilated_pred=zero_pred.sum().item(), n_annihilated_cand=(zero_cand & cand_mask).sum().item(),
            standardized_margin_sum=margin.sum().item(),
            pairwise_cos_sum=(off_diag / pairs)[has_neg].sum(dtype=torch.float64).item(),
        )
    return ScoredQueries(scores, diagnostics, F.normalize(z[:, 0], dim=-1))


def _diagnostic_means(s):
    true = s["cos_true_sum"] / s["n"]
    neg = s["cos_neg_sum"] / s["n_neg"] if s["n_neg"] else None
    n = s["n_with_neg"]
    return {
        "cos_true": true, "cos_neg": neg, "cos_gap": true - neg if neg is not None else None,
        "standardized_margin": s["standardized_margin_sum"] / s["n_margin"] if s["n_margin"] else None,
        "n_margin": s["n_margin"], "n_margin_excluded": s["n_margin_excluded"],
        "n_annihilated_pred": s["n_annihilated_pred"], "n_annihilated_cand": s["n_annihilated_cand"],
        "pairwise_cos": s["pairwise_cos_sum"] / n if n else None,
        "empty_history_fraction": s["n_empty"] / s["n_candidates"],
        "n_neg": s["n_neg"], "n_with_neg": n, "n_candidates": s["n_candidates"],
    }


def _fallback_t(df, statistic):
    """Two-sided Student tail via t = sqrt(df) cot(theta), plus the .975 quantile."""
    nodes, weights = np.polynomial.legendre.leggauss(64)
    log_factor = math.lgamma((df + 1) / 2) - math.lgamma(df / 2) - math.log(math.pi) / 2

    def tail(t):
        half_angle = math.atan2(math.sqrt(df), abs(t)) / 2
        theta = half_angle * (nodes + 1)
        values = np.exp(log_factor + (df - 1) * np.log(np.sin(theta)))
        return min(1.0, float(2 * half_angle * (weights @ values)))

    critical = (12.706204736, 4.302652730, 3.182446305, 2.776445105, 2.570581836)
    if df <= len(critical):
        q = critical[df - 1]
    else:
        lo, hi = 0.0, critical[-1]
        for _ in range(48):
            mid = (lo + hi) / 2
            if tail(mid) > 0.05:
                lo = mid
            else:
                hi = mid
        q = (lo + hi) / 2
    return q, tail(statistic)


def paired_stats(diffs):
    x = np.asarray(diffs, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("non-finite paired difference")
    n = len(x)
    mean = float(x.mean()) if n else None
    result = dict(n=n, mean=mean, ci_half_width=None, ci95=None, p=None)
    if n < 2:
        return result
    if np.all(x == x[0]):
        half, p = 0.0, float(x[0] == 0)
    else:
        se = x.std(ddof=1) / math.sqrt(n)
        stat = abs(mean / se)
        try:
            from scipy.stats import t
        except ImportError:
            q, p = _fallback_t(n - 1, stat)
        else:
            q, p = t.ppf(0.975, n - 1), 2 * t.sf(stat, n - 1)
        half = float(q * se)
    result.update(ci_half_width=half, ci95=[mean - half, mean + half], p=float(p))
    return result


def holm(pvals):
    p = np.asarray(pvals, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


def _checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)  # our own run files (as tgjepa/train/supervised.py)


def load_models(ckpt_path, num_nodes, edge_dim, device, random_init_seed=None):
    ckpt = _checkpoint(ckpt_path)
    if ckpt.get("completed") is not True:
        raise ValueError(f"incomplete checkpoint: {ckpt_path}")
    cfg = ckpt["config"]
    horizons = [int(h) for h in cfg["pretrain"]["horizons"]]
    if random_init_seed is not None:
        seed_everything(random_init_seed)
    enc = HistoryEncoder(num_nodes, edge_dim, **HistoryEncoder.config_kwargs(cfg["model"])).to(device)
    predictor = build_predictor(cfg["predictor"], enc.d, len(horizons)).to(device)
    target = make_target_encoder(enc)
    if random_init_seed is None:
        enc.load_state_dict(ckpt["encoder"], strict=True)
        target.load_state_dict(ckpt["target_encoder"], strict=True)
        predictor.load_state_dict(ckpt["predictor"], strict=True)
    return enc.eval(), predictor.eval(), target.eval(), horizons.index(1)


@torch.inference_mode()
def _evaluate_model(args, models, hist, data, n_train, positions, model_name, prefix, archive):
    enc, predictor, target, h_idx = models
    z = fit_embeddings(target, hist, data, n_train, args.n_fit, 0, args.device, args.chunk)
    pc = orthonormal_basis(z, "pc", 3)
    bases = dict(raw=orthonormal_basis(z, "none", 0), mean=orthonormal_basis(z, "mean", 1),
                 pc1=pc[:, :1], pc3=pc)
    train_stats = direction_stats(z, bases["mean"], bases["pc1"])
    split_idx = data.split_indices("val")
    neg, mask = data.negatives("val")
    totals = {name: Counter() for name in bases}
    ranks = {name: [] for name in bases}
    true_zs = []
    candidate_moments = CandidateMoments(bases["mean"], bases["pc1"])
    for pos in positions.split(args.batch_events):
        ev = split_idx[pos]
        nm = mask[pos]
        k = int(nm.sum(1).max())
        cand = torch.cat((data.dst[ev, None], neg[pos, :k]), 1).to(args.device)
        cm = torch.cat((torch.ones(len(ev), 1, dtype=torch.bool), nm[:, :k]), 1).to(args.device)
        batch = score_queries(enc, predictor, target, hist, data.src[ev].to(args.device), cand, cm,
                              data.t[ev].to(args.device), h_idx, bases, args.chunk, candidate_moments)
        true_zs.append(batch.true_zhat)
        for name, scores in batch.scores.items():
            rr = reciprocal_ranks(scores[:, 0], scores[:, 1:], cm[:, 1:])
            ranks[name].append(rr.cpu().numpy())
            totals[name].update(batch.diagnostics[name])
    arms = {}
    for name, arm in ARMS[model_name].items():
        rr = np.concatenate(ranks[name])
        key = f"{prefix}/{arm}"
        archive[key] = rr
        arms[arm] = dict(model=model_name, basis=name, n=len(rr), mrr=float(rr.mean(dtype=np.float64)),
                         diagnostics=_diagnostic_means(totals[name]), rr_key=key)
    val_stats = direction_stats(torch.cat(true_zs), bases["mean"], bases["pc1"])
    return arms, {"train_fit": train_stats, "val_true_dst": val_stats, "val_candidates": candidate_moments.stats()}


def _tied_timestamp_mismatch(hist, data, events):
    partner, _, _ = hist.future(data.src[events], data.t[events], [1])
    count = (data.dst[events].to(partner.device) != partner[:, 0]).sum().item()
    return dict(count=count, n=len(events))


def _identity_error(cfg, dataset, seed):
    if cfg.get("dataset") != dataset:
        return f"checkpoint dataset mismatch: {cfg.get('dataset')!r}"
    try:
        checkpoint_seed = int(cfg["seed"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return f"invalid checkpoint seed: {cfg.get('seed')!r}"
    if checkpoint_seed != seed:
        return f"checkpoint seed mismatch: {checkpoint_seed}"
    pretrain_cfg = cfg.get("pretrain")
    if not isinstance(pretrain_cfg, dict) or pretrain_cfg.get("loss", "cosine") != "cosine":
        return "checkpoint requires cosine pretraining loss"


def _encoder_digest(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(repr((name, tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.digest()


def _run_dataset(args, root, dataset, synthetic, archive):
    seeds, exclusions = {}, {}
    encoder_seeds = {}
    mismatch = None
    data = None
    for seed in dict.fromkeys(args.seeds):
        path = root / dataset / "pretrain_jepa" / f"seed{seed}" / "ckpt.pt"
        if not path.is_file():
            exclusions[seed] = {"reason": "missing checkpoint"}
            warnings.warn(f"{path}: missing checkpoint")
            continue
        ckpt = _checkpoint(path)
        completed, epoch = ckpt.get("completed"), ckpt.get("epoch")
        if completed is not True:
            exclusions[seed] = dict(reason="incomplete checkpoint", completed=completed, epoch=epoch)
            warnings.warn(f"{path}: incomplete checkpoint excluded")
            continue
        cfg = ckpt.get("config") or {}
        reason = _identity_error(cfg, dataset, seed)
        if reason is None:
            digest = _encoder_digest(ckpt["encoder"])
            if digest in encoder_seeds:
                reason = f"duplicate encoder state from seed {encoder_seeds[digest]}"
        del ckpt
        if reason is not None:
            exclusions[seed] = dict(reason=reason)
            warnings.warn(f"{path}: {reason}")
            continue
        encoder_seeds[digest] = seed
        if data is None:
            data = synthetic if synthetic is not None else load_dataset(
                cfg["dataset"], root=args.data_root or cfg.get("data_root", "data"), load_negatives=True)
            n_train = train_period_cut(data)
            split_idx = data.split_indices("val")
            positions = torch.from_numpy(subsample_positions(len(split_idx), args.n_val, 0))
            if not len(positions):
                raise ValueError(f"{dataset}: empty validation sample")
            archive[f"{dataset}/event_idx"] = split_idx[positions].numpy()
            histories = {}
        if cfg["dataset"] != data.name:
            raise ValueError(f"{path}: dataset differs across seeds")
        features = edge_features_for(cfg, data)
        use_features = features is not None
        if use_features not in histories:
            histories[use_features] = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, features).to(args.device)
        hist = histories[use_features]
        if mismatch is None:
            mismatch = _tied_timestamp_mismatch(hist, data, split_idx[positions])
        arms, directions = {}, {}
        for model_name in ARMS:
            models = load_models(path, data.num_nodes, hist.edge_dim, args.device,
                                 random_init_seed=seed if model_name == "random" else None)
            results, directions[model_name] = _evaluate_model(
                args, models, hist, data, n_train, positions, model_name, f"{dataset}/seed{seed}", archive)
            arms.update(results)
        seeds[seed] = dict(epoch=epoch, arms=arms, direction_stats=directions)
    return dict(seeds=seeds, exclusions=exclusions, tied_timestamp_mismatch=mismatch)


def _summarize(datasets, synthetic, requested_seeds=REGISTERED_SEEDS):
    family_datasets = ("synthetic",) if synthetic else DATASETS
    primary_arms = ("arm2", "arm3")
    family = {(ds, arm): 1.0 for ds in family_datasets for arm in primary_arms}
    summary = {}
    for dataset, run in datasets.items():
        comparisons = {}
        complete = (len(requested_seeds) == 5
                    and set(requested_seeds) == set(REGISTERED_SEEDS) == run["seeds"].keys())
        for arm, baseline in [("arm2", "arm1"), ("arm3", "arm1"), ("arm4", "arm1"), ("arm1", "arm0")]:
            diffs = {s: r["arms"][arm]["mrr"] - r["arms"][baseline]["mrr"] for s, r in run["seeds"].items()}
            if complete and (dataset, arm) in family:
                stats = paired_stats(list(diffs.values()))
                family[dataset, arm] = stats["p"]
            else:
                stats = dict(n=len(diffs), mean=float(np.mean(list(diffs.values()))) if diffs else None)
            stats["per_seed_diffs"] = diffs
            comparisons[f"{arm}-{baseline}"] = stats
        summary[dataset] = dict(comparisons=comparisons)
        if dataset in family_datasets and not complete:
            summary[dataset]["verdict"] = "partial"
        if synthetic and dataset == "synthetic":
            summary[dataset]["label"] = "smoke"

    adjusted = dict(zip(family, holm(list(family.values()))))
    for dataset in family_datasets:
        entry = summary.get(dataset)
        if entry is None or entry.get("verdict") == "partial":
            continue
        primary = {arm: entry["comparisons"][f"{arm}-arm1"] for arm in primary_arms}
        for arm, stats in primary.items():
            stats["p_holm"] = adjusted[dataset, arm]
        significant = [arm for arm, s in primary.items() if s["p_holm"] < 0.05]
        entry["significant_drops"] = [arm for arm in significant if primary[arm]["mean"] < 0]
        if any(primary[arm]["mean"] > 0 for arm in significant):
            verdict = "support"
        elif all(s["mean"] is not None and s["mean"] <= 0 for s in primary.values()):
            verdict = "refute"
        elif all(s["ci95"] and s["ci95"][0] <= 0 <= s["ci95"][1] for s in primary.values()):
            verdict = "refute"
        else:
            verdict = "inconclusive"
        entry["verdict"] = verdict
    return summary


def _smoke_checkpoints(data, root, seeds):
    for seed in seeds:
        cfg = dict(dataset=data.name, setup_name="pretrain_jepa", seed=seed, device="cpu",
                   model=dict(d=16, id_dim=16, d_time=8, L=8, num_layers=1),
                   predictor=dict(d_pred=16, n_layers=1),
                   pretrain=dict(horizons=[1, 2], batch_size=64, epochs=1, amp=False, lr=0.001, probe_size=64))
        pretrain(cfg, data, run_dir=root / data.name / "pretrain_jepa" / f"seed{seed}", progress=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("runs_colab"))
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(REGISTERED_SEEDS))
    parser.add_argument("--n-val", type=int, default=5000)
    parser.add_argument("--n-fit", type=int, default=20000)
    parser.add_argument("--batch-events", type=int, default=100)
    parser.add_argument("--chunk", type=int, default=16384)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path("submission/e2_shared_direction/results.json"))
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args(argv)
    if min(args.n_fit, args.n_val, args.chunk, args.batch_events) < 1:
        parser.error("sample, batch, and chunk sizes must be positive")
    if args.out.suffix.lower() != ".json":
        parser.error("--out must be a .json path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    archive = {}
    if args.synthetic:
        torch.set_num_threads(1)
        data = synthetic_data(num_nodes=60, num_events=800, num_neg=20)
        smoke_root = args.out.parent / "smoke_runs"
        smoke_root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=smoke_root) as tmp:
            root = Path(tmp)
            _smoke_checkpoints(data, root, args.seeds)
            datasets = {data.name: _run_dataset(args, root, data.name, data, archive)}
    else:
        datasets = {ds: _run_dataset(args, args.runs_root, ds, None, archive) for ds in args.datasets}
    summary = _summarize(datasets, args.synthetic, args.seeds)
    params = dict(n_val=args.n_val, n_fit=args.n_fit, fit_seed=0, val_seed=0, seeds=args.seeds,
                  batch_events=args.batch_events, chunk=args.chunk, device=args.device)
    npz = args.out.with_suffix(".npz")
    report = dict(synthetic=args.synthetic, parameters=params, datasets=datasets, summary=summary,
                  reciprocal_ranks=npz.name)
    np.savez_compressed(npz, **archive)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("dataset        comparison     n   mean delta   95% half-width   p        Holm p")
    for ds, entry in summary.items():
        for comp, stats in entry["comparisons"].items():
            vals = [stats.get(k) for k in ("mean", "ci_half_width", "p", "p_holm")]
            cells = " ".join(f"{v:12.5g}" if v is not None else f"{'--':>12}" for v in vals)
            print(f"{ds:14} {comp:12} {stats['n']:3} {cells}")
        label = " (smoke)" if entry.get("label") == "smoke" else ""
        status = entry.get("verdict", "descriptive only")
        if "significant_drops" in entry:
            status += f"; significant drops: {entry['significant_drops']}"
        print(f"{ds}{label}: {status}")


if __name__ == "__main__":
    main()
