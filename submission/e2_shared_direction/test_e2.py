from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from submission.e2_shared_direction import e2
from tgjepa.data.datasets import synthetic_data
from tgjepa.data.history import HistoryIndex


def test_remove_directions():
    gen = torch.Generator().manual_seed(7)
    q, _ = torch.linalg.qr(torch.randn(6, 6, generator=gen, dtype=torch.float64))
    U = q[:, :2]
    x = torch.randn(4, 3, 6, generator=gen, dtype=torch.float64)
    y = e2.remove_directions(x, U)
    torch.testing.assert_close(y @ U, torch.zeros_like(y @ U))
    torch.testing.assert_close(e2.remove_directions(y, U), y)
    torch.testing.assert_close(e2.remove_directions(q[:, 2:].T, U), q[:, 2:].T)
    assert torch.equal(e2.remove_directions(x, q[:, :0]), x)


def test_training_axes_and_validation_direction_stats():
    z = torch.tensor([[8., 4., 0.], [8., -4., 0.], [8., 0., 1.], [8., 0., -1.]])
    z = F.normalize(z, dim=1)
    mean = e2.orthonormal_basis(z, "mean", 1)
    pc = e2.orthonormal_basis(z, "pc", 2)
    torch.testing.assert_close(mean[:, 0], torch.eye(3)[0])
    torch.testing.assert_close(pc[:, 0].abs(), torch.eye(3)[1])
    torch.testing.assert_close(pc.T @ pc, torch.eye(2))
    assert e2.orthonormal_basis(z, "none", 0).shape == (3, 0)
    val = torch.tensor([[1., 0., 0.], [0., 0., 1.]])
    stats = e2.direction_stats(val, mean, pc[:, :1])
    assert stats["mean_direction_second_moment"] == pytest.approx(.5)
    assert stats["pc1_centered_variance_share"] == pytest.approx(0.)
    assert stats["mean_norm"] == pytest.approx(2 ** -.5)


@pytest.mark.parametrize("n_fit", [0, 9, 20, 90])
def test_fit_event_indices(n_fit):
    idx = e2.fit_event_indices(20, n_fit, 9)
    np.testing.assert_array_equal(idx, e2.fit_event_indices(20, n_fit, 9))
    expected = np.sort(np.random.default_rng(9).choice(20, min(n_fit, 20), replace=False))
    np.testing.assert_array_equal(idx, expected)
    assert np.all((idx >= 0) & (idx < 20))


class HistorySpy:
    def __init__(self):
        self.calls = []

    def __call__(self, hist, nodes, times):
        self.calls.append((nodes.clone(), times.clone()))
        nbr, delta, _, _, _ = hist.query(nodes, times, 4)
        z = torch.stack((nodes + 1, times + 1, nbr.sum(1), delta.sum(1)), dim=1)
        return {"z": z.float()}


def test_fit_embeddings_only_queries_training_destinations():
    data = synthetic_data(num_nodes=15, num_events=180, t_max=25)
    n_train = e2.train_period_cut(data)
    dst = data.dst.clone()
    dst[n_train:] = dst[n_train:].roll(1)
    idx = e2.fit_event_indices(n_train, 37, 0)
    fits = []
    for stream in (data, replace(data, dst=dst)):
        spy = HistorySpy()
        hist = HistoryIndex(stream.src, stream.dst, stream.t, stream.num_nodes)
        z = e2.fit_embeddings(spy, hist, stream, n_train, 37, 0, "cpu", 6)
        nodes, times = (torch.cat(parts) for parts in zip(*spy.calls))
        assert torch.equal(nodes, data.dst[idx])
        assert torch.equal(times, data.t[idx])
        assert times.max() <= data.t[:n_train].max()
        torch.testing.assert_close(z.norm(dim=1), torch.ones(len(idx)))
        fits.append((z, e2.orthonormal_basis(z, "mean", 1), e2.orthonormal_basis(z, "pc", 3)))
    for before, after in zip(*fits):
        torch.testing.assert_close(before, after)


class EmbeddingLookup:
    def __init__(self, vectors):
        self.vectors = torch.tensor(vectors, dtype=torch.float32)
        self.d = self.vectors.shape[1]
        self.calls = []

    def __call__(self, hist, nodes, times):
        self.calls.extend(zip(nodes.tolist(), times.tolist()))
        z = self.vectors[nodes]
        return dict(tokens=z[:, None], mask=torch.ones_like(z[:, :1], dtype=torch.bool), z=z)


def predict(tokens, mask, z):
    return torch.stack((-z, z), dim=1)


def test_streamed_val_candidates_change_only_with_negatives(monkeypatch):
    data = synthetic_data(num_nodes=4, num_events=50, num_neg=4)
    enc = EmbeddingLookup([[1, 0, 0], [0, 2, 0], [-1, 0, 1], [0, 0, 3]])
    hist = HistoryIndex(data.src, data.dst, data.t, data.num_nodes)
    n_train = e2.train_period_cut(data)
    val = data.split_indices("val")
    _, mask = data.negatives("val")
    args = SimpleNamespace(device="cpu", n_fit=n_train, batch_events=2, chunk=3)
    axes = []
    fit_basis = e2.orthonormal_basis

    def record_basis(z, kind, k):
        axis = fit_basis(z, kind, k)
        axes.append(axis.clone())
        return axis

    monkeypatch.setattr(e2, "orthonormal_basis", record_basis)
    reports = []
    for negative in (0, 3):
        neg = torch.full(mask.shape, negative).masked_fill(~mask, 99)
        data.set_negatives("val", neg, mask)
        _, report = e2._evaluate_model(args, (enc, predict, enc, 1), hist, data, n_train,
                                       torch.arange(len(val)), "jepa", "test", {})
        z = F.normalize(enc.vectors[torch.cat((data.dst[val], neg[mask]))], dim=-1)
        pc, _, mean = axes[-3:]
        assert report["val_candidates"] == pytest.approx(e2.direction_stats(z, mean, pc[:, :1]))
        reports.append(report)
    for before, after in zip(axes[:3], axes[3:]):
        torch.testing.assert_close(before, after)
    assert reports[0]["val_true_dst"] == reports[1]["val_true_dst"]
    assert reports[0]["val_candidates"]["mean_direction_second_moment"] != pytest.approx(
        reports[1]["val_candidates"]["mean_direction_second_moment"])


def test_two_events_at_one_timestamp():
    data = SimpleNamespace(src=torch.tensor([0, 0]), dst=torch.tensor([1, 2]), t=torch.tensor([7, 7]))
    hist = HistoryIndex(data.src, data.dst, data.t, 3)
    assert e2._tied_timestamp_mismatch(hist, data, torch.tensor([0, 1])) == {"count": 1, "n": 2}
    assert e2._tied_timestamp_mismatch(hist, data, torch.tensor([1])) == {"count": 1, "n": 1}


@pytest.mark.parametrize("scale", [1., 1e-3, 1e3])
def test_annihilation_precedes_cosine_at_every_scale(scale):
    enc = EmbeddingLookup([[scale, 2 * scale, 3 * scale], [1., 0., 0.]])
    hist = HistoryIndex(torch.tensor([0]), torch.tensor([1]), torch.tensor([0]), 2)
    axis = F.normalize(torch.tensor([1., 2., 3.]), dim=0)[:, None]
    cand = torch.tensor([[0, 1, 99], [1, 0, 0]])
    batch = e2.score_queries(enc, predict, enc, hist, torch.tensor([0, 1]), cand, cand != 99,
                             torch.tensor([0, 0]), 1, {"projected": axis}, 3)
    scores = batch.scores["projected"]
    assert torch.count_nonzero(scores[0]) == torch.count_nonzero(scores[1, 1:]) == 0
    assert scores[1, 0] == pytest.approx(1.)
    diag = e2._diagnostic_means(batch.diagnostics["projected"])
    assert diag["n_annihilated_pred"] == 1 and diag["n_annihilated_cand"] == 3


def test_zero_variance_and_no_negatives_excluded_from_margin():
    enc = EmbeddingLookup([[1., 0.], [0., 1.], [1e-7, 1.]])
    hist = HistoryIndex(torch.tensor([0]), torch.tensor([1]), torch.tensor([0]), 3)
    cand = torch.tensor([[0, 1, 1], [0, 99, 99], [0, 1, 2]])
    batch = e2.score_queries(enc, predict, enc, hist, torch.zeros(3, dtype=torch.long), cand, cand != 99,
                             torch.zeros(3, dtype=torch.long), 1, {"raw": torch.empty(2, 0)}, 3)
    diag = e2._diagnostic_means(batch.diagnostics["raw"])
    assert diag["standardized_margin"] is None
    assert diag["n_margin"] == 0 and diag["n_margin_excluded"] == 3
    assert diag["n_with_neg"] == 2


def test_scores_dedup_mask_ties_and_diagnostics():
    enc = EmbeddingLookup([[1, 1, 0], [0, 0, 1]])
    target = EmbeddingLookup([[1, 1, 0], [0, 2, 0], [1, 0, 0], [0, 0, 1]])
    hist = HistoryIndex(torch.tensor([0, 1]), torch.tensor([2, 0]), torch.tensor([1, 25]), 4)
    cand = torch.tensor([[0, 1, 2, 3], [1, 3, 1, 99], [0, 99, 99, 99]])
    mask = cand != 99
    bases = dict(raw=torch.empty(3, 0), projected=torch.eye(3)[:, :1])
    result = e2.score_queries(enc, predict, target, hist, torch.tensor([0, 1, 0]), cand, mask,
                              torch.tensor([10, 10, 20]), 1, bases, 2)
    assert sorted(target.calls) == [(0, 10), (0, 20), (1, 10), (2, 10), (3, 10)]
    torch.testing.assert_close(result.true_zhat, F.normalize(target.vectors[[0, 1, 0]], dim=1))
    raw = torch.tensor([[1., 2**-.5, 2**-.5, 0.], [0., 1., 0., 0.], [1., 0., 0., 0.]])
    projected = torch.tensor([[1., 1., 0., 0.], [0., 1., 0., 0.], [1., 0., 0., 0.]])
    torch.testing.assert_close(result.scores["raw"], raw)
    scores = result.scores["projected"]
    torch.testing.assert_close(scores, projected)
    rr = e2.reciprocal_ranks(scores[:, 0], scores[:, 1:], mask[:, 1:])
    torch.testing.assert_close(rr, torch.tensor([1/1.5, 1/2.5, 1.]))
    diag = e2._diagnostic_means(result.diagnostics["projected"])
    assert diag["cos_true"] == pytest.approx(2/3)
    assert diag["cos_neg"] == pytest.approx(2/5)
    assert diag["cos_gap"] == pytest.approx(2/3 - 2/5)
    assert diag["standardized_margin"] == pytest.approx((2**.5 - 1)/2)
    assert diag["n_margin"] == 2 and diag["n_margin_excluded"] == 1
    assert diag["pairwise_cos"] == pytest.approx((1/6 + 1/3)/2)
    assert diag["empty_history_fraction"] == pytest.approx(5/8)
    enc.vectors[0, 1] = torch.nan
    with pytest.raises(FloatingPointError, match="non-finite"):
        e2.score_queries(enc, predict, target, hist, torch.tensor([0]), cand[:1], mask[:1],
                         torch.tensor([10]), 1, bases, 2)


def test_holm_and_paired_t():
    assert e2.holm([.03, .01, .04, .002]) == pytest.approx([.06, .03, .06, .008])
    s = e2.paired_stats([1, 2, 3, 4, 5])
    assert s["mean"] == 3
    half = 2.776445105 / 2**.5
    assert s["ci_half_width"] == pytest.approx(half)
    assert s["ci95"] == pytest.approx([3 - half, 3 + half])
    assert s["p"] == pytest.approx(.01323559956)
    q, p = e2._fallback_t(4, 3 * 2**.5)
    assert q == pytest.approx(2.776445105)
    assert p == pytest.approx(s["p"])
    assert e2.paired_stats([0.] * 5)["p"] == 1
    assert e2.paired_stats([.01] * 5)["p"] == 0
    assert e2.paired_stats([1.])["ci95"] is None


def test_summary_primary_family_and_verdicts():
    datasets = {}
    for ds, sign in zip(e2.DATASETS, [1, -1]):
        seeds = {}
        for seed in range(5, 10):
            mrr = [0.2, 0.4, 0.4 + sign * seed / 100, 0.4, 0.6]
            seeds[seed] = {"arms": {f"arm{i}": {"mrr": m} for i, m in enumerate(mrr)}}
        datasets[ds] = {"seeds": seeds, "exclusions": {4: {"reason": "missing checkpoint"}}}
    summary = e2._summarize(datasets, False)
    support, refute = (summary[name] for name in e2.DATASETS)
    assert support["verdict"] == "support"
    assert refute["verdict"] == "refute"
    assert refute["significant_drops"] == ["arm2"]
    primary = support["comparisons"]["arm2-arm1"]
    assert primary["n"] == 5
    assert primary["p_holm"] == pytest.approx(4 * primary["p"])
    descriptive = {"per_seed_diffs", "n", "mean"}
    for comparison in ("arm4-arm1", "arm1-arm0"):
        assert set(support["comparisons"][comparison]) == descriptive

    wiki, uci = e2.DATASETS
    datasets["extra"] = datasets[wiki]
    del datasets[uci]["seeds"][5]
    partial = e2._summarize(datasets, False)
    assert partial[uci]["verdict"] == "partial"
    assert set(partial[uci]["comparisons"]["arm3-arm1"]) == descriptive
    assert "verdict" not in partial["extra"]
    assert all(set(s) == descriptive for s in partial["extra"]["comparisons"].values())
    for runs in (datasets, {wiki: datasets[wiki]}):
        stats = e2._summarize(runs, False)[wiki]["comparisons"]["arm2-arm1"]
        assert stats["p_holm"] == pytest.approx(4 * stats["p"])

    assert e2._summarize(datasets, False, [5, 6, 7, 8])[wiki]["verdict"] == "partial"
    smoke = e2._summarize({"synthetic": datasets[wiki]}, True)["synthetic"]
    assert smoke["label"] == "smoke"
    stats = smoke["comparisons"]["arm2-arm1"]
    assert stats["p_holm"] == pytest.approx(2 * stats["p"])


def test_models_restore_ema_and_match_seeded_initialization(monkeypatch):
    cfg = dict(model=dict(d=8, id_dim=4, d_time=4, num_layers=1), predictor=dict(d_pred=8, n_layers=1),
               pretrain=dict(horizons=[2, 1]))
    e2.seed_everything(7)
    enc = e2.HistoryEncoder(12, 0, **cfg["model"])
    pred = e2.build_predictor(cfg["predictor"], 8, 2)
    ckpt = dict(completed=True, config=cfg, encoder={k: v - 1 for k, v in enc.state_dict().items()},
                predictor={k: v + 2 for k, v in pred.state_dict().items()},
                target_encoder={k: v + 1 for k, v in enc.state_dict().items()})
    monkeypatch.setattr(e2, "_checkpoint", lambda path: ckpt)
    for seed in [7, None]:
        online, predictor, target, horizon = e2.load_models("ckpt.pt", 12, 0, "cpu", seed)
        assert horizon == 1 and not any(m.training for m in [online, predictor, target])
        torch.testing.assert_close(online.state_dict(), enc.state_dict() if seed == 7 else ckpt["encoder"])
        torch.testing.assert_close(predictor.state_dict(), pred.state_dict() if seed == 7 else ckpt["predictor"])
        torch.testing.assert_close(target.state_dict(), enc.state_dict() if seed == 7 else ckpt["target_encoder"])


def test_incomplete_seed_is_recorded_and_excluded(monkeypatch):
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(e2, "_checkpoint", lambda path: dict(config={"dataset": "synthetic"}, epoch=1))
    with pytest.warns(UserWarning, match="incomplete checkpoint excluded"):
        run = e2._run_dataset(SimpleNamespace(seeds=[7]), Path("runs"), "synthetic", None, {})
    assert run["exclusions"][7] == dict(reason="incomplete checkpoint", epoch=1, completed=None)
    summary = e2._summarize({"synthetic": run}, True)["synthetic"]
    assert summary["verdict"] == "partial"
    assert summary["comparisons"]["arm2-arm1"]["n"] == 0


def test_checkpoint_identity_duplicates_and_first_accepted_data(monkeypatch):
    data = synthetic_data()
    cfg = dict(dataset=data.name, pretrain={}, data_root="wrong-root")
    configs = [dict(cfg, dataset="wrong"), dict(cfg, dataset="wrong"), dict(cfg, seed=42),
               dict(cfg, pretrain={"loss": "infonce"}), dict(cfg, data_root="accepted-root"), cfg]

    def checkpoint(path):
        seed = int(path.parent.name.removeprefix("seed"))
        return dict(completed=seed != 1, config={"seed": str(seed), **configs[seed - 1]},
                    encoder={"weight": torch.tensor([1.5])})

    loads = []

    def load(dataset, root, load_negatives):
        loads.append((dataset, root, load_negatives))
        return data

    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(e2, "_checkpoint", checkpoint)
    monkeypatch.setattr(e2, "load_dataset", load)
    monkeypatch.setattr(e2, "load_models", lambda *args, **kwargs: ())
    monkeypatch.setattr(e2, "_evaluate_model", lambda *args: ({}, {}))
    args = SimpleNamespace(seeds=range(1, 7), device="cpu", n_val=7, data_root=None)
    with pytest.warns(UserWarning):
        run = e2._run_dataset(args, Path("runs"), data.name, None, {})
    assert loads == [(data.name, "accepted-root", True)]
    assert list(run["seeds"]) == [5]
    assert run["tied_timestamp_mismatch"]["n"] == args.n_val
    for seed, reason in [(1, "incomplete"), (2, "dataset"), (3, "seed mismatch"), (4, "loss"), (6, "duplicate")]:
        assert reason in run["exclusions"][seed]["reason"]
