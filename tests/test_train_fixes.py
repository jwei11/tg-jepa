"""Round-2 fixes to training and evaluation (HANDOFF.md section 3.1 and 3.2): deterministic mode,
fail-fast early stopping, val metrics outside the selection subsample, training negatives, min_epochs,
non-finite scores, recorded edge_dim and event times."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from tgjepa.data.datasets import synthetic_data
from tgjepa.utils import apply_overrides, load_config

BASE_CFG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
SMALL = [
    "model.d=16", "model.num_heads=2", "model.L=8", "model.d_time=8", "model.id_dim=8", "scorer.hidden=16", "device=cpu",
    "train.epochs=2", "train.batch_size=50", "train.val_max_events=20", "eval.eval_chunk=128", "eval.batch_events=10",
]


def _cfg(extra=()):
    return apply_overrides(load_config(BASE_CFG), SMALL + list(extra))


# ------------------------------------------------------------------ deterministic mode (3.1.6)
def test_deterministic_default_off():
    assert load_config(BASE_CFG)["deterministic"] is False


def test_seed_everything_deterministic_switch(monkeypatch):
    from tgjepa.utils.seed import seed_everything

    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "placeholder")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")  # restored to "absent" at teardown
    try:
        seed_everything(0, deterministic=True)
        assert torch.are_deterministic_algorithms_enabled() and torch.is_deterministic_algorithms_warn_only_enabled()
        assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    finally:
        seed_everything(0)
    assert not torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.deterministic
    # switching it on or off draws no random numbers
    torch.manual_seed(5)
    a = torch.rand(3)
    torch.manual_seed(5)
    seed_everything(5, deterministic=True)
    seed_everything(5)
    assert torch.equal(torch.rand(3), a)


@pytest.mark.parametrize("which", ["supervised", "pretrain"])
def test_trainers_pass_deterministic(tmp_path, monkeypatch, which):
    from tgjepa.train import pretrain as pre_mod
    from tgjepa.train import supervised as sup

    mod = sup if which == "supervised" else pre_mod
    seen = []
    real = mod.seed_everything
    monkeypatch.setattr(mod, "seed_everything", lambda seed, deterministic=False: (seen.append(deterministic), real(seed))[1])
    data = synthetic_data(num_events=200)
    fn = sup.train_supervised if which == "supervised" else pre_mod.pretrain
    extra = ["train.epochs=1", "pretrain.epochs=1", "pretrain.batch_size=50", "pretrain.probe_size=32",
             "predictor.d_pred=8", "predictor.n_heads=2"]
    fn(_cfg(extra), data, run_dir=tmp_path / "a", progress=False)
    fn(_cfg(extra + ["deterministic=true"]), data, run_dir=tmp_path / "b", progress=False)
    assert seen == [False, True]


# ------------------------------------------------------------------ fail fast (3.1.4)
@pytest.mark.parametrize("bad", ["train.val_max_events=0", "train.epochs=0"])
def test_no_usable_early_stopping_fails_fast(tmp_path, bad):
    from tgjepa.train.supervised import train_supervised

    with pytest.raises(ValueError, match="early stopping needs"):
        train_supervised(_cfg([bad]), synthetic_data(num_events=200), run_dir=tmp_path, progress=False)


def test_all_nan_val_mrr_raises_clear_error(tmp_path, monkeypatch):
    from tgjepa.train import supervised as sup

    real = sup.run_eval

    def nan_val(model, hist, data, groups, split, cfg, device, max_events=None, **kw):
        if max_events is not None:  # the per-epoch selection eval
            return {"metrics": {"mrr": float("nan"), "n": 0, "seconds": 0.0}}
        return real(model, hist, data, groups, split, cfg, device, max_events=max_events, **kw)

    monkeypatch.setattr(sup, "run_eval", nan_val)
    with pytest.raises(RuntimeError, match="no epoch gave a finite val MRR"):
        sup.train_supervised(_cfg(["train.epochs=3", "train.patience=2"]), synthetic_data(num_events=200), run_dir=tmp_path,
                             progress=False)


# ------------------------------------------------------------------ val outside the selection subsample (3.1.2)
def test_val_excl_selection_metrics(tmp_path):
    from tgjepa.eval.evaluate import GROUP_NAMES, subsample_positions
    from tgjepa.train.supervised import train_supervised

    data = synthetic_data(num_events=400)
    log = train_supervised(_cfg(), data, run_dir=tmp_path, progress=False)
    n_val = int(data.val_mask.sum())
    sel = subsample_positions(n_val, 20, 0)
    g = np.load(tmp_path / "groups_val.npz")
    rr = np.load(tmp_path / "rr_val.npy")
    assert g["selection"].dtype == bool and np.flatnonzero(g["selection"]).tolist() == sel.tolist()
    assert "selection" not in np.load(tmp_path / "groups_test.npz").files
    ex = log["val_excl_sel"]
    keep = ~g["selection"]
    assert ex["n"] == n_val - 20 and ex["n_selection"] == 20 and ex["full_split"] is False
    assert ex["mrr"] == pytest.approx(float(rr[keep].mean()), abs=1e-12)
    for k in GROUP_NAMES:
        m = keep & g[k]
        assert ex[f"n_{k}"] == int(m.sum())
        if m.any():
            assert ex[f"mrr_{k}"] == pytest.approx(float(rr[m].mean()), abs=1e-12)
    # the old full-split val is unchanged and still contains the selection events
    assert log["val"]["n"] == n_val and log["val"]["full_split"] is True
    assert log["val"]["mrr"] == pytest.approx(float(rr.mean()), abs=1e-12)
    assert all(e["val_n"] == ex["n_selection"] for e in log["epochs"])
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert list(saved).index("val") < list(saved).index("val_excl_sel") < list(saved).index("test")


# ------------------------------------------------------------------ training negatives (3.1.3)
def test_sample_negatives_never_dst_and_keeps_first_stream():
    from tgjepa.train.supervised import sample_negatives

    dst = torch.randint(0, 4, (5000,), generator=torch.Generator().manual_seed(1))
    g1, r1 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(7)
    neg, k = sample_negatives(dst, 0, 3, g1, r1)
    assert not bool((neg == dst).any()) and int(neg.min()) >= 0 and int(neg.max()) <= 3
    old = torch.randint(0, 4, dst.shape, generator=torch.Generator().manual_seed(0))  # the pre-fix draw
    clash = old == dst
    assert k == int(clash.sum()) > 0
    assert torch.equal(neg[~clash], old[~clash])  # non-colliding negatives are unchanged
    # the main generator advanced exactly as before the fix
    g_ref = torch.Generator().manual_seed(0)
    torch.randint(0, 4, dst.shape, generator=g_ref)
    assert torch.equal(g1.get_state(), g_ref.get_state())
    # deterministic given the two generators
    neg2, _ = sample_negatives(dst, 0, 3, torch.Generator().manual_seed(0), torch.Generator().manual_seed(7))
    assert torch.equal(neg, neg2)
    with pytest.raises(ValueError):
        sample_negatives(dst, 2, 2, g1, r1)


def test_training_negatives_exclude_dst(tmp_path, monkeypatch):
    from tgjepa.train import supervised as sup

    seen = []
    real = sup.sample_negatives

    def spy(dst, lo, hi, gen, redraw_gen):
        neg, k = real(dst, lo, hi, gen, redraw_gen)
        seen.append((dst.clone(), neg.clone(), k))
        return neg, k

    monkeypatch.setattr(sup, "sample_negatives", spy)
    data = synthetic_data(num_events=400, num_nodes=6)  # few nodes: collisions are common
    log = sup.train_supervised(_cfg(), data, run_dir=tmp_path, progress=False)
    assert seen and all(not bool((n == d).any()) for d, n, _ in seen)
    assert sum(k for _, _, k in seen) > 0
    per_epoch = len(seen) // len(log["epochs"])
    assert [e["neg_redrawn"] for e in log["epochs"]] == [
        sum(k for _, _, k in seen[i * per_epoch:(i + 1) * per_epoch]) for i in range(len(log["epochs"]))
    ]


# ------------------------------------------------------------------ min_epochs (3.2.1, A_long)
def _falling_val(monkeypatch, sup):
    """Per-epoch val MRR 0.9, 0.8, ...: no improvement after epoch 1, so patience triggers early."""
    real = sup.run_eval
    calls = []

    def fake(model, hist, data, groups, split, cfg, device, max_events=None, **kw):
        if max_events is not None:
            calls.append(1)
            return {"metrics": {"mrr": 1.0 - 0.1 * len(calls), "n": max_events, "seconds": 0.0}}
        return real(model, hist, data, groups, split, cfg, device, max_events=max_events, **kw)

    monkeypatch.setattr(sup, "run_eval", fake)


def test_min_epochs_blocks_early_stopping(tmp_path, monkeypatch):
    from tgjepa.train import supervised as sup

    _falling_val(monkeypatch, sup)
    data = synthetic_data(num_events=200)
    log = sup.train_supervised(_cfg(["train.epochs=4", "train.patience=1"]), data, run_dir=tmp_path / "a", progress=False)
    assert log["epochs_run"] == 2 and log["best_epoch"] == 1 and log["min_epochs"] is None
    _falling_val(monkeypatch, sup)
    log = sup.train_supervised(_cfg(["train.epochs=4", "train.patience=1", "train.min_epochs=4"]), data,
                               run_dir=tmp_path / "b", progress=False)
    assert log["epochs_run"] == 4 and log["best_epoch"] == 1 and log["min_epochs"] == 4


@pytest.mark.parametrize("bad", ["train.min_epochs=0", "train.min_epochs=3"])
def test_min_epochs_out_of_range(tmp_path, bad):
    from tgjepa.train.supervised import train_supervised

    with pytest.raises(ValueError, match="min_epochs"):
        train_supervised(_cfg(["train.epochs=2", bad]), synthetic_data(num_events=200), run_dir=tmp_path, progress=False)


def test_min_epochs_default_off():
    assert load_config(BASE_CFG)["train"]["min_epochs"] is None


# ------------------------------------------------------------------ non-finite scores
@pytest.mark.parametrize("where", ["positive", "negative", "padding"])
def test_evaluate_rejects_non_finite_scores(where):
    from tgjepa.eval.evaluate import evaluate
    from tgjepa.data.groups import compute_groups
    from tgjepa.data.history import HistoryIndex

    data = synthetic_data(num_events=300)
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    groups = compute_groups(data.src, data.dst, data.t, data.num_nodes, h, 5)
    neg, mask = data.negatives("test")
    calls = []

    def score_fn(src, cand, t):
        calls.append(1)
        s = torch.rand(cand.shape, generator=torch.Generator().manual_seed(0))
        if len(calls) > 1:  # corrupt the first batch only (its rows are the split's first events)
            return s
        if where == "positive":
            s[0, 0] = float("nan")
        elif where == "negative":
            s[0, 1] = float("inf")
        else:  # a padded (masked) negative column may hold anything
            pad = (~mask[: cand.shape[0], : cand.shape[1] - 1]).nonzero()
            if len(pad):
                s[pad[0, 0], pad[0, 1] + 1] = float("nan")
        return s

    if where == "padding":
        out = evaluate(score_fn, data, "test", groups, batch_events=10, device="cpu")
        assert np.isfinite(out["rr"]).all()
    else:
        with pytest.raises(FloatingPointError, match="non-finite scores"):
            evaluate(score_fn, data, "test", groups, batch_events=10, device="cpu")


# ------------------------------------------------------------------ recorded edge_dim
@pytest.mark.parametrize("use", [True, False])
def test_edge_dim_recorded(tmp_path, use):
    from tgjepa.train.pretrain import pretrain
    from tgjepa.train.supervised import train_supervised

    data = synthetic_data(num_events=200, edge_dim=4)
    extra = [f"use_edge_feat={str(use).lower()}", "train.epochs=1", "pretrain.epochs=1", "pretrain.batch_size=50",
             "pretrain.probe_size=32", "predictor.d_pred=8", "predictor.n_heads=2"]
    assert train_supervised(_cfg(extra), data, run_dir=tmp_path / "s", progress=False)["edge_dim"] == (4 if use else 0)
    assert pretrain(_cfg(extra), data, run_dir=tmp_path / "p", progress=False)["edge_dim"] == (4 if use else 0)


# ------------------------------------------------------------------ event times in groups_<split>.npz
def test_groups_files_hold_event_times(tmp_path):
    from tgjepa.train.supervised import train_supervised

    data = synthetic_data(num_events=300)
    train_supervised(_cfg(["train.epochs=1"]), data, run_dir=tmp_path, progress=False)
    for split in ["val", "test"]:
        g = np.load(tmp_path / f"groups_{split}.npz")
        idx = data.split_indices(split).numpy()
        assert g["event_idx"].tolist() == idx.tolist() and g["t"].tolist() == data.t[idx].tolist()
        assert bool((np.diff(g["t"]) >= 0).all())
