"""Pairing checks (HANDOFF.md 3.2.2 / 3.2.3): train_frac never changes pretraining, and within a seed the
setups A, A_long, B, C, D see the same batches and the same negatives, also across a resume."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from tgjepa.data.datasets import synthetic_data
from tgjepa.train import pretrain as pre_mod
from tgjepa.train import state as state_mod
from tgjepa.train import supervised as sup
from tgjepa.utils import apply_overrides, load_config

BASE_CFG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
SMALL = [
    "model.d=16", "model.num_heads=2", "model.L=8", "model.d_time=8", "model.id_dim=8", "scorer.hidden=16", "device=cpu",
    "train.epochs=4", "train.patience=10", "train.batch_size=50", "train.val_max_events=20", "eval.eval_chunk=128",
    "eval.batch_events=10", "pretrain.epochs=3", "pretrain.batch_size=50", "pretrain.probe_size=32", "predictor.d_pred=8",
    "predictor.n_heads=2",
]
TIMING = {"train_secs", "val_secs", "seconds", "train_minutes", "resumes"}


class Interrupt(Exception):
    pass


def _cfg(extra=()):
    return apply_overrides(load_config(BASE_CFG), SMALL + list(extra))


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in TIMING}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def _interrupt_save_state(monkeypatch, mod, after_epoch):
    """Make mod.save_state raise right after it saved the state of `after_epoch` (a kill between epochs)."""
    real = state_mod.save_state

    def save(run_dir, kind, cfg, identity, epoch, **st):
        real(run_dir, kind, cfg, identity, epoch, **st)
        if epoch == after_epoch:
            raise Interrupt(f"killed after epoch {epoch}")

    monkeypatch.setattr(mod, "save_state", save)


def _same_tensors(a, b):
    assert set(a) == set(b)
    for k in a:
        if isinstance(a[k], dict):
            _same_tensors(a[k], b[k])
        elif torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), k


def _check_same_run(d1: Path, d2: Path):
    m1, m2 = (json.loads((d / "metrics.json").read_text()) for d in (d1, d2))
    assert _strip(m1) == _strip(m2)
    for f in ["rr_val.npy", "rr_test.npy"]:
        assert np.array_equal(np.load(d1 / f), np.load(d2 / f))
    for f in ["groups_val.npz", "groups_test.npz"]:
        g1, g2 = np.load(d1 / f), np.load(d2 / f)
        assert g1.files == g2.files and all(np.array_equal(g1[k], g2[k]) for k in g1.files)
    c1, c2 = (torch.load(d / "ckpt.pt", weights_only=False) for d in (d1, d2))
    _same_tensors(c1, c2)
    assert (c1["epoch"], c1["val_mrr"]) == (c2["epoch"], c2["val_mrr"])
    for d in (d1, d2):
        assert not (d / "train_state.pt").exists() and not (d / "train_state.pt.tmp").exists()
    return m1, m2


@pytest.fixture(scope="module")
def data():
    return synthetic_data(num_events=300)


@pytest.fixture(scope="module")
def pre_ckpts(tmp_path_factory, data):
    root = tmp_path_factory.mktemp("pre")
    out = {}
    for loss in ["cosine", "infonce"]:
        pre_mod.pretrain(_cfg([f"pretrain.loss={loss}", "pretrain.epochs=1"]), data, run_dir=root / loss, progress=False)
        out[loss] = (root / loss / "ckpt.pt").as_posix()
    return out


# ------------------------------------------------------------------ HANDOFF 3.2.2: train_frac never touches pretraining
def test_train_frac_never_changes_pretraining(tmp_path, data):
    a = pre_mod.pretrain(_cfg(["pretrain.epochs=1"]), data, run_dir=tmp_path / "a", progress=False)
    b = pre_mod.pretrain(_cfg(["pretrain.epochs=1", "train.train_frac=0.1", "train.train_frac_seed=7"]), data,
                         run_dir=tmp_path / "b", progress=False)
    assert a["n_train_events"] == b["n_train_events"] == int(data.train_mask.sum())
    assert _strip(a) == _strip(b)
    ca, cb = (torch.load(d / "ckpt.pt", weights_only=False) for d in (tmp_path / "a", tmp_path / "b"))
    for k in ["encoder", "target_encoder", "predictor"]:
        _same_tensors(ca[k], cb[k])


# ------------------------------------------------------------------ HANDOFF 3.2.3: pairing across setups
_SAMPLE_NEGATIVES = sup.sample_negatives


def _record_batches(monkeypatch):
    calls = []
    real = _SAMPLE_NEGATIVES

    def spy(dst, lo, hi, gen, redraw_gen):
        neg, k = real(dst, lo, hi, gen, redraw_gen)
        calls.append((dst.clone(), neg.clone()))
        return neg, k

    monkeypatch.setattr(sup, "sample_negatives", spy)
    return calls


def test_setups_of_a_seed_see_the_same_batches_and_negatives(tmp_path, monkeypatch, data, pre_ckpts):
    setups = {
        "A": ["train.patience=1"],
        "A_long": ["train.patience=1", "train.epochs=4", "train.min_epochs=4"],
        "B": [f"init_encoder={pre_ckpts['cosine']}"],
        "B_pairfeats": [f"init_encoder={pre_ckpts['cosine']}", "scorer.pair_feats=true"],
        "C": [f"init_encoder={pre_ckpts['cosine']}", "freeze_encoder=true"],
        "D": [f"init_encoder={pre_ckpts['infonce']}"],
    }
    seen, logs = {}, {}
    for name, extra in setups.items():
        calls = _record_batches(monkeypatch)
        logs[name] = sup.train_supervised(_cfg(extra), data, run_dir=tmp_path / name, progress=False)
        seen[name] = calls
    ref = seen["A_long"]  # runs all 4 epochs
    steps_per_epoch = len(ref) // 4
    for name, calls in seen.items():
        assert len(calls) == logs[name]["epochs_run"] * steps_per_epoch
        for (d1, n1), (d2, n2) in zip(calls, ref):
            assert torch.equal(d1, d2) and torch.equal(n1, n2), name
    # A_long is A continued: identical epochs while both run
    k = logs["A"]["epochs_run"]
    assert k < 4 and _strip(logs["A"]["epochs"]) == _strip(logs["A_long"]["epochs"][:k])
    # another seed draws other negatives over the same batches
    calls = _record_batches(monkeypatch)
    sup.train_supervised(_cfg(["seed=1", "train.epochs=1"]), data, run_dir=tmp_path / "seed1", progress=False)
    assert all(torch.equal(d1, d2) for (d1, _), (d2, _) in zip(calls, ref))
    assert any(not torch.equal(n1, n2) for (_, n1), (_, n2) in zip(calls, ref))


def test_resumed_run_sees_the_same_negatives(tmp_path, monkeypatch, data):
    cfg = _cfg()
    full = _record_batches(monkeypatch)
    sup.train_supervised(cfg, data, run_dir=tmp_path / "full", progress=False)
    cut = _record_batches(monkeypatch)
    _interrupt_save_state(monkeypatch, sup, 2)
    with pytest.raises(Interrupt):
        sup.train_supervised(cfg, data, run_dir=tmp_path / "cut", progress=False)
    monkeypatch.setattr(sup, "save_state", state_mod.save_state)
    sup.train_supervised(cfg, data, run_dir=tmp_path / "cut", progress=False, resume=True)
    assert len(cut) == len(full)
    assert all(torch.equal(n1, n2) and torch.equal(d1, d2) for (d1, n1), (d2, n2) in zip(cut, full))
