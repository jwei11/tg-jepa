"""Resume after preemption (tgjepa/train/state.py): a run interrupted after epoch k and resumed must end
exactly where an uninterrupted run ends (on CPU: same per-epoch log, same reciprocal ranks, same weights)."""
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


# ------------------------------------------------------------------ supervised
@pytest.mark.parametrize("setup", ["A", "B_pairfeats", "C"])
@pytest.mark.parametrize("after_epoch", [1, 3])
def test_supervised_resume_is_exact(tmp_path, monkeypatch, data, pre_ckpts, setup, after_epoch):
    extra = {"A": [], "B_pairfeats": [f"init_encoder={pre_ckpts['cosine']}", "scorer.pair_feats=true"],
             "C": [f"init_encoder={pre_ckpts['cosine']}", "freeze_encoder=true"]}[setup]
    cfg = _cfg(extra)
    sup.train_supervised(cfg, data, run_dir=tmp_path / "full", progress=False)

    with monkeypatch.context() as m:
        _interrupt_save_state(m, sup, after_epoch)
        with pytest.raises(Interrupt):
            sup.train_supervised(cfg, data, run_dir=tmp_path / "cut", progress=False)
    assert (tmp_path / "cut" / "train_state.pt").exists()
    log = sup.train_supervised(cfg, data, run_dir=tmp_path / "cut", progress=False, resume=True)
    assert log["resumes"] == [{"after_epoch": after_epoch, "loop_done": False}]
    _check_same_run(tmp_path / "full", tmp_path / "cut")


def test_supervised_resume_at_early_stop_and_during_final_eval(tmp_path, monkeypatch, data):
    cfg = _cfg(["train.patience=1", "train.epochs=6"])
    ref = sup.train_supervised(cfg, data, run_dir=tmp_path / "full", progress=False)
    last = ref["epochs_run"]
    # killed right after the last epoch's state was saved (loop done): resume goes straight to the final eval
    with monkeypatch.context() as m:
        _interrupt_save_state(m, sup, last)
        with pytest.raises(Interrupt):
            sup.train_supervised(cfg, data, run_dir=tmp_path / "a", progress=False)
    log = sup.train_supervised(cfg, data, run_dir=tmp_path / "a", progress=False, resume=True)
    assert log["resumes"] == [{"after_epoch": last, "loop_done": True}]
    _check_same_run(tmp_path / "full", tmp_path / "a")
    # killed during the final test eval
    real = sup.run_eval

    def boom(model, hist, d, groups, split, c, device, max_events=None, **kw):
        if split == "test" and max_events is None:
            raise Interrupt("killed in final eval")
        return real(model, hist, d, groups, split, c, device, max_events=max_events, **kw)

    with monkeypatch.context() as m:
        m.setattr(sup, "run_eval", boom)
        with pytest.raises(Interrupt):
            sup.train_supervised(cfg, data, run_dir=tmp_path / "b", progress=False)
    sup.train_supervised(cfg, data, run_dir=tmp_path / "b", progress=False, resume=True)
    _check_same_run(tmp_path / "full", tmp_path / "b")


def test_resume_falls_back_to_fresh(tmp_path, monkeypatch, data, capsys):
    cfg = _cfg(["train.epochs=2"])
    sup.train_supervised(cfg, data, run_dir=tmp_path / "full", progress=False)
    # no state file: a normal fresh run
    sup.train_supervised(cfg, data, run_dir=tmp_path / "nostate", progress=False, resume=True)
    assert "no train_state.pt" in capsys.readouterr().out
    _check_same_run(tmp_path / "full", tmp_path / "nostate")
    # a state from another config, and an unreadable state: fresh run, stale outputs cleared
    for name, damage in [("othercfg", "config"), ("corrupt", "file")]:
        d = tmp_path / name
        with monkeypatch.context() as m:
            _interrupt_save_state(m, sup, 1)
            with pytest.raises(Interrupt):
                sup.train_supervised(_cfg(["train.epochs=2", "train.lr=0.002"]) if damage == "config" else cfg, data,
                                     run_dir=d, progress=False)
        if damage == "file":
            (d / "train_state.pt").write_bytes(b"truncated")
        log = sup.train_supervised(cfg, data, run_dir=d, progress=False, resume=True)
        assert "starting fresh" in capsys.readouterr().out and "resumes" not in log
        _check_same_run(tmp_path / "full", d)


def test_resume_refuses_a_changed_init_checkpoint(tmp_path, monkeypatch, data, pre_ckpts, capsys):
    import shutil

    ck = tmp_path / "pre.pt"
    shutil.copy(pre_ckpts["cosine"], ck)
    cfg = _cfg([f"init_encoder={ck.as_posix()}", "train.epochs=2"])
    with monkeypatch.context() as m:
        _interrupt_save_state(m, sup, 1)
        with pytest.raises(Interrupt):
            sup.train_supervised(cfg, data, run_dir=tmp_path / "r", progress=False)
    shutil.copy(pre_ckpts["infonce"], ck)  # the pretraining run was redone meanwhile
    log = sup.train_supervised(cfg, data, run_dir=tmp_path / "r", progress=False, resume=True)
    assert "data / init checkpoint differ" in capsys.readouterr().out and "resumes" not in log


def test_fresh_run_removes_stale_state(tmp_path, data):
    for f in ["train_state.pt", "train_state.pt.tmp"]:
        (tmp_path / f).write_text("stale")
    sup.train_supervised(_cfg(["train.epochs=1"]), data, run_dir=tmp_path, progress=False)
    assert not any((tmp_path / f).exists() for f in ["train_state.pt", "train_state.pt.tmp"])


def test_writing_state_draws_no_random_numbers(tmp_path):
    torch.manual_seed(3)
    before = state_mod.rng_states()
    g = torch.Generator().manual_seed(1)
    state_mod.save_state(tmp_path, "supervised", {"a": 1}, {}, 1, rng=state_mod.rng_states(g=g), w=torch.ones(3))
    after = state_mod.rng_states()
    assert torch.equal(before["torch"], after["torch"]) and before["python"] == after["python"]
    assert np.array_equal(before["numpy"][1], after["numpy"][1])
    st = state_mod.load_state(tmp_path, "supervised", {"a": 1}, {})
    g2 = torch.Generator()
    state_mod.set_rng_states(st["rng"], g=g2)
    assert torch.equal(torch.rand(4, generator=g2), torch.rand(4, generator=g))


# ------------------------------------------------------------------ pretraining
@pytest.mark.parametrize("loss", ["cosine", "infonce"])
def test_pretrain_resume_is_exact(tmp_path, monkeypatch, data, loss):
    cfg = _cfg([f"pretrain.loss={loss}", "pretrain.var_weight=0.1"])
    ref = pre_mod.pretrain(cfg, data, run_dir=tmp_path / "full", progress=False)
    with monkeypatch.context() as m:
        _interrupt_save_state(m, pre_mod, 1)
        with pytest.raises(Interrupt):
            pre_mod.pretrain(cfg, data, run_dir=tmp_path / "cut", progress=False)
    log = pre_mod.pretrain(cfg, data, run_dir=tmp_path / "cut", progress=False, resume=True)
    assert log["resumes"] == [{"after_epoch": 1, "loop_done": False}] and log["epochs_run"] == ref["epochs_run"] == 3
    assert _strip(log) == _strip(ref)
    c1, c2 = (torch.load(d / "ckpt.pt", weights_only=False) for d in (tmp_path / "full", tmp_path / "cut"))
    _same_tensors(c1, c2)
    assert c2["completed"] is True and c2["epoch"] == 3
    assert not (tmp_path / "cut" / "train_state.pt").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_resume_on_cuda(tmp_path, monkeypatch, data):
    """On the GPU the saved state (CUDA generators, AMP scaler, CUDA RNG) restores and the resumed run sees the
    same negatives; float results need not be bit-identical there (non-deterministic kernels)."""
    real = sup.sample_negatives

    def record(calls):
        def spy(dst, lo, hi, gen, redraw_gen):
            neg, k = real(dst, lo, hi, gen, redraw_gen)
            calls.append(neg.cpu().clone())
            return neg, k
        return spy

    cfg = _cfg(["device=cuda"])
    full, cut = [], []
    monkeypatch.setattr(sup, "sample_negatives", record(full))
    ref = sup.train_supervised(cfg, data, run_dir=tmp_path / "full", progress=False)
    monkeypatch.setattr(sup, "sample_negatives", record(cut))
    with monkeypatch.context() as m:
        _interrupt_save_state(m, sup, 2)
        with pytest.raises(Interrupt):
            sup.train_supervised(cfg, data, run_dir=tmp_path / "cut", progress=False)
    log = sup.train_supervised(cfg, data, run_dir=tmp_path / "cut", progress=False, resume=True)
    assert log["resumes"] == [{"after_epoch": 2, "loop_done": False}] and log["epochs_run"] == ref["epochs_run"]
    assert len(cut) == len(full) and all(torch.equal(a, b) for a, b in zip(cut, full))
    assert np.isfinite(log["test"]["mrr"]) and not (tmp_path / "cut" / "train_state.pt").exists()
    pcfg = _cfg(["device=cuda", "pretrain.loss=infonce"])
    pre_mod.pretrain(pcfg, data, run_dir=tmp_path / "pfull", progress=False)
    with monkeypatch.context() as m:
        _interrupt_save_state(m, pre_mod, 1)
        with pytest.raises(Interrupt):
            pre_mod.pretrain(pcfg, data, run_dir=tmp_path / "pcut", progress=False)
    plog = pre_mod.pretrain(pcfg, data, run_dir=tmp_path / "pcut", progress=False, resume=True)
    assert plog["epochs_run"] == 3 and plog["resumes"] == [{"after_epoch": 1, "loop_done": False}]
    assert torch.load(tmp_path / "pcut" / "ckpt.pt", weights_only=False)["completed"] is True
