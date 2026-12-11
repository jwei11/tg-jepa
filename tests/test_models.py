import copy

import numpy as np
import pytest
import torch

from tgjepa.data.datasets import synthetic_data
from tgjepa.data.groups import compute_groups
from tgjepa.data.history import HistoryIndex
from tgjepa.eval.evaluate import evaluate
from tgjepa.models.encoder import HistoryEncoder
from tgjepa.models.link_model import LinkPredModel
from tgjepa.models.scorer import pair_features
from pathlib import Path

from tgjepa.utils import load_config, apply_overrides

BASE_CFG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def small_encoder(num_nodes, edge_dim, L=8):
    return HistoryEncoder(num_nodes, edge_dim, d=16, num_layers=2, num_heads=2, dropout=0.1, L=L, d_time=8, id_dim=8, role_dim=4)


def test_encoder_shapes_and_empty_history():
    data = synthetic_data()
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    enc = small_encoder(data.num_nodes, h.edge_dim).eval()
    nodes = torch.tensor([0, 1, 2, 3])
    times = torch.tensor([-5, 0, 100, 10**6])  # first two have empty histories
    with torch.no_grad():
        out = enc(h, nodes, times)
    assert out["tokens"].shape == (4, 9, 16)
    assert out["mask"].shape == (4, 9) and out["mask"][:, 0].all()
    assert out["z"].shape == (4, 16)
    assert torch.isfinite(out["z"]).all() and torch.isfinite(out["tokens"][out["mask"]]).all()
    assert out["mask"][0, 1:].sum() == 0


def test_encoder_padding_invariance():
    data = synthetic_data(num_events=300)
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    enc = small_encoder(data.num_nodes, h.edge_dim, L=8).eval()
    # pick (node, time) pairs with fewer than 8 past events so L=8 and L=32 see the same history
    nodes = torch.arange(data.num_nodes)
    times = torch.full_like(nodes, int(data.t[60]))
    n_past = h.num_past_events(nodes, times)
    sel = n_past < 8
    assert sel.sum() > 3
    with torch.no_grad():
        z8 = enc(h, nodes[sel], times[sel], L=8)["z"]
        z32 = enc(h, nodes[sel], times[sel], L=32)["z"]
    assert torch.allclose(z8, z32, atol=1e-5)


def test_deepcopy_does_not_duplicate_index():
    data = synthetic_data()
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    enc = small_encoder(data.num_nodes, h.edge_dim)
    ema = copy.deepcopy(enc)
    # the encoder holds no reference to data: only parameters/buffers
    n_enc = sum(t.numel() for t in enc.state_dict().values())
    assert n_enc == sum(t.numel() for t in ema.state_dict().values())
    big = {id(h.key), id(h.neighbor), id(h.edge_feat)}
    for t in list(ema.parameters()) + list(ema.buffers()):
        assert id(t) not in big
    assert not any(isinstance(v, HistoryIndex) for v in vars(ema).values())
    # and it still runs against the shared index
    with torch.no_grad():
        ema.eval()(h, torch.tensor([0]), torch.tensor([50]))


def test_pair_features_brute_force():
    g = torch.Generator().manual_seed(0)
    P, L = 50, 6
    nu = torch.randint(0, 5, (P, L), generator=g)
    nv = torch.randint(0, 5, (P, L), generator=g)
    vu = torch.rand(P, L, generator=g) > 0.3
    vv = torch.rand(P, L, generator=g) > 0.3
    u = torch.randint(0, 5, (P,), generator=g)
    v = torch.randint(0, 5, (P,), generator=g)
    pf = pair_features(u, v, nu, vu, nv, vv)
    for p in range(P):
        a = [int(x) for x, m in zip(nu[p], vu[p]) if m]
        b = [int(x) for x, m in zip(nv[p], vv[p]) if m]
        exp = [a.count(int(v[p])), b.count(int(u[p])), len(set(a) & set(b))]
        assert torch.allclose(pf[p], torch.log1p(torch.tensor(exp, dtype=torch.float)))


def _smoke(pair_feats: bool, device: str, extra=()):
    torch.manual_seed(0)
    data = synthetic_data(num_events=500)
    cfg = apply_overrides(
        load_config(BASE_CFG),
        [
            "model.d=16", "model.num_heads=2", "model.L=8", "model.d_time=8", "model.id_dim=8",
            f"scorer.hidden=16", f"scorer.pair_feats={str(pair_feats).lower()}",
            *extra,
        ],
    )
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat).to(device)
    groups = compute_groups(data.src, data.dst, data.t, data.num_nodes, h, 5)
    model = LinkPredModel.from_config(cfg, data.num_nodes, h.edge_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    tr = data.split_indices("train")
    for s in range(0, 200, 50):
        ev = tr[s : s + 50]
        src, dst, t = data.src[ev].to(device), data.dst[ev].to(device), data.t[ev].to(device)
        neg = torch.randint(data.dst_min, data.dst_max + 1, src.shape, device=device)
        lp = model.score_pairs(h, src, dst, t, amp=device == "cuda")
        ln = model.score_pairs(h, src, neg, t, amp=device == "cuda")
        loss = torch.nn.functional.softplus(-lp).mean() + torch.nn.functional.softplus(ln).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
    model.eval()
    fn = model.make_score_fn(h, chunk=64, pair_chunk=100, amp=device == "cuda")
    r = evaluate(fn, data, "val", groups, batch_events=7, device=device)
    m = r["metrics"]
    assert np.isfinite(r["rr"]).all() and 0 < m["mrr"] <= 1
    assert m["n_repeated"] + m["n_new"] == m["n"]
    # dedupe/chunked eval agrees with direct pair scoring
    ev = data.split_indices("val")[:5]
    src, dst, t = data.src[ev].to(device), data.dst[ev].to(device), data.t[ev].to(device)
    with torch.no_grad():
        direct = model.score_pairs(h, src, dst, t, amp=False)
    via_fn = model.make_score_fn(h, chunk=3, pair_chunk=4, amp=False)(src, dst.unsqueeze(1), t)[:, 0]
    assert torch.allclose(direct, via_fn, atol=1e-4)


def test_end_to_end_smoke_cpu():
    _smoke(False, "cpu")
    _smoke(True, "cpu")


def test_end_to_end_smoke_cuda():
    if not torch.cuda.is_available():
        import pytest

        pytest.skip("no CUDA")
    _smoke(True, "cuda")


def test_train_supervised_runs(tmp_path):
    from tgjepa.train.supervised import train_supervised

    data = synthetic_data(num_events=400)
    cfg = apply_overrides(
        load_config(BASE_CFG),
        [
            "model.d=16", "model.num_heads=2", "model.L=8", "model.d_time=8", "model.id_dim=8", "scorer.hidden=16",
            "train.epochs=2", "train.batch_size=50", "train.val_max_events=20", "device=cpu",
            "eval.eval_chunk=128", "eval.batch_events=10",
        ],
    )
    log = train_supervised(cfg, data, run_dir=tmp_path, progress=False)
    assert np.isfinite(log["test"]["mrr"])
    for f in ["config.yaml", "metrics.json", "rr_val.npy", "rr_test.npy", "ckpt.pt"]:
        assert (tmp_path / f).exists()
    ck = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    assert set(["encoder", "scorer", "config"]) <= set(ck)
    rr = np.load(tmp_path / "rr_test.npy")
    assert rr.shape == (int(data.test_mask.sum()),) and np.isfinite(rr).all()


def test_subsample_train_events():
    from tgjepa.train.supervised import subsample_train_events

    idx = torch.arange(1000)
    assert subsample_train_events(idx, None) is idx
    assert torch.equal(subsample_train_events(idx, 1.0), idx)
    a = subsample_train_events(idx, 0.1, seed=0)
    assert a.numel() == 100 and len(set(a.tolist())) == 100
    assert bool((a[1:] > a[:-1]).all())  # chronological order kept
    assert torch.equal(a, subsample_train_events(idx, 0.1, seed=0))  # fixed seed -> same subset
    assert not torch.equal(a, subsample_train_events(idx, 0.1, seed=1))
    # global RNG state is not consumed or used
    torch.manual_seed(123)
    b = subsample_train_events(idx, 0.1, seed=0)
    assert torch.equal(a, b)
    assert subsample_train_events(idx, 1e-6).numel() == 1
    for bad in [0.0, -0.5, 1.5]:
        with pytest.raises(ValueError):
            subsample_train_events(idx, bad)


def test_train_supervised_train_frac(monkeypatch, tmp_path):
    """train.train_frac subsamples the supervised positives only: same subset across run seeds,
    evaluation untouched (full splits)."""
    import tgjepa.train.supervised as sup

    data = synthetic_data(num_events=400)
    base = [
        "model.d=16", "model.num_heads=2", "model.L=8", "model.d_time=8", "model.id_dim=8", "scorer.hidden=16",
        "train.epochs=1", "train.batch_size=50", "train.val_max_events=20", "device=cpu",
        "eval.eval_chunk=128", "eval.batch_events=10",
    ]
    n_train = int(data.train_mask.sum())
    used = []
    real = sup.subsample_train_events

    def spy(idx, frac, seed=0):
        out = real(idx, frac, seed)
        used.append(out.clone())
        return out

    monkeypatch.setattr(sup, "subsample_train_events", spy)
    for seed in [0, 1]:
        cfg = apply_overrides(load_config(BASE_CFG), base + ["train.train_frac=0.1", f"seed={seed}"])
        log = sup.train_supervised(cfg, data, run_dir=tmp_path / f"s{seed}", progress=False)
        assert log["train_frac"] == 0.1 and log["n_train_events"] == round(0.1 * n_train)
        assert log["test"]["full_split"] and log["test"]["n"] == int(data.test_mask.sum())
        assert log["val"]["full_split"] and log["val"]["n"] == int(data.val_mask.sum())
    assert len(used) == 2 and torch.equal(used[0], used[1])  # run seed does not change the subset
    assert bool(data.train_mask[used[0]].all())
    cfg = apply_overrides(load_config(BASE_CFG), base)
    log = sup.train_supervised(cfg, data, run_dir=tmp_path / "full", progress=False)
    assert log["train_frac"] is None and log["n_train_events"] == n_train
    assert torch.equal(used[2], data.split_indices("train"))


def test_train_frac_does_not_touch_history(monkeypatch, tmp_path):
    """The HistoryIndex built by train_supervised holds every event, whatever train_frac is."""
    import tgjepa.train.supervised as sup

    data = synthetic_data(num_events=300)
    built = []

    class Spy(sup.HistoryIndex):
        def __init__(self, src, *a, **k):
            built.append(int(src.numel()))
            super().__init__(src, *a, **k)

    monkeypatch.setattr(sup, "HistoryIndex", Spy)
    cfg = apply_overrides(
        load_config(BASE_CFG),
        [
            "model.d=16", "model.num_heads=2", "model.L=8", "model.d_time=8", "model.id_dim=8", "scorer.hidden=16",
            "train.epochs=1", "train.batch_size=50", "train.val_max_events=20", "device=cpu",
            "eval.eval_chunk=128", "eval.batch_events=10", "train.train_frac=0.1",
        ],
    )
    sup.train_supervised(cfg, data, run_dir=tmp_path, progress=False)
    assert built == [data.num_events]
