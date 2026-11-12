import json
from pathlib import Path

import pytest
import torch

from tgjepa.data.datasets import synthetic_data
from tgjepa.data.history import HistoryIndex
from tgjepa.models.encoder import HistoryEncoder
from tgjepa.models.predictor import MLPPredictor, TransformerPredictor
from tgjepa.models.ssl import cosine_loss, ema_update, infonce_loss, make_target_encoder, momentum_at
from tgjepa.utils import apply_overrides, load_config
from tgjepa.utils.collapse import embedding_stats, rankme

BASE_CFG = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
SMALL = ["model.d=16", "model.num_heads=2", "model.L=8", "model.d_time=8", "model.id_dim=8", "scorer.hidden=16", "device=cpu"]


def small_encoder(num_nodes, edge_dim, L=8):
    return HistoryEncoder(num_nodes, edge_dim, d=16, num_layers=2, num_heads=2, dropout=0.1, L=L, d_time=8, id_dim=8, role_dim=4)


# ------------------------------------------------------------------ future lookup
def test_future_brute_force():
    data = synthetic_data(num_events=400, t_max=60)  # many duplicate timestamps
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    horizons = [1, 2, 4, 8, 50]
    cut = int(data.train_mask.sum())
    # per-node event lists in CSR order: (time, edge_idx, role) sorted
    ev = {u: [] for u in range(data.num_nodes)}
    for i in range(data.num_events):
        s, d, t = int(data.src[i]), int(data.dst[i]), int(data.t[i])
        ev[s].append((t, i, 0, d))
        ev[d].append((t, i, 1, s))
    for u in ev:
        ev[u].sort()
    g = torch.Generator().manual_seed(1)
    nodes = torch.randint(0, data.num_nodes, (300,), generator=g)
    times = torch.cat([data.t[torch.randint(0, data.num_events, (250,), generator=g)], torch.tensor([-3, 0, 59, 60, 10**6] * 10)])
    for max_e in [None, cut]:
        partner, ftime, valid = h.future(nodes, times, horizons, max_edge_idx=max_e)
        assert partner.shape == (300, len(horizons))
        for n in range(300):
            u, t = int(nodes[n]), int(times[n])
            fut = [e for e in ev[u] if e[0] >= t]
            for k, j in enumerate(horizons):
                ok = j <= len(fut) and (max_e is None or fut[j - 1][1] < max_e)
                assert bool(valid[n, k]) == ok
                if ok:
                    assert int(ftime[n, k]) == fut[j - 1][0] and int(partner[n, k]) == fut[j - 1][3]
    # j=1 never in the strictly-before history at the same (node, time)
    nbr, dt, eidx, role, qv = h.query(nodes, times, 64)
    _, pos, _ = h._search(nodes, times)
    for n in range(300):
        if pos[n] < h.ptr[int(nodes[n]) + 1]:
            e1 = int(h.edge_idx[pos[n]])
            r1 = int(h.role[pos[n]])
            hist = {(int(a), int(b)) for a, b, m in zip(eidx[n], role[n], qv[n]) if m}
            assert (e1, r1) not in hist
            assert int(h.time[pos[n]]) >= int(times[n])


# ------------------------------------------------------------------ predictor
@pytest.mark.parametrize("kind,n_layers", [("transformer", 2), ("transformer", 4), ("mlp", 2)])
def test_predictor_shapes_padding_empty(kind, n_layers):
    torch.manual_seed(0)
    N, L, d, H = 5, 6, 16, 4
    pred = (TransformerPredictor(d, H, d_pred=12, n_layers=n_layers, n_heads=2) if kind == "transformer" else MLPPredictor(d, H, d_pred=12)).eval()
    tokens = torch.randn(N, 1 + L, d)
    mask = torch.ones(N, 1 + L, dtype=torch.bool)
    mask[0, 1:] = False  # empty history (CLS only)
    mask[1, 1:4] = False
    z = torch.randn(N, d)
    with torch.no_grad():
        out = pred(tokens, mask, z)
        # append extra padded tokens with garbage values: output must not change
        tok2 = torch.cat([torch.randn(N, 3, d) * 100, tokens], dim=1)
        mask2 = torch.cat([torch.zeros(N, 3, dtype=torch.bool), mask], dim=1)
        out2 = pred(tok2, mask2, z)
        tok3 = tokens.clone()
        tok3[~mask] = 1e3
        out3 = pred(tok3, mask, z)
    assert out.shape == (N, H, d)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, out2, atol=1e-5) and torch.allclose(out, out3, atol=1e-5)


# ------------------------------------------------------------------ EMA
def test_ema_update_and_eval_lock():
    data = synthetic_data(num_events=200)
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    enc = small_encoder(data.num_nodes, h.edge_dim)
    tgt = make_target_encoder(enc)
    assert all(not p.requires_grad for p in tgt.parameters())
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(torch.randn_like(p))
    before = {k: v.clone() for k, v in tgt.state_dict().items()}
    ema_update(tgt, enc, 1.0)
    assert all(torch.equal(before[k], v) for k, v in tgt.state_dict().items())
    ema_update(tgt, enc, 0.0)
    assert all(torch.equal(enc.state_dict()[k], v) for k, v in tgt.state_dict().items())
    # stays in eval mode, also when a parent module calls .train()
    parent = torch.nn.ModuleDict({"enc": enc, "tgt": tgt})
    parent.train()
    assert enc.training and not tgt.training and not any(m.training for m in tgt.modules())
    out = tgt(h, torch.tensor([0, 1]), torch.tensor([50, 100]))
    assert not out["z"].requires_grad
    assert momentum_at(0, 100, 0.996) == pytest.approx(0.996) and momentum_at(100, 100, 0.996) == pytest.approx(1.0)


# ------------------------------------------------------------------ losses
def test_cosine_loss():
    p = torch.randn(4, 3, 8, requires_grad=True)
    valid = torch.ones(4, 3, dtype=torch.bool)
    assert cosine_loss(p, p.detach() * 2.0, valid).item() == pytest.approx(0.0, abs=1e-6)
    # invalid cells contribute nothing (garbage target there)
    y = p.detach().clone()
    valid[1, 2] = False
    y[1, 2] = -y[1, 2]
    l = cosine_loss(p, y, valid)
    assert l.item() == pytest.approx(0.0, abs=1e-6)
    l.backward()
    assert p.grad[1, 2].abs().sum() == 0
    assert cosine_loss(p, y, torch.zeros_like(valid)).item() == 0.0


def test_infonce_false_negative_masking():
    # 2 anchors x 2 horizons; cells 0 and 2 share partner 7.
    y = torch.eye(4, 4)
    pred = torch.stack([y[0], y[1], y[0], y[3]]).clone()  # cell 2 predicts cell 0's target exactly
    pred[2] = 0.5 * y[0] + 0.5 * y[2]
    partner = torch.tensor([[7, 3], [7, 5]])
    valid = torch.ones(2, 2, dtype=torch.bool)
    tau = 0.1
    l = infonce_loss(pred.view(2, 2, 4), y.view(2, 2, 4), valid, partner, tau)
    # manual: rows of cos-sim / tau, masking (0,2) and (2,0)
    pn = torch.nn.functional.normalize(pred, dim=-1)
    logits = pn @ y.t() / tau
    logits[0, 2] = logits[2, 0] = float("-inf")
    exp = torch.nn.functional.cross_entropy(logits, torch.arange(4))
    assert l.item() == pytest.approx(exp.item(), rel=1e-5)
    unmasked = torch.nn.functional.cross_entropy(pn @ y.t() / tau, torch.arange(4))
    assert l.item() < unmasked.item()
    # invalid horizon contributes nothing: dropping cell 3 == computing on the first 3 cells only
    valid[1, 1] = False
    l3 = infonce_loss(pred.view(2, 2, 4), y.view(2, 2, 4), valid, partner, tau)
    exp3 = torch.nn.functional.cross_entropy(logits[:3, :3], torch.arange(3))
    assert l3.item() == pytest.approx(exp3.item(), rel=1e-5)


# ------------------------------------------------------------------ RankMe
def test_rankme():
    g = torch.Generator().manual_seed(0)
    a = (torch.rand(500, 1, generator=g) + 0.1) @ torch.randn(1, 32, generator=g)
    assert rankme(a) < 1.05
    iso = torch.randn(20000, 32, generator=g)
    assert rankme(iso) > 31.0
    assert embedding_stats(a)["mean_cos"] == pytest.approx(1.0, abs=1e-6)
    assert embedding_stats(iso)["mean_cos"] == pytest.approx(0.0, abs=0.01)


# ------------------------------------------------------------------ end to end
def _pretrain_cfg(extra=()):
    return apply_overrides(
        load_config(BASE_CFG),
        SMALL + ["pretrain.epochs=2", "pretrain.batch_size=50", "pretrain.probe_size=64", "predictor.d_pred=8", "predictor.n_heads=2",
                 "train.epochs=2", "train.batch_size=50", "train.val_max_events=20", "eval.eval_chunk=128", "eval.batch_events=10"]
        + list(extra),
    )


@pytest.mark.parametrize("loss", ["cosine", "infonce"])
def test_pretrain_then_finetune_and_freeze(tmp_path, loss):
    from tgjepa.train.pretrain import pretrain
    from tgjepa.train import supervised as sup

    data = synthetic_data(num_events=400)
    cfg = _pretrain_cfg([f"pretrain.loss={loss}", "pretrain.var_weight=0.1"])
    log = pretrain(cfg, data, run_dir=tmp_path / "pre", progress=False)
    assert log["epochs_run"] == 2
    e = log["epochs"][-1]
    assert all(torch.isfinite(torch.tensor(v)) for v in [e["loss"], e["ctx_rankme"], e["tgt_rankme"]])
    assert 0 < e["valid_frac"]["1"] <= 1 and e["valid_frac"]["8"] <= e["valid_frac"]["1"]
    ckpt_path = tmp_path / "pre" / "ckpt.pt"
    ck = torch.load(ckpt_path, weights_only=False)
    assert {"encoder", "target_encoder", "predictor", "config"} <= set(ck) and ck["completed"] is True and ck["epoch"] == 2
    assert not (tmp_path / "pre" / "ckpt.pt.tmp").exists()
    assert any(not torch.equal(ck["encoder"][k], ck["target_encoder"][k]) for k in ck["encoder"])

    # capture the model the trainer builds (right after loading) and the final one
    built = {}
    orig = sup.load_encoder_weights

    def spy(model, path, key="encoder", **kw):
        info = orig(model, path, key, **kw)
        built["model"] = model
        built["after_load"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return info

    sup.load_encoder_weights = spy
    try:
        for key in ["encoder", "target_encoder"]:
            ft_cfg = _pretrain_cfg([f"init_encoder={ckpt_path.as_posix()}", f"init_encoder_key={key}"])
            ft_log = sup.train_supervised(ft_cfg, data, run_dir=tmp_path / f"ft_{key}", progress=False)
            assert ft_log["pretrain_completed"] is True and ft_log["pretrain_epoch"] == 2 and ft_log["pretrain_seed"] == 0
            saved = json.loads((tmp_path / f"ft_{key}" / "metrics.json").read_text())
            assert (saved["pretrain_completed"], saved["pretrain_epoch"], saved["pretrain_seed"]) == (True, 2, 0)
            for k, v in ck[key].items():
                assert torch.equal(built["after_load"]["encoder." + k], v)
            final = built["model"].encoder.state_dict()
            assert any(not torch.equal(final[k], ck[key][k]) for k in final if final[k].is_floating_point() and ck[key][k].numel() > 2)

        fz_cfg = _pretrain_cfg([f"init_encoder={ckpt_path.as_posix()}", "freeze_encoder=true"])
        sup.train_supervised(fz_cfg, data, run_dir=tmp_path / "frozen", progress=False)
    finally:
        sup.load_encoder_weights = orig
    m = built["model"]
    for k, v in m.encoder.state_dict().items():
        assert torch.equal(v, ck["encoder"][k]), k  # bit-identical after training
    assert any(not torch.equal(v, built["after_load"]["scorer." + k]) for k, v in m.scorer.state_dict().items())
    assert all(not p.requires_grad for p in m.encoder.parameters())
    m.train()
    assert not any(mod.training for mod in m.encoder.modules()) and m.scorer.training


def test_frozen_encoder_not_in_optimizer(tmp_path, monkeypatch):
    from tgjepa.train import supervised as sup

    seen = {}
    orig = torch.optim.Adam

    def spy(params, **kw):
        params = list(params)
        seen["params"] = params
        return orig(params, **kw)

    monkeypatch.setattr(torch.optim, "Adam", spy)
    data = synthetic_data(num_events=300)
    cfg = _pretrain_cfg(["freeze_encoder=true", "train.epochs=1"])
    built = {}
    orig_from = sup.LinkPredModel.from_config

    def from_config(*a, **k):
        built["m"] = orig_from(*a, **k)
        return built["m"]

    monkeypatch.setattr(sup.LinkPredModel, "from_config", from_config)
    sup.train_supervised(cfg, data, run_dir=tmp_path, progress=False)
    enc_ids = {id(p) for p in built["m"].encoder.parameters()}
    assert seen["params"] and not any(id(p) in enc_ids for p in seen["params"])


def test_init_encoder_strict(tmp_path):
    from tgjepa.models.link_model import LinkPredModel
    from tgjepa.train.supervised import load_encoder_weights

    data = synthetic_data(num_events=200)
    cfg = _pretrain_cfg()
    m = LinkPredModel.from_config(cfg, data.num_nodes, 4)
    sd = m.encoder.state_dict()
    torch.save({"encoder": sd, "completed": True, "epoch": 1, "config": cfg}, tmp_path / "ok.pt")
    load_encoder_weights(m, tmp_path / "ok.pt", model_cfg=cfg["model"])
    with pytest.raises(KeyError):
        load_encoder_weights(m, tmp_path / "ok.pt", key="target_encoder")
    bad = dict(sd)
    bad["node_emb.weight"] = torch.zeros(data.num_nodes + 1, sd["node_emb.weight"].shape[1])
    torch.save({"encoder": bad, "completed": True}, tmp_path / "shape.pt")
    with pytest.raises(RuntimeError):
        load_encoder_weights(m, tmp_path / "shape.pt")
    missing = {k: v for k, v in sd.items() if k != "cls"}
    torch.save({"encoder": missing, "completed": True}, tmp_path / "missing.pt")
    with pytest.raises(RuntimeError):
        load_encoder_weights(m, tmp_path / "missing.pt")


def test_init_encoder_incomplete_and_model_mismatch(tmp_path):
    from tgjepa.models.link_model import LinkPredModel
    from tgjepa.train.supervised import load_encoder_weights

    data = synthetic_data(num_events=200)
    cfg = _pretrain_cfg(["seed=3"])
    m = LinkPredModel.from_config(cfg, data.num_nodes, 4)
    sd = m.encoder.state_dict()
    # incomplete: raises; the opt-in flag loads it and reports the fields
    torch.save({"encoder": sd, "completed": False, "epoch": 1, "config": cfg}, tmp_path / "inc.pt")
    with pytest.raises(RuntimeError, match="incomplete"):
        load_encoder_weights(m, tmp_path / "inc.pt", model_cfg=cfg["model"])
    info = load_encoder_weights(m, tmp_path / "inc.pt", model_cfg=cfg["model"], allow_incomplete=True)
    assert info == {"pretrain_completed": False, "pretrain_epoch": 1, "pretrain_seed": 3}
    # no completed key at all (not written by pretrain.py): same rule
    torch.save({"encoder": sd, "config": cfg}, tmp_path / "nokey.pt")
    with pytest.raises(RuntimeError, match="no 'completed'"):
        load_encoder_weights(m, tmp_path / "nokey.pt", model_cfg=cfg["model"])
    assert load_encoder_weights(m, tmp_path / "nokey.pt", model_cfg=cfg["model"], allow_incomplete=True)["pretrain_completed"] is None
    # model-config mismatch with identical tensor shapes (L, dropout): always raises, names every key
    other = apply_overrides(cfg, ["model.L=16", "model.dropout=0.0"])
    torch.save({"encoder": sd, "completed": True, "epoch": 2, "config": other}, tmp_path / "mis.pt")
    for allow in [False, True]:
        with pytest.raises(ValueError) as ei:
            load_encoder_weights(m, tmp_path / "mis.pt", model_cfg=cfg["model"], allow_incomplete=allow)
        assert "L:" in str(ei.value) and "dropout:" in str(ei.value) and "num_heads" not in str(ei.value)


def test_finetune_from_incomplete_pretrain(tmp_path):
    from tgjepa.train.pretrain import pretrain
    from tgjepa.train.supervised import train_supervised

    data = synthetic_data(num_events=300)
    # a time cap of 0 min stops pretraining after epoch 1 of 2 -> completed=false
    log = pretrain(_pretrain_cfg(["pretrain.max_minutes=0", "seed=1"]), data, run_dir=tmp_path / "pre", progress=False)
    assert log["stopped_by_time_budget"] and log["epochs_run"] == 1
    ck = (tmp_path / "pre" / "ckpt.pt").as_posix()
    with pytest.raises(RuntimeError, match="incomplete"):
        train_supervised(_pretrain_cfg([f"init_encoder={ck}", "train.epochs=1"]), data, run_dir=tmp_path / "ft", progress=False)
    ft = train_supervised(_pretrain_cfg([f"init_encoder={ck}", "train.epochs=1", "allow_incomplete_pretrain=true"]),
                          data, run_dir=tmp_path / "ft", progress=False)
    saved = json.loads((tmp_path / "ft" / "metrics.json").read_text())
    assert (saved["pretrain_completed"], saved["pretrain_epoch"], saved["pretrain_seed"]) == (False, 1, 1)
    assert ft["seed"] == 0


def test_defaults_have_no_time_cap():
    cfg = load_config(BASE_CFG)
    assert cfg["train"]["max_minutes"] is None and cfg["pretrain"]["max_minutes"] is None
    assert cfg["allow_incomplete_pretrain"] is False


def test_rerun_removes_stale_outputs(tmp_path, monkeypatch):
    from tgjepa.train import pretrain as pre_mod
    from tgjepa.train import supervised as sup

    data = synthetic_data(num_events=200)
    # pretraining: stale ckpt/metrics gone even though the rerun fails before training starts
    pdir = tmp_path / "pre"
    pdir.mkdir()
    for f in ["ckpt.pt", "metrics.json", "ckpt.pt.tmp"]:
        (pdir / f).write_text("stale")

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(pre_mod, "train_period_cut", boom)
    with pytest.raises(RuntimeError, match="boom"):
        pre_mod.pretrain(_pretrain_cfg(), data, run_dir=pdir, progress=False)
    assert sorted(p.name for p in pdir.iterdir()) == ["config.yaml"]
    # supervised: all result files gone; the rerun fails on a missing init checkpoint
    sdir = tmp_path / "sup"
    sdir.mkdir()
    for f in ["ckpt.pt", "metrics.json", "rr_val.npy", "rr_test.npy", "groups_val.npz", "groups_test.npz", "notes.txt"]:
        (sdir / f).write_text("stale")
    with pytest.raises(FileNotFoundError):
        sup.train_supervised(_pretrain_cfg([f"init_encoder={(tmp_path / 'nope.pt').as_posix()}"]), data, run_dir=sdir, progress=False)
    assert sorted(p.name for p in sdir.iterdir()) == ["config.yaml", "notes.txt"]


def test_infonce_masks_empty_history_pairs():
    # 2 anchors x 2 horizons, all partners distinct; cells 1 and 3 are empty-history targets (identical y).
    tau = 0.1
    g = torch.Generator().manual_seed(0)
    y = torch.randn(4, 6, generator=g)
    y[3] = y[1]
    pred = torch.randn(4, 6, generator=g)
    partner = torch.tensor([[2, 3], [4, 5]])
    valid = torch.ones(2, 2, dtype=torch.bool)
    empty = torch.tensor([[False, True], [False, True]])
    l = infonce_loss(pred.view(2, 2, 6), y.view(2, 2, 6), valid, partner, tau, empty=empty)
    logits = torch.nn.functional.normalize(pred, dim=-1) @ torch.nn.functional.normalize(y, dim=-1).t() / tau
    # hand computation: row i = logsumexp over allowed columns - logit of the positive;
    # rows 1 and 3 must not see each other's (identical) target as a negative
    allowed = {0: [0, 1, 2, 3], 1: [0, 1, 2], 2: [0, 1, 2, 3], 3: [0, 2, 3]}
    hand = sum(torch.logsumexp(logits[i, allowed[i]], 0) - logits[i, i] for i in range(4)) / 4
    assert l.item() == pytest.approx(hand.item(), rel=1e-5)
    # no empty pair (none, or a single empty target) -> exactly the old behaviour
    unmasked = torch.nn.functional.cross_entropy(logits, torch.arange(4))
    assert l.item() < unmasked.item()
    for e in [None, torch.zeros(2, 2, dtype=torch.bool), torch.tensor([[False, True], [False, False]])]:
        le = infonce_loss(pred.view(2, 2, 6), y.view(2, 2, 6), valid, partner, tau, empty=e)
        assert le.item() == pytest.approx(unmasked.item(), rel=1e-6)
    # invalid cells are dropped before masking: cell 1 invalid -> only cell 3 empty -> no masking
    v2 = valid.clone()
    v2[0, 1] = False
    l2 = infonce_loss(pred.view(2, 2, 6), y.view(2, 2, 6), v2, partner, tau, empty=empty)
    keep = [0, 2, 3]
    assert l2.item() == pytest.approx(torch.nn.functional.cross_entropy(logits[keep][:, keep], torch.arange(3)).item(), rel=1e-5)


def test_empty_history_targets_identical():
    """Premise of the empty-history mask: different partners with no past events give the same target z."""
    data = synthetic_data(num_events=300)
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    enc = make_target_encoder(small_encoder(data.num_nodes, h.edge_dim))
    nodes = torch.arange(5)
    times = torch.full_like(nodes, int(data.t.min()))
    assert bool((h.num_past_events(nodes, times) == 0).all())
    z = enc(h, nodes, times)["z"]
    assert torch.equal(z[0], z[1]) and torch.equal(z[0], z[4])


def test_use_edge_feat_false_drops_edge_features(tmp_path):
    """use_edge_feat: false -> neither pretraining nor fine-tuning sees edge features, and a fine-tune loads the
    matching pretraining checkpoint strictly; the default keeps them."""
    import tgjepa.train.supervised as sup
    from tgjepa.data.datasets import edge_features_for
    from tgjepa.train.pretrain import pretrain

    data = synthetic_data(num_events=300, edge_dim=4)
    assert edge_features_for({}, data) is data.edge_feat
    assert edge_features_for({"use_edge_feat": False}, data) is None
    pcfg = _pretrain_cfg(["use_edge_feat=false", "pretrain.epochs=1"])
    pretrain(pcfg, data, run_dir=tmp_path / "pre", progress=False)
    ck = torch.load(tmp_path / "pre" / "ckpt.pt", weights_only=False)
    m = pcfg["model"]
    assert ck["encoder"]["in_proj.weight"].shape[1] == m["id_dim"] + m["d_time"] + m["role_dim"]  # no edge columns
    ft = sup.train_supervised(
        _pretrain_cfg(["use_edge_feat=false", f"init_encoder={(tmp_path / 'pre' / 'ckpt.pt').as_posix()}", "train.epochs=1"]),
        data, run_dir=tmp_path / "ft", progress=False)
    assert ft["pretrain_completed"] is True
    ck2 = torch.load(tmp_path / "ft" / "ckpt.pt", weights_only=False)
    assert ck2["encoder"]["in_proj.weight"].shape[1] == m["id_dim"] + m["d_time"] + m["role_dim"]
    sup.train_supervised(_pretrain_cfg(["train.epochs=1"]), data, run_dir=tmp_path / "with", progress=False)
    ck3 = torch.load(tmp_path / "with" / "ckpt.pt", weights_only=False)
    assert ck3["encoder"]["in_proj.weight"].shape[1] == m["id_dim"] + 4 + m["d_time"] + m["role_dim"]
