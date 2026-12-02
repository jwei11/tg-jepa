import numpy as np
import torch

from tgjepa.data.groups import compute_groups
from tgjepa.data.history import HistoryIndex
from tgjepa.eval.ranking import reciprocal_ranks
from tgjepa.models.edgebank import EdgeBank


def test_groups_brute_force():
    g = torch.Generator().manual_seed(0)
    E, N = 400, 15
    src = torch.randint(0, N, (E,), generator=g)
    dst = torch.randint(0, N, (E,), generator=g)
    t = torch.sort(torch.randint(0, 60, (E,), generator=g)).values
    h = HistoryIndex(src, dst, t, N)
    gr = compute_groups(src, dst, t, N, h, low_history_threshold=5)
    for i in range(E):
        u, v, ti = int(src[i]), int(dst[i]), int(t[i])
        rep = any(
            {int(src[j]), int(dst[j])} == {u, v} and int(t[j]) < ti for j in range(E)
        )
        n_past = sum(1 for j in range(E) if int(t[j]) < ti for x in (int(src[j]), int(dst[j])) if x == u)
        assert bool(gr["repeated"][i]) == rep
        assert bool(gr["new"][i]) == (not rep)
        assert bool(gr["low_history"][i]) == (n_past < 5)


def test_ranking_matches_tgb_evaluator():
    from tgb.linkproppred.evaluate import Evaluator

    rng = np.random.default_rng(0)
    B, K = 500, 50
    # coarse integer scores -> many ties between positive and negatives
    pos = rng.integers(0, 5, B).astype(np.float32)
    neg = rng.integers(0, 5, (B, K)).astype(np.float32)
    ours = reciprocal_ranks(torch.from_numpy(pos), torch.from_numpy(neg)).numpy()
    ev = Evaluator(name="tgbl-wiki")
    ref = ev.eval({"y_pred_pos": pos, "y_pred_neg": neg, "eval_metric": ["mrr"]})["mrr"]
    assert abs(float(ours.mean()) - float(ref)) < 1e-6
    # per-event check against the formula
    for b in range(20):
        rank = 1 + (neg[b] > pos[b]).sum() + 0.5 * (neg[b] == pos[b]).sum()
        assert abs(ours[b] - 1 / rank) < 1e-7
    # continuous scores
    pos = rng.normal(size=B).astype(np.float32)
    neg = rng.normal(size=(B, K)).astype(np.float32)
    ours = reciprocal_ranks(torch.from_numpy(pos), torch.from_numpy(neg)).mean().item()
    ref = ev.eval({"y_pred_pos": pos, "y_pred_neg": neg, "eval_metric": ["mrr"]})["mrr"]
    assert abs(ours - float(ref)) < 1e-6


def test_ranking_mask_ignores_padding():
    pos = torch.tensor([1.0])
    neg = torch.tensor([[2.0, 1.0, 5.0, 5.0]])
    mask = torch.tensor([[True, True, False, False]])
    rr = reciprocal_ranks(pos, neg, mask)
    assert abs(rr.item() - 1 / 2.5) < 1e-7


def test_edgebank_hand_built():
    # events: (0->1 @1), (0->2 @3), (1->0 @3), (0->1 @10), (2->3 @20)
    src = torch.tensor([0, 0, 1, 0, 2])
    dst = torch.tensor([1, 2, 0, 1, 3])
    t = torch.tensor([1, 3, 3, 10, 20])
    eb = EdgeBank(src, dst, t, 4, mode="unlimited")
    q_src = torch.tensor([0, 0, 0, 1, 0, 2, 0])
    q_t = torch.tensor([1, 2, 3, 4, 4, 20, 30])
    cand = torch.tensor([[1, 2], [1, 2], [2, 1], [0, 2], [3, 2], [3, 3], [1, 0]])
    s = eb.score(q_src, cand, q_t)
    expected = torch.tensor(
        [[0, 0], [1, 0], [0, 1], [1, 0], [0, 1], [0, 0], [1, 0]], dtype=torch.float
    )  # strict: same-time (0->2 @3) unseen at t=3; directed: (0,0)/(1->0) not (0->1)
    assert torch.equal(s, expected)

    # time window: window 5, cur_t = latest event time strictly before the query time
    eb = EdgeBank(src, dst, t, 4, mode="tw", window=5)
    s = eb.score(torch.tensor([0, 0, 0]), torch.tensor([[1, 2], [1, 2], [1, 2]]), torch.tensor([9, 15, 25]))
    # t=9: cur_t=3, 0->1 last@1 >= -2 yes; 0->2 last@3 yes
    # t=15: cur_t=10, 0->1 last@10 >= 5 yes; 0->2 last@3 < 5 no
    # t=25: cur_t=20, 0->1 last@10 < 15 no
    assert s.tolist() == [[1, 1], [1, 0], [0, 0]]


def test_edgebank_window_matches_tgb_formula():
    train_t = torch.tensor([0, 50, 100])
    w = EdgeBank.tgb_window(train_t, 0.15)
    assert abs(w - 15.0) < 1e-9


# ------------------------------------------------------------------ scripts/edgebank_tgb_reference.py (HANDOFF 3.1.5)
def _edgebank_reference_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "edgebank_tgb_reference.py"
    spec = importlib.util.spec_from_file_location("edgebank_tgb_reference_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_edgebank_reference_tgb_name():
    import pytest

    mod = _edgebank_reference_script()
    assert mod.tgb_name("tgbl-wiki-v2") == "tgbl-wiki"
    assert mod.tgb_name("tgbl-uci") == "tgbl-uci"
    for bad in ["GoogleLocal", None]:
        with pytest.raises(SystemExit, match="py-tgb"):
            mod.tgb_name(bad)


def test_edgebank_reference_refuses_googlelocal_before_loading(monkeypatch):
    import sys
    from pathlib import Path

    import pytest

    mod = _edgebank_reference_script()

    def no_load(*a, **k):
        raise AssertionError("loaded data for a non-py-tgb dataset")

    monkeypatch.setattr(mod, "load_dataset", no_load)
    cfg = Path(__file__).resolve().parents[1] / "configs" / "googlelocal.yaml"
    monkeypatch.setattr(sys, "argv", ["edgebank_tgb_reference.py", "--config", str(cfg)])
    with pytest.raises(SystemExit, match="GoogleLocal"):
        mod.main()


def test_tgb_evaluator_uci_name_same_mrr_as_wiki():
    """Evaluator(name=...) only selects the metric; tgbl-uci builds offline and ranks exactly like tgbl-wiki."""
    from tgb.linkproppred.evaluate import Evaluator

    rng = np.random.default_rng(1)
    B, K = 300, 20
    pos = rng.integers(0, 4, B).astype(np.float32)  # ties
    neg = rng.integers(0, 4, (B, K)).astype(np.float32)
    uci, wiki = Evaluator(name="tgbl-uci"), Evaluator(name="tgbl-wiki")
    inp = {"y_pred_pos": pos, "y_pred_neg": neg, "eval_metric": ["mrr"]}
    assert uci.eval(dict(inp))["mrr"] == wiki.eval(dict(inp))["mrr"]
    # per-event call as in the script: 0/1 EdgeBank scores, 1-d negatives
    for i in range(20):
        y = (rng.random(K + 1) < 0.5).astype(float)
        one = {"y_pred_pos": np.array([y[0]]), "y_pred_neg": np.array(y[1:]), "eval_metric": ["mrr"]}
        assert uci.eval(dict(one))["mrr"] == wiki.eval(dict(one))["mrr"]
