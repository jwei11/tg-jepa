"""Three-hop path features (tgjepa/models/paths.py, FOLLOWUPS.md section 5) against a plain-Python reference."""
import math

import pytest
import torch

from tgjepa.data.history import HistoryIndex
from tgjepa.models.link_model import LinkPredModel
from tgjepa.models.paths import path_features
from tgjepa.models.scorer import LinkScorer
from tgjepa.utils.config import apply_overrides, load_config

from test_models import BASE_CFG, _smoke


def random_graph(n_nodes=12, n_events=150, n_times=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, n_nodes, (n_events,), generator=g)
    dst = torch.randint(0, n_nodes, (n_events,), generator=g)
    dst = torch.where(dst == src, (dst + 1) % n_nodes, dst)  # no self-loops
    t = torch.sort(torch.randint(0, n_times, (n_events,), generator=g)).values  # many shared timestamps
    return src, dst, t


def last_k(events, node, t, K):
    """Neighbors of the K most recent events of `node` strictly before t, in HistoryIndex's order."""
    rows = []
    for i, (s, d, te) in enumerate(events):
        if te < t:
            if s == node:
                rows.append((te, i, 0, d))
            if d == node:
                rows.append((te, i, 1, s))
    rows.sort()
    return [r[3] for r in rows[-K:]] if K > 0 else []


def reference(events, u, v, t, K):
    c, r = 0, 0.0
    for p in last_k(events, u, t, K):
        hp = last_k(events, p, t, K)
        for w in hp:
            if w == u:
                continue
            hw = last_k(events, w, t, K)
            for x in hw:
                if x == v:
                    c += 1
                    r += 1.0 / (len(hp) * len(hw))
    return [math.log1p(c), r, float(c > 0)]


@pytest.mark.parametrize("K,src_chunk", [(1, 64), (3, 2), (5, 1), (8, 64)])
def test_path_features_match_reference(K, src_chunk):
    src, dst, t = random_graph()
    h = HistoryIndex(src, dst, t, 12)
    events = list(zip(src.tolist(), dst.tolist(), t.tolist()))
    g = torch.Generator().manual_seed(1)
    P = 60
    u = torch.randint(0, 12, (P,), generator=g)
    v = torch.randint(0, 12, (P,), generator=g)
    tq = torch.randint(0, 45, (P,), generator=g)
    u[:20], tq[:20] = u[0], tq[0]  # many pairs share a source: the eval case
    got = path_features(h, u, v, tq, K, src_chunk=src_chunk)
    exp = torch.tensor([reference(events, *map(int, x), K) for x in zip(u, v, tq)], dtype=torch.float32)
    assert torch.allclose(got, exp, atol=1e-5), (got - exp).abs().max()
    assert exp[:, 2].sum() > 0 and (exp[:, 2] == 0).any()  # the test covers both cases


def test_only_strictly_earlier_events_count():
    # 0 -> 1 at t=1, 2 -> 1 at t=2, 2 -> 3 at t=5: the walk 0 -> 1 -> 2 -> 3 exists only for t > 5
    src, dst, t = torch.tensor([0, 2, 2]), torch.tensor([1, 1, 3]), torch.tensor([1, 2, 5])
    h = HistoryIndex(src, dst, t, 4)
    q = lambda tt: path_features(h, torch.tensor([0]), torch.tensor([3]), torch.tensor([tt]), 4)[0]
    assert q(5).tolist() == [0.0, 0.0, 0.0]  # the t=5 event is not visible at t=5
    assert q(6).tolist() == pytest.approx([math.log1p(1), 1.0 / (2 * 2), 1.0])


def test_walks_back_through_the_source_are_excluded():
    # 0 -> 1 at t=1 only: the walk 0 -> 1 -> 0 -> 1 would end at 1 but goes through the source
    h = HistoryIndex(torch.tensor([0]), torch.tensor([1]), torch.tensor([1]), 2)
    assert path_features(h, torch.tensor([0]), torch.tensor([1]), torch.tensor([9]), 4)[0, 0] == 0


def test_default_scorer_unchanged_and_path_dims():
    cfg = load_config(BASE_CFG)
    assert cfg["scorer"]["path_feats"] is False
    m = LinkPredModel.from_config(cfg, num_nodes=10, edge_dim=0)
    d = cfg["model"]["d"]
    assert m.scorer.fc1.weight.shape == (cfg["scorer"]["hidden"], 2 * d)
    m_pf = LinkPredModel.from_config(apply_overrides(cfg, ["scorer.pair_feats=true", "scorer.path_feats=true"]), 10, 0)
    assert m_pf.scorer.fc1.weight.shape == (cfg["scorer"]["hidden"], 2 * d + 6)
    # with both off, forward ignores extra arguments exactly as before
    s = LinkScorer(4, 8)
    z = torch.randn(3, 4)
    assert torch.equal(s(z, z), s(z, z, None, None))


def test_path_L_override():
    src, dst, t = random_graph()
    h = HistoryIndex(src, dst, t, 12)
    cfg = apply_overrides(load_config(BASE_CFG), ["model.L=8", "scorer.path_feats=true", "scorer.path_L=3"])
    m = LinkPredModel.from_config(cfg, 12, 0)
    u, v, tq = torch.tensor([0, 1]), torch.tensor([2, 3]), torch.tensor([40, 40])
    assert torch.equal(m._paths(h, u, v, tq), path_features(h, u, v, tq, 3))


def test_path_L_zero_means_zero_hops_not_the_default():
    src, dst, t = random_graph()
    h = HistoryIndex(src, dst, t, 12)
    m = LinkPredModel.from_config(apply_overrides(load_config(BASE_CFG), ["scorer.path_feats=true", "scorer.path_L=0"]),
                                  12, 0)
    assert m._paths(h, src[:5], dst[:5], t[:5] + 50).abs().sum() == 0


def test_training_pairs_together_equal_separately():
    """supervised.py computes positive and negative pairs in one call; per-pair features must not depend on that."""
    src, dst, t = random_graph()
    h = HistoryIndex(src, dst, t, 12)
    u, v, n, tq = src[:30], dst[:30], dst[30:60], t[:30] + 1
    both = path_features(h, torch.cat([u, u]), torch.cat([v, n]), torch.cat([tq, tq]), 4)
    assert torch.equal(both, torch.cat([path_features(h, u, v, tq, 4), path_features(h, u, n, tq, 4)]))


def test_end_to_end_smoke_with_path_features_cpu():
    _smoke(False, "cpu", ["scorer.path_feats=true"])
    _smoke(True, "cpu", ["scorer.path_feats=true"])
