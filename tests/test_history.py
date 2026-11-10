import copy

import pytest
import torch

from tgjepa.data.history import HistoryIndex


def random_stream(n_nodes=20, n_events=300, t_max=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, n_nodes, (n_events,), generator=g)
    dst = torch.randint(0, n_nodes, (n_events,), generator=g)
    t = torch.sort(torch.randint(0, t_max, (n_events,), generator=g)).values  # many duplicate times
    return src, dst, t


def brute_force(src, dst, t, node, time, L):
    """L most recent strictly-earlier events of node (either role), most recent last."""
    evs = []
    for i in range(len(src)):
        if t[i] >= time:
            continue
        if src[i] == node:
            evs.append((int(t[i]), i, 0, int(dst[i])))
        if dst[i] == node:
            evs.append((int(t[i]), i, 1, int(src[i])))
    evs.sort()  # by time, then edge idx, then role
    return evs[-L:] if L > 0 else []


@pytest.mark.parametrize("L", [1, 4, 16, 400])
def test_query_matches_brute_force(L):
    src, dst, t = random_stream()
    h = HistoryIndex(src, dst, t, 20)
    nodes = torch.randint(0, 20, (200,), generator=torch.Generator().manual_seed(1))
    times = torch.randint(-2, 55, (200,), generator=torch.Generator().manual_seed(2))
    nbr, dt, eidx, role, valid = h.query(nodes, times, L)
    npast = h.num_past_events(nodes, times)
    for r in range(200):
        bf = brute_force(src, dst, t, int(nodes[r]), int(times[r]), L)
        k = len(bf)
        assert int(valid[r].sum()) == k
        assert not valid[r, : L - k].any() and valid[r, L - k :].all()  # left-padded
        got = list(zip(eidx[r, L - k :].tolist(), role[r, L - k :].tolist(), nbr[r, L - k :].tolist(), dt[r, L - k :].tolist()))
        exp = [(i, ro, nb, int(times[r]) - tt) for (tt, i, ro, nb) in bf]
        assert got == exp
        full = brute_force(src, dst, t, int(nodes[r]), int(times[r]), 10**9)
        assert int(npast[r]) == len(full)
        # padding filled with zeros
        assert (nbr[r, : L - k] == 0).all() and (dt[r, : L - k] == 0).all()


def test_no_leakage():
    src, dst, t = random_stream(seed=3)
    h = HistoryIndex(src, dst, t, 20)
    L = 64
    for nodes in (src, dst):
        nbr, dt, eidx, role, valid = h.query(nodes, t, L)
        # the event itself and same-time events must never be visible
        assert (dt[valid] > 0).all()
        ev_times = t[eidx]
        assert (ev_times[valid] < t.unsqueeze(1).expand_as(eidx)[valid]).all()
        own = eidx == torch.arange(len(src)).unsqueeze(1)
        assert not (own & valid).any()


def test_empty_history_and_unknown_node():
    src = torch.tensor([0, 1, 2])
    dst = torch.tensor([1, 2, 3])
    t = torch.tensor([5, 5, 7])
    h = HistoryIndex(src, dst, t, 6)
    nbr, dt, eidx, role, valid = h.query(torch.tensor([0, 1, 5, 3, 2]), torch.tensor([5, 5, 100, 7, 6]), 4)
    assert not valid[0].any() and not valid[1].any()  # same-time events invisible
    assert not valid[2].any()  # node with no events at all
    assert not valid[3].any()
    assert valid[4].sum() == 1 and nbr[4, -1] == 1 and role[4, -1] == 1  # node 2 at t=6 sees (1,2,5)
    assert h.num_past_events(torch.tensor([2]), torch.tensor([100])).item() == 2


def test_L_larger_than_history():
    src, dst, t = torch.tensor([0, 0]), torch.tensor([1, 2]), torch.tensor([1, 2])
    h = HistoryIndex(src, dst, t, 3)
    nbr, dt, eidx, role, valid = h.query(torch.tensor([0]), torch.tensor([10]), 8)
    assert valid[0].tolist() == [False] * 6 + [True, True]
    assert nbr[0, -2:].tolist() == [1, 2] and dt[0, -2:].tolist() == [9, 8]


def test_deepcopy_shares_index():
    src, dst, t = random_stream()
    h = HistoryIndex(src, dst, t, 20)
    holder = {"h": h}
    assert copy.deepcopy(holder)["h"] is h


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
def test_gpu_matches_cpu():
    src, dst, t = random_stream()
    h = HistoryIndex(src, dst, t, 20)
    nodes, times = torch.randint(0, 20, (100,)), torch.randint(0, 50, (100,))
    a = h.query(nodes, times, 8)
    h.to("cuda")
    b = h.query(nodes.cuda(), times.cuda(), 8)
    for x, y in zip(a, b):
        assert torch.equal(x, y.cpu())
