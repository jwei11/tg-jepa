"""Unit tests for analyze_entropy.py on tiny synthetic data. Run from the repo root:
  PYTHONPATH=. python -m pytest -q submission/claim2_entropy/test_analyze_entropy.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_entropy as AE  # noqa: E402


def test_train_entropy_matches_definition():
    # node 0: partners 5,5,6 -> H = -(2/3 ln 2/3 + 1/3 ln 1/3); node 1: one partner -> 0; node 2: none -> NaN
    src = np.array([0, 0, 1, 0, 2])
    dst = np.array([5, 5, 6, 6, 7])
    train = np.array([True, True, True, True, False])
    H, n = AE.train_entropy(src, dst, train, 8)
    assert n[0] == 3 and n[1] == 1 and n[2] == 0
    assert math.isclose(H[0], AE._entropy_from_counts(np.array([2.0, 1.0])), rel_tol=1e-12)
    assert H[1] == 0.0 and np.isnan(H[2])


def test_before_entropy_strictly_earlier_and_ties():
    # events (u, v, t); queries are every event; same-time events must not see each other
    src = np.array([0, 0, 0, 0, 0])
    dst = np.array([5, 6, 6, 7, 5])
    t = np.array([1, 2, 2, 3, 3])
    H, n = AE.before_entropy(src, dst, t, np.arange(5))
    assert list(n) == [0, 1, 1, 3, 3]
    assert np.isnan(H[0]) and H[1] == 0.0 and H[2] == 0.0
    want = AE._entropy_from_counts(np.array([1.0, 2.0]))  # {5:1, 6:2} before t=3
    assert math.isclose(H[3], want) and math.isclose(H[4], want)


def test_before_entropy_brute_force():
    rng = np.random.default_rng(1)
    E = 300
    src = rng.integers(0, 6, E)
    dst = rng.integers(6, 15, E)
    t = np.sort(rng.integers(0, 60, E))
    idx = np.arange(100, 300, 7)
    H, n = AE.before_entropy(src, dst, t, idx)
    for j, i in enumerate(idx):
        m = (src == src[i]) & (t < t[i])
        assert n[j] == m.sum()
        if m.sum():
            _, c = np.unique(dst[m], return_counts=True)
            assert math.isclose(H[j], AE._entropy_from_counts(c.astype(float)), abs_tol=1e-9)


def test_num_past_and_repeated_match_repo_code():
    import torch

    from tgjepa.data.groups import pair_repeated as pr_torch
    from tgjepa.data.history import HistoryIndex

    rng = np.random.default_rng(2)
    E = 400
    src = rng.integers(0, 10, E)
    dst = rng.integers(10, 25, E)
    t = np.sort(rng.integers(0, 80, E))
    idx = np.arange(E)
    hist = HistoryIndex(torch.from_numpy(src), torch.from_numpy(dst), torch.from_numpy(t), 25, None)
    ref = hist.num_past_events(torch.from_numpy(src), torch.from_numpy(t)).cpu().numpy()
    assert np.array_equal(AE.num_past_either_role(src, dst, t, idx), ref)
    rep = pr_torch(torch.from_numpy(src), torch.from_numpy(dst), torch.from_numpy(t), 25).numpy()
    assert np.array_equal(AE.pair_repeated(src, dst, t), rep)


def test_boot_ols_single_full_block_equals_ols():
    rng = np.random.default_rng(3)
    n = 50
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    y = rng.normal(size=n)
    mask = rng.random(n) < 0.8
    starts = np.zeros((1, 1), dtype=np.int64)  # one block of n events starting at 0 = the sample itself
    b = AE.boot_ols(X, y, mask, starts, block=n)[0]
    assert np.allclose(b, AE.ols(X[mask], y[mask]))


def test_quintile_bins_ties_go_up_and_exclude_mask():
    x = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 9.0])
    mask = np.ones_like(x, dtype=bool)
    mask[-1] = False
    b, edges = AE.quintile_bins(x, mask)
    assert b[-1] == -1
    assert set(b[:6]) == {int(np.searchsorted(edges, 0.0, side="right"))}


def test_holm_and_verdict():
    h = AE.holm({"a": 0.01, "b": 0.04})
    assert math.isclose(h["a"], 0.02) and math.isclose(h["b"], 0.04)
    assert AE.verdict(-2, -1, -2, -1) == "supported"
    assert AE.verdict(-2, -1, -2, 1) == "not robust"
    assert AE.verdict(-2, 1, -2, 1) == "no effect"
    assert AE.verdict(-2, 1, 0.1, 1) == "refuted (opposite sign)"
    assert AE.verdict(float("nan"), float("nan"), -2, -1).startswith("indeterminate")


def _write_run(sd: Path, split_data: dict, seed: int):
    sd.mkdir(parents=True)
    m = {"epochs": [{"epoch": 1, "val_n": int(split_data["val"]["sel"].sum())}]}
    for split, s in split_data.items():
        rr = s["rr"][seed]
        g = s["groups"]
        m[split] = {"mrr": float(rr.mean()), "n": int(rr.size)}
        for k in ("repeated", "new", "low_history"):
            m[split][f"mrr_{k}"] = float(rr[g[k]].mean()) if g[k].any() else None
            m[split][f"n_{k}"] = int(g[k].sum())
        np.save(sd / f"rr_{split}.npy", rr)
        extra = {"selection": s["sel"]} if split == "val" else {}
        np.savez(sd / f"groups_{split}.npz", event_idx=s["event_idx"], t=s["t"], **g, **extra)
    (sd / "metrics.json").write_text(json.dumps(m))
    (sd / "config.yaml").write_text("groups:\n  low_history_threshold: 5\n")


def test_end_to_end_known_slope(tmp_path):
    """Fake TGB csv + fake A/B run dirs where rr_B - rr_A = -0.05 * H_train(u) exactly: slope must be -0.05."""
    rng = np.random.default_rng(4)
    E = 3000
    u = rng.integers(0, 30, E)
    # node-dependent partner variety: node k draws from k+1 partners
    v = np.array([rng.integers(0, k + 1) for k in u])
    t = np.sort(rng.integers(0, 10_000, E))
    data_root = tmp_path / "data"
    data_root.mkdir()
    with open(data_root / "tgbl-uci_edgelist.csv", "w") as f:
        f.write("u,i,ts,label,idx\n")
        for a, b, c in zip(u, v, t):
            f.write(f"{a},{b},{c},0,0\n")
    ev = AE.load_events_csv("tgbl-uci", data_root)
    src, dst, tt = ev["src"], ev["dst"], ev["t"]
    N = int(max(src.max(), dst.max())) + 1
    H, n = AE.train_entropy(src, dst, ev["masks"]["train"], N)
    rep = AE.pair_repeated(src, dst, tt)
    split_data = {}
    for split in ("val", "test"):
        idx = np.nonzero(ev["masks"][split])[0]
        h = np.nan_to_num(H[src[idx]])
        rr_a = rng.uniform(0.2, 0.6, (5, idx.size))
        rr_b = rr_a - 0.05 * h  # exact effect, same for every seed
        npast = AE.num_past_either_role(src, dst, tt, idx)
        groups = {"repeated": rep[idx], "new": ~rep[idx], "low_history": npast < 5}
        sel = np.zeros(idx.size, dtype=bool)
        sel[::10] = True
        split_data[split] = {"rr": {"A": rr_a, "B": rr_b}, "groups": groups, "event_idx": idx, "t": tt[idx], "sel": sel}
    runs = tmp_path / "runs" / "tgbl-uci"
    for setup, key in (("A_scratch", "A"), ("B_jepa_ft", "B")):
        for k, seed in enumerate(range(5, 10)):
            sd_split = {s: {**d, "rr": d["rr"][key]} for s, d in split_data.items()}
            _write_run(runs / setup / f"seed{seed}", sd_split, k)
    out = tmp_path / "out"
    AE.main(["--runs-root", str(tmp_path / "runs"), "--data-root", str(data_root), "--datasets", "tgbl-uci",
             "--seeds", "5", "6", "7", "8", "9", "--out", str(out), "--n-resamples", "200", "--label", "TEST"])
    res = json.loads((out / "claim2_entropy.json").read_text())["results"][0]["splits"]
    for split in ("test", "val"):
        e = res[split]["entropy"]["train"]
        assert e["slope"]["estimate"] == pytest.approx(-0.05, abs=1e-9)
        assert e["controlled"]["estimate"] == pytest.approx(-0.05, abs=1e-9)
        assert e["slope"]["t_mean"] == pytest.approx(-0.05, abs=1e-9)
        assert e["slope"]["boot_lo"] == pytest.approx(-0.05, abs=1e-9)
    assert res["val"]["entropy"]["train"]["n_used"] < res["test"]["n_events"] + res["val"]["n_events"]
    assert (out / "tgbl-uci_test_train_entropy.png").exists()
