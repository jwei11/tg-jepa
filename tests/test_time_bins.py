import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "time_bins.py"


def _load():
    spec = importlib.util.spec_from_file_location("time_bins_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tb = _load()


def _gm(rr, g):
    out = {"mrr": float(np.mean(rr)), "n": int(rr.size)}
    for k in ("repeated", "new", "low_history"):
        out[f"mrr_{k}"] = float(np.mean(rr[g[k]])) if g[k].any() else float("nan")
        out[f"n_{k}"] = int(g[k].sum())
    return out


def _write(root, setup, seed, split, rr, g, t, selection=None, trained=True):
    d = Path(root) / "ds" / setup / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    m = {"seed": seed, split: {**_gm(rr, g), "full_split": True}}
    if trained:
        m["epochs"] = [{"epoch": 1, "val_n": int(selection.sum()) if selection is not None else 2000}]
    arrays = dict(g, t=t)
    if selection is not None:
        arrays["selection"] = selection
    (d / "metrics.json").write_text(json.dumps(m))
    np.save(d / f"rr_{split}.npy", rr)
    np.savez(d / f"groups_{split}.npz", **arrays)


def _data(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    rep = rng.random(n) < 0.6
    g = {"event_idx": np.arange(n), "repeated": rep, "new": ~rep, "low_history": rng.random(n) < 0.2}
    t = np.sort(rng.integers(0, 10**6, n)).astype(np.int64)
    return g, t


def test_bins_known_answer(tmp_path):
    n = 5000
    g, t = _data(n)
    shift = 0.01 * (np.arange(n) // 500)  # bin b (500 events each) has X - Y = 0.01 * b
    rng = np.random.default_rng(1)
    for k in (0, 1, 2):
        y = rng.uniform(0.1, 0.8, n)
        _write(tmp_path, "A_scratch", k, "test", y, g, t)
        _write(tmp_path, "B_jepa_ft", k, "test", y + shift, g, t)
    pair = tb.st.load_pair(tmp_path, "ds", "test", "B_jepa_ft", "A_scratch", check_commit=False)
    res = tb.time_bins(pair, 10)
    assert res["view"] == "all" and len(res["bins"]) == 10
    for b in res["bins"]:
        assert b["n_events_bin"] == 500 and b["t_lo"] == int(t[b["pos_lo"]]) and b["t_hi"] == int(t[b["pos_hi"] - 1])
        for gname, r in b["groups"].items():
            c = 0.01 * b["bin"]
            assert r["diff"] == pytest.approx(c, abs=1e-12)
            assert r["boot_lo"] == pytest.approx(c, abs=1e-10) and r["boot_hi"] == pytest.approx(c, abs=1e-10)
            assert r["boot_p"] == (1.0 if b["bin"] == 0 else pytest.approx(2 / 10001))
            assert r["n_blocks"] == 1 and r["few_blocks"]
    md = tb.bins_table(res)
    assert "time range" in md and "#### low_history" in md and "| 10 |" in md


def test_val_bins_use_events_outside_selection(tmp_path):
    n = 3000
    g, t = _data(n)
    sel = np.zeros(n, bool)
    sel[::7] = True
    rng = np.random.default_rng(2)
    for k in (0, 1):
        y = rng.uniform(0.1, 0.8, n)
        _write(tmp_path, "A_scratch", k, "val", y, g, t, selection=sel)
        _write(tmp_path, "B_jepa_ft", k, "val", y + np.where(sel, 0.3, 0.02), g, t, selection=sel)
        _write(tmp_path, "edgebank_tw", k, "val", y, g, t, trained=False)
    pair = tb.st.load_pair(tmp_path, "ds", "val", "B_jepa_ft", "A_scratch", check_commit=False)
    res = tb.time_bins(pair, 10)
    assert res["view"] == "excl_selection" and any("outside the early-stopping subsample" in s for s in res["notes"])
    for b in res["bins"]:
        sl = slice(b["pos_lo"], b["pos_hi"])
        assert b["n_selection_excluded"] == int(sel[sl].sum())
        assert b["groups"]["overall"]["n_events"] == int((~sel[sl]).sum())
        assert b["groups"]["overall"]["diff"] == pytest.approx(0.02, abs=1e-12)
    assert "only events outside the early-stopping subsample" in tb.bins_table(res)
    pair = tb.st.load_pair(tmp_path, "ds", "val", "B_jepa_ft", "edgebank_tw", check_commit=False)
    with pytest.raises(tb.st.CheckError, match="no selection"):
        tb.time_bins(pair, 10)


def test_cli(tmp_path, capsys):
    n = 1000
    g, t = _data(n)
    rng = np.random.default_rng(3)
    for k in (0, 1):
        y = rng.uniform(0.1, 0.8, n)
        _write(tmp_path, "A_scratch", k, "test", y, g, t)
        _write(tmp_path, "B_jepa_ft", k, "test", y + rng.normal(0, 0.01, n), g, t)
    out = tmp_path / "bins.json"
    tb.main(["--runs", str(tmp_path), "--dataset", "ds", "--no-commit-check", "--bins", "4", "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["kind"] == "time_bins" and r["n_bins"] == 4 and [b["n_events_bin"] for b in r["bins"]] == [250] * 4
    assert "exploratory" in capsys.readouterr().out
