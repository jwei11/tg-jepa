import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "stats.py"
GROUPS = ["overall", "repeated", "new", "low_history"]


def _load():
    spec = importlib.util.spec_from_file_location("stats_script_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load()


def _gm(rr, g):
    out = {"mrr": float(np.mean(rr)) if rr.size else float("nan"), "n": int(rr.size)}
    for k in ("repeated", "new", "low_history"):
        out[f"mrr_{k}"] = float(np.mean(rr[g[k]])) if g[k].any() else float("nan")
        out[f"n_{k}"] = int(g[k].sum())
    return out


def make_groups(n, seed=0, repeated_frac=0.7):
    rng = np.random.default_rng(seed)
    rep = rng.random(n) < repeated_frac
    return {"event_idx": np.arange(1000, 1000 + n), "repeated": rep, "new": ~rep, "low_history": rng.random(n) < 0.15}


def write_run(root, setup, seed, split, rr, groups, ds="ds", trained=True, selection=None, store_selection=True,
              t=None, val_n=None, excl_metrics=True, config=None):
    d = Path(root) / ds / setup / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    mf = d / "metrics.json"
    m = json.loads(mf.read_text()) if mf.exists() else {"seed": seed, "setup_name": setup}
    m[split] = {**_gm(rr, groups), "full_split": True}
    if trained:
        m["epochs"] = [{"epoch": 1, "val_n": val_n if val_n is not None else
                        (int(selection.sum()) if selection is not None else 2000)}]
    else:
        m["epochs_run"] = 0
    arrays = {k: groups[k] for k in ("event_idx", "repeated", "new", "low_history")}
    if split == "val" and selection is not None:
        if excl_metrics:
            keep = ~selection
            m["val_excl_sel"] = {**_gm(rr[keep], {k: v[keep] for k, v in groups.items()}), "full_split": False,
                                 "n_selection": int(selection.sum())}
        if store_selection:
            arrays["selection"] = selection
    if t is not None:
        arrays["t"] = t
    mf.write_text(json.dumps(m))
    np.save(d / f"rr_{split}.npy", rr)
    np.savez(d / f"groups_{split}.npz", **arrays)
    if config is not None:
        (d / "config.yaml").write_text(yaml.safe_dump(config))
    return d


def shifted_pair(root, n=3000, c=0.05, seeds=(0, 1, 2), split="test", **kw):
    g = make_groups(n)
    rng = np.random.default_rng(1)
    for k in seeds:
        y = rng.uniform(0.05, 0.9, n)
        write_run(root, "Y", k, split, y, g, **kw)
        write_run(root, "X", k, split, y + c, g, **kw)
    return g


def test_shift_known_answer(tmp_path):
    shifted_pair(tmp_path, c=0.05)
    res = st.compare(st.load_pair(tmp_path, "ds", "test", "X", "Y", check_commit=False))
    assert list(res["views"]) == ["all"] and res["seeds"] == [0, 1, 2]
    for g in GROUPS:
        r = res["views"]["all"]["groups"][g]
        assert r["diff"] == pytest.approx(0.05, abs=1e-12) and r["t_mean"] == pytest.approx(0.05, abs=1e-12)
        assert r["t_sd"] == 0.0 and r["t_half"] == 0.0 and r["t_lo"] == r["t_hi"] == r["t_mean"]
        assert math.isnan(r["t_p"]) and "sd = 0" in r["t_note"]
        assert r["boot_lo"] == pytest.approx(0.05, abs=1e-10) and r["boot_hi"] == pytest.approx(0.05, abs=1e-10)
        assert r["boot_p"] == pytest.approx(2 / 10001)
        assert r["n_blocks"] == 6 and not r["few_blocks"] and r["n_empty_resamples"] == 0
        assert r["n_resamples"] == 10000


def test_identical_setups(tmp_path):
    shifted_pair(tmp_path, c=0.0)
    res = st.compare(st.load_pair(tmp_path, "ds", "test", "X", "Y", check_commit=False))
    for g in GROUPS:
        r = res["views"]["all"]["groups"][g]
        assert r["diff"] == 0.0 and r["boot_p"] == 1.0 and r["boot_lo"] == r["boot_hi"] == 0.0
        assert math.isnan(r["t_p"])


def test_t_part_matches_scipy():
    from scipy import stats as sps

    d = np.array([0.01, 0.03, -0.005, 0.02, 0.015])
    r = st.t_part(d)
    half = sps.t.ppf(0.975, 4) * d.std(ddof=1) / math.sqrt(5)
    assert r["t_mean"] == pytest.approx(d.mean()) and r["t_half"] == pytest.approx(half)
    assert r["t_p"] == pytest.approx(sps.ttest_1samp(d, 0).pvalue)
    one = st.t_part(np.array([0.02]))
    assert one["t_mean"] == 0.02 and math.isnan(one["t_lo"]) and math.isnan(one["t_p"]) and "one seed" in one["t_note"]


def test_bootstrap_matches_brute_force():
    rng = np.random.default_rng(3)
    n, block = 1234, 100
    rr_x, rr_y = rng.random((3, n)), rng.random((3, n))
    masks = {"all": np.ones(n, bool), "some": rng.random(n) < 0.05}
    starts = st.block_starts(n, np.random.default_rng(0), 300, block)
    assert starts.shape == (300, 13)
    res = st.analyze(rr_x, rr_y, masks, starts, block)
    delta = rr_x.mean(0) - rr_y.mean(0)
    for name, m in masks.items():
        ds = []
        for s in starts:
            idx = np.concatenate([(a + np.arange(block)) % n for a in s])[:n]
            ds.append(delta[idx][m[idx]].mean() if m[idx].any() else np.nan)
        ds = np.array(ds)
        ok = ds[~np.isnan(ds)]
        assert res[name]["boot_mean"] == pytest.approx(ok.mean(), abs=1e-12)
        assert res[name]["boot_lo"] == pytest.approx(np.percentile(ok, 2.5), abs=1e-12)
        assert res[name]["n_empty_resamples"] == int(np.isnan(ds).sum())
        le, ge = (ok <= 0).sum(), (ok >= 0).sum()
        assert res[name]["boot_p"] == pytest.approx(min(1, 2 * min(1 + le, 1 + ge) / 301))
    # a segment shorter than one block wraps around itself
    short = st.analyze(rr_x[:, :30], rr_y[:, :30], {"all": np.ones(30, bool)},
                       st.block_starts(30, np.random.default_rng(0), 50, block), block)
    assert short["all"]["n_blocks"] == 1 and short["all"]["few_blocks"]
    assert short["all"]["boot_mean"] == pytest.approx(delta[:30].mean(), abs=1e-12)  # every resample = all 30 events


def test_empty_group_and_one_seed(tmp_path):
    n = 1200
    g = make_groups(n, repeated_frac=0.0)  # no repeated pairs (GoogleLocal-like)
    rng = np.random.default_rng(0)
    y = rng.uniform(0.0, 0.5, n)
    write_run(tmp_path, "Y", 0, "test", y, g)
    write_run(tmp_path, "X", 0, "test", y + rng.normal(0.01, 0.05, n).clip(-y, None), g)
    res = st.compare(st.load_pair(tmp_path, "ds", "test", "X", "Y", check_commit=False))
    rep = res["views"]["all"]["groups"]["repeated"]
    assert rep["n_events"] == 0 and math.isnan(rep["diff"]) and math.isnan(rep["boot_p"]) and math.isnan(rep["t_lo"])
    assert rep["n_empty_resamples"] == 10000
    ov = res["views"]["all"]["groups"]["overall"]
    assert ov["t_n_seeds"] == 1 and math.isnan(ov["t_lo"]) and math.isnan(ov["t_p"])
    assert ov["t_mean"] == pytest.approx(ov["diff"]) and not math.isnan(ov["boot_lo"])
    assert ov["n_blocks"] == 3 and not ov["few_blocks"]
    md = st.stats_table(res)
    assert "| repeated | 0 | n/a" in md and "one seed" in md
    out = tmp_path / "o.json"
    st.dump(res, out)
    assert math.isnan(json.loads(out.read_text())["views"]["all"]["groups"]["repeated"]["diff"])


def test_val_excl_selection_view(tmp_path):
    n = 2500
    g = make_groups(n)
    sel = np.zeros(n, bool)
    sel[np.random.default_rng(5).choice(n, 400, replace=False)] = True
    rng = np.random.default_rng(1)
    for k in (0, 1):
        y = rng.uniform(0.1, 0.8, n)
        write_run(tmp_path, "Y", k, "val", y, g, selection=sel)
        write_run(tmp_path, "X", k, "val", y + np.where(sel, 0.1, 0.02), g, selection=sel)
    res = st.compare(st.load_pair(tmp_path, "ds", "val", "X", "Y", check_commit=False))
    assert list(res["views"]) == ["all", "excl_selection"] and res["views"]["excl_selection"]["n_selection"] == 400
    ex, al = res["views"]["excl_selection"]["groups"], res["views"]["all"]["groups"]
    assert ex["overall"]["n_events"] == n - 400 and al["overall"]["n_events"] == n
    for gname in GROUPS:
        assert ex[gname]["diff"] == pytest.approx(0.02, abs=1e-12)
        assert ex[gname]["boot_lo"] == pytest.approx(0.02, abs=1e-10) and ex[gname]["boot_p"] == pytest.approx(2 / 10001)
    assert al["overall"]["diff"] == pytest.approx(0.02 + 0.08 * 400 / n, abs=1e-12)
    assert ex["overall"]["n_blocks"] == al["overall"]["n_blocks"] == 5  # filter on the full timeline


def test_val_inconsistent_excl_metrics(tmp_path):
    n = 1000
    g = make_groups(n)
    sel = np.zeros(n, bool)
    sel[:100] = True
    y = np.random.default_rng(0).uniform(0.1, 0.8, n)
    write_run(tmp_path, "Y", 0, "val", y, g, selection=sel)
    d = write_run(tmp_path, "X", 0, "val", y + 0.01, g, selection=sel)
    m = json.loads((d / "metrics.json").read_text())
    m["val_excl_sel"]["mrr_new"] += 1e-6
    (d / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(st.CheckError, match="val excl_selection new"):
        st.load_pair(tmp_path, "ds", "val", "X", "Y", check_commit=False)


def test_val_rebuilt_selection_round1_and_edgebank(tmp_path):
    from tgjepa.eval.evaluate import subsample_positions

    n = 3000
    g = make_groups(n)
    cfg = {"train": {"val_max_events": 700}, "eval": {"subsample_seed": 3}}
    pos = subsample_positions(n, 700, 3)
    sel = np.zeros(n, bool)
    sel[pos] = True
    rng = np.random.default_rng(2)
    for k in (0, 1):
        y = rng.uniform(0.1, 0.8, n)
        write_run(tmp_path, "Y", k, "val", y, g, selection=sel, store_selection=False, excl_metrics=False, config=cfg)
        write_run(tmp_path, "X", k, "val", y + np.where(sel, 0.2, 0.0), g, selection=sel, store_selection=False,
                  excl_metrics=False, config=cfg)
        write_run(tmp_path, "EB", k, "val", y, g, trained=False)
    res = st.compare(st.load_pair(tmp_path, "ds", "val", "X", "Y", check_commit=False))
    assert res["views"]["excl_selection"]["n_selection"] == 700
    assert res["views"]["excl_selection"]["groups"]["overall"]["diff"] == pytest.approx(0.0, abs=1e-12)
    assert set(res["selection_source"].values()) == {"rebuilt from config.yaml"}
    assert any("not checked" in s for s in res["notes"])
    # EdgeBank: never a selection -> the excl view is left out
    res = st.compare(st.load_pair(tmp_path, "ds", "val", "X", "EB", check_commit=False))
    assert list(res["views"]) == ["all"] and any("EB has no early-stopping selection" in s for s in res["notes"])
    # the rebuilt size must equal val_n
    write_run(tmp_path, "Z", 0, "val", y, g, selection=sel, store_selection=False, excl_metrics=False, config=cfg,
              val_n=2000)
    with pytest.raises(st.CheckError, match="val_n"):
        st.load_pair(tmp_path, "ds", "val", "Z", "Y", check_commit=False)


def test_mismatches_are_errors(tmp_path):
    n = 800
    g = make_groups(n)
    y = np.random.default_rng(0).uniform(0.1, 0.8, n)
    write_run(tmp_path, "Y", 0, "test", y, g)
    g2 = dict(g, low_history=~g["low_history"])
    write_run(tmp_path, "X", 0, "test", y, g2)
    with pytest.raises(st.CheckError, match="low_history"):
        st.load_pair(tmp_path, "ds", "test", "X", "Y", check_commit=False)
    d = write_run(tmp_path, "W", 0, "test", y, g)
    m = json.loads((d / "metrics.json").read_text())
    m["test"]["mrr"] += 1e-7
    (d / "metrics.json").write_text(json.dumps(m))
    with pytest.raises(st.CheckError, match="overall MRR"):
        st.load_pair(tmp_path, "ds", "test", "W", "Y", check_commit=False)
    write_run(tmp_path, "V", 1, "test", y, g)
    with pytest.raises(st.CheckError, match="no seeds in common"):
        st.load_pair(tmp_path, "ds", "test", "V", "Y", check_commit=False)


def _status(logs, rd, attempt=1, **kw):
    d = Path(logs) / rd
    d.mkdir(parents=True, exist_ok=True)
    s = {"run_dir": rd, "attempt": attempt, "state": "succeeded", "code_commit": "abcdef1234567890", "dirty": False,
         **kw}
    (d / f"attempt{attempt}.json").write_text(json.dumps(s))
    (d / "status.json").write_text(json.dumps(s))
    return d


def test_single_commit_check(tmp_path):
    runs = tmp_path / "runs"
    shifted_pair(runs, n=600, seeds=(0, 1))
    logs = tmp_path / "logs"
    for s in ("X", "Y"):
        for k in (0, 1):
            _status(logs, f"runs/ds/{s}/seed{k}")
    with pytest.raises(st.CheckError, match="--logs and --code-commit"):
        st.load_pair(runs, "ds", "test", "X", "Y")
    p = st.load_pair(runs, "ds", "test", "X", "Y", logs=logs, code_commit="abcdef1")
    assert p["code_commits"]["x"]["0"] == "abcdef1234567890"
    with pytest.raises(st.CheckError, match="code commit"):
        st.load_pair(runs, "ds", "test", "X", "Y", logs=logs, code_commit="1234567")
    # resumed run: the attempt it resumed must be at the same commit
    d = _status(logs, "runs/ds/X/seed1", attempt=2, resumed=True, resume_of=1)
    (d / "attempt1.json").write_text(json.dumps({"attempt": 1, "state": "killed", "code_commit": "fff0000111"}))
    with pytest.raises(st.CheckError, match="attempt 1: code commit"):
        st.load_pair(runs, "ds", "test", "X", "Y", logs=logs, code_commit="abcdef1")
    (d / "attempt1.json").unlink()
    with pytest.raises(st.CheckError, match="no attempt record"):
        st.load_pair(runs, "ds", "test", "X", "Y", logs=logs, code_commit="abcdef1")
    _status(logs, "runs/ds/X/seed1", attempt=2, dirty=True)
    _status(logs, "runs/ds/Y/seed0", code_changed_during_run="999")
    _status(logs, "runs/ds/Y/seed1", state="failed")
    with pytest.raises(st.CheckError) as e:
        st.load_pair(runs, "ds", "test", "X", "Y", logs=logs, code_commit="abcdef1")
    assert "dirty" in str(e.value) and "code changed" in str(e.value) and "state failed" in str(e.value)
    # --no-commit-check with logs: commits recorded, problems noted, no error
    p = st.load_pair(runs, "ds", "test", "X", "Y", logs=logs, check_commit=False)
    assert any("problems seen" in s for s in p["notes"])


def test_cli_writes_json(tmp_path, capsys):
    shifted_pair(tmp_path, n=600, seeds=(0, 1))
    out = tmp_path / "o" / "r.json"
    st.main(["--runs", str(tmp_path), "--dataset", "ds", "--x", "X", "--y", "Y", "--no-commit-check", "--out", str(out)])
    r = json.loads(out.read_text())
    assert r["kind"] == "stats" and r["seeds"] == [0, 1] and set(r["run_dirs"]["x"]) == {"0", "1"}
    assert "| overall | 600 |" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="single-commit"):
        st.main(["--runs", str(tmp_path), "--dataset", "ds", "--x", "X", "--y", "Y"])


# ---------------------------------------------------------------- Holm and verdict


def test_holm_adjust_known_values():
    assert st.holm_adjust([0.01, 0.04, 0.03, 0.005]).tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert st.holm_adjust([0.5, 0.5]).tolist() == [1.0, 1.0]


def gres(diff, lo, hi, tlo=None, thi=None, bp=0.0002, tp=0.001, n=100, note=None):
    return {"n_events": n, "diff": diff, "boot_lo": lo, "boot_hi": hi, "t_lo": lo if tlo is None else tlo,
            "t_hi": hi if thi is None else thi, "boot_p": bp, "t_p": tp, "t_note": note}


NULL = dict(diff=0.0, lo=-0.005, hi=0.005, bp=0.9, tp=0.8)


def fake(tmp, ds, y="A_scratch", n_seeds=5, **groups):
    gs = {g: gres(**NULL) for g in GROUPS}
    gs.update(groups)
    d = {"kind": "stats", "dataset": ds, "split": "test", "x": "B_jepa_ft", "y": y, "n_seeds": n_seeds,
         "views": {"all": {"groups": gs}}}
    Path(tmp).mkdir(parents=True, exist_ok=True)
    f = Path(tmp) / f"{ds}_{y}.json"
    f.write_text(json.dumps(d))
    return str(f)


def test_holm_family(tmp_path):
    fw = fake(tmp_path, "tgbl-wiki-v2", new=gres(0.03, 0.01, 0.05, bp=0.0002, tp=0.004),
              low_history=gres(0.02, 0.01, 0.03, bp=0.01, tp=float("nan"), note="sd = 0: p undefined (NaN)"))
    fu = fake(tmp_path, "tgbl-uci")
    h = st.holm([fw, fu], not_run=["GoogleLocal"])
    t = {(x["dataset"], x["group"]): x for x in h["tests"]}
    assert h["family"]["size"] == 6 and len(h["tests"]) == 6
    assert t[("tgbl-wiki-v2", "new")]["p"] == 0.004 and t[("tgbl-wiki-v2", "new")]["p_holm"] == pytest.approx(0.024)
    assert t[("tgbl-wiki-v2", "new")]["reject"]
    assert t[("tgbl-wiki-v2", "low_history")]["p"] == 1.0 and "counts as 1" in t[("tgbl-wiki-v2", "low_history")]["note"]
    assert t[("GoogleLocal", "new")]["not_run"] and t[("GoogleLocal", "new")]["p"] == 1.0
    assert t[("tgbl-uci", "new")]["p"] == 0.9
    md = st.holm_table(h)
    assert "not run" in md and "counts as 1" in md
    with pytest.raises(st.CheckError, match="mark them --not-run"):
        st.holm([fw, fu])
    with pytest.raises(st.CheckError, match="compare different things"):
        st.holm([fw, fake(tmp_path, "tgbl-uci", y="D_cpc_ft")], not_run=["GoogleLocal"])


SUP = dict(diff=0.03, lo=0.02, hi=0.04, bp=0.0002, tp=0.0001)


def _verdict(tmp, wiki, uci, gl=None, a_long=None, bd=None, not_run=()):
    ba = [fake(tmp, "tgbl-wiki-v2", **wiki), fake(tmp, "tgbl-uci", **uci)]
    if gl is not None:
        ba.append(fake(tmp, "GoogleLocal", **gl))
    hf = Path(tmp) / "holm.json"
    st.dump(st.holm(ba, not_run=list(not_run)), hf)
    al = [fake(tmp, d, y="A_long", **g) for d, g in (a_long or {}).items()]
    bdf = [fake(tmp, d, y="D_cpc_ft", **g) for d, g in (bd or {}).items()]
    v = st.verdict(ba, al, bdf, hf)
    return v, {(r["dataset"], r["group"]): r for r in v["tests"]}


def test_verdict_labels(tmp_path):
    no_rep = gres(float("nan"), float("nan"), float("nan"), n=0, bp=float("nan"), tp=float("nan"))
    wiki = {"low_history": gres(**SUP), "new": gres(0.03, 0.02, 0.04, bp=0.0002, tp=0.0001)}
    uci = {"low_history": gres(**SUP), "new": gres(-0.03, -0.04, -0.02),
           "repeated": gres(-0.02, -0.03, -0.012)}  # guard fails on uci
    gl = {"repeated": no_rep, "new": gres(**SUP), "low_history": gres(0.01, -0.02, 0.03)}
    a_long = {"tgbl-wiki-v2": {"low_history": gres(0.02, 0.01, 0.03), "new": gres(0.01, -0.01, 0.03)},
              "GoogleLocal": {"new": gres(0.02, 0.01, 0.03)}}
    bd = {"tgbl-wiki-v2": {"low_history": gres(0.02, 0.01, 0.03)}, "GoogleLocal": {"new": gres(0.0, -0.005, 0.005)}}
    v, r = _verdict(tmp_path, wiki, uci, gl, a_long, bd)
    assert r[("tgbl-wiki-v2", "low_history")]["label"] == "supported"
    assert r[("tgbl-wiki-v2", "new")]["label"] == "not robust: fails compute matching (e)"
    assert r[("tgbl-uci", "low_history")]["label"] == "not robust: guard fails (d), no B - A_long result (e)"
    assert r[("tgbl-uci", "new")]["label"] == "worse"
    assert r[("GoogleLocal", "new")]["label"] == "supported"
    assert r[("GoogleLocal", "new")]["guard"] == "n/a (no repeated pairs)" and r[("GoogleLocal", "new")]["guard_ok"]
    assert r[("GoogleLocal", "low_history")]["label"] == "inconclusive"
    assert r[("tgbl-wiki-v2", "low_history")]["jepa_specific"] == "specific to JEPA"
    assert r[("GoogleLocal", "new")]["jepa_specific"] == "CPC gives the same gain"
    assert v["h_new"]["label"] == "supported" and v["h_low"]["supported_on"] == ["tgbl-wiki-v2"]
    assert v["hypothesis"] == "supported"
    md = st.verdict_md(v)
    assert "**Research hypothesis: supported.**" in md and "Specific to JEPA, tgbl-wiki-v2 low_history" in md
    # no effect / inconclusive; H-low fails when one dataset is worse; specificity unresolved
    uci2 = {"low_history": gres(-0.03, -0.04, -0.02), "new": gres(0.001, -0.004, 0.006)}
    bd2 = {"tgbl-wiki-v2": {"low_history": gres(0.02, -0.01, 0.03)}}
    v, r = _verdict(tmp_path, wiki, uci2, gl, a_long, bd2)
    assert r[("tgbl-uci", "new")]["label"] == "no effect" and r[("tgbl-uci", "low_history")]["label"] == "worse"
    assert r[("tgbl-wiki-v2", "low_history")]["jepa_specific"] == "unresolved"
    assert r[("GoogleLocal", "new")]["jepa_specific"] == "unresolved (no B - D result)"
    assert not v["h_low"]["supported"] and v["hypothesis"] == "partly supported"


def test_verdict_holm_needed_and_not_run(tmp_path):
    # (a), (b) hold but the Holm p does not: neither supported nor not robust
    wiki = {"low_history": gres(0.03, 0.02, 0.04, bp=0.02, tp=0.03)}
    v, r = _verdict(tmp_path, wiki, {}, {"repeated": gres(**NULL)},
                    a_long={"tgbl-wiki-v2": {"low_history": gres(0.02, 0.01, 0.03)}})
    assert r[("tgbl-wiki-v2", "low_history")]["p_holm"] >= 0.05
    assert r[("tgbl-wiki-v2", "low_history")]["label"] == "inconclusive"
    assert v["hypothesis"] == "not supported"
    # 5e not completed: GoogleLocal not run -> H-new not tested, at most partly supported
    v, r = _verdict(tmp_path, {"low_history": gres(**SUP)}, {}, None,
                    a_long={"tgbl-wiki-v2": {"low_history": gres(0.02, 0.01, 0.03)}}, not_run=["GoogleLocal"])
    assert r[("GoogleLocal", "new")]["label"] == "not run" and r[("GoogleLocal", "low_history")]["p_holm"] == 1.0
    assert v["h_new"]["label"] == "not tested" and v["hypothesis"] == "partly supported"
    assert any("5e not completed" in n and "Deviations" in n for n in v["notes"])
    assert "not run" in st.verdict_md(v)


def test_verdict_inconsistent_inputs(tmp_path):
    ba = [fake(tmp_path, "tgbl-wiki-v2"), fake(tmp_path, "tgbl-uci"), fake(tmp_path, "GoogleLocal")]
    hf = tmp_path / "holm.json"
    st.dump(st.holm(ba), hf)
    changed = fake(tmp_path / "changed", "tgbl-uci", new=gres(0.0, -0.005, 0.005, bp=0.5, tp=0.8))
    with pytest.raises(st.CheckError, match="boot_p"):
        st.verdict([ba[0], changed, ba[2]], [], [], hf)
    with pytest.raises(st.CheckError, match="no input for GoogleLocal"):
        st.verdict(ba[:2], [], [], hf)


def test_missing_event_files_is_an_error(tmp_path):
    shifted_pair(tmp_path, n=600, seeds=(0, 1))
    (tmp_path / "ds" / "X" / "seed1" / "rr_test.npy").unlink()
    with pytest.raises(st.CheckError, match="rr_test.npy / groups_test.npz are missing"):
        st.load_pair(tmp_path, "ds", "test", "X", "Y", check_commit=False)
