import importlib.util
import json
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize.py"


def _summarize(monkeypatch, capsys, root, *args):
    spec = importlib.util.spec_from_file_location("summarize_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["summarize.py", "--runs", str(root), *args])
    mod.main()
    return capsys.readouterr().out


def _write(root, setup, seed_dir, mrr, **extra):
    d = root / "ds" / setup / seed_dir
    d.mkdir(parents=True)
    test = {"mrr": mrr, "mrr_repeated": mrr, "mrr_new": mrr, "mrr_low_history": mrr,
            "n": 10, "n_repeated": 6, "n_new": 4, "n_low_history": 2}
    m = {"seed": int(seed_dir[4:]) if seed_dir[4:].isdigit() else 0, "epochs_run": 3, "test": test, **extra}
    (d / "metrics.json").write_text(json.dumps(m))


def _row(out, name):
    return next(l for l in out.splitlines() if l.startswith(f"| {name}"))


def test_old_format_and_bad_seed_dirs(tmp_path, monkeypatch, capsys):
    # old metrics.json: none of the new keys -> no flags, no warnings
    for k, v in enumerate([0.4, 0.5, 0.6]):
        _write(tmp_path, "A", f"seed{k}", v)
    _write(tmp_path, "A", "seed0_old", 0.99)  # skipped, not a crash
    out = _summarize(monkeypatch, capsys, tmp_path)
    row = _row(out, "A |")
    assert "| 3 (0,1,2) |" in row and "0.5000 ±" in row and "!" not in row
    assert "WARNING" not in out and "0.99" not in out


def test_flags_and_seed_mismatch_warning(tmp_path, monkeypatch, capsys):
    for k in range(3):
        _write(tmp_path, "A", f"seed{k}", 0.4 + 0.01 * k)
    _write(tmp_path, "B", "seed0", 0.5, stopped_by_time_budget=True, pretrain_completed=True, pretrain_epoch=30, pretrain_seed=0)
    _write(tmp_path, "B", "seed1", 0.5, pretrain_completed=False, pretrain_epoch=3, pretrain_seed=1)
    _write(tmp_path, "B", "seed3", 0.5, pretrain_completed=True, pretrain_epoch=30, pretrain_seed=0)
    _write(tmp_path, "C", "seed0", 0.6, stopped_by_time_budget=False, pretrain_completed=True, pretrain_epoch=30, pretrain_seed=0)
    out = _summarize(monkeypatch, capsys, tmp_path, "--delta", "B", "C", "--ref", "A")
    assert _row(out, "B (!TIS) |").split("|")[2].strip() == "3 (0,1,3)"
    assert "!" not in _row(out, "C |") and "!" not in _row(out, "A |")
    assert "WARNING (!T) B: stopped by the wall-clock time budget (train.max_minutes) -- seeds 0" in out
    assert "WARNING (!I) B: fine-tuned from an incomplete pretraining checkpoint -- seeds 1" in out
    assert "WARNING (!S) B: pretrain seed differs from the run's seed -- seeds 3" in out
    # delta over common seeds {0, 1}, with a warning naming what was dropped on each side
    assert "| B - A | 2 (0,1) |" in out
    assert "WARNING: B vs A: seed sets differ; dropped from B: [3], dropped from A: [2]" in out
    assert "WARNING: C vs A: seed sets differ; dropped from C: none, dropped from A: [1, 2]" in out


def test_delta_warns_without_common_seeds(tmp_path, monkeypatch, capsys):
    _write(tmp_path, "A", "seed0", 0.4)
    _write(tmp_path, "A", "seed1", 0.5)
    _write(tmp_path, "B", "seed2", 0.6)
    _write(tmp_path, "B", "seed3", 0.6)
    out = _summarize(monkeypatch, capsys, tmp_path, "--delta", "B", "Missing", "--ref", "A")
    # no delta row at all, but the section and both warnings are printed
    assert "### ds: paired test MRR difference vs A" in out and "no setup has a seed in common with A" in out
    assert "| B - A |" not in out
    assert "WARNING: B vs A: no seeds in common, no delta row (B: seeds [2, 3]; A: seeds [0, 1])" in out
    assert "WARNING: Missing vs A: no seeds in common, no delta row (Missing: no run with split 'test'; " \
           "A: seeds [0, 1])" in out
    # the reference has no runs
    out = _summarize(monkeypatch, capsys, tmp_path, "--delta", "B", "--ref", "Nope")
    assert "WARNING: B vs Nope: no seeds in common, no delta row (B: seeds [2, 3]; Nope: no run with split 'test')" in out


def test_split_warning_val_excl_sel_and_no_table(tmp_path, monkeypatch, capsys):
    for k, v in enumerate([0.4, 0.5]):
        _write(tmp_path, "A", f"seed{k}", v)
        _write(tmp_path, "B", f"seed{k}", v + 0.1)
    out = _summarize(monkeypatch, capsys, tmp_path, "--split", "val_excl_sel")
    assert "WARNING: no run under" in out and "has split 'val_excl_sel'" in out
    for setup, base in (("A", 0.4), ("B", 0.5)):
        for k in range(2):
            f = tmp_path / "ds" / setup / f"seed{k}" / "metrics.json"
            m = json.loads(f.read_text())
            m["val_excl_sel"] = {**m["test"], "mrr": base + k * 0.1, "full_split": False, "n_selection": 3}
            f.write_text(json.dumps(m))
    out = _summarize(monkeypatch, capsys, tmp_path, "--split", "val_excl_sel", "--delta", "B", "--ref", "A")
    assert "### ds (val_excl_sel MRR)" in out and "WARNING: no run" not in out
    assert "| NO |" in _row(out, "A |")  # a subset of val by construction
    assert "| B - A | 2 (0,1) | 0.1000 ± 0.0000 |" in out
    out = _summarize(monkeypatch, capsys, tmp_path, "--split", "val_excl_sel", "--delta", "B", "--ref", "A", "--no-table")
    assert "### ds (val_excl_sel MRR)" not in out and "| B - A | 2 (0,1) |" in out
