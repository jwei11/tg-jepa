import json
import subprocess
import sys
from pathlib import Path

import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_report.py"
DS = "tgbl-wiki-v2"


def _split(mrr, n=10):
    return {"mrr": mrr, "mrr_repeated": mrr, "mrr_new": mrr, "mrr_low_history": mrr, "n": n, "n_repeated": 6,
            "n_new": 4, "n_low_history": 2, "full_split": True}


def _metrics(mrr, n=10, **extra):
    return {"test": _split(mrr, n), "val": _split(mrr, n), **extra}


def _run(root, setup, seed, metrics, config=None):
    d = root / "runs" / DS / setup / f"seed{seed}"
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"seed": seed, **metrics}))
    (d / "config.yaml").write_text(yaml.safe_dump(config or {"use_edge_feat": True, "train": {"epochs": 50}}))


def _attempt(root, rd, n, state="succeeded", wall=10.0, commit="abcdef1234", log=None, status=True, **kw):
    d = root / "logs" / rd
    d.mkdir(parents=True, exist_ok=True)
    a = {"run_dir": rd, "attempt": n, "state": state, "wall_minutes": wall, "code_commit": commit, "dirty": False,
         "gpu": "NVIDIA H100", "gpu_mem_used_max_mib": 1000.0 * n, "rss_max_mib": 500.0 * n, "env_key": "k",
         "exit_code": 0 if state == "succeeded" else -15, **kw}
    (d / f"attempt{n}.json").write_text(json.dumps(a))
    if status:
        (d / "status.json").write_text(json.dumps(a))
    if log is not None:
        (d / f"attempt{n}.log").write_text(log)


def _report(root, *extra):
    p = subprocess.run([sys.executable, str(SCRIPT), "--runs", str(root / "runs"), "--logs", str(root / "logs"),
                        "--datasets", DS, *extra], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout


def _tree(root):
    for k in (0, 1):
        _run(root, "A_scratch", k, _metrics(0.40 + 0.01 * k, epochs_run=5, edge_dim=172))
        _run(root, "B_jepa_ft", k, _metrics(0.45 + 0.01 * k, epochs_run=6, edge_dim=172))
        _attempt(root, f"runs/{DS}/A_scratch/seed{k}", 1)
    # B seed0: preempted, then resumed; B seed1: failed once, then a fresh rerun
    _attempt(root, f"runs/{DS}/B_jepa_ft/seed0", 1, state="killed", wall=30.0, status=False)
    _attempt(root, f"runs/{DS}/B_jepa_ft/seed0", 2, wall=12.5, resumed=True, resume_of=1)
    _attempt(root, f"runs/{DS}/B_jepa_ft/seed1", 1, state="failed", wall=3.0, status=False)
    _attempt(root, f"runs/{DS}/B_jepa_ft/seed1", 2, wall=20.0, resumed=False, resume_of=None)
    # A_long: seed0 ok, seed1 stopped early
    cfg = {"use_edge_feat": True, "train": {"epochs": 44, "min_epochs": 44}}
    _run(root, "A_long", 0, _metrics(0.43, epochs_run=44), cfg)
    _run(root, "A_long", 1, _metrics(0.43, epochs_run=40), cfg)
    # pretraining collapse metrics
    eps = [{"epoch": e, "loss": 0.1, "ctx_rankme": r, "ctx_std": 0.8, "ctx_mean_cos": 0.1, "tgt_rankme": r - 1,
            "valid_frac": {"1": 1.0}} for e, r in ((1, 54.0), (2, 80.0), (3, 120.0))]
    _run(root, "pretrain_jepa", 0, {"epochs": eps, "init_probe": {"ctx_rankme": 100.0}, "train_minutes": 5.0},
         {"use_edge_feat": True, "pretrain": {"epochs": 30}})
    # EdgeBank: ours (metrics) and TGB protocol (logs; latest succeeded attempt)
    _run(root, "edgebank_unlimited", 0, {"val": _split(0.5613), "test": _split(0.5250), "epochs_run": 0})
    _run(root, "edgebank_tw", 0, {"val": _split(0.6660), "test": _split(0.6440), "epochs_run": 0})
    line = "[tgb-protocol edgebank {} {}] mrr={:.4f} (n=23621, bs=200) [9s]\n"
    good = "".join(line.format(m, s, v) for m, s, v in (("unlimited", "val", 0.5267), ("unlimited", "test", 0.4947),
                                                         ("fixed_time_window", "val", 0.5997),
                                                         ("fixed_time_window", "test", 0.5710)))
    rd = f"runs/{DS}/edgebank_tgb_reference_bs200/seed0"
    _attempt(root, rd, 1, log=good.replace("0.4947", "0.1111"), status=False)
    _attempt(root, rd, 2, state="failed", log="Traceback\n", status=False)
    _attempt(root, rd, 3, log=good)


def test_report_sections(tmp_path):
    _tree(tmp_path)
    out = _report(tmp_path)
    assert "use_edge_feat=true, edge_dim=172: 4 runs" in out
    # per-setup tables for test and val, delta tables incl. vs A_long; val_excl_sel absent here
    assert f"### {DS} (test MRR)" in out and f"### {DS} (val MRR)" in out
    assert f"### {DS}: paired test MRR difference vs A_scratch" in out
    assert f"### {DS}: paired test MRR difference vs A_long" in out
    assert "WARNING: D_cpc_ft vs A_long: no seeds in common" in out
    assert f"_no {DS} run has split val_excl_sel_" in out
    # EdgeBank, from the latest succeeded attempt
    assert "| `run_edgebank.py` (strict time) | 0.5613 | 0.6660 | 0.5250 | 0.6440 |" in out
    assert "| `edgebank_tgb_reference.py --bs 200` (attempt 3) | 0.5267 | 0.5997 | 0.4947 | 0.5710 |" in out
    # A_long and collapse
    assert "N = 44; 1 FAILED" in out and "| 1 | 40 | 44 | 44 | **FAIL** |" in out
    assert "| pretrain_jepa | 0 | 3/30 |" in out and "| 54.0 (ep 1) |" in out
    # run table with the resume chain; resources; failures
    row = next(line for line in out.splitlines() if line.startswith(f"| runs/{DS}/B_jepa_ft/seed0 |"))
    assert "| 1→2 | 1 | 1 | 42.5 | 42.5 |" in row and "| 2000.0 | 1000.0 |" in row
    row = next(line for line in out.splitlines() if line.startswith(f"| runs/{DS}/B_jepa_ft/seed1 |"))
    assert "| 2 | 0 | 0 | 20.0 | 23.0 |" in row
    assert f"| {DS} | B_jepa_ft | 2 | 31.2 | 20.0–42.5 | 2000.0 | 1000.0 | 1 | 1 |" in out
    assert "attempt 1: killed" in out and "resumed by attempt 2" in out and "attempt 1: failed" in out
    assert "**Single-commit check: passed.**" in out


def test_commit_check_and_summarize_failure(tmp_path):
    _tree(tmp_path)
    _attempt(tmp_path, f"runs/{DS}/A_scratch/seed1", 1, commit="9999999aaa")
    out = _report(tmp_path, "--code-commit", "abcdef1")
    assert "**Single-commit check: FAILED.**" in out and "code commit 9999999aaa != abcdef1" in out
    (tmp_path / "runs" / DS / "A_scratch" / "seed0" / "metrics.json").write_text("{not json")
    out = _report(tmp_path)
    assert "**summarize.py FAILED (exit 1)**" in out and "JSONDecodeError" in out
    assert f"_no {DS} run has split test_" not in out
