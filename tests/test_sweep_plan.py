"""scripts/sweep_plan.py lean: the section-5 plans of HANDOFF.md and the A_long step (fake runs/logs; no torch)."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sweep_plan_script", ROOT / "scripts" / "sweep_plan.py")
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

SUP, PRE = "scripts/train_supervised.py", "scripts/pretrain.py"
WIKI, UCI, GL = "tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"
LEAN = ["lean_gates", f"lean_{WIKI}", f"lean_{UCI}", f"lean_{WIKI}_frac10", f"lean_{GL}"]
CONFIG = {WIKI: "configs/wiki.yaml", UCI: "configs/uci.yaml", GL: "configs/googlelocal.yaml"}
COMMIT = "0123456789abcdef0123456789abcdef01234567"
EPOCHS = [29, 31, 25, 29, 40]  # median 29; pretrain.epochs 30 -> N = 59


def run_dirs(ds, setups, seeds=range(5)):
    return {f"runs/{ds}/{s}/seed{k}" for s in setups for k in seeds}


def sets_of(argv):
    """The key=value items after --set."""
    if "--set" not in argv:
        return []
    out = []
    for a in argv[argv.index("--set") + 1:]:
        if a.startswith("--"):
            break
        out.append(a)
    return out


@pytest.fixture(scope="module")
def plans(tmp_path_factory):
    """{plan name: plan} written by `sweep_plan.py lean` (run from the repo root: config paths are relative)."""
    out = tmp_path_factory.mktemp("sweeps")
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        sp.main(["lean", "--out-dir", str(out)])
    finally:
        os.chdir(cwd)
    assert sorted(p.stem for p in out.iterdir()) == sorted(LEAN)
    return {p.stem: json.loads(p.read_text()) for p in out.iterdir()}


def by_rd(plan):
    return {j["run_dir"]: j for j in plan["jobs"]}


# ----------------------------------------------------------------------------- the five lean plans
def test_lean_counts_and_run_dirs(plans):
    assert {n: len(p["jobs"]) for n, p in plans.items()} == dict(zip(LEAN, [9, 50, 50, 15, 25]))
    assert all(p["name"] == n for n, p in plans.items())
    setups = ["pretrain_jepa", "pretrain_cpc"] + [
        f"{s}{v}" for s in ("A_scratch", "B_jepa_ft", "C_jepa_frozen", "D_cpc_ft") for v in ("", "_pairfeats")]
    assert set(by_rd(plans[f"lean_{WIKI}"])) == run_dirs(WIKI, setups)
    assert set(by_rd(plans[f"lean_{UCI}"])) == run_dirs(UCI, setups)
    assert set(by_rd(plans[f"lean_{WIKI}_frac10"])) == run_dirs(WIKI, ["A_scratch_frac10", "B_jepa_ft_frac10",
                                                                        "D_cpc_ft_frac10"])
    assert set(by_rd(plans[f"lean_{GL}"])) == run_dirs(GL, ["A_scratch", "pretrain_jepa", "pretrain_cpc", "B_jepa_ft",
                                                            "D_cpc_ft"])
    gates = by_rd(plans["lean_gates"])
    edgebank = ("edgebank_unlimited", "edgebank_tgb_reference_bs1", "edgebank_tgb_reference_bs200")
    assert set(gates) == (run_dirs(WIKI, edgebank, [0]) | run_dirs(UCI, edgebank, [0]) | run_dirs(GL, edgebank[:1], [0])
                          | run_dirs(WIKI, ["A_scratch", "A_scratch_pairfeats"], [0]))
    assert not any(j["argv"][1] == PRE for j in gates.values())  # no pretraining in the gates
    assert gates[f"runs/{WIKI}/edgebank_tgb_reference_bs200/seed0"]["argv"][-2:] == ["--bs", "200"]
    assert gates[f"runs/{UCI}/edgebank_tgb_reference_bs1/seed0"]["argv"][-2:] == ["--bs", "1"]


def test_lean_configs_kinds_and_dataset(plans):
    for p in plans.values():
        for j in p["jobs"]:
            argv = j["argv"]
            assert argv[0] == "python" and argv[argv.index("--config") + 1] == CONFIG[j["dataset"]]
            assert j["run_dir"].startswith(f"runs/{j['dataset']}/")
            if argv[1] in (SUP, PRE):
                assert j["kind"] == ("gpu_large" if j["dataset"] == GL else "gpu")
                assert j["outputs"] == [j["run_dir"]]
                assert argv[argv.index("--seed") + 1] == j["run_dir"].rsplit("seed", 1)[1]
                assert "runs_root=runs" not in " ".join(argv) and argv[-1] == "--no-progress"
    assert by_rd(plans["lean_gates"])[f"runs/{GL}/edgebank_unlimited/seed0"]["kind"] == "gpu"  # as gates() makes it


def test_lean_shared_runs_have_identical_argv(plans):
    gates, wiki = by_rd(plans["lean_gates"]), by_rd(plans[f"lean_{WIKI}"])
    shared = set(gates) & set(wiki)
    assert shared == run_dirs(WIKI, ["A_scratch", "A_scratch_pairfeats"], [0])
    for rd in shared:
        assert gates[rd]["argv"] == wiki[rd]["argv"] and gates[rd]["resumable"] is wiki[rd]["resumable"] is True
    assert gates[f"runs/{WIKI}/A_scratch/seed0"]["argv"] == [
        "python", SUP, "--config", "configs/wiki.yaml", "--seed", "0", "--setup-name", "A_scratch", "--no-progress"]
    assert gates[f"runs/{WIKI}/A_scratch_pairfeats/seed0"]["argv"] == [
        "python", SUP, "--config", "configs/wiki.yaml", "--seed", "0", "--setup-name", "A_scratch_pairfeats", "--set",
        "scorer.pair_feats=true", "--no-progress"]
    rds = [rd for p in plans.values() for rd in by_rd(p)]
    assert len(rds) - len(set(rds)) == 2  # no other run dir is in two plans


def test_lean_plans_load_together_in_run_plan(plans, tmp_path):
    """run_plan.py merges them (a shared run dir has one argv; no cycles); listed first, the gates' entry wins."""
    for n, p in plans.items():
        (tmp_path / f"{n}.json").write_text(json.dumps(p))
    spec = importlib.util.spec_from_file_location("run_plan_for_sweep_test", ROOT / "scripts" / "run_plan.py")
    rp = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rp  # dataclasses look the module up
    try:
        spec.loader.exec_module(rp)
        jobs, names = rp.load_plans([str(tmp_path / f"{n}.json") for n in LEAN])
    finally:
        sys.modules.pop(spec.name, None)
    assert names == LEAN and len(jobs) == 9 + 50 + 50 + 15 + 25 - 2
    assert jobs[f"runs/{WIKI}/A_scratch/seed0"]["priority"] == 400
    assert all(d in jobs for j in jobs.values() for d in j["deps"])  # every dep is launched with them


def test_lean_finetunes_load_pretrain_of_same_seed(plans):
    n = 0
    for p in plans.values():
        for j in p["jobs"]:
            argv = j["argv"]
            if "--init-encoder" not in argv:
                assert j["deps"] == []
                continue
            ck = argv[argv.index("--init-encoder") + 1]
            k = argv[argv.index("--seed") + 1]
            setup = argv[argv.index("--setup-name") + 1]
            pre = "pretrain_cpc" if setup.startswith("D_") else "pretrain_jepa"
            assert ck == f"runs/{j['dataset']}/{pre}/seed{k}/ckpt.pt" and j["deps"] == [ck[:-len("/ckpt.pt")]]
            assert ("--freeze-encoder" in argv) == setup.startswith("C_")
            n += 1
    assert n == 30 + 30 + 10 + 10  # wiki, uci (B, C, D x pf), frac10 (B, D), GoogleLocal (B, D)


def test_lean_frac10(plans):
    frac, wiki = by_rd(plans[f"lean_{WIKI}_frac10"]), by_rd(plans[f"lean_{WIKI}"])
    for k in range(5):
        a = frac[f"runs/{WIKI}/A_scratch_frac10/seed{k}"]
        b = frac[f"runs/{WIKI}/B_jepa_ft_frac10/seed{k}"]
        d = frac[f"runs/{WIKI}/D_cpc_ft_frac10/seed{k}"]
        assert a["deps"] == []
        assert b["deps"] == [f"runs/{WIKI}/pretrain_jepa/seed{k}"]
        assert d["deps"] == [f"runs/{WIKI}/pretrain_cpc/seed{k}"]
        assert all(dep in wiki for dep in b["deps"] + d["deps"])  # the main pretraining runs, not *_frac10 ones
        for j in (a, b, d):
            assert sets_of(j["argv"]) == ["train.train_frac=0.1"]
        assert d["argv"] == ["python", SUP, "--config", "configs/wiki.yaml", "--seed", str(k), "--setup-name",
                             "D_cpc_ft_frac10", "--init-encoder", f"runs/{WIKI}/pretrain_cpc/seed{k}/ckpt.pt", "--set",
                             "train.train_frac=0.1", "--no-progress"]


def test_lean_resumable_and_priorities(plans):
    def want(name, j):
        argv = j["argv"]
        if name == "lean_gates":
            return 400
        if name == f"lean_{GL}":
            return 300 if argv[1] == PRE else 250 if "--init-encoder" in argv else 240
        if name.endswith("_frac10"):
            return 50
        return 200 if argv[1] == PRE else 100

    for name, p in plans.items():
        for j in p["jobs"]:
            assert j["priority"] == want(name, j), (name, j["run_dir"])
            if j["argv"][1] in (SUP, PRE):
                assert j["resumable"] is True
            else:
                assert "resumable" not in j  # EdgeBank runs
    gl = by_rd(plans[f"lean_{GL}"])
    assert gl[f"runs/{GL}/pretrain_cpc/seed4"]["argv"][-3:] == ["--set", "pretrain.loss=infonce", "--no-progress"]


def test_lean_set_keys_exist_in_base_yaml(plans, along):
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    jobs = [j for p in plans.values() for j in p["jobs"]] + along["jobs"]
    keys = {s.split("=", 1)[0] for j in jobs for s in sets_of(j["argv"])}
    assert keys == {"scorer.pair_feats", "pretrain.loss", "train.train_frac", "train.epochs", "train.min_epochs"}
    for key in keys:
        node = base
        for part in key.split("."):
            if key == "train.min_epochs" and part not in node:
                break  # being added to configs/base.yaml (HANDOFF.md 3.2 item 1)
            assert isinstance(node, dict) and part in node, f"--set {key} is not in configs/base.yaml"
            node = node[part]


def test_committed_lean_plans_are_current(plans):
    """sweeps/lean_*.json are exactly what `sweep_plan.py lean` writes now."""
    for n, p in plans.items():
        f = ROOT / "sweeps" / f"{n}.json"
        assert f.exists() and json.loads(f.read_text()) == p, f"{f} is stale: rerun python scripts/sweep_plan.py lean"


# ----------------------------------------------------------------------------- lean --a-long
def b_argv(k, ds=WIKI):
    return ["python", SUP, "--config", CONFIG[ds], "--seed", str(k), "--setup-name", "B_jepa_ft", "--init-encoder",
            f"runs/{ds}/pretrain_jepa/seed{k}/ckpt.pt", "--no-progress"]


def make_b_runs(root, ds=WIKI, epochs=EPOCHS):
    for k, ep in enumerate(epochs):
        rd = f"runs/{ds}/B_jepa_ft/seed{k}"
        (root / rd).mkdir(parents=True)
        (root / rd / "metrics.json").write_text(json.dumps({
            "dataset": ds, "setup_name": "B_jepa_ft", "seed": k, "pretrain_completed": True, "pretrain_epoch": 30,
            "pretrain_seed": k, "epochs_run": ep, "best_epoch": ep - 5}))
        (root / rd / "config.yaml").write_text(yaml.safe_dump({
            "dataset": ds, "seed": k, "setup_name": "B_jepa_ft", "train": {"epochs": 50, "patience": 5},
            "pretrain": {"loss": "cosine", "epochs": 30}}))
        (root / "logs" / rd).mkdir(parents=True)
        (root / "logs" / rd / "status.json").write_text(json.dumps({
            "run_dir": rd, "argv": b_argv(k, ds), "state": "succeeded", "exit_code": 0, "code_commit": COMMIT,
            "dirty": False, "outputs": [rd], "attempt": 1}))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """A repo-like cwd: configs/ and 5 finished B_jepa_ft runs of tgbl-wiki-v2 in runs/ + logs/."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TGJEPA_RUNNER_CODE_COMMIT", raising=False)
    (tmp_path / "configs").mkdir()
    for ds, cfg in CONFIG.items():
        (tmp_path / cfg).write_text(f"dataset: {ds}\n")
    make_b_runs(tmp_path)
    return tmp_path


def a_long(*extra, ds=WIKI):
    sp.main(["lean", "--a-long", "--config", CONFIG[ds], "--out-dir", "out", *extra])
    return json.loads(Path(f"out/lean_{ds}_along.json").read_text())


@pytest.fixture
def along(fake):
    return a_long("--code-commit", COMMIT)


def test_a_long_plan(fake, capsys):
    plan = a_long("--code-commit", COMMIT)
    out = capsys.readouterr().out
    assert "29, 31, 25, 29, 40" in out and "median 29" in out and "N = pretrain.epochs 30 + 29 = 59" in out
    assert plan["name"] == f"lean_{WIKI}_along" and len(plan["jobs"]) == 5
    for k, j in enumerate(plan["jobs"]):
        assert j == {"run_dir": f"runs/{WIKI}/A_long/seed{k}", "outputs": [f"runs/{WIKI}/A_long/seed{k}"],
                     "dataset": WIKI, "kind": "gpu", "deps": [], "priority": 150, "resumable": True,
                     "argv": ["python", SUP, "--config", "configs/wiki.yaml", "--seed", str(k), "--setup-name",
                              "A_long", "--set", "train.epochs=59", "train.min_epochs=59", "--no-progress"]}


def test_a_long_googlelocal_and_short_commit(fake, capsys):
    make_b_runs(fake, GL, [8, 12, 10, 9, 15])
    plan = a_long("--code-commit", COMMIT[:7], ds=GL)
    assert "N = pretrain.epochs 30 + 10 = 40" in capsys.readouterr().out
    assert [j["run_dir"] for j in plan["jobs"]] == [f"runs/{GL}/A_long/seed{k}" for k in range(5)]
    assert all(j["kind"] == "gpu_large" and sets_of(j["argv"]) == ["train.epochs=40", "train.min_epochs=40"]
               for j in plan["jobs"])


def test_a_long_default_commit_is_run_plans(fake, monkeypatch):
    """Without --code-commit: run_plan.py's code commit (here its TGJEPA_RUNNER_CODE_COMMIT override)."""
    monkeypatch.setenv("TGJEPA_RUNNER_CODE_COMMIT", COMMIT)
    assert len(a_long()["jobs"]) == 5
    monkeypatch.setenv("TGJEPA_RUNNER_CODE_COMMIT", "f" * 40)
    with pytest.raises(SystemExit) as e:
        a_long()
    assert e.value.code == 2


def test_frozen_code_commit_is_last_commit_touching_code_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("TGJEPA_RUNNER_CODE_COMMIT", raising=False)
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")

    def git(*args):  # cwd, not `git -C` (git 1.8 on the cluster)
        return subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=tmp_path, env=env, check=True,
                              capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (tmp_path / "tgjepa").mkdir()
    (tmp_path / "tgjepa" / "x.py").write_text("x = 1\n")
    git("add", "-A")
    git("commit", "-qm", "code")
    code = git("rev-parse", "HEAD")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "r.md").write_text("report\n")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "sweep_plan.py").write_text("# analysis code\n")
    git("add", "-A")
    git("commit", "-qm", "docs")
    assert git("rev-parse", "HEAD") != code
    assert "tgjepa" in sp.code_paths() and "scripts/sweep_plan.py" not in sp.code_paths()
    assert sp.frozen_code_commit(tmp_path) == code


def edit_json(path, **kw):
    d = json.loads(path.read_text())
    for k, v in kw.items():
        if v is None:
            d.pop(k, None)
        else:
            d[k] = v
    path.write_text(json.dumps(d))


def st(k):
    return Path(f"logs/runs/{WIKI}/B_jepa_ft/seed{k}/status.json")


def mt(k):
    return Path(f"runs/{WIKI}/B_jepa_ft/seed{k}/metrics.json")


def cf(k, epochs):
    Path(f"runs/{WIKI}/B_jepa_ft/seed{k}/config.yaml").write_text(yaml.safe_dump({"pretrain": {"epochs": epochs}}))


REFUSALS = {
    "missing seed": (lambda: (shutil.rmtree(f"runs/{WIKI}/B_jepa_ft/seed3"),
                              shutil.rmtree(f"logs/runs/{WIKI}/B_jepa_ft/seed3")), "seed3: no logs/"),
    "no status": (lambda: st(2).unlink(), "seed2: no logs/"),
    "failed": (lambda: edit_json(st(1), state="failed"), "seed1: state failed"),
    "running": (lambda: edit_json(st(1), state="running"), "seed1: state running"),
    "wrong commit": (lambda: edit_json(st(2), code_commit="f" * 40), "seed2: code commit ffff"),
    "dirty commit": (lambda: edit_json(st(2), code_commit=COMMIT + "+dirty.abc", dirty=True), "seed2: code commit"),
    "dirty": (lambda: edit_json(st(0), dirty=True), "seed0: dirty"),
    "code changed": (lambda: edit_json(st(4), code_changed_during_run="beef"), "seed4: code changed during the run"),
    "missing outputs": (lambda: edit_json(st(4), missing_outputs=["x"]), "seed4: missing outputs"),
    "argv mismatch": (lambda: edit_json(st(3), argv=b_argv(3)[:-1] + ["--set", "train.lr=1e-3", "--no-progress"]),
                      "seed3: argv"),
    "incomplete pretrain": (lambda: edit_json(mt(1), pretrain_completed=False), "seed1: pretrain_completed False"),
    "pretrain of another seed": (lambda: edit_json(mt(4), pretrain_seed=0), "seed4: pretrain_seed 0 != 4"),
    "missing epochs_run": (lambda: edit_json(mt(0), epochs_run=None), "seed0: epochs_run None"),
    "no metrics": (lambda: mt(2).unlink(), "seed2: no metrics.json"),
    "pretrain_epoch mismatch": (lambda: edit_json(mt(2), pretrain_epoch=29), "pretrain_epoch 29 != config.yaml"),
    "pretrain.epochs differs": (lambda: (cf(4, 20), edit_json(mt(4), pretrain_epoch=20)), "differs across seeds"),
}


@pytest.mark.parametrize("case", list(REFUSALS))
def test_a_long_refuses(fake, capsys, case):
    mutate, msg = REFUSALS[case]
    mutate()
    with pytest.raises(SystemExit) as e:
        a_long("--code-commit", COMMIT)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "A_long needs the 5 B_jepa_ft runs" in err and msg in err, err
    assert not Path("out").exists()


def test_a_long_refuses_short_commit_prefix(fake, capsys):
    with pytest.raises(SystemExit) as e:
        a_long("--code-commit", COMMIT[:4])  # too short to identify a commit
    assert e.value.code == 2 and "code commit" in capsys.readouterr().err


def test_lean_config_only_with_a_long(fake):
    for argv in (["lean", "--config", "configs/wiki.yaml", "--out-dir", "out"],
                 ["lean", "--a-long", "--out-dir", "out"]):
        with pytest.raises(SystemExit) as e:
            sp.main(argv)
        assert e.value.code == 2
    assert not Path("out").exists()


# ----------------------------------------------------------------------------- Colab follow-ups (FOLLOWUPS.md)
@pytest.fixture(scope="module")
def followups():
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return {"name": "followups", "jobs": sp.followup_jobs()}
    finally:
        os.chdir(cwd)


def test_followups_setups_seeds_and_runs_root(followups):
    jobs = followups["jobs"]
    rds = [j["run_dir"] for j in jobs]
    assert len(rds) == len(set(rds)) == 125
    assert all(rd.startswith("runs_colab/") and "runs_root=runs_colab" in sets_of(j["argv"])
               for rd, j in zip(rds, jobs))
    want = {WIKI: ["A_scratch", "pretrain_jepa", "B_jepa_ft", "A_scratch_frac10_min50", "B_jepa_ft_frac10_min50",
                   "pretrain_jepa_var01", "B_jepa_ft_var01", "pretrain_jepa_pt60", "B_jepa_ft_pt60",
                   "pretrain_jepa_h1", "B_jepa_ft_h1", "pretrain_jepa_predmlp", "B_jepa_ft_predmlp",
                   "B_jepa_ft_ema", "A_scratch_paths"],
            UCI: ["A_scratch", "pretrain_jepa", "B_jepa_ft", "pretrain_jepa_var01", "B_jepa_ft_var01"],
            GL: ["A_scratch", "A_scratch_paths", "pretrain_cpc", "D_cpc_ft", "D_cpc_ft_paths"]}
    exp = {f"runs_colab/{ds}/{s}/seed{k}" for ds, ss in want.items() for s in ss for k in range(5, 10)}
    assert set(rds) == exp


def test_followups_settings_and_pretrain_of_same_seed(followups):
    J = by_rd(followups)
    for rd, j in J.items():
        a = j["argv"]
        k = int(rd.rsplit("seed", 1)[1])
        assert a[a.index("--seed") + 1] == str(k) and a[0] == "python" and a[-1] == "--no-progress"
        if "--init-encoder" in a:
            ck = a[a.index("--init-encoder") + 1]
            assert ck.endswith(f"/seed{k}/ckpt.pt") and j["deps"] == [ck[: -len("/ckpt.pt")]] and ck.split("/")[1] == rd.split("/")[1]
    w = lambda s, k=5: J[f"runs_colab/{WIKI}/{s}/seed{k}"]
    for s in ("A_scratch_frac10_min50", "B_jepa_ft_frac10_min50"):
        assert {"train.train_frac=0.1", "train.min_epochs=50"} <= set(sets_of(w(s)["argv"]))
    assert w("B_jepa_ft_frac10_min50")["deps"] == [f"runs_colab/{WIKI}/pretrain_jepa/seed5"]
    for s, item in [("pretrain_jepa_var01", "pretrain.var_weight=0.1"), ("pretrain_jepa_pt60", "pretrain.epochs=60"),
                    ("pretrain_jepa_h1", "pretrain.horizons=[1]"), ("pretrain_jepa_predmlp", "predictor.type=mlp")]:
        assert item in sets_of(w(s)["argv"])
        b = w(s.replace("pretrain_jepa", "B_jepa_ft"))
        assert b["deps"] == [f"runs_colab/{WIKI}/{s}/seed5"] and item not in sets_of(b["argv"])
    ema = w("B_jepa_ft_ema")["argv"]
    assert ema[ema.index("--init-encoder-key") + 1] == "target_encoder"
    assert "pretrain.loss=infonce" in sets_of(J[f"runs_colab/{GL}/pretrain_cpc/seed5"]["argv"])
    for rd, j in J.items():
        assert ("scorer.path_feats=true" in sets_of(j["argv"])) == ("_paths" in rd)
        assert j.get("resumable") is True


def test_followups_priorities(followups):
    J = by_rd(followups)
    p = lambda ds, s, k: J[f"runs_colab/{ds}/{s}/seed{k}"]["priority"]
    assert p(GL, "pretrain_cpc", 5) == max(j["priority"] for j in followups["jobs"])
    order = [p(WIKI, "A_scratch", 5), p(WIKI, "A_scratch_frac10_min50", 5), p(UCI, "B_jepa_ft_var01", 5),
             p(WIKI, "B_jepa_ft_h1", 5), p(WIKI, "B_jepa_ft_ema", 5), p(WIKI, "A_scratch_paths", 5),
             p(GL, "A_scratch", 5), p(GL, "pretrain_cpc", 6)]
    assert order == sorted(order, reverse=True) and len(set(order)) == len(order)
    assert p(WIKI, "A_scratch", 5) > p(WIKI, "A_scratch", 9) > p(WIKI, "A_scratch_frac10_min50", 5)


def test_followups_set_keys_exist_in_base_yaml(followups):
    base = yaml.safe_load((ROOT / "configs" / "base.yaml").read_text())
    for j in followups["jobs"]:
        for item in sets_of(j["argv"]):
            node = base
            for part in item.split("=", 1)[0].split("."):
                assert isinstance(node, dict) and part in node, item
                node = node[part]


def test_budget_plan_is_blocks_f0_to_f2_on_wiki_and_uci(followups):
    full = by_rd(followups)
    bud = sp.budget_jobs()
    rds = {j["run_dir"] for j in bud}
    setups = {rd.split("/")[2] for rd in rds}
    assert setups == {"A_scratch", "pretrain_jepa", "B_jepa_ft", "A_scratch_frac10_min50", "B_jepa_ft_frac10_min50",
                      "pretrain_jepa_var01", "B_jepa_ft_var01"}
    assert len(rds) == len(bud) == 5 * (6 + 2 + 4)  # per seed: F0 6, F1 2, F2 uci 2 + wiki 2
    assert all(j == full[j["run_dir"]] for j in bud)  # identical to the full plan's jobs
    assert all(d in rds for j in bud for d in j["deps"])  # every dependency is inside the budget plan
    committed = json.loads((ROOT / "sweeps" / "followups_budget.json").read_text())
    assert committed == {"name": "followups_budget", "jobs": bud}


def test_committed_followups_plan_is_current(followups):
    committed = json.loads((ROOT / "sweeps" / "followups.json").read_text())
    assert committed == followups
