"""scripts/run_plan.py: fake jobs ([sys.executable, "-c", ...]) in a temporary git repo; no GPU, no torch."""
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_plan.py"
FAST = ["--poll-interval", "0.05", "--lock-recheck", "0.2", "--sample-interval", "0.1", "--kill-grace", "5"]

pytestmark = pytest.mark.skipif(shutil.which("git") is None or os.name != "posix", reason="needs git and POSIX")


# ----------------------------------------------------------------------------- helpers
def git(repo, *args):
    env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
               GIT_COMMITTER_EMAIL="t@t")
    # cwd instead of `git -C` (old cluster gits, e.g. 1.8, lack -C)
    subprocess.run(["git", "-c", "commit.gpgsign=false", *args], cwd=repo, check=True, env=env, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    (r / "tgjepa").mkdir(parents=True)
    (r / "tgjepa" / "__init__.py").write_text("x = 1\n")
    (r / ".gitignore").write_text("__pycache__/\n")
    git(r, "init", "-q")
    git(r, "add", "-A")
    git(r, "commit", "-qm", "init")
    return r


def job(rd, deps=(), priority=0, kind="gpu", sleep=0.0, rc=0, pre="", dataset="ds", resumable=None):
    """A run that checks its deps finished, appends its run dir to ledger.txt, sleeps, writes out.json."""
    code = textwrap.dedent(f"""\
        import json, os, sys, time
        t0 = time.time()
        rd = {rd!r}
        for d in {list(deps)!r}:
            if not os.path.exists(os.path.join(d, 'out.json')):
                sys.exit('dep not finished: ' + d)
        os.makedirs(rd, exist_ok=True)
        with open('ledger.txt', 'a') as f:
            f.write(rd + chr(10))
        with open(os.path.join(rd, 'pid'), 'w') as f:
            f.write(str(os.getpid()))
        {pre}
        time.sleep({sleep})
        out = {{'start': t0, 'end': time.time(), 'cvd': os.environ.get('CUDA_VISIBLE_DEVICES')}}
        json.dump(out, open(os.path.join(rd, 'out.json'), 'w'))
        sys.exit({rc})
        """)
    return {"run_dir": rd, "outputs": [rd], "dataset": dataset, "kind": kind, "argv": [sys.executable, "-c", code],
            "deps": list(deps), "priority": priority, **({} if resumable is None else {"resumable": resumable})}


def resumable_job(rdir, first, **kw):
    """A job that appends TGJEPA_RESUME to <rdir>/env.txt (an output: a fresh start deletes it), writes
    <rdir>/train_state.pt and, on its first attempt (no ./marker yet), runs the expression `first` (sleep, exit...)."""
    pre = ("open(os.path.join(rd, 'env.txt'), 'a').write(str(os.environ.get('TGJEPA_RESUME')) + chr(10)); "
           "open(os.path.join(rd, 'train_state.pt'), 'a').close(); "
           f"first = not os.path.exists('marker'); open('marker', 'a').close(); first and {first}")
    return job(rdir, pre=pre, **kw)


def env_lines(repo, rdir):
    return (repo / rdir / "env.txt").read_text().split()


def write_plan(tmp_path, jobs, name="t"):
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps({"name": name, "jobs": jobs}))
    return str(p)


def runner_env(extra=None):
    env = {k: v for k, v in os.environ.items()
           if k not in ("CUDA_VISIBLE_DEVICES", "TGJEPA_RUNNER_CODE_COMMIT", "PYTHONPATH") and not k.startswith("SLURM")}
    env["TGJEPA_NVIDIA_SMI"] = "/nonexistent/nvidia-smi"
    env["TGJEPA_SQUEUE"] = "/nonexistent/squeue"
    env.update(extra or {})
    return env


def cmd(repo, sub, *args, prepare=False):
    """The runner's command line; `run` gets fast polling and, unless `prepare`, --no-prepare (fake datasets)."""
    extra = FAST + ([] if prepare else ["--no-prepare"]) if sub == "run" else []
    return [sys.executable, str(RUNNER), sub, *args, "--repo", str(repo), *extra]


def run(repo, *args, env=None, sub="run", timeout=60, prepare=False):
    r = subprocess.run(cmd(repo, sub, *args, prepare=prepare), capture_output=True, text=True, env=runner_env(env),
                       timeout=timeout)
    return r


def load_runner_module():
    spec = importlib.util.spec_from_file_location("run_plan_under_test", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


def pid_dead(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def ledger(repo):
    f = repo / "ledger.txt"
    return f.read_text().split() if f.exists() else []


def out(repo, rd):
    return json.loads((repo / rd / "out.json").read_text())


def status(repo, rd):
    return json.loads((repo / "logs" / rd / "status.json").read_text())


def wait_for(cond, timeout=20.0):
    t = time.time()
    while time.time() - t < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def rd(name):
    return f"runs/ds/{name}/seed0"


# ----------------------------------------------------------------------------- scheduling
def test_deps_respected_and_logs_written(repo, tmp_path):
    a, b, c = rd("a"), rd("b"), rd("c")
    plan = write_plan(tmp_path, [job(c, deps=[b], priority=9), job(b, deps=[a], priority=5), job(a, sleep=0.2)])
    r = run(repo, "--plan", plan, "--gpus", "0,1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert out(repo, b)["start"] >= out(repo, a)["end"] and out(repo, c)["start"] >= out(repo, b)["end"]
    st = status(repo, c)
    for k in ["run_dir", "argv", "kind", "deps", "commit", "code_commit", "env_key", "launcher_sha", "launch_id",
              "plan", "uid", "gpu", "host", "cuda_visible_devices", "state", "start", "end", "start_unix", "end_unix",
              "attempt", "dep_runs", "gpu_util_mean", "gpu_util_max", "gpu_mem_used_max_mib", "rss_max_mib",
              "exit_code", "wall_minutes", "dirty"]:
        assert k in st, k
    assert st["state"] == "succeeded" and st["exit_code"] == 0 and st["attempt"] == 1 and st["dirty"] is False
    assert st["dep_runs"][b][1] == 1 and st["dep_runs"][b][-1] == "succeeded"
    assert (repo / "logs" / c / "attempt1.json").exists() and (repo / "logs" / c / "attempt1.log").exists()
    assert not (repo / "logs" / c / ".lock").exists()
    launch = json.loads(next((repo / "logs" / "launches").glob("*/status.json")).read_text())
    assert launch["counts"] == {"succeeded": 3} and launch["finished"]


def test_priority_order_one_slot(repo, tmp_path):
    names = ["p0", "p1", "p2", "p3"]
    plan = write_plan(tmp_path, [job(rd(n), priority=p) for n, p in zip(names, [0, 5, 1, 5])])
    r = run(repo, "--plan", plan, "--gpus", "g0")
    assert r.returncode == 0, r.stdout + r.stderr
    started = sorted(names, key=lambda n: out(repo, rd(n))["start"])
    assert started == ["p1", "p3", "p2", "p0"]  # higher priority first, then plan order


def test_one_job_per_gpu(repo, tmp_path):
    plan = write_plan(tmp_path, [job(rd(f"j{i}"), sleep=0.3) for i in range(6)])
    r = run(repo, "--plan", plan, "--gpus", "gA,gB")
    assert r.returncode == 0, r.stdout + r.stderr
    runs = [out(repo, rd(f"j{i}")) for i in range(6)]
    assert {x["cvd"] for x in runs} == {"gA", "gB"}
    for g in ("gA", "gB"):
        iv = sorted((x["start"], x["end"]) for x in runs if x["cvd"] == g)
        assert all(s2 >= e1 for (_, e1), (s2, _) in zip(iv, iv[1:])), iv
    for i in range(6):  # never more than 2 at once
        s = runs[i]["start"]
        assert sum(x["start"] <= s < x["end"] for x in runs) <= 2


def test_failure_blocks_dependents_only(repo, tmp_path):
    a, b, c = rd("a"), rd("b"), rd("c")
    plan = write_plan(tmp_path, [job(a, rc=1), job(b, deps=[a]), job(c, sleep=0.1)])
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 1
    assert sorted(ledger(repo)) == [a, c]
    assert status(repo, a)["state"] == "failed" and status(repo, a)["exit_code"] == 1
    assert status(repo, c)["state"] == "succeeded"
    assert not (repo / "logs" / b / "status.json").exists()
    assert "blocked" in r.stdout and b in r.stdout
    s = run(repo, "--plan", plan, sub="status")
    assert s.returncode == 0 and "failed 1" in s.stdout and "blocked 1" in s.stdout and "done 1" in s.stdout


def test_retries_rerun_from_scratch(repo, tmp_path):
    a = rd("a")
    pre = "first = not os.path.exists('marker'); open('marker', 'a').close(); first and sys.exit(7)"
    plan = write_plan(tmp_path, [job(a, pre=pre)])
    r = run(repo, "--plan", plan, "--gpus", "0", "--retries", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    a1 = json.loads((repo / "logs" / a / "attempt1.json").read_text())
    assert a1["state"] == "failed" and a1["exit_code"] == 7
    assert status(repo, a)["attempt"] == 2 and status(repo, a)["state"] == "succeeded"


# ----------------------------------------------------------------------------- skip-if-done
def test_rerun_skips_done_and_code_commit_change_reruns(repo, tmp_path):
    a, b = rd("a"), rd("b")
    plan = write_plan(tmp_path, [job(a), job(b, deps=[a])])
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 0
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 0 and ledger(repo) == [a, b] and "skip_done" in r.stdout
    (repo / "tgjepa" / "__init__.py").write_text("x = 2\n")
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 2 and "refusing" in r.stderr  # dirty code paths
    git(repo, "commit", "-qam", "change code")
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 0
    assert ledger(repo) == [a, b, a, b]
    # a commit outside the code paths does not invalidate anything
    (repo / "notes.txt").write_text("n")
    git(repo, "add", "notes.txt")
    git(repo, "commit", "-qm", "notes")
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 0 and len(ledger(repo)) == 4


def test_allow_dirty_records_dirty(repo, tmp_path):
    a = rd("a")
    plan = write_plan(tmp_path, [job(a)])
    (repo / "tgjepa" / "new.py").write_text("y = 1\n")  # untracked file under a code path
    r = run(repo, "--plan", plan, "--gpus", "0", "--allow-dirty")
    assert r.returncode == 0, r.stdout + r.stderr
    st = status(repo, a)
    assert st["dirty"] is True and "+dirty." in st["code_commit"]


def test_rerun_dep_invalidates_dependents_and_force(repo, tmp_path):
    a, b, c = rd("a"), rd("b"), rd("c")
    plan = write_plan(tmp_path, [job(a), job(b, deps=[a]), job(c)])
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 0
    # rerun only a: b's recorded dep attempt is now outdated
    assert run(repo, "--plan", plan, "--gpus", "0", "--only", a, "--force", a).returncode == 0
    assert ledger(repo).count(a) == 2 and ledger(repo).count(b) == 1
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 0 and ledger(repo).count(b) == 2 and ledger(repo).count(c) == 1
    assert ledger(repo).count(a) == 2
    # --force a reruns a and therefore b, not c
    assert run(repo, "--plan", plan, "--gpus", "0", "--force", a).returncode == 0
    assert [ledger(repo).count(x) for x in (a, b, c)] == [3, 3, 1]


def test_missing_outputs_rerun(repo, tmp_path):
    a = rd("a")
    plan = write_plan(tmp_path, [job(a)])
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 0
    shutil.rmtree(repo / a)
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 0 and ledger(repo) == [a, a]


def test_code_commit_override_and_logs_root(tmp_path):
    work, logs = tmp_path / "work", tmp_path / "elsewhere" / "logs"  # not a git checkout
    work.mkdir()
    a = rd("a")
    plan = write_plan(tmp_path, [job(a)])
    args = ["--plan", plan, "--gpus", "0", "--logs-root", str(logs)]
    nogit = {"GIT_CEILING_DIRECTORIES": str(tmp_path)}
    assert run(work, *args, env={**nogit, "TGJEPA_RUNNER_CODE_COMMIT": "abc"}).returncode == 0
    st = json.loads((logs / a / "status.json").read_text())
    assert st["code_commit"] == "abc" and st["commit"] == "unknown" and not (work / "logs").exists()
    assert run(work, *args, env={**nogit, "TGJEPA_RUNNER_CODE_COMMIT": "abc"}).returncode == 0 and ledger(work) == [a]
    assert run(work, *args, env={**nogit, "TGJEPA_RUNNER_CODE_COMMIT": "def"}).returncode == 0
    assert ledger(work) == [a, a]
    r = run(work, *args, env=nogit)  # without the override a non-git directory is an error
    assert r.returncode == 2 and "TGJEPA_RUNNER_CODE_COMMIT" in r.stderr


def test_only(repo, tmp_path):
    a, b = rd("a"), rd("b")
    plan = write_plan(tmp_path, [job(a), job(b, deps=[a])])
    r = run(repo, "--plan", plan, "--gpus", "0", "--only", b)
    assert r.returncode == 1 and ledger(repo) == [] and "blocked" in r.stdout  # dep outside the selection not done
    assert run(repo, "--plan", plan, "--gpus", "0", "--only", "runs/ds/a").returncode == 0 and ledger(repo) == [a]
    assert run(repo, "--plan", plan, "--gpus", "0", "--only", "*/b/*").returncode == 0 and ledger(repo) == [a, b]


def test_dry_run_runs_nothing(repo, tmp_path):
    a, b, c = rd("a"), rd("b"), rd("c")
    plan = write_plan(tmp_path, [job(a), job(b, deps=[a], priority=5), job(c, priority=1)])
    r = run(repo, "--plan", plan, "--dry-run")  # no GPU needed for a dry run
    assert r.returncode == 0, r.stderr
    assert ledger(repo) == [] and not (repo / "logs").exists()
    lines = [ln.split()[2] for ln in r.stdout.splitlines() if ln.strip().startswith("run ")]
    assert lines == [c, a, b]
    assert run(repo, "--plan", plan, "--gpus", "0", "--only", a).returncode == 0
    r = run(repo, "--plan", plan, "--dry-run", "--only", b)  # its dep a, outside the selection, is done now
    assert [ln.split()[2] for ln in r.stdout.splitlines() if ln.strip().startswith("run ")] == [b]
    r = run(repo, "--plan", plan, "--dry-run")
    assert any(ln.split()[:2] == ["done", a] for ln in r.stdout.splitlines()), r.stdout
    assert ledger(repo) == [a]


def test_merge_plans(repo, tmp_path):
    a, b = rd("a"), rd("b")
    p1 = write_plan(tmp_path, [job(a)], "p1")
    p2 = write_plan(tmp_path, [job(a), job(b, deps=[a])], "p2")
    assert run(repo, "--plan", p1, "--plan", p2, "--gpus", "0").returncode == 0
    assert ledger(repo) == [a, b]
    p3 = write_plan(tmp_path, [job(a, sleep=1)], "p3")
    r = run(repo, "--plan", p1, "--plan", p3, "--gpus", "0")
    assert r.returncode == 2 and "different argv" in r.stderr


# ----------------------------------------------------------------------------- devices
def test_cuda_visible_devices_from_parent_env(repo, tmp_path):
    uuids = ["GPU-1111aaaa-0000-0000-0000-000000000001", "GPU-2222bbbb-0000-0000-0000-000000000002"]
    jobs = [job(rd(f"j{i}"), sleep=0.2) for i in range(4)] + [job(rd("cpu"), kind="cpu")]
    plan = write_plan(tmp_path, jobs)
    r = run(repo, "--plan", plan, env={"CUDA_VISIBLE_DEVICES": ",".join(uuids)})
    assert r.returncode == 0, r.stdout + r.stderr
    cvds = [out(repo, rd(f"j{i}"))["cvd"] for i in range(4)]
    assert set(cvds) == set(uuids)
    assert status(repo, rd("j0"))["cuda_visible_devices"] == cvds[0]
    assert out(repo, rd("cpu"))["cvd"] == "" and status(repo, rd("cpu"))["gpu"] == "cpu"


def test_slots_per_gpu_share_a_device(repo, tmp_path):
    plan = write_plan(tmp_path, [job(rd(f"j{i}"), sleep=0.6) for i in range(6)])
    r = run(repo, "--plan", plan, "--gpus", "gA,gB", "--slots-per-gpu", "2")
    assert r.returncode == 0, r.stdout + r.stderr
    runs = [out(repo, rd(f"j{i}")) for i in range(6)]
    assert {x["cvd"] for x in runs} == {"gA", "gB"}  # the device, never the slot entry
    peak = max(sum(x["start"] <= y["start"] < x["end"] for x in runs) for y in runs)
    assert 2 < peak <= 4
    for g in ("gA", "gB"):  # never more than 2 runs at once on one device
        on_g = [x for x in runs if x["cvd"] == g]
        assert max(sum(x["start"] <= y["start"] < x["end"] for x in on_g) for y in on_g) <= 2
    locks = {p.name for p in (repo / "logs" / "gpus").rglob("*.lock")}
    assert not locks  # released
    st = status(repo, rd("j0"))
    assert st["cuda_visible_devices"] in ("gA", "gB")


def test_one_slot_and_multi_slot_runners_share_slot_0_lock(repo, tmp_path):
    """A one-slot runner holding the GPU blocks slot 0 of a two-slot runner: at most 2 runs on the GPU together."""
    p1 = write_plan(tmp_path, [job(rd(f"a{i}"), sleep=1.0) for i in range(2)], name="p1")
    p2 = write_plan(tmp_path, [job(rd(f"b{i}"), sleep=1.0) for i in range(3)], name="p2")
    procs = [subprocess.Popen(cmd(repo, "run", "--plan", p1, "--gpus", "gA"), env=runner_env(), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True),
             subprocess.Popen(cmd(repo, "run", "--plan", p2, "--gpus", "gA", "--slots-per-gpu", "2"), env=runner_env(),
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)]
    for pr in procs:
        o, _ = pr.communicate(timeout=60)
        assert pr.returncode == 0, o
    runs = [out(repo, rd(n)) for n in ["a0", "a1", "b0", "b1", "b2"]]
    assert max(sum(x["start"] <= y["start"] < x["end"] for x in runs) for y in runs) <= 2


def test_expand_slots():
    m = load_runner_module()
    assert m.expand_slots(["0", "1"], 1) == ["0", "1"]
    assert m.expand_slots(["0", "1"], 2) == ["0#0", "1#0", "0#1", "1#1"]
    assert [m.phys(g) for g in m.expand_slots(["GPU-ab"], 3)] == ["GPU-ab"] * 3


def test_gpus_from_nvidia_smi_and_sampling(repo, tmp_path):
    fake = tmp_path / "fake_smi.py"
    fake.write_text(textwrap.dedent("""\
        import sys
        a = sys.argv[1:]
        if a == ['-L']:
            print('GPU 0: Fake GPU (UUID: GPU-f0)')
            print('GPU 1: Fake GPU (UUID: GPU-f1)')
        elif any(x.startswith('--query-gpu=name') for x in a):
            print('Fake GPU, 1.0, 1000 MiB')
        elif any(x.startswith('--query-gpu=utilization') for x in a):
            print('50, 123')
        else:
            sys.exit(1)
        """))
    sh = tmp_path / "nvidia-smi"
    sh.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n')
    sh.chmod(0o755)
    plan = write_plan(tmp_path, [job(rd(f"j{i}"), sleep=0.6) for i in range(2)])
    r = run(repo, "--plan", plan, env={"TGJEPA_NVIDIA_SMI": str(sh)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert {out(repo, rd(f"j{i}"))["cvd"] for i in range(2)} == {"0", "1"}
    st = status(repo, rd("j0"))
    assert st["gpu"] == "Fake GPU, 1.0, 1000 MiB"
    assert st["gpu_util_mean"] == 50.0 and st["gpu_mem_used_max_mib"] == 123.0


def test_no_gpu_is_an_error_for_gpu_jobs(repo, tmp_path):
    r = run(repo, "--plan", write_plan(tmp_path, [job(rd("g"))], "g"))
    assert r.returncode == 2 and "no GPU" in r.stderr and ledger(repo) == []
    assert run(repo, "--plan", write_plan(tmp_path, [job(rd("c"), kind="cpu")], "c")).returncode == 0


# ----------------------------------------------------------------------------- locks
def write_lock(repo, rdir, **holder):
    p = repo / "logs" / rdir / ".lock"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"uid": "other", "launch_id": "other", **holder}))
    return p


def test_live_foreign_lock_waits_then_skips_if_finished(repo, tmp_path):
    x, y, z = rd("x"), rd("y"), rd("z")
    plan = write_plan(tmp_path, [job(x), job(y, deps=[x]), job(z)])
    lock = write_lock(repo, x, host="some-other-node", pid=12345)
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                         env=runner_env())
    try:
        assert wait_for(lambda: (repo / z / "out.json").exists())
        time.sleep(0.8)
        assert p.poll() is None and ledger(repo) == [z]  # x is held elsewhere, y waits for it
        assert json.loads(lock.read_text())["host"] == "some-other-node"
        # the other runner finishes x: a succeeded status (same code commit / env key as z's), outputs, lock gone
        st = dict(status(repo, z), run_dir=x, argv=job(x)["argv"], launch_id="other", attempt=1, dep_runs={},
                  deps=[], outputs=[x])
        (repo / x).mkdir(parents=True)
        (repo / x / "out.json").write_text("{}")
        (repo / "logs" / x / "status.json").write_text(json.dumps(st))
        lock.unlink()
        stdout, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 0, stdout
    assert ledger(repo) == [z, y]  # x was not rerun here; y ran after it
    assert "lock_released" in stdout


def test_two_runners_never_share_a_run_dir(repo, tmp_path):
    x, y = rd("x"), rd("y")
    plan = write_plan(tmp_path, [job(x, sleep=1.0), job(y, deps=[x], sleep=0.3)])
    p1 = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                          env=runner_env())
    try:
        assert wait_for(lambda: (repo / "logs" / x / ".lock").exists())
        p2 = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "1"), stdout=subprocess.PIPE, text=True,
                              env=runner_env())
        o2, _ = p2.communicate(timeout=30)
        o1, _ = p1.communicate(timeout=30)
    finally:
        p1.kill()
    assert p1.returncode == 0 and p2.returncode == 0, o1 + o2
    assert sorted(ledger(repo)) == [x, y]
    assert "locked" in o2
    for r in (x, y):
        assert len(list((repo / "logs" / r).glob("attempt*.json"))) == 1


def test_exit_when_idle_leaves_held_jobs_to_their_runner(repo, tmp_path):
    x, y, z = rd("x"), rd("y"), rd("z")
    plan = write_plan(tmp_path, [job(x, sleep=5.0, priority=9), job(y, deps=[x]), job(z)])
    p1 = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                          env=runner_env())
    try:
        assert wait_for(lambda: (repo / x / "pid").exists())
        r2 = run(repo, "--plan", plan, "--gpus", "1", "--exit-when-idle")  # z is free: it runs that, then exits
        t_exit = time.time()
        o1, _ = p1.communicate(timeout=30)
    finally:
        p1.kill()
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert out(repo, x)["end"] > t_exit  # it did not wait for x
    assert out(repo, z)["cvd"] == "1" and "idle_exit" in r2.stdout
    assert f"left     {x}  (held by" in r2.stdout and f"left     {y}  (waits for {x})" in r2.stdout
    assert p1.returncode == 0, o1
    assert ledger(repo) == [x, z, y] and len(list((repo / "logs" / z).glob("attempt*.json"))) == 1


def test_stale_same_host_lock_is_broken(repo, tmp_path):
    a = rd("a")
    plan = write_plan(tmp_path, [job(a)])
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    write_lock(repo, a, host=socket.gethostname(), pid=dead.pid)
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert ledger(repo) == [a] and "stale_lock_broken" in r.stdout
    events = (next((repo / "logs" / "launches").glob("*/events.jsonl"))).read_text()
    assert "stale_lock_broken" in events
    assert not (repo / "logs" / a / ".lock").exists()


def test_lock_of_dead_runner_with_unverifiable_live_run_is_held(repo, tmp_path):
    """No child_start in the lock: the run cannot be told apart from a reused pid, so it is waited for, not killed."""
    a = rd("a")
    plan = write_plan(tmp_path, [job(a)])
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        write_lock(repo, a, host=socket.gethostname(), pid=dead.pid, child_pid=orphan.pid, child_pgid=orphan.pid)
        p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                             env=runner_env())
        time.sleep(1.0)
        assert p.poll() is None and ledger(repo) == []  # its run is still alive: never a second process
        orphan.kill()
        orphan.wait()
        stdout, _ = p.communicate(timeout=30)
    finally:
        orphan.kill()
        p.kill()
    assert p.returncode == 0 and ledger(repo) == [a] and "stale_lock_broken" in stdout


# ----------------------------------------------------------------------------- signals
def test_sigterm_kills_children_and_marks_killed(repo, tmp_path):
    a, b, c = rd("a"), rd("b"), rd("c")
    ignore = "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)"
    plan = write_plan(tmp_path, [job(a, sleep=60), job(b, sleep=60, pre=ignore), job(c, deps=[a])])
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0,1") + ["--kill-grace", "1"],
                         stdout=subprocess.PIPE, text=True, env=runner_env())
    try:
        assert wait_for(lambda: all((repo / x / "pid").exists() for x in (a, b)))
        time.sleep(0.3)
        pids = [int((repo / x / "pid").read_text()) for x in (a, b)]
        p.send_signal(signal.SIGTERM)
        stdout, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 128 + signal.SIGTERM, stdout
    for pid in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    sa, sb = status(repo, a), status(repo, b)
    assert sa["state"] == sb["state"] == "killed"
    assert sa["exit_code"] == -signal.SIGTERM and sb["exit_code"] == -signal.SIGKILL  # b ignored SIGTERM
    assert not (repo / "logs" / a / ".lock").exists() and not (repo / "logs" / b / ".lock").exists()
    assert c not in ledger(repo)
    # next launch reruns the killed runs from scratch
    r = run(repo, "--plan", write_plan(tmp_path, [job(a), job(b), job(c, deps=[a])]), "--gpus", "0,1")
    assert r.returncode == 0 and status(repo, a)["attempt"] == 2


# ----------------------------------------------------------------------------- resume
def test_resumable_run_interrupted_by_sigterm_resumes(repo, tmp_path):
    a = rd("a")
    plan = write_plan(tmp_path, [resumable_job(a, "time.sleep(60)", resumable=True)])
    # TGJEPA_RESUME in the runner's own environment is never passed on to a fresh start
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                         env=runner_env({"TGJEPA_RESUME": "1"}))
    try:
        assert wait_for(lambda: (repo / a / "train_state.pt").exists())
        time.sleep(0.3)
        p.send_signal(signal.SIGTERM)
        stdout, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 128 + signal.SIGTERM, stdout
    st = status(repo, a)
    assert st["state"] == "killed" and st["resumed"] is False and st["resume_of"] is None
    assert env_lines(repo, a) == ["None"]
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert env_lines(repo, a) == ["None", "1"]  # outputs kept, TGJEPA_RESUME=1
    assert (repo / a / "train_state.pt").exists() and ledger(repo) == [a, a]
    st = status(repo, a)
    assert st["state"] == "succeeded" and st["attempt"] == 2 and st["resumed"] is True and st["resume_of"] == 1
    assert json.loads((repo / "logs" / a / "attempt2.json").read_text())["resume_of"] == 1
    assert f"] resume {a} " in r.stdout and "attempt 1 killed" in r.stdout
    # resumable is not part of the job's identity: dropping it does not rerun the finished job
    r = run(repo, "--plan", write_plan(tmp_path, [resumable_job(a, "time.sleep(60)")], "p2"), "--gpus", "0")
    assert r.returncode == 0 and ledger(repo) == [a, a] and "skip_done" in r.stdout


def test_retry_after_a_signal_resumes_in_the_same_launch(repo, tmp_path):
    a = rd("a")
    plan = write_plan(tmp_path, [resumable_job(a, "os.kill(os.getpid(), 9)", resumable=True)])
    r = run(repo, "--plan", plan, "--gpus", "0", "--retries", "1")
    assert r.returncode == 0, r.stdout + r.stderr
    a1 = json.loads((repo / "logs" / a / "attempt1.json").read_text())
    assert a1["state"] == "failed" and a1["exit_code"] == -signal.SIGKILL
    st = status(repo, a)
    assert st["attempt"] == 2 and st["resumed"] is True and st["resume_of"] == 1 and "SIGKILL" in r.stdout
    assert env_lines(repo, a) == ["None", "1"]


@pytest.mark.parametrize("case", ["same", "not_resumable", "force", "code_commit", "argv", "no_train_state",
                                  "ordinary_failure"])
def test_resume_only_when_everything_matches(repo, tmp_path, case):
    """Attempt 1 fails with exit 128 + SIGTERM (stopped; exit 1 for ordinary_failure), attempt 2 starts in a new
    launch after `case`: only `same` resumes; every other case starts fresh (outputs cleared, no TGJEPA_RESUME)."""
    a = rd("a")
    first = "sys.exit(1)" if case == "ordinary_failure" else "sys.exit(128 + 15)"
    plan = write_plan(tmp_path, [resumable_job(a, first, resumable=None if case == "not_resumable" else True)])
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 1 and status(repo, a)["state"] == "failed", r.stdout + r.stderr
    extra = []
    if case == "force":
        extra = ["--force", a]
    elif case == "code_commit":
        (repo / "tgjepa" / "__init__.py").write_text("x = 2\n")
        git(repo, "commit", "-qam", "change code")
    elif case == "argv":
        plan = write_plan(tmp_path, [resumable_job(a, first, resumable=True, sleep=0.01)], "p2")
    elif case == "no_train_state":
        (repo / a / "train_state.pt").unlink()
    r = run(repo, "--plan", plan, "--gpus", "0", *extra)
    assert r.returncode == 0, r.stdout + r.stderr
    st = status(repo, a)
    assert st["attempt"] == 2 and st["state"] == "succeeded"
    if case == "same":
        assert env_lines(repo, a) == ["None", "1"] and st["resumed"] is True and st["resume_of"] == 1
        assert f"] resume {a} " in r.stdout and "SIGTERM" in r.stdout
    else:
        assert env_lines(repo, a) == ["None"] and st["resumed"] is False and st["resume_of"] is None
        assert f"] fresh {a} " in r.stdout


def test_interrupted_attempts_resumable_flag_and_squeue_cache(tmp_path):
    mod = load_runner_module()
    f = mod.interrupted
    assert f({"state": "killed", "exit_code": -15}) == "killed" and f({"state": "lost", "exit_code": None}) == "lost"
    for rc, name in ((-9, "SIGKILL"), (-15, "SIGTERM"), (143, "SIGTERM"), (137, "SIGKILL"), (130, "SIGINT"),
                     (129, "SIGHUP")):
        assert name in f({"state": "failed", "exit_code": rc})
    for rc in (0, 1, 2, 139, None):  # 139 = 128 + SIGSEGV: a crash, not a stop
        assert f({"state": "failed", "exit_code": rc}) is None
    assert f({"state": "succeeded", "exit_code": 0}) is None and f({"state": "running"}) is None
    with pytest.raises(SystemExit):
        mod.load_plans([write_plan(tmp_path, [job(rd("a"), resumable="yes")])])
    jobs, _ = mod.load_plans([write_plan(tmp_path, [job(rd("a")), job(rd("b"), resumable=True)], "p2")])
    assert jobs[rd("a")]["resumable"] is False and jobs[rd("b")]["resumable"] is True
    # squeue: at most one query per SLURM job per minute
    calls = tmp_path / "calls"
    squeue = tmp_path / "squeue"
    squeue.write_text(f'#!/bin/sh\necho x >> "{calls}"\necho RUNNING\n')
    squeue.chmod(0o755)
    mod.SQUEUE = str(squeue)
    holder = {"slurm_job_id": "777", "slurm_node": "n1"}
    assert not mod.slurm_job_gone(holder) and not mod.slurm_job_gone(holder)
    assert calls.read_text().split() == ["x"] and mod.SQUEUE_TTL_S >= 60


# ----------------------------------------------------------------------------- report
def test_collect_report_reads_runner_logs(repo, tmp_path):
    a, b = rd("a"), rd("b")
    plan = write_plan(tmp_path, [job(a), job(b, rc=3)])
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 1
    spec = importlib.util.spec_from_file_location("collect_report_script", ROOT / "scripts" / "collect_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    table, issues = mod.runs_table(mod.run_records(repo / "logs", "runs", ["ds"]))
    assert f"| {a} | succeeded | 1 |" in table and f"| {b} | failed | 1 |" in table
    assert len(issues) == 1 and b in issues[0] and "exit 3" in issues[0]


# ----------------------------------------------------------------------------- review regressions
def test_code_change_during_launch_stops_new_runs_and_is_not_reused(repo, tmp_path):
    a, b = rd("a"), rd("b")
    plan = write_plan(tmp_path, [job(a, sleep=1.0), job(b, deps=[a])])
    # an uncommitted edit while a runs: b must not start on edited code, a is not reused once the edit is reverted
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                         env=runner_env())
    try:
        assert wait_for(lambda: (repo / a / "pid").exists())
        (repo / "tgjepa" / "__init__.py").write_text("x = 2  # experimental edit\n")
        stdout, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 3, stdout
    assert "code_changed" in stdout and ledger(repo) == [a]
    assert status(repo, a)["state"] == "succeeded" and "+dirty." in status(repo, a)["code_changed_during_run"]
    git(repo, "checkout", "--", "tgjepa/__init__.py")
    r = run(repo, "--plan", plan, "--gpus", "0")
    assert r.returncode == 0, r.stdout + r.stderr
    assert ledger(repo) == [a, a, b]
    # a commit during the launch: same, and the next launch reruns everything at the new commit
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0", "--force", a), stdout=subprocess.PIPE,
                         text=True, env=runner_env())
    try:
        assert wait_for(lambda: ledger(repo).count(a) == 3)
        (repo / "tgjepa" / "__init__.py").write_text("x = 3\n")
        git(repo, "commit", "-qam", "fix")
        stdout, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 3 and ledger(repo).count(b) == 1, stdout
    assert run(repo, "--plan", plan, "--gpus", "0").returncode == 0
    assert [ledger(repo).count(x) for x in (a, b)] == [4, 2]


def test_closed_stdout_and_sighup_still_kill_every_run(repo, tmp_path):
    """`run_plan.py run ... | tee` and the SSH session ends: SIGHUP, and every print hits a closed pipe."""
    a, b = rd("a"), rd("b")
    plan = write_plan(tmp_path, [job(a, sleep=60), job(b, sleep=60)])
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0,1"), stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, env=runner_env())
    try:
        assert wait_for(lambda: all((repo / x / "pid").exists() for x in (a, b)))
        time.sleep(0.3)
        pids = [int((repo / x / "pid").read_text()) for x in (a, b)]
        p.stdout.close()
        p.stderr.close()
        p.send_signal(signal.SIGHUP)
        p.wait(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 128 + signal.SIGHUP
    assert all(wait_for(lambda: pid_dead(pid), 5) for pid in pids)
    for x in (a, b):
        assert status(repo, x)["state"] == "killed" and not (repo / "logs" / x / ".lock").exists()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ignores file permissions")
def test_unwritable_log_dir_fails_that_run_only_and_orphans_nothing(repo, tmp_path):
    a, b, c = rd("a"), rd("b"), rd("c")
    plan = write_plan(tmp_path, [job(a, sleep=0.8), job(b, sleep=60), job(c, deps=[a])])
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0,1"), stdout=subprocess.PIPE, text=True,
                         env=runner_env())
    ldir = repo / "logs" / a
    try:
        assert wait_for(lambda: all((repo / x / "pid").exists() for x in (a, b)))
        ldir.chmod(0o555)  # stands in for a full / stale shared filesystem when a's end is recorded
        events = lambda: "".join(f.read_text() for f in (repo / "logs" / "launches").glob("*/events.jsonl"))  # noqa
        assert wait_for(lambda: "write_failed" in events())
        time.sleep(0.3)
        b_pid = int((repo / b / "pid").read_text())
        assert p.poll() is None and not pid_dead(b_pid)  # the runner carries on with b
        p.send_signal(signal.SIGTERM)
        stdout, _ = p.communicate(timeout=30)
    finally:
        ldir.chmod(0o755)
        p.kill()
    assert p.returncode == 128 + signal.SIGTERM, stdout
    assert wait_for(lambda: pid_dead(b_pid), 5) and status(repo, b)["state"] == "killed"
    assert c not in ledger(repo) and "blocked" in stdout  # a counts as failed: its record is missing


def test_orphan_of_sigkilled_runner_is_killed_and_its_gpu_not_double_booked(repo, tmp_path):
    a, c = rd("a"), rd("c")
    pre = "first = not os.path.exists('m_a'); open('m_a', 'a').close(); first and time.sleep(60)"
    plan = write_plan(tmp_path, [job(a, pre=pre, sleep=0.2), job(c, sleep=0.2)])
    p1 = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.DEVNULL,
                          env=runner_env())
    lock = repo / "logs" / a / ".lock"
    orphan = None
    try:
        def recorded():
            dev = list((repo / "logs" / "gpus").glob("*/*.lock"))
            return (lock.exists() and "child_start" in lock.read_text() and len(dev) == 1
                    and "child_start" in dev[0].read_text() and (repo / a / "pid").exists())
        assert wait_for(recorded)
        orphan = int((repo / a / "pid").read_text())
        p1.send_signal(signal.SIGKILL)  # kill -9 of the runner: its run keeps going, nobody will record it
        p1.wait()
        time.sleep(0.2)
        assert not pid_dead(orphan)
        r = run(repo, "--plan", plan, "--gpus", "0")
    finally:
        p1.kill()
        if orphan and not pid_dead(orphan):
            os.kill(orphan, signal.SIGKILL)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "orphan_killed" in r.stdout and pid_dead(orphan)
    assert r.stdout.index("orphan_killed") < r.stdout.index("] start ")  # GPU free before anything starts on it
    assert ledger(repo) == [a, a, c]
    assert json.loads((repo / "logs" / a / "attempt1.json").read_text())["state"] == "lost"
    assert status(repo, a)["attempt"] == 2 and out(repo, c)["start"] >= out(repo, a)["end"]


def test_two_runners_on_one_host_never_share_a_gpu(repo, tmp_path):
    p1 = write_plan(tmp_path, [job(rd(f"a{i}"), sleep=0.4) for i in range(2)], "p1")
    p2 = write_plan(tmp_path, [job(rd(f"b{i}"), sleep=0.4) for i in range(2)], "p2")
    procs = [subprocess.Popen(cmd(repo, "run", "--plan", p, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                              env=runner_env()) for p in (p1, p2)]
    try:
        outs = [p.communicate(timeout=60)[0] for p in procs]
    finally:
        for p in procs:
            p.kill()
    assert all(p.returncode == 0 for p in procs), outs
    iv = sorted((out(repo, rd(n))["start"], out(repo, rd(n))["end"]) for n in ("a0", "a1", "b0", "b1"))
    assert all(s2 >= e1 for (_, e1), (s2, _) in zip(iv, iv[1:])), iv
    assert any("gpu_busy" in o for o in outs)


def test_dep_rerun_by_another_runner_is_rechecked_before_start(repo, tmp_path):
    x, y, z = rd("x"), rd("y"), rd("z")
    plan = write_plan(tmp_path, [job(x), job(z, sleep=1.0, priority=9), job(y, deps=[x])])
    assert run(repo, "--plan", plan, "--gpus", "0", "--only", x).returncode == 0
    st_x = status(repo, x)
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                         env=runner_env())
    try:
        assert wait_for(lambda: (repo / z / "pid").exists())
        # meanwhile a runner on another node (e.g. at another commit) takes x over and reruns it
        lock = write_lock(repo, x, host="other-node", pid=1, uid="other-x")
        (repo / "logs" / x / "status.json").write_text(json.dumps(dict(st_x, state="running", uid="other-x")))
        assert wait_for(lambda: (repo / z / "out.json").exists())
        time.sleep(1.0)
        assert ledger(repo) == [x, z] and p.poll() is None  # y waits for x
        (repo / "logs" / x / "status.json").write_text(json.dumps(dict(st_x, uid="other-x", launch_id="other",
                                                                       attempt=2)))
        lock.unlink()
        t_done = time.time()
        stdout, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 0, stdout
    assert ledger(repo) == [x, z, y] and "dep_changed" in stdout
    assert out(repo, y)["start"] >= t_done and status(repo, y)["dep_runs"][x][:2] == ["other", 2]


def test_foreign_locks_of_ended_attempts_or_ended_slurm_jobs_are_broken(repo, tmp_path):
    a, b, c = rd("a"), rd("b"), rd("c")
    plan = write_plan(tmp_path, [job(a), job(b), job(c)])
    # a: the other node recorded the attempt as ended long ago, then died before deleting the lock
    write_lock(repo, a, host="node-a", pid=1, uid="ua")
    (repo / "logs" / a / "status.json").write_text(json.dumps(
        {"run_dir": a, "uid": "ua", "state": "killed", "end_unix": time.time() - 1000, "attempt": 1}))
    # b: its runner ran inside SLURM job 4242, which has ended; c: inside SLURM job 4343, still running
    write_lock(repo, b, host="node-b", pid=1, uid="ub", slurm_job_id="4242", slurm_node="node-b")
    lock_c = write_lock(repo, c, host="node-c", pid=1, uid="uc", slurm_job_id="4343", slurm_node="node-c")
    squeue = tmp_path / "squeue"
    squeue.write_text('#!/bin/sh\ncase "$*" in *4343*) echo RUNNING;; esac\nexit 0\n')
    squeue.chmod(0o755)
    p = subprocess.Popen(cmd(repo, "run", "--plan", plan, "--gpus", "0"), stdout=subprocess.PIPE, text=True,
                         env=runner_env({"TGJEPA_SQUEUE": str(squeue)}))
    try:
        assert wait_for(lambda: all((repo / x / "out.json").exists() for x in (a, b)))
        time.sleep(0.8)
        assert c not in ledger(repo) and p.poll() is None
        lock_c.unlink()
        stdout, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 0, stdout
    assert stdout.count("stale_lock_broken") == 2 and sorted(ledger(repo)) == [a, b, c]


def test_lock_is_never_seen_empty_and_a_fresh_unreadable_lock_is_not_broken(tmp_path):
    mod = load_runner_module()
    p = tmp_path / ".lock"
    old = time.time() - 1000
    p.write_text("")
    os.utime(p, (old, old))
    state, holder, st = mod.lock_state(p)
    assert state == "stale" and holder is None
    # before it is broken, the old lock goes and another runner creates a new one it has not written yet
    p.unlink()
    p.write_text("")
    assert not mod.break_stale_lock(p, holder, st) and p.exists()
    os.utime(p, (old, old))  # an unchanged old unreadable lock is broken
    state, holder, st = mod.lock_state(p)
    assert mod.break_stale_lock(p, holder, st) and not p.exists()
    ok, _, _, _ = mod.lock_acquire(p, {"uid": "u1", "host": "h"})
    assert ok and json.loads(p.read_text())["uid"] == "u1"
    assert [f.name for f in tmp_path.iterdir()] == [".lock"]  # no temp file left behind
    ok, state, holder, _ = mod.lock_acquire(p, {"uid": "u2", "host": "h"})
    assert not ok and state == "held" and holder["uid"] == "u1"


def test_runs_import_tgjepa_from_this_checkout(repo, tmp_path):
    other = tmp_path / "other"  # e.g. the checkout an editable install points to
    (other / "tgjepa").mkdir(parents=True)
    (other / "tgjepa" / "__init__.py").write_text("x = 'other'\n")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "probe.py").write_text(
        "import json, os, tgjepa\nos.makedirs('runs/ds/p/seed0', exist_ok=True)\n"
        "json.dump({'file': tgjepa.__file__}, open('runs/ds/p/seed0/out.json', 'w'))\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "probe")
    p = rd("p")
    plan = write_plan(tmp_path, [{"run_dir": p, "outputs": [p], "dataset": "ds", "kind": "cpu",
                                  "argv": ["python", "scripts/probe.py"], "deps": [], "priority": 0}])
    r = run(repo, "--plan", plan, env={"PYTHONPATH": str(other)})
    assert r.returncode == 0, r.stdout + r.stderr
    assert Path(out(repo, p)["file"]).resolve() == (repo / "tgjepa" / "__init__.py").resolve()
    assert status(repo, p)["tgjepa_path"] == str((repo / "tgjepa").resolve())
    # a finder that resolves tgjepa to another checkout ahead of the path is refused
    (other / "sitecustomize.py").write_text(textwrap.dedent(f"""\
        import importlib.util, sys
        class _Other:
            @classmethod
            def find_spec(cls, name, path=None, target=None):
                if name == 'tgjepa':
                    return importlib.util.spec_from_file_location(
                        'tgjepa', {str(other / 'tgjepa' / '__init__.py')!r},
                        submodule_search_locations=[{str(other / 'tgjepa')!r}])
        sys.meta_path.insert(0, _Other)
        """))
    r = run(repo, "--plan", plan, "--force", p, env={"PYTHONPATH": str(other)})
    assert r.returncode == 2 and "pip install -e ." in r.stderr and str(other) in r.stderr


def test_prepare_loads_each_dataset_once_before_its_runs(repo, tmp_path):
    code = ("import sys; open('ledger.txt', 'a').write('prepare:' + sys.argv[1] + chr(10)); "
            "sys.exit(3 if sys.argv[1] == 'd2' else 0)")
    a, b, c, d = rd("a"), rd("b"), rd("c"), rd("d")
    jobs = [job(a, dataset="d1"), job(b, dataset="d1"), job(c, dataset="d2"), job(d, dataset="d1", deps=[c])]
    plan = write_plan(tmp_path, jobs)
    r = run(repo, "--plan", plan, "--gpus", "0", "--prepare-code", code, prepare=True)
    assert r.returncode == 1, r.stdout + r.stderr
    assert ledger(repo)[:2] == ["prepare:d1", "prepare:d2"] and sorted(ledger(repo)[2:]) == [a, b]
    assert "preparing dataset d2 failed" in r.stdout and f"blocked  {d}" in r.stdout
    st1 = json.loads((repo / "logs" / "prepare" / "d1" / "status.json").read_text())
    st2 = json.loads((repo / "logs" / "prepare" / "d2" / "status.json").read_text())
    assert st1["state"] == "succeeded" and st2["state"] == "failed" and st2["exit_code"] == 3
    assert not (repo / "logs" / "prepare" / "d1" / ".lock").exists()
    # nothing to run: nothing to prepare
    r = run(repo, "--plan", write_plan(tmp_path, jobs[:2], "p2"), "--gpus", "0", "--prepare-code", code, prepare=True)
    assert r.returncode == 0 and ledger(repo).count("prepare:d1") == 1
    # a later `run` skips a dataset already prepared at this code commit (many runners start together)
    e = rd("e")
    r = run(repo, "--plan", write_plan(tmp_path, [job(e, dataset="d1")], "p3"), "--gpus", "0", "--prepare-code", code,
            prepare=True)
    assert r.returncode == 0 and ledger(repo).count("prepare:d1") == 1 and e in ledger(repo)
    # `prepare` alone (e.g. on a login node): every dataset of the plan
    r = run(repo, "--plan", plan, "--prepare-code", code, sub="prepare")
    assert r.returncode == 1 and ledger(repo).count("prepare:d1") == 2 and ledger(repo).count("prepare:d2") == 2


def test_gpus_must_be_within_cuda_visible_devices(repo, tmp_path):
    plan = write_plan(tmp_path, [job(rd("a"))])
    r = run(repo, "--plan", plan, "--gpus", "0,1", env={"CUDA_VISIBLE_DEVICES": "3,5"})
    assert r.returncode == 2 and "not in this process's CUDA_VISIBLE_DEVICES" in r.stderr and ledger(repo) == []
    r = run(repo, "--plan", plan, "--gpus", "5", env={"CUDA_VISIBLE_DEVICES": "3,5"})
    assert r.returncode == 0 and out(repo, rd("a"))["cvd"] == "5"


def test_outputs_cleared_through_symlinked_runs_dir(repo, tmp_path):
    scratch = tmp_path / "scratch" / "runs"  # runs/ on scratch storage, as under home-directory quotas
    (scratch / "ds" / "a" / "seed0").mkdir(parents=True)
    (scratch / "ds" / "a" / "seed0" / "old_ckpt.pt").write_text("old")
    (repo / "runs").symlink_to(scratch)
    r = run(repo, "--plan", write_plan(tmp_path, [job(rd("a"))]), "--gpus", "0")
    assert r.returncode == 0 and "output_not_cleared" not in r.stdout, r.stdout
    assert not (scratch / "ds" / "a" / "seed0" / "old_ckpt.pt").exists()
    assert (scratch / "ds" / "a" / "seed0" / "out.json").exists()


def test_code_paths_cover_run_code_but_not_report_scripts():
    """Report/analysis scripts (summarize.py, collect_report.py, stats) must not change the runs' code commit:
    an edit there would otherwise make every finished run 'not done'."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_plan_mod", Path(__file__).resolve().parents[1] / "scripts" / "run_plan.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_plan_mod"] = mod  # dataclasses look the module up while executing it
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("run_plan_mod", None)
    assert "scripts/summarize.py" not in mod.CODE_PATHS
    assert "scripts/collect_report.py" not in mod.CODE_PATHS
    for p in ("tgjepa", "configs", "scripts/train_supervised.py", "scripts/pretrain.py"):
        assert p in mod.CODE_PATHS


def test_slots_of_one_gpu_share_one_probe(tmp_path, monkeypatch):
    """Each physical GPU is probed once; all its slots get the same UUID, description and env key, and slot 0 uses
    the plain device lock (a failed second probe cannot split one GPU into differently named locks)."""
    from types import SimpleNamespace
    m = load_runner_module()
    calls = []
    monkeypatch.setattr(m, "load_plans", lambda plans: ({n: {"kind": "gpu"} for n in "abc"}, ["t"]))
    monkeypatch.setattr(m, "code_identity", lambda repo: {"commit": "c", "code_commit": "c", "dirty": False})
    monkeypatch.setattr(m, "torch_info", lambda: ("t", "t"))
    monkeypatch.setattr(m, "gpu_slots", lambda gpus: (["0"], "--gpus"))
    replies = iter([("Fake A100, 1, 40000 MiB", "GPU-A"), (None, None)])
    monkeypatch.setattr(m, "gpu_query", lambda d: (calls.append(d), next(replies))[1])
    r = m.Runner(SimpleNamespace(repo=tmp_path, logs_root="logs", plan=["t"], only=None, gpus="0", slots_per_gpu=3,
                                 lock_recheck=60), "run")
    assert calls == ["0"] and r.gpus == ["0#0", "0#1", "0#2"]
    assert len({r.gpu_uuid[g] for g in r.gpus}) == 1 and len({r.gpu_key[g] for g in r.gpus}) == 1
    assert [r.dev_lock(g).name for g in r.gpus] == ["GPU-A.lock", "GPU-A_1.lock", "GPU-A_2.lock"]
