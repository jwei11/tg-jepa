"""Modal launcher for the TG-JEPA experiments: all compute and storage on Modal.

Code. The image holds `git archive <HEAD>` of this repo, so every run is pinned to a commit
(recorded in each run's log metadata). Launching refuses if tracked files under tgjepa/, configs/,
tests/, pyproject.toml or the experiment scripts differ from HEAD (the image would not contain them).

Storage. Volume `tgjepa-store`, mounted at /vol:
  /vol/data/<tgb dir>/                     py-tgb dataset files, written once by `prepare`
  /vol/runs/<dataset>/<setup>/seed<k>/     run dirs exactly as in the README (also runs_bench/... for benchmarks)
  /vol/logs/<run dir>/attempt<n>.log       full stdout+stderr of attempt n
  /vol/logs/<run dir>/attempt<n>.json      argv, commit, GPU, container, start/end, wall-clock, exit code,
                                           GPU utilisation / memory and process RSS samples
  /vol/logs/<run dir>/status.json          copy of the latest attempt's json
  /vol/logs/launches/<launch id>/          plan.json, status.json (live), events.jsonl
  /vol/logs/env/, /vol/logs/tests/         environment reports, pytest output

Execution. Each run is one subprocess running exactly the plan's command line (README commands) with
cwd = the repo root in the container and CUDA_VISIBLE_DEVICES=0 (one GPU per container). The run writes to
container-local disk; when it exits, its run dir replaces the one on the Volume (as a local rerun would:
"starting a run deletes the previous results") and the Volume is committed. A fine-tune first gets the run
dirs it depends on (its pretraining run) copied in. All Volume access in a container is serialised by a lock,
so no file is open on the Volume during a reload/commit. A modal.Dict claim per run dir guarantees that two
processes never write the same run dir, also across launches.

Scheduling (`orchestrate`, a CPU container): a dependency DAG over the plan's jobs. A job starts when every
dependency succeeded (in this launch, or earlier with status.json state=succeeded); it is skipped if it already
succeeded at the same commit (unless --force). At most TGJEPA_MAX_GPUS GPU containers, each running up to
TGJEPA_PER_GPU runs at once (small datasets; tgbl-review runs get a whole GPU). Infra failures (preemption,
container loss) are retried from scratch (no resume exists); a run that exits non-zero is retried once, then
marked failed and its dependents are blocked.

Usage, from the repo root (Modal CLI; GPU type and packing are read from the environment at launch):
  TGJEPA_GPU=L4 modal run scripts/modal_sweep.py::tests
  modal run scripts/modal_sweep.py::prepare --datasets tgbl-wiki-v2,tgbl-uci
  TGJEPA_GPU='H100!' TGJEPA_PER_GPU=2 modal run --detach scripts/modal_sweep.py::launch --plan sweeps/main_wiki.json
  modal run scripts/modal_sweep.py::status --launch-id <id>
  modal run scripts/modal_sweep.py::summarize --args "--delta B_jepa_ft C_jepa_frozen D_cpc_ft --ref A_scratch"
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

GPU = os.environ.get("TGJEPA_GPU", "L4")
PER_GPU = int(os.environ.get("TGJEPA_PER_GPU", "1"))
MAX_GPUS = int(os.environ.get("TGJEPA_MAX_GPUS", "10"))
LARGE_MEM_MB = int(os.environ.get("TGJEPA_LARGE_MEM_MB", "98304"))

REPO = Path("/root/tg-jepa")
VOL_MOUNT = Path("/vol")
LOGS = VOL_MOUNT / "logs"
DAY = 24 * 3600

PINS = [
    "torch_geometric==2.8.1",
    "py-tgb==2.3.0",
    "numpy==2.2.6",
    "pandas==2.3.3",
    "pyyaml==6.0.3",
    "tqdm==4.70.1",
    "scipy==1.15.3",
    "pytest==9.2.0",
]
# experiment code: what a run executes. CODE_COMMIT = last commit touching these paths; runs are compared and
# "already succeeded" is decided on it, so launcher-only commits do not invalidate finished runs.
CODE_PATHS = ["tgjepa", "configs", "pyproject.toml", "scripts/train_supervised.py", "scripts/pretrain.py",
              "scripts/run_edgebank.py", "scripts/edgebank_tgb_reference.py", "scripts/summarize.py"]
# tracked paths that must match HEAD at launch (the image is built from HEAD, not the working tree)
GUARDED = CODE_PATHS + ["tests", "sweeps"]


def _local_source() -> tuple[str, str, Path | None, str]:
    """(HEAD commit, code commit, path of the extracted `git archive HEAD`, sha256 of this launcher). Locally only."""
    here = Path(__file__).resolve()
    launcher_sha = hashlib.sha256(here.read_bytes()).hexdigest()[:16]
    if not modal.is_local():
        return (os.environ.get("TGJEPA_COMMIT", "unknown"), os.environ.get("TGJEPA_CODE_COMMIT", "unknown"), None,
                os.environ.get("TGJEPA_LAUNCHER_SHA", launcher_sha))
    root = here.parents[1]
    git = lambda *a: subprocess.check_output(["git", "-C", str(root), *a], text=True).strip()  # noqa: E731
    commit = git("rev-parse", "HEAD")
    code_commit = git("log", "-1", "--format=%H", "--", *CODE_PATHS)
    dirty = git("status", "--porcelain", "--", *GUARDED)
    if dirty and os.environ.get("TGJEPA_ALLOW_DIRTY") != "1":
        raise SystemExit(f"refusing to launch: tracked experiment files differ from HEAD {commit[:10]} "
                         f"(the image is built from HEAD):\n{dirty}")
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "tgjepa-modal" / commit
    if not (cache / "pyproject.toml").exists():
        cache.mkdir(parents=True, exist_ok=True)
        tar = subprocess.Popen(["git", "-C", str(root), "archive", commit], stdout=subprocess.PIPE)
        subprocess.check_call(["tar", "-x", "-C", str(cache)], stdin=tar.stdout)
        if tar.wait() != 0:
            raise SystemExit("git archive failed")
    return commit, code_commit, cache, launcher_sha


COMMIT, CODE_COMMIT, SRC_DIR, LAUNCHER_SHA = _local_source()

image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("procps")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install(*PINS)
    .env({"TGJEPA_COMMIT": COMMIT, "TGJEPA_CODE_COMMIT": CODE_COMMIT, "TGJEPA_LAUNCHER_SHA": LAUNCHER_SHA, "TGJEPA_GPU": GPU,
          "TGJEPA_PER_GPU": str(PER_GPU), "TGJEPA_MAX_GPUS": str(MAX_GPUS), "PYTHONUNBUFFERED": "1"})
)
if SRC_DIR is not None:
    image = image.add_local_dir(str(SRC_DIR), str(REPO), copy=True)
image = image.run_commands(f"cd {REPO} && pip install --no-deps -e . && mkdir -p data runs runs_bench")

app = modal.App("tgjepa", image=image)
vol = modal.Volume.from_name("tgjepa-store", create_if_missing=True)
claims = modal.Dict.from_name("tgjepa-claims", create_if_missing=True)

VOL_LOCK = threading.Lock()
_DATA_READY: set[str] = set()


# ----------------------------------------------------------------------------- volume helpers
def _retry(fn, what: str, tries: int = 120, delay: float = 5.0):
    for i in range(tries):
        try:
            return fn()
        except RuntimeError as e:  # e.g. "open files preventing the operation"
            if i == tries - 1:
                raise
            print(f"[vol] {what} failed ({e}); retry {i + 1}", flush=True)
            time.sleep(delay)


def _reload():
    _retry(vol.reload, "reload")


def _commit():
    _retry(vol.commit, "commit")


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    os.replace(tmp, path)


def _read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _tgb_dir(dataset: str) -> str:
    """py-tgb stores a dataset under <root>/<name with '-' -> '_'> (TGB name, e.g. tgbl-wiki -> tgbl_wiki)."""
    sys.path.insert(0, str(REPO))
    from tgjepa.data.datasets import TGB_NAME

    return "_".join(TGB_NAME.get(dataset, dataset).split("-"))


def _ensure_dataset(dataset: str) -> None:
    """Copy the dataset from the Volume to container-local data/ once per container (caller holds VOL_LOCK)."""
    d = _tgb_dir(dataset)
    if d in _DATA_READY:
        return
    src, dst = VOL_MOUNT / "data" / d, REPO / "data" / d
    if not src.exists():
        raise RuntimeError(f"dataset {dataset} not on the Volume ({src}); run `prepare` first")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    _DATA_READY.add(d)


def _copy_in(run_dir: str) -> None:
    """Copy a finished dependency run dir from the Volume (caller holds VOL_LOCK)."""
    src, dst = VOL_MOUNT / run_dir, REPO / run_dir
    if not src.exists():
        raise RuntimeError(f"dependency {run_dir} not on the Volume")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _next_attempt(run_dir: str) -> int:
    d = LOGS / run_dir
    return 1 + (len(list(d.glob("attempt*.json"))) if d.exists() else 0)


# ----------------------------------------------------------------------------- resource sampler
class _Sampler(threading.Thread):
    """Every `every` s: whole-GPU utilisation / memory (nvidia-smi) and the run process's RSS."""

    def __init__(self, pid: int, every: float = 10.0):
        super().__init__(daemon=True)
        self.pid, self.every = pid, every
        self.util, self.mem, self.rss = [], [], []
        self._stop = threading.Event()

    def run(self):
        while not self._stop.wait(self.every):
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                    text=True, timeout=20)
                u, m = out.strip().splitlines()[0].split(",")
                self.util.append(float(u))
                self.mem.append(float(m))
            except Exception:  # noqa: BLE001 - CPU containers have no nvidia-smi
                pass
            try:
                for line in Path(f"/proc/{self.pid}/status").read_text().splitlines():
                    if line.startswith("VmRSS:"):
                        self.rss.append(int(line.split()[1]) / 1024)
            except OSError:
                pass

    def stop(self) -> dict:
        self._stop.set()
        s = lambda xs, f: round(f(xs), 1) if xs else None  # noqa: E731
        return {"gpu_util_mean": s(self.util, lambda x: sum(x) / len(x)), "gpu_util_max": s(self.util, max),
                "gpu_mem_used_max_mib": s(self.mem, max), "rss_max_mib": s(self.rss, max), "n_samples": len(self.util)}


def _gpu_name() -> str | None:
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                        "--format=csv,noheader"], text=True, timeout=30).strip()
    except Exception:  # noqa: BLE001
        return None


_ACTIVE = {"n": 0}
_ACTIVE_LOCK = threading.Lock()


# ----------------------------------------------------------------------------- one run
def _run_job(job: dict, meta: dict) -> dict:
    rd = job["run_dir"]
    uid = f"{meta['launch_id']}:{rd}:{job.get('try', 1)}"
    if not claims.put(rd, uid, skip_if_exists=True):
        cur = claims.get(rd)
        if cur != uid:
            return {"run_dir": rd, "state": "refused", "reason": f"run dir claimed by {cur}"}
    with _ACTIVE_LOCK:
        _ACTIVE["n"] += 1
        co_running = _ACTIVE["n"]
    try:
        with VOL_LOCK:
            _reload()
            if job.get("dataset"):
                _ensure_dataset(job["dataset"])
            for dep in job.get("deps", []):
                _copy_in(dep)
            attempt = _next_attempt(rd)
        outputs = job.get("outputs", [rd])
        for o in outputs:  # stale copy from an earlier input in this container
            if (REPO / o).exists() and o not in job.get("deps", []):
                shutil.rmtree(REPO / o)
        log_local = Path("/tmp/tgjepa-logs") / rd / f"attempt{attempt}.log"
        log_local.parent.mkdir(parents=True, exist_ok=True)
        info = {
            "run_dir": rd, "attempt": attempt, "argv": job["argv"], "kind": job.get("kind"), "deps": job.get("deps", []),
            "commit": COMMIT, "code_commit": CODE_COMMIT, "launcher_sha": LAUNCHER_SHA, "launch_id": meta["launch_id"], "plan": meta.get("plan"),
            "gpu_request": GPU, "per_gpu": PER_GPU, "gpu": _gpu_name(), "container": os.environ.get("MODAL_TASK_ID"),
            "co_running_at_start": co_running, "start_unix": time.time(),
            "start": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
        if job.get("omp_threads"):
            env["OMP_NUM_THREADS"] = str(job["omp_threads"])
        p = subprocess.Popen(job["argv"], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env=env, bufsize=1)
        sampler = _Sampler(p.pid)
        sampler.start()
        tag = rd.split("/", 1)[-1]
        with open(log_local, "w") as lf:
            lf.write(f"# {json.dumps({k: info[k] for k in ['run_dir', 'attempt', 'argv', 'commit', 'gpu', 'start']})}\n")
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                print(f"[{tag}] {line}", end="", flush=True)
        rc = p.wait()
        info.update(sampler.stop())
        info.update({"exit_code": rc, "end_unix": time.time(), "end": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                     "state": "succeeded" if rc == 0 else "failed"})
        info["wall_minutes"] = round((info["end_unix"] - info["start_unix"]) / 60, 2)
        with VOL_LOCK:
            for o in outputs:  # mirror each run dir: the new run's files replace the old run's
                if (REPO / o).exists():
                    if (VOL_MOUNT / o).exists():
                        shutil.rmtree(VOL_MOUNT / o)
                    shutil.copytree(REPO / o, VOL_MOUNT / o)
            ldir = LOGS / rd
            ldir.mkdir(parents=True, exist_ok=True)
            shutil.copy(log_local, ldir / f"attempt{attempt}.log")
            _write_json(ldir / f"attempt{attempt}.json", info)
            _write_json(ldir / "status.json", info)
            _commit()
        print(f"[{tag}] exit={rc} wall={info['wall_minutes']} min gpu_util_mean={info['gpu_util_mean']}", flush=True)
        return info
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE["n"] -= 1
        try:
            if claims.get(rd) == uid:
                claims.pop(rd)
        except Exception:  # noqa: BLE001
            pass


GPU_KW = dict(volumes={str(VOL_MOUNT): vol}, timeout=DAY, retries=modal.Retries(max_retries=2, initial_delay=10.0),
              scaledown_window=120)


@app.function(gpu=GPU, cpu=3.0 * PER_GPU, memory=12288 * PER_GPU, max_containers=MAX_GPUS, **GPU_KW)
@modal.concurrent(max_inputs=PER_GPU)
def run_gpu(job: dict, meta: dict) -> dict:
    return _run_job(job, meta)


@app.function(gpu=GPU, cpu=8.0, memory=LARGE_MEM_MB, max_containers=MAX_GPUS, ephemeral_disk=200 * 1024, **GPU_KW)
def run_gpu_large(job: dict, meta: dict) -> dict:
    return _run_job(job, meta)


@app.function(cpu=2.0, memory=16384, max_containers=8, **GPU_KW)
def run_cpu(job: dict, meta: dict) -> dict:
    return _run_job(job, meta)


RUNNERS = {"gpu": run_gpu, "gpu_large": run_gpu_large, "cpu": run_cpu}


# ----------------------------------------------------------------------------- scheduler
@app.function(cpu=1.0, memory=2048, volumes={str(VOL_MOUNT): vol}, timeout=DAY)
def orchestrate(plan: dict, launch_id: str, force: bool = False, max_tries: int = 2) -> dict:
    jobs = {j["run_dir"]: dict(j) for j in plan["jobs"]}
    assert len(jobs) == len(plan["jobs"]), "duplicate run dirs in plan"
    meta = {"launch_id": launch_id, "plan": plan.get("name"), "commit": COMMIT, "code_commit": CODE_COMMIT}
    ldir = LOGS / "launches" / launch_id
    _reload()
    _write_json(ldir / "plan.json", plan)
    events = open(ldir / "events.jsonl", "a")

    def event(**kw):
        kw["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
        events.write(json.dumps(kw) + "\n")
        events.flush()
        print(f"[orchestrate] {kw}", flush=True)

    state = {rd: "pending" for rd in jobs}
    tries = {rd: 0 for rd in jobs}
    results = {}
    for rd in jobs:
        st = _read_json(LOGS / rd / "status.json")
        if not force and st and st.get("state") == "succeeded" and st.get("code_commit") == CODE_COMMIT:
            state[rd] = "succeeded"
            results[rd] = dict(st, skipped_as_done=True)
            event(ev="skip_done", run_dir=rd)

    def dep_ok(dep):
        if dep in jobs:
            return state[dep] == "succeeded"
        st = _read_json(LOGS / dep / "status.json")
        return bool(st and st.get("state") == "succeeded")

    def dep_dead(dep):
        return dep in jobs and state[dep] in ("failed", "blocked")

    running = {}  # rd -> FunctionCall
    last_status = 0.0
    while True:
        # block jobs whose deps can never succeed
        changed = True
        while changed:
            changed = False
            for rd, j in jobs.items():
                if state[rd] == "pending" and any(dep_dead(d) for d in j.get("deps", [])):
                    state[rd] = "blocked"
                    changed = True
                    event(ev="blocked", run_dir=rd)
        ext_missing = [rd for rd, j in jobs.items() if state[rd] == "pending"
                       and any(d not in jobs and not dep_ok(d) for d in j.get("deps", []))]
        for rd in ext_missing:
            state[rd] = "blocked"
            event(ev="blocked_external_dep", run_dir=rd, deps=jobs[rd].get("deps"))
        # capacity
        n_small = sum(1 for rd in running if jobs[rd]["kind"] == "gpu")
        n_large = sum(1 for rd in running if jobs[rd]["kind"] == "gpu_large")
        n_cpu = sum(1 for rd in running if jobs[rd]["kind"] == "cpu")
        ready = [rd for rd, j in jobs.items() if state[rd] == "pending" and all(dep_ok(d) for d in j.get("deps", []))]
        ready.sort(key=lambda rd: (-jobs[rd].get("priority", 0), list(jobs).index(rd)))
        for rd in ready:
            kind = jobs[rd]["kind"]
            gpus = math.ceil(n_small / PER_GPU) + n_large
            if kind == "gpu":
                if math.ceil((n_small + 1) / PER_GPU) + n_large > MAX_GPUS:
                    continue
                n_small += 1
            elif kind == "gpu_large":
                if gpus + 1 > MAX_GPUS:
                    continue
                n_large += 1
            else:
                if n_cpu >= 8:
                    continue
                n_cpu += 1
            tries[rd] += 1
            jobs[rd]["try"] = tries[rd]
            # a stale claim from an earlier try of this launch (lost container) is ours to clear
            cur = claims.get(rd)
            if cur and str(cur).startswith(f"{launch_id}:{rd}:"):
                claims.pop(rd)
            running[rd] = RUNNERS[kind].spawn(jobs[rd], meta)
            state[rd] = "running"
            event(ev="start", run_dir=rd, kind=kind, attempt_in_launch=tries[rd])
        # poll
        for rd in list(running):
            fc = running[rd]
            try:
                res = fc.get(timeout=0)
            except TimeoutError:
                continue
            except Exception as e:  # noqa: BLE001 - infra failure after Modal's own retries
                res = {"run_dir": rd, "state": "infra_error", "reason": repr(e)}
            del running[rd]
            results[rd] = res
            st = res.get("state")
            if st == "succeeded":
                state[rd] = "succeeded"
            elif st == "refused":
                state[rd] = "failed"
            elif tries[rd] < max_tries:
                state[rd] = "pending"
            else:
                state[rd] = "failed"
            event(ev="end", run_dir=rd, state=st, new_state=state[rd], exit_code=res.get("exit_code"),
                  wall_minutes=res.get("wall_minutes"), reason=res.get("reason"))
        now = time.time()
        done = not running and not any(s == "pending" for s in state.values())
        if done or now - last_status > 60:
            counts = {s: sum(1 for v in state.values() if v == s) for s in sorted(set(state.values()))}
            _write_json(ldir / "status.json", {"launch_id": launch_id, "plan": plan.get("name"), "commit": COMMIT,
                                               "code_commit": CODE_COMMIT,
                                               "gpu": GPU, "per_gpu": PER_GPU, "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                               "counts": counts, "state": state, "running": sorted(running)})
            events.flush()
            _commit()
            last_status = now
        if done:
            break
        time.sleep(15)
    events.close()
    _commit()
    return {"state": state, "results": results}


# ----------------------------------------------------------------------------- utilities
@app.function(cpu=8.0, memory=65536, volumes={str(VOL_MOUNT): vol}, timeout=6 * 3600, ephemeral_disk=200 * 1024)
def prepare_dataset(dataset: str) -> dict:
    """Download + preprocess one dataset with py-tgb into container-local data/, verify that a second load
    changes no file (loading is read-only), then copy it to /vol/data and commit."""
    d = _tgb_dir(dataset)
    code = ("import sys; from tgjepa.data.datasets import load_dataset; "
            "x = load_dataset(sys.argv[1], root='data'); "
            "[print(s, tuple(x.negatives(s)[0].shape), int(x.negatives(s)[1].sum(1).min()), int(x.negatives(s)[1].sum(1).max())) "
            "for s in ['val', 'test']]")
    t0 = time.time()
    out1 = subprocess.run([sys.executable, "-c", code, dataset], cwd=REPO, capture_output=True, text=True)
    t1 = time.time()

    def listing():
        return {str(p.relative_to(REPO / "data")): (p.stat().st_size, p.stat().st_mtime_ns)
                for p in sorted((REPO / "data").rglob("*")) if p.is_file()}

    before = listing()
    out2 = subprocess.run([sys.executable, "-c", code, dataset], cwd=REPO, capture_output=True, text=True)
    after = listing()
    rep = {"dataset": dataset, "tgb_dir": d, "commit": COMMIT, "rc1": out1.returncode, "rc2": out2.returncode,
           "first_load_secs": round(t1 - t0, 1), "second_load_secs": round(time.time() - t1, 1),
           "stdout1": out1.stdout[-5000:], "stderr1": out1.stderr[-5000:], "stdout2": out2.stdout[-3000:],
           "stderr2": out2.stderr[-3000:], "files": {k: v[0] for k, v in after.items()},
           "changed_by_second_load": sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))}
    if out1.returncode == 0 and out2.returncode == 0:
        with VOL_LOCK:
            _reload()
            for top in sorted({k.split("/", 1)[0] for k in after}):
                src, dst = REPO / "data" / top, VOL_MOUNT / "data" / top
                if src.is_dir():
                    if dst.exists():
                        shutil.rmtree(dst)
                    shutil.copytree(src, dst)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(src, dst)
            _write_json(LOGS / "prepare" / f"{dataset}.json", rep)
            _commit()
    return rep


def _env_text() -> str:
    cmds = [
        "nvidia-smi",
        "python --version",
        "python -c \"import torch, sys; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', "
        "torch.backends.cudnn.version(), 'device', torch.cuda.get_device_name() if torch.cuda.is_available() else None)\"",
        "pip freeze",
        "uname -a",
        "lscpu | head -20",
        "nproc",
        "free -g",
    ]
    out = [f"commit {COMMIT}  code_commit {CODE_COMMIT}  launcher {LAUNCHER_SHA}  gpu_request {GPU}  per_gpu {PER_GPU}"]
    for c in cmds:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, cwd=REPO)
        out.append(f"$ {c}\n{r.stdout}{r.stderr}")
    return "\n".join(out)


@app.function(gpu=GPU, cpu=4.0, memory=16384, volumes={str(VOL_MOUNT): vol}, timeout=3600)
def run_tests() -> dict:
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=REPO, capture_output=True, text=True)
    env = _env_text()
    tag = f"{COMMIT[:10]}_{GPU.replace('!', '')}"
    with VOL_LOCK:
        _reload()
        (LOGS / "tests").mkdir(parents=True, exist_ok=True)
        (LOGS / "tests" / f"{tag}.log").write_text(r.stdout + r.stderr)
        (LOGS / "env").mkdir(parents=True, exist_ok=True)
        (LOGS / "env" / f"{tag}.txt").write_text(env)
        _commit()
    return {"rc": r.returncode, "out": r.stdout[-6000:] + r.stderr[-3000:], "secs": round(time.time() - t0, 1), "env": env}


@app.function(cpu=2.0, memory=8192, volumes={str(VOL_MOUNT): vol}, timeout=3600)
def run_summarize(args: list[str]) -> str:
    _reload()
    r = subprocess.run([sys.executable, "scripts/summarize.py", "--runs", str(VOL_MOUNT / "runs"), *args], cwd=REPO,
                       capture_output=True, text=True)
    return r.stdout + r.stderr


@app.function(cpu=1.0, memory=1024, volumes={str(VOL_MOUNT): vol}, timeout=600)
def read_status(launch_id: str) -> dict:
    _reload()
    return _read_json(LOGS / "launches" / launch_id / "status.json") or {}


# ----------------------------------------------------------------------------- local entrypoints
@app.local_entrypoint()
def tests():
    r = run_tests.remote()
    print(r["env"])
    print(r["out"])
    print(f"pytest rc={r['rc']} ({r['secs']} s)")


@app.local_entrypoint()
def prepare(datasets: str):
    for rep in prepare_dataset.map(datasets.split(",")):
        print(json.dumps({k: v for k, v in rep.items() if k not in ("files",)}, indent=1))
        print("files:", json.dumps(rep["files"], indent=1))


@app.local_entrypoint()
def launch(plan: str, force: bool = False, launch_id: str = ""):
    p = json.loads(Path(plan).read_text())
    lid = launch_id or f"{time.strftime('%Y%m%d-%H%M%S')}-{p.get('name', Path(plan).stem)}"
    print(f"launch {lid}: {len(p['jobs'])} jobs, commit {COMMIT[:10]} (code {CODE_COMMIT[:10]}), gpu {GPU} x{PER_GPU}/GPU, max {MAX_GPUS} GPUs",
          flush=True)
    res = orchestrate.remote(p, lid, force)
    counts = {}
    for s in res["state"].values():
        counts[s] = counts.get(s, 0) + 1
    print(f"launch {lid} finished: {counts}")
    for rd, r in res["results"].items():
        print(f"  {rd}: {r.get('state')} exit={r.get('exit_code')} wall={r.get('wall_minutes')} min")


@app.local_entrypoint()
def status(launch_id: str):
    print(json.dumps(read_status.remote(launch_id), indent=1))


@app.local_entrypoint()
def summarize(args: str = ""):
    print(run_summarize.remote(args.split() if args else []))
