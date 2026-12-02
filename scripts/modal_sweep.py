"""Modal launcher for the TG-JEPA experiments: all compute and storage on Modal.

Code. The image holds `git archive <HEAD>` of this repo, so every run is pinned to a commit. CODE_COMMIT (the last
commit touching the experiment code) and ENV_KEY (Python, torch build, package pins, GPU type) are recorded with every
run. Launching refuses if tracked files under tgjepa/, configs/, tests/, sweeps/, pyproject.toml or the scripts
differ from HEAD (the image would not contain them; this launcher itself is mounted from the working tree).

Storage. Volume `tgjepa-store`, mounted at /vol:
  /vol/data/<dataset dir>/                 dataset files, written once by `prepare`
  /vol/runs/<dataset>/<setup>/seed<k>/     run dirs exactly as in the README (runs_bench/... for benchmarks)
  /vol/logs/<run dir>/attempt<n>.log       full stdout+stderr of attempt n (copied every 5 min while it runs)
  /vol/logs/<run dir>/attempt<n>.json      argv, commits, env, GPU, container, start/end, wall-clock, exit code, the
                                           dependency attempts it consumed, GPU utilisation / memory, process RSS.
                                           Written with state=running at the start, so lost attempts stay visible.
  /vol/logs/<run dir>/status.json          the latest attempt's json
  /vol/logs/launches/<launch id>/          plan.json, status.json (live), events.jsonl

Execution. Each run is one subprocess running exactly the plan's command line (README commands) with cwd = the repo
root in the container and CUDA_VISIBLE_DEVICES=0 (one GPU per container). As a local run would ("starting a run
deletes the previous results"), starting an attempt deletes the run dir on the Volume and marks status.json running;
the run writes to container-local disk; when it exits, its run dir is copied to the Volume and status.json updated.
Fine-tunes first get the run dirs they depend on (their pretraining run) copied in. All Volume access in a container
is serialised by one lock, so no file is open on the Volume during a reload/commit.

Run-dir exclusivity. A lease in modal.Dict `tgjepa-claims` per run dir: {uid, hb}. A runner acquires it atomically
(put if absent), refreshes hb every 60 s, and releases it at the end. A lease whose heartbeat is older than
LEASE_STALE_S (its container died) can be taken over. A runner that cannot get the lease does nothing and reports
`refused`; the scheduler retries it later (never clears a lease itself).

Scheduling (`orchestrate`, a CPU container). A dependency DAG over the plan's jobs. A job starts when every
dependency succeeded (in this launch, or earlier at the same CODE_COMMIT and ENV_KEY). A job is skipped if it already
succeeded at the same CODE_COMMIT and ENV_KEY and consumed the dependency attempts that are still current (unless
--force). Up to TGJEPA_MAX_GPUS GPU containers; small-dataset runs share a GPU TGJEPA_PER_GPU at a time, large ones
(GoogleLocal) get a whole GPU, and while small runs are waiting, large runs hold at most TGJEPA_LARGE_CAP GPUs.
A poll that fails on the client side is retried, never taken as the end of the run. A run whose container is lost
is rerun from scratch (no resume exists) up to max_tries; a run that exits non-zero likewise; then it is marked
failed and its dependents are blocked.

Usage, from the repo root (Modal CLI; GPU type and packing are read from the environment at launch):
  TGJEPA_GPU=L40S modal run scripts/modal_sweep.py::tests
  modal run scripts/modal_sweep.py::prepare --datasets tgbl-wiki-v2,tgbl-uci,GoogleLocal
  TGJEPA_GPU=L40S modal run --detach scripts/modal_sweep.py::launch --plan sweeps/main_all.json  # returns at once
  modal run scripts/modal_sweep.py::status --launch-id <id>
  modal run scripts/modal_sweep.py::summarize --args "--delta B_jepa_ft C_jepa_frozen D_cpc_ft --ref A_scratch"
  modal run scripts/modal_sweep.py::report      # scripts/collect_report.py -> /vol/reports/report_<time>.md
  modal run scripts/modal_sweep.py::archive     # runs/ + logs/ -> /vol/archives/*.tar.gz (no checkpoints)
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
import traceback
import uuid
from pathlib import Path

import modal

GPU = os.environ.get("TGJEPA_GPU", "L40S")
PER_GPU = int(os.environ.get("TGJEPA_PER_GPU", "1"))
MAX_GPUS = int(os.environ.get("TGJEPA_MAX_GPUS", "10"))
LARGE_CAP = int(os.environ.get("TGJEPA_LARGE_CAP", str(MAX_GPUS)))
LARGE_MEM_MB = int(os.environ.get("TGJEPA_LARGE_MEM_MB", "32768"))
LEASE_STALE_S = 600
HEARTBEAT_S = 60
LOG_SYNC_S = 300

REPO = Path("/root/tg-jepa")
VOL_MOUNT = Path("/vol")
LOGS = VOL_MOUNT / "logs"
DAY = 24 * 3600

PYTHON = "3.10"
TORCH = ("torch==2.6.0", "https://download.pytorch.org/whl/cu124")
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
ENV_KEY = hashlib.sha256(json.dumps([PYTHON, TORCH, PINS, GPU]).encode()).hexdigest()[:16]
# experiment code: what a run executes. Runs are compared / reused on the last commit touching these paths, so
# launcher-only commits do not invalidate finished runs (the launcher's own hash is recorded per run).
CODE_PATHS = ["tgjepa", "configs", "pyproject.toml", "scripts/train_supervised.py", "scripts/pretrain.py",
              "scripts/run_edgebank.py", "scripts/edgebank_tgb_reference.py", "scripts/summarize.py"]
GUARDED = CODE_PATHS + ["tests", "sweeps", "scripts/modal_sweep.py", "scripts/sweep_plan.py", "scripts/collect_report.py"]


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
    modal.Image.debian_slim(python_version=PYTHON)
    .apt_install("procps")
    .pip_install(TORCH[0], index_url=TORCH[1])
    .pip_install(*PINS)
    .env({"TGJEPA_COMMIT": COMMIT, "TGJEPA_CODE_COMMIT": CODE_COMMIT, "TGJEPA_LAUNCHER_SHA": LAUNCHER_SHA,
          "TGJEPA_GPU": GPU, "TGJEPA_PER_GPU": str(PER_GPU), "TGJEPA_MAX_GPUS": str(MAX_GPUS),
          "TGJEPA_LARGE_CAP": str(LARGE_CAP), "TGJEPA_LARGE_MEM_MB": str(LARGE_MEM_MB), "PYTHONUNBUFFERED": "1"})
)
if SRC_DIR is not None:
    image = image.add_local_dir(str(SRC_DIR), str(REPO), copy=True)
image = image.run_commands(f"cd {REPO} && pip install --no-deps -e . && mkdir -p data runs runs_bench")

app = modal.App("tgjepa", image=image)
vol = modal.Volume.from_name("tgjepa-store", create_if_missing=True)
claims = modal.Dict.from_name("tgjepa-claims", create_if_missing=True)

VOL_LOCK = threading.Lock()
_DATA_READY: set[str] = set()
_DEPS_READY: dict[str, tuple] = {}


# ----------------------------------------------------------------------------- volume helpers
def _retry(fn, what: str, tries: int = 60, delay: float = 5.0):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 - transient Modal API / Volume errors
            if i == tries - 1:
                raise
            print(f"[retry] {what} failed ({e!r}); retry {i + 1}", flush=True)
            time.sleep(delay)


def _reload():
    _retry(vol.reload, "volume reload")


def _commit():
    _retry(vol.commit, "volume commit")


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
    """Dataset dir under data/: py-tgb uses <TGB name with '-' -> '_'> (tgbl-wiki -> tgbl_wiki); TGB-Seq <name>."""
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


def _dep_fingerprint(run_dir: str):
    st = _read_json(LOGS / run_dir / "status.json") or {}
    return [st.get("launch_id"), st.get("attempt"), st.get("code_commit"), st.get("env_key"), st.get("state")]


def _copy_in(run_dir: str) -> list:
    """Copy a finished dependency run dir from the Volume, once per container and dependency attempt, so a sibling
    run that is already reading it is never disturbed (caller holds VOL_LOCK). Returns the attempt fingerprint."""
    fp = _dep_fingerprint(run_dir)
    if fp[-1] != "succeeded":
        raise RuntimeError(f"dependency {run_dir} has not succeeded (status {fp})")
    if _DEPS_READY.get(run_dir) == tuple(fp) and (REPO / run_dir).exists():
        return fp
    src, dst = VOL_MOUNT / run_dir, REPO / run_dir
    if not src.exists():
        raise RuntimeError(f"dependency {run_dir} not on the Volume")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    _DEPS_READY[run_dir] = tuple(fp)
    return fp


# ----------------------------------------------------------------------------- leases
def _lease_acquire(rd: str, uid: str) -> tuple[bool, object]:
    val = {"uid": uid, "hb": time.time(), "task": os.environ.get("MODAL_TASK_ID")}
    if _retry(lambda: claims.put(rd, val, skip_if_exists=True), "lease put"):
        return True, None
    cur = _retry(lambda: claims.get(rd), "lease get")
    if isinstance(cur, dict) and cur.get("uid") == uid:  # Modal re-ran this same input: it is ours
        _retry(lambda: claims.put(rd, val), "lease refresh")
        return True, None
    hb = cur.get("hb", 0) if isinstance(cur, dict) else 0
    if time.time() - hb < LEASE_STALE_S:
        return False, cur
    # stale (its container died): take over, then confirm nobody else did the same
    _retry(lambda: claims.pop(rd, None), "lease pop")
    if not _retry(lambda: claims.put(rd, val, skip_if_exists=True), "lease put"):
        return False, _retry(lambda: claims.get(rd), "lease get")
    time.sleep(3)
    cur = _retry(lambda: claims.get(rd), "lease get")
    return (isinstance(cur, dict) and cur.get("uid") == uid), cur


def _lease_owned(rd: str, uid: str) -> bool:
    try:
        cur = claims.get(rd)
    except Exception:  # noqa: BLE001
        return True  # cannot tell; the heartbeat keeps trying
    return isinstance(cur, dict) and cur.get("uid") == uid


# ----------------------------------------------------------------------------- resource sampler + heartbeat
class _Sampler(threading.Thread):
    """Every `every` s: whole-GPU utilisation / memory (nvidia-smi) and the run process's RSS. Also refreshes the
    run-dir lease every HEARTBEAT_S and copies the partial log to the Volume every LOG_SYNC_S."""

    def __init__(self, pid: int, rd: str, uid: str, log_local: Path, log_vol: Path, every: float = 10.0):
        super().__init__(daemon=True)
        self.pid, self.rd, self.uid, self.every = pid, rd, uid, every
        self.log_local, self.log_vol = log_local, log_vol
        self.util, self.mem, self.rss = [], [], []
        self.lost_lease = False
        self._stop_ev = threading.Event()

    def run(self):
        last_hb = last_log = time.time()
        while not self._stop_ev.wait(self.every):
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
            now = time.time()
            if now - last_hb > HEARTBEAT_S:
                last_hb = now
                try:
                    if _lease_owned(self.rd, self.uid):
                        claims.put(self.rd, {"uid": self.uid, "hb": now, "task": os.environ.get("MODAL_TASK_ID")})
                    else:
                        self.lost_lease = True
                except Exception:  # noqa: BLE001
                    pass
            if now - last_log > LOG_SYNC_S:
                last_log = now
                try:
                    with VOL_LOCK:
                        shutil.copy(self.log_local, self.log_vol)
                        _commit()
                except Exception as e:  # noqa: BLE001
                    print(f"[log-sync] {e!r}", flush=True)

    def stop(self) -> dict:
        self._stop_ev.set()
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
    """Never raises: every failure is reported in the returned dict (a raised exception from a runner means the
    container itself was lost)."""
    rd = job["run_dir"]
    uid = job["uid"]
    try:
        ok, holder = _lease_acquire(rd, uid)
    except Exception as e:  # noqa: BLE001
        return {"run_dir": rd, "state": "refused", "reason": f"lease error {e!r}"}
    if not ok:
        return {"run_dir": rd, "state": "refused", "reason": f"run dir leased by {holder}"}
    with _ACTIVE_LOCK:
        _ACTIVE["n"] += 1
        co_running = _ACTIVE["n"]
    info = {"run_dir": rd, "state": "error"}
    try:
        outputs = job.get("outputs", [rd])
        info = {
            "run_dir": rd, "argv": job["argv"], "kind": job.get("kind"), "deps": job.get("deps", []),
            "commit": COMMIT, "code_commit": CODE_COMMIT, "env_key": ENV_KEY, "launcher_sha": LAUNCHER_SHA,
            "launch_id": meta["launch_id"], "plan": meta.get("plan"), "uid": uid, "gpu_request": GPU,
            "per_gpu": PER_GPU, "gpu": _gpu_name(), "container": os.environ.get("MODAL_TASK_ID"),
            "co_running_at_start": co_running, "state": "running", "start_unix": time.time(),
            "start": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        }
        with VOL_LOCK:
            _reload()
            ldir = LOGS / rd
            ldir.mkdir(parents=True, exist_ok=True)
            for f in sorted(ldir.glob("attempt*.json")):  # attempts that never reported back: lost containers
                a = _read_json(f) or {}
                if a.get("state") == "running":
                    a.update(state="lost", found_lost=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
                    _write_json(f, a)
            attempt = 1 + len(list(ldir.glob("attempt*.json")))
            info["attempt"] = attempt
            if job.get("dataset"):
                _ensure_dataset(job["dataset"])
            info["dep_runs"] = {dep: _copy_in(dep) for dep in job.get("deps", [])}
            for o in outputs:  # starting a run deletes the previous run's results
                if (VOL_MOUNT / o).exists():
                    shutil.rmtree(VOL_MOUNT / o)
            _write_json(ldir / f"attempt{attempt}.json", info)
            _write_json(ldir / "status.json", info)
            _commit()
        for o in outputs:  # stale copy from an earlier input in this container
            if (REPO / o).exists() and o not in job.get("deps", []):
                shutil.rmtree(REPO / o)
        log_local = Path("/tmp/tgjepa-logs") / rd / f"attempt{attempt}.log"
        log_local.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONUNBUFFERED="1")
        if job.get("omp_threads"):
            env["OMP_NUM_THREADS"] = str(job["omp_threads"])
        tag = rd.split("/", 1)[-1]
        with open(log_local, "w") as lf:
            lf.write(f"# {json.dumps({k: info[k] for k in ['run_dir', 'attempt', 'argv', 'commit', 'code_commit', 'gpu', 'start']})}\n")
            lf.flush()
            p = subprocess.Popen(job["argv"], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env=env, bufsize=1)
            sampler = _Sampler(p.pid, rd, uid, log_local, LOGS / rd / f"attempt{attempt}.log")
            sampler.start()
            for line in p.stdout:
                lf.write(line)
                lf.flush()
                print(f"[{tag}] {line}", end="", flush=True)
            rc = p.wait()
        info.update(sampler.stop())
        info.update({"exit_code": rc, "end_unix": time.time(), "end": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                     "state": "succeeded" if rc == 0 else "failed", "lost_lease": sampler.lost_lease})
        info["wall_minutes"] = round((info["end_unix"] - info["start_unix"]) / 60, 2)
        with VOL_LOCK:
            if sampler.lost_lease and not _lease_owned(rd, uid):
                info["state"] = "orphaned"  # someone took the run dir over: do not touch its results
                _write_json(LOGS / rd / f"attempt{attempt}.json", info)
            else:
                for o in outputs:
                    if (REPO / o).exists():
                        if (VOL_MOUNT / o).exists():
                            shutil.rmtree(VOL_MOUNT / o)
                        shutil.copytree(REPO / o, VOL_MOUNT / o)
                shutil.copy(log_local, LOGS / rd / f"attempt{attempt}.log")
                _write_json(LOGS / rd / f"attempt{attempt}.json", info)
                _write_json(LOGS / rd / "status.json", info)  # only now can it say succeeded
            _commit()
        print(f"[{tag}] exit={rc} wall={info['wall_minutes']} min gpu_util_mean={info['gpu_util_mean']}", flush=True)
        return info
    except Exception as e:  # noqa: BLE001 - report, never raise (a raise would look like a lost container)
        info.update(state="error", reason=f"{e!r}\n{traceback.format_exc()[-3000:]}")
        try:
            with VOL_LOCK:
                if info.get("attempt"):
                    _write_json(LOGS / rd / f"attempt{info['attempt']}.json", info)
                    _write_json(LOGS / rd / "status.json", info)
                    _commit()
        except Exception:  # noqa: BLE001
            pass
        print(f"[{rd}] error: {e!r}", flush=True)
        return info
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE["n"] -= 1
        try:
            if _lease_owned(rd, uid):
                claims.pop(rd, None)
        except Exception:  # noqa: BLE001
            pass


GPU_KW = dict(volumes={str(VOL_MOUNT): vol}, timeout=DAY, retries=modal.Retries(max_retries=2, initial_delay=30.0),
              scaledown_window=120)


@app.function(gpu=GPU, cpu=3.0 * PER_GPU, memory=12288 * PER_GPU, max_containers=MAX_GPUS, **GPU_KW)
@modal.concurrent(max_inputs=PER_GPU)
def run_gpu(job: dict, meta: dict) -> dict:
    return _run_job(job, meta)


@app.function(gpu=GPU, cpu=4.0, memory=LARGE_MEM_MB, max_containers=MAX_GPUS, **GPU_KW)
def run_gpu_large(job: dict, meta: dict) -> dict:
    return _run_job(job, meta)


@app.function(cpu=2.0, memory=16384, max_containers=8, **GPU_KW)
def run_cpu(job: dict, meta: dict) -> dict:
    return _run_job(job, meta)


RUNNERS = {"gpu": run_gpu, "gpu_large": run_gpu_large, "cpu": run_cpu}
# exceptions from FunctionCall.get that mean the call really ended (its container was lost / timed out)
TERMINAL = (modal.exception.FunctionTimeoutError, modal.exception.InternalFailure, modal.exception.RemoteError,
            modal.exception.ExecutionError, modal.exception.OutputExpiredError, modal.exception.DeserializationError)


# ----------------------------------------------------------------------------- scheduler
@app.function(cpu=1.0, memory=2048, volumes={str(VOL_MOUNT): vol}, timeout=DAY, nonpreemptible=True)
def orchestrate(plan: dict, launch_id: str, force: bool = False, max_tries: int = 2) -> dict:
    jobs = {j["run_dir"]: dict(j) for j in plan["jobs"]}
    assert len(jobs) == len(plan["jobs"]), "duplicate run dirs in plan"
    nonce = uuid.uuid4().hex[:8]  # this orchestrator instance: leases it hands out are unique to it
    meta = {"launch_id": launch_id, "plan": plan.get("name"), "commit": COMMIT, "code_commit": CODE_COMMIT}
    ldir = LOGS / "launches" / launch_id
    _reload()
    _write_json(ldir / "plan.json", plan)

    def event(**kw):
        kw["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with open(ldir / "events.jsonl", "a") as f:  # never left open across a commit
            f.write(json.dumps(kw) + "\n")
        print(f"[orchestrate] {kw}", flush=True)

    event(ev="launch", nonce=nonce, n_jobs=len(jobs), code_commit=CODE_COMMIT, env_key=ENV_KEY, gpu=GPU,
          per_gpu=PER_GPU, max_gpus=MAX_GPUS, large_cap=LARGE_CAP, force=force)

    def status(rd):
        return _read_json(LOGS / rd / "status.json") or {}

    def done_here(st):
        return st.get("state") == "succeeded" and st.get("code_commit") == CODE_COMMIT and st.get("env_key") == ENV_KEY

    state = {rd: "pending" for rd in jobs}
    tries = {rd: 0 for rd in jobs}
    results = {}
    # skip-if-done, in dependency order: a job is done only if its deps are done and it consumed their current attempt
    if not force:
        changed = True
        while changed:
            changed = False
            for rd, j in jobs.items():
                if state[rd] != "pending":
                    continue
                st = status(rd)
                if not done_here(st):
                    continue
                deps_ok = all((d not in jobs or state[d] == "succeeded") and done_here(status(d))
                              and (st.get("dep_runs") or {}).get(d) == _dep_fingerprint(d) for d in j.get("deps", []))
                if deps_ok:
                    state[rd] = "succeeded"
                    results[rd] = dict(st, skipped_as_done=True)
                    changed = True
                    event(ev="skip_done", run_dir=rd, attempt=st.get("attempt"))

    def dep_ok(dep):
        return state[dep] == "succeeded" if dep in jobs else done_here(status(dep))

    running = {}  # rd -> FunctionCall
    poll_errors = {}  # rd -> consecutive client-side poll failures
    not_before = {}  # rd -> earliest respawn time (refused runs back off)
    last_status = 0.0
    while True:
        changed = True
        while changed:  # block jobs whose deps can never succeed
            changed = False
            for rd, j in jobs.items():
                if state[rd] == "pending" and any(d in jobs and state[d] in ("failed", "blocked") for d in j.get("deps", [])):
                    state[rd] = "blocked"
                    changed = True
                    event(ev="blocked", run_dir=rd)
        for rd, j in jobs.items():
            if state[rd] == "pending" and any(d not in jobs and not dep_ok(d) for d in j.get("deps", [])):
                state[rd] = "blocked"
                event(ev="blocked_external_dep", run_dir=rd, deps=j.get("deps"))
        n_small = sum(1 for rd in running if jobs[rd]["kind"] == "gpu")
        n_large = sum(1 for rd in running if jobs[rd]["kind"] == "gpu_large")
        n_cpu = sum(1 for rd in running if jobs[rd]["kind"] == "cpu")
        small_waiting = any(state[rd] == "pending" and jobs[rd]["kind"] == "gpu" for rd in jobs)
        now = time.time()
        ready = [rd for rd, j in jobs.items() if state[rd] == "pending" and now >= not_before.get(rd, 0)
                 and all(dep_ok(d) for d in j.get("deps", []))]
        ready.sort(key=lambda rd: (-jobs[rd].get("priority", 0), list(jobs).index(rd)))
        for rd in ready:
            kind = jobs[rd]["kind"]
            if kind == "gpu":
                if math.ceil((n_small + 1) / PER_GPU) + n_large > MAX_GPUS:
                    continue
            elif kind == "gpu_large":
                if math.ceil(n_small / PER_GPU) + n_large + 1 > MAX_GPUS or (small_waiting and n_large >= LARGE_CAP):
                    continue
            elif n_cpu >= 8:
                continue
            try:  # a live lease (e.g. a run started by an earlier, dead orchestrator): wait for it instead
                cur = claims.get(rd)
            except Exception:  # noqa: BLE001
                cur = None
            if isinstance(cur, dict) and time.time() - cur.get("hb", 0) < LEASE_STALE_S:
                if not_before.get(rd, 0) == 0:
                    event(ev="wait_live_lease", run_dir=rd, holder=cur.get("uid"))
                not_before[rd] = time.time() + 120
                continue
            tries[rd] += 1
            job = dict(jobs[rd], uid=f"{launch_id}:{nonce}:{rd}:{tries[rd]}")
            try:
                running[rd] = _retry(lambda: RUNNERS[kind].spawn(job, meta), f"spawn {rd}", tries=10)
            except Exception as e:  # noqa: BLE001
                tries[rd] -= 1
                event(ev="spawn_failed", run_dir=rd, reason=repr(e))
                continue
            n_small += kind == "gpu"
            n_large += kind == "gpu_large"
            n_cpu += kind == "cpu"
            state[rd] = "running"
            event(ev="start", run_dir=rd, kind=kind, try_in_launch=tries[rd])
        for rd in list(running):
            fc = running[rd]
            try:
                res = fc.get(timeout=0)
            except TimeoutError as e:
                if not e.args:  # "no output yet"
                    poll_errors.pop(rd, None)
                    continue
                res = {"run_dir": rd, "state": "infra_error", "reason": repr(e)}
            except TERMINAL as e:
                res = {"run_dir": rd, "state": "infra_error", "reason": repr(e)}
            except Exception as e:  # noqa: BLE001 - client-side failure: the run may well be alive
                poll_errors[rd] = poll_errors.get(rd, 0) + 1
                if poll_errors[rd] % 20 == 1:
                    event(ev="poll_error", run_dir=rd, n=poll_errors[rd], reason=repr(e))
                continue
            poll_errors.pop(rd, None)
            del running[rd]
            st = res.get("state")
            if st == "refused":  # leased by a live runner (e.g. an earlier orchestrator's): look again later
                tries[rd] -= 1
                if done_here(status(rd)):
                    state[rd] = "succeeded"
                else:
                    state[rd] = "pending"
                    not_before[rd] = time.time() + 300
                event(ev="refused", run_dir=rd, new_state=state[rd], reason=res.get("reason"))
                continue
            results[rd] = res
            if st == "succeeded":
                state[rd] = "succeeded"
            elif tries[rd] < max_tries:
                state[rd] = "pending"
            else:
                state[rd] = "failed"
            event(ev="end", run_dir=rd, state=st, new_state=state[rd], exit_code=res.get("exit_code"),
                  wall_minutes=res.get("wall_minutes"), attempt=res.get("attempt"), reason=str(res.get("reason"))[:2000])
        now = time.time()
        done = not running and not any(s == "pending" for s in state.values())
        if done or now - last_status > 60:
            counts = {s: sum(1 for v in state.values() if v == s) for s in sorted(set(state.values()))}
            try:
                _write_json(ldir / "status.json", {
                    "launch_id": launch_id, "plan": plan.get("name"), "commit": COMMIT, "code_commit": CODE_COMMIT,
                    "env_key": ENV_KEY, "gpu": GPU, "per_gpu": PER_GPU, "nonce": nonce,
                    "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "counts": counts, "state": state,
                    "running": sorted(running)})
                _commit()
            except Exception as e:  # noqa: BLE001 - status is best effort; never kill the scheduler for it
                print(f"[orchestrate] status write failed: {e!r}", flush=True)
            last_status = now
        if done:
            break
        time.sleep(15)
    event(ev="finished", counts={s: sum(1 for v in state.values() if v == s) for s in sorted(set(state.values()))})
    _commit()
    return {"state": state, "results": results}


# ----------------------------------------------------------------------------- utilities
@app.function(cpu=8.0, memory=65536, volumes={str(VOL_MOUNT): vol}, timeout=6 * 3600)
def prepare_dataset(dataset: str) -> dict:
    """Download + preprocess one dataset into container-local data/, verify that a second load changes no file
    (loading is read-only), then copy it to /vol/data and commit."""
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
    out = [f"commit {COMMIT}  code_commit {CODE_COMMIT}  env_key {ENV_KEY}  launcher {LAUNCHER_SHA}  "
           f"gpu_request {GPU}  per_gpu {PER_GPU}"]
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


@app.function(cpu=2.0, memory=8192, volumes={str(VOL_MOUNT): vol}, timeout=3600)
def run_report(datasets: list[str]) -> str:
    _reload()
    r = subprocess.run([sys.executable, "scripts/collect_report.py", "--runs", str(VOL_MOUNT / "runs"), "--logs",
                        str(LOGS), "--datasets", *datasets], cwd=REPO, capture_output=True, text=True)
    out = r.stdout + r.stderr
    with VOL_LOCK:
        (VOL_MOUNT / "reports").mkdir(exist_ok=True)
        (VOL_MOUNT / "reports" / f"report_{time.strftime('%Y%m%d-%H%M%S')}.md").write_text(out)
        _commit()
    return out


@app.function(cpu=4.0, memory=8192, volumes={str(VOL_MOUNT): vol}, timeout=6 * 3600)
def make_archive(with_ckpt: bool = False) -> dict:
    """runs/ + logs/ as a tar.gz under /vol/archives (checkpoints excluded unless with_ckpt)."""
    import tarfile

    _reload()
    name = f"runs_{'with' if with_ckpt else 'no'}_ckpt_{time.strftime('%Y%m%d-%H%M%S')}.tar.gz"
    local = Path("/tmp") / name
    n = 0
    with tarfile.open(local, "w:gz") as tar:
        for top in ["runs", "logs"]:
            for f in sorted((VOL_MOUNT / top).rglob("*")):
                if f.is_file() and (with_ckpt or f.name not in ("ckpt.pt", "ckpt.pt.tmp")):
                    tar.add(f, arcname=str(f.relative_to(VOL_MOUNT)))
                    n += 1
    with VOL_LOCK:
        (VOL_MOUNT / "archives").mkdir(exist_ok=True)
        shutil.copy(local, VOL_MOUNT / "archives" / name)
        _commit()
    return {"archive": f"archives/{name}", "files": n, "bytes": local.stat().st_size}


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
    print(f"launch {lid}: {len(p['jobs'])} jobs, commit {COMMIT[:10]} (code {CODE_COMMIT[:10]}, env {ENV_KEY}), "
          f"gpu {GPU} x{PER_GPU}/GPU, max {MAX_GPUS} GPUs, large cap {LARGE_CAP}", flush=True)
    # spawn, do not wait: the scheduler must not depend on this client staying connected (with --detach the app
    # keeps running until its calls finish). Progress: `status --launch-id`, or /vol/logs/launches/<id>/.
    fc = orchestrate.spawn(p, lid, force)
    print(f"launch {lid}: orchestrator spawned (call {fc.object_id}); follow with "
          f"`modal run scripts/modal_sweep.py::status --launch-id {lid}`", flush=True)


@app.local_entrypoint()
def status(launch_id: str):
    print(json.dumps(read_status.remote(launch_id), indent=1))


@app.local_entrypoint()
def report(datasets: str = "tgbl-wiki-v2,tgbl-uci,GoogleLocal"):
    print(run_report.remote(datasets.split(",")))


@app.local_entrypoint()
def archive(with_ckpt: bool = False):
    print(make_archive.remote(with_ckpt))


@app.local_entrypoint()
def summarize(args: str = ""):
    print(run_summarize.remote(args.split() if args else []))
