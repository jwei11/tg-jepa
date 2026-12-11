"""Run TG-JEPA job plans (sweeps/*.json) on a multi-GPU box or inside a SLURM allocation. Standard library only.

A plan (scripts/sweep_plan.py) is {"name", "jobs": [{run_dir, outputs, dataset, kind, argv, deps, priority,
resumable}]} (resumable optional, default false). This runner executes the jobs of one or more plans as a dependency
DAG, one single-GPU process per run.

Usage, from the repo root, with the project's Python environment active and `pip install -e .` done in THIS checkout:
  python scripts/run_plan.py run --plan sweeps/main_wiki.json --gpus 0,1,2,3
  python scripts/run_plan.py run --plan sweeps/main_wiki.json --plan sweeps/main_uci.json   # GPUs: see below
  python scripts/run_plan.py run --plan sweeps/main_wiki.json --dry-run      # what would run / be skipped / blocked
  python scripts/run_plan.py run --plan sweeps/main_wiki.json --only 'runs/tgbl-wiki-v2/*/seed0'
  python scripts/run_plan.py run --plan sweeps/main_wiki.json --force 'runs/tgbl-wiki-v2/pretrain_jepa/*'
  python scripts/run_plan.py status --plan sweeps/main_wiki.json
  python scripts/run_plan.py prepare --plan sweeps/main_all.json             # datasets only (e.g. on a login node)
  sbatch --array=0-3 scripts/slurm/run_plan.sbatch --plan sweeps/main_wiki.json  # SLURM: 4 runners, 1 GPU each
  python scripts/collect_report.py > report.md                               # tables from runs/ + logs/

GPUs. --gpus lists device ids (indices or GPU UUIDs). Without it: the entries of CUDA_VISIBLE_DEVICES when that is
set (inside a SLURM allocation: the allocated GPUs), else every GPU `nvidia-smi -L` lists. With both, every --gpus
entry must be one of CUDA_VISIBLE_DEVICES (never a GPU outside the allocation). Each run gets
CUDA_VISIBLE_DEVICES=<one entry, exactly as listed, not re-indexed> and CUDA_DEVICE_ORDER=PCI_BUS_ID (unless already
set, so an index means what nvidia-smi shows). One run per GPU at a time (--slots-per-gpu N: N runs per GPU, each slot
entry <device>#<i> locked like a GPU, slot 0 with the plain device lock; children still get CUDA_VISIBLE_DEVICES=<device>;
the attempt's GPU utilisation/memory samples are then device-wide, shared with the other slots' runs), also across
runners on one machine: a run
holds logs/gpus/<host>/<GPU UUID, else the entry>.lock while it runs, and a runner skips GPUs another runner's run
holds. kind gpu_large is a gpu run. cpu runs use --cpu-slots slots and get CUDA_VISIBLE_DEVICES="". A plan argv
starting with `python` runs with this runner's interpreter (sys.executable).

Datasets. Before any run starts, the runner loads each dataset of the runs to do once, one process at a time across
runners (logs/prepare/<dataset>/.lock, log and status.json there): `load_dataset(name, root='data')` downloads and
preprocesses it if needed, so concurrent runs never fetch the same files. If that fails, the dataset's runs are
blocked. Compute nodes without internet: run `prepare` on a login node first. --no-prepare skips this step.

Order. A job is ready when all its deps succeeded; ready jobs start by higher priority, then plan order. A dep that is
not among the launched jobs (not in the plans, or excluded by --only) must already be done, else the job is blocked.

Skip-if-done (the rule of scripts/modal_sweep.py, plus outputs and argv). A job is done, and not run again, if
logs/<run_dir>/status.json says succeeded at the current code commit (the last commit touching CODE_PATHS) and env key
(Python, torch, torch's CUDA, GPU model) with the plan's argv, its outputs exist, the code did not change while it
ran, and the dep attempts it consumed (dep_runs) are the deps' current attempts and are done themselves. Rerunning a
dep therefore reruns its dependents. --force GLOB reruns matching jobs (once per launch); --only GLOB launches only
matching run dirs. A GLOB also matches everything below a directory.

Code. Runs execute the checkout --repo as it is when they start: children get PYTHONPATH=<repo> first, and the runner
refuses to start if `tgjepa` would still be imported from elsewhere (e.g. an editable install of another checkout).
It refuses to start if tracked or untracked files under CODE_PATHS differ from HEAD, unless --allow-dirty; such runs
record dirty=true and code commit "<code commit>+dirty.<hash of the diff>", so they never pass for clean runs. The
code identity is read again before every start and after every successful run: if a commit, checkout, pull or edit
changed the code during the launch, no further run starts (running ones finish; a run that was running then is
recorded with code_changed_during_run and is not reused) and the runner exits 3. Rerun the command to continue.

Exclusivity. A runner claims a run dir by creating logs/<run_dir>/.lock atomically (written to a temp file, then
hard-linked into place, so it is never seen empty) holding host, runner pid, the run's pid / process group, launch id
and SLURM job; it refreshes the lock's mtime every minute and deletes it when the run ends. A lock is stale, and is
broken (event stale_lock_broken), if
  - it was written on this host and both its runner and the run's process group are gone;
  - its attempt ended (status.json has the lock's uid, a final state and an end time) over 2 minutes ago, or was
    marked killed inside a SLURM job over 2 minutes after its kill deadline (runner SIGKILLed while stopping runs);
  - its runner ran inside a SLURM job that squeue reports ended or pending again (no process of it is left), or it is
    this runner's own SLURM job before a requeue. squeue is asked at most once a minute per job.
A lock written on this host whose runner is dead but whose run is alive (runner killed with SIGKILL) is an orphan:
nobody can record that run any more, so it is killed (event orphan_killed) and rerun. Any other lock is respected:
the job waits ("locked") and is re-checked every --lock-recheck s (default 60); when the lock is gone the job is
skipped if the other runner finished it, else run here. Under its own lock, a job re-checks that its deps are still
done and not being rerun by another runner before it starts.

Fresh start or resume. Starting an attempt deletes the job's outputs and the run starts from scratch, unless ALL hold:
the plan marks the job "resumable": true; it is not --force'd; the previous attempt (attempt<n-1>.json) was
interrupted: killed, lost, or failed by a signal (exit code -N, or 128 + N for SIGTERM / SIGKILL / SIGINT / SIGHUP);
that attempt had the same code commit (not dirty), env key, argv and dep attempts (dep_runs) as the new one; and
<run_dir>/train_state.pt exists. Then the outputs are kept and the run gets TGJEPA_RESUME=1: it continues from its last
finished epoch if train_state.pt fits its config and data (the training code checks), else starts over by itself. A
fresh start never has TGJEPA_RESUME set. attempt<n>.json records resumed (bool) and resume_of (the attempt number it
continues, or null); one event (resume / fresh) says which and why. resumable, like priority, is not part of a job's
identity (skip-if-done ignores it). --retries R reruns a failed job up to R more times in the same launch (resumed by
the same rule). Dependents of a failed job are blocked; independent jobs continue. Exit code 0 if every job succeeded
or was done (or, with --exit-when-idle, was left to other runners), 1 if any failed or was blocked, 2 for usage
errors / refusals, 3 if the code changed during the launch, 128 + signal when stopped by a signal.

Signals. SIGINT / SIGTERM / SIGHUP: every run's process group gets SIGTERM at once, then SIGKILL after --kill-grace s
(default 20, below SLURM's default KillWait of 30 s); the attempts are marked killed (with their kill deadline, so even
a runner killed during the grace period leaves "killed"), locks released, exit 128 + signal. Logging errors (a closed
stdout, a full disk) never stop the runner from stopping its runs. Under SLURM, `#SBATCH --signal=B:TERM@180` (see
scripts/slurm/run_plan.sbatch) does this before the time limit, and a preemption sends SIGTERM to the runner and its
run; resubmitting the same command (or SLURM's requeue) continues the plan, resumable runs from their last finished
epoch (above).

Logs (JSON written atomically: temp file + os.replace; paths relative to the repo root):
  logs/<run_dir>/attempt<n>.log    stdout+stderr of attempt n (first line: argv, commits, host, GPU, start)
  logs/<run_dir>/attempt<n>.json   argv, commits, env key, host, GPU, CUDA_VISIBLE_DEVICES, start/end, wall_minutes,
                                   exit_code, state, dep_runs, resumed, resume_of, GPU util / memory (nvidia-smi -i
                                   <device> every --sample-interval s), peak RSS, tgjepa_path. Written with
                                   state=running at start.
  logs/<run_dir>/status.json       copy of the latest attempt json (what skip-if-done and collect_report.py read)
  logs/<run_dir>/.lock             present while a runner owns the run dir
  logs/gpus/<host>/<gpu>.lock      present while a run uses that GPU
  logs/prepare/<dataset>/          dataset preparation: status.json, <launch id>.log
  logs/launches/<launch id>/       plan.json, status.json (counts and state per job, live), events.jsonl

Several nodes sharing one filesystem: start one runner per node (e.g. one single-node sbatch each, same plans). The
locks keep them off each other's run dirs, and each skips what the others finished. Hard-link and O_EXCL creation are
atomic on local disks, NFSv3+, Lustre and GPFS. Outside SLURM, a lock held by a runner on another node is broken only
once its attempt ended: if that node died, `status` lists the lock (host, pid, SLURM job, minutes since its last
refresh); delete logs/<run_dir>/.lock by hand once that runner is surely gone. Use nodes with the same GPU model (the
env key includes it; a runner reruns what another finished on a different model), and do not --force a run on one
node while another node runs its dependents. Many 1-GPU runners on the same plans (e.g. a SLURM array): with
--exit-when-idle a runner that can start nothing and whose remaining jobs are all held by other live runners' locks,
or wait (transitively) for such a job, still so after one more --lock-recheck interval (the locks checked again),
exits instead of waiting (releasing its GPU) and lists the jobs it left; the runners holding them run the rest. Give
every runner the same plans and --only, or a dependent may be left undone.

TGJEPA_RUNNER_CODE_COMMIT, only when set, replaces the git lookup of the code commit (tests; copies without .git).
TGJEPA_NVIDIA_SMI / TGJEPA_SQUEUE override the nvidia-smi / squeue executables (tests).
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

REPO_DEFAULT = Path(__file__).resolve().parents[1]
# Experiment code: what a run executes (scripts/modal_sweep.py's list minus scripts/summarize.py, which no run
# executes). Runs are compared / reused on the last commit touching these paths, so runner-, analysis- and
# report-only commits do not invalidate finished runs (launcher_sha is recorded).
CODE_PATHS = ["tgjepa", "configs", "pyproject.toml", "scripts/train_supervised.py", "scripts/pretrain.py",
              "scripts/run_edgebank.py", "scripts/edgebank_tgb_reference.py"]
GPU_KINDS = ("gpu", "gpu_large")
KINDS = GPU_KINDS + ("cpu",)
FINAL_STATES = ("succeeded", "failed", "killed")
HOST = socket.gethostname()
NVIDIA_SMI = os.environ.get("TGJEPA_NVIDIA_SMI", "nvidia-smi")
SQUEUE = os.environ.get("TGJEPA_SQUEUE", "squeue")
LAUNCHER_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
GUARD_STALE_S = 60  # a .lock.break guard (held for milliseconds) or an unreadable .lock older than this is abandoned
FOREIGN_GRACE_S = 120  # a lock from another host whose attempt ended this long ago was left behind by its runner
HEARTBEAT_S = 60  # the runner refreshes the mtime of its locks this often
HEARTBEAT_WARN_S = 600  # a foreign lock not refreshed for this long is reported (its runner is probably dead)
SQUEUE_TTL_S = 60  # squeue answers are reused this long (cluster etiquette: >= 60 s between scheduler queries)
TRAIN_STATE = "train_state.pt"  # <run_dir>/TRAIN_STATE: the training code's per-epoch resume state
RESUME_SIGNALS = {signal.SIGTERM, signal.SIGKILL, signal.SIGINT, signal.SIGHUP}  # exit 128 + N: stopped, not crashed
# squeue states of a job none of whose processes is left (ended, or pending again after a requeue)
SLURM_NO_PROCESSES = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
                      "PREEMPTED", "TIMEOUT", "PENDING", "REQUEUED", "REQUEUE_HOLD", "REQUEUE_FED", "REVOKED"}
# Dataset preparation (argv[1] = dataset name), run with cwd = repo root before the dataset's runs.
PREPARE_CODE = ("import sys, time; t = time.time(); from tgjepa.data.datasets import load_dataset; "
                "load_dataset(sys.argv[1], root='data'); "
                "print('prepared', sys.argv[1], 'in', round(time.time() - t, 1), 's', flush=True)")


# ----------------------------------------------------------------------------- small helpers
def say(msg: str, file=None) -> None:
    """print() that never raises: if stdout / stderr is gone (e.g. `| tee` ended with the SSH session), output goes
    to /dev/null from then on and the runner carries on (above all: it can still stop its runs)."""
    f = file or sys.stdout
    try:
        print(msg, file=f, flush=True)
    except (OSError, ValueError):
        try:
            fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(fd, f.fileno())
            os.close(fd)
        except (OSError, ValueError):
            pass


def die(msg: str, code: int = 2):
    say(f"run_plan: {msg}", sys.stderr)
    sys.exit(code)


def utc(t: float | None = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(t))


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", str(s))


def write_json(path: Path, obj) -> None:
    """Atomic: write a temp file next to `path`, fsync, os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp, "w") as f:
            f.write(json.dumps(obj, indent=2, default=str))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def matches(rd: str, globs) -> bool:
    """fnmatch on the run dir; a pattern also matches every run dir below it (`runs/x` matches `runs/x/seed0`)."""
    return any(fnmatch.fnmatchcase(rd, g) or fnmatch.fnmatchcase(rd, g.rstrip("/") + "/*") for g in globs)


def exec_argv(argv: list[str]) -> list[str]:
    """The plan's command line; a leading `python` becomes this runner's interpreter."""
    return [sys.executable if i == 0 and a in ("python", "python3") else a for i, a in enumerate(argv)]


def load_plans(paths: list[str]) -> tuple[dict, list[str]]:
    """Merge plan files in the order given -> ({run_dir: job} in plan order, plan names). A run dir listed twice must
    have the same argv (the first entry is kept). Rejects unknown kinds, a non-boolean resumable and dependency
    cycles."""
    jobs, names = {}, []
    for p in paths:
        try:
            plan = json.loads(Path(p).read_text())
        except (OSError, ValueError) as e:
            die(f"cannot read plan {p}: {e}")
        name = plan.get("name") or Path(p).stem
        names.append(name)
        for j in plan["jobs"]:
            rd = j["run_dir"]
            if rd in jobs:
                if jobs[rd]["argv"] != j["argv"]:
                    die(f"run dir {rd} is in two plans with different argv:\n  {jobs[rd]['argv']}\n  {j['argv']}")
                continue
            kind = j.get("kind", "gpu")
            if kind not in KINDS:
                die(f"{rd}: unknown kind {kind!r} (expected one of {KINDS})")
            resumable = j.get("resumable", False)
            if not isinstance(resumable, bool):
                die(f"{rd}: resumable must be true or false, not {resumable!r}")
            jobs[rd] = dict(j, kind=kind, deps=list(j.get("deps", [])), outputs=list(j.get("outputs", [rd])),
                            priority=int(j.get("priority", 0)), resumable=resumable, plan=name)
    color = {}  # cycle check (DFS): 1 = on the stack, 2 = finished

    def visit(rd, path):
        if color.get(rd) == 1:
            die("dependency cycle: " + " -> ".join(path + [rd]))
        if color.get(rd) == 2 or rd not in jobs:
            return
        color[rd] = 1
        for d in jobs[rd]["deps"]:
            visit(d, path + [rd])
        color[rd] = 2

    for rd in jobs:
        visit(rd, [])
    return jobs, names


# ----------------------------------------------------------------------------- code and environment identity
def git(repo: Path, *args: str) -> str:
    # GIT_OPTIONAL_LOCKS=0: `git status` must not take index.lock (someone may commit in this checkout meanwhile).
    # cwd instead of `git -C`, and an env var instead of --no-optional-locks: old cluster gits (1.8) lack both.
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                       env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"))
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def code_identity(repo: Path) -> dict:
    """{commit (HEAD), code_commit, dirty, dirty_files}. code_commit = the last commit touching CODE_PATHS (as
    modal_sweep.py); with uncommitted changes under CODE_PATHS it gets a '+dirty.<hash>' suffix (hash of `git diff
    HEAD` and the untracked files there). Raises RuntimeError / OSError if git cannot tell."""
    override = os.environ.get("TGJEPA_RUNNER_CODE_COMMIT")
    if override:
        try:
            commit = git(repo, "rev-parse", "HEAD")
        except (OSError, RuntimeError):
            commit = "unknown"
        return {"commit": commit, "code_commit": override, "dirty": False, "dirty_files": ""}
    commit = git(repo, "rev-parse", "HEAD")
    code_commit = git(repo, "log", "-1", "--format=%H", "--", *CODE_PATHS) or commit
    changed = git(repo, "status", "--porcelain", "--", *CODE_PATHS)
    if not changed:
        return {"commit": commit, "code_commit": code_commit, "dirty": False, "dirty_files": ""}
    h = hashlib.sha256(git(repo, "diff", "HEAD", "--binary", "--", *CODE_PATHS).encode())
    for f in git(repo, "ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS).splitlines():
        h.update(f.encode() + b"\0" + (repo / f).read_bytes())
    return {"commit": commit, "code_commit": f"{code_commit}+dirty.{h.hexdigest()[:12]}", "dirty": True,
            "dirty_files": changed}


def torch_info() -> tuple[str, str]:
    """(torch version, torch's CUDA version) of this interpreter, read without importing torch."""
    try:
        version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return "none", "none"
    cuda = "unknown"
    try:
        spec = importlib.util.find_spec("torch")  # finds the package without executing it
        text = (Path(spec.submodule_search_locations[0]) / "version.py").read_text()
        m = re.search(r"^cuda\b[^=\n]*=\s*(.+)$", text, re.M)
        if m:
            cuda = m.group(1).strip().strip("'\"")  # 'None' for CPU builds
    except (AttributeError, OSError, TypeError, IndexError):
        pass
    return version, cuda


def nvidia_smi(*args: str, timeout: float = 30) -> str | None:
    try:
        r = subprocess.run([NVIDIA_SMI, *args], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def gpu_slots(arg: str | None) -> tuple[list[str], str]:
    """(device entries, where they came from): --gpus (within CUDA_VISIBLE_DEVICES if that is set), else
    CUDA_VISIBLE_DEVICES, else nvidia-smi -L."""
    def split(text):  # one slot per distinct entry, in the order given
        return list(dict.fromkeys(g.strip() for g in text.split(",") if g.strip()))

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if arg:
        ents = split(arg)
        if cvd is not None:
            outside = [g for g in ents if g not in split(cvd)]
            if outside:
                die(f"--gpus {','.join(outside)} not in this process's CUDA_VISIBLE_DEVICES={cvd!r} (e.g. the GPUs "
                    f"SLURM allocated): omit --gpus to use those, pass a subset of them, or unset "
                    f"CUDA_VISIBLE_DEVICES on a machine you own")
        return ents, "--gpus"
    if cvd is not None:
        ents = split(cvd)
        return ([] if any(g in ("NoDevFiles", "-1") for g in ents) else ents), "CUDA_VISIBLE_DEVICES"
    out = nvidia_smi("-L")
    if out:
        return re.findall(r"^GPU (\d+):", out, re.M), "nvidia-smi -L"
    return [], "none found (no --gpus, no CUDA_VISIBLE_DEVICES, no nvidia-smi)"


def phys(g: str) -> str:
    """The device of a GPU slot entry: "0#2" (slot 2 of GPU 0, --slots-per-gpu) -> "0"; a plain entry is itself."""
    return g.split("#", 1)[0]


def expand_slots(ents: list[str], n: int) -> list[str]:
    """--slots-per-gpu: n slot entries per device, slot-major so runs spread over GPUs first; n = 1 keeps ents."""
    if n < 1:
        die(f"--slots-per-gpu must be >= 1, got {n}")
    return list(ents) if n == 1 else [f"{g}#{i}" for i in range(n) for g in ents]


def gpu_query(device: str) -> tuple[str | None, str | None]:
    """('name, driver, total memory', GPU UUID) of one device per nvidia-smi; None where unknown."""
    out = nvidia_smi("-i", device, "--query-gpu=name,driver_version,memory.total,uuid", "--format=csv,noheader")
    if not out:
        return None, None
    parts = [p.strip() for p in out.splitlines()[0].split(",")]
    uid = parts[3] if len(parts) > 3 and parts[3].startswith(("GPU-", "MIG-")) else None
    return ", ".join(parts[:3]), uid


# ----------------------------------------------------------------------------- processes
def proc_stat(pid: int) -> tuple[str, int, str] | None:
    """(state letter, process group, start time in clock ticks) from /proc/<pid>/stat, or None."""
    try:
        f = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return f[0], int(f[2]), f[19]
    except (OSError, IndexError, ValueError):
        return None


def proc_start(pid: int) -> str | None:
    st = proc_stat(pid)
    return st[2] if st else None


def have_proc() -> bool:
    return os.path.exists("/proc/self/stat")


def pid_alive(pid, start: str | None = None) -> bool:
    """Process `pid` exists, is not a zombie and, if `start` is known, is the process that recorded it (not a reuse)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    st = proc_stat(pid)
    if st is None:
        return not have_proc()  # no /proc on this OS: trust kill(); on Linux: it just exited
    return st[0] != "Z" and (start is None or st[2] == start)


def group_alive(pgid, start: str | None = None) -> bool:
    """A run's process group (pgid = the run's pid, started at `start`) still has a live, non-zombie process. If the
    leader's pid now belongs to a process started at another time, the id was reused: not that run."""
    if not isinstance(pgid, int) or pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    if not have_proc():
        return True
    leader = proc_stat(pgid)
    if leader is not None and start is not None and leader[2] != start:
        return False
    for name in os.listdir("/proc"):
        if name.isdigit():
            st = proc_stat(int(name))
            if st and st[1] == pgid and st[0] != "Z":
                return True
    return False


def signal_group(pgid: int, sig: int) -> bool:
    try:
        os.killpg(pgid, sig)
        return True
    except (ProcessLookupError, PermissionError):
        return False


def wait_child(proc: subprocess.Popen, block: bool = False) -> tuple[int | None, float | None]:
    """(exit code, peak RSS MiB of the child) once it exited, else (None, None). os.wait4 gives that child's own
    rusage. Exit code < 0: killed by that signal."""
    if proc.returncode is not None:
        return proc.returncode, None
    try:
        pid, status, ru = os.wait4(proc.pid, 0 if block else os.WNOHANG)
    except ChildProcessError:  # reaped elsewhere: exit code unknown, never taken as success
        proc.returncode = -1
        return -1, None
    if pid == 0:
        return None, None
    proc.returncode = os.waitstatus_to_exitcode(status)
    return proc.returncode, ru.ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)


def interrupted(a: dict) -> str | None:
    """How attempt record `a` was interrupted (module doc, Fresh start or resume): 'killed', 'lost', 'failed by
    SIGx' (exit code -N, or 128 + N for RESUME_SIGNALS); None if it was not (succeeded, failed, running)."""
    state, rc = a.get("state"), a.get("exit_code")
    if state in ("killed", "lost"):
        return state
    if state != "failed" or not isinstance(rc, int) or not (rc < 0 or rc - 128 in RESUME_SIGNALS):
        return None
    n = -rc if rc < 0 else rc - 128
    try:
        name = signal.Signals(n).name
    except ValueError:
        name = f"signal {n}"
    return f"failed by {name} (exit {rc})"


# ----------------------------------------------------------------------------- locks
_SQUEUE_CACHE: dict = {}


def slurm_job_gone(holder: dict) -> bool:
    """True only if the SLURM job the lock's runner ran in provably has no process left: squeue reports it ended or
    pending again, or it is this runner's own job in an earlier incarnation (requeued). Unknown -> False."""
    jid = holder.get("slurm_job_id")
    if not jid or not holder.get("slurm_node"):  # not a runner inside a SLURM job on a compute node
        return False
    if jid == os.environ.get("SLURM_JOB_ID") and holder.get("slurm_restart") != os.environ.get("SLURM_RESTART_COUNT"):
        return True
    hit = _SQUEUE_CACHE.get(jid)
    if hit and time.time() - hit[0] < SQUEUE_TTL_S:
        return hit[1]
    try:
        r = subprocess.run([SQUEUE, "-h", "-j", str(jid), "-o", "%T"], capture_output=True, text=True, timeout=30)
        if r.returncode == 0:
            gone = set(r.stdout.split()) <= SLURM_NO_PROCESSES  # nothing listed: long finished and purged
        else:
            gone = "invalid job id" in r.stderr.lower()
    except (OSError, subprocess.SubprocessError):
        gone = False
    _SQUEUE_CACHE[jid] = (time.time(), gone)
    return gone


def attempt_ended(path: Path, holder: dict) -> bool:
    """The attempt that holds lock `path` is over per the status.json next to it (same uid, final state): its run was
    reaped (end time) at least FOREIGN_GRACE_S ago, or it was marked killed inside a SLURM job and its kill deadline
    passed FOREIGN_GRACE_S ago (SLURM kills whatever the runner left)."""
    st = read_json(path.parent / "status.json")
    if not isinstance(st, dict) or st.get("uid") != holder.get("uid") or st.get("state") not in FINAL_STATES:
        return False
    t = st.get("end_unix")
    if t is None and st.get("state") == "killed" and holder.get("slurm_node"):
        t = st.get("kill_deadline_unix")
    return isinstance(t, (int, float)) and time.time() > t + FOREIGN_GRACE_S


def lock_state(path: Path) -> tuple[str, dict | None, os.stat_result | None]:
    """('free' | 'held' | 'orphan' | 'stale', holder, stat of the lock). Module doc, Exclusivity. 'orphan': written
    on this host, its runner is dead, its run is alive (and identified by pid and start time)."""
    try:
        st = path.stat()
    except FileNotFoundError:
        return "free", None, None
    except OSError:
        return "held", None, None
    holder = read_json(path)
    if not isinstance(holder, dict):  # never written empty by this runner; an old unreadable one was left by a crash
        return ("stale" if time.time() - st.st_mtime > GUARD_STALE_S else "held"), None, st
    if holder.get("host") == HOST:
        if pid_alive(holder.get("pid"), holder.get("pid_start")):
            return "held", holder, st
        if not group_alive(holder.get("child_pgid"), holder.get("child_start")):
            return "stale", holder, st
        return ("orphan" if holder.get("child_start") else "held"), holder, st
    if attempt_ended(path, holder) or slurm_job_gone(holder):
        return "stale", holder, st
    return "held", holder, st


def create_exclusive(path: Path, data: bytes) -> bool:
    """Create `path` with `data` atomically, never visible empty: write a temp file, hard-link it to `path` (fails if
    `path` exists). False if `path` exists. Falls back to O_CREAT|O_EXCL where hard links are not supported."""
    tmp = path.with_name(f"{path.name}.new.{safe_name(HOST)}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            try:  # NFS: a retried LINK whose first reply was lost reports EEXIST although it worked
                return os.stat(tmp).st_nlink == 2
            except OSError:
                return False
        except OSError:  # no hard links on this filesystem
            try:
                fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                return False
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
            return True
    finally:
        tmp.unlink(missing_ok=True)


def break_stale_lock(path: Path, holder, st0: os.stat_result | None) -> bool:
    """Delete a stale lock but never a fresh one: under a guard file (O_EXCL), re-check that `path` is still the same
    file (inode) with the same holder; an unreadable one must still be unreadable and old."""
    guard = path.with_name(path.name + ".break")
    try:
        fd = os.open(guard, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        try:  # the guard is held for milliseconds: an old one was left by a breaker that died
            if time.time() - guard.stat().st_mtime > GUARD_STALE_S:
                guard.unlink()
        except OSError:
            pass
        return False
    try:
        os.write(fd, json.dumps({"host": HOST, "pid": os.getpid()}).encode())
        os.close(fd)
        try:
            st = path.stat()
        except FileNotFoundError:
            return False
        if st0 is not None and (st.st_ino, st.st_dev) != (st0.st_ino, st0.st_dev):
            return False
        cur = read_json(path)
        if holder is None:
            if cur is not None or time.time() - st.st_mtime <= GUARD_STALE_S:
                return False
        elif cur != holder:
            return False
        path.unlink(missing_ok=True)
        return True
    finally:
        guard.unlink(missing_ok=True)


def lock_acquire(path: Path, info: dict) -> tuple[bool, str, dict | None, list]:
    """Create lock `path` holding `info`, breaking stale locks -> (acquired, state of the other lock if not,
    its holder, broken holders)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(info, indent=1).encode()
    broken = []
    for _ in range(5):
        if create_exclusive(path, data):
            return True, "acquired", None, broken
        state, holder, st = lock_state(path)
        if state == "free":
            continue
        if state == "stale":
            if break_stale_lock(path, holder, st):
                broken.append(holder)
                continue
            return False, "held", holder, broken  # someone else is breaking or replacing it: look again later
        return False, state, holder, broken
    state, holder, _ = lock_state(path)
    return False, state, holder, broken


def lock_update(path: Path, info: dict) -> None:
    """Rewrite our own lock (e.g. to add the run's pid); never touches someone else's."""
    if (read_json(path) or {}).get("uid") == info["uid"]:
        write_json(path, info)


def lock_release(path: Path, uid: str) -> None:
    """Best effort: delete our own lock (a lock we cannot delete is found stale later)."""
    try:
        if (read_json(path) or {}).get("uid") == uid:
            path.unlink(missing_ok=True)
    except OSError:
        pass


class Sampler(threading.Thread):
    """Samples one run: utilisation and memory of its GPU (nvidia-smi -i <device>) every `every` s, and the peak RSS
    (VmHWM) of its main process every <= 2 s. Without nvidia-smi or /proc those fields stay null."""

    def __init__(self, pid: int, device: str | None, every: float):
        super().__init__(daemon=True)
        self.pid, self.device, self.every = pid, device, every
        self.util, self.mem, self.hwm = [], [], []
        self._halt = threading.Event()

    def run(self):
        last_gpu = time.time()
        while not self._halt.wait(min(self.every, 2.0)):
            try:
                for line in Path(f"/proc/{self.pid}/status").read_text().splitlines():
                    if line.startswith("VmHWM:"):
                        self.hwm.append(int(line.split()[1]) / 1024)
            except (OSError, ValueError, IndexError):
                pass
            if self.device is not None and time.time() - last_gpu >= self.every:
                last_gpu = time.time()
                out = nvidia_smi("-i", self.device, "--query-gpu=utilization.gpu,memory.used",
                                 "--format=csv,noheader,nounits", timeout=20)
                try:
                    u, m = out.splitlines()[0].split(",")[:2]
                    self.util.append(float(u))
                    self.mem.append(float(m))
                except (AttributeError, IndexError, ValueError):
                    pass

    def stop(self) -> dict:
        self._halt.set()
        r = lambda xs, f: round(f(xs), 1) if xs else None  # noqa: E731
        return {"gpu_util_mean": r(self.util, lambda x: sum(x) / len(x)), "gpu_util_max": r(self.util, max),
                "gpu_mem_used_max_mib": r(self.mem, max), "n_gpu_samples": len(self.util),
                "rss_hwm_mib": r(self.hwm, max)}


@dataclass
class Attempt:
    rd: str
    device: str | None  # GPU entry; None for cpu jobs
    info: dict
    lock_path: Path
    uid: str
    proc: subprocess.Popen | None = None
    logf: object = None
    sampler: Sampler | None = None


# ----------------------------------------------------------------------------- the runner
class Runner:
    def __init__(self, args, mode: str):
        """mode: run | dry | status | prepare."""
        self.args, self.mode = args, mode
        self.repo = Path(args.repo).resolve()
        lr = Path(args.logs_root)
        self.logs = lr if lr.is_absolute() else self.repo / lr
        self.plan_jobs, self.plan_names = load_plans(args.plan)
        self.jobs = {rd: j for rd, j in self.plan_jobs.items() if not args.only or matches(rd, args.only)}
        if not self.jobs:
            die(f"--only {args.only} matches no run dir of the plan(s)")
        self.order = {rd: i for i, rd in enumerate(self.jobs)}
        force = getattr(args, "force", None) or []
        self.forced = {rd for rd in self.jobs if matches(rd, force)}
        if force and not self.forced:
            say(f"run_plan: warning: --force {force} matches no launched run dir")
        try:
            self.code = code_identity(self.repo)
        except (OSError, RuntimeError) as e:
            die(f"cannot read the git state of {self.repo} ({e}); run in a git checkout or set "
                f"TGJEPA_RUNNER_CODE_COMMIT")
        if self.code["dirty"]:
            msg = f"files under CODE_PATHS differ from HEAD {self.code['commit'][:10]}:\n{self.code['dirty_files']}"
            if mode == "run" and not args.allow_dirty:
                die(f"refusing to start: {msg}\n(commit them, or pass --allow-dirty to record dirty runs)")
            say(f"run_plan: warning: {msg}")
        self.torch_version, self.torch_cuda = torch_info()
        self.cpu_key = self.env_key("cpu")
        if mode in ("status", "prepare"):
            self.gpus, self.gpu_source = [], "not checked"
        else:
            self.gpus, self.gpu_source = gpu_slots(args.gpus)
            self.gpus = expand_slots(self.gpus, getattr(args, "slots_per_gpu", 1))
        probed = {d: gpu_query(d) for d in dict.fromkeys(phys(g) for g in self.gpus)}  # once per physical device
        query = {g: probed[phys(g)] for g in self.gpus}
        self.gpu_desc = {g: query[g][0] for g in self.gpus}
        self.gpu_uuid = {g: query[g][1] for g in self.gpus}
        self.gpu_key = {g: self.env_key((self.gpu_desc[g] or "unknown").split(",")[0].strip()) for g in self.gpus}
        # env keys a finished run may have to count as done; None = GPUs unknown here, env key of gpu runs not checked
        self.env_keys = {"cpu": {self.cpu_key}, "gpu": set(self.gpu_key.values()) or None}
        self.state = {rd: "pending" for rd in self.jobs}
        self.reason: dict[str, str] = {}  # why a job is blocked
        self.ran: set[str] = set()  # succeeded in this launch
        self.tries = {rd: 0 for rd in self.jobs}
        self.running: dict[str, Attempt] = {}
        self.holder: dict[str, dict | None] = {}  # locked jobs: who holds the lock
        self.next_check: dict[str, float] = {}  # locked jobs: when to look at the lock again
        self.next_try: dict[str, float] = {}  # pending jobs waiting for a dep another runner reruns
        self.dev_info: dict[str, dict] = {}  # GPU entry -> our GPU lock (while a run of ours uses that GPU)
        self.dev_wait: dict[str, float] = {}  # GPU entry -> do not try before (another runner's run uses it)
        self.dev_holder: dict[str, dict | None] = {}
        self.noted: set = set()  # one-time events already logged
        self.unkillable: set = set()  # orphan process groups we could not kill
        self.code_changed: str | None = None  # code identity seen when the code changed during the launch
        self.left: dict[str, str] | None = None  # --exit-when-idle: jobs left to other runners -> why
        self.tgjepa_path: str | None = None
        self.prep_proc: subprocess.Popen | None = None
        self.stop_sig = None
        self.second_sig = False
        self.event_error = False
        self.nonce = uuid.uuid4().hex[:8]
        name = self.plan_names[0] + (f"+{len(self.plan_names) - 1}" if len(self.plan_names) > 1 else "")
        self.launch_id = (getattr(args, "launch_id", None)
                          or f"{time.strftime('%Y%m%d-%H%M%S')}-{name}-{HOST.split('.')[0]}-{os.getpid()}")
        self.ldir = self.logs / "launches" / self.launch_id

    # ------------------------------------------------------------------ done / not done
    def env_key(self, gpu_model: str) -> str:
        parts = [platform.python_version(), self.torch_version, self.torch_cuda, gpu_model]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]

    def env_ok(self, key, kind) -> bool:
        gpu, cpu = self.env_keys["gpu"], self.env_keys["cpu"]
        keys = gpu if kind in GPU_KINDS else cpu if kind == "cpu" else (None if gpu is None else gpu | cpu)
        return keys is None or key in keys

    def read_status(self, rd: str) -> dict:
        st = read_json(self.logs / rd / "status.json")
        return st if isinstance(st, dict) else {}

    def fingerprint(self, rd: str) -> list:
        """The attempt a dependent consumes (as modal_sweep.py's dep_runs)."""
        st = self.read_status(rd)
        return [st.get("launch_id"), st.get("attempt"), st.get("code_commit"), st.get("env_key"), st.get("state")]

    def not_done(self, rd: str, memo: dict) -> str | None:
        """None if `rd` is done (skip-if-done, module doc), else the reason it is not. Run dirs not in the plans:
        succeeded at the current code commit and env key (modal_sweep's done_here)."""
        if rd in memo:
            return memo[rd]
        memo[rd] = "dependency cycle"
        job = self.plan_jobs.get(rd)
        st = self.read_status(rd)
        why = None
        if rd in self.forced and rd not in self.ran:
            why = "forced"
        elif not st:
            why = "never ran"
        elif st.get("state") != "succeeded":
            why = f"last attempt {st.get('state')}"
        elif st.get("code_commit") != self.code["code_commit"]:
            why = f"code commit {str(st.get('code_commit'))[:10]} != {self.code['code_commit'][:10]}"
        elif st.get("code_changed_during_run"):
            why = "the code changed while it ran"
        elif not self.env_ok(st.get("env_key"), job["kind"] if job else None):
            why = f"env key {st.get('env_key')} is not this machine's"
        elif job and st.get("argv") != job["argv"]:
            why = "argv changed"
        elif job and any(not (self.repo / o).exists() for o in job["outputs"]):
            why = "outputs missing"
        elif job:
            for d in job["deps"]:
                dwhy = self.not_done(d, memo)
                if dwhy is not None:
                    why = f"dep {d} not done ({dwhy})"
                    break
                if (st.get("dep_runs") or {}).get(d) != self.fingerprint(d):
                    why = f"dep {d} was rerun since"
                    break
        memo[rd] = why
        return why

    def evaluate(self) -> None:
        """Initial states: blocked (a dep outside the launch is not done), done (skip-if-done), else pending."""
        memo = {}
        for rd, j in self.jobs.items():
            ext = [(d, self.not_done(d, memo)) for d in j["deps"] if d not in self.jobs]
            ext = [(d, w) for d, w in ext if w is not None]
            if ext:
                self.state[rd] = "blocked"
                self.reason[rd] = f"dep outside this launch not done: {ext[0][0]} ({ext[0][1]})"
            elif self.not_done(rd, memo) is None:
                self.state[rd] = "done"
        self.propagate_blocked(log=False)

    def propagate_blocked(self, log: bool = True) -> bool:
        changed, any_change = True, False
        while changed:
            changed = False
            for rd, j in self.jobs.items():
                if self.state[rd] not in ("pending", "locked"):
                    continue
                bad = [d for d in j["deps"] if d in self.jobs and self.state[d] in ("failed", "blocked", "killed")]
                if bad:
                    self.state[rd] = "blocked"
                    self.reason[rd] = f"dep {bad[0]} {self.state[bad[0]]}"
                    changed = any_change = True
                    if log:
                        self.event("blocked", run_dir=rd, reason=self.reason[rd])
        return any_change

    def code_check(self) -> bool:
        """True if the code a run would execute now is still the launch's (module doc, Code). Otherwise records the
        change once (event code_changed) and returns False: no new run starts in this launch."""
        if self.code_changed is not None:
            return False
        try:
            now = code_identity(self.repo)
        except (OSError, RuntimeError) as e:
            now = {"code_commit": f"unknown (git failed: {e})", "dirty_files": ""}
        if now["code_commit"] == self.code["code_commit"]:
            self.code["commit"] = now["commit"]  # a commit outside CODE_PATHS: same code
            return True
        self.code_changed = now["code_commit"]
        self.event("code_changed", launch_code_commit=self.code["code_commit"], now=now["code_commit"],
                   dirty_files=now.get("dirty_files") or None,
                   note="no new run starts in this launch; running ones finish. Rerun the command to continue")
        return False

    # ------------------------------------------------------------------ launch bookkeeping
    def event(self, ev: str, **kw) -> None:
        """One line in logs/launches/<id>/events.jsonl (run mode) and on stdout; never raises."""
        rec = {"t": utc(), "ev": ev, **kw}
        if self.mode == "run":
            try:
                self.ldir.mkdir(parents=True, exist_ok=True)
                with open(self.ldir / "events.jsonl", "a") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
            except OSError as e:
                if not self.event_error:
                    self.event_error = True
                    say(f"run_plan: warning: cannot write {self.ldir / 'events.jsonl'}: {e!r}", sys.stderr)
        extra = " ".join(f"{k}={v}" for k, v in kw.items() if k != "run_dir")
        stamp = time.strftime("%H:%M:%SZ", time.gmtime())
        say(f"[run_plan {stamp}] {ev} {kw.get('run_dir', '')} {extra}".rstrip())

    def event_once(self, key, ev: str, **kw) -> None:
        if key not in self.noted:
            self.noted.add(key)
            self.event(ev, **kw)

    def counts(self) -> dict:
        return dict(sorted(Counter(self.state.values()).items()))

    def write_launch_status(self, finished: bool = False) -> None:
        try:
            write_json(self.ldir / "status.json", {
                "launch_id": self.launch_id, "plans": self.args.plan, "plan_names": self.plan_names, "host": HOST,
                "pid": os.getpid(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "commit": self.code["commit"],
                "code_commit": self.code["code_commit"], "dirty": self.code["dirty"], "launcher_sha": LAUNCHER_SHA,
                "code_changed": self.code_changed, "tgjepa_path": self.tgjepa_path,
                "env_keys": {"cpu": self.cpu_key, **{f"gpu {g}": k for g, k in self.gpu_key.items()}},
                "gpus": self.gpus, "gpu_source": self.gpu_source, "cpu_slots": self.args.cpu_slots,
                "updated": utc(), "finished": finished, "counts": self.counts(), "state": self.state,
                "running": {rd: {"attempt": a.info["attempt"], "device": a.device, "pid": a.info.get("pid")}
                            for rd, a in self.running.items()},
                "gpus_busy_elsewhere": {g: self.dev_holder.get(g) for g, t in self.dev_wait.items() if t > time.time()},
                "blocked": {rd: self.reason.get(rd) for rd, s in self.state.items() if s == "blocked"},
                "locked": {rd: self.holder.get(rd) for rd, s in self.state.items() if s == "locked"}})
        except OSError as e:
            self.event_once("launch_status_error", "launch_status_write_failed", error=repr(e))

    def lock_info(self, uid: str, label: str, **kw) -> dict:
        return {"host": HOST, "pid": os.getpid(), "pid_start": proc_start(os.getpid()), "launch_id": self.launch_id,
                "uid": uid, "run_dir": label, "start": utc(), "start_unix": time.time(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_node": os.environ.get("SLURMD_NODENAME"),
                "slurm_restart": os.environ.get("SLURM_RESTART_COUNT"), **kw}

    def acquire(self, path: Path, info: dict, label: str) -> tuple[bool, str, dict | None]:
        """lock_acquire, logging broken stale locks; an orphan holder (module doc) is killed first."""
        state, holder = "held", None
        for _ in range(3):
            ok, state, holder, broken = lock_acquire(path, info)
            for b in broken:
                self.event("stale_lock_broken", run_dir=label, lock=str(path), holder=b)
            if ok:
                return True, "acquired", None
            if state != "orphan" or not self.kill_orphan(holder, label):
                return False, state, holder
        return False, state, holder

    def kill_orphan(self, holder: dict, label: str) -> bool:
        """SIGTERM, then SIGKILL, a run whose runner (on this host) is dead. True if it is gone."""
        pgid, start = holder.get("child_pgid"), holder.get("child_start")
        if (pgid, start) in self.unkillable:
            return False
        self.event("orphan_kill", run_dir=label, pgid=pgid, holder_launch=holder.get("launch_id"),
                   note="its runner is dead, so nobody can record it; it is killed and rerun")
        signal_group(pgid, signal.SIGTERM)
        t = time.time()
        while group_alive(pgid, start) and time.time() - t < self.args.kill_grace and self.stop_sig is None:
            time.sleep(0.1)
        if group_alive(pgid, start):
            signal_group(pgid, signal.SIGKILL)
            t = time.time()
            while group_alive(pgid, start) and time.time() - t < 10:
                time.sleep(0.1)
        if group_alive(pgid, start):
            self.unkillable.add((pgid, start))
            self.event("orphan_kill_failed", run_dir=label, pgid=pgid)
            return False
        self.event("orphan_killed", run_dir=label, pgid=pgid)
        return True

    def heartbeat(self) -> None:
        """Refresh the mtime of our locks (shown by `status`, so a dead runner's locks can be told apart)."""
        paths = [a.lock_path for a in self.running.values()] + [self.dev_lock(g) for g in self.dev_info]
        for p in paths:
            try:
                os.utime(p)
            except OSError:
                pass

    # ------------------------------------------------------------------ GPUs
    def dev_lock(self, g: str) -> Path:
        # slot 0 of --slots-per-gpu uses the plain device lock, the one a one-slot runner takes, so one-slot and
        # multi-slot runners on this host never exceed the larger slot count on a GPU together
        slot = g[len(phys(g)):]  # "" or "#<i>"
        slot = "" if slot == "#0" else slot
        return self.logs / "gpus" / safe_name(HOST) / f"{safe_name((self.gpu_uuid.get(g) or phys(g)) + slot)}.lock"

    def take_device(self, kind: str, rd: str):
        """A free GPU entry, its lock taken, for gpu kinds; "" for a free cpu slot; None if none is free."""
        if kind not in GPU_KINDS:
            n_cpu = sum(1 for a in self.running.values() if a.device is None)
            return "" if n_cpu < self.args.cpu_slots else None
        used = {a.device for a in self.running.values() if a.device is not None}
        for g in self.gpus:
            if g in used or g in self.dev_info or time.time() < self.dev_wait.get(g, 0):
                continue
            info = self.lock_info(f"{self.launch_id}:{self.nonce}:gpu:{g}:{rd}:{self.tries[rd] + 1}", rd, device=g)
            try:
                ok, state, holder = self.acquire(self.dev_lock(g), info, rd)
            except OSError as e:
                self.fail_start(rd, f"cannot create GPU lock {self.dev_lock(g)}: {e!r}")
                return None
            if ok:
                self.dev_info[g] = info
                self.dev_wait.pop(g, None)
                return g
            if self.dev_holder.get(g) != holder:
                self.event("gpu_busy", device=g, holder=holder, note="another runner's run uses it; waiting")
            self.dev_holder[g] = holder
            self.dev_wait[g] = time.time() + self.args.lock_recheck
        return None

    def release_device(self, g: str | None) -> None:
        info = self.dev_info.pop(g, None) if g is not None else None
        if info:
            lock_release(self.dev_lock(g), info["uid"])

    # ------------------------------------------------------------------ scheduling
    def dep_ok(self, d: str) -> bool:
        # deps outside the launch were checked at the start (not done -> blocked) and are re-checked in start()
        return self.state[d] in ("succeeded", "done") if d in self.jobs else True

    def ready(self) -> list[str]:
        return [rd for rd, s in self.state.items() if s == "pending" and all(map(self.dep_ok, self.jobs[rd]["deps"]))]

    def start_ready(self) -> bool:
        if self.code_changed is not None:
            return False
        ready = [rd for rd in self.ready() if time.time() >= self.next_try.get(rd, 0)]
        ready.sort(key=lambda rd: (-self.jobs[rd]["priority"], self.order[rd]))
        changed = False
        for rd in ready:
            if self.stop_sig is not None or self.code_changed is not None:
                break
            if self.state[rd] != "pending" or not all(map(self.dep_ok, self.jobs[rd]["deps"])):
                continue  # changed by an earlier start in this pass (deps_still_ok)
            device = self.take_device(self.jobs[rd]["kind"], rd)
            if device is None:
                continue
            self.start(rd, device or None)
            if rd not in self.running:
                self.release_device(device or None)
            changed = True
        return changed

    def set_locked(self, rd: str, holder) -> None:
        if self.holder.get(rd, "-") != holder:
            self.event("locked", run_dir=rd, holder=holder)
        self.holder[rd] = holder
        self.state[rd] = "locked"
        self.next_check[rd] = time.time() + self.args.lock_recheck

    def recheck_locks(self) -> bool:
        """Locked jobs: once the other runner's lock is gone (or stale / orphan), done if it finished the run, else
        pending (start() then breaks the lock or kills the orphan)."""
        if self.code_changed is not None:
            return False
        changed = False
        for rd in [r for r, s in self.state.items() if s == "locked" and time.time() >= self.next_check[r]]:
            state, holder, st = lock_state(self.logs / rd / ".lock")
            if state == "held":
                self.next_check[rd] = time.time() + self.args.lock_recheck
                if holder and holder.get("host") != HOST and st and time.time() - st.st_mtime > HEARTBEAT_WARN_S:
                    self.event_once(("old_lock", rd, holder.get("uid")), "lock_not_refreshed", run_dir=rd,
                                    holder=holder, minutes=round((time.time() - st.st_mtime) / 60),
                                    note="its runner may be dead: delete the .lock by hand once that is sure")
                continue
            self.state[rd] = "done" if self.not_done(rd, {}) is None else "pending"
            self.event("lock_released", run_dir=rd, lock=state, new_state=self.state[rd])
            changed = True
        return changed

    def left_to_others(self) -> dict[str, str] | None:
        """--exit-when-idle: {job: why} if every job still to do (pending / locked) is held by another runner's lock,
        waits for a dep outside the launch that another runner is rerunning, or depends (transitively) on such a job;
        else None (something here may still start: wait as usual). Call when nothing of ours runs."""
        rest = [rd for rd, s in self.state.items() if s in ("pending", "locked")]
        left = {}
        for rd in rest:
            if self.state[rd] == "locked":
                h = self.holder.get(rd) or {}
                left[rd] = (f"held by {h.get('host')}:{h.get('pid')} (SLURM job {h.get('slurm_job_id')}, launch "
                            f"{h.get('launch_id')})")
            elif self.next_try.get(rd, 0) > time.time():
                left[rd] = "a dep outside this launch is being rerun by another runner"
        grew = True
        while grew:
            grew = False
            for rd in rest:
                dep = next((d for d in self.jobs[rd]["deps"] if d in left), None) if rd not in left else None
                if dep is not None:
                    left[rd] = f"waits for {dep}"
                    grew = True
        return left if rest and len(left) == len(rest) else None

    def deps_still_ok(self, rd: str) -> bool:
        """Under rd's lock: every dep is still done and nobody is rerunning it (another runner may have taken one
        over since this launch saw it done). Otherwise rd does not start now."""
        memo = {}
        for d in self.jobs[rd]["deps"]:
            ls, holder, _ = lock_state(self.logs / d / ".lock")
            why = f"its lock is {ls}" if ls != "free" else self.not_done(d, memo)
            if why is None:
                continue
            self.event_once(("dep_changed", rd, d, why), "dep_changed", run_dir=rd, dep=d, reason=why)
            if d in self.jobs:  # wait for it (another runner's lock) or rerun it here
                if ls != "free":
                    self.set_locked(d, holder)
                else:
                    self.state[d] = "pending"
                    self.ran.discard(d)
            elif ls != "free":  # outside the launch, being rerun elsewhere: try again later
                self.next_try[rd] = time.time() + self.args.lock_recheck
            else:
                self.state[rd] = "blocked"
                self.reason[rd] = f"dep outside this launch no longer done: {d} ({why})"
                self.event("blocked", run_dir=rd, reason=self.reason[rd])
            return False
        return True

    def start(self, rd: str, device: str | None) -> None:
        """Claim the run dir; under the claim re-check skip-if-done, the deps and the code; then start an attempt."""
        uid = f"{self.launch_id}:{self.nonce}:{rd}:{self.tries[rd] + 1}"
        lock_path = self.logs / rd / ".lock"
        lock_info = self.lock_info(uid, rd, device=device)
        try:
            ok, _, holder = self.acquire(lock_path, lock_info, rd)
        except OSError as e:
            self.fail_start(rd, f"cannot create {lock_path}: {e!r}")
            return
        if not ok:
            self.set_locked(rd, holder)
            return
        self.holder.pop(rd, None)
        try:
            if self.not_done(rd, {}) is None:  # another runner finished it meanwhile
                self.state[rd] = "done"
                self.event("skip_done", run_dir=rd, note="finished by another runner")
            elif self.deps_still_ok(rd) and self.code_check():
                self.launch_attempt(rd, device, uid, lock_path, lock_info)
        except OSError as e:
            if rd not in self.running:
                self.fail_start(rd, repr(e))
        finally:
            if rd not in self.running:
                lock_release(lock_path, uid)

    def fail_start(self, rd: str, reason: str) -> None:
        self.state[rd] = "failed"
        self.reason[rd] = reason
        self.event("start_failed", run_dir=rd, reason=reason)

    def next_attempt(self, ldir: Path, rd: str) -> int:
        """1 + the highest attempt number so far. Attempts still marked running belong to a runner that died without
        a trace (we hold the lock now): they are marked lost."""
        ldir.mkdir(parents=True, exist_ok=True)
        nums = []
        for f in ldir.glob("attempt*.json"):
            m = re.fullmatch(r"attempt(\d+)\.json", f.name)
            if not m:
                continue
            nums.append(int(m.group(1)))
            a = read_json(f)
            if isinstance(a, dict) and a.get("state") == "running":
                a.update(state="lost", found_lost=utc())
                write_json(f, a)
                self.event("found_lost", run_dir=rd, attempt=a.get("attempt"), launch=a.get("launch_id"))
        return max(nums, default=0) + 1

    def resume_decision(self, job: dict, attempt: int, env_key: str, dep_runs: dict) -> tuple[int | None, str]:
        """(number of the previous attempt that attempt `attempt` continues, or None for a fresh start; why). Module
        doc, Fresh start or resume. Called under the run's lock, after next_attempt marked dead attempts lost."""
        rd, prev_n = job["run_dir"], attempt - 1
        if not job["resumable"]:
            return None, "job not resumable"
        if rd in self.forced:
            return None, "--force"
        if prev_n < 1:
            return None, "first attempt"
        prev = read_json(self.logs / rd / f"attempt{prev_n}.json")
        if not isinstance(prev, dict):
            return None, f"attempt{prev_n}.json unreadable"
        how = interrupted(prev)
        if how is None:
            return None, f"attempt {prev_n} {prev.get('state')} (exit {prev.get('exit_code')}), not interrupted"
        if self.code["dirty"] or prev.get("dirty"):
            return None, "dirty code"
        for key, now in (("code_commit", self.code["code_commit"]), ("env_key", env_key), ("argv", job["argv"]),
                         ("dep_runs", dep_runs)):
            if prev.get(key) != now:
                return None, f"attempt {prev_n} {how}, but its {key} differs"
        if not (self.repo / rd / TRAIN_STATE).is_file():
            return None, f"attempt {prev_n} {how}, but there is no {rd}/{TRAIN_STATE}"
        return prev_n, f"attempt {prev_n} {how}; same code commit, env key, argv and deps; {TRAIN_STATE} present"

    def clear_outputs(self, job: dict) -> None:
        """A fresh start deletes the run's previous results. Only relative paths inside the repo (checked on
        the path as written, so runs/ may be a symlink to scratch storage), at least two levels deep, not under or
        above the logs dir, and not a dependency's run dir."""
        logs = self.logs.resolve()
        deps = [os.path.normpath(d) for d in job["deps"]]
        deps_res = [(self.repo / d).resolve() for d in job["deps"]]
        for o in job["outputs"]:
            rel = os.path.normpath(o)
            parts = Path(rel).parts
            p = self.repo / rel
            unsafe = (os.path.isabs(o) or ".." in parts or len(parts) < 2
                      or any(rel == d or rel.startswith(d + os.sep) or d.startswith(rel + os.sep) for d in deps))
            if not unsafe:
                r = p.resolve()
                unsafe = (r == logs or logs in r.parents or r in logs.parents or r == self.repo
                          or r in self.repo.parents or any(r == d or r in d.parents or d in r.parents
                                                           for d in deps_res))
            if unsafe:
                self.event("output_not_cleared", run_dir=job["run_dir"], output=o)
            elif p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            elif p.exists() or p.is_symlink():
                p.unlink()

    def write_attempt(self, info: dict) -> None:
        ldir = self.logs / info["run_dir"]
        write_json(ldir / f"attempt{info['attempt']}.json", info)
        write_json(ldir / "status.json", info)

    def child_env(self, cvd: str, omp=None) -> dict:
        """Environment of a run: its GPU, this checkout's tgjepa first on the path (module doc, Code). TGJEPA_RESUME is
        never inherited (only launch_attempt sets it, for a resumed attempt)."""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=cvd, PYTHONUNBUFFERED="1")
        env.pop("TGJEPA_RESUME", None)
        env["PYTHONPATH"] = str(self.repo) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        if omp:
            env["OMP_NUM_THREADS"] = str(omp)
        return env

    def check_package(self, strict: bool = True) -> None:
        """Refuse to run if `import tgjepa` in a run (a script under scripts/, PYTHONPATH=<repo>) would not load
        <repo>/tgjepa, e.g. a meta-path editable finder of another checkout. Repos without tgjepa/ are not checked."""
        pkg = self.repo / "tgjepa"
        if not pkg.is_dir():
            return
        code = ("import sys, importlib.util as u; sys.path.pop(0); s = u.find_spec('tgjepa'); "
                "print(s.origin if s and s.origin else (list(s.submodule_search_locations)[0] "
                "if s and s.submodule_search_locations else ''))")
        try:
            r = subprocess.run([sys.executable, "-c", code], cwd=self.repo, env=self.child_env(""),
                               capture_output=True, text=True, timeout=120)
            origin, err = r.stdout.strip(), r.stderr.strip()
        except (OSError, subprocess.SubprocessError) as e:
            origin, err = "", repr(e)
        path = Path(origin).resolve() if origin else None
        if path is not None and pkg.resolve() in (path, *path.parents):
            self.tgjepa_path = str(path.parent if path.name == "__init__.py" else path)
            return
        msg = (f"runs would import tgjepa from {origin or 'nowhere'} {err[-300:]}, not from {pkg}. Run "
               f"`pip install -e .` in {self.repo} with this environment ({sys.executable}).")
        if strict:
            die(msg)
        say(f"run_plan: warning: {msg}")

    def launch_attempt(self, rd: str, device: str | None, uid: str, lock_path: Path, lock_info: dict) -> None:
        job = self.jobs[rd]
        ldir = self.logs / rd
        attempt = self.next_attempt(ldir, rd)
        self.tries[rd] += 1
        gpu_job = job["kind"] in GPU_KINDS
        env_key = self.gpu_key[device] if gpu_job else self.cpu_key
        dep_runs = {d: self.fingerprint(d) for d in job["deps"]}
        resume_of, why = self.resume_decision(job, attempt, env_key, dep_runs)
        self.event("resume" if resume_of is not None else "fresh", run_dir=rd, attempt=attempt, resume_of=resume_of,
                   why=why)
        if resume_of is None:
            self.clear_outputs(job)
        cvd = phys(device) if gpu_job else ""
        now = time.time()
        info = {
            "run_dir": rd, "argv": job["argv"], "exec_argv": exec_argv(job["argv"]), "kind": job["kind"],
            "deps": job["deps"], "outputs": job["outputs"], "dataset": job.get("dataset"),
            "priority": job["priority"], "commit": self.code["commit"], "code_commit": self.code["code_commit"],
            "dirty": self.code["dirty"], "env_key": env_key,
            "python": platform.python_version(), "torch": self.torch_version, "torch_cuda": self.torch_cuda,
            "tgjepa_path": self.tgjepa_path, "launcher_sha": LAUNCHER_SHA, "launch_id": self.launch_id,
            "plan": job["plan"], "uid": uid, "host": HOST, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "gpu": (self.gpu_desc[device] or "unknown") if gpu_job else "cpu",
            "gpu_uuid": self.gpu_uuid.get(device) if gpu_job else None, "cuda_visible_devices": cvd,
            "co_running_at_start": 1 if gpu_job else 1 + sum(a.device is None for a in self.running.values()),
            "runner_pid": os.getpid(), "pid": None, "state": "running", "start": utc(now), "start_unix": now,
            "attempt": attempt, "try_in_launch": self.tries[rd], "dep_runs": dep_runs,
            "resumed": resume_of is not None, "resume_of": resume_of,
            "gpu_util_mean": None, "gpu_util_max": None, "gpu_mem_used_max_mib": None, "rss_max_mib": None,
            "exit_code": None, "end": None, "end_unix": None, "wall_minutes": None,
        }
        self.write_attempt(info)
        att = Attempt(rd, device if gpu_job else None, info, lock_path, uid)
        env = self.child_env(cvd, job.get("omp_threads") or self.args.omp_threads)
        env["TGJEPA_RUN_UID"] = uid
        if resume_of is not None:
            env["TGJEPA_RESUME"] = "1"
        att.logf = open(ldir / f"attempt{attempt}.log", "w")
        head = ["run_dir", "attempt", "argv", "commit", "code_commit", "dirty", "host", "gpu", "cuda_visible_devices",
                "start", "resumed", "resume_of"]
        att.logf.write("# " + json.dumps({k: info[k] for k in head}) + "\n")
        att.logf.flush()
        try:
            att.proc = subprocess.Popen(info["exec_argv"], cwd=self.repo, env=env, stdin=subprocess.DEVNULL,
                                        stdout=att.logf, stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as e:
            att.logf.write(f"# could not start: {e!r}\n")
            info["reason"] = f"could not start: {e!r}"
            self.event("start_failed", run_dir=rd, reason=repr(e))
            self.finalize(att, None, None, killed=False)
            return
        # Tracked from here on, before any more I/O: every way out (end, signal, runner error) kills and records it.
        self.running[rd] = att
        self.state[rd] = "running"
        pid = att.proc.pid
        info["pid"] = pid
        child = {"child_pid": pid, "child_pgid": pid, "child_start": proc_start(pid)}
        att.sampler = Sampler(pid, None if att.device is None else phys(att.device), self.args.sample_interval)
        att.sampler.start()
        try:
            lock_info.update(child)
            lock_update(lock_path, lock_info)
            if att.device is not None and att.device in self.dev_info:
                self.dev_info[att.device].update(child)
                lock_update(self.dev_lock(att.device), self.dev_info[att.device])
            self.write_attempt(info)
        except OSError as e:
            self.event("log_write_failed", run_dir=rd, error=repr(e))
        self.event("start", run_dir=rd, attempt=attempt, device=att.device or "cpu", kind=job["kind"],
                   try_in_launch=self.tries[rd], pid=pid)

    def finalize(self, att: Attempt, rc: int | None, rss: float | None, killed: bool) -> None:
        """Record the end of an attempt (attempt json, then status.json), release its locks, update the job state.
        Never raises OSError: a record that cannot be written makes the job failed in this launch (and the attempt
        is found running -> lost next time)."""
        rd, info = att.rd, att.info
        error = None
        try:
            stats = att.sampler.stop() if att.sampler else {}
            if att.proc is not None and signal_group(att.proc.pid, signal.SIGKILL):
                info["stray_processes_killed"] = True  # processes the run left behind in its process group
            rss_vals = [v for v in (stats.pop("rss_hwm_mib", None), rss) if v is not None]
            info.update(stats)
            info["rss_max_mib"] = round(max(rss_vals), 1) if rss_vals else None
            end = time.time()
            state = "killed" if killed else "succeeded" if rc == 0 else "failed"
            info.update(state=state, exit_code=rc, end=utc(end), end_unix=end,
                        wall_minutes=round((end - info["start_unix"]) / 60, 2))
            missing = [o for o in info["outputs"] if not (self.repo / o).exists()]
            if state == "succeeded" and missing:
                info["missing_outputs"] = missing
            if state == "succeeded":  # the code must not have changed under the run (module doc, Code)
                try:
                    now = code_identity(self.repo)["code_commit"]
                except (OSError, RuntimeError) as e:
                    now = f"unknown (git failed: {e})"
                if now != self.code["code_commit"]:
                    info["code_changed_during_run"] = now
                    self.code_check()
            try:
                if att.logf is not None:
                    att.logf.close()
            except OSError:
                pass
            self.write_attempt(info)
        except OSError as e:
            error = repr(e)
        finally:
            self.running.pop(rd, None)
            lock_release(att.lock_path, att.uid)
            self.release_device(att.device)
        state = info["state"]
        if error is not None:
            self.state[rd] = "failed"
            self.reason[rd] = f"cannot record the attempt: {error}"
            self.event("write_failed", run_dir=rd, attempt=info["attempt"], state=state, error=error)
        elif state == "succeeded":
            self.state[rd] = "succeeded"
            self.ran.add(rd)
        elif state == "killed":
            self.state[rd] = "killed"
        else:
            self.state[rd] = "pending" if self.tries[rd] <= self.args.retries else "failed"
        self.event("end", run_dir=rd, attempt=info["attempt"], state=state, new_state=self.state[rd], exit_code=rc,
                   wall_minutes=info["wall_minutes"], log=f"{rd}/attempt{info['attempt']}.log")

    def reap(self) -> bool:
        changed = False
        for att in list(self.running.values()):
            rc, rss = wait_child(att.proc)
            if rc is None:
                continue
            if rc < 0 and self.stop_sig is None:  # died from a signal: the same SIGTERM may be about to reach us
                t = time.time()
                while self.stop_sig is None and time.time() - t < 1.0:
                    time.sleep(0.05)
            self.finalize(att, rc, rss, killed=self.stop_sig is not None)
            changed = True
        return changed

    def on_signal(self, signum, frame):
        if self.stop_sig is None:
            self.stop_sig = signum
        else:
            self.second_sig = True  # a second signal: skip the grace period

    def signal_all(self, sig: int) -> None:
        for att in list(self.running.values()):
            if att.proc is not None:
                signal_group(att.proc.pid, sig)
        if self.prep_proc is not None:
            signal_group(self.prep_proc.pid, sig)

    def shutdown(self) -> int:
        """SIGTERM every run's process group (first, before any I/O), SIGKILL after --kill-grace s, mark the attempts
        killed, release locks."""
        self.signal_all(signal.SIGTERM)
        t = time.time()
        name = signal.Signals(self.stop_sig).name
        self.event("signal", signal=name, running=sorted(self.running))
        for att in list(self.running.values()):
            # recorded before waiting, in case we are killed too (the deadline lets other nodes judge the lock)
            att.info.update(state="killed", killed_by=name, kill_deadline_unix=t + self.args.kill_grace)
            try:
                self.write_attempt(att.info)
            except OSError:
                pass
        while self.running and time.time() - t < self.args.kill_grace and not self.second_sig:
            for att in list(self.running.values()):
                rc, rss = wait_child(att.proc)
                if rc is not None:
                    self.finalize(att, rc, rss, killed=True)
            time.sleep(0.05)
        self.signal_all(signal.SIGKILL)
        for att in list(self.running.values()):
            rc, rss = wait_child(att.proc, block=True)
            self.finalize(att, rc, rss, killed=True)
        self.write_launch_status(finished=True)
        self.summary()
        return 128 + self.stop_sig

    # ------------------------------------------------------------------ datasets
    def prepare(self, ds: str, skip_done: bool = False) -> bool | None:
        """Load dataset `ds` once (module doc, Datasets), one process at a time across runners. True if it worked,
        False if not, None if a signal stopped it. skip_done (the `run` path): if another runner already prepared
        `ds` successfully at this code commit (logs/prepare/<ds>/status.json), do not load it again; many runners
        start together and would otherwise take turns loading every dataset."""
        pdir = self.logs / "prepare" / safe_name(ds)
        lock = pdir / ".lock"
        uid = f"{self.launch_id}:{self.nonce}:prepare:{ds}"
        info = self.lock_info(uid, f"prepare/{ds}")
        waited = None
        while True:
            if self.stop_sig is not None:
                return None
            ok, _, holder = self.acquire(lock, info, f"prepare/{ds}")
            if ok:
                prev = read_json(pdir / "status.json") if skip_done else None
                if (isinstance(prev, dict) and prev.get("state") == "succeeded"
                        and prev.get("code_commit") == self.code["code_commit"]):
                    lock_release(lock, uid)
                    self.event("prepare_skip", dataset=ds, prepared_by=prev.get("launch_id"))
                    return True
                break
            if holder != waited:
                self.event("prepare_wait", dataset=ds, holder=holder)
                waited = holder
            t = time.time()
            while time.time() - t < self.args.lock_recheck and self.stop_sig is None:
                time.sleep(min(self.args.poll_interval, 0.5))
        t0 = time.time()
        log = pdir / f"{safe_name(self.launch_id)}.log"
        status = {"dataset": ds, "uid": uid, "launch_id": self.launch_id, "host": HOST, "state": "running",
                  "code_commit": self.code["code_commit"], "log": str(log), "start": utc(t0), "start_unix": t0,
                  "end": None, "end_unix": None, "exit_code": None}
        rc, killed = None, False
        try:
            write_json(pdir / "status.json", status)
            with open(log, "w") as logf:
                self.prep_proc = subprocess.Popen(
                    [sys.executable, "-c", self.args.prepare_code, ds], cwd=self.repo, env=self.child_env(""),
                    stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
            pid = self.prep_proc.pid
            info.update(child_pid=pid, child_pgid=pid, child_start=proc_start(pid))
            lock_update(lock, info)
            self.event("prepare", dataset=ds, pid=pid, log=str(log))
            last_hb = time.time()
            while rc is None:
                if self.stop_sig is not None and not killed:
                    killed = True
                    signal_group(pid, signal.SIGTERM)
                    t_kill = time.time()
                    while (wait_child(self.prep_proc)[0] is None and time.time() - t_kill < self.args.kill_grace
                           and not self.second_sig):
                        time.sleep(0.05)
                    signal_group(pid, signal.SIGKILL)
                rc = wait_child(self.prep_proc)[0]
                if rc is None:
                    time.sleep(min(self.args.poll_interval, 0.5))
                    if time.time() - last_hb > HEARTBEAT_S:
                        last_hb = time.time()
                        try:
                            os.utime(lock)
                        except OSError:
                            pass
        except OSError as e:
            status["reason"] = repr(e)
        finally:
            if self.prep_proc is not None:
                signal_group(self.prep_proc.pid, signal.SIGKILL)
                rc = wait_child(self.prep_proc, block=True)[0] if rc is None else rc
                self.prep_proc = None
            end = time.time()
            status.update(state="killed" if killed else "succeeded" if rc == 0 else "failed", exit_code=rc,
                          end=utc(end), end_unix=end, wall_minutes=round((end - t0) / 60, 2))
            try:
                write_json(pdir / "status.json", status)
            except OSError:
                pass
            lock_release(lock, uid)
        self.event("prepare_end", dataset=ds, state=status["state"], exit_code=rc, wall_minutes=status["wall_minutes"])
        return None if killed else rc == 0

    def prepare_all(self) -> bool:
        """Prepare the datasets of the pending jobs; block a dataset's jobs if that fails. False if stopped."""
        need = list(dict.fromkeys(j.get("dataset") for rd, j in self.jobs.items()
                                  if self.state[rd] == "pending" and j.get("dataset")))
        for ds in need:
            ok = self.prepare(ds, skip_done=True)
            if ok is None:
                return False
            if not ok:
                for rd, j in self.jobs.items():
                    if j.get("dataset") == ds and self.state[rd] == "pending":
                        self.state[rd] = "blocked"
                        self.reason[rd] = f"preparing dataset {ds} failed (logs/prepare/{safe_name(ds)}/)"
                        self.event("blocked", run_dir=rd, reason=self.reason[rd])
        self.propagate_blocked()
        return True

    # ------------------------------------------------------------------ entry points
    def run(self) -> int:
        self.evaluate()
        todo = [rd for rd, s in self.state.items() if s == "pending"]
        n_gpu = sum(self.jobs[rd]["kind"] in GPU_KINDS for rd in todo)
        if n_gpu and not self.gpus:
            die(f"{n_gpu} gpu jobs to run but no GPU: {self.gpu_source}. Pass --gpus or set CUDA_VISIBLE_DEVICES.")
        if len(todo) > n_gpu and self.args.cpu_slots < 1:
            die("cpu jobs to run but --cpu-slots < 1")
        if todo:
            self.check_package()
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(s) != signal.SIG_IGN:  # keep `nohup` / background-job ignores
                signal.signal(s, self.on_signal)
        write_json(self.ldir / "plan.json", {"plans": self.args.plan, "names": self.plan_names, "only": self.args.only,
                                             "force": self.args.force, "jobs": list(self.jobs.values())})
        self.event("launch", launch_id=self.launch_id, host=HOST, n_jobs=len(self.jobs), counts=self.counts(),
                   code_commit=self.code["code_commit"], commit=self.code["commit"], dirty=self.code["dirty"],
                   gpus={g: self.gpu_desc[g] for g in self.gpus}, gpu_source=self.gpu_source,
                   env_keys=sorted(set(self.gpu_key.values()) | {self.cpu_key}), cpu_slots=self.args.cpu_slots,
                   retries=self.args.retries, logs=str(self.logs), tgjepa_path=self.tgjepa_path,
                   slurm_job_id=os.environ.get("SLURM_JOB_ID"))
        for rd, s in self.state.items():
            if s == "done":
                self.event("skip_done", run_dir=rd, attempt=self.read_status(rd).get("attempt"))
            elif s == "blocked":
                self.event("blocked", run_dir=rd, reason=self.reason.get(rd))
        self.write_launch_status()
        last_write = last_hb = time.time()
        idle_since = None  # --exit-when-idle: since when everything left is held by other runners
        try:
            if not self.args.no_prepare and not self.prepare_all():
                return self.shutdown()
            while True:
                if self.stop_sig is not None:
                    return self.shutdown()
                changed = self.reap() | self.propagate_blocked() | self.recheck_locks() | self.start_ready()
                if self.code_changed is not None and not self.running:
                    break
                states = set(self.state.values())
                if not self.running and not states & {"pending", "locked"}:
                    break
                left = self.left_to_others() if self.args.exit_when_idle and not self.running else None
                if left is None:
                    idle_since = None
                elif idle_since is None:
                    idle_since = time.time()
                elif time.time() - idle_since >= self.args.lock_recheck:  # still so after the locks were rechecked
                    self.left = left
                    break
                if not self.running and not changed and "locked" not in states and not self.ready():
                    for rd in [r for r, s in self.state.items() if s == "pending"]:  # cannot happen; never spin
                        self.state[rd], self.reason[rd] = "blocked", "unrunnable"
                        self.event("blocked", run_dir=rd, reason="unrunnable")
                    changed = True
                if time.time() - last_hb > HEARTBEAT_S:
                    self.heartbeat()
                    last_hb = time.time()
                if changed or time.time() - last_write > 60:
                    self.write_launch_status()
                    last_write = time.time()
                time.sleep(self.args.poll_interval)
        except BaseException:
            try:  # a runner error must not leave runs behind
                if self.running or self.prep_proc is not None:
                    self.stop_sig = self.stop_sig or signal.SIGTERM
                    self.second_sig = True
                    self.shutdown()
            finally:
                self.signal_all(signal.SIGKILL)
            raise
        if self.code_changed is not None:
            self.event("stopped", reason="code changed during the launch", launch_code_commit=self.code["code_commit"],
                       now=self.code_changed, counts=self.counts())
            self.write_launch_status(finished=True)
            self.summary()
            return 3
        if self.left is not None:
            self.event("idle_exit", left=sorted(self.left),
                       note="every job still to do is held by another runner or waits for one (--exit-when-idle)")
        self.event("finished", counts=self.counts())
        self.write_launch_status(finished=True)
        self.summary()
        return 1 if any(s in ("failed", "blocked", "killed") for s in self.state.values()) else 0

    def summary(self) -> None:
        say(f"\nlaunch {self.launch_id}: " + ", ".join(f"{k} {v}" for k, v in self.counts().items()))
        for rd, s in self.state.items():
            if s in ("failed", "killed"):
                st = self.read_status(rd)
                log = self.logs / rd / f"attempt{st.get('attempt')}.log"
                extra = f", {self.reason[rd]}" if rd in self.reason else ""
                say(f"  {s:8s} {rd}  (exit {st.get('exit_code')}, log {log}{extra})")
            elif s == "blocked":
                say(f"  blocked  {rd}  ({self.reason.get(rd)})")
            elif s in ("pending", "locked") and self.code_changed is not None:
                say(f"  {s:8s} {rd}  (not started: the code changed during the launch)")
            elif self.left is not None and rd in self.left:
                say(f"  left     {rd}  ({self.left[rd]})")
        if self.left is not None:
            say(f"{len(self.left)} jobs left to the runners holding them or their deps (--exit-when-idle)")
        if self.code_changed is not None:
            say(f"the code changed during the launch ({self.code['code_commit'][:20]} -> {self.code_changed}): "
                f"commit or revert, then rerun the same command")
        say(f"logs: {self.ldir}")

    def dry_run(self) -> int:
        """Print the start order with one slot (higher priority first, deps first), the done and the blocked jobs."""
        self.evaluate()
        sim = dict(self.state)
        order = []
        while True:
            ready = [rd for rd, s in sim.items() if s == "pending"
                     and all(sim.get(d, "done") in ("done", "succeeded") for d in self.jobs[rd]["deps"])]
            if not ready:
                break
            rd = min(ready, key=lambda r: (-self.jobs[r]["priority"], self.order[r]))
            sim[rd] = "succeeded"
            order.append(rd)
        say(f"dry run: {len(self.jobs)} jobs from {', '.join(self.args.plan)}; code commit "
            f"{self.code['code_commit'][:20]}; GPUs {self.gpus or '-'} ({self.gpu_source})")
        if self.env_keys["gpu"] is None:
            say("  (no GPU here: the env key of gpu runs is not checked)")
        if order:
            self.check_package(strict=False)
            datasets = list(dict.fromkeys(self.jobs[rd].get("dataset") for rd in order if self.jobs[rd].get("dataset")))
            if datasets and not self.args.no_prepare:
                say(f"  prepare datasets first: {', '.join(datasets)}")
        memo = {}
        for i, rd in enumerate(order, 1):
            j = self.jobs[rd]
            ls, holder, _ = lock_state(self.logs / rd / ".lock")
            h = holder or {}
            lock = f"  [{'locked' if ls == 'held' else ls} by {h.get('host')}:{h.get('pid')}]" if ls in (
                "held", "orphan") else ""
            say(f"  run     {i:4d}  {rd}  [{j['kind']}, priority {j['priority']}; {self.not_done(rd, memo)}]{lock}")
        for rd, s in self.state.items():
            if s == "done":
                st = self.read_status(rd)
                say(f"  done          {rd}  (attempt {st.get('attempt')}, {st.get('end')})")
        for rd, s in self.state.items():
            if s == "blocked":
                say(f"  blocked       {rd}  ({self.reason.get(rd)})")
        n_done = sum(s == "done" for s in self.state.values())
        say(f"would run {len(order)}, skip {n_done} done, block {len(self.jobs) - len(order) - n_done}")
        return 0

    def status_report(self) -> int:
        """Per job: done | stale (succeeded, but would rerun) | running (live lock) | orphan (its runner is dead,
        the run still alive) | lost (status running, no live lock) | failed | killed | pending (never ran) | blocked
        (a dep failed/killed/lost/blocked or outside and not done). The env key of gpu runs is not checked here."""
        memo, st_of, holders = {}, {}, {}
        for rd in self.jobs:
            st = self.read_status(rd)
            ls, holder, lst = lock_state(self.logs / rd / ".lock")
            why = self.not_done(rd, memo)
            if ls in ("held", "orphan"):
                s = "running" if ls == "held" else "orphan"
                holders[rd] = (holder or {}, (time.time() - lst.st_mtime) / 60 if lst else float("nan"))
            elif st.get("state") == "running":
                s = "lost"
            elif why is None:
                s = "done"
            elif st.get("state") == "succeeded":
                s, self.reason[rd] = "stale", why
            elif st.get("state") in ("failed", "killed", "lost"):
                s = st["state"]
            else:
                s = "pending"
            st_of[rd] = s
        changed = True
        while changed:
            changed = False
            for rd, j in self.jobs.items():
                if st_of[rd] not in ("pending", "stale"):
                    continue
                for d in j["deps"]:
                    bad = (st_of[d] in ("failed", "killed", "lost", "blocked") if d in self.jobs
                           else self.not_done(d, memo) is not None)
                    if bad:
                        st_of[rd] = "blocked"
                        self.reason[rd] = f"dep {d} {st_of.get(d, 'outside the launch, not done')}"
                        changed = True
                        break
        counts = dict(sorted(Counter(st_of.values()).items()))
        say(f"{len(self.jobs)} jobs from {', '.join(self.args.plan)}; code commit {self.code['code_commit'][:20]}")
        say("counts: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
        for s in ("running", "orphan", "lost", "failed", "killed", "blocked", "stale"):
            rds = [rd for rd in self.jobs if st_of[rd] == s]
            if not rds:
                continue
            say(f"\n{s}:" + ("  (runner dead, run alive: the next `run` on that host kills and reruns it)"
                             if s == "orphan" else ""))
            for rd in rds:
                st = self.read_status(rd)
                if s in ("running", "orphan"):
                    h, refreshed = holders[rd]
                    age = (time.time() - h["start_unix"]) / 60 if h.get("start_unix") else float("nan")
                    say(f"  {rd}  (host {h.get('host')}, pid {h.get('pid')}, run pid {h.get('child_pid')}, "
                        f"SLURM job {h.get('slurm_job_id')}, launch {h.get('launch_id')}, {age:.0f} min, lock "
                        f"refreshed {refreshed:.0f} min ago)")
                elif s in ("failed", "killed", "lost"):
                    say(f"  {rd}  (attempt {st.get('attempt')}, exit {st.get('exit_code')}, host {st.get('host')}, "
                        f"log {self.logs / rd}/attempt{st.get('attempt')}.log)")
                else:
                    say(f"  {rd}  ({self.reason.get(rd)})")
        return 0

    def prepare_only(self) -> int:
        """`prepare`: load every dataset of the plan(s) (e.g. on a login node with internet)."""
        self.check_package()
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            if signal.getsignal(s) != signal.SIG_IGN:
                signal.signal(s, self.on_signal)
        ok = True
        for ds in dict.fromkeys(j.get("dataset") for j in self.jobs.values() if j.get("dataset")):
            r = self.prepare(ds)
            if r is None:
                return 128 + self.stop_sig
            ok &= r
        return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or --dry-run) the plan(s)")
    s = sub.add_parser("status", help="state of every job of the plan(s), from logs/")
    p = sub.add_parser("prepare", help="download / preprocess the datasets of the plan(s)")
    for x in (r, s, p):
        x.add_argument("--plan", action="append", required=True, help="plan json; repeat to merge several")
        x.add_argument("--only", nargs="+", action="extend", metavar="GLOB", help="launch only matching run dirs")
        x.add_argument("--repo", default=str(REPO_DEFAULT), help="repo root: cwd of every run (default: this repo)")
        x.add_argument("--logs-root", default="logs", help="logs dir, relative to --repo unless absolute")
    for x in (r, p):
        x.add_argument("--prepare-code", default=PREPARE_CODE, help=argparse.SUPPRESS)
        x.add_argument("--poll-interval", type=float, default=1.0, help=argparse.SUPPRESS)
        x.add_argument("--lock-recheck", type=float, default=60.0,
                       help="seconds between checks of a locked job / busy GPU / dataset being prepared (default 60)")
        x.add_argument("--kill-grace", type=float, default=20.0, help="seconds from SIGTERM to SIGKILL on shutdown")
    r.add_argument("--gpus", default=None, help="comma list of device ids / UUIDs (default: CUDA_VISIBLE_DEVICES, "
                                                "else nvidia-smi -L)")
    r.add_argument("--cpu-slots", type=int, default=2, help="cpu jobs at a time (default 2)")
    r.add_argument("--slots-per-gpu", type=int, default=1,
                   help="runs at a time per GPU (default 1). >1 shares a GPU between runs (memory permitting): each "
                        "slot is an entry <device>#<i> with its own lock; runs get CUDA_VISIBLE_DEVICES=<device>")
    r.add_argument("--launch-id", default=None)
    r.add_argument("--force", nargs="+", action="extend", metavar="GLOB", help="rerun matching jobs even if done")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--allow-dirty", action="store_true", help="run with uncommitted changes under CODE_PATHS")
    r.add_argument("--retries", type=int, default=0, help="reruns of a failed job in this launch (default 0)")
    r.add_argument("--omp-threads", type=int, default=None, help="OMP_NUM_THREADS for every run")
    r.add_argument("--no-prepare", action="store_true", help="do not load the datasets before the runs")
    r.add_argument("--sample-interval", type=float, default=15.0, help="seconds between nvidia-smi samples")
    r.add_argument("--exit-when-idle", action=argparse.BooleanOptionalAction, default=False,
                   help="exit instead of waiting when, for --lock-recheck s, every job still to do is held by another "
                        "runner or waits for one (many runners on the same plans)")
    p.add_argument("--launch-id", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "status":
        return Runner(args, "status").status_report()
    if args.cmd == "prepare":
        args.cpu_slots, args.force = 0, None
        return Runner(args, "prepare").prepare_only()
    if args.dry_run:
        return Runner(args, "dry").dry_run()
    return Runner(args, "run").run()


if __name__ == "__main__":
    sys.exit(main())
