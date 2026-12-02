"""Per-epoch training state, so a run killed mid-way (e.g. Slurm preemption on the `owners`
partition) resumes after its last finished epoch instead of restarting. This departs from
HANDOFF.md section 5 ("no resume") at the user's request.

scripts/run_plan.py sets TGJEPA_RESUME=1 only for a resumable job whose previous attempt was
killed or lost at the same code commit, environment and argv. The trainers then load
<run_dir>/train_state.pt if it belongs to this run (config, data, init checkpoint, torch version)
and continue after its epoch; otherwise they start fresh, exactly as without the variable. The
state holds everything the epoch loop reads: weights, optimizer, AMP scaler, LR schedule, every
random-number generator (the global ones too, for dropout), the early-stopping bookkeeping and
the log, so a resumed run takes the same steps as an uninterrupted one (bit-identical on CPU).
It is written atomically after every epoch and deleted when the run succeeds.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch

from ..utils import torch_save_atomic

STATE_FILE = "train_state.pt"
STATE_OUTPUTS = [STATE_FILE, STATE_FILE + ".tmp"]
FORMAT = 1
RESUME_ENV = "TGJEPA_RESUME"


def resume_requested() -> bool:
    """True when the runner asked this process to resume (TGJEPA_RESUME=1)."""
    return os.environ.get(RESUME_ENV) == "1"


def file_identity(path) -> list | None:
    """[size, mtime_ns] of a file the run depends on (the init checkpoint); None if absent."""
    if not path or not Path(path).exists():
        return None
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]


def rng_states(**gens: torch.Generator) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "gens": {k: g.get_state() for k, g in gens.items()},
    }


def set_rng_states(st: dict, **gens: torch.Generator) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if torch.cuda.is_available() and st["cuda"]:
        torch.cuda.set_rng_state_all(st["cuda"])
    for k, g in gens.items():
        g.set_state(st["gens"][k])


def save_state(run_dir, kind: str, cfg: dict, identity: dict, epoch: int, **state) -> None:
    torch_save_atomic(
        {"format": FORMAT, "kind": kind, "torch": torch.__version__, "config": cfg, "identity": identity, "epoch": epoch, **state},
        Path(run_dir) / STATE_FILE,
    )


def load_state(run_dir, kind: str, cfg: dict, identity: dict) -> dict | None:
    """The saved state if it belongs to this run, else None (the reason is printed)."""
    path = Path(run_dir) / STATE_FILE
    if not path.exists():
        print(f"[resume] no {STATE_FILE} in {run_dir}; starting fresh", flush=True)
        return None
    try:
        st = torch.load(path, map_location="cpu", weights_only=False)  # our own file; holds numpy/python RNG states
    except Exception as e:  # truncated or unreadable
        print(f"[resume] cannot read {path} ({type(e).__name__}: {e}); starting fresh", flush=True)
        return None
    checks = [
        ("format", st.get("format") == FORMAT),
        ("kind", st.get("kind") == kind),
        ("torch version", st.get("torch") == torch.__version__),
        ("config", st.get("config") == cfg),
        ("data / init checkpoint", st.get("identity") == identity),
    ]
    why = [name for name, ok in checks if not ok]
    if why:
        print(f"[resume] {path} does not match this run ({', '.join(why)} differ); starting fresh", flush=True)
        return None
    print(f"[resume] continuing {kind} after epoch {st['epoch']}", flush=True)
    return st


def drop_state(run_dir) -> None:
    for name in STATE_OUTPUTS:
        (Path(run_dir) / name).unlink(missing_ok=True)
