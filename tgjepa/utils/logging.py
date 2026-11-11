import json
from pathlib import Path

import numpy as np


def make_run_dir(root: str | Path, dataset: str, setup_name: str, seed: int) -> Path:
    """runs/<dataset>/<setup_name>/seed<k>/"""
    d = Path(root) / dataset / setup_name / f"seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def clear_run_outputs(run_dir: str | Path, patterns) -> list[Path]:
    """Delete result files of an earlier run in run_dir (glob patterns), so stale outputs never sit
    next to a new config. Returns the removed paths."""
    removed = []
    for pat in patterns:
        for f in sorted(Path(run_dir).glob(pat)):
            if f.is_file():
                f.unlink()
                removed.append(f)
    if removed:
        print(f"[run-dir] removed stale outputs from {run_dir}: {', '.join(f.name for f in removed)}", flush=True)
    return removed


def torch_save_atomic(obj, path: str | Path) -> None:
    """torch.save to a temp file in the same directory, then os.replace: never a half-written file."""
    import os

    import torch

    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_json(obj, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
