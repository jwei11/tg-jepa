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


def save_json(obj, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
