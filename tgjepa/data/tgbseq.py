"""TGB-Seq link-prediction datasets (Yi et al., "TGB-Seq Benchmark", ICLR 2025) -> TGData. Currently GoogleLocal.

Official files, from the HuggingFace dataset repo TGB-Seq/<name> at a pinned revision, sha256-checked:
  <name>.csv          columns src,dst,time,split (int64), rows sorted by time; split 0/1/2 = train/val/test.
                      This column IS the official split (tgb_seq/LinkPred/dataloader.py builds its masks from it).
  <name>_test_ns.npy  (n_test, 100) int64 official test negatives; row k belongs to the k-th split==2 row.

Node ids are kept exactly as published: one shared id space, destinations (places) 1..n_items, sources (users)
n_items+1..max, id 0 unused. So the negatives index the same ids and no remapping can misalign them.

Validation negatives are not published. They are regenerated with TGB-Seq's own recipe: NegativeSampler
(tgb_seq/LinkPred/negsampler.py: np.random.seed(0), randint(dst.min(), dst.max()) -- high exclusive, so the
largest dst id is never drawn -- 100 per event, whole-row resampling on collision with the positive), called
first for the val events and then for the test events (tgb_seq/datasets/preprocess.py _generate_negatives).
The loader verifies that the second draw reproduces the published test file exactly, so the val negatives
are the ones the benchmark's own generator produced before the test draw. As in TGB-Seq, a row can contain
the same negative twice (sampling with replacement); every column counts in the rank, as in their evaluator.

No node or edge features are loaded (the TGB-Seq leaderboard numbers are without features).
"""
from __future__ import annotations

import hashlib
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

TGBSEQ = {
    "GoogleLocal": {
        "revision": "c818133589f185c48c7e0e602f92d32dffe302cb",
        "sha256": {
            "GoogleLocal.csv": "594ea9450290693d09329dc341c6bbc78f7c51475019f51c754a6d45a6eb1402",
            "GoogleLocal_test_ns.npy": "4d492e0821074adbc6ea17d243f75c8f935c482fe61e5ebb0fdbf66a37ed08b7",
        },
        "num_neg": 100,
        "neg_seed": 0,
    },
}
HF_URL = "https://huggingface.co/datasets/TGB-Seq/{name}/resolve/{revision}/{file}"


def sha256_of(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _fetch(name: str, file: str, dest_dir: Path) -> Path:
    """Download one official file (if absent) and check its sha256; a mismatch is an error, never a re-download."""
    info = TGBSEQ[name]
    path = dest_dir / file
    if not path.exists():
        dest_dir.mkdir(parents=True, exist_ok=True)
        url = HF_URL.format(name=name, revision=info["revision"], file=file)
        print(f"[data] downloading {url}", flush=True)
        tmp = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    got = sha256_of(path)
    if got != info["sha256"][file]:
        raise RuntimeError(f"{path}: sha256 {got} != official {info['sha256'][file]}")
    return path


def tgbseq_sample_negatives(rs: np.random.RandomState, dst: np.ndarray, first_dst_id: int, last_dst_id: int,
                            num_neg: int = 100) -> np.ndarray:
    """NegativeSampler.sample_neg(collision_check=True) of TGB-Seq, line for line, on an explicit RandomState
    (same MT19937 stream as their np.random.seed + np.random.randint)."""
    neg = rs.randint(low=first_dst_id, high=last_dst_id, size=(len(dst), num_neg)).astype(np.int64)
    pos = np.tile(dst, (num_neg, 1)).T
    mask = pos == neg
    while np.any(mask):
        rows = np.where(mask)[0]
        neg[rows] = rs.randint(low=first_dst_id, high=last_dst_id, size=(len(rows), num_neg))
        mask = pos == neg
    return neg


def tgbseq_val_test_negatives(dst: np.ndarray, split: np.ndarray, num_neg: int = 100, seed: int = 0):
    """TGB-Seq's generation order: seed once, draw val (split==1) negatives, then test (split==2) negatives,
    with first/last dst id = min/max over all events. Returns (val_neg, test_neg)."""
    rs = np.random.RandomState(seed)
    lo, hi = int(dst.min()), int(dst.max())
    val = tgbseq_sample_negatives(rs, dst[split == 1], lo, hi, num_neg)
    test = tgbseq_sample_negatives(rs, dst[split == 2], lo, hi, num_neg)
    return val, test


def load_tgbseq(name: str, root: str | Path = "data", load_negatives: bool = True):
    from .datasets import TGData

    if name not in TGBSEQ:
        raise KeyError(f"unknown TGB-Seq dataset {name!r}")
    info = TGBSEQ[name]
    t0 = time.time()
    d = Path(root) / name
    csv = _fetch(name, f"{name}.csv", d)
    import pandas as pd

    df = pd.read_csv(csv, dtype={"src": np.int64, "dst": np.int64, "time": np.int64, "split": np.int64})
    assert list(df.columns) == ["src", "dst", "time", "split"], list(df.columns)
    src, dst, t, split = (df[c].to_numpy() for c in ["src", "dst", "time", "split"])
    assert np.all(t[1:] >= t[:-1]), "events must be sorted by time"
    assert np.all(split[1:] >= split[:-1]) and set(np.unique(split)) <= {0, 1, 2}, "split must be 0..0 1..1 2..2"
    train_mask, val_mask, test_mask = split == 0, split == 1, split == 2
    if val_mask.any() and train_mask.any():
        assert t[val_mask].min() >= t[train_mask].max(), "val events must not precede train events"
    num_nodes = int(max(src.max(), dst.max())) + 1
    data = TGData(
        name=name,
        src=torch.from_numpy(src),
        dst=torch.from_numpy(dst),
        t=torch.from_numpy(t),
        edge_feat=None,
        train_mask=torch.from_numpy(train_mask),
        val_mask=torch.from_numpy(val_mask),
        test_mask=torch.from_numpy(test_mask),
        num_nodes=num_nodes,
        dst_min=int(dst.min()),
        dst_max=int(dst.max()),
    )
    if load_negatives:
        test_ns = np.load(_fetch(name, f"{name}_test_ns.npy", d))
        assert test_ns.shape == (int(test_mask.sum()), info["num_neg"]), (test_ns.shape, int(test_mask.sum()))
        val_ns, test_regen = tgbseq_val_test_negatives(dst, split, info["num_neg"], info["neg_seed"])
        if not np.array_equal(test_regen, test_ns):
            raise RuntimeError(f"{name}: TGB-Seq's negative recipe does not reproduce the published test negatives; "
                               "refusing to use regenerated validation negatives")
        for s, neg in [("val", val_ns), ("test", test_ns)]:
            nt = torch.from_numpy(neg.astype(np.int64))
            data.set_negatives(s, nt, torch.ones_like(nt, dtype=torch.bool))
    print(
        f"[data] {name}: {num_nodes} node ids, {data.num_events} events (train {int(train_mask.sum())} / val "
        f"{int(val_mask.sum())} / test {int(test_mask.sum())}), edge_dim=0, dst range [{data.dst_min}, {data.dst_max}]"
        f"{', negatives val (regenerated, verified) + test (official)' if load_negatives else ''} [{time.time() - t0:.1f}s]",
        flush=True,
    )
    return data
