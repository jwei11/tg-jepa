"""Dataset loading: TGB link-property-prediction datasets -> TGData.

Loads through TGB's PyG loader (PyGLinkPropPredDataset -> torch_geometric TemporalData).
The official negatives (one-vs-many, a variable number per event on some datasets)
are materialised once per split into a padded (n_split, K) tensor + validity mask.
"""
from __future__ import annotations

import builtins
import contextlib
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


@contextlib.contextmanager
def _auto_yes():
    """py-tgb asks 'download? y/N' on stdin; this shell is non-interactive."""
    orig = builtins.input
    builtins.input = lambda *a, **k: "y"
    try:
        yield
    finally:
        builtins.input = orig


@dataclass
class TGData:
    name: str
    src: torch.Tensor  # (E,) int64, events sorted by time
    dst: torch.Tensor
    t: torch.Tensor
    edge_feat: torch.Tensor | None  # (E, d_e) float or None
    train_mask: torch.Tensor  # (E,) bool
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    num_nodes: int
    dst_min: int
    dst_max: int
    neg_sampler: object = None  # TGB NegativeEdgeSampler (or None for synthetic data)
    _neg_cache: dict = field(default_factory=dict, repr=False)

    @property
    def num_events(self) -> int:
        return int(self.src.numel())

    def split_indices(self, split: str) -> torch.Tensor:
        mask = {"train": self.train_mask, "val": self.val_mask, "test": self.test_mask}[split]
        return torch.nonzero(mask, as_tuple=False).view(-1)

    def set_negatives(self, split: str, neg: torch.Tensor, mask: torch.Tensor) -> None:
        """For synthetic data / tests: provide (n_split, K) negatives directly."""
        self._neg_cache[split] = (neg.long(), mask.bool())

    def negatives(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Official negatives for every event of `split`: padded (n_split, K) + mask."""
        if split in self._neg_cache:
            return self._neg_cache[split]
        if self.neg_sampler is None:
            raise RuntimeError(f"no negatives for split {split!r}")
        idx = self.split_indices(split)
        neg = query_negatives(self.neg_sampler, self.src[idx], self.dst[idx], self.t[idx], split)
        self._neg_cache[split] = neg
        return neg


def edge_features_for(cfg: dict, data: "TGData"):
    """Edge features the encoder should see: data.edge_feat, or None when the config sets use_edge_feat: false
    (e.g. tgbl-uci, whose py-tgb `msg` is the event index 1..E, an id rather than a feature)."""
    return data.edge_feat if cfg.get("use_edge_feat", True) else None


def query_negatives(sampler, src, dst, t, split: str, batch: int = 2000):
    """Thin wrapper over TGB's NegativeEdgeSampler.query_batch -> padded tensor + mask."""
    lists = []
    for s in range(0, src.numel(), batch):
        out = sampler.query_batch(src[s : s + batch], dst[s : s + batch], t[s : s + batch], split_mode=split)
        lists.extend(out)
    K = max(len(x) for x in lists)
    neg = torch.zeros(len(lists), K, dtype=torch.long)
    mask = torch.zeros(len(lists), K, dtype=torch.bool)
    for i, x in enumerate(lists):
        n = len(x)
        if n:
            neg[i, :n] = torch.as_tensor(np.asarray(x), dtype=torch.long)
            mask[i, :n] = True
    return neg, mask


# Our dataset names -> py-tgb names. py-tgb 2.x serves wiki v2 under "tgbl-wiki"
# (DATA_VERSION_DICT["tgbl-wiki"] == 2) and review v2 under "tgbl-review".
TGB_NAME = {"tgbl-wiki-v2": "tgbl-wiki", "tgbl-review-v2": "tgbl-review"}


def _tgb_root(root: str | Path) -> str:
    """py-tgb does `root = PROJ_DIR + root` (PROJ_DIR = site-packages/tgb/), so pass
    our data dir as a path relative to PROJ_DIR to keep downloads in the repo."""
    from tgb.utils.info import PROJ_DIR

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    try:
        return os.path.relpath(root, PROJ_DIR).replace("\\", "/")
    except ValueError:  # different drive on Windows: fall back to py-tgb default
        return "datasets"


def load_dataset(name: str, root: str | Path = "data", load_negatives: bool = True) -> TGData:
    from .tgbseq import TGBSEQ, load_tgbseq

    if name in TGBSEQ:  # TGB-Seq (e.g. GoogleLocal): own files, official split + test negatives
        return load_tgbseq(name, root, load_negatives)
    tgb_name = TGB_NAME.get(name, name)
    root = _tgb_root(root)
    t0 = time.time()
    try:
        from tgb.linkproppred.dataset_pyg import PyGLinkPropPredDataset

        with _auto_yes():
            ds = PyGLinkPropPredDataset(name=tgb_name, root=root)
        td = ds.get_TemporalData()
        src, dst, t = td.src.long(), td.dst.long(), td.t.long()
        msg = getattr(td, "msg", None)
        train_mask = torch.as_tensor(ds.train_mask).bool()
        val_mask = torch.as_tensor(ds.val_mask).bool()
        test_mask = torch.as_tensor(ds.test_mask).bool()
    except ImportError:  # fallback: numpy loader
        from tgb.linkproppred.dataset import LinkPropPredDataset

        with _auto_yes():
            ds = LinkPropPredDataset(name=tgb_name, root=root, preprocess=True)
        fd = ds.full_data
        src = torch.from_numpy(fd["sources"]).long()
        dst = torch.from_numpy(fd["destinations"]).long()
        t = torch.from_numpy(fd["timestamps"]).long()
        msg = torch.from_numpy(fd["edge_feat"]).float() if fd.get("edge_feat") is not None else None
        train_mask = torch.from_numpy(ds.train_mask).bool()
        val_mask = torch.from_numpy(ds.val_mask).bool()
        test_mask = torch.from_numpy(ds.test_mask).bool()

    assert bool((t[1:] >= t[:-1]).all()), "events must be sorted by time"
    edge_feat = None
    if msg is not None:
        msg = msg.float()
        if msg.dim() == 1:
            msg = msg.unsqueeze(1)
        if msg.shape[1] > 0:
            edge_feat = msg
    num_nodes = int(max(src.max(), dst.max())) + 1
    neg_sampler = None
    if load_negatives:
        neg_sampler = ds.negative_sampler
        with _auto_yes():
            ds.load_val_ns()
            ds.load_test_ns()
    data = TGData(
        name=name,
        src=src,
        dst=dst,
        t=t,
        edge_feat=edge_feat,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=num_nodes,
        dst_min=int(dst.min()),
        dst_max=int(dst.max()),
        neg_sampler=neg_sampler,
    )
    print(
        f"[data] {name}: {num_nodes} nodes, {data.num_events} events "
        f"(train {int(train_mask.sum())} / val {int(val_mask.sum())} / test {int(test_mask.sum())}), "
        f"edge_dim={0 if edge_feat is None else edge_feat.shape[1]}, dst range [{data.dst_min}, {data.dst_max}] "
        f"[{time.time() - t0:.1f}s]",
        flush=True,
    )
    return data


def synthetic_data(
    num_nodes: int = 50,
    num_events: int = 600,
    num_neg: int = 10,
    edge_dim: int = 4,
    t_max: int = 200,
    seed: int = 0,
    bipartite: bool = False,
) -> TGData:
    """Small random stream with duplicate timestamps and repeated pairs, for tests."""
    g = torch.Generator().manual_seed(seed)
    if bipartite:
        nu = num_nodes // 2
        src = torch.randint(0, nu, (num_events,), generator=g)
        dst = torch.randint(nu, num_nodes, (num_events,), generator=g)
    else:
        src = torch.randint(0, num_nodes, (num_events,), generator=g)
        dst = torch.randint(0, num_nodes, (num_events,), generator=g)
    # inject repeats
    rep = torch.rand(num_events, generator=g) < 0.3
    j = torch.randint(0, num_events, (num_events,), generator=g)
    src = torch.where(rep, src[j], src)
    dst = torch.where(rep, dst[j], dst)
    t = torch.sort(torch.randint(0, t_max, (num_events,), generator=g)).values
    E = num_events
    n_tr, n_va = int(0.7 * E), int(0.15 * E)
    train_mask = torch.zeros(E, dtype=torch.bool)
    val_mask = torch.zeros(E, dtype=torch.bool)
    test_mask = torch.zeros(E, dtype=torch.bool)
    train_mask[:n_tr] = True
    val_mask[n_tr : n_tr + n_va] = True
    test_mask[n_tr + n_va :] = True
    data = TGData(
        name="synthetic",
        src=src,
        dst=dst,
        t=t,
        edge_feat=torch.randn(E, edge_dim, generator=g) if edge_dim > 0 else None,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=num_nodes,
        dst_min=int(dst.min()),
        dst_max=int(dst.max()),
    )
    for split in ["val", "test"]:
        idx = data.split_indices(split)
        n = idx.numel()
        neg = torch.randint(data.dst_min, data.dst_max + 1, (n, num_neg), generator=g)
        # variable number of negatives per event
        k = torch.randint(num_neg // 2, num_neg + 1, (n,), generator=g)
        mask = torch.arange(num_neg).unsqueeze(0) < k.unsqueeze(1)
        data.set_negatives(split, torch.where(mask, neg, 0), mask)
    return data
