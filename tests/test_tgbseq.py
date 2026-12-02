"""TGB-Seq loader (GoogleLocal format) on a synthetic stand-in for the official files."""
import hashlib

import numpy as np
import pytest
import torch

from tgjepa.data import tgbseq
from tgjepa.data.datasets import load_dataset


def reference_sample_neg(dst, first, last, k):
    """TGB-Seq's NegativeSampler.sample_neg(collision_check=True), verbatim, on the global np.random state."""
    neg_dst_ids = np.random.randint(low=first, high=last, size=(len(dst), k)).astype(np.int64)
    pos_dst_ids = np.tile(dst, (k, 1)).T
    mask = pos_dst_ids == neg_dst_ids
    while np.any(mask):
        mask_rows = np.where(mask)[0]
        neg_dst_ids[mask_rows] = np.random.randint(low=first, high=last, size=(len(mask_rows), k))
        mask = pos_dst_ids == neg_dst_ids
    return neg_dst_ids


def make_fake(tmp_path, name="FakeSeq", n_items=6, n_users=9, n=300, k=7, seed=3):
    """Files in the official layout, with test negatives made by the official recipe (val first, then test)."""
    g = np.random.default_rng(seed)
    dst = g.integers(1, n_items + 1, n)  # few items: collisions with the positive are frequent
    src = g.integers(n_items + 1, n_items + n_users + 1, n)
    t = np.sort(g.integers(10**9, 10**9 + 5000, n))
    split = np.zeros(n, dtype=np.int64)
    split[int(0.8 * n):] = 1
    split[int(0.9 * n):] = 2
    t[int(0.8 * n):] += 10_000  # val/test strictly after train
    t[int(0.9 * n):] += 10_000
    d = tmp_path / name
    d.mkdir()
    with open(d / f"{name}.csv", "w") as f:
        f.write("src,dst,time,split\n")
        for row in zip(src, dst, t, split):
            f.write(",".join(map(str, row)) + "\n")
    np.random.seed(0)
    lo, hi = int(dst.min()), int(dst.max())
    _val = reference_sample_neg(dst[split == 1], lo, hi, k)
    test = reference_sample_neg(dst[split == 2], lo, hi, k)
    np.save(d / f"{name}_test_ns.npy", test)
    sha = {f: hashlib.sha256((d / f).read_bytes()).hexdigest() for f in [f"{name}.csv", f"{name}_test_ns.npy"]}
    return {"src": src, "dst": dst, "t": t, "split": split, "val_ref": _val, "test": test, "sha": sha, "k": k}


@pytest.fixture
def fake(tmp_path, monkeypatch):
    f = make_fake(tmp_path)
    monkeypatch.setitem(tgbseq.TGBSEQ, "FakeSeq", {"revision": "x", "sha256": f["sha"], "num_neg": f["k"], "neg_seed": 0})
    monkeypatch.setattr(tgbseq.urllib.request, "urlretrieve", lambda *a, **k: pytest.fail("must not download"))
    return tmp_path, f


def test_sampler_matches_reference_with_collisions():
    dst = np.array([1, 2, 3, 3, 2, 1, 4] * 20)
    np.random.seed(5)
    ref = reference_sample_neg(dst, 1, 4, 6)  # high exclusive: only ids 1..3, collisions everywhere
    ours = tgbseq.tgbseq_sample_negatives(np.random.RandomState(5), dst, 1, 4, 6)
    assert np.array_equal(ref, ours)
    assert not (ours == dst[:, None]).any() and ours.max() <= 3


def test_load_split_negatives_alignment(fake):
    root, f = fake
    data = load_dataset("FakeSeq", root=root)
    assert torch.equal(data.src, torch.from_numpy(f["src"])) and torch.equal(data.dst, torch.from_numpy(f["dst"]))
    for s, code in [("train", 0), ("val", 1), ("test", 2)]:
        assert torch.equal(data.split_indices(s), torch.from_numpy(np.where(f["split"] == code)[0]))
    neg, mask = data.negatives("test")
    assert torch.equal(neg, torch.from_numpy(f["test"])) and bool(mask.all())  # official file, row-aligned
    vneg, vmask = data.negatives("val")
    assert torch.equal(vneg, torch.from_numpy(f["val_ref"])) and bool(vmask.all())  # regenerated = first draw
    assert vneg.shape == (int((f["split"] == 1).sum()), f["k"])
    assert data.num_nodes == int(max(f["src"].max(), f["dst"].max())) + 1 and data.edge_feat is None
    assert data.dst_min == int(f["dst"].min()) and data.dst_max == int(f["dst"].max())
    # negatives are destination ids, never the positive
    pos = data.dst[data.split_indices("test")].unsqueeze(1)
    assert not bool((neg == pos).any()) and int(neg.min()) >= data.dst_min


def test_no_negatives_mode(fake):
    root, _ = fake
    data = load_dataset("FakeSeq", root=root, load_negatives=False)
    with pytest.raises(RuntimeError):
        data.negatives("val")


def test_rejects_wrong_files(fake):
    root, f = fake
    test_file = root / "FakeSeq" / "FakeSeq_test_ns.npy"
    bad = f["test"].copy()
    bad[0, 0] += 1  # a real change (ids are tiny, so copying a neighbour could leave the file identical)
    np.save(test_file, bad)
    with pytest.raises(RuntimeError, match="sha256"):  # checksum catches a modified file
        load_dataset("FakeSeq", root=root)
    tgbseq.TGBSEQ["FakeSeq"]["sha256"]["FakeSeq_test_ns.npy"] = hashlib.sha256(test_file.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="does not reproduce"):  # recipe check catches misaligned negatives
        load_dataset("FakeSeq", root=root)


def test_groups_and_eval_shape(fake):
    """The loaded data drives the shared pipeline: history index, groups, evaluate with 1+k candidates."""
    from tgjepa.data.groups import compute_groups
    from tgjepa.data.history import HistoryIndex
    from tgjepa.eval.evaluate import evaluate

    root, f = fake
    data = load_dataset("FakeSeq", root=root)
    h = HistoryIndex(data.src, data.dst, data.t, data.num_nodes, data.edge_feat)
    groups = compute_groups(data.src, data.dst, data.t, data.num_nodes, h, 5)
    r = evaluate(lambda s, c, t: torch.zeros(c.shape), data, "test", groups, batch_events=7, device="cpu")
    m = r["metrics"]
    assert m["n"] == int((f["split"] == 2).sum()) and m["n_repeated"] + m["n_new"] == m["n"]
    assert np.allclose(r["rr"], 1.0 / (1 + 0.5 * f["k"]))  # all ties: TGB-Seq rank = 1 + k/2
