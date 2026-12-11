"""Claim 2 (target uncertainty): B - A per-query reciprocal rank vs the entropy of u's partner distribution.

Implements submission/claim2_entropy/PREREG.md. CPU only. Run from the repo root (it imports scripts/stats.py):

  PYTHONPATH=. python submission/claim2_entropy/analyze_entropy.py \
      --runs-root colab_results/runs_colab --data-root <dir with TGB zips or csvs> \
      --datasets tgbl-wiki-v2 tgbl-uci --seeds 5 6 7 8 9 --out submission/claim2_entropy/results

Event stream: by default read straight from TGB's edge-list csv (inside <data-root>/<dataset>.zip or extracted),
replicating py-tgb 2.x exactly (load_edgelist_wiki: dst += src.max() + 1; split by np.quantile(t, [0.70, 0.85]));
`--download` fetches the zip from TGB's server when missing; `--loader tgjepa` uses the repo's load_dataset
(needs py-tgb installed). Whatever the loader, the stream is checked against the run files before use.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import stats as S  # noqa: E402  (scripts/stats.py: run loading/checks, block bootstrap, t-interval)

TGB_URL = "https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/{}.zip"
REGISTERED = ["tgbl-wiki-v2", "tgbl-uci"]
CSV_NAME = {"tgbl-wiki-v2": "tgbl-wiki_edgelist_v2.csv", "tgbl-uci": "tgbl-uci_edgelist.csv"}
X_SETUP, Y_SETUP = "B_jepa_ft", "A_scratch"  # d = rr_B - rr_A


# ------------------------------------------------------------------ event stream


def load_events_csv(dataset: str, data_root: Path, download: bool = False) -> dict:
    """src, dst, t (int64, stream order) and split masks exactly as py-tgb builds them for these datasets."""
    import pandas as pd

    data_root = Path(data_root)
    name = CSV_NAME[dataset]
    csv = data_root / name
    zpath = data_root / f"{dataset}.zip"
    if not csv.exists() and not zpath.exists():
        if not download:
            raise FileNotFoundError(f"neither {csv} nor {zpath}; pass --download or put the TGB zip there")
        import urllib.request

        data_root.mkdir(parents=True, exist_ok=True)
        print(f"[data] downloading {TGB_URL.format(dataset)}", flush=True)
        urllib.request.urlretrieve(TGB_URL.format(dataset), zpath)
    if csv.exists():
        df = pd.read_csv(csv, skiprows=1, header=None, usecols=[0, 1, 2])
    else:
        with zipfile.ZipFile(zpath) as z, z.open(name) as f:
            df = pd.read_csv(f, skiprows=1, header=None, usecols=[0, 1, 2])
    src = df.iloc[:, 0].values
    dst = df.iloc[:, 1].values + int(src.max()) + 1  # py-tgb load_edgelist_wiki
    t = df.iloc[:, 2].values.astype(int)  # py-tgb full_data["timestamps"].astype(int)
    src, dst, t = src.astype(np.int64), dst.astype(np.int64), t.astype(np.int64)
    val_time, test_time = np.quantile(t, [0.70, 0.85])  # py-tgb generate_splits(val_ratio=0.15, test_ratio=0.15)
    masks = {"train": t <= val_time, "val": (t > val_time) & (t <= test_time), "test": t > test_time}
    return {"src": src, "dst": dst, "t": t, "masks": masks, "loader": f"csv ({name}, py-tgb 2.x preprocessing)"}


def load_events_tgjepa(dataset: str, data_root: Path) -> dict:
    from tgjepa.data.datasets import load_dataset

    d = load_dataset(dataset, data_root, load_negatives=False)
    masks = {s: getattr(d, f"{s}_mask").numpy().astype(bool) for s in ("train", "val", "test")}
    return {"src": d.src.numpy(), "dst": d.dst.numpy(), "t": d.t.numpy(), "masks": masks, "loader": "tgjepa.load_dataset"}


# ------------------------------------------------------------------ covariates


def _entropy_from_counts(counts: np.ndarray) -> float:
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def train_entropy(src: np.ndarray, dst: np.ndarray, train_mask: np.ndarray, num_nodes: int):
    """Per node: H (nats) of its training-split partner distribution (as source) and n = its training events as
    source. NaN H for n = 0."""
    s, d = src[train_mask], dst[train_mask]
    n = np.bincount(s, minlength=num_nodes).astype(np.int64)
    H = np.full(num_nodes, np.nan)
    if s.size:
        pair = s * num_nodes + d
        up, cnt = np.unique(pair, return_counts=True)
        us = up // num_nodes
        # sum c log c per source node
        clogc = np.bincount(us, weights=cnt * np.log(cnt), minlength=num_nodes)
        has = n > 0
        H[has] = np.log(n[has]) - clogc[has] / n[has]
    H[np.abs(H) < 1e-12] = 0.0
    return H, n


def before_entropy(src: np.ndarray, dst: np.ndarray, t: np.ndarray, query_idx: np.ndarray):
    """For each query event index i: H (nats) and n of src[i]'s partner distribution (as source) over ALL events
    with t < t[i] (strictly earlier, any split). NaN H when n = 0. Events must be in time order."""
    assert np.all(t[1:] >= t[:-1]), "events must be sorted by time"
    q_of = {}
    for j, i in enumerate(query_idx.tolist()):
        q_of.setdefault(int(i), []).append(j)
    Hq = np.full(len(query_idx), np.nan)
    nq = np.zeros(len(query_idx), dtype=np.int64)
    n_u: dict[int, int] = {}
    s_u: dict[int, float] = {}  # sum over partners of c log c
    c_uv: dict[tuple, int] = {}
    E = len(t)
    a = 0
    while a < E:
        b = a
        while b < E and t[b] == t[a]:
            b += 1
        for i in range(a, b):  # read state (events with t < t[a]) for queries at this timestamp
            if i in q_of:
                u = int(src[i])
                n = n_u.get(u, 0)
                for j in q_of[i]:
                    nq[j] = n
                    if n:
                        h = math.log(n) - s_u[u] / n
                        Hq[j] = 0.0 if abs(h) < 1e-12 else h
        for i in range(a, b):  # then add this timestamp's events
            u, v = int(src[i]), int(dst[i])
            c = c_uv.get((u, v), 0)
            c_uv[(u, v)] = c + 1
            s_u[u] = s_u.get(u, 0.0) + (c + 1) * math.log(c + 1) - (c * math.log(c) if c else 0.0)
            n_u[u] = n_u.get(u, 0) + 1
        a = b
    return Hq, nq


def num_past_either_role(src, dst, t, idx):
    """HistoryIndex.num_past_events semantics: events of src[i] in either role with time strictly < t[i]."""
    nodes = np.concatenate([src, dst])
    times = np.concatenate([t, t])
    order = np.lexsort((times, nodes))
    key_n, key_t = nodes[order], times[order]
    # position of (node, t_i) with side=left among sorted (node, time) pairs
    comp = key_n.astype(np.float64) * (key_t.max() + 2) + key_t  # monotone composite key (ok for our sizes)
    qn, qt = src[idx], t[idx]
    qkey = qn.astype(np.float64) * (key_t.max() + 2) + qt
    start = np.searchsorted(comp, qn.astype(np.float64) * (key_t.max() + 2) - 1, side="right")
    pos = np.searchsorted(comp, qkey, side="left")
    return pos - start


def pair_repeated(src, dst, t):
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    N = int(max(src.max(), dst.max())) + 1
    pair = lo * N + hi
    _, inv = np.unique(pair, return_inverse=True)
    first = np.full(inv.max() + 1, np.iinfo(np.int64).max)
    np.minimum.at(first, inv, t)
    return t > first[inv]


def check_stream(ev: dict, pair: dict, split: str, low_thr: int) -> list[str]:
    """Raise if the loaded stream does not match the run files; return notes on what was checked."""
    src, dst, t, m = ev["src"], ev["dst"], ev["t"], ev["masks"]
    eidx = pair["event_idx"]
    checked = []
    split_idx = np.nonzero(m[split])[0]
    if not np.array_equal(np.sort(eidx), split_idx):
        raise S.CheckError(f"{split}: run event_idx != the loaded stream's {split} split ({len(eidx)} vs {len(split_idx)})")
    checked.append("event_idx == split indices")
    if m["train"].any() and (m[split].any()):
        if not t[m["train"]].max() < t[m[split]].min():
            raise S.CheckError("a training event is not strictly earlier than every query (leakage)")
        checked.append("max train t < min query t")
    if pair["t"] is not None:
        if not np.array_equal(t[eidx], pair["t"]):
            raise S.CheckError(f"{split}: t at event_idx differs from groups npz t")
        checked.append("t")
    rep = pair_repeated(src, dst, t)[eidx]
    if not np.array_equal(rep, pair["masks"]["repeated"]):
        raise S.CheckError(f"{split}: recomputed 'repeated' differs in {int((rep != pair['masks']['repeated']).sum())} events")
    checked.append("repeated")
    npast = num_past_either_role(src, dst, t, eidx)
    if not np.array_equal(npast < low_thr, pair["masks"]["low_history"]):
        raise S.CheckError(f"{split}: recomputed low_history (<{low_thr}) differs")
    checked.append(f"low_history (<{low_thr})")
    if pair.get("src_num_past") is not None:
        if not np.array_equal(npast, pair["src_num_past"]):
            raise S.CheckError(f"{split}: recomputed src_num_past differs")
        checked.append("src_num_past")
    return checked


# ------------------------------------------------------------------ statistics


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def boot_ols(X: np.ndarray, y: np.ndarray, mask: np.ndarray, starts: np.ndarray, block: int) -> np.ndarray:
    """OLS coefficients in every block-bootstrap resample, from block sums of X'X and X'y over masked events.
    Rows outside `mask` (no history / early-stopping selection) stay on the timeline but contribute nothing.
    Returns (n_resamples, p); NaN rows where X'X is singular."""
    p = X.shape[1]
    Xm = np.where(mask[:, None], X, 0.0)
    ym = np.where(mask, y, 0.0)
    XtX = np.zeros((starts.shape[0], p, p))
    Xty = np.zeros((starts.shape[0], p))
    for a in range(p):
        Xty[:, a] = S.block_sums(Xm[:, a] * ym, starts, block)
        for b in range(a, p):
            XtX[:, a, b] = XtX[:, b, a] = S.block_sums(Xm[:, a] * Xm[:, b], starts, block)
    out = np.full((starts.shape[0], p), np.nan)
    ok = np.abs(np.linalg.det(XtX)) > 1e-9
    out[ok] = np.linalg.solve(XtX[ok], Xty[ok][..., None])[..., 0]
    return out


def boot_bin_diff(y, m_hi, m_lo, starts, block):
    num_hi, den_hi = S.block_sums(np.where(m_hi, y, 0.0), starts, block), S.block_sums(m_hi.astype(np.int64), starts, block)
    num_lo, den_lo = S.block_sums(np.where(m_lo, y, 0.0), starts, block), S.block_sums(m_lo.astype(np.int64), starts, block)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((den_hi > 0) & (den_lo > 0), num_hi / np.maximum(den_hi, 1) - num_lo / np.maximum(den_lo, 1), np.nan)


def design(H, logn, rep, kind):
    one = np.ones_like(H)
    if kind == "slope":
        return np.column_stack([one, H])
    return np.column_stack([one, H, logn, rep.astype(float)])


def quintile_bins(x: np.ndarray, mask: np.ndarray):
    edges = np.quantile(x[mask], [0.2, 0.4, 0.6, 0.8])
    b = np.full(len(x), -1)
    b[mask] = np.searchsorted(edges, x[mask], side="right")
    return b, edges


def stratified_slope(d_k: np.ndarray, H, strata, mask):
    num, den = 0.0, 0
    for s in np.unique(strata[mask]):
        m = mask & (strata == s)
        if m.sum() >= 3 and np.var(H[m]) > 1e-12:
            num += ols(design(H[m], None, None, "slope"), d_k[m])[1] * m.sum()
            den += int(m.sum())
    return num / den if den else float("nan")


def verdict(t_lo, t_hi, b_lo, b_hi) -> str:
    if not all(np.isfinite([t_lo, t_hi, b_lo, b_hi])):
        return "indeterminate (undefined interval)"
    below = [t_hi < 0, b_hi < 0]
    above = [t_lo > 0, b_lo > 0]
    if any(above):
        return "refuted (opposite sign)"
    if all(below):
        return "supported"
    if any(below):
        return "not robust"
    return "no effect"


def analyze(d: np.ndarray, H, logn, rep, mask, starts, block) -> dict:
    """d: (S, n) per-seed B - A in time order; H, logn, rep: (n,); mask: events used."""
    dbar = d.mean(axis=0)
    res = {"n_used": int(mask.sum())}
    for kind in ("slope", "controlled"):
        X = design(H, logn, rep, kind)
        Xs = X[mask]
        estimable = mask.sum() > X.shape[1] and np.linalg.matrix_rank(Xs) == X.shape[1]
        if estimable:
            per_seed = np.array([ols(Xs, dk[mask])[1] for dk in d])
            full = float(ols(Xs, dbar[mask])[1])
            bs = boot_ols(np.nan_to_num(X), dbar, mask, starts, block)[:, 1]
        else:  # e.g. H constant over the used queries: the H coefficient is not identified
            per_seed, full, bs = np.full(d.shape[0], np.nan), float("nan"), np.full(starts.shape[0], np.nan)
        r = {"estimate": full, "estimable": bool(estimable)}
        r.update(S.t_part(per_seed))
        r.update(S.boot_part(bs, starts.shape[0]))
        r["verdict"] = verdict(r["t_lo"], r["t_hi"], r["boot_lo"], r["boot_hi"])
        res[kind] = r
    # PREREG: "survives the activity control" = controlled H coefficient's per-seed t-interval entirely below 0
    c = res["controlled"]
    res["survives_control"] = bool(np.isfinite(c["t_hi"]) and c["t_hi"] < 0)
    if res["slope"]["estimate"] < 0 and not res["survives_control"]:
        res["control_interpretation"] = "explained by activity / pair novelty, not by entropy per se"
    elif res["survives_control"]:
        res["control_interpretation"] = "survives the activity control"
    else:
        res["control_interpretation"] = "n/a (primary estimate not negative)"
    qb, edges = quintile_bins(H, mask)
    res["quintile_edges"] = [float(e) for e in edges]

    def contrast(b_hi, b_lo):
        hi, lo = (qb == b_hi) & mask, (qb == b_lo) & mask
        r = {"bins": [f"Q{b_lo + 1}", f"Q{b_hi + 1}"], "n_lo": int(lo.sum()), "n_hi": int(hi.sum())}
        if lo.any() and hi.any():
            r["estimate"] = float(dbar[hi].mean() - dbar[lo].mean())
            r.update(S.t_part(d[:, hi].mean(axis=1) - d[:, lo].mean(axis=1)))
            r.update(S.boot_part(boot_bin_diff(dbar, hi, lo, starts, block), starts.shape[0]))
        else:
            r["estimate"] = float("nan")
            r.update(S.t_part(np.full(d.shape[0], np.nan)))
            r.update(S.boot_part(np.full(starts.shape[0], np.nan), starts.shape[0]))
            r["note"] = "undefined: an empty quintile (tied quantile edges)"
        r["verdict"] = verdict(r["t_lo"], r["t_hi"], r["boot_lo"], r["boot_hi"])
        return r

    res["q5_minus_q1"] = contrast(4, 0)  # the registered contrast
    occ = sorted(set(qb[mask].tolist()))
    res["top_minus_lowest_occupied"] = contrast(occ[-1], occ[0])  # exploratory, when Q1 is empty
    sb, _ = quintile_bins(logn, mask)
    ss = np.array([stratified_slope(dk, H, sb, mask) for dk in d])
    res["stratified_by_activity"] = S.t_part(ss)
    from scipy import stats as sps

    res["corr_H_logn"] = {"pearson": float(np.corrcoef(H[mask], logn[mask])[0, 1]),
                          "spearman": float(sps.spearmanr(H[mask], logn[mask])[0])}
    res["_qbins"] = qb
    return res


def bin_table(rr_a, rr_b, qb, nohist, mask_extra) -> list[dict]:
    rows = []
    for b in range(5):
        m = (qb == b) & mask_extra
        rows.append({"bin": f"Q{b + 1}", "n": int(m.sum()),
                     **({"A": float(rr_a[:, m].mean()), "B": float(rr_b[:, m].mean()),
                         "B_minus_A": float((rr_b[:, m] - rr_a[:, m]).mean())} if m.any() else {})})
    m = nohist & mask_extra
    rows.append({"bin": "no history", "n": int(m.sum()),
                 **({"A": float(rr_a[:, m].mean()), "B": float(rr_b[:, m].mean()),
                     "B_minus_A": float((rr_b[:, m] - rr_a[:, m]).mean())} if m.any() else {})})
    return rows


def holm(ps: dict) -> dict:
    items = sorted(ps.items(), key=lambda kv: kv[1])
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (len(items) - i) * p))
        out[k] = run
    return out


# ------------------------------------------------------------------ main


def run_dataset(args, dataset: str) -> dict:
    ev = load_events_tgjepa(dataset, args.data_root) if args.loader == "tgjepa" else load_events_csv(dataset, args.data_root, args.download)
    src, dst, t = ev["src"], ev["dst"], ev["t"]
    N = int(max(src.max(), dst.max())) + 1
    H_train_node, n_train_node = train_entropy(src, dst, ev["masks"]["train"], N)
    out = {"dataset": dataset, "loader": ev["loader"], "splits": {}}
    for split in ("test", "val"):
        pair = S.load_pair(seed_view(args.runs_root, dataset, args.seeds, args.tmp), dataset, split, X_SETUP, Y_SETUP,
                           logs=args.logs, code_commit=args.code_commit, check_commit=args.code_commit is not None)
        seeds = pair["seeds"]
        if set(seeds) != set(args.seeds):
            pair["notes"].append(f"requested seeds {args.seeds}, found {seeds} in both setups")
        rr_b, rr_a = pair["rr_x"], pair["rr_y"]
        if not np.all(np.diff(pair["event_idx"]) > 0):  # stream is time-sorted, so this is chronological order
            raise S.CheckError(f"{dataset} {split}: rr/groups arrays are not in stream (time) order")
        with np.load(Path(pair["run_dirs"]["x"][str(seeds[0])]) / f"groups_{split}.npz") as z:
            snp = z["src_num_past"] if "src_num_past" in z.files else None
            order = np.argsort(z["t"], kind="stable") if "t" in z.files else np.arange(len(z["event_idx"]))
        pair["src_num_past"] = None if snp is None else snp[order]  # same time order as load_pair's arrays
        import yaml

        cfg = yaml.safe_load((Path(pair["run_dirs"]["x"][str(seeds[0])]) / "config.yaml").read_text())
        thr = int(cfg.get("groups", {}).get("low_history_threshold", 5))
        checks = check_stream(ev, pair, split, thr)
        eidx = pair["event_idx"]
        u = src[eidx]
        d = rr_b - rr_a
        rep = pair["masks"]["repeated"]
        n = d.shape[1]
        starts = S.block_starts(n, np.random.default_rng(S.BOOT_SEED), args.n_resamples, S.BLOCK)
        base = np.ones(n, dtype=bool)
        if split == "val":
            if pair["selection"] is None:
                raise S.CheckError("val: no early-stopping selection")
            base = ~pair["selection"]
        defs = {"train": (H_train_node[u], n_train_node[u])}
        if not args.no_sensitivity and split == "test":
            defs["before"] = before_entropy(src, dst, t, eidx)
        sp = {"seeds": seeds, "n_events": int(n), "stream_checks": checks, "notes": pair["notes"],
              "run_dirs": pair["run_dirs"], "entropy": {}}
        for name, (H, nn) in defs.items():
            if split == "val" and name != "train":
                continue  # PREREG: val is the secondary split for the primary (train) entropy only
            # cohort (n_train >= 1) and the activity control log(1 + n_train) are the training-history ones for both
            # entropy definitions; the sensitivity replaces only H (for n_train >= 1, n_before >= n_train >= 1)
            has = n_train_node[u] > 0
            mask = has & base
            logn = np.log1p(n_train_node[u].astype(float))
            Hz = np.where(has, H, 0.0)
            res = analyze(d, Hz, logn, rep, mask, starts, S.BLOCK)
            qb = res.pop("_qbins")
            res["table"] = bin_table(rr_a, rr_b, qb, ~has, base)
            res["n_no_history"] = int((~has & base).sum())
            sp["entropy"][name] = res
            if split == "test" and name == "train":
                plot(args.out / f"{dataset}_test_train_entropy.png", res["table"], dataset, args.label)
        out["splits"][split] = sp
    return out


def plot(path, table, dataset, label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in table if "B_minus_A" in r]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(range(len(rows)), [r["B_minus_A"] for r in rows], color="#4a6fa5")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(rows)), [f"{r['bin']}\nn={r['n']}" for r in rows], fontsize=8)
    ax.set_ylabel("mean B − A reciprocal rank")
    ax.set_title(f"{dataset} test, by u's training-partner entropy" + (f"  [{label}]" if label else ""), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fmt(r):
    return (f"{r['estimate']:+.4f} | t [{r['t_lo']:+.4f}, {r['t_hi']:+.4f}] p={r['t_p']:.3g} | "
            f"boot [{r['boot_lo']:+.4f}, {r['boot_hi']:+.4f}] p={r['boot_p']:.3g} | {r['verdict']}")


def claim_decision(results: list[dict], holm_p: dict) -> dict:
    """PREREG: supported on >= 1 dataset after Holm (both intervals < 0 and Holm p < 0.05) and refuted on none;
    needs both registered datasets."""
    prim = {r["dataset"]: r["splits"]["test"]["entropy"]["train"] for r in results}
    missing = [d for d in REGISTERED if d not in prim]
    if missing:
        return {"decision": "no claim-level decision", "why": f"registered dataset(s) missing: {missing}"}
    v = {d: e["slope"]["verdict"] for d, e in prim.items()}
    sup = [d for d in prim if v[d] == "supported" and holm_p[d] < 0.05]
    ref = [d for d in prim if v[d].startswith("refuted")]
    ctrl = {d: prim[d]["survives_control"] for d in prim}
    if ref:
        dec = "not supported (refuted on " + ", ".join(ref) + ")"
    elif any(v[d].startswith("indeterminate") for d in prim) and not sup:
        dec = "indeterminate"
    elif sup:
        dec = "supported on " + ", ".join(sup) + (" (survives activity control on: "
                                                  + (", ".join(d for d in sup if ctrl[d]) or "none") + ")")
    else:
        dec = "not supported"
    return {"decision": dec, "why": f"verdicts {v}; Holm p {holm_p}; survives control {ctrl}"}


def seed_view(runs_root: Path, dataset: str, seeds: list[int], tmp: Path) -> Path:
    """A runs root holding only the requested seed dirs (symlinks), so other seeds are never loaded or validated.
    Keeps the root's directory name (scripts/stats.py's log lookup uses it)."""
    root = tmp / "seed_view" / Path(runs_root).resolve().name
    for setup in (X_SETUP, Y_SETUP):
        d = root / dataset / setup
        d.mkdir(parents=True, exist_ok=True)
        for k in seeds:
            src = Path(runs_root).resolve() / dataset / setup / f"seed{k}"
            link = d / f"seed{k}"
            if src.is_dir() and not link.exists():
                link.symlink_to(src, target_is_directory=True)
    return root


def report_md(results: list[dict], holm_p: dict, label: str | None, claim: dict) -> str:
    L = []
    if label:
        L += [f"# {label}", ""]
    L += ["# Claim 2: B − A by source-node partner entropy (PREREG.md)", ""]
    for r in results:
        L.append(f"## {r['dataset']}  (loader: {r['loader']})")
        for split, sp in r["splits"].items():
            L.append(f"### {split}{' (excl. early-stopping selection)' if split == 'val' else ''}: seeds {sp['seeds']}, "
                     f"{sp['n_events']} events; stream checks: {', '.join(sp['stream_checks'])}")
            for note in sp["notes"]:
                L.append(f"- note: {note}")
            for name, e in sp["entropy"].items():
                L.append(f"#### entropy = {'training split' if name == 'train' else 'all events strictly before t (sensitivity)'}"
                         f"; used {e['n_used']}, no history {e['n_no_history']}")
                L.append("| statistic | estimate | per-seed t 95% | block bootstrap 95% | verdict |")
                L.append("|---|---|---|---|---|")
                prim = split == "test" and name == "train"
                L.append(f"| slope of B − A on H{' (PRIMARY)' if prim else ' (secondary/sensitivity)'} | {fmt(e['slope'])} |")
                L.append(f"| H coef, controlled for log(1+n), repeated | {fmt(e['controlled'])} |")
                L.append(f"| Q5 − Q1 (n {e['q5_minus_q1']['n_hi']} / {e['q5_minus_q1']['n_lo']}) | {fmt(e['q5_minus_q1'])} |")
                tl = e["top_minus_lowest_occupied"]
                if tl["bins"] != e["q5_minus_q1"]["bins"]:
                    L.append(f"| {tl['bins'][1]} − {tl['bins'][0]} (exploratory: Q1 empty) | {fmt(tl)} |")
                st = e["stratified_by_activity"]
                L.append(f"| within-activity-quintile slope (avg) | {st['t_mean']:+.4f} | t [{st['t_lo']:+.4f}, {st['t_hi']:+.4f}] p={st['t_p']:.3g} | n/a | n/a |")
                L.append(f"\nactivity control: **{e['control_interpretation']}**; bootstrap resamples with undefined "
                         f"slope: {e['slope']['n_empty_resamples']}\n")
                L.append(f"corr(H, log(1+n)): Pearson {e['corr_H_logn']['pearson']:.3f}, Spearman "
                         f"{e['corr_H_logn']['spearman']:.3f}; quintile edges (nats) {[round(x, 3) for x in e['quintile_edges']]}\n")
                L.append("| bin | n | A MRR | B MRR | B − A |")
                L.append("|---|---|---|---|---|")
                for row in e["table"]:
                    L.append(f"| {row['bin']} | {row['n']} | {row.get('A', float('nan')):.4f} | {row.get('B', float('nan')):.4f} | "
                             f"{row.get('B_minus_A', float('nan')):+.4f} |")
                L.append("")
    L.append("## Holm over datasets (primary: test slope, training entropy, bootstrap p)")
    for k, v in holm_p.items():
        L.append(f"- {k}: Holm p = {v:.4g}")
    L += ["", f"## Claim-level decision (PREREG): **{claim['decision']}**", "", claim["why"]]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--datasets", nargs="+", default=["tgbl-wiki-v2", "tgbl-uci"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[5, 6, 7, 8, 9], help="seeds to use (PREREG: 5 6 7 8 9)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--loader", choices=["csv", "tgjepa"], default="csv")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--logs", default=None, help="logs root for scripts/stats.py's single-commit check")
    ap.add_argument("--code-commit", default=None)
    ap.add_argument("--n-resamples", type=int, default=S.N_RESAMPLES)
    ap.add_argument("--no-sensitivity", action="store_true", help="skip the all-strictly-earlier entropy")
    ap.add_argument("--label", default=None, help="banner written at the top of every output, e.g. 'NOT EVIDENCE'")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        args.tmp = Path(tmp)
        results = [run_dataset(args, ds) for ds in args.datasets]
    # a NaN p (undefined bootstrap) enters Holm as 1 and the dataset's verdict is already "indeterminate"
    raw_p = {r["dataset"]: r["splits"]["test"]["entropy"]["train"]["slope"]["boot_p"] for r in results}
    holm_p = holm({k: (1.0 if not np.isfinite(p) else p) for k, p in raw_p.items()})
    claim = claim_decision(results, holm_p)
    blob = {"label": args.label, "prereg": "submission/claim2_entropy/PREREG.md", "x": X_SETUP, "y": Y_SETUP,
            "holm_primary_boot_p": holm_p, "claim_decision": claim, "seeds_requested": args.seeds, "results": results}
    (args.out / "claim2_entropy.json").write_text(json.dumps(blob, indent=1, default=float))
    md = report_md(results, holm_p, args.label, claim)
    (args.out / "claim2_entropy.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
