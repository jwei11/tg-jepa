"""Event-level statistics for setup X vs setup Y on one dataset and split (HANDOFF.md section 3.2 item 4). CPU only.

Compare (one JSON per dataset, split and pair):
  python scripts/stats.py --runs runs --dataset tgbl-wiki-v2 --split test --x B_jepa_ft --y A_scratch \\
      --logs logs --code-commit <frozen commit> --out stats/tgbl-wiki-v2_test_B_jepa_ft-A_scratch.json
  (round-1 data: --no-commit-check instead of --logs/--code-commit)
Holm (the primary family; a dataset without results is named with --not-run and counts as p = 1):
  python scripts/stats.py --holm stats/*_test_B_jepa_ft-A_scratch.json [--not-run GoogleLocal] --out stats/holm.json
Verdict (HANDOFF.md section 4, from the B - A, B - A_long and B - D test JSONs and the Holm JSON):
  python scripts/stats.py --verdict --ba <B-A JSONs> --ba-long <B-A_long JSONs> --bd <B-D JSONs> \\
      --holm-json stats/holm.json --out stats/verdict.json [--md stats/verdict.md]

Runs: seed<k> dirs whose metrics.json has the split (summarize.py's rule; they must have rr_<split>.npy and
groups_<split>.npz); only the seeds common to X and Y are used. Every run must have the same event_idx, group masks (and "t" when
present), a fully evaluated split (no NaN reciprocal rank), and per-group np.mean(rr[mask]) equal to its
metrics.json values (tolerance 1e-9). Events are in time order ("t" when present, else the split's event order).

Groups: overall, repeated, new, low_history. Views: test "all"; val "all" and "excl_selection" (val events outside
the early-stopping subsample: a filter on the full val timeline, same block starts as "all"). The selection is
groups_val.npz["selection"], or, for runs without it (round 1), rebuilt for trained runs (non-empty "epochs" with
val_n) as subsample_positions(n_val, train.val_max_events, eval.subsample_seed) from the run's config.yaml (its size
must equal val_n). EdgeBank runs have no selection: the excl_selection view is then left out.

Per group and view:
- paired per-seed t: d_k = MRR_X,k - MRR_Y,k over common seeds; mean, 95% t-interval
  (t.ppf(0.975, n-1) * sd(ddof=1) / sqrt(n)) and two-sided paired t-test p (df n-1). sd = 0 (below 1e-12): zero-width
  interval, p NaN. One seed: interval and p NaN (bootstrap only).
- paired circular block bootstrap over events in time order: 10,000 resamples, np.random.default_rng(0), blocks of
  500 consecutive events (wrapping around the end), k = ceil(n / 500) block starts per resample (the resample is
  truncated to n events), drawn once and reused for both setups, every group and both val views. A setup's group MRR
  in a resample = mean of its seed-averaged rr over the drawn events of that group, so d* = sum over drawn group
  events of (r_X - r_Y) / their count (prefix sums over the circularly extended series). Reported: diff = full-sample
  estimate (= the per-seed mean difference), boot_mean, 95% percentile interval, p = min(1, 2 * min(1 + #{d* <= 0},
  1 + #{d* >= 0}) / 10,001), n_events, n_blocks, n_empty_resamples (resamples without an event of the group; left
  out of the interval, the denominator of p stays 10,001), few_blocks (n_blocks < 3; flag only).
An empty group gives n_events = 0 and NaN fields. The bootstrap holds the trained models fixed (narrower than the
t-interval, which covers seed-to-seed variance).

Single-commit check (compare and time_bins.py): every run used must have status succeeded in
logs/<run dir>/status.json, a code commit matching --code-commit (prefix), no dirty code, no
code_changed_during_run and no missing_outputs, also for the attempts it resumed (resume_of chain).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

GROUPS = ["overall", "repeated", "new", "low_history"]
MRR_KEY = {"overall": "mrr", "repeated": "mrr_repeated", "new": "mrr_new", "low_history": "mrr_low_history"}
N_KEY = {"overall": "n", "repeated": "n_repeated", "new": "n_new", "low_history": "n_low_history"}
N_RESAMPLES = 10_000
BLOCK = 500
BOOT_SEED = 0
FEW_BLOCKS = 3
ALPHA = 0.05
TOL = 1e-9  # per-seed MRR from rr files vs metrics.json
SD_TOL = 1e-12  # a per-seed difference sd below this is 0
PRIMARY_DATASETS = ["tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"]
PRIMARY_GROUPS = ["new", "low_history"]
LABELS = ["supported", "not robust", "worse", "no effect", "inconclusive"]


class CheckError(RuntimeError):
    """Inputs that break a precondition (mismatched runs, wrong commit, inconsistent files)."""


def nan_if_none(v):
    return float("nan") if v is None else float(v)


def isnan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


# ---------------------------------------------------------------- runs and logs


def seed_of(sd: Path):
    suf = sd.name[4:]
    return int(suf) if suf.isdigit() else None


def seed_dirs(setup_dir: Path, split: str) -> dict[int, Path]:
    """seed -> dir: summarize.py's rule (seed<int> dirs whose metrics.json has the split); such a dir without
    rr_<split>.npy and groups_<split>.npz is an error (summarize.py would count it)."""
    out = {}
    for sd in sorted(setup_dir.glob("seed*")):
        k = seed_of(sd)
        f = sd / "metrics.json"
        if k is None or not f.exists() or split not in json.loads(f.read_text()):
            continue
        if not ((sd / f"rr_{split}.npy").exists() and (sd / f"groups_{split}.npz").exists()):
            raise CheckError(f"{sd}: metrics.json has {split} but rr_{split}.npy / groups_{split}.npz are missing")
        if k in out:
            raise CheckError(f"two dirs for seed {k}: {out[k]} and {sd}")
        out[k] = sd
    return dict(sorted(out.items()))


def is_trained(m: dict) -> bool:
    """A supervised run with early stopping on the val subsample (EdgeBank has no 'epochs')."""
    ep = m.get("epochs")
    return isinstance(ep, list) and len(ep) > 0 and isinstance(ep[0], dict) and "val_n" in ep[0]


def same_commit(a, b) -> bool:
    a, b = str(a or ""), str(b or "")
    return min(len(a), len(b)) >= 7 and (a.startswith(b) or b.startswith(a))


def attempt_chain(log_dir: Path, status: dict) -> list[dict]:
    """The attempts a run's result comes from: the latest one (status.json) and, if it resumed, the attempts it
    resumed (resume_of, back to a fresh start). Records without 'resumed' (round 1, no resume): just the latest.
    A missing attempt record is returned as {"attempt": n, "missing": True}."""
    chain, cur, seen = [status], status, {status.get("attempt")}
    while cur.get("resumed") and cur.get("resume_of") is not None:
        n = cur["resume_of"]
        f = log_dir / f"attempt{n}.json"
        if n in seen or not f.exists():
            chain.append({"attempt": n, "missing": True})
            break
        seen.add(n)
        cur = json.loads(f.read_text())
        chain.append(cur)
    return chain


def run_log_problems(log_dir: Path, code_commit: str | None, run_dir: str | None = None) -> tuple[dict | None, list]:
    """(status, problems) of one run for the single-commit check; code_commit None: only state / dirty / changed /
    missing outputs are checked."""
    f = log_dir / "status.json"
    if not f.exists():
        return None, [f"no {f}"]
    st = json.loads(f.read_text())
    probs = []
    if run_dir is not None and st.get("run_dir") not in (None, run_dir):
        probs.append(f"status.json is for {st.get('run_dir')}, expected {run_dir}")
    if st.get("state") != "succeeded":
        probs.append(f"state {st.get('state')}")
    if st.get("missing_outputs"):
        probs.append(f"missing outputs {st['missing_outputs']}")
    for a in attempt_chain(log_dir, st):
        tag = f"attempt {a.get('attempt')}"
        if a.get("missing"):
            probs.append(f"{tag} (resumed by a later attempt): no attempt record")
            continue
        cc = str(a.get("code_commit"))
        if code_commit is not None and not same_commit(cc, code_commit):
            probs.append(f"{tag}: code commit {cc[:20]} != {code_commit}")
        if a.get("dirty") or "+dirty" in cc:
            probs.append(f"{tag}: dirty code ({cc[:30]})")
        if a.get("code_changed_during_run"):
            probs.append(f"{tag}: code changed during the run ({str(a['code_changed_during_run'])[:30]})")
    return st, probs


def load_run(sd: Path, split: str) -> dict:
    m = json.loads((sd / "metrics.json").read_text())
    rr = np.load(sd / f"rr_{split}.npy").astype(np.float64)
    with np.load(sd / f"groups_{split}.npz") as z:
        g = {k: z[k] for k in z.files}
    return {"dir": sd, "metrics": m, "rr": rr, "groups": g, "trained": is_trained(m)}


def rebuild_selection(run: dict, n_val: int) -> np.ndarray:
    """Round-1 runs: the early-stopping positions from the run's config.yaml (same call as the training code)."""
    import yaml

    from tgjepa.eval.evaluate import subsample_positions

    cfg = yaml.safe_load((run["dir"] / "config.yaml").read_text())
    pos = subsample_positions(n_val, cfg["train"].get("val_max_events"), cfg["eval"].get("subsample_seed", 0))
    val_n = {e.get("val_n") for e in run["metrics"]["epochs"]}
    if val_n != {len(pos)}:
        raise CheckError(f"{run['dir']}: rebuilt selection has {len(pos)} events, epochs say val_n {sorted(val_n)}")
    sel = np.zeros(n_val, dtype=bool)
    sel[pos] = True
    return sel


def selection_of(run: dict, n_val: int) -> tuple[np.ndarray | None, str | None]:
    if not run["trained"]:
        return None, None  # never a selection for EdgeBank
    if "selection" in run["groups"]:
        sel = run["groups"]["selection"].astype(bool)
        if sel.shape != (n_val,):
            raise CheckError(f"{run['dir']}: selection has shape {sel.shape}, expected ({n_val},)")
        return sel, "groups_val.npz"
    return rebuild_selection(run, n_val), "rebuilt from config.yaml"


def check_metrics(run: dict, key: str, rr: np.ndarray, masks: dict, where: str) -> None:
    """np.mean(rr[mask]) and counts per group equal metrics.json[key] (tolerance TOL; NaN for empty groups)."""
    ref = run["metrics"][key]
    for g, msk in masks.items():
        n = int(msk.sum())
        if N_KEY[g] in ref and int(ref[N_KEY[g]]) != n:
            raise CheckError(f"{run['dir']}: {where} {g}: {n} events, metrics.json[{key}] says {ref[N_KEY[g]]}")
        val = float(np.mean(rr[msk])) if n else float("nan")
        want = nan_if_none(ref.get(MRR_KEY[g]))
        if not ((math.isnan(val) and math.isnan(want)) or abs(val - want) <= TOL):
            raise CheckError(f"{run['dir']}: {where} {g} MRR from rr_*.npy {val!r} != metrics.json[{key}] {want!r}")


def load_pair(runs_root, dataset: str, split: str, x: str, y: str, logs=None, code_commit=None,
              check_commit: bool = True) -> dict:
    """Load and check the runs of X and Y over their common seeds. Returns per-seed rr (S, n) for X and Y in time
    order, the group masks, the selection (val, trained runs) and the provenance (seeds, run dirs, commits)."""
    if split not in ("test", "val"):
        raise CheckError(f"split must be test or val, not {split!r}")
    if check_commit and (logs is None or code_commit is None):
        raise CheckError("the single-commit check needs --logs and --code-commit (or --no-commit-check)")
    runs_root = Path(runs_root)
    dx, dy = seed_dirs(runs_root / dataset / x, split), seed_dirs(runs_root / dataset / y, split)
    seeds = sorted(set(dx) & set(dy))
    if not seeds:
        raise CheckError(f"{dataset} {split}: no seeds in common ({x}: {sorted(dx)}, {y}: {sorted(dy)})")
    notes = []
    if set(dx) != set(dy):
        notes.append(f"seed sets differ; used the common seeds {seeds} ({x} has {sorted(dx)}, {y} has {sorted(dy)})")
    runs = {s: [load_run(d[k], split) for k in seeds] for s, d in (("x", dx), ("y", dy))}
    allr = runs["x"] + runs["y"]

    # one event set and grouping for every run
    first = allr[0]
    g0 = first["groups"]
    n = len(g0["event_idx"])
    keys = ["event_idx", *GROUPS[1:]] + (["t"] if "t" in g0 else [])
    for r in allr:
        for k in keys:
            if k not in r["groups"] or not np.array_equal(r["groups"][k], g0[k]):
                raise CheckError(f"{r['dir']}: groups_{split}.npz[{k}] differs from {first['dir']}")
        if ("t" in r["groups"]) != ("t" in g0):
            raise CheckError(f"{r['dir']}: groups_{split}.npz has 't' in some runs only")
        if r["rr"].shape != (n,):
            raise CheckError(f"{r['dir']}: rr_{split}.npy has shape {r['rr'].shape}, expected ({n},)")
        if not np.all(np.isfinite(r["rr"])):
            raise CheckError(f"{r['dir']}: rr_{split}.npy has NaN (split not fully evaluated)")
    masks = {"overall": np.ones(n, dtype=bool)}
    masks.update({g: g0[g].astype(bool) for g in GROUPS[1:]})
    for r in allr:
        check_metrics(r, split, r["rr"], masks, split)

    # val: the early-stopping selection (identical for every trained run)
    selection, sel_src = None, {}
    if split == "val":
        sels = [(r, *selection_of(r, n)) for r in allr]
        if all(s is not None for _, s, _ in sels):
            selection = sels[0][1]
            for r, s, src in sels:
                if not np.array_equal(s, selection):
                    raise CheckError(f"{r['dir']}: early-stopping selection differs from {first['dir']}")
                sel_src[str(r["dir"])] = src
            excl = {g: m & ~selection for g, m in masks.items()}
            for r in allr:
                if "val_excl_sel" in r["metrics"]:
                    ns = r["metrics"]["val_excl_sel"].get("n_selection")
                    if ns is not None and int(ns) != int(selection.sum()):
                        raise CheckError(f"{r['dir']}: n_selection {ns} != selection size {int(selection.sum())}")
                    check_metrics(r, "val_excl_sel", r["rr"], excl, "val excl_selection")
            if not all("val_excl_sel" in r["metrics"] for r in allr):
                notes.append("val excl_selection: per-seed values not checked against metrics.json for runs without "
                             "val_excl_sel (round 1)")
        else:
            untrained = sorted({r["dir"].parent.name for r, s, _ in sels if s is None})
            notes.append(f"val excl_selection view left out: {', '.join(untrained)} has no early-stopping selection "
                         "(not a trained run, e.g. EdgeBank)")

    # time order
    if "t" in g0:
        order = np.argsort(g0["t"], kind="stable")
        time_order = "t"
    else:
        order = np.arange(n)
        time_order = "split event order (no 't' in groups npz)"
    if not np.array_equal(order, np.arange(n)):
        notes.append("events re-ordered by t")

    # provenance and the single-commit check
    run_dirs = {s: {str(k): str(r["dir"]) for k, r in zip(seeds, runs[s])} for s in ("x", "y")}
    commits = None
    if logs is not None:
        commits, probs = {"x": {}, "y": {}}, []
        for s in ("x", "y"):
            for k, r in zip(seeds, runs[s]):
                rel = Path(runs_root.name, dataset, r["dir"].parent.name, r["dir"].name)
                st, p = run_log_problems(Path(logs) / rel, code_commit if check_commit else None, rel.as_posix())
                commits[s][str(k)] = st.get("code_commit") if st else None
                probs += [f"{rel}: {q}" for q in p]
        if check_commit and probs:
            raise CheckError("single-commit check failed:\n  " + "\n  ".join(probs))
        if probs:
            notes.append("commit check skipped; problems seen: " + "; ".join(probs))

    stack = lambda s: np.stack([r["rr"][order] for r in runs[s]])  # noqa: E731
    return {
        "dataset": dataset, "split": split, "x": x, "y": y, "seeds": seeds,
        "seeds_x": sorted(dx), "seeds_y": sorted(dy),
        "rr_x": stack("x"), "rr_y": stack("y"),
        "masks": {g: m[order] for g, m in masks.items()},
        "selection": None if selection is None else selection[order],
        "selection_source": sel_src or None,
        "event_idx": g0["event_idx"][order], "t": g0["t"][order] if "t" in g0 else None, "time_order": time_order,
        "run_dirs": run_dirs, "code_commits": commits,
        "commit_check": {"checked": bool(check_commit), "code_commit": code_commit if check_commit else None,
                         "logs": None if logs is None else str(logs)},
        "notes": notes,
    }


def views_of(pair: dict) -> dict[str, dict[str, np.ndarray]]:
    """view -> group -> mask over the split's events (time order)."""
    out = {"all": pair["masks"]}
    if pair["split"] == "val" and pair["selection"] is not None:
        out["excl_selection"] = {g: m & ~pair["selection"] for g, m in pair["masks"].items()}
    return out


# ---------------------------------------------------------------- statistics


def block_starts(n: int, rng: np.random.Generator, n_resamples: int = N_RESAMPLES, block: int = BLOCK) -> np.ndarray:
    """(n_resamples, ceil(n / block)) block starts in [0, n)."""
    k = max(1, math.ceil(n / block))
    return rng.integers(0, n, size=(n_resamples, k)) if n > 0 else np.zeros((n_resamples, k), dtype=np.int64)


def block_sums(values: np.ndarray, starts: np.ndarray, block: int = BLOCK) -> np.ndarray:
    """Sum of `values` over each resample: k circular blocks of `block` events from `starts`, the last one cut so the
    resample has exactly n = len(values) events. Prefix sums over the circularly extended series."""
    n = len(values)
    k = starts.shape[1]
    last = n - (k - 1) * block
    ext = values[np.arange(n + block) % n]
    pre = np.concatenate([np.zeros(1, dtype=ext.dtype), np.cumsum(ext)])
    tot = pre[starts[:, -1] + last] - pre[starts[:, -1]]
    if k > 1:
        s = starts[:, :-1]
        tot = tot + (pre[s + block] - pre[s]).sum(axis=1)
    return tot


def t_part(d: np.ndarray) -> dict:
    """Paired per-seed t: mean, 95% interval, two-sided p (df n-1)."""
    from scipy import stats as sps

    n = len(d)
    out = {"t_n_seeds": n, "t_per_seed": [float(v) for v in d], "t_mean": float(np.mean(d)) if n else float("nan"),
           "t_sd": float("nan"), "t_half": float("nan"), "t_lo": float("nan"), "t_hi": float("nan"),
           "t_p": float("nan"), "t_note": None}
    if n < 2 or np.any(np.isnan(d)):
        out["t_note"] = "one seed: no t-interval" if n == 1 else ("no seeds" if n == 0 else "NaN per-seed difference")
        return out
    m, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    if sd < SD_TOL:
        out.update(t_sd=0.0, t_half=0.0, t_lo=m, t_hi=m, t_note="sd = 0: p undefined (NaN)")
        return out
    half = float(sps.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    tstat = m / (sd / math.sqrt(n))
    out.update(t_sd=sd, t_half=half, t_lo=m - half, t_hi=m + half, t_p=float(2 * sps.t.sf(abs(tstat), n - 1)))
    return out


def boot_part(dstar: np.ndarray, n_resamples: int = N_RESAMPLES) -> dict:
    """Percentile interval and two-sided p of the bootstrap differences (NaN = resample without a group event)."""
    ok = dstar[~np.isnan(dstar)]
    out = {"boot_mean": float("nan"), "boot_lo": float("nan"), "boot_hi": float("nan"), "boot_p": float("nan"),
           "n_resamples": int(n_resamples), "n_empty_resamples": int(len(dstar) - len(ok))}
    if len(ok):
        lo, hi = np.percentile(ok, [2.5, 97.5])
        le, ge = int((ok <= 0).sum()), int((ok >= 0).sum())
        out.update(boot_mean=float(ok.mean()), boot_lo=float(lo), boot_hi=float(hi),
                   boot_p=min(1.0, 2 * min(1 + le, 1 + ge) / (n_resamples + 1)))
    return out


def analyze(rr_x: np.ndarray, rr_y: np.ndarray, masks: dict, starts: np.ndarray, block: int = BLOCK) -> dict:
    """X - Y per mask over one segment of events in time order. rr_x, rr_y: (seeds, n) per-seed reciprocal ranks,
    same seeds in the same order; masks: name -> (n,) bool; starts: block starts in [0, n) (bootstrap_starts),
    shared by every mask."""
    n = rr_x.shape[1]
    r_x, r_y = rr_x.mean(axis=0), rr_y.mean(axis=0)
    delta = r_x - r_y
    n_blocks = int(starts.shape[1])
    out = {}
    for name, m in masks.items():
        cnt = int(m.sum())
        res = {"n_events": cnt, "n_blocks": n_blocks, "few_blocks": n_blocks < FEW_BLOCKS}
        if cnt == 0:
            res.update(x_mrr=float("nan"), y_mrr=float("nan"), diff=float("nan"))
            res.update(t_part(np.full(rr_x.shape[0], np.nan)))
            res["t_note"] = "empty group"
            res.update(boot_part(np.full(starts.shape[0], np.nan), starts.shape[0]))
            out[name] = res
            continue
        d = rr_x[:, m].mean(axis=1) - rr_y[:, m].mean(axis=1)
        res.update(x_mrr=float(r_x[m].mean()), y_mrr=float(r_y[m].mean()), diff=float(r_x[m].mean() - r_y[m].mean()))
        res.update(t_part(d))
        if abs(res["diff"] - res["t_mean"]) > TOL:
            raise CheckError(f"{name}: full-sample estimate {res['diff']} != per-seed mean difference {res['t_mean']}")
        num = block_sums(np.where(m, delta, 0.0), starts, block)
        den = block_sums(m.astype(np.int64), starts, block)
        with np.errstate(invalid="ignore", divide="ignore"):
            dstar = np.where(den > 0, num / np.maximum(den, 1), np.nan)
        res.update(boot_part(dstar, starts.shape[0]))
        out[name] = res
    return out


def compare(pair: dict, n_resamples: int = N_RESAMPLES, block: int = BLOCK, seed: int = BOOT_SEED) -> dict:
    """Every group and view of a loaded pair, with one set of block starts."""
    n = pair["rr_x"].shape[1]
    starts = block_starts(n, np.random.default_rng(seed), n_resamples, block)
    views = {}
    for v, masks in views_of(pair).items():
        views[v] = {"groups": analyze(pair["rr_x"], pair["rr_y"], masks, starts, block)}
        if v == "excl_selection":
            views[v]["n_selection"] = int(pair["selection"].sum())
    return {
        "kind": "stats", "dataset": pair["dataset"], "split": pair["split"], "x": pair["x"], "y": pair["y"],
        "seeds": pair["seeds"], "n_seeds": len(pair["seeds"]), "seeds_x": pair["seeds_x"], "seeds_y": pair["seeds_y"],
        "run_dirs": pair["run_dirs"], "code_commits": pair["code_commits"], "commit_check": pair["commit_check"],
        "selection_source": pair["selection_source"], "n_split_events": int(n), "time_order": pair["time_order"],
        "method": {"bootstrap": "paired circular block bootstrap over events in time order", "n_resamples": n_resamples,
                   "block": block, "rng": f"np.random.default_rng({seed})", "n_blocks": int(starts.shape[1]),
                   "p_boot": f"min(1, 2*min(1+#(d*<=0), 1+#(d*>=0))/{n_resamples + 1})",
                   "t": "paired per-seed t, 95% interval t.ppf(0.975, n-1)*sd/sqrt(n), two-sided p, df n-1"},
        "views": views, "notes": pair["notes"],
    }


# ---------------------------------------------------------------- formatting


def f4(v, signed=False) -> str:
    if isnan(v):
        return "NaN"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


def fp(v) -> str:
    if isnan(v):
        return "NaN"
    return f"{v:.4f}" if v >= 1e-4 else f"{v:.1e}"


def ci(lo, hi) -> str:
    return "n/a" if isnan(lo) or isnan(hi) else f"[{lo:+.4f}, {hi:+.4f}]"


def md_table(hdr, rows) -> str:
    return "\n".join(["| " + " | ".join(hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def stats_table(res: dict) -> str:
    out = []
    for v, vr in res["views"].items():
        title = f"### {res['dataset']} {res['split']} ({v}): {res['x']} - {res['y']}, seeds {res['seeds']}"
        if v == "excl_selection":
            title += f" (val events outside the early-stopping subsample of {vr['n_selection']})"
        hdr = ["group", "events", res["x"], res["y"], "diff", "t 95%", "t p", "boot 95%", "boot p", "blocks"]
        rows = []
        for g, r in vr["groups"].items():
            if r["n_events"] == 0:
                rows.append([g, 0] + ["n/a"] * 7 + [r["n_blocks"]])
                continue
            rows.append([g, r["n_events"], f4(r["x_mrr"]), f4(r["y_mrr"]), f4(r["diff"], True),
                         ci(r["t_lo"], r["t_hi"]), fp(r["t_p"]), ci(r["boot_lo"], r["boot_hi"]), fp(r["boot_p"]),
                         f"{r['n_blocks']}{' (few)' if r['few_blocks'] else ''}"])
        out.append(title + "\n\n" + md_table(hdr, rows))
    notes = [f"- {n}" for n in res.get("notes", [])]
    for v, vr in res["views"].items():
        for g, r in vr["groups"].items():
            if r.get("t_note") and r["n_events"]:
                notes.append(f"- {v} {g}: {r['t_note']}")
    return "\n\n".join(out) + ("\n\n" + "\n".join(notes) if notes else "")


def dump(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def load_json(path) -> dict:
    d = json.loads(Path(path).read_text())
    d["_file"] = str(path)
    return d


# ---------------------------------------------------------------- Holm


def holm_adjust(p) -> np.ndarray:
    """Holm step-down adjusted p-values (input order kept)."""
    p = np.asarray(p, dtype=float)
    adj, run = np.empty(len(p)), 0.0
    for i, j in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    return adj


def holm(files, datasets=PRIMARY_DATASETS, groups=PRIMARY_GROUPS, not_run=(), alpha=ALPHA) -> dict:
    """Holm over the family datasets x groups (view 'all'). p per test = max(bootstrap p, t p), a NaN t p counting as
    1; a dataset in not_run gives p = 1 for its tests (family size unchanged)."""
    res = [load_json(f) for f in files]
    by_ds = {}
    for r in res:
        if r.get("kind") != "stats":
            raise CheckError(f"{r['_file']}: not a stats.py compare JSON")
        if r["dataset"] in by_ds:
            raise CheckError(f"two inputs for {r['dataset']}: {by_ds[r['dataset']]['_file']} and {r['_file']}")
        if r["dataset"] not in datasets:
            raise CheckError(f"{r['_file']}: dataset {r['dataset']} is not in the family {list(datasets)}")
        by_ds[r["dataset"]] = r
    comp = {(r["x"], r["y"], r["split"]) for r in res}
    if len(comp) > 1:
        raise CheckError(f"inputs compare different things: {sorted(comp)}")
    for d in not_run:
        if d in by_ds:
            raise CheckError(f"{d} is marked --not-run but has an input ({by_ds[d]['_file']})")
        if d not in datasets:
            raise CheckError(f"--not-run {d} is not in the family {list(datasets)}")
    missing = [d for d in datasets if d not in by_ds and d not in not_run]
    if missing:
        raise CheckError(f"no input for {missing}: pass their JSONs or mark them --not-run")
    tests, notes = [], []
    for d in datasets:
        for g in groups:
            t = {"dataset": d, "group": g, "not_run": d in not_run, "source": None, "n_seeds": None, "diff": None,
                 "boot_p": None, "t_p": None, "p": 1.0, "note": None}
            if d in not_run:
                t["note"] = "not run: p = 1"
            else:
                r = by_ds[d]
                gr = r["views"]["all"]["groups"][g]
                t.update(source=r["_file"], n_seeds=r["n_seeds"], n_events=gr["n_events"], diff=gr["diff"],
                         boot_p=gr["boot_p"], t_p=gr["t_p"])
                why = []
                bp, tp = gr["boot_p"], gr["t_p"]
                if isnan(tp):
                    why.append(f"t p NaN ({gr.get('t_note') or 'undefined'}) counts as 1")
                    tp = 1.0
                if isnan(bp):
                    why.append("bootstrap p NaN (empty group) counts as 1")
                    bp = 1.0
                t["p"] = max(bp, tp)
                t["note"] = "; ".join(why) or None
            tests.append(t)
    adj = holm_adjust([t["p"] for t in tests])
    for t, a in zip(tests, adj):
        t["p_holm"] = float(a)
        t["reject"] = bool(a < alpha)
    if not_run:
        notes.append(f"not run: {', '.join(not_run)} (tests count as p = 1; family size stays {len(tests)})")
    x, y, split = comp.pop() if comp else (None, None, None)
    return {"kind": "holm", "x": x, "y": y, "split": split, "view": "all", "alpha": alpha,
            "family": {"datasets": list(datasets), "groups": list(groups), "size": len(tests)},
            "not_run": list(not_run), "p_rule": "p = max(bootstrap p, t p); NaN t p -> 1; not run -> 1",
            "tests": tests, "notes": notes}


def holm_table(h: dict) -> str:
    hdr = ["dataset", "group", f"{h['x']} - {h['y']}", "boot p", "t p", "p = max", "Holm p", f"< {h['alpha']}", "note"]
    rows = []
    for t in h["tests"]:
        if t["not_run"]:
            rows.append([t["dataset"], t["group"], "not run", "-", "-", "1", fp(t["p_holm"]), "no", t["note"]])
        else:
            rows.append([t["dataset"], t["group"], f4(t["diff"], True), fp(t["boot_p"]), fp(t["t_p"]), fp(t["p"]),
                         fp(t["p_holm"]), "yes" if t["reject"] else "no", t["note"] or ""])
    return (f"### Holm ({h['split']}, family {' x '.join(['{' + ', '.join(h['family']['datasets']) + '}', '{' + ', '.join(h['family']['groups']) + '}'])}, "
            f"size {h['family']['size']}, alpha {h['alpha']})\n\n" + md_table(hdr, rows)
            + "".join(f"\n\n- {n}" for n in h["notes"]))


# ---------------------------------------------------------------- verdict


def excludes0(lo, hi) -> bool:
    return (not isnan(lo)) and (not isnan(hi)) and (lo > 0 or hi < 0)


def above0(lo) -> bool:
    return not isnan(lo) and lo > 0


def below0(hi) -> bool:
    return not isnan(hi) and hi < 0


def inside(lo, hi, eps=0.01) -> bool:
    return not isnan(lo) and not isnan(hi) and lo >= -eps and hi <= eps


def guard_of(ba: dict) -> tuple[bool, str]:
    """No loss above 0.01 on repeated pairs: both lower ends of B - A on repeated > -0.01; no repeated events: met."""
    r = ba["views"]["all"]["groups"]["repeated"]
    if r["n_events"] == 0:
        return True, "n/a (no repeated pairs)"
    ok = (not isnan(r["boot_lo"])) and (not isnan(r["t_lo"])) and r["boot_lo"] > -0.01 and r["t_lo"] > -0.01
    return ok, f"{'met' if ok else 'not met'} (boot lo {f4(r['boot_lo'], True)}, t lo {f4(r['t_lo'], True)})"


def label_test(r: dict, p_holm: float, guard_ok: bool, rl: dict | None, alpha=ALPHA) -> tuple[str, dict]:
    """HANDOFF.md section 4 decision rule for one primary test. r: the B - A group result; rl: the B - A_long group
    result (None if missing)."""
    a = not isnan(r["diff"]) and r["diff"] > 0
    b = excludes0(r["boot_lo"], r["boot_hi"]) and excludes0(r["t_lo"], r["t_hi"])
    c = not isnan(p_holm) and p_holm < alpha
    d = guard_ok
    e = rl is not None and above0(rl["boot_lo"]) and above0(rl["t_lo"])
    crit = {"a": a, "b": b, "c": c, "d": d, "e": e}
    if a and b and c and d and e:
        return "supported", crit
    if a and b and c:
        why = []
        if not d:
            why.append("guard fails (d)")
        if not e:
            why.append("no B - A_long result (e)" if rl is None else "fails compute matching (e)")
        return f"not robust: {', '.join(why)}", crit
    if below0(r["boot_hi"]) and below0(r["t_hi"]):
        return "worse", crit
    if inside(r["boot_lo"], r["boot_hi"]) and inside(r["t_lo"], r["t_hi"]):
        return "no effect", crit
    return "inconclusive", crit


def specificity(bd: dict | None) -> str:
    """B - D on a supported test (first rule that applies)."""
    if bd is None:
        return "unresolved (no B - D result)"
    if above0(bd["boot_lo"]) and above0(bd["t_lo"]):
        return "specific to JEPA"
    if inside(bd["boot_lo"], bd["boot_hi"]) and inside(bd["t_lo"], bd["t_hi"]):
        return "CPC gives the same gain"
    return "unresolved"


def by_dataset(files, role: str, split="test") -> dict:
    out = {}
    for f in files or []:
        r = load_json(f)
        if r.get("kind") != "stats" or r["split"] != split:
            raise CheckError(f"{f}: {role} needs a stats.py compare JSON on {split}")
        if r["dataset"] in out:
            raise CheckError(f"{role}: two inputs for {r['dataset']}")
        out[r["dataset"]] = r
    return out


def verdict(ba_files, ba_long_files, bd_files, holm_file, hnew_dataset="GoogleLocal", seeds_expected=5) -> dict:
    h = load_json(holm_file)
    if h.get("kind") != "holm":
        raise CheckError(f"{holm_file}: not a stats.py --holm JSON")
    split = h["split"] or "test"
    ba, bal, bd = (by_dataset(ba_files, "--ba", split), by_dataset(ba_long_files, "--ba-long", split),
                   by_dataset(bd_files, "--bd", split))
    notes = []
    for d, r in ba.items():
        if (r["x"], r["y"]) != (h["x"], h["y"]):
            raise CheckError(f"--ba {r['_file']} compares {r['x']} - {r['y']}, the Holm family {h['x']} - {h['y']}")
    for role, dd, want in (("--ba-long", bal, "A_long"), ("--bd", bd, "D_cpc_ft")):
        for d, r in dd.items():
            if r["x"] != h["x"]:
                raise CheckError(f"{role} {r['_file']}: x is {r['x']}, expected {h['x']}")
            if r["y"] != want:
                notes.append(f"{role} {d}: y is {r['y']} (expected {want})")
    rows, labels = [], {}
    for t in h["tests"]:
        d, g = t["dataset"], t["group"]
        row = {"dataset": d, "group": g, "p_holm": t["p_holm"], "p": t["p"]}
        if t["not_run"]:
            if d in ba:
                raise CheckError(f"{d} is 'not run' in {holm_file} but --ba has {ba[d]['_file']}")
            row.update(label="not run", not_run=True)
            rows.append(row)
            labels[(d, g)] = "not run"
            continue
        if d not in ba:
            raise CheckError(f"--ba has no input for {d} (in the Holm family)")
        r = ba[d]["views"]["all"]["groups"][g]
        for k in ("boot_p", "t_p"):
            if not ((isnan(r[k]) and isnan(t[k])) or r[k] == t[k]):
                raise CheckError(f"{d} {g}: {k} {r[k]} in {ba[d]['_file']} != {t[k]} in {holm_file}")
        if ba[d]["n_seeds"] < seeds_expected:
            notes.append(f"{d}: B - A over {ba[d]['n_seeds']} seeds (< {seeds_expected})")
        guard_ok, guard_txt = guard_of(ba[d])
        rl = bal[d]["views"]["all"]["groups"][g] if d in bal else None
        lab, crit = label_test(r, t["p_holm"], guard_ok, rl)
        row.update(not_run=False, n_events=r["n_events"], diff=r["diff"], boot_lo=r["boot_lo"], boot_hi=r["boot_hi"],
                   t_lo=r["t_lo"], t_hi=r["t_hi"], boot_p=r["boot_p"], t_p=r["t_p"], guard=guard_txt,
                   guard_ok=guard_ok, criteria=crit, label=lab,
                   a_long=None if rl is None else {k: rl[k] for k in ("diff", "boot_lo", "boot_hi", "t_lo", "t_hi")})
        if lab == "supported":
            rd = bd[d]["views"]["all"]["groups"][g] if d in bd else None
            row["jepa_specific"] = specificity(rd)
            row["b_minus_d"] = None if rd is None else {k: rd[k] for k in ("diff", "boot_lo", "boot_hi", "t_lo", "t_hi")}
        rows.append(row)
        labels[(d, g)] = lab
    # overall verdict
    gl_run = (hnew_dataset, "new") in labels and labels[(hnew_dataset, "new")] != "not run"
    h_new = labels.get((hnew_dataset, "new"), "not run") if gl_run else "not tested"
    low = {d: lab for (d, g), lab in labels.items() if g == "low_history"}
    low_sup = [d for d, lab in low.items() if lab == "supported"]
    low_worse = [d for d, lab in low.items() if lab == "worse"]
    h_low_ok = bool(low_sup) and not low_worse
    h_new_ok = h_new == "supported"
    n_ok = int(h_new_ok) + int(h_low_ok)
    hyp = "supported" if n_ok == 2 else "partly supported" if n_ok == 1 else "not supported"
    weak = {d: lab for (d, g), lab in labels.items() if g == "new" and d != hnew_dataset}
    if not gl_run:
        notes.append(f"5e not completed: {hnew_dataset}'s two primary tests are labelled 'not run' and count as p = 1 in "
                     f"the Holm family (size stays {len(h['tests'])}); H-new is not tested, so the hypothesis can be at "
                     "most partly supported. Wiki and uci new-pair labels are reported as weak evidence. Record this "
                     "under Deviations.")
    return {"kind": "verdict", "x": h["x"], "y": h["y"], "split": split, "holm_file": h["_file"], "tests": rows,
            "h_new": {"label": h_new, "dataset": hnew_dataset, "supported": h_new_ok, "weak_evidence": weak},
            "h_low": {"supported": h_low_ok, "supported_on": low_sup, "worse_on": low_worse, "labels": low},
            "hypothesis": hyp, "notes": notes}


def verdict_md(v: dict) -> str:
    hdr = ["dataset", "test", "B - A", "boot 95%", "t 95%", "boot p", "t p", "Holm p", "guard (repeated)",
           "B - A_long", "B - A_long boot 95%", "B - A_long t 95%", "label"]
    rows = []
    for r in v["tests"]:
        test = "H-new" if r["group"] == "new" else "H-low"
        if r["not_run"]:
            rows.append([r["dataset"], f"{test} ({r['group']})"] + ["-"] * 5 + [fp(r["p_holm"]), "-", "-", "-", "-",
                                                                            "not run"])
            continue
        al = r["a_long"]
        rows.append([r["dataset"], f"{test} ({r['group']})", f4(r["diff"], True), ci(r["boot_lo"], r["boot_hi"]),
                     ci(r["t_lo"], r["t_hi"]), fp(r["boot_p"]), fp(r["t_p"]), fp(r["p_holm"]), r["guard"],
                     "not run" if al is None else f4(al["diff"], True),
                     "-" if al is None else ci(al["boot_lo"], al["boot_hi"]),
                     "-" if al is None else ci(al["t_lo"], al["t_hi"]), r["label"]])
    out = ["### Verdict (pre-registered rule, HANDOFF.md section 4)", "", md_table(hdr, rows), ""]
    hn = v["h_new"]
    weak = ", ".join(f"{d}: {lab}" for d, lab in hn["weak_evidence"].items()) or "none"
    out.append(f"- **H-new** ({hn['dataset']} new pairs): **{hn['label']}**. Weak evidence: {weak}.")
    hl = v["h_low"]
    if hl["supported"]:
        out.append(f"- **H-low**: **supported** on {', '.join(hl['supported_on'])} (worse on none).")
    else:
        why = (f"worse on {', '.join(hl['worse_on'])}" if hl["worse_on"] else "supported on no dataset")
        out.append(f"- **H-low**: **not supported** ({why}; labels: "
                   + ", ".join(f"{d}: {lab}" for d, lab in hl["labels"].items()) + ").")
    out.append(f"- **Research hypothesis: {v['hypothesis']}.**")
    for r in v["tests"]:
        if r.get("label") == "supported":
            bd = r.get("b_minus_d")
            extra = "" if bd is None else f" (B - D {f4(bd['diff'], True)}, boot {ci(bd['boot_lo'], bd['boot_hi'])}, t {ci(bd['t_lo'], bd['t_hi'])})"
            out.append(f"- Specific to JEPA, {r['dataset']} {r['group']}: {r['jepa_specific']}{extra}.")
    for n in v["notes"]:
        out.append(f"- Note: {n}")
    return "\n".join(out)


# ---------------------------------------------------------------- main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dataset")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--x", help="setup X (e.g. B_jepa_ft)")
    ap.add_argument("--y", help="setup Y (e.g. A_scratch)")
    ap.add_argument("--logs", help="logs root (run_plan.py) for the single-commit check")
    ap.add_argument("--code-commit", help="the frozen code commit every run must have")
    ap.add_argument("--no-commit-check", action="store_true", help="skip the single-commit check (round-1 data)")
    ap.add_argument("--out", help="output JSON")
    ap.add_argument("--holm", nargs="+", metavar="FILE", help="Holm mode: stats JSONs, one per dataset")
    ap.add_argument("--family-datasets", nargs="+", default=PRIMARY_DATASETS)
    ap.add_argument("--family-groups", nargs="+", default=PRIMARY_GROUPS)
    ap.add_argument("--not-run", nargs="*", default=[], help="family datasets without results (p = 1)")
    ap.add_argument("--verdict", action="store_true", help="verdict mode (HANDOFF.md section 4)")
    ap.add_argument("--ba", nargs="+", metavar="FILE", help="verdict: B - A test JSONs")
    ap.add_argument("--ba-long", nargs="*", default=[], metavar="FILE", help="verdict: B - A_long test JSONs")
    ap.add_argument("--bd", nargs="*", default=[], metavar="FILE", help="verdict: B - D test JSONs")
    ap.add_argument("--holm-json", help="verdict: the --holm output")
    ap.add_argument("--hnew-dataset", default="GoogleLocal")
    ap.add_argument("--md", help="also write the markdown table here")
    args = ap.parse_args(argv)
    try:
        if args.holm:
            res = holm(args.holm, args.family_datasets, args.family_groups, args.not_run)
            md = holm_table(res)
        elif args.verdict:
            if not args.holm_json:
                ap.error("--verdict needs --holm-json")
            res = verdict(args.ba or [], args.ba_long, args.bd, args.holm_json, args.hnew_dataset)
            md = verdict_md(res)
        else:
            if not (args.dataset and args.x and args.y):
                ap.error("compare needs --dataset, --x and --y")
            pair = load_pair(args.runs, args.dataset, args.split, args.x, args.y, args.logs, args.code_commit,
                             check_commit=not args.no_commit_check)
            res = compare(pair)
            md = stats_table(res)
    except CheckError as e:
        sys.exit(f"stats.py: error: {e}")
    print(md)
    if args.out:
        dump(res, args.out)
        print(f"\nwrote {args.out}")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(md + "\n")


if __name__ == "__main__":
    main()
