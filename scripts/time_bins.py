"""Time-binned X - Y (HANDOFF.md section 3.2 item 5). Exploratory. CPU only.

python scripts/time_bins.py --runs runs --dataset tgbl-wiki-v2 --split test --x B_jepa_ft --y A_scratch \\
    --logs logs --code-commit <frozen commit> --out stats/tgbl-wiki-v2_test_bins_B_jepa_ft-A_scratch.json
(round-1 data: --no-commit-check)

The split's events, in time order, are cut into --bins equal-count bins (np.array_split of the event positions; bin
time ranges from groups_<split>.npz "t" when present). Per bin and group (overall, repeated, new, low_history): the
full-sample X - Y, the paired per-seed t-interval and the paired circular block bootstrap of scripts/stats.py
(10,000 resamples, blocks of 500 events, circular within the bin), with one np.random.default_rng(0) used for the
bins in order. Bins are numbered 1..n in tables and figures ("bin" in the JSON is 0-based). A bin with fewer than 3
blocks is flagged few_blocks. Runs are loaded and checked exactly as in stats.py (common seeds, identical events and
groups, metrics.json values, single-commit check).

val: only events outside the early-stopping subsample (train.val_max_events) are used: the bins are cut on the full
val timeline and the subsample is filtered out inside each bin (as stats.py's excl_selection view). This needs trained
runs on both sides (EdgeBank has no selection).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load_stats():
    spec = importlib.util.spec_from_file_location("tgjepa_stats_script", Path(__file__).resolve().with_name("stats.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load_stats()


def time_bins(pair: dict, n_bins: int = 10, n_resamples: int = st.N_RESAMPLES, block: int = st.BLOCK,
              seed: int = st.BOOT_SEED) -> dict:
    n = pair["rr_x"].shape[1]
    views = st.views_of(pair)
    if pair["split"] == "val":
        if "excl_selection" not in views:
            raise st.CheckError("val time bins use only events outside the early-stopping subsample, but these runs "
                                "have no selection (not trained runs on both sides)")
        view, masks = "excl_selection", views["excl_selection"]
    else:
        view, masks = "all", views["all"]
    if n < n_bins:
        raise st.CheckError(f"{n} events cannot fill {n_bins} bins")
    rng = np.random.default_rng(seed)
    bins = []
    for b, pos in enumerate(np.array_split(np.arange(n), n_bins)):
        lo, hi = int(pos[0]), int(pos[-1]) + 1
        starts = st.block_starts(hi - lo, rng, n_resamples, block)
        seg = {g: m[lo:hi] for g, m in masks.items()}
        res = st.analyze(pair["rr_x"][:, lo:hi], pair["rr_y"][:, lo:hi], seg, starts, block)
        t = pair["t"]
        bins.append({"bin": b, "pos_lo": lo, "pos_hi": hi, "n_events_bin": hi - lo,
                     "event_idx_lo": int(pair["event_idx"][lo]), "event_idx_hi": int(pair["event_idx"][hi - 1]),
                     "t_lo": None if t is None else int(t[lo:hi].min()), "t_hi": None if t is None else int(t[lo:hi].max()),
                     "n_selection_excluded": None if view == "all" else int(pair["selection"][lo:hi].sum()),
                     "groups": res})
    notes = list(pair["notes"]) + ["exploratory"]
    if view == "excl_selection":
        notes.append(f"val: only events outside the early-stopping subsample ({int(pair['selection'].sum())} events "
                     "excluded); bins cut on the full val timeline")
    if pair["t"] is None:
        notes.append("no 't' in groups npz: bins are given as event positions / event_idx ranges")
    return {"kind": "time_bins", "dataset": pair["dataset"], "split": pair["split"], "x": pair["x"], "y": pair["y"],
            "view": view, "n_bins": n_bins, "seeds": pair["seeds"], "n_seeds": len(pair["seeds"]),
            "run_dirs": pair["run_dirs"], "code_commits": pair["code_commits"], "commit_check": pair["commit_check"],
            "n_split_events": int(n), "time_order": pair["time_order"],
            "method": {"bootstrap": "paired circular block bootstrap within each bin (scripts/stats.py)",
                       "n_resamples": n_resamples, "block": block,
                       "rng": f"one np.random.default_rng({seed}) for the bins in order"},
            "bins": bins, "notes": notes}


def bins_table(res: dict) -> str:
    out = []
    head = (f"### {res['dataset']} {res['split']}: {res['x']} - {res['y']} per time bin "
            f"({res['n_bins']} equal-count bins, seeds {res['seeds']}; exploratory)")
    if res["view"] == "excl_selection":
        head += "\n\nval: only events outside the early-stopping subsample."
    out.append(head)
    for g in st.GROUPS:
        hdr = ["bin", "group events", "time range" if res["bins"][0]["t_lo"] is not None else "event_idx range",
               res["x"], res["y"], "diff", "boot 95%", "boot p", "t 95%", "blocks"]
        rows = []
        for b in res["bins"]:
            r = b["groups"][g]
            rng = (f"{b['t_lo']}–{b['t_hi']}" if b["t_lo"] is not None else f"{b['event_idx_lo']}–{b['event_idx_hi']}")
            blocks = f"{r['n_blocks']}{' (few)' if r['few_blocks'] else ''}"
            if r["n_events"] == 0:
                rows.append([b["bin"] + 1, 0, rng] + ["n/a"] * 6 + [blocks])
                continue
            rows.append([b["bin"] + 1, r["n_events"], rng, st.f4(r["x_mrr"]), st.f4(r["y_mrr"]), st.f4(r["diff"], True),
                         st.ci(r["boot_lo"], r["boot_hi"]), st.fp(r["boot_p"]), st.ci(r["t_lo"], r["t_hi"]), blocks])
        out.append(f"#### {g}\n\n" + st.md_table(hdr, rows))
    return "\n\n".join(out) + "".join(f"\n\n- {n}" for n in res["notes"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--x", default="B_jepa_ft")
    ap.add_argument("--y", default="A_scratch")
    ap.add_argument("--bins", type=int, default=10)
    ap.add_argument("--logs")
    ap.add_argument("--code-commit")
    ap.add_argument("--no-commit-check", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        pair = st.load_pair(args.runs, args.dataset, args.split, args.x, args.y, args.logs, args.code_commit,
                            check_commit=not args.no_commit_check)
        res = time_bins(pair, args.bins)
    except st.CheckError as e:
        sys.exit(f"time_bins.py: error: {e}")
    print(bins_table(res))
    if args.out:
        st.dump(res, args.out)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
