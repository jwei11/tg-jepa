"""Aggregate runs/<dataset>/<setup>/seed*/metrics.json into markdown tables.

Test MRR per setup x {overall, repeated, new, low-history}: mean +- 95% CI
(Student t-interval over seeds). With a single seed the value is printed alone.
--delta B_jepa_ft C_jepa_frozen --ref A_scratch adds paired per-seed test-MRR differences
(mean ± 95% t-CI over the seeds present in both; one common seed: the difference alone).
Seed dirs not named seed<int> are skipped. Rows are flagged (!T/!I/!S, legend under the table)
for runs stopped by the time budget, fine-tuned from an incomplete pretraining checkpoint, or
fine-tuned from a different pretrain seed; differing seed sets in --delta are warned about, and so is a setup with
no seed in common with --ref (also when either side has no run with the split; the warning is printed even when no
delta row is left). A warning is also printed when no run at all has the requested --split.

--split: test (default; the primary result), val (the full val split, which contains the early-stopping subsample),
or val_excl_sel (val events outside the early-stopping subsample, train.val_max_events; written by trained runs of
this round only: EdgeBank and round-1 runs lack it; its "full split" column is NO by construction).
--no-table prints only the --delta tables and warnings (used by scripts/collect_report.py).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

COLS = [("mrr", "overall"), ("mrr_repeated", "repeated"), ("mrr_new", "new"), ("mrr_low_history", "low-history")]


def t_crit(df: int) -> float:
    try:
        from scipy import stats

        return float(stats.t.ppf(0.975, df))
    except ImportError:  # small table, two-sided 95%
        table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
        return table.get(df, 1.96)


def fmt(vals) -> str:
    vals = np.asarray([v for v in vals if v is not None and not math.isnan(v)], dtype=float)
    if vals.size == 0:
        return "-"
    if vals.size == 1:
        return f"{vals[0]:.4f}"
    m = vals.mean()
    h = t_crit(vals.size - 1) * vals.std(ddof=1) / math.sqrt(vals.size)
    return f"{m:.4f} ± {h:.4f}"


FLAGS = {
    "T": "stopped by the wall-clock time budget (train.max_minutes)",
    "I": "fine-tuned from an incomplete pretraining checkpoint",
    "S": "pretrain seed differs from the run's seed",
}


def seed_of(sd: Path):
    """int seed of a seed<k> dir, or None for anything else (e.g. seed0_old: skipped)."""
    suf = sd.name[4:]
    return int(suf) if suf.isdigit() else None


def load_runs(setup_dir: Path, split: str) -> dict:
    """seed number -> full metrics dict, for every seed<k> dir with that split evaluated."""
    out = {}
    for sd in setup_dir.glob("seed*"):
        k = seed_of(sd)
        f = sd / "metrics.json"
        if k is None or not f.exists():
            continue
        m = json.loads(f.read_text())
        if split in m:
            out[k] = m
    return dict(sorted(out.items()))


def run_flags(m: dict) -> str:
    """Flag letters (see FLAGS) for one run's metrics; missing keys (older runs) flag nothing."""
    f = ""
    if m.get("stopped_by_time_budget"):
        f += "T"
    if "pretrain_completed" in m and m["pretrain_completed"] is not True:
        f += "I"
    if m.get("pretrain_seed") is not None and m["pretrain_seed"] != m.get("seed"):
        f += "S"
    return f


def seeds_str(seeds) -> str:
    return f"{len(seeds)} ({','.join(str(k) for k in seeds)})"


def seeds_or_none(name: str, runs: dict, split: str) -> str:
    return f"{name}: seeds {sorted(runs)}" if runs else f"{name}: no run with split '{split}'"


def delta_table(ds_dir: Path, setups, ref: str, split: str) -> None:
    """Paired per-seed differences (setup - ref), mean ± 95% t-interval over common seeds."""
    ref_m = load_runs(ds_dir / ref, split)
    rows, warns = [], []
    for s in setups:
        m = load_runs(ds_dir / s, split)
        common = sorted(set(m) & set(ref_m))
        if not common:
            warns.append(f"WARNING: {s} vs {ref}: no seeds in common, no delta row "
                         f"({seeds_or_none(s, m, split)}; {seeds_or_none(ref, ref_m, split)})")
            continue
        if set(m) != set(ref_m):
            warns.append(
                f"WARNING: {s} vs {ref}: seed sets differ; dropped from {s}: {sorted(set(m) - set(ref_m)) or 'none'}, "
                f"dropped from {ref}: {sorted(set(ref_m) - set(m)) or 'none'}"
            )
        cells = [fmt([m[k][split][c] - ref_m[k][split][c] for k in common]) for c, _ in COLS]
        rows.append([f"{s} - {ref}", seeds_str(common)] + cells)
    if not rows and not warns:
        return
    print(f"\n### {ds_dir.name}: paired {split} MRR difference vs {ref} (mean ± 95% t-CI over common seeds)\n")
    if rows:
        hdr = ["setup - ref", "n (seeds)"] + [c for _, c in COLS]
        print("| " + " | ".join(hdr) + " |")
        print("|" + "|".join("---" for _ in hdr) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")
    else:
        print(f"no setup has a seed in common with {ref}")
    for w in warns:
        print("\n" + w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", default="test",
                    help="test | val | val_excl_sel (val events outside the early-stopping subsample)")
    ap.add_argument("--delta", nargs="*", default=[], help="setups to compare against --ref with paired per-seed deltas")
    ap.add_argument("--ref", default="A_scratch")
    ap.add_argument("--no-table", action="store_true", help="print only the --delta tables and warnings")
    args = ap.parse_args()
    root = Path(args.runs)
    if not root.exists():
        print(f"no runs under {root}")
        return
    any_rows = False
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        rows, flagged = [], []
        for setup_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            runs = load_runs(setup_dir, args.split)
            if not runs:
                continue
            ms = list(runs.values())
            res = [m[args.split] for m in ms]
            cells = [fmt([r.get(k) for r in res]) for k, _ in COLS]
            sizes = res[0]
            size_str = f"{sizes['n']} / {sizes['n_repeated']} / {sizes['n_new']} / {sizes['n_low_history']}"
            full = all(r.get("full_split", True) for r in res)
            epochs = ",".join(str(m.get("epochs_run", "?")) for m in ms)
            flags = {k: run_flags(m) for k, m in runs.items()}
            name = setup_dir.name
            letters = "".join(c for c in FLAGS if any(c in f for f in flags.values()))
            if letters:
                name += f" (!{letters})"
                flagged.append((setup_dir.name, flags))
            rows.append([name, seeds_str(list(runs))] + cells + [size_str, epochs, "yes" if full else "NO"])
        if not rows:
            continue
        any_rows = True
        if args.no_table:
            flagged = []
        else:
            print(f"\n### {ds_dir.name} ({args.split} MRR)\n")
            hdr = ["setup", "n (seeds)"] + [c for _, c in COLS] + ["events (all/rep/new/low)", "epochs", "full split"]
            print("| " + " | ".join(hdr) + " |")
            print("|" + "|".join("---" for _ in hdr) + "|")
            for r in rows:
                print("| " + " | ".join(r) + " |")
        if flagged:
            print()
            for setup, flags in flagged:
                for c, desc in FLAGS.items():
                    seeds = [k for k, f in flags.items() if c in f]
                    if seeds:
                        print(f"WARNING (!{c}) {setup}: {desc} -- seeds {','.join(map(str, seeds))}")
        if args.delta:
            delta_table(ds_dir, args.delta, args.ref, args.split)
    if not any_rows:
        print(f"\nWARNING: no run under {root} has split '{args.split}' in its metrics.json")


if __name__ == "__main__":
    main()
