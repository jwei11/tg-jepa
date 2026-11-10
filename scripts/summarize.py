"""Aggregate runs/<dataset>/<setup>/seed*/metrics.json into markdown tables.

Test MRR per setup x {overall, repeated, new, low-history}: mean +- 95% CI
(Student t-interval over seeds). With a single seed the value is printed alone.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    root = Path(args.runs)
    if not root.exists():
        print(f"no runs under {root}")
        return
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        rows = []
        for setup_dir in sorted(p for p in ds_dir.iterdir() if p.is_dir()):
            ms = []
            for sd in sorted(setup_dir.glob("seed*")):
                f = sd / "metrics.json"
                if f.exists():
                    m = json.loads(f.read_text())
                    if args.split in m:
                        ms.append(m)
            if not ms:
                continue
            res = [m[args.split] for m in ms]
            cells = [fmt([r.get(k) for r in res]) for k, _ in COLS]
            sizes = res[0]
            size_str = f"{sizes['n']} / {sizes['n_repeated']} / {sizes['n_new']} / {sizes['n_low_history']}"
            full = all(r.get("full_split", True) for r in res)
            epochs = ",".join(str(m.get("epochs_run", "?")) for m in ms)
            rows.append([setup_dir.name, str(len(ms))] + cells + [size_str, epochs, "yes" if full else "NO"])
        if not rows:
            continue
        print(f"\n### {ds_dir.name} ({args.split} MRR)\n")
        hdr = ["setup", "n seeds"] + [c for _, c in COLS] + ["events (all/rep/new/low)", "epochs", "full split"]
        print("| " + " | ".join(hdr) + " |")
        print("|" + "|".join("---" for _ in hdr) + "|")
        for r in rows:
            print("| " + " | ".join(r) + " |")


if __name__ == "__main__":
    main()
