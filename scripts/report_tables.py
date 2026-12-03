"""Markdown tables for docs/final_report.md from the stats.py JSONs in docs/stats/ (CPU only, no recomputation).

python scripts/report_tables.py --stats docs/stats > docs/final_report_secondary.md

Prints, for every comparison X - Y found (test split, all events): the full-sample difference per group with the
per-seed 95% t-interval and the event-level block-bootstrap 95% interval, and whether both intervals exclude 0.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

GROUPS = ["overall", "repeated", "new", "low_history"]
DATASETS = ["tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"]
ORDER = [
    ("B_jepa_ft", "A_scratch"), ("B_jepa_ft", "A_long"), ("B_jepa_ft", "D_cpc_ft"), ("D_cpc_ft", "A_scratch"),
    ("D_cpc_ft", "A_long"), ("C_jepa_frozen", "A_scratch"), ("B_jepa_ft_frac10", "A_scratch_frac10"),
    ("D_cpc_ft_frac10", "A_scratch_frac10"), ("B_jepa_ft_pairfeats", "A_scratch_pairfeats"),
    ("C_jepa_frozen_pairfeats", "A_scratch_pairfeats"),
]


def cell(r: dict | None) -> str:
    if not r or not r.get("n_events"):
        return "n/a"
    both = (r["t_lo"] > 0 and r["boot_lo"] > 0) or (r["t_hi"] < 0 and r["boot_hi"] < 0)
    s = f"{r['diff']:+.4f} t[{r['t_lo']:+.4f}, {r['t_hi']:+.4f}] b[{r['boot_lo']:+.4f}, {r['boot_hi']:+.4f}]"
    return f"**{s}**" if both else s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="docs/stats")
    ap.add_argument("--split", default="test")
    ap.add_argument("--view", default="all")
    a = ap.parse_args()
    print(f"Differences X - Y on {a.split} ({a.view} events): full-sample difference, t = per-seed paired 95% t-interval, "
          "b = paired circular block-bootstrap 95% interval (blocks of 500 events). **Bold**: both intervals exclude 0.\n")
    for ds in DATASETS:
        rows = []
        for x, y in ORDER:
            f = Path(a.stats) / f"{ds}_{a.split}_{x}_vs_{y}.json"
            if not f.exists():
                continue
            d = json.load(open(f))
            v = d["views"].get(a.view)
            if v is None:
                continue
            rows.append(f"| {x} - {y} | {d['n_seeds']} | " + " | ".join(cell(v["groups"].get(g)) for g in GROUPS) + " |")
        if rows:
            print(f"**{ds}**\n\n| comparison | seeds | overall | repeated | new | low-history |\n|---|---|---|---|---|---|")
            print("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
