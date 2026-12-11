"""Results of the Colab follow-ups (FOLLOWUPS.md sections 3-4): every comparison, labelled by the fixed rule.

python scripts/followups_report.py [--runs runs_colab] [--logs logs] [--stats-dir stats_colab] [--out docs/followups_results.md]

For each comparison of FOLLOWUPS.md section 3 and each split (test; val), runs scripts/stats.py (single-commit check
at the follow-up code commit) unless its JSON already exists (--recompute to redo), then writes one markdown file:
per comparison and group the difference, the per-seed t and block-bootstrap 95% intervals, and the label of section 4
(test; val "excl_selection" beside it); the F2 collapse table; the F0 side-by-side with round 2. A comparison whose
runs are missing is listed as "not available" with the reason (stopping rule, section 1).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
W, U, G = "tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"
GROUPS = {W: ["overall", "repeated", "new", "low_history"], U: ["overall", "repeated", "new", "low_history"],
          G: ["overall", "low_history"]}
EPS = 0.01

# FOLLOWUPS.md section 3, in order: (id, dataset, X, Y)
COMPARISONS = (
    [("F0", ds, "B_jepa_ft", "A_scratch") for ds in (W, U)]
    + [("F1", W, "B_jepa_ft_frac10_min50", "A_scratch_frac10_min50")]
    + [("F2", ds, "B_jepa_ft_var01", y) for ds in (U, W) for y in ("A_scratch", "B_jepa_ft")]
    + [("F3", W, f"B_jepa_ft_{v}", y) for v in ("pt60", "h1", "predmlp") for y in ("A_scratch", "B_jepa_ft")]
    + [("F4", W, "B_jepa_ft_ema", y) for y in ("A_scratch", "B_jepa_ft")]
    + [("F5a", W, "A_scratch_paths", "A_scratch")]
    + [("F5b", G, x, y) for x, y in (("A_scratch_paths", "A_scratch"), ("D_cpc_ft_paths", "D_cpc_ft"),
                                     ("D_cpc_ft_paths", "A_scratch_paths"), ("D_cpc_ft", "A_scratch"))]
)

# Round-2 test MRR means (docs/final_report.md section 6.2; Sherlock), for the F0 side-by-side only
ROUND2 = {
    (W, "A_scratch"): {"overall": 0.4432, "repeated": 0.4850, "new": 0.0970, "low_history": 0.2407},
    (W, "B_jepa_ft"): {"overall": 0.4935, "repeated": 0.5427, "new": 0.0861, "low_history": 0.2640},
    (U, "A_scratch"): {"overall": 0.2301, "repeated": 0.2899, "new": 0.0815, "low_history": 0.1739},
    (U, "B_jepa_ft"): {"overall": 0.2268, "repeated": 0.2852, "new": 0.0819, "low_history": 0.1663},
    (G, "A_scratch"): {"overall": 0.4215, "low_history": 0.2722},
    (G, "D_cpc_ft"): {"overall": 0.4373, "low_history": 0.3061},
}


def label(g: dict, n_seeds: int) -> str:
    """FOLLOWUPS.md section 4 for one group of a stats.py view."""
    if n_seeds < 3:
        return "pilot"
    lo = [g.get("t_lo"), g.get("boot_lo")]
    hi = [g.get("t_hi"), g.get("boot_hi")]
    if any(x is None or (isinstance(x, float) and math.isnan(x)) for x in lo + hi):
        return "inconclusive"
    if min(lo) > 0:
        return "better"
    if max(hi) < 0:
        return "worse"
    if min(lo) >= -EPS and max(hi) <= EPS:
        return "no effect"
    return "inconclusive"


def frozen_code_commit() -> str:
    spec = importlib.util.spec_from_file_location("sweep_plan_script", REPO / "scripts" / "sweep_plan.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    return sp.frozen_code_commit(REPO)


def run_stats(args, ds, split, x, y, commit) -> tuple[dict | None, str]:
    out = Path(args.stats_dir) / f"{ds}_{split}_{x}_vs_{y}.json"
    if args.recompute or not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, str(REPO / "scripts" / "stats.py"), "--runs", args.runs, "--dataset", ds,
                            "--split", split, "--x", x, "--y", y, "--logs", args.logs, "--code-commit", commit,
                            "--out", str(out)], capture_output=True, text=True, cwd=REPO)
        if r.returncode != 0:
            msg = (r.stderr.strip() or r.stdout.strip()).splitlines()
            return None, msg[-1] if msg else f"stats.py exit {r.returncode}"
    return json.loads(out.read_text()), ""


def fmt(v, nd=4):
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:+.{nd}f}"


def mean_mrr(runs: Path, ds: str, setup: str, group: str):
    vals = []
    for m in sorted((runs / ds / setup).glob("seed*/metrics.json")):
        t = json.loads(m.read_text()).get("test") or {}
        key = "mrr" if group == "overall" else f"mrr_{group}"
        if key in t:
            vals.append(t[key])
    return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)


def collapse_rows(runs: Path):
    rows = []
    for ds in (U, W):
        for setup in ("pretrain_jepa", "pretrain_jepa_var01"):
            for m in sorted((runs / ds / setup).glob("seed*/metrics.json")):
                d = json.loads(m.read_text())
                if not d.get("epochs"):
                    continue
                e, i = d["epochs"][-1], d.get("init_probe") or {}
                rows.append((ds, setup, m.parent.name, i.get("ctx_rankme"), e.get("ctx_rankme"), e.get("ctx_std"),
                             e.get("ctx_mean_cos"), e.get("tgt_rankme"), e.get("epoch")))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_colab")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--stats-dir", default="stats_colab")
    ap.add_argument("--out", default="docs/followups_results.md")
    ap.add_argument("--code-commit", default=None, help="default: the last commit touching run_plan.py's CODE_PATHS")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args(argv)
    commit = args.code_commit or frozen_code_commit()
    L = ["# TG-JEPA Colab follow-ups: results (exploratory; FOLLOWUPS.md)", "",
         f"Code commit `{commit}`. Labels (FOLLOWUPS.md section 4, test): better / worse = both 95% intervals above / "
         f"below 0; no effect = both inside ±{EPS}; inconclusive otherwise; pilot = fewer than 3 seeds. Val = events "
         "outside the early-stopping subsample. Each cell: diff, t[lo, hi], boot[lo, hi]. No multiplicity "
         f"correction ({len(COMPARISONS)} comparisons).", ""]
    for cid, ds, x, y in COMPARISONS:
        L.append(f"## {cid}: {x} − {y} ({ds})")
        test, why = run_stats(args, ds, "test", x, y, commit)
        if test is None:
            L += ["", f"not available: {why}", ""]
            continue
        val, vwhy = run_stats(args, ds, "val", x, y, commit)
        n = test["n_seeds"]
        L += ["", f"Seeds: {test['seeds']} ({n}).", "",
              "| group | test diff | test t | test boot | **test label** | val diff | val label |", "|---|---|---|---|---|---|---|"]
        for gname in GROUPS[ds]:
            g = test["views"]["all"]["groups"].get(gname) or {}
            vg = ((val or {}).get("views", {}).get("excl_selection") or (val or {}).get("views", {}).get("all") or {}) \
                .get("groups", {}).get(gname) or {}
            L.append(f"| {gname} | {fmt(g.get('diff'))} | [{fmt(g.get('t_lo'))}, {fmt(g.get('t_hi'))}] | "
                     f"[{fmt(g.get('boot_lo'))}, {fmt(g.get('boot_hi'))}] | **{label(g, n) if g else '–'}** | "
                     f"{fmt(vg.get('diff'))} | {label(vg, n) if vg else (vwhy or '–')} |")
        L.append("")
    runs = Path(args.runs)
    L += ["## F0: Colab vs round 2 (test MRR means, descriptive; never paired)", "",
          "| dataset | setup | group | Colab (seeds) | round 2 |", "|---|---|---|---|---|"]
    for (ds, setup), r2 in ROUND2.items():
        for gname, v2 in r2.items():
            m, k = mean_mrr(runs, ds, setup, gname)
            L.append(f"| {ds} | {setup} | {gname} | {'–' if m is None else f'{m:.4f} ({k})'} | {v2:.4f} |")
    L += ["", "## F2: collapse metrics at the last pretraining epoch", "",
          "| dataset | setup | seed | ctx RankMe start | ctx RankMe end | per-dim std | mean cos | target RankMe | epoch |",
          "|---|---|---|---|---|---|---|---|---|"]
    for row in collapse_rows(runs):
        ds, setup, seed, *vals = row
        L.append(f"| {ds} | {setup} | {seed} | " + " | ".join("–" if v is None else (f"{v:.3f}" if isinstance(v, float)
                                                                                        else str(v)) for v in vals) + " |")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
