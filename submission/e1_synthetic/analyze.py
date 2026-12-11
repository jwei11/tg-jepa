"""Aggregate E1 runs: mean and 95% t-interval over seeds; plot MRR vs k."""
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["oracle_mean", "jepa", "cpc", "wta8"]
LABEL = {"oracle_mean": "analytic: mean-direction predictor", "jepa": "JEPA (1 - cos)",
         "cpc": "CPC (InfoNCE, tau=0.1)", "wta8": "WTA, 8 heads (max cos)"}
STYLE = {"oracle_mean": dict(color="#9a9a9a", ls="--", marker=None),
         "jepa": dict(color="#0b1f4b", ls="-", marker="o"),
         "cpc": dict(color="#e0115f", ls="-", marker="s"),
         "wta8": dict(color="#6b6b6b", ls="-", marker="^")}


def ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)


def main():
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "results_*.json")))
    runs, cfgs = [], []
    for f in files:
        d = json.load(open(f))
        runs += d["runs"]
        cfgs.append(d["config"])
    geoms = sorted({r["geom"] for r in runs}, key=lambda g: ["iid", "hub"].index(g))
    ks = sorted({r["k"] for r in runs})
    summary = {}
    for g in geoms:
        for k in ks:
            rs = [r for r in runs if r["geom"] == g and r["k"] == k]
            for a in ARMS:
                for met in ["mrr_filtered", "mrr_unfiltered", "cos_true", "cos_neg"]:
                    m, h = ci([r[a][met] for r in rs])
                    summary.setdefault(g, {}).setdefault(str(k), {}).setdefault(a, {})[met] = {
                        "mean": m, "ci95_half": h, "n": len(rs)}
    cfg = dict(cfgs[0]); cfg["GEOMS"] = geoms
    out = {"config": cfg, "files": [os.path.basename(f) for f in files], "summary": summary, "runs": runs}
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, len(geoms), figsize=(5.2 * len(geoms), 3.9), sharey=True)
    axes = axes if len(geoms) > 1 else [axes]
    titles = {"iid": "iid targets (near-orthogonal futures)", "hub": "hub targets (some nodes 'typical')"}
    for ax, g in zip(axes, geoms):
        for a in ARMS:
            m = [summary[g][str(k)][a]["mrr_filtered"]["mean"] for k in ks]
            h = [summary[g][str(k)][a]["mrr_filtered"]["ci95_half"] for k in ks]
            st = STYLE[a]
            ax.errorbar(ks, m, yerr=h, color=st["color"], ls=st["ls"], marker=st["marker"], ms=4, lw=1.6,
                        capsize=3, label=LABEL[a])
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("k = number of equally plausible next partners")
        ax.set_title(titles[g], fontsize=10, color="#0b1f4b", loc="left")
        ax.set_ylim(0, 1.03)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    axes[0].set_ylabel("MRR (true vs 100 random negatives)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("E1: ranking the true partner as the future gets more uncertain (mean, 95% t-CI, 5 seeds)",
                 fontsize=10.5, color="#0b1f4b", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "e1_mrr_vs_k.png"), dpi=180)

    for g in geoms:
        print(f"\n== {g} (filtered MRR, mean +- 95% half-width) ==")
        print("k     " + "  ".join(f"{a:>17s}" for a in ARMS))
        for k in ks:
            print(f"{k:<5d} " + "  ".join(
                f"{summary[g][str(k)][a]['mrr_filtered']['mean']:.3f} +- {summary[g][str(k)][a]['mrr_filtered']['ci95_half']:.3f}"
                for a in ARMS))


if __name__ == "__main__":
    main()
