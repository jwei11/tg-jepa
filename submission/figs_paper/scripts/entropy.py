"""Adapted from the final plotting command in submission/codex2/entropyfig/log.txt.

Bin means come from the saved analysis JSON. Interval endpoints below were
recomputed with the logged analysis on the original aligned scores (seeds 5–9).
The original run's NUMBERS.md records their rounded values and input paths.
"""
import json

import sys
from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG_DIR))
from paper_style import COLORS, FULL_WIDTH, apply, panel_label, save

apply()
# Arial supplies separate regular and bold faces for the panel labels on macOS.
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["savefig.bbox"] = None  # Preserve the specified paper width on export.

SUBMISSION = FIG_DIR.parent

INTERVALS = {
    "tgbl-wiki-v2": {
        "Q2": (0.030885656141150478, 0.18406540921538783),
        "Q3": (-0.007665321267437783, 0.13653199060725696),
        "Q4": (-0.024913277729510096, 0.06546186052256042),
        "Q5": (-0.049046426656837706, 0.03620917989902333),
    },
    "tgbl-uci": {
        "Q1": (-0.014866879707462591, 0.01418145606344199),
        "Q2": (-0.014228088458185404, 0.01829227576174025),
        "Q3": (-0.016666748221168287, 0.03293961180200646),
        "Q4": (-0.009720832652504252, 0.008768745476016289),
        "Q5": (-0.031732422101667435, 0.007507154471568625),
    },
}


def main():
    results = json.loads((SUBMISSION / "claim2_entropy/results/claim2_entropy.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.55), sharey=True)
    fig.subplots_adjust(left=.105, right=.98, top=.87, bottom=.23, wspace=.18)
    names = {"tgbl-wiki-v2": "Wikipedia", "tgbl-uci": "UC Irvine"}
    for ax, result, letter in zip(axes, results["results"], "ab"):
        dataset = result["dataset"]
        saved = result["splits"]["test"]["entropy"]["train"]
        ax.axhline(0, color="#999", lw=.6)
        ax.set_xlim(.5, 5.5)
        ax.set_ylim(-.065, .205)
        ax.set_xticks(range(1, 6), [f"Q{i}" for i in range(1, 6)])
        ax.set(xlabel=f"Training-neighbor entropy quintile ({names[dataset]})",
               yticks=[-.05, 0, .05, .10, .15, .20])
        for j, row in enumerate(saved["table"][:-1], start=1):
            if row["n"] == 0:
                ax.annotate("Empty", (j, 0), xytext=(0, 5), textcoords="offset points",
                            ha="center", fontsize=7.5)
                continue
            mean = row["B_minus_A"]
            lo, hi = INTERVALS[dataset][row["bin"]]
            ax.errorbar(j, mean, yerr=[[mean-lo], [hi-mean]], fmt="o",
                        color=COLORS["jepa"], elinewidth=.8, capthick=.8, mew=.8)
        slope = f"{saved['slope']['estimate']:.4f}".replace("-", "−")
        ax.text(.99, .94, f"Slope {slope} MRR/nat", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5)
        panel_label(ax, letter, x=0, y=1.02)
    axes[0].set_ylabel("Δ test MRR (JEPA − scratch)")
    save(fig, str(FIG_DIR / "fig_entropy"))


if __name__ == "__main__":
    main()
