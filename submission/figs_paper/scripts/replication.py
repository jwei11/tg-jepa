"""Paired JEPA gains and cohort intervals from the original replication figure."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG_DIR))
from paper_style import COLORS, FULL_WIDTH, apply, panel_label, save

apply()
# Arial supplies separate regular and bold faces for the panel labels on macOS.
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["savefig.bbox"] = None  # Preserve the specified paper width on export.

SUBMISSION = FIG_DIR.parent


def main():
    rows = {}
    table = (SUBMISSION / "results_seeds5_9/replication_numbers.md").read_text()
    for line in table.splitlines():
        if line.startswith("| tgbl-"):
            dataset, group, cohort, mean, lo, hi, _ = map(str.strip, line.strip("|").split("|"))
            rows[dataset, group, cohort] = tuple(map(float, (mean, lo, hi)))

    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.55), sharey=True)
    fig.subplots_adjust(left=.105, right=.98, top=.79, bottom=.25, wspace=.16)
    groups = ["overall", "new", "low_history"]
    cohorts = [("Round 2", "Original seeds (0–4)", "o", -.10),
               ("Colab", "New seeds (5–9)", "s", .10)]
    for ax, dataset, name, letter in zip(axes, ["tgbl-wiki-v2", "tgbl-uci"],
                                         ["Wikipedia", "UC Irvine"], "ab"):
        for cohort, label, marker, offset in cohorts:
            means, lo, hi = np.array([rows[dataset, g, cohort] for g in groups]).T
            ax.errorbar(np.arange(3) + offset, means, yerr=[means-lo, hi-means],
                        fmt=marker, color=COLORS["jepa"], elinewidth=.8, capthick=.8, mew=.8,
                        mfc="white" if cohort == "Colab" else COLORS["jepa"], label=label)
        ax.axhline(0, color="#999", lw=.6)
        ax.set_xticks(range(3), ["Overall", "New pairs", "Low-history"])
        ax.set(xlim=(-.45, 2.45), ylim=(-.032, .089), xlabel=name,
               yticks=[-.02, 0, .02, .04, .06, .08])
        panel_label(ax, letter, x=0, y=1.015)
    axes[0].set_ylabel("Δ test MRR (JEPA − scratch)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, 1), ncol=2, handlelength=1.2)
    save(fig, str(FIG_DIR / "fig_replication"))


if __name__ == "__main__":
    main()
