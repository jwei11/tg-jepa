"""Filtered MRR versus the number of plausible neighbors in the E1 synthetic runs."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

FIG_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG_DIR))
from paper_style import COLORS, FULL_WIDTH, apply, panel_label, save

apply()
# Arial supplies separate regular and bold faces for the panel labels on macOS.
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["savefig.bbox"] = None  # Preserve the specified paper width on export.

SUBMISSION = FIG_DIR.parent
SERIES = [
    ("oracle_mean", "Analytic mean direction", COLORS["analytic"], "--", None),
    ("jepa", "JEPA", COLORS["jepa"], "-", "o"),
    ("cpc", "CPC", COLORS["cpc"], "-", "s"),
    ("wta8", "8-guess", COLORS["wta"], "-", "^"),
]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.58), sharey=True)
    fig.subplots_adjust(left=.085, right=.98, top=.79, bottom=.23, wspace=.17)
    for ax, geometry, direction, letter in zip(axes, ["iid", "hub"],
                                               ["independent directions", "shared direction"], "ab"):
        source = SUBMISSION / f"e1_synthetic/results_{geometry}.json"
        runs = json.loads(source.read_text())["runs"]
        ks = sorted({r["k"] for r in runs})
        for arm, label, color, line, marker in SERIES:
            means, errors = [], []
            for k in ks:
                values = [r[arm]["mrr_filtered"] for r in runs if r["k"] == k]
                means.append(np.mean(values))
                errors.append(stats.t.ppf(.975, len(values)-1) * stats.sem(values))
            ax.errorbar(ks, means, yerr=errors, color=color, ls=line, marker=marker,
                        ms=5 if arm == "cpc" else 4, mfc="none" if arm == "cpc" else color,
                        mew=.8, elinewidth=.8, capthick=.8, label=label)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks, [str(k) for k in ks])
        ax.set(xlim=(.88, 36), ylim=(0, 1.05), yticks=[0, .25, .5, .75, 1],
               xlabel=f"Plausible neighbors k ({direction})")
        panel_label(ax, letter, x=0, y=1.015)
    axes[0].set_ylabel("Filtered MRR")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(.5, 1), ncol=4, handlelength=2)
    save(fig, str(FIG_DIR / "e1_mrr_vs_k"))


if __name__ == "__main__":
    main()
