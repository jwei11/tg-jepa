"""Paired Google Local test scores from submission/figures_v4/make_gl.py."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG_DIR))
from paper_style import COLORS, COL_WIDTH, apply, save

apply()
# Arial supplies separate regular and bold faces for the panel labels on macOS.
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["savefig.bbox"] = None  # Preserve the specified paper width on export.

SCRATCH = [0.4097, 0.4135, 0.4354, 0.4231, 0.4260]
JEPA = [0.4062, 0.4022, 0.3992, 0.3970, 0.3972]
CPC = [0.4397, 0.4369, 0.4427, 0.4360, 0.4310]


def main():
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.25))
    fig.subplots_adjust(left=.205, right=.97, top=.93, bottom=.17)
    for run in zip(SCRATCH, JEPA, CPC):
        ax.plot(range(3), run, color=COLORS["scratch"], alpha=.55, lw=.65)
    for x, (method, scores) in enumerate(zip(["scratch", "jepa", "cpc"], [SCRATCH, JEPA, CPC])):
        color = COLORS[method]
        ax.plot([x] * len(scores), scores, ls="none", marker="o", color=color,
                mec="white", mew=.4)
        mean = np.mean(scores)
        ax.plot([x - .12, x + .12], [mean, mean], color=color, solid_capstyle="butt")
        ax.annotate(f"{mean:.3f}", (x, mean), xytext=((-10 if x == 0 else 10), 0),
                    textcoords="offset points", ha="right" if x == 0 else "left",
                    va="center", fontsize=7.5)
    ax.set_xticks(range(3), ["Scratch", "JEPA", "CPC"])
    ax.set(xlim=(-.58, 2.55), ylim=(.392, .447), yticks=[.40, .41, .42, .43, .44],
           ylabel="Test MRR (first-time links)")
    mean_key = plt.Line2D([], [], color="#333333", label="Five-seed mean")
    ax.legend(handles=[mean_key], loc="upper left", handlelength=1.2)
    save(fig, str(FIG_DIR / "fig_googlelocal_seeds"))


if __name__ == "__main__":
    main()
