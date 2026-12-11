"""False-negative rates of sampled negatives, and the shared-direction removal experiment (E2)."""
import json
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
DATASETS = [("tgbl-wiki-v2", "Wikipedia"), ("tgbl-uci", "UC Irvine")]


def fig_false_negatives():
    records = json.loads((SUBMISSION / "false_negatives/results.json").read_text())
    recipes = ["uniform", "in_batch", "hard_2hop"]
    fig, (audit, coverage_ax) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.65),
                                             width_ratios=[1.65, 1])
    fig.subplots_adjust(left=.09, right=.98, bottom=.28, top=.80, wspace=.40)
    ticks = []
    for i, (key, name) in enumerate(DATASETS):
        rows = [r for r in records if r["dataset"] == key]
        future = [100 * np.mean([r[k]["future_frac"] for r in rows]) for k in recipes]
        past = [100 * np.mean([r[k]["past_frac"] for r in rows]) for k in recipes]
        x = np.arange(3) + 3.6 * i
        ticks.extend(x)
        audit.bar(x, future, .65, color=COLORS["future"], label="First link later")
        audit.bar(x, past, .65, bottom=future, color=COLORS["past"], label="Previously observed")
        audit.text(x[1], -.36, name, transform=audit.get_xaxis_transform(),
                   ha="center", va="top", fontsize=9)

        coverage = 100 * rows[0]["test_new_pairs"]["expected_frac_drawn_as_negative_20_epochs"]
        coverage_ax.bar(i, coverage, .52, color=COLORS["scratch"])
        coverage_ax.annotate(f"{coverage:.0f}%", (i, coverage), xytext=(0, 3),
                             textcoords="offset points", va="bottom", ha="center", fontsize=7.5)

    audit.set_xticks(ticks, ["Uniform", "In-batch", "3-edge\nwalk"] * 2)
    audit.set_ylabel("Sampled training negatives (%)")
    audit.set_yticks([0, 5, 10, 15])
    audit.set_ylim(0, 17)
    coverage_ax.set_xticks([0, 1], [name for _, name in DATASETS])
    coverage_ax.set(xlim=(-.55, 1.55), ylim=(0, 32), yticks=[0, 10, 20, 30],
                    ylabel="First-time test pairs drawn\nas negatives (%)", xlabel="Uniform sampling, 20 epochs")
    handles, labels = audit.get_legend_handles_labels()
    fig.legend(handles[:2], labels[:2], loc="upper center", bbox_to_anchor=(.5, 1),
               ncol=2, handlelength=1.4)
    for ax, letter in zip((audit, coverage_ax), "ab"):
        panel_label(ax, letter, x=0, y=1.015)
    save(fig, str(FIG_DIR / "fig_false_negatives"))


def fig_e2():
    report = json.loads((SUBMISSION / "e2_shared_direction/results.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.55), sharey=True)
    fig.subplots_adjust(left=.12, right=.98, bottom=.26, top=.79, wspace=.15)
    for ax, letter, (key, name) in zip(axes, "ab", DATASETS):
        seeds = list(report["datasets"][key]["seeds"].values())
        base = np.array([s["arms"]["arm1"]["mrr"] for s in seeds])
        for i, arm in enumerate(["arm2", "arm3"]):
            delta = np.array([s["arms"][arm]["mrr"] for s in seeds]) - base
            seed_points, = ax.plot(i + np.linspace(-.20, .20, len(seeds)), delta,
                                   ls="none", marker="o", mfc="white", mew=.8,
                                   color=COLORS["jepa"], label="One seed")
            mean_mark, = ax.plot([i - .27, i + .27], [delta.mean()] * 2,
                                 color=COLORS["jepa"], label="Five-seed mean")
            if i == 1:
                above = delta.mean() > 0
                ax.annotate(f"{delta.mean():+.3f}".replace("-", "−"),
                            (i, delta.max() if above else delta.min()),
                            xytext=(0, 5 if above else -5), textcoords="offset points",
                            ha="center", va="bottom" if above else "top", fontsize=7.5)
        ax.axhline(0, lw=.6, color="#999", zorder=1)
        ax.set_xticks([0, 1], ["Mean direction", "First principal\ndirection"])
        ax.set(xlim=(-.52, 1.52), ylim=(-.033, .033), yticks=[-.03, -.015, 0, .015, .03],
               xlabel=f"Direction removed ({name})")
        ax.text(.04, .06 if key == "tgbl-wiki-v2" else .87, f"Baseline MRR {base.mean():.3f}",
                transform=ax.transAxes, fontsize=7.5)
        panel_label(ax, letter, x=0, y=1.015)
    axes[0].set_ylabel("Δ label-free validation MRR")
    fig.legend(handles=[seed_points, mean_mark], loc="upper center", bbox_to_anchor=(.5, 1),
               ncol=2)
    save(fig, str(FIG_DIR / "fig_e2"))


if __name__ == "__main__":
    fig_false_negatives()
    fig_e2()
