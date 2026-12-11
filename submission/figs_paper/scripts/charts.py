"""Epoch-matched (Wikipedia A vs A_long vs B) and stage (GoogleLocal label-free / frozen / fine-tuned) comparisons."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

FIG_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FIG_DIR))
from paper_style import COLORS, COL_WIDTH, FULL_WIDTH, apply, panel_label, save

apply()
# Arial supplies separate regular and bold faces for the panel labels on macOS.
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
plt.rcParams["savefig.bbox"] = None  # Preserve the specified paper width on export.


# docs/final_report.md, section 3. Long scratch minus scratch subtracts the
# reported test means in docs/final_report_tables.md and has no paired interval.
CM_GROUPS = ["Overall", "Repeated pairs", "New pairs", "Low-history"]
CM = {
    "JEPA − scratch": dict(v=[0.0503, 0.0577, -0.0109, 0.0233],
                           lo=[0.0429, 0.0494, -0.0236, 0.0073],
                           hi=[0.0577, 0.0660, 0.0019, 0.0394]),
    "Long scratch − scratch": dict(v=[0.4807 - 0.4432, 0.5293 - 0.4850,
                                      0.0777 - 0.0970, 0.2517 - 0.2407],
                                   lo=None, hi=None),
    "JEPA − long scratch": dict(v=[0.0129, 0.0134, 0.0084, 0.0124],
                                lo=[0.0014, -0.0001, -0.0015, 0.0084],
                                hi=[0.0243, 0.0269, 0.0183, 0.0163]),
}


def fig_compute_matched():
    fig, ax = plt.subplots(figsize=(COL_WIDTH, 2.65))
    fig.subplots_adjust(left=.28, right=.97, bottom=.18, top=.98)
    y = np.arange(3, -1, -1)
    styles = [("jepa", "o", True), ("scratch", "s", True), ("jepa", "o", False)]
    for i, ((label, data), (method, marker, filled)) in enumerate(zip(CM.items(), styles)):
        v = np.array(data["v"])
        errors = None
        if data["lo"] is not None:
            errors = np.vstack([v - data["lo"], data["hi"] - v])
        ax.errorbar(v, y + (1 - i) * .23, xerr=errors, fmt=marker, label=label,
                    elinewidth=.8, capthick=.8, mew=.8, color=COLORS[method],
                    mfc=COLORS[method] if filled else "white")
    ax.set_yticks(y, CM_GROUPS)
    ax.set(xlim=(-.030, .073), ylim=(-.53, 5.05), xlabel="Δ test MRR",
           xticks=[-.02, 0, .02, .04, .06])
    ax.axvline(0, ymin=0, ymax=.70, lw=.6, color="#999", zorder=1)
    ax.legend(loc="upper left", borderaxespad=.1, labelspacing=.26, handlelength=1.35)
    save(fig, str(FIG_DIR / "fig_compute_matched"))


# submission/sources/failure_analysis_report.md, section 1. Only the paired
# CPC − JEPA differences have intervals in this Google Local validation table.
STAGES = ["Label-free ranking", "Frozen encoder", "Full fine-tuning"]
ST = {"Random init. / scratch": [0.042, 0.197, 0.462], "JEPA": [0.246, 0.301, 0.444],
      "CPC": [0.383, 0.411, 0.477]}
GAP = [0.137, 0.110, 0.033]
GAP_LO = [0.124, 0.094, 0.028]
GAP_HI = [0.151, 0.126, 0.037]


def fig_stages():
    fig, (scores, gap) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.45), sharey=True)
    fig.subplots_adjust(left=.18, right=.975, top=.77, bottom=.23, wspace=.18)
    y = np.arange(2, -1, -1)
    for (label, values), method, marker in zip(ST.items(), ["scratch", "jepa", "cpc"], ["s", "o", "^"]):
        scores.plot(values, y, ls="none", marker=marker, color=COLORS[method], label=label)
    scores.set(xlim=(0, .52), yticks=y, yticklabels=STAGES, ylim=(-.45, 2.45),
               xlabel="Validation MRR")
    values = np.array(GAP)
    gap.errorbar(values, y, xerr=[values - GAP_LO, GAP_HI - values], fmt="o",
                 color=COLORS["cpc"], elinewidth=.8, mew=.8, capthick=.8)
    gap.axvline(0, color="#999", lw=.6)
    gap.set(xlim=(-.008, .17), xticks=[0, .05, .10, .15], xlabel="Δ validation MRR (CPC − JEPA)")
    for ax, letter in zip((scores, gap), "ab"):
        panel_label(ax, letter, x=0, y=1.02)
    fig.legend(*scores.get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(.52, 1), handlelength=1)
    save(fig, str(FIG_DIR / "fig_stages"))


if __name__ == "__main__":
    fig_compute_matched()
    fig_stages()
