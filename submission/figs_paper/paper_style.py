"""Shared figure style for the blog, modelled on figures in NeurIPS/ICLR papers.

Rules (every figure must follow them):
- No title inside the figure. The caption in the blog carries the message.
- Multi-panel figures get bold panel labels "(a)", "(b)" at the top-left of each panel.
- Helvetica/Arial, 8.5 pt text, 9 pt axis labels, 8 pt ticks and legends. Figure width 6.75 in
  (full width) or 3.3 in (single column); export PNG at 300 dpi and PDF.
- Thin lines (0.8 pt axes, 1.4 pt data lines), markers 4-5 pt, no top/right spines,
  light horizontal grid only (#E6E6E6, 0.5 pt), legends without frame.
- One color per method everywhere (COLORS below). Grey for references and baselines.
- Annotate numbers sparingly and in 7.5 pt; never bold except panel labels.
- Error bars: 0.8 pt, caps 2 pt. Intervals described in the caption, not the figure.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

COLORS = {
    "scratch": "#7F7F7F",   # supervised from scratch / references
    "jepa": "#D1495B",      # JEPA (muted red)
    "cpc": "#2E6DB4",       # contrastive / CPC (muted blue)
    "wta": "#3A9E6F",       # multi-guess predictor (muted green)
    "analytic": "#B0B0B0",  # analytic / oracle curves (light grey, dashed)
    "future": "#D1495B",    # false negatives that form a link later
    "past": "#C9CED6",      # previously observed pairs
    "accent": "#E8A33D",    # sparing highlight (amber)
}
# Pastel fills for diagram modules (TikZ-style boxes)
FILLS = {
    "encoder": "#DCE8F6",   # context / online encoder
    "target": "#E6E6E6",    # EMA target encoder (no gradient)
    "predictor": "#FBE3D6", # predictor
    "loss": "#FFF2CC",      # loss
    "data": "#FFFFFF",      # inputs
    "edge": "#4D4D4D",      # box outlines and arrows
}
FULL_WIDTH = 6.75
COL_WIDTH = 3.3


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.titlesize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "lines.linewidth": 1.4,
        "lines.markersize": 4.5,
        "errorbar.capsize": 2,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "figure.dpi": 150,
        "pdf.fonttype": 42,
    })


def panel_label(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9.5,
            fontweight="bold", va="bottom", ha="left")


def save(fig, path_no_ext):
    fig.savefig(path_no_ext + ".png")
    fig.savefig(path_no_ext + ".pdf")
    plt.close(fig)
