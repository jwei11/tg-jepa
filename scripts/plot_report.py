"""Final-report figures from scripts/stats.py and scripts/time_bins.py JSONs (matplotlib, the `dev` extra).

python scripts/plot_report.py --stats stats/tgbl-wiki-v2_test_B_jepa_ft-A_scratch.json \\
    stats/tgbl-uci_test_B_jepa_ft-A_scratch.json stats/GoogleLocal_test_B_jepa_ft-A_scratch.json \\
    --out docs/fig_b_minus_a.png [--bins stats/wiki_test_bins.json stats/wiki_val_bins.json --bins-out docs/fig_bins.png]

Figure 1: X - Y per group (overall, repeated, new, low-history), one panel per dataset (view "all"): the full-sample
difference (dot), the event-level block-bootstrap 95% interval (thick bar) and the per-seed t 95% interval (thin
line); lines at 0 and +-0.01 (the "no effect" band); "n/a" for an empty group.
Figure 2 (optional, exploratory): X - Y per time bin, one panel per group, one series per time_bins JSON (e.g. test
and val), same marks.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

GROUPS = [("overall", "overall"), ("repeated", "repeated"), ("new", "new"), ("low_history", "low-history")]
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, fixed order
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, BASE, BAND, SURFACE = "#e1e0d9", "#c3c2b7", "#f0efec", "#fcfcfb"
EPS = 0.01


def nan(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASE)
    ax.tick_params(colors=MUTED, labelcolor=INK2, length=0)


def ref_lines(ax, vertical: bool):
    span = ax.axvspan if vertical else ax.axhspan
    line = ax.axvline if vertical else ax.axhline
    span(-EPS, EPS, color=BAND, zorder=0, lw=0)
    for v in (-EPS, EPS):
        line(v, color=BASE, lw=0.8, ls=(0, (3, 3)), zorder=1)
    line(0, color=INK2, lw=1.0, zorder=1)


def interval(ax, pos, r, color, vertical: bool, offset=0.0):
    """Dot = diff, thick = bootstrap 95%, thin = t 95%, at category coordinate `pos` (vertical: intervals along y)."""
    p = pos + offset
    draw = (lambda a, b, **k: ax.hlines(p, a, b, **k)) if not vertical else (lambda a, b, **k: ax.vlines(p, a, b, **k))
    if not nan(r.get("t_lo")):
        draw(r["t_lo"], r["t_hi"], color=color, lw=1.2, zorder=2)
    if not nan(r.get("boot_lo")):
        draw(r["boot_lo"], r["boot_hi"], color=color, lw=5, zorder=3, capstyle="round")
    xy = (r["diff"], p) if not vertical else (p, r["diff"])
    ax.plot(*xy, "o", ms=6.5, color=color, mec=SURFACE, mew=1.5, zorder=4)


def legend_handles(color):
    return [Line2D([], [], color=color, marker="o", ls="", ms=6.5, mec=SURFACE, mew=1.5, label="difference"),
            Line2D([], [], color=color, lw=5, label="bootstrap 95% (events, models fixed)"),
            Line2D([], [], color=color, lw=1.2, label="t 95% (per-seed differences)"),
            Patch(facecolor=BAND, edgecolor=BASE, ls=(0, (3, 3)), label="±0.01 (no-effect band)")]


def extent(results) -> tuple[float, float]:
    """Data range over every drawn value (intervals and diffs), with the ±0.01 band."""
    vals = [-EPS, EPS]
    for gr in results:
        vals += [v for k in ("diff", "boot_lo", "boot_hi", "t_lo", "t_hi") if not nan(v := gr.get(k))]
    return min(vals), max(vals)


def plot_groups(files, out):
    res = [json.loads(Path(f).read_text()) for f in files]
    fig, axes = plt.subplots(1, len(res), figsize=(3.6 * len(res) + 0.8, 3.4), sharex=True, sharey=True,
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    lo, hi = extent([gr for r in res for gr in r["views"]["all"]["groups"].values()])
    span = hi - lo
    for ax, r in zip(axes[0], res):
        style(ax)
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ref_lines(ax, vertical=True)
        groups = r["views"]["all"]["groups"]
        for i, (g, _) in enumerate(GROUPS):
            gr = groups[g]
            if gr["n_events"] == 0 or nan(gr["diff"]):
                ax.text(0, i, "n/a (no events)", ha="center", va="center", color=MUTED, fontsize=8.5, zorder=5,
                        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
            else:
                interval(ax, i, gr, SERIES[0], vertical=False)
            ax.annotate(f"n={gr['n_events']:,}", xy=(1, i), xycoords=("axes fraction", "data"), xytext=(-2, 0),
                        textcoords="offset points", ha="right", va="center", color=MUTED, fontsize=7.5)
        ax.set_xlim(lo - 0.06 * span, hi + 0.30 * span)  # right margin: the n labels
        ax.set_title(f"{r['dataset']} ({r['n_seeds']} seeds)", color=INK, fontsize=10, loc="left")
        ax.set_xlabel(f"{r['x']} − {r['y']}, {r['split']} MRR", color=INK2, fontsize=8.5)
    ax0 = axes[0][0]
    ax0.set_yticks(range(len(GROUPS)), [lab for _, lab in GROUPS])
    ax0.set_ylim(len(GROUPS) - 0.5, -0.5)
    fig.legend(handles=legend_handles(SERIES[0]), loc="lower center", ncol=4, frameon=False, fontsize=8,
               labelcolor=INK2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_bins(files, out):
    res = [json.loads(Path(f).read_text()) for f in files]
    if len(res) > len(SERIES):
        raise SystemExit(f"at most {len(SERIES)} time_bins JSONs per figure")
    fig, axes = plt.subplots(1, len(GROUPS), figsize=(13, 3.4), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    width = 0.22
    for ax, (g, lab) in zip(axes, GROUPS):
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ref_lines(ax, vertical=False)
        for j, r in enumerate(res):
            off = (j - (len(res) - 1) / 2) * width
            for b in r["bins"]:
                gr = b["groups"][g]
                if gr["n_events"] and not nan(gr["diff"]):
                    interval(ax, b["bin"] + 1, gr, SERIES[j], vertical=True, offset=off)
        ax.set_title(lab, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("time bin (equal event counts)", color=INK2, fontsize=8.5)
        ax.set_xticks(range(1, res[0]["n_bins"] + 1))
    axes[0].set_ylabel(f"{res[0]['x']} − {res[0]['y']} MRR", color=INK2, fontsize=8.5)
    names = []
    for j, r in enumerate(res):
        name = f"{r['dataset']} {r['split']}" + (" (outside the early-stopping subsample)" if r["view"] != "all" else "")
        names.append(Line2D([], [], color=SERIES[j], marker="o", ls="", ms=6.5, label=name))
    handles = names + [Line2D([], [], color=MUTED, lw=5, label="bootstrap 95% (thick)"),
                       Line2D([], [], color=MUTED, lw=1.2, label="t 95% (thin)"),
                       Patch(facecolor=BAND, edgecolor=BASE, ls=(0, (3, 3)), label="±0.01")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8, labelcolor=INK2,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Exploratory", x=0.99, ha="right", y=0.995, color=MUTED, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stats", nargs="+", required=True, help="stats.py JSONs (one per dataset, same comparison)")
    ap.add_argument("--out", required=True, help="PNG for figure 1")
    ap.add_argument("--bins", nargs="*", default=[], help="time_bins.py JSONs (figure 2)")
    ap.add_argument("--bins-out", help="PNG for figure 2")
    args = ap.parse_args(argv)
    plot_groups(args.stats, args.out)
    print(f"wrote {args.out}")
    if args.bins:
        if not args.bins_out:
            ap.error("--bins needs --bins-out")
        plot_bins(args.bins, args.bins_out)
        print(f"wrote {args.bins_out}")


if __name__ == "__main__":
    main()
