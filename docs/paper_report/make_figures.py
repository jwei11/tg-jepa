"""Paper figures for the TG-JEPA class report (round 2, frozen code commit c669e8a).

Run from anywhere:
    python -I docs/paper_report/make_figures.py

Reads only
    runs/<dataset>/<setup>/seed<k>/{metrics.json, groups_val.npz}   (per-run results, round 2)
    docs/stats/*.json                                              (paired statistics, round 2)
and writes PNG (dpi 200) + PDF versions of every figure, plus figure_data.json (every plotted number and the
file it came from), into docs/paper_report/figures/.

Figures (numbered in the order they appear in report.md; every figure is FIG_W = 5.5 in wide before the
tight bounding box, the text width of the CS224W/cs229.sty template, so it can be included at \linewidth unscaled)
    fig1_b_minus_a             B - A on test: difference, block-bootstrap 95% (thick), t 95% (thin), +-0.01 band
    fig2_main_results          test MRR per setup, dataset and group, 95% t-interval over 5 seeds, EdgeBank lines
    fig3_compute_matching_wiki A, A_long, B, D on tgbl-wiki-v2 test (per-seed dots, mean, t 95%)
    fig4_googlelocal_per_seed  GoogleLocal B - A and D - A per seed, and the best (early-stopping) epoch per seed
    fig5_wiki_10pct_labels     10% labels on wiki: validation MRR per epoch and test MRR
    fig6_pretraining_rankme    context RankMe per pretraining epoch, JEPA vs CPC (mean over 5 seeds, min-max band)
    fig7_time_bins             B - A in 10 equal-count time bins: wiki val (outside the selection subsample), wiki
                               test, GoogleLocal test; block-bootstrap 95%
    figS1_pair_features        supplementary: setups with pair features (bars) vs without (open markers)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]          # tg-jepa-lean/
RUNS = ROOT / "runs"
STATS = ROOT / "docs" / "stats"
OUT = Path(__file__).resolve().parent / "figures"

DATASETS = ["tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"]
GROUPS = [("mrr", "Overall"), ("mrr_new", "New pairs"), ("mrr_low_history", "Low-history sources")]
SEEDS = [0, 1, 2, 3, 4]

# ---- style -------------------------------------------------------------------------------------------------
INK, INK2, MUTED = "#191919", "#4d4d4d", "#7a7a7a"
GRID, BASE, BAND = "#e7e7e7", "#c2c2c2", "#ececec"
# Colour per setup (validated categorical slots 1-3 for B, C, D; greys for the from-scratch baselines).
SETUP = {
    "A_scratch":     dict(short="A", color="#6b6b6b", marker="o", desc="A: from scratch"),
    "A_long":        dict(short="A$_\\mathrm{long}$", color="#ababab", marker="o",
                          desc="A$_\\mathrm{long}$: from scratch, compute-matched"),
    "B_jepa_ft":     dict(short="B", color="#257de0", marker="s", desc="B: JEPA pretrain + fine-tune"),
    "C_jepa_frozen": dict(short="C", color="#f47230", marker="^", desc="C: JEPA pretrain, frozen encoder"),
    "D_cpc_ft":      dict(short="D", color="#00b894", marker="D", desc="D: CPC pretrain + fine-tune"),
}
PRETRAIN = {"pretrain_jepa": dict(label="JEPA", color=SETUP["B_jepa_ft"]["color"], ls="-"),
            "pretrain_cpc": dict(label="CPC (InfoNCE)", color=SETUP["D_cpc_ft"]["color"], ls=(0, (4, 2)))}
EPS = 0.01  # pre-registered "no effect" band
FIG_W = 5.5  # inches; \textwidth of cs229.sty (milestone template)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.default": "regular",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlecolor": INK,
    "axes.labelsize": 8,
    "axes.labelcolor": INK2,
    "axes.edgecolor": BASE,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.color": BASE,
    "ytick.color": BASE,
    "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2,
    "legend.fontsize": 7.5,
    "legend.frameon": False,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 200,
    "figure.dpi": 100,
})

DATA: dict = {}   # every plotted number with its source, written to figures/figure_data.json


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03, facecolor="white")
    plt.close(fig)
    print(f"wrote {rel(OUT / name)}.png/.pdf")


def ygrid(ax):
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0)


# ---- data access -------------------------------------------------------------------------------------------
def metrics(ds: str, setup: str, seed: int) -> dict:
    return json.loads((RUNS / ds / setup / f"seed{seed}" / "metrics.json").read_text())


def has(ds: str, setup: str) -> bool:
    return (RUNS / ds / setup / "seed0" / "metrics.json").exists()


def per_seed(ds: str, setup: str, key: str, split: str = "test") -> np.ndarray:
    return np.array([metrics(ds, setup, s)[split][key] for s in SEEDS], dtype=float)


def tci(x: np.ndarray) -> tuple[float, float]:
    """Mean and 95% t-interval half-width (df = n - 1)."""
    n = len(x)
    return float(np.mean(x)), float(sps.t.ppf(0.975, n - 1) * np.std(x, ddof=1) / np.sqrt(n))


def stat(ds: str, x: str, y: str, split: str = "test") -> tuple[dict, Path]:
    p = STATS / f"{ds}_{split}_{x}_vs_{y}.json"
    return json.loads(p.read_text())["views"]["all"]["groups"], p


def r4(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)


# ---- F1: main results --------------------------------------------------------------------------------------
def fig1():
    rows = {"tgbl-wiki-v2": ["A_scratch", "A_long", "B_jepa_ft", "C_jepa_frozen", "D_cpc_ft"],
            "tgbl-uci": ["A_scratch", "A_long", "B_jepa_ft", "C_jepa_frozen", "D_cpc_ft"],
            "GoogleLocal": ["A_scratch", "B_jepa_ft", "D_cpc_ft"]}
    fig, axes = plt.subplots(3, 3, figsize=(FIG_W, 5.6))
    d1 = DATA["fig2_main_results"] = {"note": "mean test MRR over seeds 0-4 and 95% t half-width (df=4)",
                                      "values": {}}
    for r, ds in enumerate(DATASETS):
        eb = {k: metrics(ds, f"edgebank_{k}", 0)["test"] for k in ("tw", "unlimited")}
        d1["values"][ds] = {}
        for c, (key, title) in enumerate(GROUPS):
            ax = axes[r, c]
            ygrid(ax)
            setups = rows[ds]
            top = 0.0
            for i, s in enumerate(setups):
                m, h = tci(per_seed(ds, s, key))
                ax.bar(i, m, width=0.72, color=SETUP[s]["color"], zorder=2, lw=0)
                ax.errorbar(i, m, yerr=h, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.2, capthick=0.9,
                            zorder=4)
                top = max(top, m + h)
                d1["values"][ds].setdefault(s, {})[key] = {"mean": r4(m), "t_half": r4(h),
                                                           "source": f"runs/{ds}/{s}/seed0-4/metrics.json [test.{key}]"}
            tw, un = eb["tw"][key], eb["unlimited"][key]
            ax.axhline(tw, color=INK, lw=0.9, ls=(0, (4, 2)), zorder=5)
            ax.axhline(un, color=INK, lw=1.1, ls=(0, (1, 1.6)), zorder=5)
            d1["values"][ds].setdefault("edgebank_tw", {})[key] = {
                "value": r4(tw), "source": f"runs/{ds}/edgebank_tw/seed0/metrics.json [test.{key}]"}
            d1["values"][ds].setdefault("edgebank_unlimited", {})[key] = {
                "value": r4(un), "source": f"runs/{ds}/edgebank_unlimited/seed0/metrics.json [test.{key}]"}
            top = max(top, tw, un)
            ax.set_ylim(0, top * 1.1)
            extra = (5 - len(setups)) / 2          # same bar width in every panel
            ax.set_xlim(-0.6 - extra, len(setups) - 0.4 + extra)
            ax.set_xticks(range(len(setups)), [SETUP[s]["short"] for s in setups])
            ax.tick_params(axis="x", labelsize=7.5, labelcolor=INK)
            if r == 0:
                ax.set_title(title + ("\n(< 5 earlier events)" if key == "mrr_low_history" else "\n(all test events)" if key == "mrr" else "\n"), pad=5)
            if c == 0:
                ax.set_ylabel("Test MRR")
        fig.text(0.005, 0, ds, rotation=90, ha="left", va="center", fontsize=9, fontweight="bold", color=INK,
                 transform=fig.transFigure)
        fig.text(0.024, 0, "(every test event is a new pair)" if ds == "GoogleLocal" else "", rotation=90,
                 ha="left", va="center", fontsize=6.8, color=INK2, transform=fig.transFigure)
    handles = [Patch(color=SETUP[s]["color"], label=SETUP[s]["desc"]) for s in SETUP]
    handles += [Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="EdgeBank, time window"),
                Line2D([], [], color=INK, lw=1.1, ls=(0, (1, 1.6)), label="EdgeBank, unlimited memory")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.53, 1.0), handlelength=2.2,
               columnspacing=1.2, labelcolor=INK2, fontsize=7.0)
    fig.tight_layout(rect=(0.065, 0, 1, 0.885), h_pad=1.2, w_pad=0.9)
    for r, ds in enumerate(DATASETS):   # dataset name centred on each row (after layout)
        bb = axes[r, 0].get_position()
        fig.texts[2 * r].set_position((0.0, (bb.y0 + bb.y1) / 2))
        fig.texts[2 * r + 1].set_position((0.032, (bb.y0 + bb.y1) / 2))
    save(fig, "fig2_main_results")


# ---- F2: B - A, the primary effect ---------------------------------------------------------------------------
def interval_h(ax, y, g, color, mfc=None):
    """Horizontal: thin = t 95%, thick = bootstrap 95%, dot = difference."""
    ax.hlines(y, g["t_lo"], g["t_hi"], color=color, lw=1.1, zorder=3)
    ax.hlines(y, g["boot_lo"], g["boot_hi"], color=color, lw=4.5, zorder=4, capstyle="butt")
    ax.plot(g["diff"], y, "o", ms=5, color=color, mfc=mfc or color, mec="white", mew=1.0, zorder=5)


def fig2():
    holm = json.loads((STATS / "holm_primary.json").read_text())
    verdict = json.loads((STATS / "verdict.json").read_text())
    hp = {(t["dataset"], t["group"]): t["p_holm"] for t in holm["tests"]}
    lab = {(t["dataset"], t["group"]): t["label"] for t in verdict["tests"]}
    rows = [("new", "New pairs", True), ("low_history", "Low-history\nsources", True),
            ("repeated", "Repeated pairs\n(guard)", False), ("overall", "Overall", False)]
    primary_c, context_c = SETUP["B_jepa_ft"]["color"], "#8c8c8c"
    res = {ds: stat(ds, "B_jepa_ft", "A_scratch") for ds in DATASETS}
    vals = [-EPS, EPS]
    for ds in DATASETS:
        for g, _, _ in rows:
            gr = res[ds][0][g]
            if gr["n_events"]:
                vals += [gr["t_lo"], gr["t_hi"], gr["boot_lo"], gr["boot_hi"]]
    lo, hi = min(vals), max(vals)
    pad = 0.06 * (hi - lo)
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.9), sharey=True, sharex=True)
    d2 = DATA["fig1_b_minus_a"] = {}
    for ax, ds in zip(axes, DATASETS):
        groups, src = res[ds]
        ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.axvspan(-EPS, EPS, color=BAND, lw=0, zorder=1)
        ax.axvline(0, color=INK2, lw=0.9, zorder=2)
        ax.axhline(1.5, color=BASE, lw=0.6, zorder=1)
        d2[ds] = {"source": rel(src)}
        for i, (g, name, prim) in enumerate(rows):
            gr = groups[g]
            if gr["n_events"] == 0:
                ax.text(0, i, "n/a: no\nrepeated pairs", ha="center", va="center", fontsize=6.5, color=MUTED,
                        zorder=6, bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
                d2[ds][g] = None
                continue
            interval_h(ax, i, gr, primary_c if prim else context_c)
            d2[ds][g] = {k: r4(gr[k]) for k in ("diff", "boot_lo", "boot_hi", "t_lo", "t_hi")}
            d2[ds][g].update({k: float(f"{gr[k]:.4g}") for k in ("boot_p", "t_p")})
            d2[ds][g]["n_events"] = gr["n_events"]
            note = f"n = {gr['n_events']:,}"
            if prim:
                d2[ds][g].update(p_holm=r4(hp[(ds, g)]), label=lab[(ds, g)],
                                 holm_source="docs/stats/holm_primary.json", label_source="docs/stats/verdict.json")
                note = f"{lab[(ds, g)]}\nHolm p = {hp[(ds, g)]:.3f}"
                ax.text(0.99, i - 0.22, note, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                        fontsize=6.2, color=INK, zorder=6, linespacing=1.05)
            ax.text(0.01, i - 0.22, f"n = {gr['n_events']:,}", transform=ax.get_yaxis_transform(),
                    ha="left", va="bottom", fontsize=6.0, color=MUTED, zorder=6)
        ax.set_title(ds)
        ax.set_xlabel("B − A, test MRR")
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].set_yticks(range(len(rows)), [n for _, n, _ in rows])
    for t, (_, _, prim) in zip(axes[0].get_yticklabels(), rows):
        t.set_fontweight("bold" if prim else "normal")
        t.set_color(INK if prim else INK2)
    axes[0].set_ylim(len(rows) - 0.45, -0.62)
    handles = [Line2D([], [], color=primary_c, marker="o", ls="", ms=6, mec="white", label="difference"),
               Line2D([], [], color=primary_c, lw=4.5, label="block-bootstrap 95% CI"),
               Line2D([], [], color=primary_c, lw=1.1, label="t 95% CI (5 seeds)"),
               Patch(facecolor=BAND, label="±0.01 no-effect band"),
               Line2D([], [], color=context_c, marker="o", ls="", ms=6, mec="white",
                      label="grey: context (not primary tests)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), handlelength=1.8,
               columnspacing=1.1, labelcolor=INK2, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.6)
    save(fig, "fig1_b_minus_a")


# ---- per-seed point-range helper (F3, F7, S1) ----------------------------------------------------------------
JIT = np.array([-0.16, -0.08, 0.0, 0.08, 0.16])


def point_range(ax, x, vals, s, mean_ms=6.5):
    m, h = tci(vals)
    c = SETUP[s]["color"]
    ax.scatter(x + 0.26 + JIT * 0.6, vals, s=9, facecolor="white", edgecolor=c, lw=0.9, zorder=3)
    ax.errorbar(x, m, yerr=h, fmt=SETUP[s]["marker"], color=c, ms=mean_ms, mec="white", mew=0.9,
                elinewidth=1.4, capsize=2.5, capthick=1.2, ecolor=c, zorder=4)
    return m, h


# ---- F3: compute matching on wiki ----------------------------------------------------------------------------
def fig3():
    ds = "tgbl-wiki-v2"
    setups = ["A_scratch", "A_long", "B_jepa_ft", "D_cpc_ft"]
    pre_ep = {s: [metrics(ds, f"pretrain_{p}", k)["epochs_run"] for k in SEEDS]
              for s, p in (("B_jepa_ft", "jepa"), ("D_cpc_ft", "cpc"))}
    ep = {s: [metrics(ds, s, k)["epochs_run"] for k in SEEDS] for s in setups}

    def eprange(s):
        e = ep[s]
        rng = f"{min(e)}" if min(e) == max(e) else f"{min(e)}–{max(e)}"
        if s in pre_ep:
            assert len(set(pre_ep[s])) == 1
            return f"{pre_ep[s][0]} pretraining + {rng} fine-tuning"
        return rng

    ba, src_ba = stat(ds, "B_jepa_ft", "A_scratch")
    bl, src_bl = stat(ds, "B_jepa_ft", "A_long")
    keymap = {"mrr": "overall", "mrr_new": "new", "mrr_low_history": "low_history"}
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.6))
    d3 = DATA["fig3_compute_matching_wiki"] = {"epochs_run": ep, "pretrain_epochs": pre_ep,
                                               "epochs_source": "runs/tgbl-wiki-v2/<setup>/seed0-4/metrics.json [epochs_run]",
                                               "means": {}, "diffs": {}}
    for ax, (key, title) in zip(axes, GROUPS):
        ygrid(ax)
        for i, s in enumerate(setups):
            m, h = point_range(ax, i, per_seed(ds, s, key), s)
            d3["means"].setdefault(s, {})[key] = {"mean": r4(m), "t_half": r4(h)}
        g = keymap[key]
        a, b = ba[g], bl[g]
        d3["diffs"][g] = {"B-A": {k: r4(a[k]) for k in ("diff", "boot_lo", "boot_hi", "t_lo", "t_hi")},
                          "B-A_long": {k: r4(b[k]) for k in ("diff", "boot_lo", "boot_hi", "t_lo", "t_hi")},
                          "source": [rel(src_ba), rel(src_bl)]}
        ax.text(0.03, 0.97, (f"B − A = {a['diff']:+.3f}\nB − A$_\\mathrm{{long}}$ = {b['diff']:+.3f}"
                             ).replace("-0", "−0"),
                transform=ax.transAxes, ha="left", va="top", fontsize=6.4, color=INK, linespacing=1.35)
        ax.set_xticks(range(len(setups)), [SETUP[s]["short"] for s in setups])
        ax.tick_params(axis="x", labelcolor=INK)
        ax.set_xlim(-0.5, len(setups) - 0.3)
        ax.set_title(title)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.35 * (hi - lo))   # head-room for the annotation
    axes[0].set_ylabel("Test MRR (tgbl-wiki-v2)")
    handles = [Line2D([], [], color=INK2, marker="o", ls="", ms=6, label="mean ± 95% t-CI"),
               Line2D([], [], color=INK2, marker="o", ls="", ms=3.5, mfc="white", label="single seed")]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.085), labelcolor=INK2)
    half = len(setups) // 2
    fig.text(0.5, 0.0, "Epochs run (5 seeds): " + "; ".join(f"{SETUP[s]['short']} {eprange(s)}" for s in setups[:half])
             + ";\n" + "; ".join(f"{SETUP[s]['short']} {eprange(s)}" for s in setups[half:]),
             ha="center", va="bottom", fontsize=6.6, color=INK2, linespacing=1.3)
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.8)
    save(fig, "fig3_compute_matching_wiki")


# ---- F4: pretraining RankMe ----------------------------------------------------------------------------------
def fig4():
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.3), sharey=True)
    d4 = DATA["fig6_pretraining_rankme"] = {"note": "epoch 0 = init_probe (before pretraining); values = ctx_rankme",
                                            "values": {}}
    dmodel = None
    for ax, ds in zip(axes, DATASETS):
        ygrid(ax)
        d4["values"][ds] = {}
        inits = []
        for p, st in PRETRAIN.items():
            curves = []
            for k in SEEDS:
                m = metrics(ds, p, k)
                curves.append([m["init_probe"]["ctx_rankme"]] + [e["ctx_rankme"] for e in m["epochs"]])
                inits.append(m["init_probe"]["ctx_rankme"])
            cur = np.array(curves)
            x = np.arange(cur.shape[1])
            ax.fill_between(x, cur.min(0), cur.max(0), color=st["color"], alpha=0.22, lw=0, zorder=2)
            ax.plot(x, cur.mean(0), color=st["color"], lw=1.6, ls=st["ls"], zorder=3)
            tr = cur[:, 1:]                          # trained epochs 1-30 (as in docs/final_report.md section 4)
            amin = tr.argmin(1) + 1
            d4["values"][ds][p] = {
                "init_range": [r4(cur[:, 0].min()), r4(cur[:, 0].max())],
                "min_epochs1to30_range": [r4(tr.min(1).min()), r4(tr.min(1).max())],
                "min_epoch_range": [int(amin.min()), int(amin.max())],
                "final_range": [r4(cur[:, -1].min()), r4(cur[:, -1].max())],
                "final_mean": r4(cur[:, -1].mean()),
                "source": f"runs/{ds}/{p}/seed0-4/metrics.json [init_probe.ctx_rankme, epochs[].ctx_rankme]"}
        cfg = (RUNS / ds / "pretrain_jepa" / "seed0" / "config.yaml").read_text()
        dmodel = int(next(l.split(":")[1] for l in cfg.splitlines() if l.strip().startswith("d:")))
        init_mean = float(np.mean(inits))
        ax.axhline(init_mean, color=MUTED, lw=0.8, ls=(0, (1, 1.5)), zorder=1)
        ax.text(30, init_mean, "start (mean)", ha="right", va="bottom", fontsize=6.2, color=MUTED)
        ax.set_title(ds)
        ax.set_xlabel("Pretraining epoch")
        ax.set_xlim(0, 30)
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    axes[0].set_ylim(0, 150)
    axes[0].set_ylabel(f"Context RankMe\n(effective rank, max {dmodel})")
    handles = [Line2D([], [], color=st["color"], lw=1.6, ls=st["ls"], label=st["label"] + " (mean of 5 seeds)")
               for st in PRETRAIN.values()]
    handles.append(Patch(color=MUTED, alpha=0.3, label="min–max over seeds"))
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03), labelcolor=INK2,
               fontsize=7)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=0.6)
    save(fig, "fig6_pretraining_rankme")


# ---- F5: GoogleLocal per seed --------------------------------------------------------------------------------
def fig5():
    ds = "GoogleLocal"
    A = [metrics(ds, "A_scratch", k) for k in SEEDS]
    comps = [("B_jepa_ft", "B − A"), ("D_cpc_ft", "D − A")]
    runs = {s: [metrics(ds, s, k) for k in SEEDS] for s, _ in comps}
    fig = plt.figure(figsize=(FIG_W, 2.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.2, 1.2, 1.0])
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    d5 = DATA["fig4_googlelocal_per_seed"] = {"per_seed": {}, "mean": {}, "best_epoch": {}}
    xs = np.arange(5)
    for ax, (key, g, title) in zip(axes[:2], [("mrr_new", "new", "New pairs (= overall)"),
                                              ("mrr_low_history", "low_history", "Low-history sources")]):
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(length=0)
        ax.axhspan(-EPS, EPS, color=BAND, lw=0, zorder=1)
        ax.axhline(0, color=INK2, lw=0.9, zorder=2)
        for j, (s, name) in enumerate(comps):
            off = (j - 0.5) * 0.26
            diff = np.array([runs[s][k]["test"][key] - A[k]["test"][key] for k in SEEDS])
            ax.plot(xs + off, diff, SETUP[s]["marker"], color=SETUP[s]["color"], ms=5.5, mec="white", mew=0.8,
                    zorder=4, ls="")
            st, src = stat(ds, s, "A_scratch")
            gr = st[g]
            assert np.allclose(diff, gr["t_per_seed"]), (s, key)
            xm = 5.7 + off
            ax.vlines(xm, gr["t_lo"], gr["t_hi"], color=SETUP[s]["color"], lw=1.1, zorder=3)
            ax.vlines(xm, gr["boot_lo"], gr["boot_hi"], color=SETUP[s]["color"], lw=4.0, zorder=3)
            ax.plot(xm, gr["diff"], SETUP[s]["marker"], color=SETUP[s]["color"], ms=5.5, mec="white", mew=0.8,
                    zorder=4)
            d5["per_seed"].setdefault(name, {})[g] = [r4(v) for v in diff]
            d5["mean"].setdefault(name, {})[g] = {k: r4(gr[k]) for k in ("diff", "boot_lo", "boot_hi", "t_lo", "t_hi")}
            d5["mean"][name]["source"] = rel(src)
        ax.axvline(4.85, color=BASE, lw=0.6)
        ax.set_xticks(list(xs) + [5.7], [str(k) for k in SEEDS] + ["mean"])
        ax.set_xlim(-0.5, 6.3)
        ax.set_xlabel("Seed")
        ax.set_title(title)
    axes[0].set_ylabel("Test MRR minus A (same seed)")
    lo = min(a.get_ylim()[0] for a in axes[:2])
    hi = max(a.get_ylim()[1] for a in axes[:2])
    for a in axes[:2]:
        a.set_ylim(lo, hi)
    # best epoch per seed
    ax = axes[2]
    ygrid(ax)
    for j, s in enumerate(["A_scratch", "B_jepa_ft", "D_cpc_ft"]):
        be = [metrics(ds, s, k)["best_epoch"] for k in SEEDS]
        er = [metrics(ds, s, k)["epochs_run"] for k in SEEDS]
        ax.plot(xs + (j - 1) * 0.2, be, SETUP[s]["marker"], color=SETUP[s]["color"], ms=5.5, mec="white",
                mew=0.8, ls="", zorder=4)
        d5["best_epoch"][s] = {"best_epoch": be, "epochs_run": er,
                               "source": f"runs/{ds}/{s}/seed0-4/metrics.json [best_epoch, epochs_run]"}
    ax.axhline(50, color=INK2, lw=0.8, ls=(0, (4, 2)))
    ax.text(-0.4, 50.8, "epoch cap (50)", fontsize=6.2, color=INK2, va="bottom")
    ax.set_ylim(0, 56)
    ax.set_xticks(xs, [str(k) for k in SEEDS])
    ax.set_xlim(-0.5, 4.5)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Best epoch (val MRR)")
    ax.set_title("Selected epoch")
    be_a = np.array(d5["best_epoch"]["A_scratch"]["best_epoch"])
    be_b = np.array(d5["best_epoch"]["B_jepa_ft"]["best_epoch"])
    r, p = sps.pearsonr(be_a - be_b, d5["per_seed"]["B − A"]["new"])
    d5["corr_BminusA_new_vs_bestepoch_A_minus_B"] = {"r": r4(r), "p": r4(p), "n": 5}
    handles = [Line2D([], [], color=SETUP["A_scratch"]["color"], marker="o", ls="", ms=5.5, label="A: scratch"),
               Line2D([], [], color=SETUP["B_jepa_ft"]["color"], marker="s", ls="", ms=5.5, label="B: JEPA + FT"),
               Line2D([], [], color=SETUP["D_cpc_ft"]["color"], marker="D", ls="", ms=5.5, label="D: CPC + FT"),
               Line2D([], [], color=INK2, lw=4.0, label="mean: bootstrap 95%"),
               Line2D([], [], color=INK2, lw=1.1, label="mean: t 95%"),
               Patch(facecolor=BAND, label="±0.01")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03), labelcolor=INK2,
               columnspacing=1.0, handlelength=1.6, fontsize=6.8)
    fig.tight_layout(rect=(0, 0.16, 1, 1), w_pad=0.6)
    save(fig, "fig4_googlelocal_per_seed")


# ---- F6: time bins -------------------------------------------------------------------------------------------
def fig6():
    def load(ds, split):
        p = STATS / f"timebins_{ds}_{split}_B_jepa_ft_vs_A_scratch.json"
        return json.loads(p.read_text()), p

    def t0(ds):  # first validation event = end of the training period
        return int(np.load(RUNS / ds / "A_scratch" / "seed0" / "groups_val.npz")["t"].min())

    color = SETUP["B_jepa_ft"]["color"]
    fig = plt.figure(figsize=(FIG_W, 4.1))
    gs = GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.12)
    d6 = DATA["fig7_time_bins"] = {"x": "bin midpoint, days since the first validation event "
                                        "(runs/<ds>/A_scratch/seed0/groups_val.npz [t].min())", "series": {}}
    layout = {"tgbl-wiki-v2": [(0, "overall", "overall"), (1, "new", "new pairs"),
                               (2, "low_history", "low-history")],
              "GoogleLocal": [(1, "new", "new pairs (= overall)"), (2, "low_history", "low-history")]}
    splits = {"tgbl-wiki-v2": ["val", "test"], "GoogleLocal": ["test"]}
    row_axes = {}
    for r, ds in enumerate(layout):
        start = t0(ds)
        series = {sp: load(ds, sp) for sp in splits[ds]}
        test_start = series["test"][0]["bins"][0]["t_lo"]
        axs = []
        for col, g, title in layout[ds]:
            ax = fig.add_subplot(gs[r, col], sharey=axs[0] if axs else None)
            axs.append(ax)
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ax.tick_params(length=0)
            ax.axhspan(-EPS, EPS, color=BAND, lw=0, zorder=1)
            ax.axhline(0, color=INK2, lw=0.8, zorder=2)
            for sp, (res, src) in series.items():
                xs, ds_, lo_, hi_ = [], [], [], []
                for b in res["bins"]:
                    gr = b["groups"][g]
                    xs.append(((b["t_lo"] + b["t_hi"]) / 2 - start) / 86400)
                    ds_.append(gr["diff"]), lo_.append(gr["boot_lo"]), hi_.append(gr["boot_hi"])
                ax.vlines(xs, lo_, hi_, color=color, lw=1.6 if sp == "test" else 1.2, zorder=3,
                          alpha=1.0 if sp == "test" else 0.75)
                ax.plot(xs, ds_, "o", ms=4.6, color=color, mfc=color if sp == "test" else "white", mec=color
                        if sp == "val" else "white", mew=1.0 if sp == "val" else 0.7, zorder=4, ls="")
                d6["series"].setdefault(f"{ds} {sp} ({res['view']})", {})[g] = {
                    "x_days": [round(v, 2) for v in xs], "diff": [r4(v) for v in ds_],
                    "boot_lo": [r4(v) for v in lo_], "boot_hi": [r4(v) for v in hi_], "source": rel(src)}
            if len(series) > 1:
                xb = (test_start - start) / 86400
                ax.axvline(xb, color=BASE, lw=0.8, zorder=1)
                ax.text(xb, 1.0, "val ", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                        fontsize=6.6, color=INK2)
                ax.text(xb, 1.0, " test", transform=ax.get_xaxis_transform(), ha="left", va="bottom",
                        fontsize=6.6, color=INK2)
            ax.set_title(f"wiki: {title}" if ds == "tgbl-wiki-v2" else f"{ds}:\n{title}", fontsize=7.6,
                         pad=11 if len(series) > 1 else 4)
            ax.set_xlabel("Days since end of training", fontsize=7.0)
            if ax is not axs[0]:
                plt.setp(ax.get_yticklabels(), visible=False)
        axs[0].set_ylabel("B − A MRR")
        row_axes[ds] = axs
    # legend in the empty cell
    lax = fig.add_subplot(gs[1, 0])
    lax.axis("off")
    handles = [Line2D([], [], color=color, marker="o", ls="", ms=4.6, mfc="white", mec=color,
                      label="val (outside the\nselection\nsubsample)"),
               Line2D([], [], color=color, marker="o", ls="", ms=4.6, mec="white", label="test"),
               Line2D([], [], color=color, lw=1.6, label="bootstrap 95% CI"),
               Patch(facecolor=BAND, label="±0.01 band")]
    lax.legend(handles=handles, loc="center left", bbox_to_anchor=(-0.2, 0.5), labelcolor=INK2, fontsize=6.4,
               handlelength=1.4, title="B − A in 10\nequal-count time\nbins per split", title_fontsize=6.6,
               alignment="left", labelspacing=0.8)
    lax.get_legend().get_title().set_color(INK2)
    save(fig, "fig7_time_bins")


# ---- F7: 10% labels on wiki ----------------------------------------------------------------------------------
def fig7():
    ds = "tgbl-wiki-v2"
    setups = [("A_scratch_frac10", "A_scratch"), ("B_jepa_ft_frac10", "B_jepa_ft"), ("D_cpc_ft_frac10", "D_cpc_ft")]
    fig = plt.figure(figsize=(FIG_W, 3.4))
    gs = GridSpec(1, 4, figure=fig, width_ratios=[2.0, 1, 1, 1], wspace=0.5)
    ax = fig.add_subplot(gs[0, 0])
    ygrid(ax)
    d7 = DATA["fig5_wiki_10pct_labels"] = {"curves": {}, "test": {}}
    ls_map = {"A_scratch": "-", "B_jepa_ft": "-", "D_cpc_ft": (0, (3, 1.5))}
    for s, base in setups:
        for k in SEEDS:
            m = metrics(ds, s, k)
            v = [e["val_mrr"] for e in m["epochs"]]
            x = np.arange(1, len(v) + 1)
            top = base == "A_scratch"
            ax.plot(x, v, color=SETUP[base]["color"], lw=1.3 if top else 1.0, ls=ls_map[base],
                    zorder=5 if top else 3)
            stopped = m["epochs_run"] < 50
            ax.plot(x[-1], v[-1], "x" if stopped else "o", color=SETUP[base]["color"], ms=4.5 if stopped else 3,
                    mew=1.3, zorder=6)
            d7["curves"].setdefault(s, {})[k] = {"best_epoch": m["best_epoch"], "epochs_run": m["epochs_run"],
                                                 "best_val_mrr": r4(max(v)), "n_train_events": m["n_train_events"],
                                                 "val_n": m["epochs"][0]["val_n"]}
        d7["curves"][s]["source"] = f"runs/{ds}/{s}/seed0-4/metrics.json [epochs[].val_mrr, best_epoch, epochs_run]"
    ax.axhspan(0.17, 0.19, color=BAND, lw=0, zorder=1)
    ax.text(50, 0.168, "plateau ≈ 0.18", ha="right", va="top", fontsize=6.2, color=INK2)
    ax.annotate("stopped on the plateau\nby patience 5:\nA, all 5 seeds (ep. 8–10)\nD, seed 4 (ep. 8)",
                xy=(9, 0.172), xytext=(12, 0.06), fontsize=6.2, color=INK, linespacing=1.25,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, shrinkA=1, shrinkB=2))
    ax.set_xlim(0, 51)
    ax.set_ylim(0.05, 0.42)
    ax.set_xlabel("Fine-tuning epoch")
    ax.set_ylabel("Val MRR (2,000-event\nselection subsample)")
    ax.set_title("Val MRR per epoch")
    keymap = {"mrr": "overall", "mrr_new": "new", "mrr_low_history": "low_history"}
    for c, (key, title) in enumerate(GROUPS):
        a = fig.add_subplot(gs[0, c + 1])
        ygrid(a)
        for i, (s, base) in enumerate(setups):
            vals = per_seed(ds, s, key)
            m_, h_ = point_range(a, i, vals, base, mean_ms=5.5)
            d7["test"].setdefault(s, {})[key] = {"mean": r4(m_), "t_half": r4(h_), "per_seed": [r4(v) for v in vals]}
        a.set_xticks(range(3), [SETUP[b]["short"] for _, b in setups])
        a.tick_params(axis="x", labelcolor=INK)
        a.set_xlim(-0.5, 2.6)
        a.set_title({"mrr": "Test MRR:\noverall", "mrr_new": "Test MRR:\nnew pairs",
                     "mrr_low_history": "Test MRR:\nlow-history"}[key])
    for s, _ in setups[1:]:
        st, src = stat(ds, s, "A_scratch_frac10")
        d7.setdefault("diff_vs_A_frac10", {})[s] = {g: {k: r4(st[g][k]) for k in ("diff", "boot_lo", "boot_hi",
                                                                                   "t_lo", "t_hi")}
                                                    for g in ("overall", "new", "low_history")}
        d7["diff_vs_A_frac10"][s]["source"] = rel(src)
    handles = [Line2D([], [], color=SETUP[b]["color"], lw=1.2, ls=ls_map[b], marker=SETUP[b]["marker"], ms=4.5,
                      label=lab) for b, lab in (("A_scratch", "A (scratch), 10% labels"),
                                                 ("B_jepa_ft", "B (JEPA + FT), 10% labels"),
                                                 ("D_cpc_ft", "D (CPC + FT), 10% labels"))]
    handles += [Line2D([], [], color=INK2, marker="x", ls="", ms=4.5, mew=1.3, label="run stopped early"),
                Line2D([], [], color=INK2, marker="o", ls="", ms=3, label="run hit 50-epoch cap")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), labelcolor=INK2,
               fontsize=6.8, columnspacing=1.1, handlelength=2.0)
    fig.subplots_adjust(bottom=0.27, top=0.88, left=0.1, right=0.99)
    save(fig, "fig5_wiki_10pct_labels")


# ---- S1: pair features (supplementary) -----------------------------------------------------------------------
def figS1():
    pairs = [("A_scratch", "A_scratch_pairfeats"), ("B_jepa_ft", "B_jepa_ft_pairfeats"),
             ("C_jepa_frozen", "C_jepa_frozen_pairfeats"), ("D_cpc_ft", "D_cpc_ft_pairfeats")]
    dss = ["tgbl-wiki-v2", "tgbl-uci"]
    fig, axes = plt.subplots(2, 3, figsize=(FIG_W, 4.2))
    dS = DATA["figS1_pair_features"] = {}
    for r, ds in enumerate(dss):
        eb = {k: metrics(ds, f"edgebank_{k}", 0)["test"] for k in ("tw", "unlimited")}
        for c, (key, title) in enumerate(GROUPS):
            ax = axes[r, c]
            ygrid(ax)
            top = 0
            for i, (s, spf) in enumerate(pairs):
                if not has(ds, spf):
                    continue
                m, h = tci(per_seed(ds, spf, key))
                m0, _ = tci(per_seed(ds, s, key))
                ax.bar(i, m, width=0.68, color=SETUP[s]["color"], lw=0, zorder=2)
                ax.errorbar(i, m, yerr=h, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.2, zorder=4)
                ax.plot(i, m0, "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=5)
                top = max(top, m + h, m0)
                dS.setdefault(ds, {}).setdefault(spf, {})[key] = {"mean": r4(m), "t_half": r4(h),
                                                                  "without_pair_feats": r4(m0)}
            ax.axhline(eb["tw"][key], color=INK, lw=0.9, ls=(0, (4, 2)), zorder=5)
            ax.axhline(eb["unlimited"][key], color=INK, lw=1.1, ls=(0, (1, 1.6)), zorder=5)
            top = max(top, eb["tw"][key], eb["unlimited"][key])
            ax.set_ylim(0, top * 1.12)
            ax.set_xticks(range(4), [SETUP[s]["short"] for s, _ in pairs])
            ax.tick_params(axis="x", labelcolor=INK)
            ax.set_xlim(-0.6, 3.6)
            if r == 0:
                ax.set_title(title)
            if c == 0:
                ax.set_ylabel(f"{'wiki' if ds == 'tgbl-wiki-v2' else 'uci'} ({ds})\nTest MRR")
    handles = [Patch(color=SETUP[s]["color"], label=f"{SETUP[s]['short']} + pair features") for s, _ in pairs]
    handles += [Line2D([], [], color=INK, marker="o", mfc="white", ls="", ms=5, label="same setup, no pair features"),
                Line2D([], [], color=INK, lw=0.9, ls=(0, (4, 2)), label="EdgeBank, time window"),
                Line2D([], [], color=INK, lw=1.1, ls=(0, (1, 1.6)), label="EdgeBank, unlimited")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0), labelcolor=INK2,
               columnspacing=1.0, fontsize=6.8)
    fig.tight_layout(rect=(0, 0, 1, 0.875), h_pad=1.2, w_pad=0.6)
    save(fig, "figS1_pair_features")


def main():
    fig2()   # -> fig1_b_minus_a
    fig1()   # -> fig2_main_results
    fig3()   # -> fig3_compute_matching_wiki
    fig5()   # -> fig4_googlelocal_per_seed
    fig7()   # -> fig5_wiki_10pct_labels
    fig4()   # -> fig6_pretraining_rankme
    fig6()   # -> fig7_time_bins
    figS1()  # -> figS1_pair_features
    (OUT / "figure_data.json").write_text(json.dumps(DATA, indent=1, ensure_ascii=False))
    print(f"wrote {rel(OUT / 'figure_data.json')}")


if __name__ == "__main__":
    main()
