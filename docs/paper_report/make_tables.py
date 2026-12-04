"""LaTeX (booktabs) versions of the three main-paper tables of the TG-JEPA class report (round 2, code c669e8a).

Run from anywhere:
    python -I docs/paper_report/make_tables.py

Reads only
    runs/<dataset>/<setup>/seed<k>/metrics.json   (test MRR per seed, round 2)
    docs/stats/*.json                             (paired statistics, Holm, verdict; round 2)
and writes docs/paper_report/tables.tex. Values are rounded to 3 decimals from the unrounded results; the dataset
table is copied from report.md Section 2.1 (its sources are listed there). Needs numpy and scipy only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats as sps

ROOT = Path(__file__).resolve().parents[2]
RUNS, STATS = ROOT / "runs", ROOT / "docs" / "stats"
OUT = Path(__file__).resolve().parent / "tables.tex"
SEEDS = range(5)
DS = [("tgbl-wiki-v2", "tgbl-wiki-v2"), ("tgbl-uci", "tgbl-uci"), ("GoogleLocal", "GoogleLocal")]


def m(ds, setup, seed):
    return json.loads((RUNS / ds / setup / f"seed{seed}" / "metrics.json").read_text())


def mean_half(ds, setup, key):
    x = np.array([m(ds, setup, k)["test"][key] for k in SEEDS], float)
    return x.mean(), sps.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def f3(v, sign=False):
    """3 decimals; a nonzero value below 0.001 in size keeps one significant digit (report convention)."""
    if 0 < abs(v) < 0.0005:
        s = f"{v:+.1g}" if sign else f"{v:.1g}"
        return s.replace("-", "$-$")
    s = f"{v:+.3f}" if sign else f"{v:.3f}"
    return s.replace("-", "$-$")


def ci(lo, hi):
    return f"[{f3(lo, True)}, {f3(hi, True)}]"


def table_datasets():
    return r"""% Table 1: datasets (source: report.md Section 2.1 and 2.4)
\begin{table}[t]
\centering
\small
\caption{Datasets. Splits are chronological (TGB: time quantiles 0.70/0.85; GoogleLocal: TGB-Seq's official split).
New pairs: test events whose (source, destination) pair has no earlier event. Low-history: the source has fewer than 5
earlier events.}
\label{tab:datasets}
\begin{tabular}{@{}lrrr@{}}
\toprule
 & tgbl-wiki-v2 & tgbl-uci & GoogleLocal \\
\midrule
Domain & user $\to$ Wikipedia page & sender $\to$ receiver & user $\to$ place \\
Nodes & 9,227 & 3,799 & 473,581 \\
Events & 157,474 & 59,835 & 1,913,967 \\
Train events & 110,232 & 41,884 & 1,802,833 \\
Val / test events & 23,621 / 23,621 & 8,975 / 8,976 & 67,588 / 43,546 \\
Time span & 31.0 days & 193.7 days & 23.2 years \\
Edge features used & 172-dim & none & none \\
Negatives per val/test event & 999 & 1,000 & 100 \\
New pairs in test & 10.8\% & 28.7\% & 100\% \\
Low-history test events & 2,493 & 430 & 4,933 \\
\bottomrule
\end{tabular}
\end{table}
"""


def table_verdict():
    holm = json.loads((STATS / "holm_primary.json").read_text())
    verdict = json.loads((STATS / "verdict.json").read_text())
    hp = {(t["dataset"], t["group"]): t["p_holm"] for t in holm["tests"]}
    lab = {(t["dataset"], t["group"]): t["label"] for t in verdict["tests"]}
    rows = []
    for ds, name in DS:
        ba = json.loads((STATS / f"{ds}_test_B_jepa_ft_vs_A_scratch.json").read_text())["views"]["all"]["groups"]
        p_long = STATS / f"{ds}_test_B_jepa_ft_vs_A_long.json"
        bl = json.loads(p_long.read_text())["views"]["all"]["groups"] if p_long.exists() else None
        for g, gname in (("new", "new pairs"), ("low_history", "low-history")):
            x = ba[g]
            long_cell = f3(bl[g]["diff"], True) if bl else "not run"
            rows.append(f"{name} & {gname} & {x['n_events']:,} & {f3(x['diff'], True)} & {ci(x['t_lo'], x['t_hi'])} & "
                        f"{ci(x['boot_lo'], x['boot_hi'])} & {hp[(ds, g)]:.3f} & {long_cell} & {lab[(ds, g)]} \\\\")
    body = "\n".join(rows)
    return r"""% Table 2: verdict (sources: docs/stats/<ds>_test_B_jepa_ft_vs_A_scratch.json, ..._vs_A_long.json,
% holm_primary.json, verdict.json)
\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\caption{The six pre-registered primary tests: B $-$ A in test MRR (JEPA pretraining + fine-tuning minus scratch),
5 seeds. t: per-seed paired t 95\% CI; bootstrap: paired circular block-bootstrap 95\% CI (blocks of 500 test events).
Holm: Holm-adjusted $p$ over the 6 tests, using $\max(p_t, p_\mathrm{boot})$. B $-$ A$_\mathrm{long}$: against the
compute-matched scratch baseline. Guard (repeated pairs: lower ends of both B $-$ A intervals above $-0.01$): met on
tgbl-wiki-v2, not met on tgbl-uci, n/a on GoogleLocal (no repeated pairs). ``Worse'' requires both intervals below 0 and
does not use the Holm step.}
\label{tab:verdict}
\resizebox{\linewidth}{!}{%  needs \usepackage{graphicx}
\begin{tabular}{@{}llrrccrrl@{}}
\toprule
Dataset & Group & $n$ & B $-$ A & t 95\% CI & Bootstrap 95\% CI & Holm $p$ & B $-$ A$_\mathrm{long}$ & Label \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}}
\end{table}
"""


def table_mrr():
    setups = {"tgbl-wiki-v2": ["A_scratch", "A_long", "B_jepa_ft", "C_jepa_frozen", "D_cpc_ft"],
              "tgbl-uci": ["A_scratch", "A_long", "B_jepa_ft", "C_jepa_frozen", "D_cpc_ft"],
              "GoogleLocal": ["A_scratch", "B_jepa_ft", "D_cpc_ft"]}
    label = {"A_scratch": "A (scratch)", "A_long": r"A$_\mathrm{long}$ (scratch, compute-matched)",
             "B_jepa_ft": "B (JEPA + fine-tune)", "C_jepa_frozen": "C (JEPA, frozen)",
             "D_cpc_ft": "D (CPC + fine-tune)"}
    keys = ["mrr", "mrr_new", "mrr_low_history"]
    lines = []
    for ds, name in DS:
        lines.append(r"\multicolumn{4}{@{}l}{\textit{" + name + (" (every test event is a new pair)" if ds == "GoogleLocal"
                                                                   else "") + r"}} \\")
        for s in setups[ds]:
            cells = []
            for k in keys:
                mu, h = mean_half(ds, s, k)
                cells.append(f"{f3(mu)} $\\pm$ {h:.3f}")
            lines.append(f"\\quad {label[s]} & " + " & ".join(cells) + r" \\")
        eb = [m(ds, f"edgebank_{v}", 0)["test"] for v in ("tw", "unlimited")]
        lines.append(r"\quad EdgeBank time window / unlimited & " + " & ".join(
            f"{eb[0][k]:.3f} / {eb[1][k]:.3f}" for k in keys) + r" \\")
        lines.append(r"\addlinespace")
    lines.pop()
    return r"""% Table 3: main test MRR (source: runs/<dataset>/<setup>/seed{0..4}/metrics.json [test.mrr, test.mrr_new,
% test.mrr_low_history]; EdgeBank from runs/<dataset>/edgebank_{tw,unlimited}/seed0/metrics.json)
\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4pt}
\caption{Test MRR, mean $\pm$ 95\% t half-width over 5 seeds. On GoogleLocal, overall = new pairs. A$_\mathrm{long}$
is A trained for as many epochs as B saw in pretraining + fine-tuning (59 on tgbl-wiki-v2, 47 on tgbl-uci); it was not
run on GoogleLocal, and C was not run there. EdgeBank sees every earlier event (strict time).}
\label{tab:mrr}
\begin{tabular}{@{}lccc@{}}
\toprule
Setup & Overall & New pairs & Low-history sources \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def main():
    tex = ("% Generated by docs/paper_report/make_tables.py (round 2, code commit c669e8a). Needs \\usepackage{booktabs} and \\usepackage{graphicx}.\n"
           "% Numbers are rounded to 3 decimals from the unrounded results.\n\n"
           + table_datasets() + "\n" + table_verdict() + "\n" + table_mrr())
    OUT.write_text(tex)
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
