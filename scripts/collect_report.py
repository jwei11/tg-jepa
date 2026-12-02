"""Collect the experiment report from a local runs/ + logs/ tree (logs/ as written by scripts/run_plan.py, or by
scripts/modal_sweep.py for the earlier Modal runs; Modal itself is not needed).

python scripts/collect_report.py [--runs runs] [--logs logs] [--datasets tgbl-wiki-v2 tgbl-uci GoogleLocal] > report.md

Prints markdown: summarize.py tables (test and val) with the paired delta tables, pretraining collapse metrics at
the final epoch per setup and seed, and a per-run table (state, attempts, wall-clock, GPU, commits) with every
failed / lost / killed / rerun attempt listed. "runs in container" is the number of runs sharing the GPU (always 1
with run_plan.py).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

DELTAS = [
    (["B_jepa_ft", "C_jepa_frozen", "D_cpc_ft"], "A_scratch"),
    (["B_jepa_ft_pairfeats", "C_jepa_frozen_pairfeats", "D_cpc_ft_pairfeats"], "A_scratch_pairfeats"),
    (["B_jepa_ft"], "D_cpc_ft"),  # JEPA vs CPC directly
]


def summarize(runs: Path, split: str, delta, ref) -> str:
    script = Path(__file__).resolve().parent / "summarize.py"
    cmd = [sys.executable, str(script), "--runs", str(runs), "--split", split]
    if delta:
        cmd += ["--delta", *delta, "--ref", ref]
    return subprocess.run(cmd, capture_output=True, text=True).stdout


def only_datasets(md: str, keep) -> str:
    """Keep the sections of summarize.py output whose heading names one of `keep`."""
    out, on = [], False
    for line in md.splitlines():
        if line.startswith("### "):
            on = any(f"### {d} " in line or f"### {d}:" in line for d in keep)
        if on:
            out.append(line)
    return "\n".join(out)


def collapse_table(runs: Path, ds: str) -> str:
    rows = []
    for sd in sorted((runs / ds).glob("pretrain*/seed*")):
        f = sd / "metrics.json"
        if not f.exists():
            continue
        m = json.loads(f.read_text())
        if not m.get("epochs"):
            continue
        e = m["epochs"][-1]
        init = m.get("init_probe", {})
        vf = " ".join(f"{h}:{v:.3f}" for h, v in e["valid_frac"].items())
        rows.append(f"| {sd.parent.name} | {sd.name[4:]} | {e['epoch']}/{len(m['epochs'])} | {e['loss']:.4f} | "
                    f"{init.get('ctx_rankme', float('nan')):.1f} | {e['ctx_rankme']:.1f} | {e['ctx_std']:.3f} | "
                    f"{e['ctx_mean_cos']:.3f} | {e['tgt_rankme']:.1f} | {vf} | {m.get('train_minutes', float('nan')):.1f} |")
    if not rows:
        return ""
    hdr = ("| setup | seed | epoch | loss | ctx RankMe (init) | ctx RankMe | ctx mean std | ctx mean cos | tgt RankMe | "
           "valid-target frac per horizon | train min |\n|" + "---|" * 11)
    return f"\n### {ds}: pretraining collapse metrics, final epoch\n\n{hdr}\n" + "\n".join(rows) + "\n"


def runs_table(logs: Path, prefix: str) -> tuple[str, list]:
    rows, issues = [], []
    base = logs / prefix
    for st_f in sorted(base.rglob("status.json")):
        if "launches" in st_f.parts:
            continue
        st = json.loads(st_f.read_text())
        rd = st["run_dir"]
        attempts = []
        for a in sorted(st_f.parent.glob("attempt*.json"), key=lambda p: int(p.stem[7:])):
            aj = json.loads(a.read_text())
            attempts.append(aj)
            if aj.get("state") != "succeeded":
                issues.append(f"- {rd} attempt {aj.get('attempt')}: {aj.get('state')} (exit {aj.get('exit_code')}, "
                              f"launch {aj.get('launch_id')}, {aj.get('start')}) {str(aj.get('reason') or '')[:300]}")
        gpu = (st.get("gpu") or "").split(",")[0]
        rows.append(f"| {rd} | {st.get('state')} | {len(attempts)} | {st.get('wall_minutes')} | {gpu} | "
                    f"{str(st.get('code_commit'))[:10]} | {str(st.get('commit'))[:10]} | {st.get('env_key')} | "
                    f"{st.get('gpu_util_mean')} | {st.get('gpu_mem_used_max_mib')} | {st.get('rss_max_mib')} | "
                    f"{st.get('co_running_at_start')} |")
    hdr = ("| run dir | state | attempts | wall min | GPU | code commit | launcher commit | env key | GPU util % | "
           "GPU mem MiB | RSS MiB | runs in container |\n|" + "---|" * 12)
    return hdr + "\n" + "\n".join(rows), issues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--datasets", nargs="*", default=["tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"])
    args = ap.parse_args()
    runs, logs = Path(args.runs), Path(args.logs)
    for ds in args.datasets:
        print(f"\n## {ds}\n")
        for split in ["test", "val"]:
            first = True
            for delta, ref in DELTAS:
                if not (runs / ds / ref).exists() or not any((runs / ds / d).exists() for d in delta):
                    continue
                md = only_datasets(summarize(runs, split, delta, ref), [ds])
                if not first:  # the per-setup table is identical each time: keep only the delta part
                    md = md[md.find("paired"):] if "paired" in md else ""
                    md = "### " + ds + ": " + md if md else ""
                print(md)
                first = False
        print(collapse_table(runs, ds))
    print("\n## Runs (latest attempt per run dir)\n")
    table, issues = runs_table(logs, "runs")
    print(table)
    print("\n## Failed / lost / rerun attempts\n")
    print("\n".join(issues) if issues else "none")


if __name__ == "__main__":
    main()
