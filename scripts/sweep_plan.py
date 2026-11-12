"""Write job plans (JSON) for scripts/modal_sweep.py. Every job is one README command line.

python scripts/sweep_plan.py gates --config configs/wiki.yaml --runs-root runs_bench/h100_k3 --out sweeps/x.json
python scripts/sweep_plan.py main  --config configs/wiki.yaml --seeds 0-4 --out sweeps/main_wiki.json

Job fields: run_dir (unique; = runs_root/<dataset>/<setup>/seed<k>), outputs (run dirs the command writes),
dataset, kind (gpu | gpu_large | cpu), argv, deps (run dirs that must have succeeded first), priority (higher
starts first). Fine-tune seed k depends on, and loads, the pretraining run of seed k.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LARGE = {"tgbl-review-v2"}  # datasets whose runs get a whole GPU (no packing) and a large-memory container


def dataset_of(config: str) -> str:
    m = re.search(r"^dataset:\s*(\S+)", Path(config).read_text(), re.M)
    if not m:
        raise SystemExit(f"{config} has no dataset key")
    return m.group(1)


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def _kind(ds: str) -> str:
    return "gpu_large" if ds in LARGE else "gpu"


def job(script, config, ds, runs_root, setup, seed, sets=(), extra=(), deps=(), priority=0, kind=None):
    rd = f"{runs_root}/{ds}/{setup}/seed{seed}"
    sets = list(sets)
    if runs_root != "runs":
        sets.append(f"runs_root={runs_root}")
    argv = ["python", script, "--config", config, "--seed", str(seed), "--setup-name", setup, *extra]
    if sets:
        argv += ["--set", *sets]
    argv.append("--no-progress")
    return {"run_dir": rd, "outputs": [rd], "dataset": ds, "kind": kind or _kind(ds), "argv": argv,
            "deps": list(deps), "priority": priority}


def seed_jobs(config, ds, runs_root, k, prefix="", sets=(), pretrain_sets=(), with_pairfeats=True, setups=None,
              priority=0, pretrain_dep_root=None):
    """The README sweep for one seed. `prefix`/`sets` define an ablation variant (setup names prefixed, extra
    overrides on every command); `pretrain_sets` go to the pretraining runs only. `setups` restricts which
    of A, pretrain_jepa, pretrain_cpc, B, C, D are emitted."""
    setups = setups or ["A", "pretrain_jepa", "pretrain_cpc", "B", "C", "D"]
    S = lambda name: f"{prefix}{name}"  # noqa: E731
    P = pretrain_dep_root or runs_root
    pj = f"{P}/{ds}/{S('pretrain_jepa')}/seed{k}"
    pc = f"{P}/{ds}/{S('pretrain_cpc')}/seed{k}"
    sup, pre = "scripts/train_supervised.py", "scripts/pretrain.py"
    pf = ["scorer.pair_feats=true"]
    out = []
    variants = [("", [])] + ([("_pairfeats", pf)] if with_pairfeats else [])
    if "A" in setups:
        for suf, extra in variants:
            out.append(job(sup, config, ds, runs_root, S(f"A_scratch{suf}"), k, [*sets, *extra], priority=priority + 1))
    if "pretrain_jepa" in setups:
        out.append(job(pre, config, ds, runs_root, S("pretrain_jepa"), k, [*sets, *pretrain_sets], priority=priority + 2))
    if "pretrain_cpc" in setups:
        out.append(job(pre, config, ds, runs_root, S("pretrain_cpc"), k, [*sets, *pretrain_sets, "pretrain.loss=infonce"],
                       priority=priority + 2))
    for key, name, ck, extra_flags in [("B", "B_jepa_ft", pj, []), ("C", "C_jepa_frozen", pj, ["--freeze-encoder"]),
                                       ("D", "D_cpc_ft", pc, [])]:
        if key not in setups:
            continue
        for suf, extra in variants:
            out.append(job(sup, config, ds, runs_root, S(f"{name}{suf}"), k, [*sets, *extra],
                           extra=["--init-encoder", f"{ck}/ckpt.pt", *extra_flags], deps=[ck], priority=priority))
    return out


def gates(args) -> list[dict]:
    ds = dataset_of(args.config)
    jobs = []
    if args.edgebank:
        rd = f"runs/{ds}/edgebank_unlimited/seed0"
        jobs.append({"run_dir": rd, "outputs": [rd, f"runs/{ds}/edgebank_tw/seed0"], "dataset": ds, "kind": "gpu",
                     "argv": ["python", "scripts/run_edgebank.py", "--config", args.config], "deps": [], "priority": 9})
        for bs in (1, 200):
            jobs.append({"run_dir": f"runs/{ds}/edgebank_tgb_reference_bs{bs}/seed0", "outputs": [], "dataset": ds,
                         "kind": "cpu", "argv": ["python", "scripts/edgebank_tgb_reference.py", "--config", args.config,
                                                 "--bs", str(bs)], "deps": [], "priority": 9})
    for s in args.gate_runs.split(","):
        if not s:
            continue
        if s == "A":
            jobs.append(job("scripts/train_supervised.py", args.config, ds, args.runs_root, "A_scratch", 0, priority=1))
        elif s == "A_pf":
            jobs.append(job("scripts/train_supervised.py", args.config, ds, args.runs_root, "A_scratch_pairfeats", 0,
                            ["scorer.pair_feats=true"], priority=1))
        elif s == "jepa":
            jobs.append(job("scripts/pretrain.py", args.config, ds, args.runs_root, "pretrain_jepa", 0, priority=2))
        else:
            raise SystemExit(f"unknown gate run {s}")
    return jobs


def main_sweep(args) -> list[dict]:
    ds = dataset_of(args.config)
    jobs = []
    for k in parse_seeds(args.seeds):
        jobs += seed_jobs(args.config, ds, args.runs_root, k, with_pairfeats=not args.no_pairfeats)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gates")
    g.add_argument("--config", required=True)
    g.add_argument("--runs-root", default="runs")
    g.add_argument("--edgebank", action="store_true", help="also gate 1 (run_edgebank) and gate 2 (TGB reference)")
    g.add_argument("--gate-runs", default="A,A_pf,jepa", help="comma list of A, A_pf, jepa (seed 0)")
    m = sub.add_parser("main")
    m.add_argument("--config", required=True)
    m.add_argument("--runs-root", default="runs")
    m.add_argument("--seeds", default="0-4")
    m.add_argument("--no-pairfeats", action="store_true")
    for p in (g, m):
        p.add_argument("--name", default=None)
        p.add_argument("--out", required=True)
    args = ap.parse_args()
    jobs = {"gates": gates, "main": main_sweep}[args.cmd](args)
    rds = [j["run_dir"] for j in jobs]
    assert len(rds) == len(set(rds)), "duplicate run dirs"
    plan = {"name": args.name or Path(args.out).stem, "jobs": jobs}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(plan, indent=1) + "\n")
    print(f"{args.out}: {len(jobs)} jobs")
    for j in jobs:
        print("  " + " ".join(j["argv"]) + (f"   [after {', '.join(j['deps'])}]" if j["deps"] else ""))


if __name__ == "__main__":
    main()
