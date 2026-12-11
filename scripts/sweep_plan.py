"""Write job plans (JSON) for scripts/run_plan.py. Every job is one README command line. Run from the repo root
(config paths go into the commands as given).

python scripts/sweep_plan.py lean                                        # HANDOFF.md section 5 -> sweeps/lean_*.json
python scripts/sweep_plan.py lean --a-long --config configs/wiki.yaml    # once B is done -> sweeps/lean_<ds>_along.json
python scripts/sweep_plan.py gates --config configs/wiki.yaml --runs-root runs_bench/h100_k3 --out sweeps/x.json
python scripts/sweep_plan.py main  --config configs/wiki.yaml --seeds 0-4 --out sweeps/main_wiki.json
python scripts/sweep_plan.py ablations --config configs/wiki.yaml --seeds 0-4 --out sweeps/ablations_wiki.json
python scripts/sweep_plan.py combine sweeps/main_wiki.json sweeps/main_uci.json --out sweeps/all.json
python scripts/sweep_plan.py followups                                   # FOLLOWUPS.md (Colab) -> sweeps/followups.json

Job fields: run_dir (unique; = runs_root/<dataset>/<setup>/seed<k>), outputs (run dirs the command writes),
dataset, kind (gpu | gpu_large | cpu), argv, deps (run dirs that must have succeeded first), priority (higher
starts first), resumable (optional; lean plans set it on every train_supervised.py / pretrain.py run: the run may
resume after preemption, see scripts/run_plan.py; not part of a run's identity). Fine-tune seed k depends on, and
loads, the pretraining run of seed k.

lean writes the plans of HANDOFF.md section 5 (seeds 0-4, default hyperparameters), built from the same helpers as
gates / main / ablations, so a run dir has the same argv in every plan:
  lean_gates                5a: EdgeBank (wiki, uci: also the TGB-protocol reference, --bs 1 and 200; GoogleLocal:
                            run_edgebank only) and wiki A_scratch / A_scratch_pairfeats seed 0
  lean_tgbl-wiki-v2,        5b: pretrain_jepa, pretrain_cpc, A, B, C, D, each with and without pair features
  lean_tgbl-uci
  lean_tgbl-wiki-v2_frac10  5c: A, B, D at train.train_frac=0.1; B / D load the main pretrain_jepa / pretrain_cpc
  lean_GoogleLocal          5d+5e: pretrain_jepa, pretrain_cpc, A, B, D (no pair features, no C)
Priorities: gates 400; GoogleLocal pretraining 300, B / D 250, A 240; wiki / uci pretraining 200, the rest 100;
frac10 50. Wiki A / A_pairfeats seed 0 are in lean_gates and lean_tgbl-wiki-v2: list lean_gates first (run_plan.py
keeps the first plan's entry). A dep outside the launch must already be done, so launch frac10 with lean_tgbl-wiki-v2.

lean --a-long (HANDOFF.md 3.2 item 1) reads the 5 B_jepa_ft runs of one dataset (metrics.json, config.yaml and
<logs-root>/<run dir>/status.json), refuses (exit 2) unless all succeeded cleanly at the frozen code commit with the
plan's argv after a completed pretraining of the same seed, and writes lean_<dataset>_along.json: A_long seeds 0-4 =
A_scratch with --set train.epochs=N train.min_epochs=N, N = pretrain.epochs + median(epochs_run of B).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

LARGE = {"tgbl-review-v2", "GoogleLocal"}  # datasets whose runs get a whole GPU (no packing): long runs on the critical path
REPO = Path(__file__).resolve().parents[1]
SUP, PRE = "scripts/train_supervised.py", "scripts/pretrain.py"
LEAN_CONFIGS = ("configs/wiki.yaml", "configs/uci.yaml", "configs/googlelocal.yaml")
LEAN_SEEDS = "0-4"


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


def seed_jobs(config, ds, runs_root, k, suffix="", sets=(), pretrain_sets=(), with_pairfeats=True, setups=None,
              priority=0, pretrain_suffix=None):
    """The README sweep for one seed. An ablation variant appends `suffix` to every setup name (A_scratch_L16,
    pretrain_jepa_L16, B_jepa_ft_L16, ...) and adds `sets` to every command; `pretrain_sets` go to the pretraining
    runs only. `setups` restricts which of A, pretrain_jepa, pretrain_cpc, B, C, D are emitted; fine-tunes load the
    pretraining run named with `pretrain_suffix` (default: `suffix`) of the same seed."""
    setups = setups or ["A", "pretrain_jepa", "pretrain_cpc", "B", "C", "D"]
    psuf = suffix if pretrain_suffix is None else pretrain_suffix
    pj = f"{runs_root}/{ds}/pretrain_jepa{psuf}/seed{k}"
    pc = f"{runs_root}/{ds}/pretrain_cpc{psuf}/seed{k}"
    sup, pre = "scripts/train_supervised.py", "scripts/pretrain.py"
    pf = ["scorer.pair_feats=true"]
    out = []
    variants = [("", [])] + ([("_pairfeats", pf)] if with_pairfeats else [])
    if "A" in setups:
        for v, extra in variants:
            out.append(job(sup, config, ds, runs_root, f"A_scratch{v}{suffix}", k, [*sets, *extra], priority=priority + 1))
    if "pretrain_jepa" in setups:
        out.append(job(pre, config, ds, runs_root, f"pretrain_jepa{suffix}", k, [*sets, *pretrain_sets], priority=priority + 2))
    if "pretrain_cpc" in setups:
        out.append(job(pre, config, ds, runs_root, f"pretrain_cpc{suffix}", k, [*sets, *pretrain_sets, "pretrain.loss=infonce"],
                       priority=priority + 2))
    for key, name, ck, extra_flags in [("B", "B_jepa_ft", pj, []), ("C", "C_jepa_frozen", pj, ["--freeze-encoder"]),
                                       ("D", "D_cpc_ft", pc, [])]:
        if key not in setups:
            continue
        for v, extra in variants:
            out.append(job(sup, config, ds, runs_root, f"{name}{v}{suffix}", k, [*sets, *extra],
                           extra=["--init-encoder", f"{ck}/ckpt.pt", *extra_flags], deps=[ck], priority=priority))
    return out


# Proposal ablations on wiki, in the proposal's order (higher priority first). Each compares B against A under
# the same setting; A is only rerun when the setting changes the model (model.* keys) or the supervised stage.
#   name: (suffix, sets on every command, sets on pretraining only, setups, pretrain suffix for the fine-tune)
ABLATIONS = {
    "L":         [(f"_L{L}", [f"model.L={L}"], [], ["A", "pretrain_jepa", "B"], None) for L in (16, 64, 128)],
    "predictor": [("_predmlp", [], ["predictor.type=mlp"], ["pretrain_jepa", "B"], None),
                  ("_pred4l", [], ["predictor.n_layers=4"], ["pretrain_jepa", "B"], None)],
    "frac":      [("_frac10", ["train.train_frac=0.1"], [], ["A", "B", "D"], "")],  # B, D load the main pretrain_*
    "d":         [(f"_d{d}", [f"model.d={d}"], [], ["A", "pretrain_jepa", "B"], None) for d in (128, 256)],
    "horizons":  [("_h1", [], ["pretrain.horizons=[1]"], ["pretrain_jepa", "B"], None),
                  ("_h12", [], ["pretrain.horizons=[1,2]"], ["pretrain_jepa", "B"], None)],
}
ABLATION_REFS = {"L": "A_scratch_L{}", "predictor": "A_scratch", "frac": "A_scratch_frac10", "d": "A_scratch_d{}",
                 "horizons": "A_scratch"}


def ablation_jobs(args) -> list[dict]:
    ds = dataset_of(args.config)
    names = args.which.split(",")
    jobs = []
    for rank, name in enumerate(names):
        for suffix, sets, psets, setups, psuf in ABLATIONS[name]:
            for k in parse_seeds(args.seeds):
                jobs += seed_jobs(args.config, ds, args.runs_root, k, suffix=suffix, sets=sets, pretrain_sets=psets,
                                  with_pairfeats=False, setups=setups, priority=args.base_priority - 10 * rank,
                                  pretrain_suffix=psuf)
    return jobs


def gates(args) -> list[dict]:
    ds = dataset_of(args.config)
    jobs = []
    if args.edgebank:
        rd = f"runs/{ds}/edgebank_unlimited/seed0"
        jobs.append({"run_dir": rd, "outputs": [rd, f"runs/{ds}/edgebank_tw/seed0"], "dataset": ds, "kind": "gpu",
                     "argv": ["python", "scripts/run_edgebank.py", "--config", args.config], "deps": [], "priority": 9})
        for bs in ((1, 200) if ds.startswith("tgbl-") else ()):  # TGB-protocol reference: py-tgb datasets only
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
        jobs += seed_jobs(args.config, ds, args.runs_root, k, with_pairfeats=not args.no_pairfeats,
                          priority=args.base_priority)
    if args.pretrain_priority is not None:
        for j in jobs:
            if j["argv"][1] == "scripts/pretrain.py":
                j["priority"] = args.pretrain_priority
    return jobs


# ----------------------------------------------------------------------------- lean round (HANDOFF.md section 5)
def refuse(msg: str):
    print(f"sweep_plan: {msg}", file=sys.stderr, flush=True)
    sys.exit(2)


def _lean(jobs: list[dict], priority) -> list[dict]:
    """Set the lean priority (an int, or job -> int) and mark the training / pretraining runs resumable."""
    for j in jobs:
        j["priority"] = priority(j) if callable(priority) else priority
        if j["argv"][1] in (SUP, PRE):
            j["resumable"] = True
    return jobs


def lean_plans(args) -> dict[str, list[dict]]:
    """{plan name (= file stem): jobs} for HANDOFF.md 5a-5e (module doc)."""
    wiki, uci, gl = LEAN_CONFIGS
    rr, seeds = args.runs_root, parse_seeds(LEAN_SEEDS)
    gate = []
    for cfg, runs in ((wiki, "A,A_pf"), (uci, ""), (gl, "")):
        gate += gates(argparse.Namespace(config=cfg, runs_root=rr, edgebank=True, gate_runs=runs))
    plans = {"lean_gates": _lean(gate, 400)}
    for cfg in (wiki, uci):
        ds = dataset_of(cfg)
        plans[f"lean_{ds}"] = _lean([j for k in seeds for j in seed_jobs(cfg, ds, rr, k)],
                                    lambda j: 200 if j["argv"][1] == PRE else 100)
    plans[f"lean_{dataset_of(wiki)}_frac10"] = _lean(ablation_jobs(argparse.Namespace(
        config=wiki, runs_root=rr, seeds=LEAN_SEEDS, which="frac", base_priority=50)), 50)
    ds, setups = dataset_of(gl), ["A", "pretrain_jepa", "pretrain_cpc", "B", "D"]
    plans[f"lean_{ds}"] = _lean([j for k in seeds for j in seed_jobs(gl, ds, rr, k, with_pairfeats=False, setups=setups)],
                                lambda j: 300 if j["argv"][1] == PRE else 250 if "--init-encoder" in j["argv"] else 240)
    seen = {}
    for jobs in plans.values():
        for j in jobs:
            o = seen.setdefault(j["run_dir"], j)
            assert (o["argv"], o.get("resumable")) == (j["argv"], j.get("resumable")), \
                f"{j['run_dir']} differs across plans"
    return plans


def code_paths() -> list[str]:
    """CODE_PATHS of scripts/run_plan.py (parsed, not imported)."""
    src = Path(__file__).with_name("run_plan.py")
    for node in ast.parse(src.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CODE_PATHS" for t in node.targets):
            return list(ast.literal_eval(node.value))
    refuse(f"no CODE_PATHS list in {src}")


def frozen_code_commit(repo: Path = REPO) -> str:
    """The code commit run_plan.py records for clean runs: the last commit touching CODE_PATHS
    (TGJEPA_RUNNER_CODE_COMMIT instead when set, as in run_plan.py)."""
    override = os.environ.get("TGJEPA_RUNNER_CODE_COMMIT")
    if override:
        return override
    # cwd instead of `git -C`: old cluster gits (1.8) lack it
    r = subprocess.run(["git", "log", "-1", "--format=%H", "--", *code_paths()], cwd=repo, capture_output=True,
                       text=True)
    if r.returncode != 0 or not r.stdout.strip():
        refuse(f"cannot read the code commit of {repo} ({r.stderr.strip() or 'no commit'}); pass --code-commit")
    return r.stdout.strip()


def commit_matches(recorded, want: str) -> bool:
    """Equal, or `want` (at least 7 hex digits) is a prefix of a recorded 40-digit commit (never of a +dirty one)."""
    if not isinstance(recorded, str):
        return False
    return recorded == want or (len(want) >= 7 and re.fullmatch(r"[0-9a-f]{40}", recorded) is not None
                                and recorded.startswith(want.lower()))


def _read(path: Path, loader):
    try:
        return loader(path.read_text())
    except (OSError, ValueError):
        return None


def a_long(args) -> list[dict]:
    """A_long seeds 0-4 (HANDOFF.md 3.2 item 1); refuses unless the 5 B_jepa_ft runs are complete and clean."""
    import yaml  # only here: the other subcommands stay standard-library only

    def load_yaml(text):
        try:
            return yaml.safe_load(text)
        except yaml.YAMLError as e:
            raise ValueError(e)

    ds = dataset_of(args.config)
    want = frozen_code_commit() if args.code_commit is None else args.code_commit
    seeds = parse_seeds(LEAN_SEEDS)
    problems, epochs_run, pre_epochs = [], {}, {}
    for k in seeds:
        (b,) = seed_jobs(args.config, ds, args.runs_root, k, with_pairfeats=False, setups=["B"])
        rd = b["run_dir"]
        st = _read(Path(args.logs_root) / rd / "status.json", json.loads)
        m = _read(Path(rd) / "metrics.json", json.loads)
        cfg = _read(Path(rd) / "config.yaml", load_yaml)
        why = []
        if not isinstance(st, dict):
            why.append(f"no {Path(args.logs_root) / rd / 'status.json'}")
        else:
            if st.get("state") != "succeeded":
                why.append(f"state {st.get('state')}")
            if not commit_matches(st.get("code_commit"), want):
                why.append(f"code commit {st.get('code_commit')} != {want}")
            if st.get("dirty"):
                why.append("dirty")
            if st.get("code_changed_during_run"):
                why.append(f"code changed during the run ({st['code_changed_during_run']})")
            if st.get("missing_outputs"):
                why.append(f"missing outputs {st['missing_outputs']}")
            if st.get("argv") != b["argv"]:
                why.append(f"argv {st.get('argv')} != the plan's {b['argv']}")
        if not isinstance(m, dict):
            why.append("no metrics.json")
        else:
            ep = m.get("epochs_run")
            if isinstance(ep, int) and not isinstance(ep, bool) and ep > 0:
                epochs_run[k] = ep
            else:
                why.append(f"epochs_run {ep!r}")
            if m.get("pretrain_completed") is not True:
                why.append(f"pretrain_completed {m.get('pretrain_completed')!r}")
            if m.get("pretrain_seed") != k:
                why.append(f"pretrain_seed {m.get('pretrain_seed')!r} != {k}")
        pe = (cfg.get("pretrain") or {}).get("epochs") if isinstance(cfg, dict) else None
        if not isinstance(cfg, dict):
            why.append("no config.yaml")
        elif not (isinstance(pe, int) and not isinstance(pe, bool) and pe > 0):
            why.append(f"config.yaml pretrain.epochs {pe!r}")
        else:
            pre_epochs[k] = pe
            if isinstance(m, dict) and m.get("pretrain_epoch") != pe:
                why.append(f"metrics pretrain_epoch {m.get('pretrain_epoch')!r} != config.yaml pretrain.epochs {pe}")
        if why:
            problems.append(f"  {rd}: " + "; ".join(why))
    if len(set(pre_epochs.values())) > 1:
        problems.append(f"  pretrain.epochs differs across seeds: {pre_epochs}")
    if problems:
        refuse(f"A_long needs the {len(seeds)} B_jepa_ft runs of {ds} succeeded cleanly at code commit {want}; "
               f"not ready:\n" + "\n".join(problems))
    pe, med = pre_epochs[seeds[0]], statistics.median(epochs_run.values())
    n = pe + int(med)
    print(f"{ds}: B_jepa_ft epochs_run (seeds {', '.join(map(str, seeds))}): "
          f"{', '.join(str(epochs_run[k]) for k in seeds)}; median {int(med)}")
    print(f"{ds}: N = pretrain.epochs {pe} + {int(med)} = {n}")
    return _lean([job(SUP, args.config, ds, args.runs_root, "A_long", k, [f"train.epochs={n}", f"train.min_epochs={n}"])
                  for k in seeds], 150)


# ----------------------------------------------------------------------------- Colab follow-ups (FOLLOWUPS.md)
FOLLOWUP_ROOT = "runs_colab"
FOLLOWUP_SEEDS = "5-9"  # FOLLOWUPS.md Changes 2026-12-09: fresh seeds, so F0 replicates round 2 (seeds 0-4)
BUDGET_MIN_PRIORITY = 650  # blocks F0-F2 (priorities 900-i, 800-i, 700-i; F3 starts at 600); F3-F5a and all GoogleLocal jobs are left out
FOLLOWUP_F3 = [("_pt60", ["pretrain.epochs=60"]), ("_h1", ["pretrain.horizons=[1]"]),
               ("_predmlp", ["predictor.type=mlp"])]


def followup_jobs(runs_root: str = FOLLOWUP_ROOT, seeds: str = FOLLOWUP_SEEDS) -> list[dict]:
    """FOLLOWUPS.md sections 2-3, seeds 5-9 (Changes, 2026-12-09), runs under runs_root (default runs_colab).

    Priorities (higher starts first; deps still apply): GoogleLocal seed 0's pretrain_cpc -> D chain starts at once
    (the critical path, one slot); then the blocks F0 > F1 > F2 > F3 > F4 > F5a, lowest seed first within a block;
    GoogleLocal's first seed's A runs after them; its other seeds last (the first cut by the stopping rule).
    Priorities subtract the seed's position (0-4), not the seed itself."""
    wiki, uci, gl = LEAN_CONFIGS
    W, U, G = dataset_of(wiki), dataset_of(uci), dataset_of(gl)
    rr, seed_list = runs_root, parse_seeds(seeds)
    jobs: list[dict] = []

    def add(block_jobs, prio):
        for j in block_jobs:
            j["priority"] = prio
            if j["argv"][1] in (SUP, PRE):
                j["resumable"] = True
        jobs.extend(block_jobs)

    def sj(cfg, ds, k, **kw):
        return seed_jobs(cfg, ds, rr, k, with_pairfeats=False, **kw)

    for i, k in enumerate(seed_list):
        pj = {ds: f"{rr}/{ds}/pretrain_jepa/seed{k}" for ds in (W, U)}
        # F0: Colab references
        for cfg, ds in ((wiki, W), (uci, U)):
            add(sj(cfg, ds, k, setups=["A", "pretrain_jepa", "B"]), 900 - i)
        # F1: wiki 10% labels, early stopping not before epoch 50 (A and B); B loads F0's pretrain_jepa
        add(sj(wiki, W, k, suffix="_frac10_min50", sets=["train.train_frac=0.1", "train.min_epochs=50"],
               setups=["A", "B"], pretrain_suffix=""), 800 - i)
        # F2: anti-collapse variance term (pretraining only), uci then wiki
        for cfg, ds in ((uci, U), (wiki, W)):
            add(sj(cfg, ds, k, suffix="_var01", pretrain_sets=["pretrain.var_weight=0.1"],
                   setups=["pretrain_jepa", "B"]), 700 - i)
        # F3: pretraining settings on wiki
        for suffix, psets in FOLLOWUP_F3:
            add(sj(wiki, W, k, suffix=suffix, pretrain_sets=psets, setups=["pretrain_jepa", "B"]), 600 - i)
        # F4: fine-tune from the EMA target encoder of F0's pretrain_jepa
        add([job(SUP, wiki, W, rr, "B_jepa_ft_ema", k, deps=[pj[W]],
                 extra=["--init-encoder", f"{pj[W]}/ckpt.pt", "--init-encoder-key", "target_encoder"])], 500 - i)
        # F5a: path features in the scratch model, wiki
        add([job(SUP, wiki, W, rr, "A_scratch_paths", k, ["scorer.path_feats=true"])], 400 - i)
        # F5b: GoogleLocal, path features with and without CPC pretraining
        pc = f"{rr}/{G}/pretrain_cpc/seed{k}"
        chain = sj(gl, G, k, setups=["pretrain_cpc", "D"]) + [
            job(SUP, gl, G, rr, "D_cpc_ft_paths", k, ["scorer.path_feats=true"], deps=[pc],
                extra=["--init-encoder", f"{pc}/ckpt.pt"])]
        scratch = sj(gl, G, k, setups=["A"]) + [job(SUP, gl, G, rr, "A_scratch_paths", k, ["scorer.path_feats=true"])]
        if i == 0:
            add(chain, 1000)
            add(scratch, 350)
        else:
            add(chain + scratch, 300 - i)
    return jobs


def budget_jobs(runs_root: str = FOLLOWUP_ROOT, seeds: str = FOLLOWUP_SEEDS) -> list[dict]:
    """The first Colab budget (FOLLOWUPS.md Changes, 2026-12-09): blocks F0-F2 on wiki and uci only. Same jobs,
    run dirs and priorities as followup_jobs, so later plans reuse these runs; F3-F5a and GoogleLocal come later."""
    gl = dataset_of(LEAN_CONFIGS[2])
    jobs = [j for j in followup_jobs(runs_root, seeds)
            if j["priority"] >= BUDGET_MIN_PRIORITY and j["run_dir"].split("/")[1] != gl]
    return jobs


def write_plan(out, jobs: list[dict], name: str | None = None) -> None:
    rds = [j["run_dir"] for j in jobs]
    assert len(rds) == len(set(rds)), "duplicate run dirs"
    plan = {"name": name or Path(out).stem, "jobs": jobs}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(plan, indent=1) + "\n")
    print(f"{out}: {len(jobs)} jobs")
    for j in jobs:
        print("  " + " ".join(j["argv"]) + (f"   [after {', '.join(j['deps'])}]" if j["deps"] else ""))


def main(argv=None):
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
    m.add_argument("--pretrain-priority", type=int, default=None,
                   help="priority of the pretraining runs (default: base + 2); set high to start long pretrains first")
    m.add_argument("--base-priority", type=int, default=100)
    a = sub.add_parser("ablations")
    a.add_argument("--config", required=True)
    a.add_argument("--runs-root", default="runs")
    a.add_argument("--seeds", default="0-4")
    a.add_argument("--which", default=",".join(ABLATIONS))
    a.add_argument("--base-priority", type=int, default=80)
    c = sub.add_parser("combine", help="merge several plan files into one launch")
    c.add_argument("plans", nargs="+")
    for p in (g, m, a, c):
        p.add_argument("--name", default=None)
        p.add_argument("--out", required=True)
    fu = sub.add_parser("followups", help="FOLLOWUPS.md plan (Colab) -> --out (default sweeps/followups.json)")
    fu.add_argument("--runs-root", default=FOLLOWUP_ROOT)
    fu.add_argument("--out", default="sweeps/followups.json")
    bu = sub.add_parser("followups-budget", help="FOLLOWUPS.md blocks F0-F2 only -> sweeps/followups_budget.json")
    bu.add_argument("--runs-root", default=FOLLOWUP_ROOT)
    bu.add_argument("--out", default="sweeps/followups_budget.json")
    le = sub.add_parser("lean", help="HANDOFF.md section 5 plans -> <out-dir>/lean_*.json")
    le.add_argument("--runs-root", default="runs")
    le.add_argument("--out-dir", default="sweeps")
    le.add_argument("--a-long", action="store_true", help="A_long plan of --config from its 5 finished B_jepa_ft runs")
    le.add_argument("--config", default=None, help="with --a-long: the dataset's config, e.g. configs/wiki.yaml")
    le.add_argument("--logs-root", default="logs", help="with --a-long: run_plan.py's logs dir")
    le.add_argument("--code-commit", default=None,
                    help="with --a-long: the frozen code commit, full or a prefix of >= 7 hex digits (default: the "
                         "last commit touching run_plan.py's CODE_PATHS)")
    args = ap.parse_args(argv)
    if args.cmd == "lean":
        if args.a_long != (args.config is not None):
            le.error("--config goes with --a-long (and only there)")
        if args.a_long:
            jobs = a_long(args)
            write_plan(Path(args.out_dir) / f"lean_{jobs[0]['dataset']}_along.json", jobs)
        else:
            for name, jobs in lean_plans(args).items():
                write_plan(Path(args.out_dir) / f"{name}.json", jobs)
        return
    if args.cmd == "followups":
        write_plan(args.out, followup_jobs(args.runs_root), "followups")
        return
    if args.cmd == "followups-budget":
        write_plan(args.out, budget_jobs(args.runs_root), "followups_budget")
        return
    if args.cmd == "combine":
        jobs = [j for f in args.plans for j in json.loads(Path(f).read_text())["jobs"]]
    else:
        jobs = {"gates": gates, "main": main_sweep, "ablations": ablation_jobs}[args.cmd](args)
    write_plan(args.out, jobs, args.name)


if __name__ == "__main__":
    main()
