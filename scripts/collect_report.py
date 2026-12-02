"""Collect the experiment report from a local runs/ + logs/ tree (logs/ as written by scripts/run_plan.py, or by
scripts/modal_sweep.py for the earlier Modal runs; Modal itself is not needed).

python scripts/collect_report.py [--runs runs] [--logs logs] [--datasets tgbl-wiki-v2 tgbl-uci GoogleLocal]
                                 [--code-commit <frozen commit>] > report.md

Prints markdown. Per dataset: edge features (use_edge_feat from each run's config.yaml, edge_dim from metrics.json);
summarize.py tables for test, val and val_excl_sel (val events outside the early-stopping subsample): the per-setup
table always, then the paired delta tables of DELTAS whose reference and at least one setup exist (a summarize.py
failure is shown with its exit code and stderr); EdgeBank (run_edgebank.py values from metrics.json, TGB-protocol
values parsed from the latest succeeded attempt log of the edgebank_tgb_reference_bs* jobs); the A_long check
(epochs_run == train.min_epochs == train.epochs in its config.yaml); pretraining collapse metrics (final epoch, init,
minimum context RankMe and its epoch, epochs run vs pretrain.epochs).

Then, over the listed datasets: the per-run table (latest attempt per run dir; a run resumed after preemption spans
several attempts: "wall min" sums its resume chain, "all attempts" every attempt of the run dir), per-setup resources
for CHECK-IN 2 (median wall-clock, max GPU memory, max RSS), the single-commit check (scripts/stats.py's rule: state
succeeded, one code commit, not dirty, no code change during the run, no missing outputs, also over resume chains;
against --code-commit when given) and every failed / lost / killed attempt. "runs in container" is the number of runs
sharing the GPU (always 1 with run_plan.py).
"""
import argparse
import functools
import importlib.util
import json
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

DELTAS = [
    (["B_jepa_ft", "C_jepa_frozen", "D_cpc_ft"], "A_scratch"),
    (["B_jepa_ft_pairfeats", "C_jepa_frozen_pairfeats", "D_cpc_ft_pairfeats"], "A_scratch_pairfeats"),
    (["B_jepa_ft"], "D_cpc_ft"),  # JEPA vs CPC directly
    (["B_jepa_ft", "D_cpc_ft"], "A_long"),  # compute-matched baseline
    (["B_jepa_ft_frac10", "D_cpc_ft_frac10"], "A_scratch_frac10"),  # 10% labels
]
SPLITS = ["test", "val", "val_excl_sel"]
TGB_LINE = re.compile(r"\[tgb-protocol edgebank (\w+) (val|test)\] mrr=([0-9.]+) \(n=(\d+), bs=(\d+)\)")


def _load_stats():
    spec = importlib.util.spec_from_file_location("tgjepa_stats_script", Path(__file__).resolve().with_name("stats.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


st = _load_stats()


def read_json(f: Path):
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return None


def read_yaml(f: Path) -> dict:
    try:
        return yaml.safe_load(f.read_text()) or {}
    except (OSError, yaml.YAMLError):
        return {}


@functools.lru_cache(maxsize=None)
def summarize(runs: Path, split: str, delta=(), ref=None) -> tuple[str, str, int]:
    """(stdout, problem text, exit code) of one summarize.py call; delta: only the delta tables and warnings."""
    script = Path(__file__).resolve().parent / "summarize.py"
    cmd = [sys.executable, str(script), "--runs", str(runs), "--split", split]
    if delta:
        cmd += ["--delta", *delta, "--ref", ref, "--no-table"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    shown = " ".join(cmd[2:])
    if p.returncode != 0:
        return (p.stdout, f"\n**summarize.py FAILED (exit {p.returncode})**: `{shown}`\n\n```\n{p.stderr.strip()}\n```\n",
                p.returncode)
    if p.stderr.strip():
        return p.stdout, f"\nsummarize.py stderr (`{shown}`):\n\n```\n{p.stderr.strip()}\n```\n", 0
    return p.stdout, "", 0


def only_datasets(md: str, keep) -> str:
    """Keep the sections of summarize.py output whose heading names one of `keep`."""
    out, on = [], False
    for line in md.splitlines():
        if line.startswith("### "):
            on = any(f"### {d} " in line or f"### {d}:" in line for d in keep)
        if on:
            out.append(line)
    return "\n".join(out)


def summarize_section(runs: Path, ds: str) -> str:
    out = []
    for split in SPLITS:
        md, prob, rc = summarize(runs, split)
        sec = only_datasets(md, [ds])
        out.append(sec if sec.strip() or rc else f"\n_no {ds} run has split {split}_")
        if prob:
            out.append(prob)
        if not sec.strip():
            continue
        for delta, ref in DELTAS:
            if not (runs / ds / ref).exists() or not any((runs / ds / d).exists() for d in delta):
                continue
            md, prob, _ = summarize(runs, split, tuple(delta), ref)
            out.append(only_datasets(md, [ds]))
            if prob:
                out.append(prob)
    return "\n".join(o for o in out if o)


def edge_feat_line(runs: Path, ds: str) -> str:
    combos = Counter()
    for sd in sorted((runs / ds).glob("*/seed*")):
        if sd.parent.name.startswith("edgebank") or not (sd / "metrics.json").exists():
            continue
        cfg = read_yaml(sd / "config.yaml")
        m = read_json(sd / "metrics.json") or {}
        uef = cfg.get("use_edge_feat", "key absent")
        combos[(str(uef).lower(), str(m.get("edge_dim", "?")))] += 1
    if not combos:
        return ""
    parts = [f"use_edge_feat={u}, edge_dim={e}: {n} runs" for (u, e), n in sorted(combos.items())]
    return f"Edge features (learned runs; EdgeBank never uses them): {'; '.join(parts)}.\n"


def latest_succeeded(run_log_dir: Path):
    best = None
    for f in run_log_dir.glob("attempt*.json"):
        a = read_json(f)
        if a and a.get("state") == "succeeded" and (best is None or a.get("attempt", 0) > best.get("attempt", 0)):
            best = a
    return best


def edgebank_section(runs: Path, logs: Path, ds: str) -> str:
    cols = [("val", "unlimited"), ("val", "tw"), ("test", "unlimited"), ("test", "tw")]
    rows = []
    vals = {}
    for setup, mode in (("edgebank_unlimited", "unlimited"), ("edgebank_tw", "tw")):
        for sd in sorted((runs / ds / setup).glob("seed*")):
            m = read_json(sd / "metrics.json") or {}
            for split in ("val", "test"):
                if isinstance(m.get(split), dict):
                    vals[(split, mode)] = m[split].get("mrr")
    if vals:
        rows.append(["`run_edgebank.py` (strict time)"] + [fmt4(vals.get(c)) for c in cols])
    for d in sorted((logs / runs.name / ds).glob("edgebank_tgb_reference_bs*/seed*")):
        a = latest_succeeded(d)
        label = f"`edgebank_tgb_reference.py` ({d.parent.name})"
        if a is None:
            rows.append([label + ": no succeeded attempt", "-", "-", "-", "-"])
            continue
        log = d / f"attempt{a.get('attempt')}.log"
        tgb, bs = {}, set()
        try:
            for line in log.read_text(errors="replace").splitlines():
                mt = TGB_LINE.search(line)
                if mt:
                    mode = "tw" if mt.group(1) == "fixed_time_window" else mt.group(1)
                    tgb[(mt.group(2), mode)] = float(mt.group(3))
                    bs.add(mt.group(5))
        except OSError:
            pass
        label = f"`edgebank_tgb_reference.py --bs {','.join(sorted(bs)) or '?'}` (attempt {a.get('attempt')})"
        rows.append([label] + [fmt4(tgb.get(c)) for c in cols])
    if not rows:
        return ""
    return (f"\n### {ds}: EdgeBank\n\n" + st.md_table(["", "val ∞", "val tw", "test ∞", "test tw"], rows) + "\n")


def fmt4(v) -> str:
    return "-" if v is None else f"{v:.4f}"


def a_long_section(runs: Path, ds: str) -> str:
    rows, ns, bad = [], set(), 0
    for sd in sorted((runs / ds / "A_long").glob("seed*")):
        m = read_json(sd / "metrics.json")
        if m is None:
            continue
        tr = read_yaml(sd / "config.yaml").get("train", {})
        er, ep, me = m.get("epochs_run"), tr.get("epochs"), tr.get("min_epochs")
        ok = er is not None and er == ep == me
        bad += not ok
        ns.add(me)
        rows.append([sd.name[4:], er, ep, me, "ok" if ok else "**FAIL**"])
    if not rows:
        return ""
    head = (f"\n### {ds}: A_long check (epochs_run == train.min_epochs == train.epochs)\n\n"
            f"N = {', '.join(str(n) for n in sorted(ns, key=str))}; {'all ok' if not bad else f'{bad} FAILED'}\n\n")
    return head + st.md_table(["seed", "epochs_run", "train.epochs", "train.min_epochs", "check"], rows) + "\n"


def collapse_table(runs: Path, ds: str) -> str:
    rows = []
    nan = float("nan")
    for sd in sorted((runs / ds).glob("pretrain*/seed*")):
        m = read_json(sd / "metrics.json")
        if not m or not m.get("epochs"):
            continue
        eps = m["epochs"]
        e = eps[-1]
        init = m.get("init_probe", {})
        mn = min(eps, key=lambda x: x.get("ctx_rankme", nan))
        planned = read_yaml(sd / "config.yaml").get("pretrain", {}).get("epochs", "?")
        vf = " ".join(f"{h}:{v:.3f}" for h, v in e.get("valid_frac", {}).items())
        rows.append([sd.parent.name, sd.name[4:], f"{len(eps)}/{planned}", f"{e['loss']:.4f}",
                     f"{init.get('ctx_rankme', nan):.1f}", f"{e['ctx_rankme']:.1f}",
                     f"{mn['ctx_rankme']:.1f} (ep {mn['epoch']})", f"{e['ctx_std']:.3f}", f"{e['ctx_mean_cos']:.3f}",
                     f"{e['tgt_rankme']:.1f}", vf, f"{m.get('train_minutes', nan):.1f}"])
    if not rows:
        return ""
    hdr = ["setup", "seed", "epochs run / pretrain.epochs", "loss", "ctx RankMe (init)", "ctx RankMe",
           "min ctx RankMe (epoch)", "ctx mean std", "ctx mean cos", "tgt RankMe", "valid-target frac per horizon",
           "train min"]
    return f"\n### {ds}: pretraining collapse metrics, final epoch\n\n" + st.md_table(hdr, rows) + "\n"


def run_records(logs: Path, prefix: str, datasets) -> list[dict]:
    """One record per run dir with a status.json: latest attempt, every attempt, the resume chain."""
    out = []
    for ds in datasets:
        for st_f in sorted((logs / prefix / ds).rglob("status.json")):
            status = read_json(st_f)
            if not status or "run_dir" not in status:
                continue
            attempts = [a for a in (read_json(f) for f in st_f.parent.glob("attempt*.json")) if a]
            attempts.sort(key=lambda a: a.get("attempt") or 0)
            chain = st.attempt_chain(st_f.parent, status)
            parts = Path(status["run_dir"]).parts
            out.append({"dir": st_f.parent, "rd": status["run_dir"], "status": status, "attempts": attempts,
                        "chain": chain, "dataset": parts[1] if len(parts) > 2 else ds,
                        "setup": parts[2] if len(parts) > 3 else "?"})
    return out


def _max(vals):
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def opt(v) -> str:
    return "-" if v is None else str(v)


def chain_stats(r: dict) -> dict:
    ch = [a for a in r["chain"] if not a.get("missing")]
    return {
        "wall": round(sum(a.get("wall_minutes") or 0 for a in ch), 2),
        "wall_all": round(sum(a.get("wall_minutes") or 0 for a in r["attempts"]), 2),
        "resumes": sum(1 for a in ch if a.get("resumed")),
        "killed": sum(1 for a in r["attempts"] if a.get("state") == "killed"),
        "gpu_mem": _max(a.get("gpu_mem_used_max_mib") for a in ch),
        "rss": _max(a.get("rss_max_mib") for a in ch),
        "chain": "→".join(str(a.get("attempt")) for a in reversed(r["chain"])),
    }


def runs_table(recs) -> tuple[str, list]:
    rows, issues = [], []
    for r in recs:
        s, c = r["status"], chain_stats(r)
        resumed_by = {a.get("resume_of"): a.get("attempt") for a in r["attempts"] if a.get("resumed")}
        for a in r["attempts"]:
            if a.get("state") != "succeeded":
                later = resumed_by.get(a.get("attempt"))
                issues.append(f"- {r['rd']} attempt {a.get('attempt')}: {a.get('state')} (exit {a.get('exit_code')}, "
                              f"launch {a.get('launch_id')}, {a.get('start')})"
                              f"{f' resumed by attempt {later}' if later else ''} {str(a.get('reason') or '')[:300]}")
        gpu = (s.get("gpu") or "").split(",")[0]
        rows.append([r["rd"], s.get("state"), len(r["attempts"]), c["chain"], c["resumes"], c["killed"], c["wall"],
                     c["wall_all"], gpu, str(s.get("code_commit"))[:10], str(s.get("commit"))[:10], s.get("env_key"),
                     opt(s.get("gpu_util_mean")), opt(c["gpu_mem"]), opt(c["rss"]), s.get("co_running_at_start")])
    hdr = ["run dir", "state", "attempts", "result chain", "resumes", "killed attempts", "wall min", "wall min (all attempts)",
           "GPU", "code commit", "launcher commit", "env key", "GPU util %", "GPU mem MiB", "RSS MiB",
           "runs in container"]
    return st.md_table(hdr, rows), issues


def resources_table(recs) -> str:
    """Per dataset and setup over succeeded runs: wall-clock of the result (resume chain), max GPU memory, max RSS."""
    by = defaultdict(list)
    for r in recs:
        if r["status"].get("state") == "succeeded":
            by[(r["dataset"], r["setup"])].append(chain_stats(r))
    rows = []
    for (ds, setup), cs in sorted(by.items()):
        w = [c["wall"] for c in cs]
        rows.append([ds, setup, len(cs), f"{statistics.median(w):.1f}", f"{min(w):.1f}–{max(w):.1f}",
                     opt(_max(c["gpu_mem"] for c in cs)), opt(_max(c["rss"] for c in cs)), sum(c["resumes"] for c in cs),
                     sum(c["killed"] for c in cs)])
    hdr = ["dataset", "setup", "succeeded runs", "median wall min", "wall min range", "max GPU mem MiB",
           "max RSS MiB", "resumes", "killed attempts"]
    return st.md_table(hdr, rows)


def commit_check(recs, code_commit) -> str:
    if not recs:
        return "no run logs"
    commits = defaultdict(list)
    probs = []
    for r in recs:
        commits[str(r["status"].get("code_commit"))].append(r["rd"])
        _, p = st.run_log_problems(r["dir"], code_commit, r["rd"])
        probs += [f"- {r['rd']}: {q}" for q in p]
        cc = {str(a.get("code_commit")) for a in r["chain"] if not a.get("missing")}
        if len(cc) > 1 and code_commit is None:
            probs.append(f"- {r['rd']}: resume chain spans code commits {sorted(cc)}")
    lines = [f"{len(recs)} run dirs; code commits: "
             + "; ".join(f"`{c[:12]}` ({len(v)} runs)" for c, v in sorted(commits.items(), key=lambda kv: -len(kv[1])))]
    single = len(commits) == 1 and not probs
    if code_commit is not None:
        single = single and st.same_commit(next(iter(commits)), code_commit)
        lines.append(f"Expected code commit: `{code_commit}`.")
    lines.append(f"**Single-commit check: {'passed' if single else 'FAILED'}.**")
    if len(commits) > 1:
        for c, v in sorted(commits.items()):
            lines.append(f"- `{c[:12]}`: {', '.join(v[:8])}{' ...' if len(v) > 8 else ''}")
    return "\n".join(lines) + ("\n\nProblems:\n" + "\n".join(probs) if probs else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--datasets", nargs="*", default=["tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"])
    ap.add_argument("--code-commit", help="frozen code commit for the single-commit check")
    args = ap.parse_args()
    runs, logs = Path(args.runs), Path(args.logs)
    for ds in args.datasets:
        print(f"\n## {ds}\n")
        print(edge_feat_line(runs, ds))
        print(summarize_section(runs, ds))
        print(edgebank_section(runs, logs, ds))
        print(a_long_section(runs, ds))
        print(collapse_table(runs, ds))
    recs = run_records(logs, runs.name, args.datasets)
    print("\n## Runs (latest attempt per run dir; wall min = the result's resume chain)\n")
    table, issues = runs_table(recs)
    print(table)
    print("\n## Resources per setup (succeeded runs; for CHECK-IN 2)\n")
    print(resources_table(recs))
    print("\n## Single-commit check\n")
    print(commit_check(recs, args.code_commit))
    print("\n## Failed / lost / killed attempts\n")
    print("\n".join(issues) if issues else "none")


if __name__ == "__main__":
    main()
