"""Compute projection for the LEAN-plan design on datasets we did not run.

Read-only on the repo. Run:
    <verify-env>/bin/python -I project.py [--out results.json]

Design projected (same as GoogleLocal in round 2): per seed pretrain_jepa + pretrain_cpc (30 epochs each) and
fine-tunes A_scratch, B_jepa_ft, D_cpc_ft (early stopping, patience 5, cap 50 epochs), 5 seeds, no pair features,
same model (d=172, L=32, id embedding table num_nodes x 172), batch 200, on one NVIDIA L40S per run.

Step 1 measures rates from the attempt logs (round 2 = Sherlock, code c669e8a; round 1 = Modal L40S, code 9874b7c).
Step 2 projects GPU-hours, dollars, wall-clock and memory for each unrun dataset.
"""
from __future__ import annotations

import argparse
import glob
import heapq
import json
import math
import re
import statistics as st
from pathlib import Path

REPO = Path("/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean")

# ----------------------------------------------------------------------------------------------- step 1: parse logs
RE_DATA = re.compile(r"\[data\] (\S+): (\d+) (?:node ids|nodes), (\d+) events \(train (\d+) / val (\d+) / test (\d+)\)")
RE_SUP = re.compile(r"\[epoch (\d+)\] .*train ([\d.]+)s val ([\d.]+)s")
RE_PRE = re.compile(r"\[epoch (\d+)\] loss=.* ([\d.]+)s$")
RE_FIN = re.compile(r"\[final (val|test)\] .* n=(\d+) .*seconds=([\d.]+)")


def short_gpu(g):
    for k in ["L40S", "H100", "A40", "A100"]:
        if k in (g or ""):
            return k
    return g or "cpu"


def parse_attempt(js_path: str) -> dict:
    j = json.loads(Path(js_path).read_text())
    rec = dict(json=js_path, state=j.get("state"), gpu=short_gpu(j.get("gpu")), host=j.get("host"),
               wall_min=j.get("wall_minutes"), gpu_mem=j.get("gpu_mem_used_max_mib"), rss=j.get("rss_max_mib"),
               resumed=bool(j.get("resumed")), ep_train=[], ep_val=[], final={}, data=None)
    logp = Path(js_path[:-5] + ".log")
    if logp.exists():
        for line in logp.read_text(errors="replace").splitlines():
            m = RE_DATA.search(line)
            if m:
                rec["data"] = dict(nodes=int(m.group(2)), E=int(m.group(3)), n_train=int(m.group(4)),
                                   n_val=int(m.group(5)), n_test=int(m.group(6)))
            m = RE_SUP.search(line)
            if m:
                rec["ep_train"].append(float(m.group(2)))
                rec["ep_val"].append(float(m.group(3)))
                continue
            m = RE_PRE.search(line)
            if m and "ctx_rankme" in line:
                rec["ep_train"].append(float(m.group(2)))
                continue
            m = RE_FIN.search(line)
            if m:
                rec["final"][m.group(1)] = dict(n=int(m.group(2)), secs=float(m.group(3)))
    return rec


def collect(rnd: str, logroot: Path, runroot: Path) -> list[dict]:
    rows = []
    for js in sorted(glob.glob(str(logroot / "*" / "*" / "seed*" / "attempt*.json"))):
        p = Path(js)
        r = parse_attempt(js)
        r.update(round=rnd, ds=p.parent.parent.parent.name, setup=p.parent.parent.name, seed=int(p.parent.name[4:]))
        mp = runroot / r["ds"] / r["setup"] / p.parent.name / "metrics.json"
        if mp.exists():
            m = json.loads(mp.read_text().replace("NaN", "null"))
            r["epochs_run"] = m.get("epochs_run")
            r["n_train_events"] = m.get("n_train_events")
        rows.append(r)
    return rows


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def med_epoch(rows):
    xs = [x for r in rows for x in r["ep_train"]]
    return st.median(xs) if xs else float("nan")


def measure() -> dict:
    rows = collect("r2", REPO / "logs" / "runs", REPO / "runs") + collect("r1", REPO / "round1" / "logs" / "runs", REPO / "round1" / "runs")
    M = {"rows": len(rows)}
    GL = dict(N=473_581, E=1_913_967, n_train=1_802_833, n_val=67_588, n_test=43_546, K=100)
    WIKI = dict(N=9_227, n_train=110_232, n_val=23_621, n_test=23_621, K=999)
    UCI = dict(N=3_799, n_train=41_884, n_val=8_975, n_test=8_976, K=1000)
    M["GL"], M["WIKI"], M["UCI"] = GL, WIKI, UCI
    steps = lambda n: math.ceil(n / 200)

    # --- GoogleLocal, round 2, L40S (every GoogleLocal attempt is L40S)
    gl = {}
    for s in ["pretrain_jepa", "pretrain_cpc", "A_scratch", "B_jepa_ft", "D_cpc_ft"]:
        rs = sel(rows, round="r2", ds="GoogleLocal", setup=s)
        assert all(r["gpu"] == "L40S" for r in rs)
        eps = {}
        for r in rs:
            if r.get("epochs_run") is not None:
                eps[r["seed"]] = r["epochs_run"]
        per_seed_med = [med_epoch(sel(rs, seed=k)) for k in range(5)]
        val_ep = [x for r in rs for x in r["ep_val"]]
        fin_v = [r["final"]["val"]["secs"] for r in rs if "val" in r["final"]]
        fin_t = [r["final"]["test"]["secs"] for r in rs if "test" in r["final"]]
        clean = [r for r in rs if r["state"] == "succeeded" and not r["resumed"]]
        overhead = [r["wall_min"] * 60 - sum(r["ep_train"]) - sum(r["ep_val"]) - sum(v["secs"] for v in r["final"].values()) for r in clean]
        overhead_frac = [o / (r["wall_min"] * 60) for o, r in zip(overhead, clean)]
        gl[s] = dict(
            attempts=len(rs), killed=sum(r["state"] == "killed" for r in rs),
            gpu_h_all_attempts=sum(r["wall_min"] for r in rs) / 60,
            gpu_h_killed=sum(r["wall_min"] for r in rs if r["state"] == "killed") / 60,
            epochs=[eps[k] for k in sorted(eps)],
            s_per_epoch_median=med_epoch(rs), s_per_epoch_seed_medians=per_seed_med,
            s_per_epoch_min=min(x for r in rs for x in r["ep_train"]), s_per_epoch_max=max(x for r in rs for x in r["ep_train"]),
            ms_per_step=med_epoch(rs) / steps(GL["n_train"]) * 1e3,
            s_per_Mevents_epoch=med_epoch(rs) / (GL["n_train"] / 1e6),
            val_subsample_s=st.median(val_ep) if val_ep else None,
            final_val_s=st.median(fin_v) if fin_v else None, final_test_s=st.median(fin_t) if fin_t else None,
            overhead_s=overhead, overhead_frac=overhead_frac,
            gpu_mem_max=max(r["gpu_mem"] or 0 for r in rs),
            rss_clean_max=max((r["rss"] or 0) for r in rs if not r["resumed"]),
            rss_resumed_max=max([(r["rss"] or 0) for r in rs if r["resumed"]] or [0]),
        )
    M["gl"] = gl
    M["gl_total_gpu_h"] = sum(v["gpu_h_all_attempts"] for v in gl.values())
    M["gl_killed_gpu_h"] = sum(v["gpu_h_killed"] for v in gl.values())
    eb = sel(rows, round="r2", ds="GoogleLocal", setup="edgebank_unlimited")
    M["gl_edgebank_gpu_h"] = sum(r["wall_min"] for r in eb) / 60

    # --- evaluation rate, seconds per (event x candidate), full-split final evals
    ev = {}
    for name, ds, gpu, rnd, info in [("GoogleLocal L40S r2", "GoogleLocal", "L40S", "r2", GL),
                                     ("wiki L40S r2 (gate runs)", "tgbl-wiki-v2", "L40S", "r2", WIKI),
                                     ("wiki L40S r1 (Modal)", "tgbl-wiki-v2", "L40S", "r1", WIKI),
                                     ("uci L40S r1 (Modal)", "tgbl-uci", "L40S", "r1", UCI),
                                     ("wiki H100 r2", "tgbl-wiki-v2", "H100", "r2", WIKI),
                                     ("uci A40 r2", "tgbl-uci", "A40", "r2", UCI)]:
        rs = [r for r in rows if r["round"] == rnd and r["ds"] == ds and r["gpu"] == gpu and "test" in r["final"]
              and "pairfeats" not in r["setup"]]
        t = [r["final"]["test"]["secs"] for r in rs]
        v = [r["final"]["val"]["secs"] for r in rs]
        c = info["K"] + 1
        ev[name] = dict(n_runs=len(rs), test_s=st.median(t), val_s=st.median(v),
                        us_per_cand_test=st.median(t) / (info["n_test"] * c) * 1e6,
                        us_per_cand_val=st.median(v) / (info["n_val"] * c) * 1e6)
    M["eval"] = ev
    M["eval_rate_L40S_us"] = st.median([ev[k]["us_per_cand_test"] for k in ev if "L40S" in k] +
                                       [ev[k]["us_per_cand_val"] for k in ev if "L40S" in k])

    # --- cross-checks: per-step times on other datasets / GPUs
    cc = {}
    for name, ds, gpu, rnd, info in [("wiki L40S r2 (Sherlock, gate run)", "tgbl-wiki-v2", "L40S", "r2", WIKI),
                                     ("wiki L40S r1 (Modal)", "tgbl-wiki-v2", "L40S", "r1", WIKI),
                                     ("uci L40S r1 (Modal)", "tgbl-uci", "L40S", "r1", UCI),
                                     ("wiki H100 r2", "tgbl-wiki-v2", "H100", "r2", WIKI),
                                     ("uci A40 r2", "tgbl-uci", "A40", "r2", UCI),
                                     ("GoogleLocal L40S r1 (Modal)", "GoogleLocal", "L40S", "r1", GL),
                                     ("GoogleLocal L40S r2 (Sherlock)", "GoogleLocal", "L40S", "r2", GL)]:
        out = {}
        for s in ["pretrain_jepa", "pretrain_cpc", "A_scratch", "B_jepa_ft", "D_cpc_ft"]:
            rs = [r for r in rows if r["round"] == rnd and r["ds"] == ds and r["gpu"] == gpu and r["setup"] == s]
            if rs and any(r["ep_train"] for r in rs):
                m = med_epoch(rs)
                out[s] = dict(s_per_epoch=m, ms_per_step=m / steps(info["n_train"]) * 1e3,
                              s_per_Mevents_epoch=m / (info["n_train"] / 1e6), n_attempts=len(rs),
                              epochs=sorted(r.get("epochs_run") for r in rs if r.get("epochs_run")))
        cc[name] = out
    M["crosscheck"] = cc

    # --- per-step model t(N) = a + b*N, L40S, scaled to Sherlock
    # fine-tune: wiki gate run (Sherlock L40S, same code) and GoogleLocal A (Sherlock L40S)
    t_w = cc["wiki L40S r2 (Sherlock, gate run)"]["A_scratch"]["ms_per_step"]
    t_g = gl["A_scratch"]["ms_per_step"]
    b_ft = (t_g - t_w) / (GL["N"] - WIKI["N"])
    M["model_ft"] = dict(t_wiki_ms=t_w, t_gl_ms=t_g, b_ns_per_node=b_ft * 1e6, a_ms=t_w - b_ft * WIKI["N"],
                         node_share_at_GL=b_ft * GL["N"] / t_g)
    # pretraining: node share from round 1 (Modal L40S: wiki and GoogleLocal both measured), applied to Sherlock
    mp = {}
    for s in ["pretrain_jepa", "pretrain_cpc"]:
        tw = cc["wiki L40S r1 (Modal)"][s]["ms_per_step"]
        tg = cc["GoogleLocal L40S r1 (Modal)"][s]["ms_per_step"]
        b = (tg - tw) / (GL["N"] - WIKI["N"])
        share = b * GL["N"] / tg
        k = gl[s]["ms_per_step"] / tg  # Sherlock / Modal on GoogleLocal
        mp[s] = dict(t_wiki_modal_ms=tw, t_gl_modal_ms=tg, b_ns_modal=b * 1e6, node_share_at_GL=share,
                     sherlock_over_modal=k, a_ms_sherlock=(tg - b * GL["N"]) * k, b_ns_sherlock=b * k * 1e6)
    M["model_pre"] = mp
    M["table_MB_GL"] = GL["N"] * 172 * 4 / 1e6

    # --- memory cross-checks (peak RSS, clean vs resumed; GPU)
    mem = {}
    for ds in ["tgbl-wiki-v2", "tgbl-uci", "GoogleLocal"]:
        for kind, setups in [("pretrain", ["pretrain_jepa", "pretrain_cpc"]), ("finetune", ["A_scratch", "B_jepa_ft", "D_cpc_ft"])]:
            rs = [r for r in rows if r["round"] == "r2" and r["ds"] == ds and r["setup"] in setups and r["gpu"] != "cpu"]
            mem[f"{ds} {kind}"] = dict(gpu_mem_max=max(r["gpu_mem"] or 0 for r in rs),
                                       rss_clean_max=max((r["rss"] or 0) for r in rs if not r["resumed"]),
                                       rss_clean_median=st.median([(r["rss"] or 0) for r in rs if not r["resumed"]]),
                                       rss_resumed_max=max([(r["rss"] or 0) for r in rs if r["resumed"]] or [0]),
                                       gpus=sorted(set(r["gpu"] for r in rs)))
    M["mem"] = mem
    return M


# ----------------------------------------------------------------------------------------------- step 2: projection
# Dataset inputs. TGB: [TGB] Table 1 (nodes, edges), chronological 70/15/15 split (py-tgb generate_splits, time
# quantiles; approximate because of tied timestamps), negatives per event from the TGB neg generators, edge-feature
# width from py-tgb 2.3.0 (dataset.py / pre_process.py: review, coin = 1; comment = 3; flight = 16).
# TGB-Seq: [TGB-Seq] Table 2 (users/items or nodes, edges); n_test = rows of <name>_test_ns.npy (npy header, read from
# huggingface.co/datasets/TGB-Seq/<name>, main, 2026-12-03); n_val unknown except YouTube (counted from its CSV) and
# GoogleLocal -> assumed 1.0-1.6 x n_test (GoogleLocal 1.55, YouTube 1.39); n_train = E - n_val - n_test.
TGB_SPLIT = (0.70, 0.15, 0.15)
DATASETS = [
    # name, family, N (id-table rows), E, K negatives, d_e (edge feature width the encoder would see), n_test, n_val
    dict(name="tgbl-review-v2", fam="TGB", N=352_637, E=4_873_540, K=100, d_e=1),
    dict(name="tgbl-coin", fam="TGB", N=638_486, E=22_809_486, K=20, d_e=1),
    dict(name="tgbl-comment", fam="TGB", N=994_790, E=44_314_507, K=20, d_e=3),
    dict(name="tgbl-flight", fam="TGB", N=18_143, E=67_169_570, K=20, d_e=16),
    dict(name="ML-20M", fam="TGB-Seq", N=100_785 + 9_646 + 1, E=14_494_325, K=100, d_e=0, n_test=129_291),
    dict(name="Taobao", fam="TGB-Seq", N=760_617 + 863_016 + 1, E=18_853_792, K=100, d_e=0, n_test=2_406_071),
    dict(name="Yelp", fam="TGB-Seq", N=1_338_688 + 405_081 + 1, E=19_760_293, K=100, d_e=0, n_test=1_032_354),
    dict(name="Flickr", fam="TGB-Seq", N=233_836 + 1, E=7_223_559, K=100, d_e=0, n_test=609_679),
    dict(name="YouTube", fam="TGB-Seq", N=402_422 + 1, E=3_288_028, K=100, d_e=0, n_test=232_865, n_val=324_756),
    dict(name="Patent", fam="TGB-Seq", N=2_241_784 + 1, E=12_749_824, K=100, d_e=0, n_test=683_323),
    dict(name="WikiLink", fam="TGB-Seq", N=1_361_972 + 1, E=34_163_774, K=100, d_e=0, n_test=3_073_045),
]
GL_ROW = dict(name="GoogleLocal (check)", fam="TGB-Seq", N=473_581, E=1_913_967, K=100, d_e=0, n_test=43_546, n_val=67_588)

PRICE = (2.31, 2.38)  # $ per GPU-hour: decision-log Modal rate; round-1 all-in ($80.71 / 33.93 GPU-h)
CAP = 50  # train.epochs
PRE_EPOCHS = 30
OVERHEAD = (0.010, 0.020)  # per-run start-up/ckpt overhead as a fraction of wall (GoogleLocal: 1.1-1.7%)
SLURM_LIMIT_H = 24  # scripts/slurm/run_plan.sbatch: -t 1-00:00:00


def splits(d: dict) -> list[tuple[int, int, int]]:
    """(n_train, n_val, n_test) scenarios: [low-train, high-train]."""
    if d["fam"] == "TGB":
        E = d["E"]
        n_tr, n_va = round(E * TGB_SPLIT[0]), round(E * TGB_SPLIT[1])
        return [(n_tr, n_va, E - n_tr - n_va)] * 2
    if "n_val" in d:
        return [(d["E"] - d["n_val"] - d["n_test"], d["n_val"], d["n_test"])] * 2
    out = []
    for f in (1.6, 1.0):  # more val -> fewer train events (low), less val -> more train events (high)
        nv = round(f * d["n_test"])
        out.append((d["E"] - nv - d["n_test"], nv, d["n_test"]))
    return out


def run_seconds(M, setup, d, n_train, n_val, n_test, model, epochs):
    """GPU-seconds of one run on one L40S (Sherlock speed), excluding overhead."""
    gl = M["gl"][setup]
    st_ = math.ceil(n_train / 200)
    if setup.startswith("pretrain"):
        if model == "linear":
            per_epoch = gl["s_per_Mevents_epoch"] * n_train / 1e6
        else:
            mp = M["model_pre"][setup]
            a, b = mp["a_ms_sherlock"], mp["b_ns_sherlock"] * 1e-6
            per_epoch = st_ * gl["ms_per_step"] * (a + b * d["N"]) / (a + b * M["GL"]["N"]) / 1e3
        return PRE_EPOCHS * per_epoch
    # fine-tune: training + per-epoch val subsample (2000 events) + final full val and test
    if model == "linear":
        per_epoch = gl["s_per_Mevents_epoch"] * n_train / 1e6
    else:
        mf = M["model_ft"]
        a, b = mf["a_ms"], mf["b_ns_per_node"] * 1e-6
        per_epoch = st_ * gl["ms_per_step"] * (a + b * d["N"]) / (a + b * M["GL"]["N"]) / 1e3
    us = M["eval_rate_L40S_us"] * 1e-6
    val_sub = min(2000, n_val) * (d["K"] + 1) * us
    final = (n_val + n_test) * (d["K"] + 1) * us
    return epochs * (per_epoch + val_sub) + final


def epochs_for(M, setup, mode):
    if setup.startswith("pretrain"):
        return PRE_EPOCHS
    e = M["gl"][setup]["epochs"]
    return {"gl_mean": st.mean(e), "cap": CAP}[mode]


SETUPS = ["pretrain_jepa", "pretrain_cpc", "A_scratch", "B_jepa_ft", "D_cpc_ft"]


def block(M, d, n_train, n_val, n_test, model, ep_mode, ovh):
    per = {s: run_seconds(M, s, d, n_train, n_val, n_test, model, epochs_for(M, s, ep_mode)) / (1 - ovh) for s in SETUPS}
    return per  # seconds per run for one seed


def makespan(per_run_s: dict, n_gpu: int, seeds=5) -> float:
    """Greedy list scheduling, longest ready job first; B needs pretrain_jepa of the same seed, D needs pretrain_cpc."""
    deps = {"B_jepa_ft": "pretrain_jepa", "D_cpc_ft": "pretrain_cpc"}
    jobs = {(s, k): per_run_s[s] for s in per_run_s for k in range(seeds)}
    done_at, t, free, running = {}, 0.0, n_gpu, []
    pending = set(jobs)
    while pending or running:
        ready = [j for j in pending if j[0] not in deps or done_at.get((deps[j[0]], j[1]), math.inf) <= t]
        ready.sort(key=lambda j: -jobs[j])
        while free and ready:
            j = ready.pop(0)
            pending.discard(j)
            heapq.heappush(running, (t + jobs[j], j))
            free -= 1
        end, j = heapq.heappop(running)
        t = end
        done_at[j] = end
        free += 1
        while running and running[0][0] <= t:
            e2, j2 = heapq.heappop(running)
            done_at[j2] = e2
            free += 1
    return t


def memory(M, d, n_train, n_val, n_test):
    """Rough peak memory per run (MiB). Anchored on GoogleLocal's measured peaks; increments from array sizes."""
    MiB = 2 ** 20
    GL = M["GL"]
    row = 172 * 4  # bytes per id-table row (fp32)
    dN, dE = d["N"] - GL["N"], d["E"] - GL["E"]
    # GPU: table copies (fine-tune: param, grad, Adam m, v = 4; pretrain: + EMA target = 5), HistoryIndex
    # (2 CSR slots x (4 int64 + 1 int8) = 66 B/event) + training src/dst/t (24 B per train event), edge features fp32
    hist = 66 * dE + 24 * (n_train - GL["n_train"])
    edge_gpu = 4 * d["d_e"] * d["E"]
    gpu_ft = M["gl"]["B_jepa_ft"]["gpu_mem_max"] * MiB + 4 * row * dN + hist + edge_gpu
    gpu_pre = M["gl"]["pretrain_jepa"]["gpu_mem_max"] * MiB + 5 * row * dN + hist + edge_gpu
    # RAM: base (uci pretraining, tiny data) + per-event term fitted on GoogleLocal clean runs + edge features
    # (py-tgb keeps float64 numpy + float32 torch) + evaluation negatives (fine-tunes only)
    base = M["mem"]["tgbl-uci pretrain"]["rss_clean_median"] * MiB
    per_event = (M["mem"]["GoogleLocal pretrain"]["rss_clean_median"] * MiB - base) / (GL["E"] - 59_835)
    # py-tgb processes edge features as float64 numpy and PyG keeps a float32 copy: 4-12 B per value
    ram_core_lo = base + per_event * d["E"] + (4 * d["d_e"] * d["E"] if d["fam"] == "TGB" else 0)
    ram_core = base + per_event * d["E"] + (12 * d["d_e"] * d["E"] if d["fam"] == "TGB" else 0)
    nv = n_val + n_test
    if d["fam"] == "TGB":  # pickled dict keyed by (s, d, t) + per-event Python lists of ints + padded tensor
        neg_lo = nv * (d["K"] * 35 + 200)
        neg_hi = nv * (d["K"] * 50 + 600)
    else:  # int64 arrays: regenerated val + test, published test, torch copies, bool mask
        neg_lo = nv * d["K"] * 17
        neg_hi = nv * d["K"] * 33
    resume = 4 * row * d["N"]  # a resumed fine-tune loads params + Adam state on CPU (GoogleLocal: +1.25 GiB)
    return dict(gpu_ft_GiB=gpu_ft / 2 ** 30, gpu_pre_GiB=gpu_pre / 2 ** 30,
                ram_pre_GiB=(ram_core_lo / 2 ** 30, ram_core / 2 ** 30),
                ram_ft_GiB=((ram_core_lo + neg_lo) / 2 ** 30, (ram_core + neg_hi + resume) / 2 ** 30),
                per_event_B=per_event, table_GB=d["N"] * row / 1e9)


def project(M):
    res = []
    for d in [GL_ROW] + DATASETS:
        sc = splits(d)
        lo_split, hi_split = sc[0], sc[1]
        out = dict(name=d["name"], fam=d["fam"], N=d["N"], E=d["E"], K=d["K"], d_e=d["d_e"],
                   n_train=(lo_split[0], hi_split[0]), n_val=(lo_split[1], hi_split[1]), n_test=lo_split[2])
        # Two rate models at GoogleLocal's mean epochs: "linear" = cost per training event constant (the stated
        # assumption); "step" = per-step time a + b*N (id-table rows). low = the cheaper model with fewer train
        # events and 1% overhead; high = the dearer model with more train events and 2% overhead; cap = high model
        # with every fine-tune running the full 50 epochs.
        lin_lo = block(M, d, *lo_split, "linear", "gl_mean", OVERHEAD[0])
        stp_lo = block(M, d, *lo_split, "step", "gl_mean", OVERHEAD[0])
        lin_hi = block(M, d, *hi_split, "linear", "gl_mean", OVERHEAD[1])
        stp_hi = block(M, d, *hi_split, "step", "gl_mean", OVERHEAD[1])
        tot = lambda per: sum(per.values())
        low = min(lin_lo, stp_lo, key=tot)
        high = max(lin_hi, stp_hi, key=tot)
        dear = "step" if tot(stp_hi) > tot(lin_hi) else "linear"
        cases = dict(
            low=low, high=high,
            linear=block(M, d, *hi_split, "linear", "gl_mean", sum(OVERHEAD) / 2),
            step_mid=block(M, d, *hi_split, "step", "gl_mean", sum(OVERHEAD) / 2),
            cap=block(M, d, *hi_split, dear, "cap", OVERHEAD[1]),
        )
        out["dear_model"] = dear
        for k, per in cases.items():
            out[f"gpu_h_{k}"] = 5 * sum(per.values()) / 3600
            out[f"per_run_h_{k}"] = {s: v / 3600 for s, v in per.items()}
        for k in ["low", "high", "cap"]:
            out[f"days4_{k}"] = makespan(cases[k], 4) / 86400
            out[f"days10_{k}"] = makespan(cases[k], 10) / 86400
        # evaluation share of the high case (final val+test + per-epoch subsample), fine-tunes only
        us = M["eval_rate_L40S_us"] * 1e-6
        ev = 3 * 5 * (hi_split[1] + hi_split[2]) * (d["K"] + 1) * us / 3600
        out["eval_final_gpu_h"] = ev
        out["max_run_h_high"] = max(cases["high"].values()) / 3600
        out["max_run_h_low"] = max(cases["low"].values()) / 3600
        out["mem"] = memory(M, d, *hi_split)
        out["eval_share_high"] = None
        res.append(out)
    return res


def flag(m):
    hi = m["ram_ft_GiB"][1]  # Slurm --mem=32G = 32 GiB
    lo = m["ram_ft_GiB"][0]
    if lo > 32:
        return "exceeds"
    if hi > 32:
        return "may exceed"
    if hi > 24:
        return "fits, little headroom"
    return "fits"


def fmt_int(x):
    return f"{x:,.0f}"


def report(M, R):
    L = []
    g = M["gl"]
    L.append("## Measured on GoogleLocal (round 2, NVIDIA L40S, Sherlock, code c669e8a)\n")
    L.append("| run | attempts (killed) | epochs per seed | s/epoch median (min-max) | ms/step | s per 1M train events per epoch | final val / test eval s | GPU-h all attempts | peak GPU MiB | peak RSS MiB clean / resumed |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in SETUPS:
        v = g[s]
        ev = f"{v['final_val_s']:.1f} / {v['final_test_s']:.1f}" if v["final_val_s"] else "-"
        L.append(f"| {s} | {v['attempts']} ({v['killed']}) | {v['epochs']} | {v['s_per_epoch_median']:.1f} ({v['s_per_epoch_min']:.1f}-{v['s_per_epoch_max']:.1f}) | "
                 f"{v['ms_per_step']:.2f} | {v['s_per_Mevents_epoch']:.1f} | {ev} | {v['gpu_h_all_attempts']:.2f} | {v['gpu_mem_max']:.0f} | {v['rss_clean_max']:.0f} / {v['rss_resumed_max']:.0f} |")
    L.append(f"\nGoogleLocal total {M['gl_total_gpu_h']:.2f} GPU-h for the 25 learned runs (+{M['gl_edgebank_gpu_h']:.3f} EdgeBank); "
             f"{M['gl_killed_gpu_h']:.2f} GPU-h in killed attempts.\n")
    L.append("## Evaluation rate (full-split final evals, s per (event x candidate))\n")
    L.append("| source | runs | final test s (median) | us per event-candidate (test) | (val) |")
    L.append("|---|---|---|---|---|")
    for k, v in M["eval"].items():
        L.append(f"| {k} | {v['n_runs']} | {v['test_s']:.1f} | {v['us_per_cand_test']:.2f} | {v['us_per_cand_val']:.2f} |")
    L.append(f"\nL40S eval rate used: {M['eval_rate_L40S_us']:.2f} us per (event x candidate).\n")
    L.append("## Cross-check: per-step time by dataset and GPU\n")
    L.append("| source | setup | s/epoch | ms/step | s per 1M train events per epoch | epochs |")
    L.append("|---|---|---|---|---|---|")
    for k, v in M["crosscheck"].items():
        for s, x in v.items():
            L.append(f"| {k} | {s} | {x['s_per_epoch']:.2f} | {x['ms_per_step']:.2f} | {x['s_per_Mevents_epoch']:.1f} | {x['epochs']} |")
    mf, mp = M["model_ft"], M["model_pre"]
    L.append(f"\nFine-tune step model (Sherlock L40S): a = {mf['a_ms']:.2f} ms, b = {mf['b_ns_per_node']:.1f} ns per id-table row; node share at GoogleLocal = {mf['node_share_at_GL']:.0%}.")
    for s, v in mp.items():
        L.append(f"{s} step model (Modal L40S fit, scaled x{v['sherlock_over_modal']:.3f} to Sherlock): a = {v['a_ms_sherlock']:.2f} ms, b = {v['b_ns_sherlock']:.1f} ns/row; node share at GoogleLocal = {v['node_share_at_GL']:.0%}.")
    L.append(f"GoogleLocal id table = {M['table_MB_GL']:.0f} MB fp32.\n")
    L.append("## Projection (5 seeds; pretrain_jepa + pretrain_cpc + A + B + D; one L40S per run)\n")
    L.append("| dataset | id rows N | train events | K | GPU-h linear | GPU-h node-aware | GPU-h range (low-high) | cap-50 ceiling | per seed-block GPU-h (low-high) | $ at $2.31-2.38 (low-high) | days on 4 GPUs | days on 10 GPUs | longest single run h (high) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = dict(low=0.0, high=0.0, cap=0.0)
    for r in R:
        ntr = r["n_train"]
        ntr_s = fmt_int(ntr[0]) if ntr[0] == ntr[1] else f"{ntr[0]/1e6:.2f}-{ntr[1]/1e6:.2f}M"
        if not r["name"].startswith("GoogleLocal"):
            for k in tot:
                tot[k] += r[f"gpu_h_{k}"]
        L.append(f"| {r['name']} | {fmt_int(r['N'])} | {ntr_s} | {r['K']} | {r['gpu_h_linear']:.0f} | {r['gpu_h_step_mid']:.0f} | {r['gpu_h_low']:.0f}-{r['gpu_h_high']:.0f} | {r['gpu_h_cap']:.0f} | "
                 f"{r['gpu_h_low']/5:.1f}-{r['gpu_h_high']/5:.1f} | {r['gpu_h_low']*PRICE[0]:,.0f}-{r['gpu_h_high']*PRICE[1]:,.0f} | {r['days4_low']:.1f}-{r['days4_high']:.1f} | "
                 f"{r['days10_low']:.1f}-{r['days10_high']:.1f} | {max(r['per_run_h_high'].values()):.1f} |")
    L.append(f"| **all 11 unrun** | | | | | | **{tot['low']:,.0f}-{tot['high']:,.0f}** | {tot['cap']:,.0f} | | **{tot['low']*PRICE[0]:,.0f}-{tot['high']*PRICE[1]:,.0f}** | {tot['low']/4/24:.0f}-{tot['high']/4/24:.0f} (GPU-h/4/24) | {tot['low']/10/24:.0f}-{tot['high']/10/24:.0f} (GPU-h/10/24) | |")
    L.append("\nPer-run hours in the high case (pretrain_jepa / pretrain_cpc / A / B / D):\n")
    for r in R:
        p = r["per_run_h_high"]
        share = (p["pretrain_jepa"] + p["pretrain_cpc"]) / sum(p.values())
        L.append(f"- {r['name']}: " + " / ".join(f"{p[s]:.1f}" for s in SETUPS) + f" h; dearer model = {r['dear_model']}; pretraining share {share:.0%}; final val+test eval for all 15 fine-tunes = {r['eval_final_gpu_h']:.1f} GPU-h")
    L.append("\n## Memory (rough; per run)\n")
    L.append("| dataset | id table GB fp32 | GPU peak GiB pretrain / fine-tune (L40S has 45 GiB) | RAM GiB pretrain | RAM GiB fine-tune (low-high, high incl. resume) | vs 32 GB Slurm request |")
    L.append("|---|---|---|---|---|---|")
    for r in R:
        m = r["mem"]
        L.append(f"| {r['name']} | {m['table_GB']:.2f} | {m['gpu_pre_GiB']:.1f} / {m['gpu_ft_GiB']:.1f} | {m['ram_pre_GiB'][0]:.1f}-{m['ram_pre_GiB'][1]:.1f} | {m['ram_ft_GiB'][0]:.1f}-{m['ram_ft_GiB'][1]:.1f} | {flag(m)} |")
    L.append("\n## Compared with what was spent\n")
    rv = [r for r in R if r["name"] == "tgbl-review-v2"][0]
    L.append(f"- Round 1 (Modal L40S): 33.93 GPU-h, $80.71 (= $2.38/GPU-h). Round 2 (Sherlock): 60.62 GPU-h, of which GoogleLocal {M['gl_total_gpu_h']:.2f}.")
    L.append(f"- tgbl-review-v2 lean block: {rv['gpu_h_low']:.0f}-{rv['gpu_h_high']:.0f} GPU-h = {rv['gpu_h_low']/M['gl_total_gpu_h']:.1f}-{rv['gpu_h_high']/M['gl_total_gpu_h']:.1f}x GoogleLocal's block, "
             f"{rv['gpu_h_low']/60.62:.1f}-{rv['gpu_h_high']/60.62:.1f}x all of round 2, {rv['gpu_h_low']/33.93:.1f}-{rv['gpu_h_high']/33.93:.1f}x all of round 1.")
    L.append(f"- All 11 unrun datasets: {tot['low']:,.0f}-{tot['high']:,.0f} GPU-h = {tot['low']/(33.93+60.62):.0f}-{tot['high']/(33.93+60.62):.0f}x both rounds together (94.55 GPU-h).")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    a = ap.parse_args()
    M = measure()
    R = project(M)
    Path(a.out).write_text(json.dumps(dict(measured=M, projection=R), indent=1, default=str))
    print(report(M, R))
