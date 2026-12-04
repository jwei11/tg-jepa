# Round 1 (Modal, November 2026): GPU-run inventory, results, problems, and changes since the milestone

**Path abbreviations used for sources**
- `R` = `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean`
- `M` = `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa/docs/milestone/milestone.tex`
- `S` = `docs/paper_report/notes/scripts/round1` (scripts I wrote to recompute numbers: `attempts.py`, `gpuhours2.py`, `tables.py`, `uci_invalid.py`)
- `MEM` = `/home/maleeka/.claude/projects/-home-maleeka-Projects-jacky-TG-JEPA-tg-jepa/memory/sweep-status-2026-11-12.md` (session notes written during round 1)

Times are UTC as recorded in `attempt*.json` / `events.jsonl`. Local time (PST) = UTC − 8. Git commit dates in `git log` are local time.

**In one paragraph.** Round 1 ran on Modal on NVIDIA L40S GPUs on 2026-11-12, in two windows: 02:50–07:10 UTC and 22:30–23:02 UTC. There were 172 runs (167 GPU, 5 CPU) in 175 recorded attempts, plus 1 GoogleLocal attempt with no record. They used about 33.9 GPU-hours, and the Modal bill was $80.71. Only about 11.3 GPU-hours produced results that were used: the tgbl-wiki-v2 main sweep (50 runs), the corrected tgbl-uci sweep (50 runs) and the EdgeBank gates. About 14.7 GPU-hours were spent on runs that were discarded. The first uci sweep (50 runs) was invalid, because uci's only edge feature is the event index. The GoogleLocal run was cancelled: 7 pretraining runs were killed, and 20 fine-tunes never started. Results on wiki: pretraining raised test MRR by +0.049 (JEPA) and +0.044 (CPC). The gain was on repeated pairs (+0.056) and low-history sources (+0.032), and there was none on new pairs (−0.010). Results on uci: no gain anywhere. The milestone reported the wiki half of this.

---

## 1. Inventory of every round-1 GPU run

### 1.1 Platform

| item | value | source |
|---|---|---|
| Cloud | Modal. Volume `tgjepa-store`. Launcher `scripts/modal_sweep.py`. Plans in `sweeps/*.json` | `R/docs/experiment_report.md` §7; `R/reference/README.md` |
| GPU | NVIDIA L40S for every GPU attempt (`gpu_request` = L40S in 175/175 records). `gpu` field: "NVIDIA L40S, 610.57.04, 46068 MiB" ×142, "… 49140 MiB" ×14, "NVIDIA L40S, 620.70.06, 46068 MiB" ×14 (all 14 in the uci rerun), none (CPU jobs) ×5 | `R/round1/logs/**/attempt*.json` (counted by me) |
| Why L40S | H100 and L4 had no capacity on the account | `R/docs/experiment_report.md` §7; `git -C R log` 99230d6 ("L4 had no capacity") |
| Packing | 1 run per GPU, except the `bench_l40s_k3` benchmark (3 runs in one container on one GPU). At most 10 GPUs at once (`"max_gpus": 10`). The GoogleLocal cap was 3 in `main_all` and 4 in `gl_assist_v1` | `R/round1/logs/launches/*/events.jsonl` |
| Software | Python 3.10.17, torch 2.6.0+cu124 (CUDA 12.4, cuDNN 90100), driver 610.57.04 (CUDA UMD 13.3) | `R/round1/logs/env/098f23286e_L40S.txt` |
| pytest on L40S | ebc40e1: 44 passed (17.23 s). 9874b7c: 48 passed, **1 failed** (`test_tgbseq.py::test_rejects_wrong_files`, a test bug fixed in 098f232). 098f232: 49 passed (13.40 s). 4208591: 50 passed (13.59 s) | `R/round1/logs/tests/*.log` |

### 1.2 Launches (chronological)

| launch id | plan | launcher / code commit | first start → last end (UTC, 2026-11-12) | attempt records | outcome | source |
|---|---|---|---|---|---|---|
| `gate12_bench_l40s_k1` | gate12_bench_l40s_k1 | 99230d6 / 7ae4904 | 02:50 → 02:59 | 4 (wiki EdgeBank ×3, of which 2 CPU; bench A seed 0) | all succeeded | `R/round1/logs/launches/gate12_bench_l40s_k1/` |
| `bench_l40s_k3` | bench_wiki_l40s_k3 | 99230d6 / 7ae4904 | 02:50 → 03:10 | 3 (on one GPU) | all succeeded | `…/launches/bench_l40s_k3/` |
| `smoke1` | smoke | 0c38932 / 9874b7c | 03:05 → 03:06 | 2 (1 GPU, 1 CPU) | succeeded | `…/launches/smoke1/` |
| `smoke2` | smoke | 0c38932 / 9874b7c | 03:07 | 0 (both `skip_done`) | skip-if-done check | `…/launches/smoke2/events.jsonl` |
| `main_all_v1` | main_all (130 jobs: wiki 50, uci 50, GoogleLocal 30) | 0c38932 / 9874b7c | launched 03:08:45; runs 03:08 → 05:38 | 18 (15 wiki, 3 GoogleLocal) | all 18 succeeded; the orchestrator died at ~03:19 (status last updated 03:19:18) | `…/launches/main_all_v1/` |
| `main_all_v2` | main_all | b714d29 / 9874b7c | launched 04:25:44; runs 04:25 → ~06:26 | 63 (35 wiki, 25 uci, 3 GoogleLocal); 15 `skip_done` | wiki 35 succeeded; uci 21 succeeded + 4 lost; GoogleLocal 3 killed | `…/launches/main_all_v2/` |
| `gl_assist_v1` | main_googlelocal (30 jobs, `max_gpus` 4) | b714d29 / 9874b7c | launched 05:39:50 | 3 records + 1 start event without a record (`pretrain_cpc/seed4`) | all 4 killed | `…/launches/gl_assist_v1/` |
| `gate12_uci` | gate12_uci | 5715c06 / 9874b7c | 06:29 → 06:31 | 3 (1 GPU, 2 CPU) | succeeded | `…/launches/gate12_uci/` |
| `uci_v3` | main_uci (50 jobs) | b714d29 / 9874b7c | launched 06:26:34; runs 06:28 → 07:10 | 29 (21 `skip_done`) | all succeeded; first uci sweep complete (later found invalid) | `…/launches/uci_v3/` |
| `uci_fix_v1` | main_uci | 4208591 / 4208591 | launched 22:30:37; runs 22:30 → 23:02 | 50 | all succeeded (corrected uci) | `…/launches/uci_fix_v1/` |

### 1.3 Inventory by group

Wall-clock = `wall_minutes` in each `R/round1/logs/<run_dir>/attempt<n>.json`. It is the run process's start-to-end time inside its container, as recorded by the launcher. It includes data loading and the final full val/test evaluation. It does **not** include container start-up or image build.

| # | group | dataset | setups × seeds | runs | attempts | status | code | wall-clock per run (min) | GPU minutes |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Benchmark (`runs_bench/`; also served as gates 3 and 4) | tgbl-wiki-v2 | `l40s_k1`: A_scratch s0, 1 per GPU. `l40s_k3`: A_scratch s0, A_scratch_pairfeats s0, pretrain_jepa s0, 3 on one GPU (container `ta-01M76TK1W1C51MDCVX5GA22FRR`) | 4 | 4 | 4 succeeded | 7ae4904 | k1 A 9.42. k3 A 19.75, A_pf 15.47, pretrain_jepa 19.54 | 64.18 run-minutes; **29.17 GPU-occupancy min** (9.42 + max of k3 19.75) |
| 2 | Smoke (`runs_smoke/`) | tgbl-wiki-v2 | `run_edgebank.py` (GPU); `dep_check` (CPU, reads the EdgeBank result) | 2 (1 GPU) | 2 | succeeded (smoke2 re-launch: 0 runs, skip-if-done) | 9874b7c | EdgeBank 0.34; dep_check 0.14 (CPU) | 0.34 |
| 3 | Gates 1–2 (EdgeBank) | wiki and uci | `run_edgebank.py` (GPU; writes `edgebank_unlimited` and `edgebank_tw`), `edgebank_tgb_reference.py --bs 1`, `--bs 200` (both CPU), seed 0 | 6 (2 GPU, 4 CPU) | 6 | succeeded | wiki 7ae4904, uci 9874b7c | wiki 0.28 / 0.75 / 0.67. uci 0.29 / 0.49 / 0.45 | 0.57 GPU (+2.36 CPU) |
| 4 | **Wiki main sweep** | tgbl-wiki-v2 | pretrain_jepa, pretrain_cpc, A, B, C, D, each of A–D also with `_pairfeats` (10 setups) × seeds 0–4 | 50 | 50 | 50 succeeded on the first attempt | 9874b7c | see table 1.4 | **437.82** |
| 5 | **uci first sweep (INVALID)** | tgbl-uci | same 10 setups × seeds 0–4 | 50 | 54 | 50 succeeded + 4 lost (killed when the apps were stopped at ~06:25 and rerun in `uci_v3`). All 50 results invalid (edge feature = event index) and overwritten | 9874b7c | A 3.9 mean; pairfeats 9.3–11.3 mean (longer than after the fix) | 325.36 recorded + 24.07 estimated for the 4 lost = **349.43** |
| 6 | **uci rerun (valid)** | tgbl-uci | same 10 setups × seeds 0–4, `use_edge_feat: false` | 50 | 50 | 50 succeeded | 4208591 | see table 1.4 | **240.60** |
| 7 | GoogleLocal pretrains, finished | GoogleLocal | pretrain_jepa s0, s1; pretrain_cpc s0 | 3 | 3 | succeeded, 30/30 epochs | 9874b7c | 144.81, 148.67, 150.09 | **443.57** |
| 8 | GoogleLocal pretrains, killed | GoogleLocal | pretrain_cpc s1 (killed after 23/30 epochs), s2 (22/30), s3 (11/30), s4 (no record); pretrain_jepa s2 (23/30), s3 (9/30), s4 (9/30) | 7 | 6 records + 1 unrecorded | killed by the user's cancellation (~06:25); no metrics.json; 20 GoogleLocal fine-tunes never started | 9874b7c | est. 120.16, 111.20, 45.96, (46.15 UNVERIFIED), 118.74, 46.07, 45.95 | 488.09 est. + 46.15 UNVERIFIED = **534.24** (lower bound 478.48 for the 6 with logs) |

Sources: `R/round1/logs/runs_bench/`, `runs_smoke/`, `runs/<dataset>/<setup>/seed<k>/attempt*.json|log`; `R/round1/logs/launches/*`. Recomputed with `S/gpuhours2.py`. Epoch counts of the killed runs come from `R/round1/logs/runs/GoogleLocal/*/seed*/attempt1.log`.

**Per-setup wall-clock, valid sweeps** (minutes, mean [min–max] over 5 seeds; matches `R/docs/experiment_report.md` §7; recomputed by `S/gpuhours2.py`):

| setup | tgbl-wiki-v2 (code 9874b7c) | tgbl-uci rerun (code 4208591) | tgbl-uci invalid sweep (code 9874b7c) |
|---|---|---|---|
| pretrain_jepa | 5.3 [4.41–6.06] | 2.1 [1.67–2.45] | 2.1 [1.67–2.33] |
| pretrain_cpc | 5.7 [4.52–6.12] | 2.2 [1.67–2.50] | 2.1 [1.69–2.50] |
| A_scratch | 9.2 [7.73–11.46] | 4.4 [2.86–5.43] | 3.9 [3.19–6.31] |
| A_scratch_pairfeats | 6.7 [6.47–6.86] | 4.6 [3.78–5.16] | 10.0 [7.01–12.01] |
| B_jepa_ft | 12.3 [10.46–15.02] | 4.7 [3.05–7.19] | 3.6 [2.95–5.48] |
| B_jepa_ft_pairfeats | 6.7 [6.14–7.07] | 4.3 [3.69–4.58] | 11.3 [9.99–12.13] |
| C_jepa_frozen | 12.1 [10.06–14.50] | 9.9 [8.03–10.75] | 3.8 [2.70–4.51] |
| C_jepa_frozen_pairfeats | 8.8 [7.29–10.80] | 7.0 [5.15–10.73] | 9.3 [8.26–10.05] |
| D_cpc_ft | 14.1 [11.26–16.64] | 4.4 [3.26–5.45] | 7.6 [2.86–11.38] |
| D_cpc_ft_pairfeats | 6.6 [6.46–6.80] | 4.4 [3.81–4.74] | 11.3 [9.36–12.02] |

Resource use (round-1 stats, `R/round1/stats/report.md`, "Resources per setup"): supervised runs peaked at about 6.4–6.5 GB GPU memory and 5–6.7 GB RSS. Wiki and uci pretraining used about 2.0 GB GPU memory. GoogleLocal pretraining used 4,005–4,006 MiB GPU memory and 5.27–5.56 GB RSS, at 70.7–72.8% mean GPU utilisation (`R/round1/logs/runs/GoogleLocal/*/seed0|1/attempt1.json`). A supervised run kept the L40S at about 92% utilisation, and pretraining at 47–75% (`R/docs/experiment_report.md` §7).

### 1.4 Totals and how they were computed

**Method** (`S/gpuhours2.py`):
1. Read all 175 `R/round1/logs/**/attempt*.json`. Assigned each attempt to a group by `run_dir` and `code_commit`: `runs_bench` → 1, `runs_smoke` → 2, `*/edgebank*` → 3, wiki → 4, uci with code 9874b7c → 5, uci with code 4208591 → 6, GoogleLocal succeeded → 7, GoogleLocal running → 8.
2. GPU time is the sum of `wall_minutes` over attempts with `kind` ≠ `cpu` (170 attempts). The 5 `cpu` attempts total 2.50 min.
3. The 10 GPU attempts that have no `wall_minutes` are 6 GoogleLocal attempts with state "running" and 4 uci attempts with state "lost". For these I estimated the end as 2026-11-12 06:26:00 UTC. The reasons:
   - MEM records that at 06:25 UTC the user said "only finish off the uci runs. do not start GoogleLocal", and both apps were stopped.
   - The last log writes were 06:21:39–06:25:54.
   - The next epoch of `C_jepa_frozen_pairfeats/seed0` would have ended at about 06:26:06.
   - `uci_v3` was launched at 06:26:34.

   Lower bound: start → mtime of the attempt log.
4. `GoogleLocal/pretrain_cpc/seed4` has only a `start` event (05:39:51 in `gl_assist_v1/events.jsonl`) and no attempt record or log. Its 46.15 min (05:39:51 → 06:26:00) is UNVERIFIED.
5. Benchmark k3: three runs shared one GPU, so GPU occupancy = the longest of the three (19.75 min), not their sum (54.76 min).

| group | runs | attempts | GPU minutes | GPU-hours | share |
|---|---|---|---|---|---|
| 1 benchmark | 4 | 4 | 29.17 (64.18 run-min) | 0.49 | 1.4% |
| 2 smoke | 2 (1 GPU) | 2 | 0.34 | 0.01 | <0.1% |
| 3 gates (EdgeBank) | 6 (2 GPU) | 6 | 0.57 | 0.01 | <0.1% |
| 4 wiki main sweep | 50 | 50 | 437.82 | 7.30 | 21.5% |
| 5 uci first sweep (invalid) | 50 | 54 | 349.43 | 5.82 | 17.2% |
| 6 uci rerun (valid) | 50 | 50 | 240.60 | 4.01 | 11.8% |
| 7 GoogleLocal pretrain, finished | 3 | 3 | 443.57 | 7.39 | 21.8% |
| 8 GoogleLocal pretrain, killed | 7 | 6 (+1 unrecorded) | 534.24 | 8.90 | 26.2% |
| **total** | **172 (167 GPU + 5 CPU)** | **175 (+1)** | **2,035.74** | **33.93** | 100% |

- **Recorded only** (sum of `wall_minutes` over the 170 GPU attempt records, with the k3 overlap counted 3×): 1,512.44 min = **25.21 h**. Add the estimates for unrecorded attempts (512.17 min) and you get 33.74 h. Then subtract the k3 overlap (35.01 min) and add `pretrain_cpc/seed4` (46.15 min, UNVERIFIED) to reach 33.93 h. The lower bound for the unrecorded attempts gives 33.52 h before those two corrections.
- **Useful for reported results:** wiki 7.30 h + uci rerun 4.01 h + gates 0.01 h = **11.32 h (33.4%)**. GoogleLocal finished pretrains (7.39 h, 21.8%) gave only collapse metrics. **Discarded:** uci invalid 5.82 h + GoogleLocal killed 8.90 h = **14.73 h (43.4%)**.
- **Cost: $80.71** for round 1 (Modal billing; provided by the user. It is not in the repo, so I could not check it against any file). Derived: $80.71 / 33.93 GPU-h ≈ **$2.38 per GPU-hour all-in**. This is not the GPU list price: the Modal bill also covers CPU and memory per second, container start-up, the orchestrator apps, CPU-only jobs, pytest/env/prepare containers and image builds. A rough split in proportion to GPU-hours (my estimate, UNVERIFIED): wiki ≈ $17.4, uci invalid ≈ $13.9, uci rerun ≈ $9.5, GoogleLocal finished ≈ $17.6, GoogleLocal killed ≈ $21.2, benchmark ≈ $1.2. The planning estimates in MEM were "main sweeps only, ~$25" and "rerun of 50 uci runs (~35 min, ~$5–10)".
- **Wall-clock span:** GPU work ran 2026-11-12 02:50 → 07:10 UTC (about 4 h 20 min, up to 10 GPUs at once) and 22:30 → 23:02 UTC (32 min). In local time: Nov 11 18:50 → 23:10 PST and Nov 12 14:30 → 15:02 PST. Source: `R/round1/logs/launches/*`.

---

## 2. Round-1 results (wiki and corrected uci)

### 2.0 Datasets and groups (as loaded in round 1)

| dataset | nodes | events (train / val / test) | edge feature | candidate dst range | official negatives per eval event | source |
|---|---|---|---|---|---|---|
| tgbl-wiki-v2 | 9,227 | 157,474 (110,232 / 23,621 / 23,621) | 172-dim, used | [8227, 9226] (1,000 nodes) | 998–999 | `R/round1/logs/prepare/tgbl-wiki-v2.json` |
| tgbl-uci | 3,799 | 59,835 (41,884 / 8,975 / 8,976) | 1-dim `msg` = event index; **off** after the fix | [1901, 3798] (1,898 nodes) | 1,000 | `R/round1/logs/prepare/tgbl-uci.json` |
| GoogleLocal (TGB-Seq) | 473,581 node ids | 1,913,967 (1,802,833 / 67,588 / 43,546) | none (edge_dim 0) | [1, 267336] | 100 | `R/round1/logs/prepare/GoogleLocal.json` |

Group sizes (repeated = the unordered pair occurred strictly earlier; new = otherwise; low-history = the source has fewer than 5 strictly earlier events; the groups overlap). Source: `metrics.json` in `R/round1/runs/*/*/seed0/`.
- wiki test: 23,621 = 21,077 repeated (89.2%) + 2,544 new (10.8%); 2,493 low-history (10.6%). wiki val: 21,453 / 2,168 / 2,350.
- uci test: 8,976 = 6,399 repeated (71.3%) + 2,577 new (28.7%); 430 low-history (4.8%). uci val (8,975): 5,630 / 3,345 / 742.
- GoogleLocal test (from `R/HANDOFF.md` §2): 43,546 events, 0 repeated, 4,933 low-history. Round 1 did not evaluate GoogleLocal.

Training configuration used by every round-1 run (`R/round1/runs/tgbl-wiki-v2/B_jepa_ft/seed0/config.yaml`):
- Encoder: d = 172, 2 layers, 4 heads, L = 32 history events, d_time = 100.
- Supervised training: lr 1e-4, batch 200, max 50 epochs, patience 5, early stopping on a 2,000-event val subsample, AMP.
- Pretraining: 30 epochs, horizons 1/2/4/8, EMA start 0.996, temperature 0.1 (InfoNCE), `var_weight` 0. Predictor: transformer, d_pred 96, 2 layers.
- Fine-tune seed k loads pretrain seed k (`init_encoder: runs/<ds>/pretrain_*/seed<k>/ckpt.pt`).

### 2.1 tgbl-wiki-v2, test MRR (5-seed mean ± 95% t half-width, t₄ = 2.776)

Source: `R/round1/runs/tgbl-wiki-v2/<setup>/seed{0..4}/metrics.json`, recomputed by `S/tables.py`. Identical to `R/docs/experiment_report.md` §4 and `R/round1/stats/report.md`.

| setup | overall | repeated | new | low-history | seed-0 overall | epochs_run (s0–s4) |
|---|---|---|---|---|---|---|
| A_scratch | 0.4456 ± 0.0094 | 0.4876 ± 0.0107 | 0.0973 ± 0.0033 | 0.2408 ± 0.0118 | 0.4376 | 20,18,15,21,30 |
| B_jepa_ft | 0.4943 ± 0.0138 | 0.5435 ± 0.0153 | 0.0874 ± 0.0108 | 0.2724 ± 0.0077 | 0.4933 | 42,31,26,29,29 |
| C_jepa_frozen | 0.4443 ± 0.0127 | 0.4918 ± 0.0140 | 0.0511 ± 0.0070 | 0.1953 ± 0.0095 | 0.4297 | 39,29,48,29,40 |
| D_cpc_ft | 0.4892 ± 0.0127 | 0.5376 ± 0.0142 | 0.0886 ± 0.0076 | 0.2648 ± 0.0107 | 0.4785 | 30,47,36,46,36 |
| A_scratch_pairfeats | 0.8009 ± 0.0015 | 0.8880 ± 0.0015 | 0.0793 ± 0.0038 | 0.4125 ± 0.0057 | 0.7988 | 8,9,8,9,8 |
| B_jepa_ft_pairfeats | 0.7980 ± 0.0022 | 0.8848 ± 0.0023 | 0.0789 ± 0.0042 | 0.4153 ± 0.0180 | 0.7983 | 10,9,9,9,8 |
| C_jepa_frozen_pairfeats | 0.7733 ± 0.0021 | 0.8622 ± 0.0016 | 0.0364 ± 0.0071 | 0.4593 ± 0.0097 | 0.7722 | 14,16,24,32,15 |
| D_cpc_ft_pairfeats | 0.8001 ± 0.0012 | 0.8873 ± 0.0014 | 0.0781 ± 0.0066 | 0.4132 ± 0.0074 | 0.8012 | 8,9,8,9,8 |
| EdgeBank tw (seed 0) | 0.6440 | 0.7214 | 0.0020 | 0.3867 | – | – |
| EdgeBank ∞ (seed 0) | 0.5250 | 0.5881 | 0.0020 | 0.4281 | – | – |

Validation MRR (overall): A 0.4731 ± 0.0073, B 0.5580 ± 0.0064, C 0.5250 ± 0.0115, D 0.5409 ± 0.0292, A_pf 0.8176 ± 0.0014, B_pf 0.8151 ± 0.0015, C_pf 0.7903 ± 0.0013, D_pf 0.8176 ± 0.0011.

**Paired per-seed differences on wiki** (mean ± 95% t half-width; paired t-test p in parentheses). Source: `S/tables.py` on the same `metrics.json` files; the means and half-widths equal `R/docs/experiment_report.md` §4.

| comparison | split | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| **B − A** | test | **+0.0488 ± 0.0160** (p=0.001) | +0.0558 ± 0.0179 (0.001) | **−0.0099 ± 0.0086** (0.033) | **+0.0317 ± 0.0112** (0.001) |
| B − A | val | +0.0849 ± 0.0077 (<0.001) | +0.0928 ± 0.0087 | +0.0070 ± 0.0041 (0.009) | +0.0609 ± 0.0134 |
| D − A | test | +0.0436 ± 0.0135 (0.001) | +0.0500 ± 0.0143 | −0.0087 ± 0.0076 (0.033) | +0.0240 ± 0.0205 (0.031) |
| D − A | val | +0.0678 ± 0.0299 | +0.0742 ± 0.0330 | +0.0042 ± 0.0031 | +0.0619 ± 0.0218 |
| **B − D** | test | **+0.0051 ± 0.0239** (0.585) | +0.0059 ± 0.0259 (0.562) | −0.0012 ± 0.0128 (0.807) | +0.0076 ± 0.0163 (0.264) |
| B − D | val | +0.0171 ± 0.0308 | +0.0186 ± 0.0339 | +0.0029 ± 0.0034 | −0.0010 ± 0.0208 |
| C − A | test | −0.0013 ± 0.0073 (0.650) | +0.0041 ± 0.0081 | −0.0462 ± 0.0081 (<0.001) | −0.0455 ± 0.0172 (0.002) |
| C − A | val | +0.0519 ± 0.0138 | +0.0585 ± 0.0149 | −0.0131 ± 0.0060 | +0.0385 ± 0.0168 |
| B − C | test | +0.0500 ± 0.0153 | +0.0517 ± 0.0165 | +0.0362 ± 0.0113 | +0.0771 ± 0.0135 |
| B_pf − A_pf | test | −0.0030 ± 0.0030 (0.054) | −0.0033 ± 0.0031 (0.043) | −0.0004 ± 0.0068 | +0.0028 ± 0.0193 |
| D_pf − A_pf | test | −0.0008 ± 0.0025 | −0.0008 ± 0.0026 | −0.0012 ± 0.0049 | +0.0007 ± 0.0086 |
| C_pf − A_pf | test | −0.0277 ± 0.0023 | −0.0258 ± 0.0019 | −0.0430 ± 0.0079 | **+0.0467 ± 0.0103** |

Relative gains (from the means above): B − A is +10.9% overall (0.0488 / 0.4456), +11.4% on repeated pairs and +13.1% on low-history.

### 2.2 tgbl-uci (corrected sweep, code 4208591), test MRR

Source: `R/round1/runs/tgbl-uci/<setup>/seed{0..4}/metrics.json` via `S/tables.py`. Equal to `R/docs/experiment_report.md` §5.

| setup | overall | repeated | new | low-history | seed-0 overall | epochs_run |
|---|---|---|---|---|---|---|
| A_scratch | 0.2318 ± 0.0115 | 0.2915 ± 0.0127 | 0.0835 ± 0.0098 | 0.1735 ± 0.0036 | 0.2362 | 14,19,15,18,9 |
| B_jepa_ft | 0.2242 ± 0.0115 | 0.2822 ± 0.0130 | 0.0802 ± 0.0097 | 0.1656 ± 0.0180 | 0.2343 | 10,28,13,19,14 |
| C_jepa_frozen | 0.1637 ± 0.0143 | 0.2002 ± 0.0190 | 0.0730 ± 0.0038 | 0.1099 ± 0.0163 | 0.1778 | 35,48,45,50,50 |
| D_cpc_ft | 0.2217 ± 0.0126 | 0.2801 ± 0.0139 | 0.0769 ± 0.0097 | 0.1589 ± 0.0091 | 0.2283 | 18,21,12,8,19 |
| A_scratch_pairfeats | 0.4449 ± 0.0037 | 0.6077 ± 0.0038 | 0.0409 ± 0.0038 | 0.3226 ± 0.0045 | 0.4423 | 15,17,15,14,14 |
| B_jepa_ft_pairfeats | 0.4435 ± 0.0040 | 0.6047 ± 0.0047 | 0.0430 ± 0.0041 | 0.3177 ± 0.0096 | 0.4462 | 13,14,13,15,13 |
| C_jepa_frozen_pairfeats | 0.4133 ± 0.0031 | 0.5691 ± 0.0050 | 0.0264 ± 0.0036 | 0.3499 ± 0.0093 | 0.4157 | 22,24,30,24,50 |
| D_cpc_ft_pairfeats | 0.4404 ± 0.0061 | 0.6018 ± 0.0068 | 0.0399 ± 0.0044 | 0.3088 ± 0.0198 | 0.4373 | 15,13,14,14,14 |
| EdgeBank tw | 0.3234 | 0.4528 | 0.0020 | 0.2497 | – | – |
| EdgeBank ∞ | 0.1084 | 0.1513 | 0.0019 | 0.2888 | – | – |

| comparison | split | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| **B − A** | test | **−0.0076 ± 0.0143** (p=0.215) | −0.0093 ± 0.0162 (0.186) | **−0.0033 ± 0.0128** (0.519) | **−0.0079 ± 0.0150** (0.217) |
| B − A | val | +0.0044 ± 0.0104 | +0.0058 ± 0.0151 | +0.0018 ± 0.0029 | −0.0004 ± 0.0061 |
| D − A | test | −0.0101 ± 0.0089 (0.035) | −0.0114 ± 0.0086 | −0.0066 ± 0.0104 | −0.0146 ± 0.0081 (0.008) |
| D − A | val | +0.0028 ± 0.0109 | +0.0028 ± 0.0156 | +0.0028 ± 0.0042 | −0.0036 ± 0.0107 |
| **B − D** | test | **+0.0025 ± 0.0079** (0.433) | +0.0021 ± 0.0104 | +0.0033 ± 0.0051 | +0.0066 ± 0.0141 |
| C − A | test | −0.0681 ± 0.0129 | −0.0913 ± 0.0174 | −0.0105 ± 0.0074 | −0.0636 ± 0.0159 |
| B_pf − A_pf | test | −0.0015 ± 0.0063 | −0.0029 ± 0.0075 | +0.0021 ± 0.0053 | −0.0049 ± 0.0096 |
| D_pf − A_pf | test | −0.0045 ± 0.0055 | −0.0059 ± 0.0059 | −0.0010 ± 0.0051 | −0.0138 ± 0.0200 |
| C_pf − A_pf | test | −0.0317 ± 0.0037 | −0.0386 ± 0.0038 | −0.0144 ± 0.0069 | +0.0273 ± 0.0090 |

uci validation MRR (overall): A 0.2036 ± 0.0039, B 0.2080 ± 0.0076, C 0.1380 ± 0.0116, D 0.2064 ± 0.0086.

### 2.3 The invalid first uci sweep (for the record only; never reported)

Source: `[final test]` lines in `R/round1/logs/runs/tgbl-uci/<setup>/seed<k>/attempt*.log` for the succeeded attempts at code 9874b7c. The metrics.json files were overwritten by the rerun. Extracted by `S/uci_invalid.py`. These are 5-seed means of 4-decimal per-seed values.

| setup | invalid test overall / rep / new / low | valid (rerun) overall |
|---|---|---|
| A_scratch | 0.1823 / 0.2202 / 0.0882 / 0.1547 | 0.2318 |
| B_jepa_ft | 0.1852 / 0.2241 / 0.0885 / 0.1565 | 0.2242 |
| C_jepa_frozen | 0.1788 / 0.2166 / 0.0851 / 0.1487 | 0.1637 |
| D_cpc_ft | 0.2171 / 0.2677 / 0.0913 / 0.1773 | 0.2217 |
| A_scratch_pairfeats | 0.4084 / 0.5597 / 0.0327 / 0.3750 | 0.4449 |
| B_jepa_ft_pairfeats | 0.4116 / 0.5648 / 0.0311 / 0.3664 | 0.4435 |
| C_jepa_frozen_pairfeats | 0.3920 / 0.5380 / 0.0293 / 0.3751 | 0.4133 |
| D_cpc_ft_pairfeats | 0.4114 / 0.5630 / 0.0348 / 0.3827 | 0.4404 |

Invalid-sweep pretraining had a degenerate encoder already at initialisation. Context RankMe at init was 3.29–3.48 (of 172), with mean pairwise cosine 0.913–0.922. Final JEPA RankMe was 3.1–3.8 (cos 0.929–0.941), and final CPC RankMe 4.3–4.5. After the fix, RankMe at init was 90.2–96.3. Source: `[init]` and `[epoch 30]` lines of `R/round1/logs/runs/tgbl-uci/pretrain_*/seed*/attempt1.log` (invalid) and `attempt2.log` (valid).

### 2.4 Round-1 data re-analysed with the round-2 pre-registered method

In round 2, `scripts/stats.py` was run on the round-1 runs. It computes a paired per-seed t-test and a paired circular block bootstrap over events in time order (10,000 resamples, blocks of 500, seed 0), with Holm correction over the 6-test family. GoogleLocal tests count as "not run", p = 1. Sources: `R/round1/stats/tgbl-wiki-v2_test_B-A.json`, `tgbl-uci_test_B-A.json`, `*_B-D.json`, `holm.json`, `verdict.json`. `wiki_test_B-A.json` is byte-identical to `tgbl-wiki-v2_test_B-A.json`.

| dataset / group | B − A | t 95% | boot 95% | t p | boot p | Holm p | label (round-2 rule, without A_long) |
|---|---|---|---|---|---|---|---|
| wiki / new | −0.0099 | [−0.0185, −0.0013] | [−0.0168, −0.0035] | 0.0330 | 0.0014 | 0.1648 | **worse** (both intervals < 0) |
| wiki / low-history | +0.0317 | [+0.0205, +0.0428] | [+0.0203, +0.0431] | 0.0014 | 0.0002 | **0.0084** | "not robust: no B − A_long result (e)" |
| wiki / overall | +0.0488 | [+0.0327, +0.0648] | [+0.0376, +0.0595] | 0.0011 | 0.0002 | – | – |
| wiki / repeated (guard) | +0.0558 | [+0.0380, +0.0737] | [+0.0434, +0.0679] | – | – | – | guard met |
| uci / new | −0.0033 | [−0.0161, +0.0096] | [−0.0055, −0.0011] | 0.5189 | 0.0036 | 1.0 | inconclusive |
| uci / low-history | −0.0079 | [−0.0230, +0.0071] | [−0.0132, −0.0021] | 0.2167 | 0.0132 | 0.8669 | inconclusive |
| uci / repeated (guard) | −0.0093 | [−0.0255, +0.0069] | [−0.0120, −0.0064] | – | – | – | guard **not met** |

Overall verdict on round-1 data: H-new "not tested" (GoogleLocal not run); H-low not supported; hypothesis "not supported" (`R/round1/stats/verdict.json`).

B − D on test, with the bootstrap: wiki overall +0.0051 (t [−0.0188, +0.0291], boot [+0.0004, +0.0097]); uci overall +0.0025 (t [−0.0054, +0.0104], boot [−0.0007, +0.0059]).

Effect of excluding the early-stopping subsample on val (view `excl_selection`): wiki B − A val is +0.0849 on all val events and +0.0859 on events outside the 2,000-event subsample; uci +0.0044 vs +0.0045. Source: `R/round1/stats/tgbl-wiki-v2_val_B-A.json` and `tgbl-uci_val_B-A.json`.

Time bins on wiki (exploratory; `R/round1/stats/wiki_test_bins.json`, `wiki_val_bins.json`; bins by event position because round-1 `groups_*.npz` have no timestamps):
- Test B − A is positive in all 10 bins overall (+0.0179 to +0.0744) and on low-history (+0.0134 to +0.0534), and negative in all 10 bins on new pairs (−0.0052 to −0.0175).
- Val (outside the subsample) B − A is +0.0407 to +0.1437 overall.

### 2.5 Pretraining collapse metrics, final epoch (all 20 valid wiki and uci pretrains ran 30/30 epochs)

Source: `R/round1/stats/report.md` (collapse tables), `R/round1/runs/<ds>/pretrain_*/seed*/metrics.json`. RankMe is at most min(4096 probes, d = 172).

| dataset | loss | ctx RankMe init | epoch-1 / minimum (epoch) | first epoch ≥ init | final ctx RankMe | final ctx std | final mean cos |
|---|---|---|---|---|---|---|---|
| wiki | JEPA | 100.8–103.8 | 54.3–64.4 (ep 1) | 4–5 | 133.7–134.3 | 0.849–0.860 | 0.075–0.092 |
| wiki | CPC | 100.8–103.8 | 110.4–112.5 at ep 1 (no dip) | 1 | 134.4–135.0 | 0.835–0.839 | 0.057–0.060 |
| uci (valid) | JEPA | 90.2–96.3 | 51.0–55.9 at ep 1; min 35.8–41.3 (ep 7–10) | never | **55.9–72.4** (target 48.3–63.1) | 0.616–0.752 | **0.207–0.498** |
| uci (valid) | CPC | 90.2–96.3 | 93.5–96.5 (ep 1) | 1 | 124.1–125.0 | 0.661–0.669 | 0.063–0.069 |

So there is no collapse on wiki. On uci, JEPA collapses partly (final RankMe below its value at initialisation) and CPC does not. The fallback `pretrain.var_weight=0.1` was never run, in either round (`R/docs/experiment_report.md` §6; `R/docs/final_report.md` §4).

### 2.6 What the milestone claimed (verbatim from `M`)

The milestone file `M` is dated 2026-11-11 23:54 PST (2026-11-12 07:54 UTC; `ls -l`). That is after the wiki sweep and the first (invalid) uci sweep, and before the uci fix. It reports **tgbl-wiki-v2 only**.

Setup text in `M`: "Dataset tgbl-wiki-v2 (9,227 nodes, 157,474 events). Metric: MRR against the official TGB negatives, overall and per group. 5 seeds per setup, default settings, nothing tuned. All runs on Modal GPUs (50 runs, about 4--14 minutes each)."

Hypothesis text in `M`: "the gain Δ = MRR_(B) − MRR_(A) is positive on those two groups [new pairs, low-history nodes (fewer than 5 past events)], with no loss larger than 0.01 on repeated pairs."

"Checks pass. Our evaluation reproduces the official TGB leaderboard for EdgeBank exactly. With pair features our scratch model scores 0.801, matching published DyGFormer (0.798). Pretraining did not collapse (embeddings stay diverse)."

Milestone table ("tgbl-wiki-v2 test results. Gains are paired per seed."):

| Test MRR (5 seeds) | Overall | Repeated pairs | New pairs | Low-history |
|---|---|---|---|---|
| (A) Scratch | 0.446 | 0.488 | 0.097 | 0.241 |
| (B) JEPA → fine-tune | 0.494 | 0.544 | 0.087 | 0.272 |
| (C) JEPA → frozen | 0.444 | 0.492 | 0.051 | 0.195 |
| (D) CPC → fine-tune | 0.489 | 0.538 | 0.089 | 0.265 |
| (A) Scratch + pair features | 0.801 | 0.888 | 0.079 | 0.413 |
| (B) JEPA + pair features | 0.798 | 0.885 | 0.079 | 0.415 |
| EdgeBank / DyGFormer / TGN (published) | 0.571 / 0.798 / 0.396 | | | |
| **Gain B − A** (95% interval) | **+0.049** ± 0.016 | **+0.056** ± 0.018 | −0.010 ± 0.009 | **+0.032** ± 0.011 |
| Gain B − D (JEPA vs. CPC) | +0.005 ± 0.024 | +0.006 ± 0.026 | −0.001 ± 0.013 | +0.008 ± 0.016 |

Milestone bullets, "What this says":
- "**Pretraining helps overall** (+0.049, about +11%) and on **low-history nodes** (+0.032), and repeated pairs do not get worse. That part of the hypothesis holds."
- "**It does not help new pairs.** The change is −0.010 on test and +0.007 on validation, so there is no real effect; all models stay near 0.09."
- "**It is not specific to JEPA.** Contrastive pretraining (D) gives almost the same gain."
- "**Frozen JEPA features** (C) are as good as scratch overall but worse on new pairs, so fine-tuning matters."
- "**With pair features, pretraining adds nothing**: the simple counts already carry the signal."
- "Caveat: 89% of Wikipedia test events are repeated pairs, so the new-pair test is weak on this dataset."

Milestone "Next Steps":
1. A dataset where most test edges are new pairs (GoogleLocal or tgbl-review).
2. UCI: fix the data issue (edge feature = event index) and rerun.
3. Ablations on Wikipedia (10% data, history length, JEPA horizons, predictor, width).
4. More seeds to separate JEPA from CPC.

**Check of the milestone against the round-1 files.** Every milestone number equals the round-1 value rounded to 3 decimals, with one exception. B's repeated-pair MRR is 0.543469 (`S/tables.py` on `R/round1/runs/tgbl-wiki-v2/B_jepa_ft/seed*/metrics.json`), which rounds to **0.543**, but `M` prints 0.544 (double rounding via 0.5435). Two smaller points:
- "about 4–14 minutes each": per-setup means were 5.3–14.1 min, but single runs took 4.41–16.64 min (`R/round1/logs/runs/tgbl-wiki-v2/*/seed*/attempt1.json`).
- "Pretraining did not collapse": true for wiki. The later corrected uci sweep showed partial JEPA collapse (§2.5).

---

## 3. Problems found in round 1 and how they were fixed

### 3.1 tgbl-uci edge feature was the event index (invalidated the first uci sweep)
- **What:** py-tgb's tgbl-uci stores a 1-dim `msg` that is the event index 1…59,835. Round 1 fed it raw into the encoder, which made every history token nearly identical. The encoder was degenerate at initialisation: RankMe ≈ 3.3–3.5 of 172, mean cosine 0.91–0.92 (§2.3).
- **When found:** while writing the round-1 report, after the first uci sweep finished (07:10 UTC). MEM: "07:20 UTC … FOUND".
- **Fix:** commit **4208591** (2026-11-12 14:29 PST), "Add use_edge_feat; turn off tgbl-uci's edge feature (it is the event index)". It adds a top-level config key `use_edge_feat` (default true) and sets it false in `configs/uci.yaml`, with a test. Wiki is unchanged. Source: `git -C R show 4208591`.
- **Rerun:** all 50 uci runs, launch `uci_fix_v1`, 22:30–23:02 UTC, 50/50 succeeded, 240.60 GPU-min. Before the rerun, 50 tests passed on Modal (`R/round1/logs/tests/4208591de1_L40S.log`).
- **Effect on numbers:** the invalid sweep gave A 0.1823 and B 0.1852 (B − A ≈ +0.003). The valid sweep gave A 0.2318 and B 0.2242 (B − A = −0.0076). With pair features, A_pf went from 0.4084 to 0.4449 (§2.3). Only the valid sweep was ever reported. The milestone only promised the fix ("UCI: fix a data issue … and rerun").
- **Cost of the mistake:** 5.82 GPU-h (17.2% of round-1 GPU time; §1.4). In round 2 this became HANDOFF fix 3.1.1 ("Already fixed … Just confirm it is in effect"; `R/HANDOFF.md` §3.1), and round 2 ran uci with the edge feature off (`R/docs/final_report.md` §2.2 title).

### 3.2 Orchestrator crash (JWT expiry)
- **What:** at about 03:19 UTC, the `main_all_v1` orchestrator call died when the local Modal client's auth token expired while it was waiting on the call (`AuthError: Jwt is expired`). Runs already started finished normally, but nothing new started for about 1 h. `main_all_v1` status was last updated at 03:19:18; the last wiki run of v1 ended at 03:26:46; `main_all_v2` was launched at 04:25:44, a gap of 66 min.
- **Fix:** commit **b714d29** (2026-11-11 20:25 PST), "modal_sweep: spawn the orchestrator instead of awaiting it; wait on live leases". Relaunched as `main_all_v2`, which skipped the 15 completed runs (15 `skip_done` events) and waited on the leases of the 3 running GoogleLocal pretrains.
- **Effect on results:** none. All 50 wiki runs succeeded on their first attempt. The only cost was about 1 h of lost wall-clock time; Modal bills only running containers, so no money was spent while waiting.
- Sources: `R/docs/experiment_report.md` §8; `git -C R show b714d29`; MEM; `R/round1/logs/launches/main_all_v1|v2/`.

### 3.3 GoogleLocal cancelled
- **Plan:** `main_all` included GoogleLocal A–D (30 jobs: pretrain_jepa, pretrain_cpc, A, B, C, D × 5 seeds). At 05:39 UTC a second orchestrator, `gl_assist_v1`, started the last 4 GoogleLocal pretrains early.
- **Cancellation:** at 06:25 UTC the user said "only finish off the uci runs. do not start GoogleLocal" (MEM). Both apps were stopped. This killed 7 in-flight GoogleLocal pretrains and 4 in-flight uci attempts; uci was relaunched alone as `uci_v3` (06:26:34). The memory notes describe the user as cost-sensitive (`…/memory/modal-experiment-setup.md`). MEM's ETA for the GoogleLocal pretrains alone was about 09:15–09:30 UTC; fine-tune runtimes had not been measured.
- **Outcome:** 3 pretrains finished (jepa s0, s1; cpc s0; 443.57 GPU-min) and gave only collapse metrics (§4). 7 were killed (≈534 GPU-min, 8.90 h, discarded). 0 of 20 fine-tunes ran. So the new-pair hypothesis was never tested on a new-pair-only dataset in round 1. In round 2, GoogleLocal was run (A/B/D × 5 seeds; `R/docs/final_report.md` §2.3).
- **Cost:** 7.39 h + 8.90 h = 16.29 GPU-h (48.0% of round-1 GPU time) with no result tables.

### 3.4 Other round-1 issues (documented, not bugs in the results)
- **Not compute-matched:** B, C and D got 30 pretraining epochs (4–6 min on wiki) plus fine-tuning; A only early-stopped training (15–30 of 50 epochs). See `R/docs/experiment_report.md` §8. Fixed in round 2 with **A_long** (`train.min_epochs`, commit 59673a6; N = 59 on wiki, 47 on uci). Round-2 wiki B − A_long is +0.0129, against B − A +0.0503 (`R/docs/stats/tgbl-wiki-v2_test_B_jepa_ft_vs_A_long.json`, `…_vs_A_scratch.json`).
- **Validation overstated the gain:** wiki B − A was +0.0849 on val and +0.0488 on test. Two group differences changed sign between val and test: B − A on new pairs, and C − A on low-history (`R/docs/experiment_report.md` §4).
- **Statistics:** round 1 used only per-seed t-intervals (df = 4), with no multiplicity control (a Bonferroni remark only). Round 2 pre-registered t-intervals plus a block bootstrap plus Holm (`R/HANDOFF.md` §4). `R/HANDOFF.md` §3.2 item 4 states that "round-1 checks showed i.i.d. resampling gives intervals about 3× too narrow on wiki". I could not find that check in the round-1 files: UNVERIFIED.
- **GPU nondeterminism at a fixed seed:** wiki A_scratch seed 0 gave test 0.4366 in the k1 benchmark (code 7ae4904), 0.4376 in the k3 benchmark, and 0.4376 in the sweep (code 9874b7c). The training loss already differed at epoch 1 (0.6197 vs 0.6196). Sources: `R/round1/logs/runs_bench/l40s_k1|l40s_k3/tgbl-wiki-v2/A_scratch/seed0/attempt1.log`; `R/round1/runs/tgbl-wiki-v2/A_scratch/seed0/metrics.json`.
- **pytest failure at 9874b7c:** 1 of 49 tests failed (`test_rejects_wrong_files`: the corrupted-file test did not change the file). This was a test bug, fixed by test-only commit 098f232. The wiki sweep ran at code 9874b7c; the failure touched only the GoogleLocal loader test (`R/round1/logs/tests/9874b7c7c0_L40S.log`; `git -C R log` 098f232).
- **Report wording, minor:** `R/docs/experiment_report.md` §7 gives driver 610.57.04 for all runs, but 14 uci-rerun attempts ran on driver 620.70.06 (attempt JSON `gpu` field). Its §3 Gate 4 says "mean cosine 0.93 at epochs 1–2"; the log shows 0.928 at epoch 1 and 0.820 at epoch 2 (`R/round1/logs/runs_bench/l40s_k3/tgbl-wiki-v2/pretrain_jepa/seed0/attempt1.log`). Its §7 "three runs per GPU gave only ~1.25x throughput" matches per-epoch times: A_scratch epoch time was ≈15.2 s alone (train 4.7 s + val 10.5 s) and ≈36.8 s with 3 per GPU (9.5 + 27.3 s), giving 3 × 15.2 / 36.8 ≈ 1.24×. My derivation is from the two bench logs.

### 3.5 Phase-0 bug fixes made in round 2 (HANDOFF §3.1; commits 5504294..c669e8a) and their effect on round-1 numbers

Commits (`git -C R log 5504294..c669e8a`, all on 2026-12-02 PST): 05d730f (strict config), 7baef3b (EdgeBank name), 545166a (deterministic mode), f5b813d (lean plans), 06b9eac (fail fast), 66a0f1f (val excluding the selection subsample), ccd5154 (negatives ≠ dst), 59673a6 (`train.min_epochs`), d92be12 (non-finite scores), ce82dc7 (`edge_dim` recorded), 2096dae (event times in groups npz), c669e8a (resume after preemption). c669e8a is the frozen code commit of round 2. a30e48d (`summarize --delta` warning) is outside the frozen code paths.

| # | problem in round 1 | fix (commit) | did it affect round-1 numbers? | by how much / evidence |
|---|---|---|---|---|
| 3.1.1 | uci `msg` = event index | `use_edge_feat: false` (4208591, round 1) | yes, the first uci sweep (§3.1) | invalid sweep discarded; the valid rerun was reported |
| 3.1.2 | **Val metrics included the selection subsample.** Early stopping picks the best epoch on a fixed 2,000-event val subsample, and the reported full-val MRR contains those events | `val_excl_sel` metrics and mask (66a0f1f) | val numbers only (test was never used for selection) | negligible. Round-1 wiki B − A val is +0.0849 on all events and +0.0859 outside the subsample; uci +0.0044 vs +0.0045. Per setup: wiki A 0.4731 vs 0.4724, B 0.5580 vs 0.5583 (`R/round1/stats/*_val_B-A.json`). Round 2: +0.0880 vs +0.0889 (`R/docs/stats/tgbl-wiki-v2_val_B_jepa_ft_vs_A_scratch.json`), so the val > test gap is not selection bias (`R/docs/final_report.md` §5) |
| 3.1.3 | **Training negative could equal the positive dst** (`torch.randint(dst_min, dst_max+1)` without excluding dst), i.e. label noise | redraw collisions from a separate seed-derived generator; all other negatives unchanged (ccd5154) | yes, all learned supervised runs, but tiny | Collision rate = 1/(number of candidate dsts): wiki 1/1,000, about 110 of 110,232 training negatives per epoch (0.10%); uci 1/1,898, about 22 of 41,884 (0.05%); GoogleLocal about 7 of 1,802,833 per epoch. Counts are `neg_redrawn` in round-2 `R/runs/<ds>/A_scratch/seed*/metrics.json`; the first-draw stream is identical to round 1's, so round 1 had the same collisions. The effect cannot be separated from hardware and nondeterminism. Combined round-1 → round-2 change in 5-seed test means: wiki A 0.4456 → 0.4432, A_pf 0.8009 → 0.8020, B 0.4943 → 0.4935; uci A 0.2318 → 0.2301, B 0.2242 → 0.2268. Seed-0 wiki A: 0.4376 → 0.4453 (L40S) / 0.4342 (H100); A_pf: 0.7988 → 0.8024 / 0.7990 (`R/docs/final_report.md` "What changed since round 1"; round-2 seed-0 values confirmed in `R/logs/runs/tgbl-wiki-v2/A_scratch*/seed0/attempt1|2.log`). All shifts are ≤ 0.011, within the gate tolerance of 0.02 |
| 3.1.4 | **NaN handling.** (a) If val MRR is always NaN, `best["state"]` stays None and `load_state_dict(None)` crashes at the end. (b) Found during round 2: a NaN positive score ranked first (rr = 1) | (a) fail fast with a clear error (06b9eac); (b) evaluation fails on non-finite scores (d92be12; `R/docs/final_report.md` Deviations 5) | (a) no: no round-1 run exited non-zero (`R/docs/experiment_report.md` §8; 0 failed attempts in `R/round1/logs`). (b) **UNVERIFIED for round 1**: raw scores were not saved | Indirect evidence for (b): every round-1 run reports `full_split: true` with plausible MRRs, and round 2 (same model, d92be12 active) hit no non-finite score in any run ("Failures: none", `R/docs/final_report.md` §7). The likely effect is zero, but this was not checked on round-1 data |
| 3.1.5 | **EdgeBank TGB-reference evaluator name** was hard-coded `Evaluator(name="tgbl-wiki")`, also for uci | use the dataset's py-tgb name; refuse non-tgbl datasets (7baef3b) | no | Round-2 uci TGB-protocol numbers equal round 1 exactly: `--bs 1` 0.1086 / 0.3240 (val 0.1143 / 0.2300); `--bs 200` 0.0785 / 0.2216 (val 0.0817 / 0.1601) (`R/logs/runs/tgbl-uci/edgebank_tgb_reference_bs*/seed0/attempt1.log` vs `R/round1/logs/runs/tgbl-uci/…`) |
| 3.1.6 | **No deterministic mode** | config key `deterministic` wired to `seed_everything` and deterministic algorithms + cuBLAS workspace (545166a); kept **off** in every round-2 run | no (off in both rounds) | Round 1 was not bit-reproducible: seed-0 A test 0.4366 vs 0.4376 (§3.4). Round 2, same commit, same seed: 0.4453 (L40S) vs 0.4342 (H100) |
| 3.1.7 | `summarize.py --delta` silently skipped setups with no common seeds | warning (a30e48d) | no | every round-1 comparison had all 5 seeds in common (`R/docs/experiment_report.md` §4–5, n = 5 everywhere) |
| 3.1.8 | **`--set` accepted unknown keys silently** (and typos in dataset yamls) | unknown keys are errors (05d730f) | no | all round-1 `--set` keys were valid: `scorer.pair_feats` ×64, `pretrain.loss` ×19, `runs_root` ×5 (from the argv of all 175 attempt JSONs). `configs/{wiki,uci,googlelocal}.yaml` at 7ae4904, 9874b7c and 4208591 have no keys missing from `configs/base.yaml` (checked by me with PyYAML via `git show`) |
| (new) | Not compute-matched (A vs B) | `train.min_epochs`, A_long (59673a6) | not a bug; it changes the interpretation | wiki B − A_long +0.0129 vs B − A +0.0503 (round 2) |

`R/docs/final_report.md` ("What changed since round 1") concludes: "The conclusions of round 1 on wiki and uci are unchanged; A_long is new and removes most of wiki's B − A gain."

---

## 4. Round-1 GoogleLocal pretraining metrics (RankMe dip and recovery)

Finished runs: `R/round1/runs/GoogleLocal/pretrain_{jepa,cpc}/seed*/metrics.json` (`init_probe`, per-epoch `ctx_rankme`, etc.; 9,015 steps per epoch). Killed runs: `[init]` and `[epoch n]` lines in `R/round1/logs/runs/GoogleLocal/*/seed*/attempt1.log`. Probe = 4,096 (node, time) anchors from training events; RankMe ≤ 172.

| run | status | epochs | ctx RankMe init | epoch 1 (= minimum) | first epoch with RankMe ≥ init | final / last logged RankMe | final std / mean cos | final loss | train min |
|---|---|---|---|---|---|---|---|---|---|
| pretrain_jepa s0 | finished | 30/30 | 93.19 | **33.97** | 9 | 108.30 (tgt 108.26) | 0.584 / 0.173 | 0.3404 | 144.61 |
| pretrain_jepa s1 | finished | 30/30 | 92.96 | **40.35** | 7 | 114.45 (tgt 114.37) | 0.540 / 0.185 | 0.3148 | 148.32 |
| pretrain_cpc s0 | finished | 30/30 | 93.19 | 96.27 (no dip) | 1 | 126.06 (tgt 126.05) | 0.452 / 0.226 | 4.8848 | 149.87 |
| pretrain_jepa s2 | killed | 23 logged | 94.94 | 27.6 | 9 | 107.9 at ep 23 | – | – | – |
| pretrain_jepa s3 | killed | 9 logged | 93.85 | 32.1 | 8 | 97.9 at ep 9 | – | – | – |
| pretrain_jepa s4 | killed | 9 logged | 98.47 | 31.0 | not yet (96.8 at ep 9) | 96.8 at ep 9 | – | – | – |
| pretrain_cpc s1 | killed | 23 logged | 92.96 | 97.0 | 1 | 125.0 at ep 23 | – | – | – |
| pretrain_cpc s2 | killed | 22 logged | 94.94 | 93.7 | 2 | 125.2 at ep 22 | – | – | – |
| pretrain_cpc s3 | killed | 11 logged | 93.85 | 97.3 | 1 | 123.3 at ep 11 | – | – | – |
| pretrain_cpc s4 | killed | no record | – | – | – | – | – | – | – |

JEPA ctx RankMe per epoch (finished runs; `metrics.json`):
- s0: 34.0 44.9 62.9 73.4 80.5 86.1 88.9 93.0 95.7 97.9 99.6 101.2 … 108.3
- s1: 40.4 57.3 71.2 78.4 86.0 92.2 96.8 100.0 103.2 … 114.5

Reading:
- JEPA's context RankMe drops sharply after epoch 1: from about 93–98 to 27.6–40.4 across all 5 JEPA seeds, 34.0 and 40.4 in the two finished runs. It then climbs back above its initial value by epoch 7–9 (seed 4 had not yet recovered when killed at epoch 9) and ends at 108.3 and 114.5. There is no collapse at the final epoch.
- CPC shows no dip and ends at 126.1.
- The JEPA loss **rises** during training (s0: 0.1466 → 0.3404; s1: 0.1671 → 0.3148), while the CPC InfoNCE loss falls (6.4681 → 4.8848).
- Valid-target fraction per horizon is a data property: horizon 1: 1.000, 2: 0.870, 4: 0.609, 8: 0.376. On wiki it is 1.000 / 0.966 / 0.925 / 0.868.
- These are the figures quoted in `R/HANDOFF.md` §2 and §7: "GoogleLocal 93 → 34–40, back by epoch ~8, final 108–115".
- Round 2 reproduced the pattern: JEPA init 93.0–98.5, minimum 29.3–39.5 at epoch 1, final 108.7–114.8; CPC final 125.4–127.2 (`R/docs/final_report.md` §4).
- Wiki comparison (gate 4 run, `R/round1/logs/runs_bench/l40s_k3/tgbl-wiki-v2/pretrain_jepa/seed0/attempt1.log`): ctx RankMe 102.02 at init, 54.3 at epoch 1 (cos 0.928), 56.4 at epoch 2 (cos 0.820), 112.8 at epoch 5, 134.0 at epoch 30. Over the 5 sweep seeds, wiki JEPA's minimum was 54.3–64.4 at epoch 1, back above init at epoch 4–5.

---

## 5. Round-1 EdgeBank gates and the TGB leaderboard check

**Gate 1–2, tgbl-wiki-v2** (code 7ae4904). Sources: `R/round1/logs/runs/tgbl-wiki-v2/edgebank_*/seed0/attempt1.log`, `R/round1/runs/tgbl-wiki-v2/edgebank_{unlimited,tw}/seed0/metrics.json`.

| | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (ours, strict time: memory holds only strictly earlier events) | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 1` (TGB protocol, per-event update) | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 200` (TGB protocol, batch 200) | 0.5267 | 0.5997 | 0.4947 | 0.5710 |
| TGB leaderboard tgbl-wiki-v2 (EdgeBank(unlimited) / EdgeBank(tw)) | 0.527 | 0.600 | 0.495 | 0.571 |

- `--bs 1` equals our evaluator to 4 decimals, and `--bs 200` reproduces the leaderboard to 3 decimals. So the evaluation pipeline (official negatives, tie handling, MRR) is correct.
- The smoke run reproduced 0.5250 (`dep test mrr 0.5249890768965224`, `R/round1/logs/runs_smoke/tgbl-wiki-v2/dep_check/seed0/attempt1.log`).
- Per group (test, ours): EdgeBank ∞: repeated 0.5881, new 0.0020, low-history 0.4281. EdgeBank tw: 0.7214 / 0.0020 / 0.3867. EdgeBank scores 0 for every never-seen pair, so new-pair MRR ≈ chance.
- **Leaderboard verified online on 2026-12-03** (https://tgb.complexdatalab.com/docs/leader_linkprop/, tgbl-wiki-v2, package ≥ 0.7.5). EdgeBank(tw): test 0.571, val 0.600. EdgeBank(unlimited): 0.495 / 0.527. DyGFormer: 0.798 ± 0.004 / 0.816 ± 0.005. TGN: 0.396 ± 0.060 / 0.435 ± 0.069. These match `R/docs/experiment_report.md` §3 (read 2026-11-11).
- The leaderboard now also lists newer, higher methods: TRACE 0.833, TPNet 0.827, Heuristic(LocalGlobal) 0.821, HyperEvent 0.810.

**Gate 1–2, tgbl-uci** (code 9874b7c; EdgeBank never uses edge features, so this sweep was not affected by the uci bug). Source: `R/round1/logs/runs/tgbl-uci/edgebank_*/seed0/attempt1.log`.

| | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.1143 | 0.2300 | 0.1084 | 0.3234 |
| `--bs 1` | 0.1143 | 0.2300 | 0.1086 | 0.3240 |
| `--bs 200` | 0.0817 | 0.1601 | 0.0785 | 0.2216 |

- uci has no official TGB leaderboard (py-tgb ships it as a supplementary dataset).
- `--bs 1` and strict time differ on test because 144 of 8,976 uci test events share a timestamp with the previous event (`R/docs/experiment_report.md` §3).
- `R/docs/experiment_report.md` §3 says Qarkaxhija & Scholtes 2026 (arXiv:2609.35364v1, Tables 1 and 5) report 0.3240 event-wise and 0.2216 batch-200. That is UNVERIFIED by me (not re-checked).
- Round 2 reproduced all uci EdgeBank numbers exactly (`R/docs/final_report.md` §7).

**Gate 3** (supervised sanity, wiki seed 0, code 7ae4904, `runs_bench`):
- A_scratch test 0.4366 (k1); loss 0.6197 → 0.2288, subsample val MRR 0.1871 → best 0.4808 at epoch 15, early stop at epoch 20.
- A_scratch_pairfeats test 0.7989 (k3); best epoch 3 of 8. Matches published DyGFormer 0.798.
- Group sizes add up (21,077 + 2,544 = 23,621).
- Sources: `R/round1/logs/runs_bench/l40s_k1/tgbl-wiki-v2/A_scratch/seed0/attempt1.log`, `R/round1/logs/runs_bench/l40s_k3/tgbl-wiki-v2/A_scratch_pairfeats/seed0/attempt1.log`.

**Gate 4** (collapse): passed on wiki (§4 last bullet).

---

## 6. What changed from the milestone (summary for the paper)

| milestone claim (wiki, round 1) | status after the corrected uci sweep (round 1) | status after round 2 (pre-registered; `R/docs/final_report.md`, `R/docs/stats/`) |
|---|---|---|
| Pretraining helps overall: B − A +0.049 ± 0.016 | uci: −0.0076 ± 0.0143 (no gain) | wiki +0.0503 (t [+0.0429, +0.0577]), but **B − A_long +0.0129**: about three quarters is extra training. uci −0.0032. GoogleLocal −0.0212 |
| Low-history +0.032 ± 0.011, "that part of the hypothesis holds" | uci −0.0079 ± 0.0150 | wiki +0.0233 (t [+0.0073, +0.0394], boot [+0.0125, +0.0342]), Holm p 0.0932 → **inconclusive**. uci −0.0075 inconclusive. GoogleLocal −0.0025 inconclusive. **H-low not supported.** (On round-1 data, the round-2 method gives wiki low-history Holm p 0.0084, but no A_long, so "not robust"; §2.4) |
| Repeated pairs do not get worse | uci −0.0093 ± 0.0162 (a loss > 0.01 not excluded) | wiki guard met; uci guard **not met** (boot lo −0.0084, t lo −0.0208) |
| No help on new pairs: −0.010 ± 0.009 | uci −0.0033 ± 0.0128 | wiki −0.0109 (inconclusive). uci +0.0004 (no effect). **GoogleLocal (all test events new) −0.0212, both intervals < 0 → "worse"**. H-new takes GoogleLocal's label: worse |
| Not specific to JEPA: B − D +0.005 ± 0.024 | uci B − D +0.0025 ± 0.0079 | wiki B − D +0.0114 (t [−0.0260, +0.0488]). **GoogleLocal: CPC beats JEPA**, B − D −0.0369 (t [−0.0422, −0.0316]); D − A +0.0157 on new pairs. Specificity question not applicable (no supported test) |
| Frozen C ≈ scratch overall, worse on new pairs | uci C − A −0.0681 (clearly worse; partial JEPA collapse) | wiki C − A +0.0014 overall, −0.0441 new (unchanged) |
| With pair features pretraining adds nothing | uci B_pf − A_pf −0.0015 ± 0.0063 | wiki B_pf − A_pf −0.0033; A_pf 0.8020 vs DyGFormer 0.798 (unchanged) |
| Checks pass (EdgeBank = leaderboard; no collapse) | uci JEPA partial collapse (final RankMe 55.9–72.4 vs 90.2–96.3 at init) | EdgeBank gates reproduced exactly; same collapse patterns |
| "89% of test events are repeated pairs, so the new-pair test is weak" | uci: 71% repeated | resolved by GoogleLocal (43,546 test events, 0 repeated) |
| **Overall (implicit): partly supported** | – | **Hypothesis not supported** (verdict, `R/docs/final_report.md` p.1) |

Method and setup changes between the milestone and the final results:
1. **Hardware and platform:** round 1 used Modal L40S throughout. Round 2 used Stanford Sherlock (Slurm), with one GPU model per dataset: wiki H100, uci A40, GoogleLocal L40S. Round 2 also added resume after preemption.
2. **Code:** frozen commit c669e8a, with the Phase-0 fixes listed in §3.5.
3. **Statistics:** round 1 used per-seed t-intervals only. Round 2 used per-seed t plus a block bootstrap, a pre-registered decision rule and Holm over 6 tests.
4. **New baseline:** A_long, a compute-matched A (N = 59 epochs on wiki, 47 on uci).
5. **New experiments:** GoogleLocal A/B/D × 5 seeds, and wiki at 10% labels (A/B/D). Round 2 reports B_frac10 − A_frac10 +0.141 overall, +0.028 on low-history and −0.029 on new pairs (`R/docs/final_report.md` §5).
6. **Milestone "Next Steps" status:**
   - GoogleLocal: done in round 2. tgbl-review: excluded by the user.
   - uci fix and rerun: done in round 1 (4208591, 2026-11-12).
   - Ablations: only 10% labels was run. History length, horizons, predictor and width are out of scope (`R/HANDOFF.md` §8).
   - More seeds: not done; 5 seeds kept, and 10 seeds is out of scope.

---

## 7. Items I could not verify (UNVERIFIED)
- The $80.71 round-1 bill (Modal billing; not in any repo file). The derived $2.38 per GPU-hour and the per-group cost split are my estimates.
- The runtime of `GoogleLocal/pretrain_cpc/seed4`: only a `start` event exists (`R/round1/logs/launches/gl_assist_v1/events.jsonl`, 05:39:51 UTC), with no attempt record or log. Its 46.15 GPU-min assumes it ran until 06:26:00.
- Exact kill times of the 10 killed or lost attempts. I used 06:26:00 UTC (±1 min) from MEM and the log mtimes; the lower bound from the last log writes is 498.61 min in total.
- Whether any round-1 run had a NaN positive score that counted as rank 1 (fix d92be12). Raw scores were not saved. This is very likely zero, but not checked.
- "round-1 checks showed i.i.d. resampling gives intervals about 3× too narrow on wiki" (`R/HANDOFF.md` §3.2 item 4): I found no such check in the round-1 files.
- The uci literature numbers (Qarkaxhija & Scholtes 2026; TGTalker TGN 0.051 ± 0.011) were taken from `R/docs/experiment_report.md` §3 and not re-checked.
- The round-1 `runs_bench/` outputs (metrics.json) are not in the archive. The bench numbers above come from their logs only.
