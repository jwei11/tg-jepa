> Copied on 2026-12-03 from the temporary workspace where it was written. Paths of the form `scope/cost/...` now live in `notes/scripts/scope/` (script, `report_out.md`, `results.json`); the downloaded YouTube CSV and npy headers were not copied. `../report.md` Section 2.5 is the reviewed version.

# Compute projection: the lean-plan design on the datasets we did not run

Label: cost. Read-only on the repo. Script: `scope/cost/project.py` (it parses all attempt logs itself, writes `scope/cost/results.json` and prints the tables below; full output in `scope/cost/report_out.md`).
Run with `<verify-env>/bin/python -I project.py`.

Status tags: **MEASURED** = read from round-1/round-2 logs; **DERIVED** = arithmetic on measured numbers; **VERIFIED** = read in an external source (given); **ASSUMPTION**; **ESTIMATE** = model output, rough.

**Timing caveat:** this projection was made on 2026-12-03, after the scope decisions, using round-2 measurements that did not exist when the team decided. It is a post-hoc check of those decisions, not one of the original reasons. Treat it as hindsight.

---

## 0. Bottom line

- **tgbl-review-v2 under the lean design** (pretrain_jepa + pretrain_cpc + A + B + D, 5 seeds = 25 runs, L40S):
  - **80–92 GPU-h**; 112 if every fine-tune ran to the 50-epoch cap (ESTIMATE).
  - That is 1.7–2.0× our GoogleLocal block (47.01), 1.3–1.5× everything in round 2 (60.62), and 2.4–2.7× everything in round 1 (33.93).
  - At the round-1 Modal rate that is $186–219 (cap $268).
  - Wall-clock: about 1 day on 4 L40S, about 10 h on 10 L40S.
  - It fits in memory with no code change: GPU about 7 GiB, RAM about 8–11 GiB.
  - The decision log assumed review costs about 2× GoogleLocal. This projection confirms that ratio (1.7–2.0×).
- **Every other unrun dataset except YouTube and Flickr** projects to **230–1,390 GPU-h each**. That is 4–23× all of round 2.
  - Their longest runs last 13–66 h. Comment, flight and WikiLink are over the 24 h limit of our Slurm template in both cases; Taobao, Yelp and Patent are over it in the high case.
  - tgbl-flight would exceed our 32 GB per-job RAM request. tgbl-comment and WikiLink might.
  - The 7 other TGB-Seq datasets need loader changes.
- **All 11 unrun datasets at 5 seeds:**
  - 4,100–7,700 GPU-h (cap 9,600), which is $9.6k–18.3k at Modal rates.
  - That is 44–81× the compute of both rounds together (94.55 GPU-h).
  - Wall-clock: about 17–32 days on 10 GPUs, or 43–80 days on 4.
- **Honesty points the section must respect:**
  1. **The decision log's dollar figures were for the rejected full Phase-2 plan, not the lean design.** That plan had 10 seeds, an LR search, ablations, 1% labels and the mechanism study. Its figures were about $3,100 for review and "$10k+" for each other TGB-Seq dataset. Under the lean design, review would have cost about $190–220 at Modal rates. **Do not write that review was unaffordable under the lean plan.** What is true:
     - adding review would have repeated round 2's entire compute 1.3–1.5 times over;
     - it would have tested H-new, which the pre-registered rule decides on GoogleLocal alone;
     - the team set the scope while still reacting to round 1 overrunning its estimate ($80.71 against about $25; that estimate may have covered only the main sweeps, so the report gives no ratio; report Section 10.6).
  2. **YouTube (TGB-Seq) is the cheapest possible second dataset with only new pairs.** Its repeat ratio is 0% (TGB-Seq Table 2/5, VERIFIED). It projects to 67–72 GPU-h, 1.4–1.5× GoogleLocal and a little cheaper than review. A reader could ask "why not YouTube?". The true answers:
     - it was never in the decision record;
     - it needs a loader extension (Section 5);
     - it has only 203 distinct timestamps (TGB-Seq Table 5);
     - H-new was pre-registered to be decided on GoogleLocal.
  3. In hindsight, GoogleLocal gave a clear negative: B − A = −0.021, both intervals below 0, all 5 seeds negative. Another 70–90 GPU-h dataset could have added a second label next to it but could not have changed the pre-registered H-new verdict.

---

## 1. Measured on GoogleLocal (round 2, Sherlock, NVIDIA L40S, code `c669e8a`; MEASURED)

| run | attempts (killed) | epochs per seed | s/epoch median (min–max) | ms/step | **GPU-s per 1M train events per epoch** | final val / test eval s | GPU-h, all attempts | peak GPU MiB | peak RSS MiB, clean / resumed attempts |
|---|---|---|---|---|---|---|---|---|---|
| pretrain_jepa | 8 (3) | 30 ×5 | 254.9 (242.2–272.2) | 28.28 | **141.4** | – | 10.96 | 3,997 | 1,964 / 3,214 |
| pretrain_cpc | 8 (3) | 30 ×5 | 267.4 (249.8–277.7) | 29.67 | **148.3** | – | 11.29 | 3,997 | 1,967 / 3,217 |
| A_scratch | 6 (1) | 40, 33, 50, 50, 42 (mean 43.0) | 166.5 (158.1–187.7) | 18.47 | **92.4** | 35.1 / 22.6 | 10.18 | 6,999 | 1,972 / 3,187 |
| B_jepa_ft | 6 (1) | 41, 46, 36, 30, 38 (mean 38.2) | 163.5 (158.2–173.5) | 18.14 | **90.7** | 34.9 / 22.5 | 8.90 | 7,329 | 1,951 / 3,201 |
| D_cpc_ft | 5 (0) | 25, 27, 30, 21, 14 (mean 23.4) | 170.1 (160.8–174.0) | 18.87 | **94.4** | 35.0 / 22.5 | 5.69 | 7,329 | 1,944 / – |

- **Inputs:** 1,802,833 training events, so 9,015 steps of 200 per epoch. Val is 67,588 events and test is 43,546, each with 101 candidates.
- **Per-epoch validation** on the 2,000-event subsample takes 1.0 s.
- **Total:** 47.01 GPU-h for the 25 learned runs (the report says the same). 6.35 GPU-h of it was in killed attempts, but those were resumed from their last finished epoch, so little was lost (Section 2 shows the clean model reproduces 47.0).
- **Per seed-block** (5 runs): 8.98, 9.41, 9.89, 9.19, 9.54 GPU-h, mean 9.40.
- **Per-run overhead** (wall time minus epochs and evals, in clean attempts) is 41–115 s, or 1.1–1.7% of wall.
- **Host-to-host spread:** per-seed medians range 242.7–273.6 s/epoch for pretraining and 158.6–171.9 s for fine-tuning, about ±5%.
- **Memory note for the report:**
  - "Peak RAM 3,217 MiB" comes from *resumed* attempts. A resume loads the checkpoint with the optimizer state on the CPU, which adds about 1.25 GiB, about 4× the 326 MB id table.
  - Clean attempts peaked at 1,928–1,972 MiB.
  - Peak GPU memory was 3,997 MiB in pretraining and 6,103–7,329 MiB in fine-tuning.
- **Source files:**
  - `logs/runs/GoogleLocal/<setup>/seed<k>/attempt<n>.json`: `wall_minutes`, `gpu`, `gpu_mem_used_max_mib`, `rss_max_mib`, `resumed`, `state`.
  - `attempt<n>.log`: per-epoch `train X s val Y s`, `[final val|test] … seconds=`, `[data]` line.
  - `runs/GoogleLocal/<setup>/seed<k>/metrics.json`: `epochs_run`, `n_train_events`, `steps_per_epoch`.

## 2. Cross-checks (MEASURED; DERIVED rates)

**Evaluation is linear in (events × candidates) and does not depend on node count.** The timings are full-split final evals.

| source | runs | µs per (event × candidate), test / val |
|---|---|---|
| GoogleLocal, L40S, round 2 (101 candidates) | 15 | 5.11 / 5.12 |
| wiki, L40S, round 2 Sherlock gate run (1,000 candidates) | 1 | 5.08 / 5.06 |
| wiki, L40S, round 1 Modal | 20 | 5.09 / 5.06 |
| uci, L40S, round 1 Modal (1,001 candidates) | 40 | 4.89 / 4.95 |
| wiki, H100, round 2 | 40 | 2.16 / 2.15 |
| uci, A40, round 2 | 25 | 6.96 / 7.03 |

The projection uses an L40S rate of **5.07 µs per event-candidate**.

**Training cost per step is not linear in events alone.** Every step has the same batch: 200 events, 600 histories of 32 tokens. Even so, on L40S:

| source | GPU | fine-tune ms/step | pretrain (JEPA / CPC) ms/step | GPU-s per 1M events per epoch (fine-tune; pretrain) |
|---|---|---|---|---|
| wiki (N = 9,227 id rows), round 2 Sherlock gate run | L40S | 8.15 | – | 40.8 |
| wiki, round 1 Modal | L40S | 7.25–8.88 (A/B/D) | 20.11 / 20.92 | 36–45; 101–105 |
| uci (N = 3,799), round 1 Modal | L40S | 7.62–8.57 | 19.05 / 20.00 | 38–43; 96–100 |
| GoogleLocal (N = 473,581), round 1 Modal | L40S | – | 32.18 / 32.02 | –; 160–161 |
| GoogleLocal, round 2 Sherlock | L40S | 18.14–18.87 | 28.28 / 29.67 | 91–94; 141–148 |
| wiki, round 2 | H100 | 7.43 | 13.41 / 13.95 | 37; 67–70 |
| uci, round 2 | A40 | 15.24–15.71 | 30.00 / 30.00 | 76–79; 150 |

- **Where the extra ~10 ms per step on GoogleLocal comes from:**
  - The encoder has a **dense id-embedding table** `nn.Embedding(num_nodes, 172)` (`tgjepa/models/encoder.py:44`), trained with dense Adam (`tgjepa/train/supervised.py:241`) or AdamW plus an EMA target copy (`tgjepa/train/pretrain.py:139`). Every step therefore reads and writes every row.
  - On GoogleLocal the table is 473,581 × 172 fp32 = **326 MB**.
  - Arithmetic check (DERIVED; not profiled): 10 ms at the L40S spec bandwidth of about 864 GB/s (quoted from memory, not re-checked) is about 26–30 passes over 326 MB. That matches the multiple reads and writes a dense Adam step makes.
  - The fits give:
    - fine-tune: `a = 7.95 ms + b = 22.2 ns × N`, so the node term is 57% of a GoogleLocal step;
    - pretraining (fitted on Modal, scaled ×0.88/×0.93 to Sherlock): JEPA `a = 17.5 ms, b = 22.8 ns`, CPC `a = 19.2 ms, b = 22.1 ns`, so the node term is 35–38% of a step.
  - **Caveat:** N and E grow together across wiki, uci and GoogleLocal, so an E-dependent effect cannot be separated out. An example would be more cache misses on the larger history index.
- **Modal vs Sherlock:**
  - GoogleLocal pretraining ran at 290 / 289 s per epoch on Modal (round 1, code `9874b7c`; the first epoch took 283.3 s, matching the decision log's "283 s/epoch").
  - On Sherlock it ran at 255 / 267 s per epoch (0.88–0.93×).
- **Other GPUs:** H100 is not much faster than L40S on these small-batch training steps (wiki 7.43 against 8.15 ms) but is 2.35× faster at evaluation. A40 is about 1.8× slower in training and about 1.4× slower in evaluation. **The projection is for L40S only.**
- **Model check:** applied to GoogleLocal itself, both rate models give 46.8–47.2 GPU-h, against 47.01 measured.

## 3. Method and assumptions

- **Design:** the same as round 2 on GoogleLocal.
  - Per seed: pretrain_jepa and pretrain_cpc (30 epochs each), then A, B and D (early stopping with patience 5, cap 50).
  - 5 seeds, batch 200, the same model (d = 172, L = 32, id table N × 172), no pair features, one run per L40S at Sherlock speed.
- **Epochs (ASSUMPTION):** each fine-tune uses GoogleLocal's mean epoch count (A 43.0, B 38.2, D 23.4). The **cap-50 column** is the ceiling under the same caps.
  - Pretraining is fixed at 30 epochs and makes up 40–47% of every block.
  - So if fine-tunes needed half as many epochs, totals would fall by only about 25%.
- **Two training-rate models:**
  - **linear:** GPU-s per epoch = GoogleLocal's per-event rate × training events. This is the stated assumption.
  - **node-aware:** per-step time a + b·N, anchored to reproduce GoogleLocal.
  - **low** = the cheaper model, fewer training events, 1% overhead. **high** = the dearer model, more training events, 2% overhead.
  - The linear model is the dearer one when N < 473,581: review, Flickr, YouTube, ML-20M, flight. The node-aware model is dearer for coin, comment, Taobao, Yelp, Patent and WikiLink.
- **Evaluation (ASSUMPTION, supported by Section 2):** events × (K + 1) × 5.07 µs. Each fine-tune evaluates the 2,000-event subsample every epoch, then the full val and test sets once.
- **Splits:**
  - **TGB:** 70/15/15 by time quantile (approximate because of tied timestamps). Review comes out as about 3.41M / 731k / 731k.
  - **TGB-Seq test sizes:** n_test is exact, read from the shape in each published `<name>_test_ns.npy` header. Source: `huggingface.co/datasets/TGB-Seq/<name>`, `main`, read 2026-12-03 with a 256-byte range request. GoogleLocal's header gives (43,546, 100), which matches our data, so the method checks out.
  - **TGB-Seq val sizes:** n_val is unpublished, so the model assumes 1.0–1.6 × n_test. GoogleLocal is 1.55× and YouTube 1.39×. YouTube's split was counted from its CSV: train 2,730,407 / val 324,756 / test 232,865, which sums to Table 2's 3,288,028.
  - n_train = E − n_val − n_test. TGB-Seq §4: a 70/15/15 split, with val/test restricted to nodes seen in training.
  - Patent: TGB-Seq Appendix B says half of the val/test patents' citations are history-only, so its n_train is an upper bound.
- **Node count N:** TGB uses [TGB] Table 1 nodes. TGB-Seq uses users + items + 1, or nodes + 1 (our loader's shared id space with id 0 unused, as for GoogleLocal).
- **Negatives K:** review and TGB-Seq 100; coin, comment and flight 20 (VERIFIED in the research notes).
- **Wall-clock:** greedy longest-first list scheduling of the 25 runs. B waits for pretrain_jepa of the same seed, and D for pretrain_cpc. No queue wait and no preemption are modelled.
- **Dollars:** $2.31 per GPU-h (decision-log Modal rate) to $2.38 (round-1 all-in: $80.71 / 33.93). These are **for context only**: round 2 ran on Sherlock, with no bill.
- **Not included:**
  - one-time downloads and preprocessing;
  - EdgeBank;
  - Slurm queue time;
  - partial epochs lost to preemption (small with resume);
  - debugging and reruns (43% of round-1 GPU time was discarded).

## 4. Projection (ESTIMATE; 5 seeds × 5 runs; L40S)

| dataset | id rows N | train events | K | GPU-h, linear | GPU-h, node-aware | **GPU-h range** | cap-50 ceiling | GPU-h per seed-block | **$ at $2.31–2.38** | days on 4 GPUs | days on 10 GPUs | longest single run, h (low–high) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GoogleLocal (check; measured 47.01) | 473,581 | 1,802,833 | 100 | 47 | 47 | 47 | 58 | 9.4 | 108–112 | 0.5 | 0.2 | 2.3 |
| **tgbl-review-v2** | 352,637 | ~3.41M | 100 | 92 | 81 | **80–92** | 112 | 16.1–18.4 | **186–219** | 0.9–1.0 | 0.4 | 3.9–4.3 |
| tgbl-coin | 638,486 | ~15.97M | 20 | 416 | 484 | 414–486 | 601 | 83–97 | 956–1,158 | 4.6–5.4 | 1.9–2.2 | 19.9–22.6 |
| tgbl-comment | 994,790 | ~31.02M | 20 | 808 | 1,226 | 804–1,233 | 1,535 | 161–247 | 1,857–2,933 | 8.9–13.8 | 3.7–6.6 | 38.7–57.2 |
| tgbl-flight | 18,143 | ~47.02M | 20 | 1,225 | 671 | 667–1,231 | 1,513 | 134–246 | 1,541–2,930 | 7.1–13.6 | 3.1–5.7 | 38.8–59.3 |
| ML-20M | 110,432 | 14.16–14.24M | 100 | 369 | 235 | 233–371 | 456 | 47–74 | 538–882 | 2.5–4.1 | 1.1–1.7 | 12.9–18.0 |
| Taobao | 1,623,634 | 12.60–14.04M | 100 | 374 | 791 | 338–795 | 996 | 68–159 | 780–1,893 | 3.8–8.7 | 1.6–4.1 | 15.7–38.4 |
| Yelp | 1,743,770 | 17.08–17.70M | 100 | 462 | 1,044 | 445–1,049 | 1,317 | 89–210 | 1,028–2,496 | 4.9–11.4 | 2.1–5.5 | 21.3–50.7 |
| Flickr | 233,837 | 5.64–6.00M | 100 | 158 | 121 | 114–159 | 195 | 23–32 | 263–378 | 1.3–1.8 | 0.5–0.7 | 5.8–7.6 |
| YouTube | 402,423 | 2,730,407 | 100 | 72 | 67 | 67–72 | 89 | 13.3–14.5 | 154–172 | 0.7–0.8 | 0.3 | 3.2–3.4 |
| Patent | 2,241,785 | 10.97–11.38M | 100 | 297 | 818 | 286–822 | 1,036 | 57–165 | 661–1,957 | 3.2–9.0 | 1.3–4.2 | 13.7–40.3 |
| WikiLink | 1,361,973 | 26.17–28.02M | 100 | 738 | 1,382 | 691–1,389 | 1,736 | 138–278 | 1,595–3,305 | 7.7–15.5 | 3.2–7.3 | 32.7–66.1 |
| **all 11 unrun** | | | | | | **4,138–7,699** | 9,585 | | **9,560–18,324** | 43–80 (GPU-h ÷ 4 ÷ 24) | 17–32 (GPU-h ÷ 10 ÷ 24) | |

- **Ratios against GoogleLocal's block (47.01 GPU-h, DERIVED):**
  - review 1.7–2.0×; YouTube 1.4–1.5×; Flickr 2.4–3.4×; ML-20M 5.0–7.9×; Patent 6.1–17.5×; Taobao 7.2–16.9×; coin 8.8–10.3×; Yelp 9.5–22.3×; flight 14–26×; comment 17–26×; WikiLink 15–30×.
- **Evaluation is a small share:** final val + test for all 15 fine-tunes is 3.1 GPU-h for review and 13.1 for WikiLink, the largest.
- **High-case hours per run** (pretrain_jepa / pretrain_cpc / A / B / D):
  - review 4.1 / 4.3 / 4.1 / 3.6 / 2.4
  - YouTube 3.3 / 3.4 / 3.2 / 2.8 / 1.8
  - WikiLink 57.9 / 58.8 / 66.1 / 57.8 / 37.2
  - the rest are in `report_out.md`.
- **Critical path** (the longer of pretrain_jepa + B and pretrain_cpc + D), i.e. the minimum wall-clock even with unlimited GPUs:
  - review 6.7–7.7 h; YouTube 5.6–6.1 h;
  - coin 1.4–1.7 days; Taobao 1.2–2.8; Yelp 1.6–3.6; Patent 1.0–2.8;
  - comment 2.8–4.3; flight 2.4–4.3; WikiLink 2.4–4.8.

## 5. Memory and code changes (ESTIMATE; flags)

Model: GoogleLocal's measured peaks plus increments computed from array sizes.

- **GPU** = measured peak (3,997 pretraining / 7,329 fine-tune MiB) plus the following increments:
  - the id table, at 4 copies in fine-tuning (param, grad, Adam m, Adam v) and 5 in pretraining (plus the EMA target);
  - the GPU history index at 66 B per event: 2 CSR slots, each 4 × int64 + int8 (`tgjepa/data/history.py`);
  - training tensors at 24 B per training event;
  - fp32 edge features.
- **RAM** = 1,492 MiB base (median clean RSS of uci pretraining) + 259 B per event (fitted on GoogleLocal clean runs), plus:
  - edge features, for TGB only, at 4–12 B per value: py-tgb builds them as float64 numpy and PyG keeps a float32 copy;
  - evaluation negatives, in fine-tunes only:
    - TGB: 35–50 B per negative plus 0.2–0.6 KB per event. py-tgb keeps a pickled dict keyed by `(src, dst, t)` and `query_batch` builds a Python list of `int`s per event (`tgb/linkproppred/negative_sampler.py:138-146`). The 35 B per negative is fitted on wiki and uci (fine-tune RSS minus pretraining RSS);
    - TGB-Seq: 17–33 B per negative, for int64 copies and a mask;
  - for resumed runs, about 4× the table.
- **Request limits** (`scripts/slurm/run_plan.sbatch:48-49`): `--mem=32G`, `-t 1-00:00:00`. A job that hits the time limit is not requeued and must be resubmitted; resumable runs continue (lines 29–31).

| dataset | id table, GB fp32 | GPU peak GiB, pretrain / fine-tune (L40S = 45 GiB) | RAM GiB, pretrain | RAM GiB, fine-tune (high case includes resume) | against the 32 GiB request |
|---|---|---|---|---|---|
| GoogleLocal (check) | 0.33 | 3.9 / 7.2 | 1.9 | 2.1–3.5 | fits (measured 1.9 / 3.2) |
| tgbl-review-v2 | 0.24 | 3.8 / 7.1 | 2.6–2.7 | 7.7–11.2 | fits |
| tgbl-coin | 0.44 | 6.1 / 9.3 | 7.0–7.2 | 12.8–19.0 | fits |
| tgbl-comment | 0.68 | 9.3 / 12.2 | 12.6–13.6 | 23.8–36.0 | **may exceed** |
| tgbl-flight | 0.01 | 11.5 / 15.0 | 21.6–29.6 | 38.5–59.7 | **exceeds** |
| ML-20M | 0.08 | 3.8 / 7.3 | 4.9 | 5.4–6.0 | fits |
| Taobao | 1.12 | 8.9 / 11.4 | 6.0 | 13.6–24.9 | fits, little headroom |
| Yelp | 1.20 | 9.4 / 11.9 | 6.2 | 9.5–17.0 | fits |
| Flickr | 0.16 | 3.6 / 7.0 | 3.2 | 5.1–7.5 | fits |
| YouTube | 0.28 | 3.8 / 7.1 | 2.2 | 3.1–5.0 | fits |
| Patent | 1.54 | 10.4 / 12.6 | 4.5 | 6.7–14.5 | fits |
| WikiLink | 0.94 | 9.3 / 12.0 | 9.7 | 19.4–32.1 | **may exceed** |

**GPU memory fits on an L40S for every dataset.** The problems are run length, RAM and code:

- **tgbl-review-v2: no code change.**
  - The loader maps `tgbl-review-v2` to py-tgb `tgbl-review` (`tgjepa/data/datasets.py`, `TGB_NAME`). It needs only a config file.
  - It carries a 1-dim edge feature (py-tgb 2.3.0 sets it to the edge weight; `tgb/linkproppred/dataset.py:375-376`). Whether to use it is a decision, as it was for uci.
  - Every run is under 5 h.
- **tgbl-coin / comment / flight:**
  - They need config files; their edge features are 1, 3 and 16 dims (py-tgb 2.3.0 code).
  - The longest coin run is 20–23 h, just under the 24 h limit. Comment and flight runs last 39–59 h, so their jobs must be resubmitted past the limit, with up to one partial epoch lost each time (pretraining epochs last 0.7–2.0 h on these datasets).
  - flight, and possibly comment, needs a leaner way to load negatives (code change) or a larger memory request.
  - TGB itself reports that most models ran out of memory on the medium and large datasets (VERIFIED in the research notes).
- **The 7 other TGB-Seq datasets:**
  - `tgjepa/data/tgbseq.py` registers only GoogleLocal (`TGBSEQ` dict: revision and sha256). Each dataset needs an entry.
  - Each also needs a check that our val-negative recipe reproduces its published test negatives. This is verified only for GoogleLocal; Flickr, YouTube, Patent and WikiLink are non-bipartite.
  - Patent's history-only citations need handling.
  - Taobao, Yelp, Patent and WikiLink have runs over 24 h in the high case.

## 6. Caveats

- The rate fits use two points (wiki and GoogleLocal on L40S). The split of the GoogleLocal step time into a node term is inferred from the code and the bandwidth arithmetic, not from profiling. The linear and node-aware models disagree by up to 2.8× (Patent), and the range spans both.
- Epoch counts on other datasets are unknown. The cap-50 column is the ceiling, at +22–25% over the high case.
- Results are for L40S at Sherlock speed. On Modal L40S, pretraining ran 8–14% slower per epoch (round 1, older code).
- The RAM model is rough, with one fitted point per term. The flags mean "likely" and "possible", not measured failures.
- Timestamps are coarse in several datasets: review is daily (about 710 edges per timestamp, VERIFIED), YouTube has 203 distinct timestamps and Flickr 134 (TGB-Seq Table 5). This does not change cost, but the strictly-earlier history rule would hide many same-timestamp events there. Running the same design there might measure something different.
- **External data accessed today (2026-12-03), no project details sent:**
  - HF API file listings and 256-byte npy headers for the 8 TGB-Seq test-negative files;
  - one public CSV (YouTube.csv, 85.6 MB), saved under `scope/cost/dl_hf/` and counted with awk.

## 7. Compared with what was spent

- **Round 1** (Modal L40S): 33.93 GPU-h for $80.71 ($2.38 per GPU-h all-in). The rough estimate beforehand had been about $25. 43% of the GPU time was discarded.
- **Round 2** (Sherlock): 60.62 GPU-h, of which GoogleLocal took 47.01, uci (A40) 7.36 and wiki (H100) 6.24. No bill.
- **Lean-design review** (80–92 GPU-h) would on its own be 1.3–1.5× round 2 and 2.4–2.7× round 1.
- **All 11 unrun datasets** would be 44–81× both rounds together.
- **Against the decision log's full Phase-2 estimates:** about 1,250 GPU-h for GoogleLocal and about 1,300 for review, with review assumed about 2× GoogleLocal.
  - The lean design cost 47 GPU-h on GoogleLocal, about 27× less than the full plan's GoogleLocal estimate. The difference is the plan, not the dataset.
  - The 2× ratio for review holds (1.7–2.0×).
