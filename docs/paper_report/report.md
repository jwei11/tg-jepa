# TG-JEPA: final experiment report (for the CS224W final paper)

- **Project:** TG-JEPA: Self-Supervised Future Prediction on Temporal Graphs (Stanford CS224W class project)
- **Team:** Jackie Wei, Maleeka Raddygala, Peem Puangmaha
- **Date:** December 3, 2026
- **Covers:** every GPU run of the project. Round 1 ran on Modal in November 2026. Round 2 (the "lean plan") ran on the Stanford Sherlock cluster in December 2026.
- **Status:** all experiments are finished. Every final number comes from round 2, at frozen code commit `c669e8a`.

## How to use this report

1. Read the **TL;DR** and **Section 6.1** (the verdict) first. **Section 10** says what the paper can and cannot claim, with sentences you can reuse, a draft abstract and a future-work list.
2. **Section 11** maps a suggested paper outline to the tables and figures here. Figures are in `figures/` next to this file: PNG to view, PDF for LaTeX. LaTeX versions of the three main tables are in `tables.tex`, and the BibTeX is in `references.bib`.
3. Every table ends with a **Source** line. The tags ([M], [ST …], [V], …) are defined in **Section 12.0**. Paths are relative to the repo root `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/` unless they start with `/`. Section 12.3 lists every location.
4. Unfamiliar term? **Appendix A** is a glossary.

**Conventions**

- **Names.** wiki = tgbl-wiki-v2 and uci = tgbl-uci (both from TGB, the Temporal Graph Benchmark); GoogleLocal is from TGB-Seq. Groups of test events: **overall** (all events), **repeated pairs**, **new pairs**, **low-history sources** (Section 2.4).
- **Setups.** A = scratch, A_long = compute-matched scratch, B = JEPA + fine-tune, C = JEPA frozen, D = CPC + fine-tune (Section 3.1).
- **MRR** is on a 0–1 scale everywhere except where a published table gives percent (marked "%").
- Numbers have 3 decimals in the text and 4 in tables. A value smaller than 0.001 keeps one significant digit (for example +0.0004). Exceptions, so the arithmetic can be checked: p-values, per-seed lists and the worked example in Section 4.5 keep 4 decimals. Text values are rounded from unrounded results, so a table value can differ in the last digit from the text (for example uci low-history B − A is −0.007548 unrounded: −0.0075 in tables, −0.008 in the text). One deliberate exception: GoogleLocal low-history B − A (−0.002451 unrounded) is written −0.0025 in the text as well, so it matches the tables.
- "0.4432 ± 0.0096" means the mean over 5 seeds ± the 95% t half-width (t = 2.776, 4 degrees of freedom).
- "X − Y" is a paired difference in test MRR (same seed, same events). Positive means X is better.
- In comparison tables, **bold** means both 95% intervals (per-seed t and block bootstrap) exclude 0. "t[lo, hi]" is the per-seed t-interval; "boot[lo, hi]" is the block-bootstrap interval. The t-interval is always given first.
- Test is the main split. Validation (val) is used only for early stopping and diagnostics.
- Round-1 numbers appear only in Sections 2.3, 5 and 7 and in Appendix F, always labelled "round 1". They never appear in the results (Section 6).
- **Times** are UTC unless marked PST (PST = UTC − 8). Git commit times are PST.

**Contents**

[TL;DR](#tldr) · [1. Question](#1-question-and-hypothesis) · [2. Data](#2-data) ([2.5 Why these datasets](#25-why-these-three-datasets-and-why-we-did-not-run-the-others)) · [3. Method](#3-method) · [4. Evaluation and statistics](#4-evaluation-and-statistics) · [5. All GPU runs](#5-all-gpu-runs) · [6. Results](#6-results-final-round-2) · [7. Since the milestone](#7-what-changed-since-the-milestone) · [8. Discussion](#8-discussion) · [9. Limitations](#9-limitations-and-threats-to-validity) · [10. Conclusion](#10-conclusion) · [11. Paper outline](#11-suggested-paper-outline) · [12. Reproducibility](#12-reproducibility) · [13. References](#13-references) · Appendices: [A glossary](#appendix-a-glossary), [B hyperparameters](#appendix-b-full-hyperparameters), [C per-seed](#appendix-c-per-seed-numbers-round-2-test), [D validation](#appendix-d-validation-results-round-2), [E run details](#appendix-e-round-2-run-details), [F round 1](#appendix-f-round-1-results-superseded-reference-only), [G BibTeX](#appendix-g-bibtex), [H wording corrections and open checks](#appendix-h-wording-corrections-and-open-checks)

---

## TL;DR

*Setups:* A = our model trained from scratch; B = the same model after JEPA pretraining, then fine-tuned; D = the same as B but pretrained with a contrastive loss (CPC/InfoNCE); A_long = A trained for as many total epochs as B (pretraining + fine-tuning), the compute-matched baseline. "B − A" is the difference in test MRR (0–1, higher is better). "Both intervals" = a 95% interval over the 5 seeds and a 95% interval over resampled test events (Section 4.3).

- **Verdict: the research hypothesis is not supported.** We fixed the hypotheses and decision rules before the final runs (pre-registered, Section 1.4). None of the 6 main tests (3 datasets × {new pairs, low-history sources}) passed ([V]).
- **New pairs: JEPA pretraining did not help, and on GoogleLocal it hurt.** On GoogleLocal, where every test event is a new pair, B − A = −0.021; both intervals are below 0 and B − A is negative on all 5 seeds. This meets the pre-registered "worse" rule, which does not use the multiple-testing correction (Holm-adjusted p = 0.12; Section 4.4). Wiki new pairs: inconclusive (−0.011); uci new pairs: no effect (+0.0004).
- **Datasets.** H-new is decided on GoogleLocal, the smallest TGB-Seq dataset, on which every test pair is new; it was chosen before its outcome was known. tgbl-review-v2 and the larger TGB-Seq datasets were left out for cost and scope before the final runs (Section 2.5).
- **Most of the wiki gain is extra training, not pretraining.** On wiki, B − A = +0.050 overall. Training the scratch model for as many epochs as B saw (A_long) already gives +0.037 of that (about 74%). The compute-matched gain B − A_long is +0.013.
- **Low-history sources: an improvement is not shown.** The label is "inconclusive" on all three datasets. Wiki comes closest: B − A = +0.023 and B − A_long = +0.012, both with both intervals above 0. But after correcting for testing 6 hypotheses at once (Holm), its p-value is 0.093, above 0.05. uci leans negative (−0.008) and GoogleLocal is near zero (−0.0025).
- **No evidence that JEPA beats a contrastive control where it matters.** CPC/InfoNCE pretraining with the same inputs, targets and predictor beats both scratch and JEPA on GoogleLocal (D − A = +0.016 on new pairs, +0.034 on low-history; secondary comparisons, no multiplicity correction). On wiki, D − A is of similar size to B − A (+0.039 vs +0.050), and the B − D intervals are too wide to rank them. The only comparison where JEPA beats CPC with both intervals is uci new pairs (B − D = +0.006; a secondary, uncorrected comparison), and there neither pretraining beats scratch.
- **Simple pair counts matter far more than pretraining.** Adding three pair co-occurrence counts to the scorer ("pair features": how often v appears in u's recent history, how often u appears in v's, and how many partners they share; the last is always 0 on these bipartite datasets, so in practice two counts) raises wiki test MRR from 0.443 to 0.802, similar to published DyGFormer (0.798), although the history protocols differ (Section 6.10). With these counts, fine-tuned pretraining adds nothing overall.
- **Compute.** Round 1 (Modal, L40S) used 33.93 GPU-hours and cost $80.71; 43% of that GPU time was discarded (an invalid uci sweep and a cancelled GoogleLocal run). Round 2 (Sherlock) used 60.62 GPU-hours with no failed run attempts.

---

## 1. Question and hypothesis

### 1.1 The task

- A **temporal graph** is a stream of timestamped interactions (events) (u, v, t): source u interacts with destination v at time t.
- **Future link prediction:** given u and t, rank the true destination v above a fixed set of wrong candidates (the benchmark's **official negatives**).
- **Metric: MRR** (mean reciprocal rank). For each test event, rank = 1 + the number of negatives scored above the true v. The reciprocal rank is 1/rank. MRR is its mean over events. Higher is better; 1.0 is perfect.

### 1.2 Why new pairs matter

- A **repeated pair** is a (u, v) pair that already interacted before t. A **new pair** never did.
- Memorising past pairs is a strong strategy on most benchmarks. On tgbl-wiki-v2, 89% of test events are repeated pairs (Section 2).
- EdgeBank, a baseline that only remembers past pairs, scores 0.644 test MRR on wiki overall but 0.002 on wiki's new pairs ([M], `runs/tgbl-wiki-v2/edgebank_tw/seed0/metrics.json`).
- TGB-Seq (Yi et al., ICLR 2025) built datasets with few or no repeated pairs (GoogleLocal has none). There most temporal GNNs score much lower (for example DyGFormer 0.184 MRR on GoogleLocal; Section 6.10).
- So the hard and interesting part of the problem is **new pairs** and **low-history sources** (source nodes with little past activity to memorise).

### 1.3 The idea

TG-JEPA pretrains the history encoder without labels. From a node's past events it predicts the **embedding** of the node's future partners. The hope was that this teaches the encoder which kinds of nodes u will meet next. That knowledge could transfer to partners u has never met (new pairs) and to nodes with few events (low-history).

### 1.4 The hypotheses (pre-registered)

"Pre-registered" here means: the analysis plan was written in `HANDOFF.md` section 4 and committed to the local git repo on 2026-12-02 between 04:33 and 05:07 PST (commits `373477f`, `18658eb`, `5504294`). That is before the first round-2 run, which started on 2026-12-02 at 20:06 PST ([AT2]). It is not a public registry (the repo has no remote, so there is no public timestamp), and it came after round 1 had shown the wiki and uci patterns (Section 9, item 12). Deviations from the plan are listed in Section 4.6. For each dataset (wiki, uci, GoogleLocal), with B = JEPA pretraining + fine-tuning and A = the same model trained from scratch:

| name | statement |
|---|---|
| **H-new** | B − A > 0 in test MRR on **new pairs** |
| **H-low** | B − A > 0 in test MRR on **low-history sources** (the source has fewer than 5 earlier events) |
| **Guard** | no loss above 0.01 on **repeated pairs**: the lower ends of both 95% intervals of B − A (Section 4.3) are above −0.01 |

- The 6 tests {wiki, uci, GoogleLocal} × {new pairs, low-history sources} are the **primary tests**; they are corrected together for multiple testing (Holm, Section 4.3).
- **H-new is decided by GoogleLocal's result alone**, because GoogleLocal is the only dataset where every test event is a new pair. Wiki and uci are reported beside it as weak evidence.
- The milestone stated the same hypothesis: "the gain Δ = MRR(B) − MRR(A) is positive on those two groups, with no loss larger than 0.01 on repeated pairs" ([MS]).

Source: [H] section 1 and section 4; `git -C <repo> log -- HANDOFF.md`.

---

## 2. Data

### 2.1 The three datasets

| | tgbl-wiki-v2 | tgbl-uci | GoogleLocal |
|---|---|---|---|
| What it is | users editing Wikipedia pages (user → page) | messages in the UC Irvine online community (sender → receiver) | users reviewing places on Google Maps (user → place) |
| Benchmark / loader | TGB (Temporal Graph Benchmark), via py-tgb 2.3.0 (TGB's Python package) | TGB (supplementary dataset), via py-tgb 2.3.0 | TGB-Seq, from HuggingFace `TGB-Seq/GoogleLocal` at a pinned revision, sha256-checked |
| Node ids | 9,227 (8,227 users + 1,000 pages) | 3,799 id slots (destinations are ids 1,901–3,798; 1,350 ids occur as sender and 1,862 as receiver) | 473,581 ids (206,244 users + 267,336 places + 1 unused) |
| Events | 157,474 | 59,835 | 1,913,967 |
| Time span | 31.0 days | 193.7 days | about 23.2 years (1990-12-31 to 2014-03-28) |
| Train / val / test events | 110,232 / 23,621 / 23,621 (70 / 15 / 15%) | 41,884 / 8,975 / 8,976 (70 / 15 / 15%) | 1,802,833 / 67,588 / 43,546 (94.2 / 3.5 / 2.3%) |
| How the split is made | time quantiles 0.70 and 0.85 (py-tgb) | same as wiki | TGB-Seq's official split column |
| Edge features given to the encoder | 172-dim per event | none (the only feature is the event index; dropped, see 2.3) | none |
| Node features | none | none | none |
| Official negatives per val/test event | 999 (every other page; 998 for 2 events) | 1,000 | 100 (sampled with replacement) |
| Test events: repeated / new / low-history | 21,077 / 2,544 / 2,493 | 6,399 / 2,577 / 430 | 0 / 43,546 / 4,933 |
| **New pairs in test** | **10.77%** | **28.71%** | **100%** |
| Training steps per epoch (batch 200) | 552 | 210 | 9,015 |

Source: run logs (for example `logs/prepare/tgbl-wiki-v2/slurm-54505113-0-r0.log`: "9227 nodes, 157474 events (train 110232 / val 23621 / test 23621), edge_dim=172"); `n_*` fields in [M]; `steps_per_epoch` in `runs/<ds>/pretrain_jepa/seed0/metrics.json`; id ranges, time spans and split boundaries recomputed from the raw CSVs in `data/` (`notes/method.md` section 1, next to this file); loaders `tgjepa/data/datasets.py`, `tgjepa/data/tgbseq.py`; negatives from the files in `data/tgbl_*/` and `data/GoogleLocal/GoogleLocal_test_ns.npy`.

### 2.2 Things to know about the data

- **Bipartite ids.** On all three datasets, sources and destinations have disjoint id ranges. For wiki and uci, py-tgb shifts destination ids by max(source) + 1. On uci this means one person has one id as sender and another as receiver, so a reply v → u is a different pair from u → v. GoogleLocal's published ids are already disjoint (places 1–267,336, users 267,337–473,580, id 0 unused; `data/GoogleLocal/GoogleLocal.csv`, `tgjepa/data/tgbseq.py:8-9`).
- **No leakage across splits.** Validation starts strictly after the last training timestamp on all three datasets; pretraining checks this before it starts (`tgjepa/train/pretrain.py:35-42`). (Boundary timestamps are in `notes/method.md` section 1.1.)
- **GoogleLocal split.** We use TGB-Seq's official split. How TGB-Seq chose its boundaries is not documented in our files (unverified).
- **GoogleLocal has only new pairs.** Every (user, place) pair occurs exactly once (1,913,967 distinct pairs for 1,913,967 events). So every val and test event is a new pair and there are no repeated pairs.
- **GoogleLocal has no cold-start sources.** Its low-history test sources have 3 or 4 earlier events (2,387 with 3, 2,546 with 4). `HANDOFF.md` says "2–4"; the recount gives 3–4. Wiki test has 900 sources with zero earlier events and uci test has 99.
- **Wiki edge features.** The 172 numbers per event are the dataset's `msg` features. We did not check what they mean (the literature calls them LIWC text features; unverified by us).
- **GoogleLocal validation negatives** are not published. We regenerate them with TGB-Seq's own recipe. The loader refuses to run unless the same recipe reproduces the published test negatives exactly (`tgjepa/data/tgbseq.py:11-17, 71-92, 128-134`).
- **tgbl-uci is a supplementary TGB dataset.** py-tgb added it in release 2.1.0 "for research purposes"; it is not one of the TGB paper's datasets. It is the classic UCI messages data also used by DyGLib and DGB ([DS] section 1.5).

### 2.3 The uci edge-feature problem

- py-tgb gives tgbl-uci a 1-dimensional edge feature `msg`. It is the event index 1 … 59,835, not a real feature.
- Round 1 first fed it in raw. The encoder's embeddings were nearly collapsed from the start: their effective rank (RankMe, defined in Section 6.8; maximum 172) was 3.29–3.48, and their mean pairwise cosine similarity was 0.913–0.922 (round 1; Section 5.3).
- Fix: commit `4208591` (2026-11-12) adds the config key `use_edge_feat` and sets it to false for uci (`configs/uci.yaml`). Every reported uci run has no edge features (`edge_dim: 0` in every uci `metrics.json`).
- After the fix, the initial context RankMe on uci is 90.2–96.3 ([M] `pretrain_*` `init_probe`).

### 2.4 Evaluation groups

For a val/test event (u, v, t), with u the source (`tgjepa/data/groups.py`):

- **repeated**: the pair {u, v} has an event strictly before t, anywhere in the stream (train, val or test).
- **new**: not repeated. Repeated and new split the events into two parts.
- **low-history**: u has fewer than 5 events strictly before t (`groups.low_history_threshold: 5`). This group overlaps both repeated and new.

| split | events | repeated | new | low-history | low-history ∩ new | low-history ∩ repeated | sources with 0 earlier events |
|---|---|---|---|---|---|---|---|
| wiki val | 23,621 | 21,453 (90.82%) | 2,168 (9.18%) | 2,350 (9.95%) | 1,157 | 1,193 | 804 |
| wiki test | 23,621 | 21,077 (89.23%) | 2,544 (10.77%) | 2,493 (10.55%) | 1,332 | 1,161 | 900 |
| uci val | 8,975 | 5,630 (62.73%) | 3,345 (37.27%) | 742 (8.27%) | 528 | 214 | 178 |
| uci test | 8,976 | 6,399 (71.29%) | 2,577 (28.71%) | 430 (4.79%) | 282 | 148 | 99 |
| GoogleLocal val | 67,588 | 0 | 67,588 (100%) | 8,460 (12.52%) | 8,460 | 0 | 0 |
| GoogleLocal test | 43,546 | 0 | 43,546 (100%) | 4,933 (11.33%) | 4,933 | 0 | 0 |

- Median number of earlier source events (val / test): wiki 82 / 89, uci 62 / 105, GoogleLocal 18 / 18.
- The labels are computed once on the full event list and saved per run in `groups_{val,test}.npz`. A recount from the raw CSVs gives exactly the same labels.

Source: `runs/<ds>/A_scratch/seed0/groups_{val,test}.npz`; `n_*` fields in [M]; recount from `data/` (`notes/method.md` section 1.5; script `notes/scripts/method/recompute_groups.py`).

### 2.5 Why these three datasets, and why we did not run the others

**Short answer.**

- **GoogleLocal decides H-new, and it was chosen before its outcome was known.** All 43,546 of its test events are new pairs, because every (user, place) pair occurs once. It is the smallest dataset of TGB-Seq, a benchmark curated to minimise repeated edges because existing datasets "often feature excessive repeated edges" (TGB-Seq abstract), and it has official test negatives and published baselines. The three datasets and the decision rule were committed before round 2 (Section 1.4), when no GoogleLocal fine-tune had ever run (Section 5.2).
- **It does the job tgbl-review-v2 was wanted for.** The round-1 handoff put review first among the proposal's commitments because "almost all Review test edges are new pairs". GoogleLocal is 100% new pairs against about 99%, with 2.55× fewer edges. The milestone had already named the next step as "GoogleLocal or tgbl-review".
- **At the time, the others were left out for cost and scope.** tgbl-review-v2 was dropped while round 1 was planned (2026-11-11), when the team was paying for Modal GPUs out of pocket. It stayed out, with the other TGB-Seq datasets, when the team rejected the full round-2 plan (2026-12-02) as costly and mostly unable to change the answer (timeline below; [DL]).
- **More datasets could extend or qualify the result, not reverse it (hindsight).** JEPA lowered GoogleLocal new-pair MRR on all 5 seeds. No dataset shows a new-pair gain (wiki −0.011, uci +0.0004), and H-low is supported on none of the three, so "not supported" does not rest on GoogleLocal alone.
- **The lean plan spent its compute on controls (design; the findings and the cost projection are hindsight).** Round 2's 60.62 GPU-hours bought A_long, the CPC control and 5 seeds of every GoogleLocal setup, and these changed what the results mean (Sections 6.3, 6.4). By a projection made afterwards (2026-12-03), review alone would have needed 80–92 GPU-hours, more than all of round 2; YouTube 1.4–1.5× GoogleLocal's compute; the other six TGB-Seq datasets 2.4–30×.
- **Wiki and uci** are cheap (13.6 GPU-hours together in round 2) and carry what GoogleLocal lacks: sources with no history, and repeated pairs for the guard.
- **What it limits:** H-new is tested in one domain (place reviews). See "What it does limit" below.

**Why this does not weaken the conclusion**

Each point says whether it is a **design** argument (true before any result) or **hindsight** (it uses the results).

1. **The datasets were not chosen after seeing results (design).** tgbl-review-v2 was dropped while round 1 was being planned, before any of our runs: the session note that records the decision was last saved at 18:33 PST on 2026-11-11, and round 1's first run started at 18:50 PST ([DL]; [AT1]). The three datasets, and the rule that H-new is decided on GoogleLocal, were committed in `HANDOFF.md` before the first round-2 run (Section 1.4). When GoogleLocal was named the decisive test, no GoogleLocal fine-tune had ever run (round 1 ran only pretraining there, Section 5.2), so its outcome was unknown. (As Section 9 item 12 says, the plan did come after round 1 had shown the wiki and uci patterns.)
2. **The decisive test is large and its answer is clear (hindsight).** 43,546 test events, all new pairs: B − A = −0.021, negative on all 5 seeds and (exploratory) in all 10 time bins (Sections 6.1, 6.9). Test-set size is not the limitation: the bootstrap interval [−0.0235, −0.0189] is 0.005 wide. The remaining uncertainty is between training seeds (t 95% [−0.038, −0.005]; Holm-adjusted p 0.12, Section 4.4); more seeds, not more datasets, would narrow it. And "not supported" does not need the Holm step: "supported" needs B − A > 0, and B − A is below 0 on every seed.
3. **The verdict does not rest on GoogleLocal alone (hindsight).** No dataset shows a new-pair gain over scratch (wiki −0.011, inconclusive; uci +0.0004, no effect), and H-low is supported on none of the three ([V]). Without GoogleLocal, the plan labels H-new "not tested" ([H] section 4), and the verdict would still be "not supported" (wiki low-history would still fail Holm, adjusted p 0.093). What GoogleLocal adds is the stronger finding: on the one dataset where every test pair is new, JEPA made things worse. (Against the compute-matched A_long, wiki new pairs lean positive: +0.008, bootstrap interval above 0, t-interval including 0; Section 8.1.)
4. **A second all-new dataset could extend or qualify the result, not reverse it (hindsight).** A loss or no effect on tgbl-review-v2 or YouTube would extend the negative result to a second domain. A gain there would make the new-pair result dataset-dependent and limit our negative conclusion to GoogleLocal; it would not erase a loss seen on all 5 seeds there. The pre-registered rule says the same: H-new takes GoogleLocal's label, and "a disagreement is explained, not used to override GoogleLocal" ([H] section 4). Caveat: the rule names GoogleLocal alone because it was the only all-new dataset in the plan. That shows the label was not decided by leaving datasets out; it does not show that they could not matter.
5. **The compute bought the controls that change what the results mean (design; their findings are hindsight).** Round 2's 60.62 GPU-hours went into A_long (compute matching), which showed that about 74% of the wiki gain is extra training (Section 6.3); the CPC control D on all three datasets, which on GoogleLocal beat both JEPA and scratch (Section 6.4); and 5 seeds of every GoogleLocal setup, analysed with the event-level block bootstrap and Holm correction (on CPU; Section 4.3). These answer the first questions a reviewer asks: is it just longer training, is it JEPA or any pretraining, is it seed noise or test-set noise? One review block (80–92 GPU-hours, projected) would have cost more than all of round 2. The GoogleLocal CPC control (pretrain_cpc + D: 16.98 GPU-hours) cost about a fifth of that.
6. **JEPA lost to its own control on the decisive dataset (hindsight).** CPC, with the same inputs, targets and predictor, beat JEPA on GoogleLocal new pairs on all 5 seeds (B − D = −0.037, both intervals below 0; Section 6.4). So on the decisive dataset JEPA lost both to scratch and to its own contrastive control, and the case for spending more compute on JEPA specifically was weak. Whether CPC would also win elsewhere is untested (on uci new pairs JEPA is slightly ahead, +0.006; on wiki the two cannot be separated).
7. **The GoogleLocal baseline is credible (hindsight).** Our scratch model there (0.422) is level with or slightly above published JODIE (0.419) and above six other published temporal GNNs, though below TGN and SGNN-HN (Section 6.10; protocols and tuning differ). The negative result is not explained by a weak scratch baseline.

**What it does limit**

- **H-new rests on one dataset from one domain** (place reviews on Google Maps). The claim is "JEPA pretraining did not help new pairs on GoogleLocal, a benchmark dataset made only of new pairs, with our defaults", not "it never helps new pairs".
- **Generality across domains is untested** (product reviews, social graphs, citations, e-commerce). YouTube (67–72 GPU-hours, projected) and tgbl-review-v2 (80–92) are the cheapest next tests. Review would also test TGB's protocol: up to half of its negatives are the source's earlier partners, its timestamps are daily, and each edge carries a 1–5 rating.
- **Popularity is not ruled out on GoogleLocal.** No popularity baseline is published for it, so we cannot say how much of its MRR rewards popularity rather than per-source history.
- These points are also Section 9 item 4.

Source: [DL]; [AT1]; [V]; [H] sections 4, 5 and 8; [MS]; [DS] (dataset sizes and the TGB-Seq quote); [PROJ]; measured GPU-hours from Section 5.4; results from Sections 6.1, 6.3, 6.4, 6.9 and 6.10.

**How the decision was made**

| date | what happened | reason recorded at the time ([DL]) |
|---|---|---|
| 2026-11-11, round-1 planning (Modal); recorded by 18:33 PST | The round-1 handoff (`docs/experiment_handoff_prompt.md`, commit `c735685`, 16:36 PST) listed tgbl-review-v2 first among the items "the project proposal commits to" ("This matters most"). The team decided **not to run tgbl-review-v2 at all**. Scope: wiki (ablations only with approval) and uci; GoogleLocal only after its loader was shown. | Context recorded the same day (no separate reason for dropping review is recorded): the team paid for the Modal GPUs out of pocket and had already pushed back on an estimate of about $800 for the round. |
| 2026-11-12, 03:13 UTC (Nov 11, 19:13 PST) | GoogleLocal JEPA pretraining measured at 283 s per epoch on an L40S: about 2.4 h per 30-epoch pretraining run, with 30 GoogleLocal jobs planned. | – |
| 2026-11-12, about 06:25 UTC (Nov 11, 22:25 PST) | The team stopped GoogleLocal: "only finish off the uci runs. do not start GoogleLocal". 7 running pretrainings were killed, 3 had finished, no fine-tune ran (Section 5.3). | Cost control. (Later outcome, not known at the time: round 1 ended at $80.71 against a rough estimate of about $25 made before the round, whose scope is unconfirmed (Section 10.6); 43% of its GPU time was discarded, including the GoogleLocal runs killed here; Section 5.2.) |
| 2026-11-12, 07:54 UTC (Nov 11, 23:54 PST) | Milestone dated, after the two decisions above. Its next step 1: "Test on a dataset where most test edges are new pairs (GoogleLocal or tgbl-review); the GoogleLocal loader is ready." The exclusion of review was fixed later, in `HANDOFF.md` section 8. | – ([MS] line 96) |
| 2026-12-02 | A draft plan for round 2 (`docs/paper_experiments_prompt.md`: 10 seeds, learning-rate search, tgbl-review-v2, all TGB-Seq datasets, a mechanism study, ablations, 1% labels, EMA-encoder fine-tune) was costed from round-1 measurements at $2.31 per GPU-hour: about **$6,000–6,500** and about 12 days on 10 GPUs for its wiki, uci, GoogleLocal and tgbl-review-v2 parts (wiki + uci about 110 GPU-h, about $250; GoogleLocal about 1,250 GPU-h, about $2,900; tgbl-review-v2 about 1,300 GPU-h, about $3,100; together about 2,660 GPU-h, derived). Review was assumed to cost about 2× GoogleLocal per run (from dataset size), ±50%; its block had fewer runs, so the two block totals are close (Section 10.6). Each other TGB-Seq dataset came on top, at "likely $10k+". The team rejected the plan for a **lean plan** of about $300–350 (1–2 days). | "unnecessary ablations that won't give anything valuable in return". GoogleLocal is "the one dataset that actually tests the hypothesis" (all new pairs), while wiki is 89% repeated pairs. Round 1 had already shown no new-pair gain, CPC ≈ JEPA, and no gain with pair features, so larger sweeps would only tune a method without a JEPA-specific effect. |
| 2026-12-02, 04:33–05:07 PST | `HANDOFF.md` committed (`373477f`, `18658eb`, `5504294`) with the analysis plan (section 4) and section 8, "Not in scope (the user decided; do not run)": tgbl-review-v2, other TGB-Seq datasets, 10 seeds, learning-rate search, the `target_filter` mechanism study, ablations of history length, width, predictor and horizons, 1% labels, the EMA-encoder fine-tune, any Modal use. This fixed the datasets before the first round-2 run (2026-12-02, 20:06 PST). | Section 8 records only the outcome; the reasons are those of the row above. |
| 2026-12-02/03 | Round 2 ran on the Stanford Sherlock cluster: 60.62 GPU-hours, of which GoogleLocal 47.01 (Section 5.4). | – |

**Modal prices were not the only reason.** The same `HANDOFF.md` section 8 that excludes tgbl-review-v2 also excludes "any Modal use": round 2 was planned to run off Modal (it ran on the Stanford Sherlock cluster). So the exclusion was kept for a round that would not pay Modal prices, on the judgment that more datasets and sweeps would not change the answer ([DL]).

Source: [DL] (the team's decisions, reasons and quoted messages); [AT1] (first round-1 run); [MS]; [H] sections 4, 5 and 8; `git -C <repo> log -- HANDOFF.md docs/experiment_handoff_prompt.md docs/paper_experiments_prompt.md`; Sections 5.1–5.4.

**What the question needs from a dataset**

- Many new-pair test events, so that H-new can be decided with tight intervals.
- Low-history sources, for H-low; ideally some with no history at all.
- Official negatives and published results, so that our MRR means the same as in other papers.
- A size that allows 5 seeds of every setup within one round.

**Candidate datasets**

| dataset (benchmark) | edges (× GoogleLocal) | new pairs in test | what it would add for our question | GPU-hours | decision, and why ([DL] = reason recorded at the time; the rest are our notes of 2026-12-03) |
|---|---|---|---|---|---|
| tgbl-wiki-v2 (TGB) | 157,474 (0.08×) | 10.77% (ours; surprise 0.108) | H-low (2,493 low-history test events, 900 sources with no history); the repeated-pair guard; round-1 replication | 6.24 measured (whole wiki design: 70 runs on H100, plus 0.31 h of gate and EdgeBank runs on L40S nodes) | **run.** Standard TGB dataset with a leaderboard; cheap; carries H-low and the guard |
| tgbl-uci (TGB, supplementary) | 59,835 (0.03×) | 28.71% (ours) | a second domain (messages) for H-low and the guard; round-1 replication | 7.36 measured (whole uci design, 55 runs, A40) | **run.** Cheap; continuity with round 1 |
| **GoogleLocal (TGB-Seq)** | 1,913,967 (1×) | **100%** (ours; repeat ratio 0%) | **the decisive H-new test**: 43,546 test events, all new pairs; 4,933 low-history | 47.01 measured (A, B, D + both pretrainings × 5 seeds, L40S) | **run.** "the one dataset that actually tests the hypothesis" ([DL]); from a benchmark built to test unseen edges; smallest TGB-Seq dataset |
| tgbl-review-v2 (TGB) | 4,873,540 (2.55×) | about 99% (surprise 0.987; repeat ratio 0.19%) | a second H-new test in another domain (users reviewing products; only a rating on each edge): replication and generality | 80–92 projected (1.7–2.0×) | **not run.** Out of scope since 2026-11-11 ([DL]). GoogleLocal tests new pairs more strictly (100% against about 99%) with 2.55× fewer edges |
| YouTube (TGB-Seq) | 3,288,028 (1.72×) | repeat ratio 0% | a second H-new test in another domain (who-to-follow) | 67–72 projected (1.4–1.5×) | **not run.** Left out with the other TGB-Seq datasets on 2026-12-02 ([DL]); needs a new loader |
| Flickr (TGB-Seq) | 7,223,559 (3.77×) | repeat ratio 0% | H-new, who-to-follow | 114–159 projected (2.4–3.4×) | **not run.** Left out with the other TGB-Seq datasets ("likely $10k+" each under the full plan, [DL]); needs a new loader |
| Patent (TGB-Seq) | 12,749,824 (6.66×) | repeat ratio 0% | H-new, citations | 286–822 projected (6–17×) | **not run.** As Flickr |
| ML-20M (TGB-Seq) | 14,494,325 (7.57×) | repeat ratio 0% | H-new, movie ratings | 233–371 projected (5–8×) | **not run.** As Flickr |
| Taobao (TGB-Seq) | 18,853,792 (9.85×) | repeat ratio 16.58% | H-new, e-commerce | 338–795 projected (7–17×) | **not run.** As Flickr |
| Yelp (TGB-Seq) | 19,760,293 (10.3×) | repeat ratio 25.18% | H-new, business reviews (the same domain as GoogleLocal) | 445–1,049 projected (9–22×) | **not run.** As Flickr |
| WikiLink (TGB-Seq) | 34,163,774 (17.8×) | repeat ratio 0% | H-new, web links | 691–1,389 projected (15–30×) | **not run.** As Flickr; projected runs over our 24-hour Slurm limit (would need resubmission) |
| tgbl-coin (TGB) | 22,809,486 (11.9×) | surprise 0.120; repeat ratio 82.93% | mostly repeated pairs: a memorisation test, like wiki | 414–486 projected (9–10×) | **never proposed.** Our note: repeat-dominated (new pairs a minority, like wiki); large |
| tgbl-comment (TGB) | 44,314,507 (23.2×) | surprise 0.823; repeat ratio 19.81% | many new pairs, but very large | 804–1,233 projected (17–26×) | **never proposed.** Our note: size; projected runs over our 24-hour Slurm limit (would need resubmission) |
| tgbl-flight (TGB) | 67,169,570 (35.1×) | surprise 0.024; repeat ratio 96.48% | almost only repeated pairs | 667–1,231 projected (14–26×) | **never proposed.** Our note: repeat-dominated (new pairs a minority, like wiki); projected RAM above our 32 GB request |

- **New pairs in test.** For the three datasets we ran, this is our own count (Section 2.4). For the others it is the benchmark's own measure. TGB's **surprise index** is the share of test edges not seen in training (TGB paper §4). TGB-Seq's **repeat ratio** is the share of all edges whose (source, destination) pair occurred earlier (TGB-Seq §4). Neither equals our count exactly, but they point the same way: wiki's 1 − 0.108 = 0.892 matches our 89.23% repeated test events, and review's 0.19% repeat ratio means that about 98.7% or more of its test events are new pairs, even if every repeat fell in the 15% test period (derived: 1 − 0.0019 / 0.15).
- **GPU-hours.** Measured for the three datasets we ran (the whole round-2 design of that dataset, Section 5.4). For the others, **projected** for the **lean design**, the GoogleLocal round-2 design: pretrain_jepa, pretrain_cpc, A, B and D, 5 seeds, one L40S per run, early stopping as in Section 3.7. The range spans two rate models fitted on our own logs (per training event; per step plus a term for the size of the node-ID table). Applied to GoogleLocal, the models give 46.8–47.2 GPU-hours against 47.01 measured. That holds by construction (both models are anchored on GoogleLocal), so it checks the bookkeeping, not the extrapolation; the node term rests on two fitted points (Appendix H.2). In parentheses: the ratio to the GoogleLocal block. Debugging and reruns are not included (43% of round-1 GPU time was discarded, Section 5.2).
- **The projection is hindsight.** It was made on 2026-12-03, after every decision above, from round-2 measurements the team did not have when it decided. It checks the decisions; it was not one of their reasons.

Source: dataset statistics from the TGB paper (Huang et al. 2023, Table 1 and §4) and TGB-Seq (Yi et al. 2025, Tables 2 and 5); our counts from Sections 2.1 and 2.4; measured GPU-hours from Section 5.4 ([AT2]); projection [PROJ]; dataset facts and quotes [DS]; decisions [DL], [H] section 8.

**GoogleLocal: the decisive test of H-new**

- Every (user, place) pair occurs exactly once (Section 2.2), so all 43,546 test events are new pairs, and new-pair MRR is overall MRR. The closest TGB dataset, tgbl-review-v2 (about 99% new), is 2.55× larger, and the other all-new TGB-Seq datasets are 1.7–18× larger.
- It comes from TGB-Seq (ICLR 2025), a benchmark "carefully curated to minimize repeated edges" because existing datasets "often feature excessive repeated edges" (TGB-Seq abstract). It has official test negatives (100 per event, drawn at random from all places; Section 2.1) and published results for 8 temporal GNNs and a sequential recommender (Section 6.10).
- It is the smallest TGB-Seq dataset (1.91M edges; the next is YouTube with 3.29M). TGB-Seq itself runs every method at batch size 200 only on GoogleLocal. For every other dataset it raises the batch size to 400, because "a batch size of 200 is too small and would incur unacceptable training costs for most methods" (TGB-Seq §5). Our pipeline uses batch size 200.
- It also has 4,933 low-history test events (all with 3–4 earlier events; Section 2.2).
- The original data has optional text features for users and places (TGB-Seq Appendix B.1). TGB-Seq's main results and our runs do not use them.

**Wiki and uci: why they stay**

- **They carry what GoogleLocal cannot.** GoogleLocal has no sources without history and no repeated pairs. Wiki test has 900 sources with zero earlier events and uci 99 (Section 2.2), and both have repeated pairs for the guard. Wiki is also our only dataset with edge features.
- **They are cheap.** 6.24 and 7.36 GPU-hours for the whole round-2 design of each, including C, pair features, A_long and (wiki) the 10%-label runs (Section 5.4).
- **Wiki anchors the evaluation.** tgbl-wiki-v2 is a standard TGB dataset with a public leaderboard, and our EdgeBank reproduces that leaderboard exactly (Section 5.5).
- **They repeat round 1** at the frozen code, so the milestone's claims could be re-checked (Section 7).
- **Their H-new role is weak by design.** Wiki test is 89% repeated pairs and uci 71%. The plan says so: H-new is decided on GoogleLocal alone, and wiki and uci are reported beside it (Section 1.4).

**tgbl-review-v2: why not**

- **What it would add: replication in a second domain.** Review is the same kind of test as GoogleLocal: users reviewing items (Amazon electronics, 1997–2018), no node features and only a 1–5 rating on each edge (TGB Table 1 marks it weighted), almost no repeated pairs. A result there would show whether the GoogleLocal result holds for product reviews and under TGB's protocol. That is replication and a check of generality, not a different kind of test, and GoogleLocal alone cannot give it (see "What it does limit").
- **Why the round-1 handoff wanted it.** `docs/experiment_handoff_prompt.md` listed review first among the items "the project proposal commits to" ("This matters most"), for one reason: "almost all Review test edges are new pairs, which is where the hypothesis is tested". GoogleLocal meets that reason more strictly (100% new pairs by construction, against about 99%) with 2.55 times fewer edges and uniform-random official test negatives. Both have official negatives and leaderboards. Our reading of the 2026-12-02 rationale ("the one dataset that actually tests the hypothesis") is that the team kept the reason and changed the dataset; the log records no explicit comparison of the two.
- **Size.** 4,873,540 edges: 2.55× GoogleLocal and 31× wiki. That is about 3.41 million training events (1.9× GoogleLocal's 1,802,833) and about 731,000 test events (17× GoogleLocal's 43,546), each ranked against 101 candidates (derived from TGB's 70/15/15 time split; approximate, because many events share a timestamp). TGB files review as "small" because its threshold for "medium" is 5M edges (TGB §4), and review, at 4.87M, sits just under it. For our per-event encoder, cost scales with the number of events, not with TGB's size class.
- **Cost (projected; hindsight).** Under the lean design: 80–92 GPU-hours (112 if every fine-tune ran to the 50-epoch cap). That is 1.7–2.0× the GoogleLocal block, 1.3–1.5× all of round 2 (60.62) and 2.4–2.7× all of round 1 (33.93); about $186–219 at Modal rates ($2.31–2.38 per GPU-hour). It would have fit in GPU memory and RAM, and the loader already maps the name, so only a config file (and a decision on the 1-dim rating feature) was missing; the round-1 handoff noted that nothing had been tested at that size. So review was affordable under the lean design. **But adding it would have more than doubled round 2's compute (60.62 to about 141–153 GPU-hours), for a replication of the H-new test in a second domain.** (The team's figure at the time, about 1,300 GPU-hours or $3,100, was for the rejected full plan, not for the lean design.)
- **Protocol.** Up to half of each event's 100 negatives are the source's earlier partners; TGB fills the rest at random, and uses more random ones when the source has too few earlier partners (TGB paper §3.1, §5.1; py-tgb `negative_generator.py`). Its timestamps are coarse: 6,865 distinct steps for 4.87M edges, about 710 events per step on average (TGB paper, Table 1 and Appendix G), so our strict-before history rule would hide every event that shares the query's timestamp. (Technical differences, not reasons the team had.)

**YouTube: the cheapest other all-new option**

- YouTube (TGB-Seq; a who-to-follow graph) has no repeated pairs and 3.29M edges (1.72× GoogleLocal). Projected under the lean design: 67–72 GPU-hours, 1.4–1.5× GoogleLocal and a little less than review.
- **It was not considered separately.** The team left out the TGB-Seq datasets as a group ("other TGB-Seq datasets", costed under the full plan at "likely $10k+ each"; [DL]); YouTube was never costed on its own. (In hindsight that group figure was too high for YouTube: scaled like GoogleLocal's full-plan estimate of about $2,900, it would have been roughly $4,000–4,500.)
- It would have needed new loader code (`tgjepa/data/tgbseq.py` registers only GoogleLocal, and the negative recipe must reproduce the published test file). It also has only 203 distinct timestamps (about 16,000 events per timestamp on average), so the strict-before history rule would behave very differently from GoogleLocal's.
- It is the natural first dataset for the future-work item "more new-pair datasets" (Section 10.5).

**The other TGB-Seq datasets**

- Flickr, Patent, ML-20M, Taobao, Yelp and WikiLink have 3.8 to 17.8 times GoogleLocal's edges. Projected under the lean design: 114–1,389 GPU-hours each (2.4–30× the GoogleLocal block); 2,106–4,585 GPU-hours for the six together, 35–76 times all of round 2.
- The longest single runs would take 6–66 hours (Flickr 6–8, WikiLink 33–66). WikiLink's would exceed the 24-hour time limit of our Slurm jobs (Section 12.2) in every case, and Taobao's, Yelp's and Patent's in the high case; such runs would need resubmission.
- Each needs loader code and a check against its published negatives; Patent also has history-only edges to handle.
- In TGB-Seq's own runs, TGAT, CAWN or DyGFormer could not finish one training epoch in 24 hours on ML-20M, Taobao, Yelp or WikiLink (marked "OOT"). These models are much slower per epoch than ours (0.7–3.2 h per GoogleLocal epoch in TGB-Seq Fig. 4, against our 0.05–0.07 h on an L40S), so our own projection is the relevant number.

**tgbl-coin, tgbl-comment, tgbl-flight (never proposed)**

No plan proposed them. For completeness (our notes):
- coin and flight are mostly repeated pairs (repeat ratio 82.9% and 96.5%; surprise 0.120 and 0.024). New pairs are a minority there, so like wiki they mainly test memorisation, which EdgeBank and pair features already win on wiki and uci (Sections 6.2, 6.6). Their new-pair subsets would still be large (roughly 410,000 and 240,000 test events; derived as 15% × edges × surprise), but they could serve H-new only as wiki does, as secondary evidence.
- comment has many new pairs (surprise 0.823) but 44.3M edges, 23 times GoogleLocal.
- In TGB's own runs, all models except TGN and DyRep ran out of GPU memory on these medium and large datasets (TGB paper, Appendix E). Those are other models on 16–40 GB GPUs; our projection finds that our model fits in L40S memory on every candidate dataset ([PROJ]). Projected under the lean design: 414–1,233 GPU-hours each. Single runs on comment and flight would exceed the 24-hour time limit of our Slurm jobs (they would need resubmission), and flight's RAM would exceed our 32 GB memory request (estimates; Section 12.2).

**Further support from the literature** (found on 2026-12-03; not the reasons the team had)

1. **On review, source-independent popularity alone ranks second.** A popularity tracker that ignores the source node scores 0.414 test MRR on tgbl-review-v2, above TGN (0.349) and DyGFormer (0.224) (Daniluk & Dąbrowski 2023, Table 2). Stacked recency and popularity heuristics reach about 0.52 (Cornell et al. 2025, Table 1), level with GraphMixer (0.521 ± 0.015; TGB leaderboard, accessed 2026-12-03). The paper does not state the exact combination for review; its Appendix C combines global recency with an inverse local-recency rule that ranks down items the user already reviewed. Our reading: a change in review MRR would say much about popularity modelling, not only about a per-source history encoder. Caveat: no popularity baseline is published for GoogleLocal, so we do not claim GoogleLocal is free of this effect.
2. **The benchmarks' own cost limits.** TGB gave each experiment a five-day limit, and on its medium and large datasets all models except TGN and DyRep ran out of memory (TGB paper, Appendix E). TGB-Seq capped each method at 48 hours and raised the batch size on every dataset except GoogleLocal to keep costs acceptable (TGB-Seq §5). Another paper limited its from-scratch neural runs to two models and two datasets "due to extreme compute requirements of graph methods" (Daniluk & Dąbrowski 2023, §8). These limits concern heavier models than ours; our own projection is the relevant cost evidence.
3. **Review's historical negatives (this cuts both ways).** Up to half of review's test negatives are the source's earlier partners. TGB-Seq argues that such negatives rest on "the assumption that positive edges are likely repetitions of historical edges", which "does not hold in the domains covered by our TGB-Seq datasets, where historical edges are unlikely to reoccur", and samples its own negatives at random instead (TGB-Seq §3.1). Review looks like such a domain: users "rarely review the same product twice" (Cornell et al. 2025, §3.3), and EdgeBank scores 0.023–0.025 test MRR on tgbl-review-v2, below the 0.051 expected from random ranking against 100 negatives (derived: H(101)/101). But historical negatives also make review hard for a model that memorises past pairs, which a new-pair test wants. TGB-Seq does not discuss tgbl-review itself, and no paper we read calls it flawed. We therefore do not count this as a reason against review.

Source: [DS] (TGB and TGB-Seq papers, the TGB code and later papers, checked 2026-12-03); Cornell et al. (2025) §3.3, Table 1 and Appendix C, re-read 2026-12-03; [PROJ].

---

## 3. Method

### 3.1 The setups

The same encoder and scorer (Sections 3.3–3.4) are used in every setup. In result tables the setups are called A, A_long, B (JEPA + fine-tune), C (JEPA, frozen), D (CPC + fine-tune), or just by their letters.

| setup | what it is | why it is there |
|---|---|---|
| `pretrain_jepa` / `pretrain_cpc` | 30 epochs of JEPA / CPC pretraining on training events, no labels (Sections 3.5–3.6) | produce the encoders that B, C (JEPA) and D (CPC) start from; seed k loads pretraining seed k |
| **A** `A_scratch` | supervised training from random initialisation | the reference |
| **A_long** | A trained for exactly N epochs; early stopping cannot stop it before N | compute-matched reference (note below) |
| **B** `B_jepa_ft` | JEPA pretraining, then fine-tune encoder and scorer | the method under test |
| **C** `C_jepa_frozen` | JEPA pretraining, encoder frozen, train the scorer only (59,513 parameters) | measures what the pretrained features alone carry |
| **D** `D_cpc_ft` | CPC (InfoNCE) pretraining, then fine-tune everything | control: is the effect specific to JEPA? |
| `*_pairfeats` (short: **A_pf, B_pf, C_pf, D_pf**) | the same setup with the 3 pair features in the scorer (wiki and uci only) | diagnostic: does pretraining still matter once the scorer sees pair co-occurrence? |
| `*_frac10` (**A_frac10, B_frac10, D_frac10**) | A, B, D on wiki with 10% of the supervised positives (11,023 events, the same fixed subset for every run); histories and pretraining still use all events | low-label setting |
| EdgeBank ∞ / tw | memorisation baselines (Section 3.8) | sanity check of the evaluation; lower bound on repeated pairs |

- **A_long.** B's encoder gets 30 pretraining epochs plus its fine-tuning epochs, with equal steps per epoch in both stages (so equal epochs = equal encoder gradient steps). A_long gives A the same total, N = 30 + median fine-tuning epochs of the 5 B runs (wiki 30 + 29 = **59**, uci 30 + 17 = **47**). Early stopping cannot stop it before N; the best epoch is still chosen on val.
- B's epochs run (seeds 0–4): wiki 23, 42, 24, 29, 49 (median 29); uci 20, 24, 12, 15, 17 (median 17). Every A_long run ran exactly N epochs ([FT] "A_long check").
- GoogleLocal A_long was not run. Its pre-registered trigger (B − A bootstrap interval above 0 on overall or low-history) failed. It could not have changed a GoogleLocal label anyway (Section 4.4; Section 9 item 6).
- No C, no pair features and no 10%-label runs on GoogleLocal. C was optional and not run; pair features are always 0 there.

Source: [H] sections 1, 3.2 and 5; [M] `B_jepa_ft/seed*/metrics.json` (`epochs_run`); `sweeps/lean_tgbl-wiki-v2_along.json`, `sweeps/lean_tgbl-uci_along.json`.

### 3.2 Overview

*Symbols:* f_θ = context encoder (the one later fine-tuned); f_ξ = target encoder, a slowly updated (EMA) copy of f_θ that receives no gradient; g_φ = predictor; j = which future event is predicted (1st, 2nd, 4th or 8th). Sections 3.3–3.5 give details.

The method figure from the milestone is at `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa/docs/milestone/tgjepa_figure.pdf` (used in `milestone.tex:43-47`; PDF, so it is linked, not shown here). It matches the code. Two panels:

- **(a) JEPA pretraining.** From u's past events H_u(t), a context encoder f_θ and a predictor g_φ (with a query token for horizon j) predict ŷ. The target y is the embedding of the j-th future partner's history, computed by the target encoder f_ξ (an EMA copy of f_θ) under stop-gradient. Loss: 1 − cos(ŷ, sg(y)).
- **(b) Link prediction.** The encoder f_θ (fine-tuned in B, frozen in C) embeds u and v at time t, and an MLP scores the pair.

**The figure has no editable source.** The only copy anywhere under `/home/maleeka/Projects/jacky-TG-JEPA` is the PDF; we found no `.tex`, `.svg`, `.drawio` or plotting script that draws it. To change it, redraw it or patch the PDF in a vector editor. Suggested edits:
- Change the box "Context encoder f_θ (DyGFormer-style)" to "Transformer history encoder f_θ". Our encoder has no DyGFormer patching and no neighbour co-occurrence encoding.
- Add a note in panel (a): "j = 1 is the current event's partner; targets come from training events only".
- Add to the caption: "Setup D replaces the cosine loss with InfoNCE over the other targets in the batch."
- Say in the text: both endpoints of every training event are anchors; horizons are {1, 2, 4, 8}; the target is the partner's pooled history embedding. The pair features are not drawn.

### 3.3 How a node is represented

- **History.** For node u at time t, take u's 32 most recent events with time **strictly before** t. Each event (u, v, t') is stored in both u's and v's history (`tgjepa/data/history.py`).
- **Leakage guard.** "Strictly before" hides the event being predicted and every event with the same timestamp.
- **Streaming evaluation.** At val/test time, a node's history includes earlier val and test events. Model weights stay fixed. There is no memory module and no test-time training.
- **Event token.** Each history slot k becomes one token: `x_k = W_in [E_id(w_k); e_k; φ(Δt_k); E_role(r_k)] + b_in` (`tgjepa/models/encoder.py:69-85`). Here:
  - w_k is the partner (other endpoint) of the event. E_id is a learned table with one 172-dim vector per node id; it is looked up only for partners, never for the node itself (see "No own ID" below).
  - e_k is the event's edge feature (172-dim on wiki; absent on uci and GoogleLocal).
  - φ(Δt) is a fixed cosine time encoding of the time gap Δt = t − t_k: φ_i = cos(ω_i Δt) with ω_i = 10^(−9(i−1)/99), i = 1 … 100. It is the DyGLib / GraphMixer encoding, kept frozen.
  - E_role marks whether the node was source or destination (an 8-dim embedding).
- **No own ID.** The node's own ID is not an input (`use_self_id: false`). A node is represented only by its recent partners, the time gaps, roles and edge features. All nodes with an empty history get the same embedding.
- **No positional encoding.** Order enters only through Δt.

### 3.4 Encoder and scorer

- **Encoder f_θ** (`tgjepa/models/encoder.py:22-94`): input [CLS; x_1 … x_32]. A 2-layer pre-norm Transformer (width 172, 4 heads, feed-forward 688, GELU, dropout 0.1). Then a LayerNorm and mean pooling over all valid positions, CLS included, giving z_u(t) ∈ R^172. Mixed precision (fp16) on GPU.
- **Scorer** (`tgjepa/models/scorer.py:38-53`): `s(u, v, t) = w_2ᵀ ReLU(W_1 [z_u(t); z_v(t)] + b_1) + b_2`, an MLP with hidden width 172 (the DyGLib "MergeLayer" form). Both nodes are encoded at the query time t.
- **Pair features** (diagnostic only, `scorer.pair_feats=true`). Three numbers (in practice two non-zero co-occurrence counts, see below) are added to the scorer input: log1p(how often v appears among u's 32 recent partners), log1p(how often u appears among v's), log1p(number of nodes in both histories).
  - The third is always 0 here, because source and destination ids never overlap.
  - For a new pair the first two are also 0. So pair features carry no signal on new pairs.
  - They give the scorer the pair co-occurrence signal that DyGFormer has and our per-node encoder lacks. Run on wiki and uci only.

### 3.5 JEPA pretraining (setups B and C)

- **Data:** training events only (wiki 110,232; uci 41,884; GoogleLocal 1,802,833). No labels, no negatives, no validation. The final-epoch checkpoint is used; there is no model selection.
- **Anchors:** each training event (u, v, t) gives two anchors, (u, t) and (v, t). A batch is 200 events = 400 anchors, shuffled every epoch.
- **Context:** the anchor's history goes through the context encoder f_θ; its per-token outputs are kept.
- **Targets:** for horizon j ∈ {1, 2, 4, 8}, take the anchor's j-th event at time ≥ t, with partner p_j at time t_j. j = 1 is the current event itself, so its partner is the true partner of the interaction. The target is `y_j = f_ξ(H_{p_j}(t_j))`, the pooled embedding of the partner's history just before that event, computed by the target encoder without gradient. Only training events can be targets.
- **Share of anchors that have a j-th future event** (j = 1 / 2 / 4 / 8): wiki 1.000 / 0.966 / 0.925 / 0.868; uci 1.000 / 0.970 / 0.921 / 0.847; GoogleLocal 1.000 / 0.870 / 0.609 / 0.376 ([M] `pretrain_jepa/seed0`, `epochs[0].valid_frac`).
- **Predictor g_φ** (`tgjepa/models/predictor.py:15-43`): project the context tokens 172 → 96; append one learned query token per horizon; 2 pre-norm Transformer layers (4 heads, feed-forward 384, no dropout); read the 4 query positions; LayerNorm; project 96 → 172 to get ŷ_j.
- **JEPA loss:** the mean over all valid (anchor, horizon) cells of `1 − cos(ŷ_j, stopgrad(y_j))` (`tgjepa/models/ssl.py:47-53`).
- **Target encoder f_ξ (EMA):** starts as a copy of f_θ. After every step, ξ ← m·ξ + (1 − m)·θ, with m rising from 0.996 to 1.0 on a cosine schedule. This is exactly BYOL's schedule (`ssl.py:41-44`).
- **Collapse protection:** only the stop-gradient, the EMA target and the predictor. A VICReg-style variance term exists in the code but its weight is 0 in every run.
- **Optimisation:** AdamW, lr 1e-4, weight decay 0.01, 1 warm-up epoch then cosine decay to 0, 30 epochs, mixed precision, no gradient clipping. That is 16,560 steps on wiki, 6,300 on uci and 270,450 on GoogleLocal. All 30 round-2 pretraining runs completed 30/30 epochs.

### 3.6 CPC control (setup D)

- D is identical to JEPA pretraining except for the loss (`--set pretrain.loss=infonce`). Same anchors, batches, horizons, targets, EMA target encoder, predictor, optimiser and schedule. For a given seed, JEPA and CPC even start from identical weights (for example the same initial RankMe (effective rank, Section 6.8), 102.021, on wiki seed 0).
- **InfoNCE loss** (`ssl.py:56-84`): normalise ŷ and y; logits = ŷ_i · y_k / τ with τ = 0.1, over all valid (anchor, horizon) cells of the batch. The positive is the cell's own target. The negatives are all other valid targets in the batch: up to 1,599, on average about 1,503 (wiki), 1,494 (uci) and 1,141 (GoogleLocal) other valid targets per batch, before false-negative masking (400 anchors × the sum of the shares in Section 3.5, minus the positive).
- Likely false negatives are masked: targets with the same partner as the positive, and pairs of targets whose partners both have empty histories.
- Why D is there: if D helps as much as B, the gain comes from predictive pretraining in general, not from JEPA's loss.

### 3.7 Supervised training and fine-tuning (all setups)

- **Batches:** training events in time order, not shuffled, 200 per batch, the same order every epoch. Only the src → dst direction is scored.
- **Negatives:** one per positive, drawn uniformly from the destination id range and encoded at the positive's time t. If the draw equals the true destination, it is redrawn (round-2 fix). For a given seed, A, A_long, B, C and D see exactly the same batches and negatives.
- **Loss:** binary cross-entropy, positive labelled 1 and negative labelled 0.
- **Optimiser:** Adam (Kingma & Ba, 2015), lr 1e-4, no weight decay, constant learning rate, mixed precision.
- **Early stopping:** at most 50 epochs. After each epoch, val MRR is computed on a fixed 2,000-event subsample of val (the **selection subsample**, the same in every run) against the full official negatives. Training stops after 5 epochs without improvement (**patience 5**). The best epoch's weights are restored and evaluated on the full val and test splits.
- **Loading a pretrained encoder (B, C, D):** fine-tune seed k loads the context encoder f_θ of pretraining seed k. The loader refuses unfinished checkpoints and any change in model config. The EMA encoder and the predictor are discarded; the scorer starts fresh.

### 3.8 EdgeBank baselines

- **EdgeBank ∞ (unlimited memory):** score 1 if (u, v) occurred before t, else 0 (Poursafaei et al., 2022).
- **EdgeBank tw (time window):** also requires the last occurrence to be recent: within 0.15 × the training time span (wiki 3.23 days, uci 6.66 days, GoogleLocal 1,241.7 days).
- **Our version uses strict time:** it sees every event before t, like our models.
- **TGB's leaderboard protocol** updates EdgeBank's memory once per batch of 200 events, so events in a batch cannot see each other. We ported TGB's code (`scripts/edgebank_tgb_reference.py`) and ran it with batch 200 (`--bs 200`) and batch 1 (`--bs 1`).

### 3.9 Model size

| parameters | wiki | uci | GoogleLocal |
|---|---|---|---|
| encoder f_θ | 2,380,180 | 1,416,980 | 82,219,484 |
| link model (encoder + scorer) | 2,439,693 | 1,476,493 | 82,278,997 |
| share of link-model parameters in the node-ID table E_id | 65.1% | 44.3% | 99.0% |
| trained in A / B / D | 2,439,493 | 1,476,293 | 82,278,797 |
| trained in C (scorer only) | 59,513 | 59,513 | C not run |
| predictor g_φ | 257,548 | 257,548 | 257,548 |
| pretraining checkpoint (f_θ + f_ξ + g_φ) | 5,017,908 | 3,091,508 | 164,696,516 |

- The 200 fixed time-encoding parameters are counted in the encoder but never trained. That is why "trained" is 200 less than the link model.
- With pair features, the scorer has 60,029 parameters (+516).

Source: derived from the architecture and checked against the checkpoints `runs/<ds>/A_scratch/seed0/ckpt.pt` and `runs/<ds>/pretrain_jepa/seed0/ckpt.pt` (tensor sizes; `notes/method.md` section 8, script `notes/scripts/method/ckpt_sizes.py`).

### 3.10 Key hyperparameters

Nothing was tuned. All values are the defaults in `configs/base.yaml`, the same in round 1 and round 2. The full list is in Appendix B.

| part | setting |
|---|---|
| history | 32 most recent events, strictly before t |
| encoder | 2-layer Transformer, width 172, 4 heads, feed-forward 688, dropout 0.1, mean pooling |
| time encoding | 100-dim fixed cosine |
| scorer | MLP 344 → 172 → 1 (347 → 172 → 1 with pair features) |
| supervised training | Adam, lr 1e-4, batch 200, 1 negative per positive, ≤ 50 epochs, patience 5 on 2,000-event val subsample |
| pretraining | 30 epochs, batch 200 events (400 anchors), AdamW lr 1e-4, weight decay 0.01, 1 warm-up epoch + cosine |
| JEPA | horizons {1, 2, 4, 8}, cosine loss, EMA 0.996 → 1.0, predictor 2-layer Transformer width 96 |
| CPC | InfoNCE, temperature 0.1, in-batch negatives |
| low-history threshold | fewer than 5 earlier source events |
| seeds | 0–4; fine-tune seed k loads pretraining seed k |

Source: [CFG]; resolved `runs/*/*/seed*/config.yaml`.

---

## 4. Evaluation and statistics

### 4.1 Ranking and MRR

- Each val/test event (u, v, t) is ranked against its candidates: the true v plus its official negatives. Every candidate c gets the score s(u, c, t), using histories strictly before t.
- **Rank with ties:** rank = 1 + (number of negatives scored above v) + 0.5 × (number tied with v). Reciprocal rank (RR) = 1/rank. This matches the TGB evaluator and TGB-Seq (`tgjepa/eval/ranking.py:4-18`).
- Ties can happen because the model has no self-ID: candidates with identical histories (for example empty ones) get identical scores. On GoogleLocal, repeated negatives each count.
- **MRR** = mean RR over the events of a split. **Group MRR** = mean RR over the events of a group. Per-event RR is saved in `rr_{val,test}.npy`, so every statistic can be recomputed.

### 4.2 Seeds and model selection

- 5 seeds (0–4) for every setup. Fine-tune seed k loads pretraining seed k.
- Model selection uses only the fixed 2,000-event val subsample (Section 3.7). Test is never used for selection.
- The subsample contains repeated / new / low-history: wiki 1,807 / 193 / 204; uci 1,276 / 724 / 165; GoogleLocal 0 / 2,000 / 247.
- Because the subsample is part of val, we also report val on the events **outside** it ("val outside the subsample": 21,621 wiki, 6,975 uci, 65,588 GoogleLocal events).
- GPU runs are not bit-deterministic (`deterministic: false`). Example: the same wiki A seed-0 run at the same commit gave test MRR 0.445 on an L40S and 0.434 on an H100 ([FR] section 7). So every paired comparison uses the same GPU model (Section 5.4).

### 4.3 The statistics, in plain words

There are two sources of uncertainty, and we measure both.

1. **Training randomness.** Another seed gives another model. The **per-seed t-interval** covers this. For each seed k, compute d_k = (B's group MRR) − (A's group MRR). Report the mean of the 5 d_k and the 95% interval mean ± 2.776 × sd / √5, plus the paired t-test p-value (4 degrees of freedom).
2. **Which test events we happened to get.** Another test period would give other events. The **paired circular block bootstrap** covers this, holding the 5 trained models fixed:
   - For each setup, average each event's RR over the 5 seeds.
   - Sort the test events by time. Draw ⌈n/500⌉ random start points and take 500 consecutive events from each, wrapping around at the end. That is 48 blocks on wiki, 18 on uci and 88 on GoogleLocal.
   - On the drawn events, compute the group MRR difference B − A. The same draw is used for both setups and every group.
   - Repeat 10,000 times (random seed 0); call each resampled difference d*. The 2.5% and 97.5% percentiles of d* give the interval. The p-value is min(1, 2 · min(1 + #{d* ≤ 0}, 1 + #{d* ≥ 0}) / 10,001); its smallest possible value is 0.0002.
   - Blocks are used because nearby events are correlated (the same users are active in the same period). `HANDOFF.md` says round-1 checks showed that resampling single events gives intervals about 3× too narrow on wiki; we did not find that check in the round-1 files (unverified).

**"Both intervals"** means a result counts only when the t-interval and the bootstrap interval agree. The point estimate is the full-sample difference, which equals the mean of the per-seed differences.

**Holm correction.** We test 6 primary hypotheses, so some would look significant by chance. Each test gets one p-value: p = max(bootstrap p, t p). Holm's method sorts the 6 p-values from smallest to largest, multiplies the smallest by 6, the next by 5, and so on down to 1, keeps the sequence non-decreasing, and caps it at 1. A test passes if its adjusted p is below 0.05.

**Guard.** On repeated pairs, the lower ends of both B − A intervals must be above −0.01. On GoogleLocal there are no repeated pairs, so the guard is "n/a" and counts as met.

**Compute matching.** A "supported" result must also beat A_long: both intervals of B − A_long on the same group must be above 0.

### 4.4 Labels and verdict rules (fixed before the runs)

Each primary test gets the **first** label that applies:

| # | label | condition |
|---|---|---|
| 1 | **supported** | (a) mean B − A > 0, (b) both intervals exclude 0, (c) Holm-adjusted p < 0.05, (d) guard met, (e) both B − A_long intervals > 0 |
| 2 | **not robust** | (a)–(c) hold, but (d) or (e) fails |
| 3 | **worse** | both B − A intervals lie entirely below 0 (no Holm step: Holm is part of labels 1–2 only) |
| 4 | **no effect** | both B − A intervals lie inside [−0.01, +0.01] |
| 5 | **inconclusive** | none of the above |

- **Why only labels 1–2 use Holm.** The 6 hypotheses are claims of improvement (B − A > 0). Holm controls the chance of wrongly claiming at least one such improvement, so the plan applies it only to the labels that claim one. "Worse" says that both intervals lie below 0; the plan did not require a multiplicity correction for it. Its Holm-adjusted p is still reported (GoogleLocal new pairs: 0.12), so a reader can apply the stricter standard. Under that stricter standard the GoogleLocal loss would not pass (0.12 > 0.05); the paper should say so.
- **H-new** takes GoogleLocal's label.
- **H-low** is supported if it is "supported" on at least one dataset and "worse" on none.
- **The research hypothesis** is supported if both H-new and H-low are supported, partly supported if exactly one is, and not supported otherwise.
- **JEPA specificity** is judged only for a "supported" test, from B − D: both intervals above 0 → specific to JEPA; both inside ±0.01 → CPC gives the same gain; otherwise unresolved.
- **Secondary comparisons** (claimed only if both intervals exclude 0; no multiplicity correction): overall B − A, B − A_long, B − D, D − A, B − A and D − A at 10% labels on wiki, C − A.
- **Exploratory** (labelled as such): pair-feature variants, time bins, collapse metrics, val-vs-test gaps.

### 4.5 Worked example: wiki, low-history sources

1. **Per-seed differences** (B − A, test, low-history): +0.0250, +0.0194, +0.0414, +0.0055, +0.0254. Mean **+0.0233**. t-interval **[+0.0073, +0.0394]**, t p = 0.0155.
2. **Block bootstrap:** resample the 23,621 wiki test events as 48 blocks of 500 consecutive events, compute B − A on the low-history events in the sample (2,493 in the original), and repeat 10,000 times. Interval **[+0.0125, +0.0342]**, bootstrap p = 0.0002.
3. (a) The mean is above 0. (b) Both intervals exclude 0.
4. **p for Holm** = max(0.0002, 0.0155) = 0.0155. It is the smallest of the 6, so it is multiplied by 6: **Holm p = 0.0932**. That is not below 0.05, so (c) fails.
5. (d) **Guard:** wiki repeated-pair B − A has lower ends +0.0494 (t) and +0.0468 (bootstrap), both above −0.01. Met.
6. (e) **Compute matching:** B − A_long on low-history is +0.0124, t [+0.0084, +0.0163], bootstrap [+0.0039, +0.0213]. Both above 0. Met.
7. Label 1 needs (c), so it fails. Label 2 also needs (c), so it fails. Label 3 (worse) and label 4 (no effect) do not apply. So the label is **inconclusive**.

The result is positive and robust to compute matching, but it is not strong enough to survive testing 6 hypotheses at once.

Source: [V]; [ST tgbl-wiki-v2_test_B_jepa_ft_vs_A_scratch]; [ST tgbl-wiki-v2_test_B_jepa_ft_vs_A_long]; per-seed values from [M] (Appendix C).

### 4.6 Deviations from the analysis plan

The plan (`HANDOFF.md`) was followed except for these points. All were decided by the team during round 2 and are recorded in [FR] section 7 ("Deviations from HANDOFF.md").

| # | deviation | effect on the results |
|---|---|---|
| 1 | **Resume after preemption**, although `HANDOFF.md` section 5 says "no resume". Runs on the preemptible partition continue from their last finished epoch with the full training state. | 14 killed runs were resumed, 1 restarted (Section 5.5). The repo's tests say a resumed run is bit-identical on CPU and sees the same negatives on GPU. |
| 2 | **One GPU model per dataset** (wiki H100, uci A40, GoogleLocal L40S) instead of one model for the whole round; too few free L40S. | Paired comparisons never mix hardware; absolute numbers shift slightly versus round 1 (Section 5.6). |
| 3 | **All blocks launched at once** (gates, wiki, uci, GoogleLocal, 10% labels), so the GoogleLocal pilot and the second check-in never acted as a decision point. | The gates were checked within minutes and passed (Section 5.5). |
| 4 | **Negative redraws** (fix 3.1.3) use a second generator seeded from the run seed instead of the main one. | Every non-colliding negative is identical to round 1's draw. |
| 5 | **Statistics choices not fixed by the plan:** the reported difference is the full-sample estimate (equal to the per-seed mean); "val outside the subsample" is a filter on the full val timeline; a NaN t-test p would count as p = 1 in Holm. | The last case did not occur. |
| 6 | **Optional runs were never offered** (GoogleLocal C; uci with the variance term `pretrain.var_weight=0.1`). | No C − A on GoogleLocal; no anti-collapse run on uci. |
| 7 | **GoogleLocal A_long** was approved to start early but never started, because its trigger failed once all B runs had finished. | No B − A_long on GoogleLocal; it could not change the GoogleLocal labels (Section 9 item 6). |

Source: [FR] section 7, items 1–4, 8, 10, 11.

---
## 5. All GPU runs

### 5.1 Overview of both rounds

| | Round 1 | Round 2 ("lean plan") |
|---|---|---|
| When | 2026-11-12, 02:50–07:10 UTC and 22:30–23:02 UTC (Nov 11 18:50–23:10 and Nov 12 14:30–15:02 PST) | 2026-12-03, 04:06–10:18 UTC (Dec 2 20:06 – Dec 3 02:18 PST), 6.19 h wall-clock |
| Where | Modal cloud, NVIDIA L40S for every GPU job, at most 10 GPUs at once | Stanford Sherlock cluster (Slurm, preemptible `owners` partition with requeue). One GPU model per dataset: wiki NVIDIA H100 80GB, uci NVIDIA A40, GoogleLocal NVIDIA L40S |
| Code | `7ae4904` (benchmarks, wiki EdgeBank), `9874b7c` (wiki sweep, first uci sweep, GoogleLocal pretraining), `4208591` (uci rerun) | code commit `c669e8a` for all 174 attempts (frozen; no uncommitted changes); launched from repo commits `80a58d8` (149 attempts) and `05880a2` (25 attempts: A_long and most GoogleLocal fine-tunes) |
| Runs | 172 runs (167 GPU + 5 CPU) in 175 recorded attempts, plus 1 unrecorded GoogleLocal attempt | 157 jobs (150 learned runs + 7 EdgeBank jobs; `logs/runs/`), with 156 result directories under `runs/`; 174 attempts (170 on GPU nodes, 4 CPU-only) |
| Outcome | 0 failed run attempts; 50 uci runs invalid; 7 GoogleLocal pretrainings killed when GoogleLocal was cancelled; 0 GoogleLocal fine-tunes | 159 succeeded (157 runs + 2 superseded wiki gate runs), 15 killed (9 preemptions + 6 cancelled by us), **0 failed run attempts**; 14 killed runs resumed, 1 restarted |
| GPU-hours (inside runs) | **33.93** | **60.62** (L40S 47.33, A40 7.36, H100 5.93) |
| Cost | **$80.71** (Modal bill for the project; given by the team, not stored in the repo) | not recorded (cluster allocation; no bill in the repo) |
| Used for final results | no (reference and "what changed" only) | yes, every number in Section 6 |

- Across both rounds: 33.93 + 60.62 = **94.55 GPU-hours** inside runs.
- Round-1 GPU time includes 8.90 h of killed GoogleLocal runs that are estimated, not recorded (Section 5.2).
- Round-2 GPU time is the sum of `wall_minutes` over the attempt records. Counting the full Slurm runner jobs instead (including scheduling gaps and data preparation) gives 64.07 GPU-hours (L40S 48.10, A40 8.79, H100 7.18). Time waiting in the Slurm queue is not logged.

Source: [AT1], `round1/logs/launches/*/events.jsonl`; [AT2], `logs/launches/*/events.jsonl`; [FR] section 7; round-1 cost from the Modal billing page (reported by the team; unverified against any file).

### 5.2 Round 1 (Modal, November 2026): inventory

| # | group | launch(es) | dataset | runs | attempts | outcome | GPU-hours | share of round-1 GPU-hours | used for |
|---|---|---|---|---|---|---|---|---|---|
| 1 | benchmark (`runs_bench`): A, A_pf, pretrain_jepa seed 0; 1 run per GPU and 3 runs on one GPU | `gate12_bench_l40s_k1`, `bench_l40s_k3` | wiki | 4 | 4 | all succeeded | 0.49 | 1.4% | sizing; also round 1's pre-sweep sanity checks (A seed-0 test MRR; no pretraining collapse; [R1] section 3) |
| 2 | smoke test (`runs_smoke`) | `smoke1`, `smoke2` | wiki | 2 (1 on GPU) | 2 | succeeded | 0.01 | <0.1% | pipeline check |
| 3 | EdgeBank gates (strict time; TGB port batch 1 and batch 200) | `gate12_bench_l40s_k1` (wiki), `gate12_uci` (uci) | wiki, uci | 6 (2 on GPU) | 6 | succeeded | 0.01 | <0.1% | evaluation check |
| 4 | **wiki main sweep**: pretrain_jepa, pretrain_cpc, A, B, C, D, each A–D with and without pair features, × 5 seeds | `main_all_v1` → `main_all_v2` (relaunch after the crash) | wiki | 50 | 50 | 50 succeeded on the first attempt | 7.30 | 21.5% | round-1 results; the milestone |
| 5 | **uci first sweep** (same 10 setups × 5 seeds) | `main_all_v2` → `uci_v3` (**`uci_v3` = the invalid sweep**, code `9874b7c`) | uci | 50 | 54 | 50 succeeded + 4 lost when the apps were stopped; **all invalid** (edge feature = event index) | 5.82 | 17.2% | discarded |
| 6 | **uci rerun** (`use_edge_feat: false`, commit `4208591`) | `uci_fix_v1` (22:30–23:02 UTC) | uci | 50 | 50 | 50 succeeded | 4.01 | 11.8% | round-1 uci results |
| 7 | GoogleLocal pretraining, finished: jepa seeds 0, 1; cpc seed 0 | `main_all_v1` (continued under `main_all_v2`) | GoogleLocal | 3 | 3 | 30/30 epochs | 7.39 | 21.8% | collapse metrics only |
| 8 | GoogleLocal pretraining, killed: jepa seeds 2–4, cpc seeds 1–4 | `main_all_v2`, `gl_assist_v1` | GoogleLocal | 7 | 6 + 1 unrecorded | **killed when the team cancelled GoogleLocal for cost**; 0 of 20 fine-tunes started | 8.90 (estimated) | 26.2% | discarded |
| | **total** | | | **172** | **175 (+1)** | | **33.93** | 100% | |
| – | test and environment jobs (not counted above; < 0.1 GPU-h) | one per code commit | – | 4 test-suite runs + 4 environment captures, all on L40S | – | tests at `ebc40e1` 44 passed; `9874b7c` 48 passed, 1 failed (a bug in a GoogleLocal-loader test, Section 5.3); `098f232` 49 passed; `4208591` 50 passed (13–17 s each) | – | – | checks before each sweep |

- **Useful for reported round-1 results:** groups 3, 4 and 6 = 11.32 h (33.4%). **Discarded:** groups 5 and 8 = 14.73 h (43.4%). The finished GoogleLocal pretrainings (7.39 h, 21.8%) gave only collapse metrics.
- **How GPU time was measured:** the sum of `wall_minutes` over the GPU attempt records (run start to end inside the container; no container start-up or image build). The 10 killed or lost attempts have no end time; their end was set to 06:26 UTC, when the apps were stopped. One GoogleLocal attempt (`pretrain_cpc` seed 4) has only a start event; its 46.15 min is an estimate (unverified). The benchmark that ran 3 jobs on one GPU is counted once (19.75 min, its longest job).
- **Cost per GPU-hour:** $80.71 / 33.93 ≈ $2.38 per GPU-hour all-in. This is not the GPU list price; the bill also covers CPU, memory, container start-up and orchestration.
- **Wall-clock per run (round 1, L40S):** wiki 4.41–16.64 min per run; uci rerun 1.67–10.75 min; GoogleLocal pretraining 144.81–150.09 min. Per-setup means are in Appendix F.

Source: [AT1] (175 records), `round1/logs/launches/*/events.jsonl` (launch names, code commits, run directories), `round1/logs/runs_bench/`, `round1/logs/runs_smoke/`, `round1/logs/tests/*_L40S.log`, `round1/logs/env/*_L40S.txt`; GPU-hours recomputed from the attempt records (`notes/round1.md` section 1.4; script `notes/scripts/round1/gpuhours2.py`); [R1] section 7.

### 5.3 Round 1: what went wrong and how it was fixed

| problem | what happened | fix | effect |
|---|---|---|---|
| **uci edge feature = event index** | The encoder got the event index 1 … 59,835 as its only edge feature. Its embeddings were nearly collapsed at initialisation (context RankMe, the effective rank of Section 6.8, 3.29–3.48 of 172; mean cosine 0.913–0.922). Found after the first uci sweep finished. | `use_edge_feat: false` for uci (commit `4208591`, 2026-11-12 14:29 PST); all 50 uci runs rerun 22:30–23:02 UTC | The first uci sweep (5.82 GPU-h) was discarded. Only the rerun was ever reported. |
| **Orchestrator crash** | At about 03:19 UTC the launcher's auth token expired (`AuthError: Jwt is expired`). Running jobs finished, but nothing new started for 66 min. | commit `b714d29`: spawn the orchestrator instead of waiting on it; relaunched as `main_all_v2`, which skipped the 15 finished runs | No effect on results; about 1 h of wall-clock lost. Modal bills only running containers. |
| **GoogleLocal cancelled** | At 06:25 UTC the team stopped GoogleLocal for cost ("only finish off the uci runs. do not start GoogleLocal"). 7 pretrainings were killed; no fine-tune ran. | GoogleLocal was run in round 2 | 16.29 GPU-h (48.0% of round 1) produced no result tables. H-new was never tested on a new-pairs-only dataset in round 1. |
| **Not compute-matched** | B, C, D got 30 pretraining epochs plus fine-tuning; A only early-stopped training (15–30 of 50 epochs on wiki). | A_long in round 2 (`train.min_epochs`, commit `59673a6`) | Changed the interpretation of the wiki gain (Section 6.3). |
| **Validation overstated the gain** | Wiki B − A was +0.085 on val but +0.049 on test (round 1). | round 2 reports val outside the selection subsample and time bins | Not explained by overlap with the selection subsample alone; the cause is not established (Section 6.9). |
| **Weak statistics** | Per-seed t-intervals only; no multiplicity control. | Round 2 pre-registered t + block bootstrap + Holm | See Section 7. |
| **Not bit-reproducible** | wiki A seed 0: test 0.4366 (benchmark run, code `7ae4904`) vs 0.4376 (sweep, code `9874b7c`); the training loss already differed at epoch 1. | `deterministic` switch added but left off | Small run-to-run noise; paired comparisons share hardware. |
| **One failing unit test** | At `9874b7c`, 1 of 49 tests failed (a bug in the test of the GoogleLocal loader). | test-only commit `098f232` | None on results. |

Source: [R1] sections 3–8; `round1/logs/runs/tgbl-uci/pretrain_*/seed*/attempt*.log`; `git -C <repo> show 4208591 b714d29`; `round1/logs/tests/*.log`; `notes/round1.md` section 3.

### 5.4 Round 2 (Sherlock, December 2026): inventory

| dataset | GPU | learned runs | other jobs | attempts | GPU-hours | GPU-hours lost in killed attempts | wall-clock span (UTC, Dec 3) |
|---|---|---|---|---|---|---|---|
| wiki | H100 (5.93 h); L40S nodes for 2 superseded gate runs and EdgeBank (0.31 h) | 70 = 10 pretraining + 40 A/B/C/D with and without pair features + 5 A_long + 15 at 10% labels | 3 EdgeBank (1 GPU node, 2 CPU) | 77 | **6.24** | 0.14 | 04:06–07:09 (3.04 h) |
| uci | A40 | 55 = 10 pretraining + 40 A/B/C/D ± pair features + 5 A_long | 3 EdgeBank (1 GPU node, 2 CPU) | 63 | **7.36** | 0.35 | 04:07–06:57 (2.84 h) |
| GoogleLocal | L40S | 25 = 10 pretraining + A, B, D × 5 | 1 EdgeBank | 34 | **47.01** | 6.35 | 04:25–10:18 (5.88 h) |
| **total** | | **150** | **7** | **174** | **60.62** | **6.83** | 6.19 h |
| test jobs (not counted above) | L40S | – | 2 GPU-check jobs (< 0.1 GPU-h; Section 5.5) | – | – | – | Dec 2, before launch |

Rows are rounded; the killed-attempt total is computed before rounding (0.135 + 0.346 + 6.346 h).

- **Typical run time (median over 5 seeds):** wiki pretraining 3.9–4.0 min, wiki A 5.0 min, B 6.1 min, A_long 10.5 min; uci pretraining 3.4–3.5 min, A 6.8 min, A_long 16.1 min; GoogleLocal pretraining 132–135 min, A 121 min, B 109 min, D 74 min. Full table in Appendix E.
- **Peak GPU memory:** wiki 6,808 MiB, uci 6,313 MiB, GoogleLocal 7,329 MiB (about 7.2 GiB). Peak RAM on GoogleLocal 3,217 MiB. Every run had its GPU to itself.
- **Compared with the plan:** `HANDOFF.md` projected about 9 + 1–2 GPU-h for wiki, 5 for uci and 50–110 for GoogleLocal on L40S. Actual: 6.24 (H100), 7.36 (A40), 47.01 (L40S).
- **Software:** CPython 3.10.17, torch 2.6.0+cu124, py-tgb 2.3.0, numpy 2.2.6, scipy 1.15.3, torch-geometric 2.8.1; driver 550.163.01, CUDA 12.4 everywhere. The same Python, torch and py-tgb versions as round 1.

Source: [AT2] (174 records, all at `c669e8a4b895…`, `dirty: false`); `logs/launches/*`; [FT] "Resources per setup"; [H] section 5; `.cache/setup/freeze.txt`.

### 5.5 Round 2: interruptions, gates and validity checks

**Interruptions.** 15 attempts were killed (exit code −15). None failed for another reason.

| what | runs | follow-up |
|---|---|---|
| 6 cancelled by us at 05:05 UTC (job reshuffle, per [FR]; the logs show only "CANCELLED … DUE to SIGNAL Terminated") | GoogleLocal pretrain_jepa seeds 0–2, pretrain_cpc seeds 0–2 (18–40 min into the run) | all resumed from their last finished epoch |
| 9 Slurm preemptions | GoogleLocal A seed 0 and B seed 1 (after 101 and 114 min); uci pretrain_cpc s3, B s3, C s2, D_pf s2, A_long s1; wiki B s0, A_long s3 | 8 resumed; uci pretrain_cpc seed 3 was killed after 0.14 min (no saved state yet) and restarted from scratch |

- Resuming restores weights, optimiser, mixed-precision scaler, learning-rate schedule, all random-number states, early-stopping state and the log. The repo's tests say a resumed run is bit-identical on CPU and sees the same negatives on GPU (commit `c669e8a`, test commit `38f5012`; we did not rerun these tests).
- Compute that produced no result: the 2 superseded gate runs and the 0.14-min uci attempt, 0.31 GPU-h in total, plus the unfinished partial epoch of each resumed attempt.

**Gates** (checked before trusting the sweep; all passed):

| gate | result |
|---|---|
| EdgeBank, wiki | strict time test 0.5250 (∞) / 0.6440 (tw) = TGB port with batch 1, to 4 decimals. TGB port with batch 200: test 0.4947 / 0.5710, val 0.5267 / 0.5997 = the TGB leaderboard (0.495 / 0.571; 0.527 / 0.600). |
| EdgeBank, uci | strict time test 0.1084 / 0.3234, val 0.1143 / 0.2300; batch 1 test 0.1086 / 0.3240; batch 200 test 0.0785 / 0.2216, val 0.0817 / 0.1601. All equal round 1 exactly. |
| EdgeBank, GoogleLocal | 0.0196 in both modes on val and test. Expected: no pair repeats, so all 101 candidates score 0, tie, and get rank 51 (1/51 = 0.0196). |
| wiki seed 0 vs round 1 | On L40S: A 0.4453, A_pf 0.8024 (round 1: 0.4376, 0.7988; allowed shift 0.02). These two runs were then rerun on H100; the H100 results (0.4342, 0.7990) are the reported seed-0 results. |
| collapse | final-epoch metrics of all 30 pretraining runs show only the known patterns (Section 6.8). |
| GPU tests | Two GPU-check jobs ran on an L40S before launch. The first (`logs/slurm/tgjepa-gpucheck-54480498.out`) had 84 passed and 1 failed: `test_end_to_end_smoke_cuda` raised "CUDA-capable device(s) is/are busy or unavailable". The GPU was in exclusive-process mode ("E. Process" in the job's `nvidia-smi` header) and the tests ran in parallel pytest workers, so this was an environment problem, not a code bug. The second (`…54482746.out`) passed all 213 tests (10, then 203). |

**Validity checks** (from the independent verification of Dec 3, 2026, restated with evidence):
- One code commit: every run directory is at `c669e8a4b895` ([FT] "Single-commit check").
- Right pretraining loaded: every B, C (and pair-feature and 10%-label variant) seed k loads `runs/<ds>/pretrain_jepa/seed<k>/ckpt.pt`; every D seed k loads `pretrain_cpc/seed<k>`. Every B/C/D run records `pretrain_epoch: 30`.
- No val/test leakage in pretraining: pretraining uses exactly the training events (same `n_train_events` as fine-tuning) and its targets are restricted to training events.
- Same negatives and stopping rule for A, B and D (Section 3.7). A_long differs only in `train.epochs = train.min_epochs = N`.
- Every number in `docs/final_report.md` was recomputed from the raw `rr_*.npy` and `groups_*.npz` files and matched.

Source: [AT2]; `logs/slurm/*.out`; `logs/launches/*`; [FT]; [FR] section 7 and "Deviations"; resolved `runs/*/*/seed*/config.yaml`.

### 5.6 What changed from round 1 to round 2

Round 2 kept the model, hyperparameters, data, official negatives, groups and evaluation rule. It changed four things.

1. **Bug fixes** (commits `05d730f` … `c669e8a`, all on 2026-12-02):

   | fix | before (round 1) |
   |---|---|
   | a training negative is redrawn if it equals the true destination (`ccd5154`) | about 0.10% (wiki) / 0.05% (uci) of training negatives per epoch were the true destination |
   | val is also reported on the events outside the 2,000-event selection subsample (`66a0f1f`) | val included the events used for early stopping |
   | training fails fast if early stopping never gets a usable val MRR (`06b9eac`) | the run crashed at the end (`load_state_dict(None)`) |
   | evaluation fails on non-finite scores (`d92be12`) | a NaN positive score counted as rank 1 |
   | unknown config keys are errors (`05d730f`) | typos were silently ignored |
   | the EdgeBank TGB reference uses the dataset's own evaluator name (`7baef3b`) | the evaluator name `tgbl-wiki` was hard-coded for every dataset |
   | runs resume after preemption (`c669e8a`) | not possible |

   Together with the new hardware and GPU nondeterminism, the 5-seed overall test means moved by at most 0.007 (wiki D 0.489 → 0.482; uci D 0.222 → 0.218; all others ≤ 0.003). Group means moved by up to 0.010 (wiki A_pf low-history 0.413 → 0.423; wiki D repeated 0.538 → 0.529; wiki B low-history 0.272 → 0.264). The last shift matters: wiki low-history B − A fell from +0.032 (round 1) to +0.023 (round 2), so its Holm-adjusted p went from 0.008 to 0.093. The fixes, the hardware change and GPU nondeterminism cannot be separated.
2. **A new baseline**, A_long (compute-matched), and **new experiments**: GoogleLocal A/B/D × 5 seeds, and wiki at 10% labels (A, B, D).
3. **Pre-registered statistics:** per-seed t-intervals plus a block bootstrap, a fixed decision rule, and Holm correction over 6 tests.
4. **Hardware:** one GPU model per dataset (wiki H100, uci A40, GoogleLocal L40S) instead of L40S everywhere, because the cluster had too few free L40S GPUs. Paired comparisons never mix hardware.

Source: `git -C <repo> log 5504294..c669e8a`; `HANDOFF.md` section 3.1; [FR] "What changed since round 1" and "Deviations"; `neg_redrawn` in [M]; round-1 means from `round1/runs/<ds>/<setup>/seed*/metrics.json` ([R1] sections 4–5), round-2 means from [M]; Holm p from `round1/stats/holm.json` and `docs/stats/holm_primary.json`.

---
## 6. Results (final, round 2)

All numbers in this section are round 2, code commit `c669e8a`, 5 seeds, test split, unless stated otherwise.

### 6.1 The verdict

**The research hypothesis is not supported:** H-new is "worse" (GoogleLocal) and H-low is "inconclusive" on all three datasets.

| | label | why |
|---|---|---|
| **H-new** (new pairs) | **worse** | GoogleLocal's label. B − A is below 0 in both intervals and on all 5 seeds. ("Worse" does not use the Holm step, Section 4.4; GoogleLocal's Holm-adjusted p is 0.12.) Wiki (inconclusive, leaning negative) and uci (no effect) show no gain either. |
| **H-low** (low-history sources) | **not supported** | "inconclusive" on all 3 datasets, so "supported" on none |
| **Research hypothesis** | **not supported** | neither H-new nor H-low is supported |
| JEPA specificity | not applicable | no test is "supported" |

**Plain reading**

- **New pairs.** JEPA pretraining did not help on new pairs anywhere. On the one dataset built to test this (GoogleLocal), it hurt: test MRR fell from 0.422 (A) to 0.400 (B), B − A = −0.021.
- **Low-history sources: an improvement is not shown, but it is not ruled out either.** The evidence differs by dataset:
  - wiki: +0.023, both intervals above 0, still +0.012 (both intervals above 0) after compute matching, guard met. It fails only the Holm step (adjusted p 0.093). Positive on all 5 seeds.
  - uci: −0.008, bootstrap interval below 0, t-interval includes 0. Leaning negative; negative on all 5 seeds. Only 430 test events.
  - GoogleLocal: −0.0025, both intervals include 0. Near zero.
- **uci, other groups.** Only uci new pairs meets the "no effect" rule (+0.0004, both intervals inside ±0.01). On all uci events B − A = −0.003 (bootstrap interval below 0, t-interval includes 0), and the repeated-pair guard is not met (t lower end −0.021).

**The six primary tests** (B − A on test; t-interval first, then bootstrap)

| dataset | group (test events) | B − A | t 95% | bootstrap 95% | Holm p | guard (repeated pairs) | B − A_long: diff; t; boot | **label** |
|---|---|---|---|---|---|---|---|---|
| wiki | new pairs (2,544) | −0.0109 | [−0.0236, +0.0019] | [−0.0180, −0.0043] | 0.3092 | met (t +0.0494, boot +0.0468) | +0.0084; [−0.0015, +0.0183]; [+0.0040, +0.0129] | **inconclusive** |
| wiki | low-history (2,493) | +0.0233 | [+0.0073, +0.0394] | [+0.0125, +0.0342] | 0.0932 | met (t +0.0494, boot +0.0468) | +0.0124; [+0.0084, +0.0163]; [+0.0039, +0.0213] | **inconclusive** |
| uci | new pairs (2,577) | +0.0004 | [−0.0087, +0.0095] | [−0.0023, +0.0031] | 1.0000 | not met (t −0.0208, boot −0.0084) | +0.0020; [−0.0092, +0.0132]; [−0.0003, +0.0045] | **no effect** |
| uci | low-history (430) | −0.0075 | [−0.0166, +0.0015] | [−0.0123, −0.0028] | 0.3092 | not met (t −0.0208, boot −0.0084) | −0.0059; [−0.0162, +0.0043]; [−0.0106, −0.0010] | **inconclusive** |
| GoogleLocal | new pairs (43,546) | −0.0212 | [−0.0378, −0.0046] | [−0.0235, −0.0189] | 0.1199 | n/a (no repeated pairs) | not run | **worse** |
| GoogleLocal | low-history (4,933) | −0.0025 | [−0.0328, +0.0279] | [−0.0068, +0.0020] | 1.0000 | n/a (no repeated pairs) | not run | **inconclusive** |

Guard column: lower ends of the t and bootstrap intervals of B − A on repeated pairs (both must be above −0.01).

**How the Holm p-values come about** (Section 4.3: p used = the larger of the two raw p-values; sorted from smallest; multiplied by 6, 5, …, 1; kept non-decreasing; capped at 1)

| Holm rank | test | p (t) | p (bootstrap) | p used = max | × | Holm p |
|---|---|---|---|---|---|---|
| 1 | wiki low-history | 0.0155 | 0.0002 | 0.0155 | 6 | 0.0932 |
| 2 | GoogleLocal new pairs | 0.0240 | 0.0002 | 0.0240 | 5 | 0.1199 |
| 3 | wiki new pairs | 0.0773 | 0.0002 | 0.0773 | 4 | 0.3092 |
| 4 | uci low-history | 0.0817 | 0.0026 | 0.0817 | 3 | 0.2450 → 0.3092 (kept non-decreasing) |
| 5 | GoogleLocal low-history | 0.8337 | 0.2772 | 0.8337 | 2 | 1.667 → 1 (cap) |
| 6 | uci new pairs | 0.9056 | 0.7689 | 0.9056 | 1 | 0.9056 → 1 (kept non-decreasing) |

![B − A on test per dataset and group](figures/fig1_b_minus_a.png)

**Figure 1** (`figures/fig1_b_minus_a.png`). B − A on test per dataset and group. Dot = difference; thick bar = block-bootstrap 95% interval; thin line = per-seed t 95% interval; grey band = ±0.01 ("no effect" zone). The 6 primary tests are blue, with their label and Holm p. Repeated pairs (the guard) and overall are grey context rows.

Source: [V]; `docs/stats/holm_primary.json`; [ST tgbl-wiki-v2_test_B_jepa_ft_vs_A_scratch], [ST tgbl-uci_test_B_jepa_ft_vs_A_scratch], [ST GoogleLocal_test_B_jepa_ft_vs_A_scratch]; [ST *_test_B_jepa_ft_vs_A_long]; per-seed signs from [M] (Appendix C).

### 6.2 Test MRR per dataset

#### 6.2.1 tgbl-wiki-v2 (wiki)

Test: 23,621 events (21,077 repeated, 2,544 new, 2,493 low-history). Test MRR, mean ± 95% t half-width over 5 seeds.

| setup | overall | repeated | new | low-history | best epoch (seeds 0–4) | epochs run |
|---|---|---|---|---|---|---|
| A | 0.4432 ± 0.0096 | 0.4850 ± 0.0111 | 0.0970 ± 0.0067 | 0.2407 ± 0.0158 | 17, 13, 9, 20, 25 | 22, 18, 14, 25, 30 |
| A_long (N = 59) | 0.4807 ± 0.0074 | 0.5293 ± 0.0094 | 0.0777 ± 0.0132 | 0.2517 ± 0.0084 | 48, 57, 59, 54, 59 | 59 × 5 |
| B (JEPA + fine-tune) | 0.4935 ± 0.0112 | 0.5427 ± 0.0133 | 0.0861 ± 0.0152 | 0.2640 ± 0.0063 | 18, 37, 19, 24, 44 | 23, 42, 24, 29, 49 |
| C (JEPA, frozen) | 0.4446 ± 0.0109 | 0.4919 ± 0.0121 | 0.0529 ± 0.0070 | 0.1961 ± 0.0074 | 34, 14, 38, 31, 49 | 39, 19, 43, 36, 50 |
| D (CPC + fine-tune) | 0.4821 ± 0.0272 | 0.5290 ± 0.0305 | 0.0939 ± 0.0084 | 0.2689 ± 0.0167 | 42, 30, 27, 34, 18 | 47, 35, 32, 39, 23 |
| EdgeBank ∞ (strict time) | 0.5250 | 0.5881 | 0.0020 | 0.4281 | – | – |
| EdgeBank tw (strict time) | 0.6440 | 0.7214 | 0.0020 | 0.3867 | – | – |

Source: [M]; [FT] "tgbl-wiki-v2 (test MRR)".

- Without pair features, B is the best learned setup overall, and every learned model without pair features is below EdgeBank overall and on low-history sources. These models win only on new pairs, where EdgeBank is at chance (0.002). (With pair features, A_pf reaches 0.802 overall and C_pf 0.463 on low-history, both above EdgeBank; Section 6.6.)
- New-pair MRR is low for every model (0.05–0.10). Scratch A is the best on new pairs (0.097).

#### 6.2.2 tgbl-uci (uci)

Test: 8,976 events (6,399 repeated, 2,577 new, 430 low-history). No edge features (Section 2.3). Test MRR, mean ± 95% t half-width over 5 seeds.

| setup | overall | repeated | new | low-history | best epoch | epochs run |
|---|---|---|---|---|---|---|
| A | 0.2301 ± 0.0084 | 0.2899 ± 0.0100 | 0.0815 ± 0.0056 | 0.1739 ± 0.0075 | 10, 16, 11, 11, 4 | 15, 21, 16, 16, 9 |
| A_long (N = 47) | 0.2287 ± 0.0080 | 0.2887 ± 0.0096 | 0.0798 ± 0.0054 | 0.1723 ± 0.0076 | 23, 16, 11, 11, 4 | 47 × 5 |
| B (JEPA + fine-tune) | 0.2268 ± 0.0146 | 0.2852 ± 0.0177 | 0.0819 ± 0.0103 | 0.1663 ± 0.0081 | 15, 19, 7, 10, 12 | 20, 24, 12, 15, 17 |
| C (JEPA, frozen) | 0.1622 ± 0.0140 | 0.1987 ± 0.0188 | 0.0716 ± 0.0050 | 0.1088 ± 0.0139 | 50, 29, 43, 50, 50 | 50, 34, 48, 50, 50 |
| D (CPC + fine-tune) | 0.2175 ± 0.0150 | 0.2744 ± 0.0171 | 0.0760 ± 0.0108 | 0.1583 ± 0.0134 | 13, 14, 3, 12, 11 | 18, 19, 8, 17, 16 |
| EdgeBank ∞ (strict time) | 0.1084 | 0.1513 | 0.0019 | 0.2888 | – | – |
| EdgeBank tw (strict time) | 0.3234 | 0.4528 | 0.0020 | 0.2497 | – | – |

Source: [M]; [FT] "tgbl-uci (test MRR)".

- All learned models are weak on uci: A (0.230) is below EdgeBank tw (0.323).
- **A_long = A on uci, seeds 1–4.** A_long is bit-identical to A on seeds 1–4: best-epoch selection picked the same epoch, so `rr_val.npy` and `rr_test.npy` are identical. Only seed 0 differs (best epoch 10 for A, 23 for A_long). So A was not undertrained on uci. (Other sections refer back to this point.)

#### 6.2.3 GoogleLocal (every test event is a new pair)

Test: 43,546 events (all new; 4,933 low-history). "Overall" equals "new". No edge features. Test MRR, mean ± 95% t half-width over 5 seeds.

| setup | overall = new | low-history | best epoch | epochs run | wall-clock per run (median) |
|---|---|---|---|---|---|
| A | 0.4215 ± 0.0127 | 0.2722 ± 0.0226 | 35, 28, 50, 47, 37 | 40, 33, 50, 50, 42 | 121.3 min |
| B (JEPA + fine-tune) | 0.4004 ± 0.0048 | 0.2697 ± 0.0093 | 36, 41, 31, 25, 33 | 41, 46, 36, 30, 38 | 109.3 min |
| D (CPC + fine-tune) | 0.4373 ± 0.0054 | 0.3061 ± 0.0152 | 20, 22, 25, 16, 9 | 25, 27, 30, 21, 14 | 73.7 min |
| EdgeBank ∞ / tw | 0.0196 / 0.0196 | 0.0196 / 0.0196 | – | – | 0.1 min |

Source: [M]; [FT] "GoogleLocal (test MRR)"; wall-clock from [AT2].

- D (CPC) is the best setup; B (JEPA) is the worst learned setup.

![Test MRR per setup, dataset and group](figures/fig2_main_results.png)

**Figure 2** (`figures/fig2_main_results.png`). Test MRR per setup. Rows: tgbl-wiki-v2, tgbl-uci, GoogleLocal. Columns: overall (all test events), new pairs, low-history sources (fewer than 5 earlier events). Error bars: 95% t-intervals over 5 seeds. Dashed line: EdgeBank time window; dotted line: EdgeBank unlimited.

#### 6.2.4 All paired comparisons on test

These are the secondary comparisons of the plan (claimed only if both intervals exclude 0; no multiplicity correction), plus exploratory rows. Each cell: difference in test MRR, then t[lo, hi] and boot[lo, hi]. **Bold** = both intervals exclude 0.

**wiki (tgbl-wiki-v2)**

| X − Y | overall | repeated | new | low-history |
|---|---|---|---|---|
| B − A | **+0.0503** t[+0.0429, +0.0577] boot[+0.0405, +0.0599] | **+0.0577** t[+0.0494, +0.0660] boot[+0.0468, +0.0684] | −0.0109 t[−0.0236, +0.0019] boot[−0.0180, −0.0043] | **+0.0233** t[+0.0073, +0.0394] boot[+0.0125, +0.0342] |
| B − A_long | **+0.0129** t[+0.0014, +0.0243] boot[+0.0060, +0.0197] | +0.0134 t[−0.0001, +0.0269] boot[+0.0058, +0.0209] | +0.0084 t[−0.0015, +0.0183] boot[+0.0040, +0.0129] | **+0.0124** t[+0.0084, +0.0163] boot[+0.0039, +0.0213] |
| B − D | +0.0114 t[−0.0260, +0.0488] boot[+0.0068, +0.0162] | +0.0137 t[−0.0290, +0.0564] boot[+0.0088, +0.0188] | −0.0078 t[−0.0311, +0.0155] boot[−0.0126, −0.0034] | −0.0049 t[−0.0272, +0.0174] boot[−0.0127, +0.0029] |
| D − A | **+0.0389** t[+0.0028, +0.0750] boot[+0.0310, +0.0465] | **+0.0440** t[+0.0033, +0.0847] boot[+0.0351, +0.0525] | −0.0031 t[−0.0168, +0.0106] boot[−0.0084, +0.0022] | **+0.0283** t[+0.0002, +0.0563] boot[+0.0210, +0.0353] |
| D − A_long | +0.0015 t[−0.0261, +0.0291] boot[−0.0045, +0.0073] | −0.0003 t[−0.0320, +0.0314] boot[−0.0068, +0.0060] | +0.0162 t[−0.0045, +0.0369] boot[+0.0108, +0.0218] | +0.0173 t[−0.0066, +0.0411] boot[+0.0102, +0.0244] |
| C − A | +0.0014 t[−0.0066, +0.0094] boot[−0.0153, +0.0177] | +0.0069 t[−0.0027, +0.0164] boot[−0.0114, +0.0249] | **−0.0441** t[−0.0575, −0.0306] boot[−0.0604, −0.0304] | **−0.0446** t[−0.0653, −0.0238] boot[−0.0722, −0.0179] |
| A_long − A (exploratory, t only) | +0.0374 t[+0.0252, +0.0496] | +0.0443 t[+0.0306, +0.0579] | −0.0193 t[−0.0263, −0.0122] | +0.0110 t[−0.0039, +0.0259] |

**uci (tgbl-uci)**

| X − Y | overall | repeated | new | low-history |
|---|---|---|---|---|
| B − A | −0.0032 t[−0.0151, +0.0087] boot[−0.0061, −0.0004] | −0.0047 t[−0.0208, +0.0114] boot[−0.0084, −0.0010] | +0.0004 t[−0.0087, +0.0095] boot[−0.0023, +0.0031] | −0.0075 t[−0.0166, +0.0015] boot[−0.0123, −0.0028] |
| B − A_long | −0.0019 t[−0.0170, +0.0133] boot[−0.0046, +0.0009] | −0.0034 t[−0.0224, +0.0155] boot[−0.0070, +0.0003] | +0.0020 t[−0.0092, +0.0132] boot[−0.0003, +0.0045] | −0.0059 t[−0.0162, +0.0043] boot[−0.0106, −0.0010] |
| B − D | +0.0094 t[−0.0011, +0.0199] boot[+0.0045, +0.0147] | +0.0108 t[−0.0036, +0.0252] boot[+0.0044, +0.0177] | **+0.0058** t[+0.0037, +0.0080] boot[+0.0034, +0.0084] | +0.0080 t[−0.0009, +0.0168] boot[+0.0017, +0.0147] |
| D − A | −0.0126 t[−0.0268, +0.0016] boot[−0.0182, −0.0069] | −0.0155 t[−0.0323, +0.0013] boot[−0.0223, −0.0085] | −0.0054 t[−0.0156, +0.0048] boot[−0.0086, −0.0024] | **−0.0155** t[−0.0256, −0.0055] boot[−0.0227, −0.0085] |
| D − A_long | −0.0112 t[−0.0276, +0.0051] boot[−0.0163, −0.0060] | −0.0142 t[−0.0329, +0.0044] boot[−0.0204, −0.0077] | −0.0038 t[−0.0164, +0.0088] boot[−0.0063, −0.0015] | **−0.0139** t[−0.0277, −0.0001] boot[−0.0208, −0.0071] |
| C − A | **−0.0678** t[−0.0796, −0.0561] boot[−0.0771, −0.0580] | **−0.0912** t[−0.1082, −0.0741] boot[−0.1008, −0.0810] | **−0.0099** t[−0.0142, −0.0055] boot[−0.0174, −0.0014] | **−0.0651** t[−0.0849, −0.0454] boot[−0.0811, −0.0495] |

**GoogleLocal**

| X − Y | overall = new | low-history |
|---|---|---|
| B − A | **−0.0212** t[−0.0378, −0.0046] boot[−0.0235, −0.0189] | −0.0025 t[−0.0328, +0.0279] boot[−0.0068, +0.0020] |
| B − D | **−0.0369** t[−0.0422, −0.0316] boot[−0.0392, −0.0346] | **−0.0364** t[−0.0515, −0.0213] boot[−0.0411, −0.0315] |
| D − A | **+0.0157** t[+0.0025, +0.0290] boot[+0.0131, +0.0183] | **+0.0339** t[+0.0099, +0.0579] boot[+0.0285, +0.0391] |
| C − A, any A_long row | not run | not run |

Source: [ST <dataset>_test_<X>_vs_<Y>]; A_long − A from the per-seed values in [M] (paired t over 5 seeds, t = 2.776; no stats JSON exists for it).

### 6.3 Compute matching: most of the wiki gain is extra training

| wiki test group | A | A_long | B | B − A | A_long − A (t only) | B − A_long |
|---|---|---|---|---|---|---|
| overall | 0.4432 | 0.4807 | 0.4935 | **+0.0503** | +0.0374 [+0.0252, +0.0496] | **+0.0129** |
| repeated | 0.4850 | 0.5293 | 0.5427 | **+0.0577** | +0.0443 [+0.0306, +0.0579] | +0.0134 |
| new | 0.0970 | 0.0777 | 0.0861 | −0.0109 | −0.0193 [−0.0263, −0.0122] | +0.0084 |
| low-history | 0.2407 | 0.2517 | 0.2640 | **+0.0233** | +0.0110 [−0.0039, +0.0259] | **+0.0124** |

A_long − A has only a t-interval (no bootstrap was computed), so it is never bold; its t-interval excludes 0 for overall, repeated and new pairs.

Source: [M]; [ST tgbl-wiki-v2_test_B_jepa_ft_vs_A_scratch], [ST tgbl-wiki-v2_test_B_jepa_ft_vs_A_long]; intervals in 6.2.4.

- **A is undertrained on wiki.** Early stopping (patience 5) stops A after 14–30 epochs. A_long, forced to run 59 epochs, picks best epochs 48–59. So A was still improving.
- **Training longer alone gives about three quarters of B's gain.** A_long − A = +0.037 overall, against B − A = +0.050. That is 74%.
- **What is left after compute matching.** B − A_long = +0.013 overall and +0.012 on low-history, both with both intervals above 0. On repeated and new pairs the t-interval includes 0.
- **Longer training lowers new-pair MRR on wiki.** A_long − A on new pairs is −0.019 (t-interval below 0; exploratory). This is why B − A_long on new pairs (+0.008) is higher than B − A (−0.011).
- **uci is different.** Training longer does not help A on uci (A_long = A on seeds 1–4; Section 6.2.2), so A was not undertrained. B − A_long is near 0 except on low-history sources, where it is −0.006 (t [−0.016, +0.004]; bootstrap [−0.011, −0.001], below 0).
- **GoogleLocal** A_long was not run (trigger failed; Section 3.1).

![Compute matching on wiki](figures/fig3_compute_matching_wiki.png)

**Figure 3** (`figures/fig3_compute_matching_wiki.png`). tgbl-wiki-v2 test MRR of A, A_long, B and D per group: every seed (open circles) and the mean ± t 95% (filled). Most of B's overall gain over A is also reached by training A longer (A_long). Epochs run: A 14–30; A_long 59; B 30 pretraining + 23–49 fine-tuning; D 30 pretraining + 23–47 fine-tuning.

### 6.4 JEPA vs CPC

| dataset | group | B − D (JEPA vs CPC) | D − A (CPC vs scratch) | B − A (JEPA vs scratch) |
|---|---|---|---|---|
| wiki | overall | +0.0114 (t includes 0) | **+0.0389** | **+0.0503** |
| wiki | new | −0.0078 (t includes 0; bootstrap below 0) | −0.0031 | −0.0109 |
| wiki | low-history | −0.0049 | **+0.0283** | **+0.0233** |
| uci | overall | +0.0094 (t includes 0) | −0.0126 (t includes 0) | −0.0032 (t includes 0) |
| uci | new | **+0.0058** | −0.0054 (t includes 0) | +0.0004 |
| uci | low-history | +0.0080 (t includes 0) | **−0.0155** | −0.0075 (t includes 0) |
| GoogleLocal | new (= overall) | **−0.0369** | **+0.0157** | **−0.0212** |
| GoogleLocal | low-history | **−0.0364** | **+0.0339** | −0.0025 |

**Bold** = both intervals exclude 0. "(t includes 0)" = only the bootstrap interval excludes 0. No mark = both intervals include 0. Full intervals are in 6.2.4. All of these are secondary comparisons (no multiplicity correction), except B − A on new pairs and low-history, which are the primary tests of 6.1.

Source: [ST <dataset>_test_B_jepa_ft_vs_D_cpc_ft], [ST <dataset>_test_D_cpc_ft_vs_A_scratch], [ST <dataset>_test_B_jepa_ft_vs_A_scratch]; intervals in 6.2.4.

- **wiki:** there is **no evidence that JEPA beats CPC**. The B − D t-interval is wide (overall [−0.026, +0.049]). D − A is of similar size to B − A (+0.039 vs +0.050). D varies a lot across seeds (overall 0.482 ± 0.027; seed 4 only 0.448). The intervals are also too wide to say the two are equal.
- **uci:** neither pretraining beats scratch. JEPA is slightly better than CPC on new pairs (+0.006, both intervals; the only cell where JEPA beats CPC), and CPC is worse than scratch on low-history (−0.016, both intervals).
- **GoogleLocal: CPC is the best setup.** D beats A on new pairs on all 5 seeds (+0.005 to +0.030 per seed) and on low-history on all 5 seeds (+0.013 to +0.055). D beats B on both groups on all 5 seeds. JEPA's loss is the only difference between B and D.

**Early stopping on GoogleLocal** (exploratory; per-seed numbers in Appendix C.4).
- No B or D run reached the 50-epoch cap. A ran the full 50 epochs on seeds 2 and 3, but only **seed 2** was still improving at the cap (best epoch 50); seed 3's best epoch was 47.
- B − A (new pairs) is more negative on the seeds where A's best epoch came later than B's (seeds 2, 3, 4: −0.036 / −0.026 / −0.029) than on seeds 0 and 1 (−0.004 / −0.011). The correlation between (A's best epoch − B's best epoch) and B − A is r = −0.73 (n = 5, p = 0.16).
- Both setups used the same patience rule, so the comparison is fair by design. B − A is negative on all 5 seeds. We cannot say whether a higher epoch cap would move B − A up or down.
- D reached its best epoch earliest (9–25) and still scored highest.

![GoogleLocal per seed](figures/fig4_googlelocal_per_seed.png)

**Figure 4** (`figures/fig4_googlelocal_per_seed.png`). GoogleLocal, test. B − A and D − A for each seed, on new pairs (= overall) and low-history sources, with the mean and its bootstrap and t intervals. Right panel: the epoch that early stopping selected for A, B and D (cap 50).

Source: [M] `runs/GoogleLocal/*/seed*/metrics.json`; correlation computed from these values; [FD].

### 6.5 Frozen JEPA encoder (C)

- **wiki:** C equals A overall (C − A = +0.001; both intervals include 0) but is clearly worse on new pairs (−0.044) and low-history sources (−0.045), both with both intervals below 0.
- **uci:** C is worse than A everywhere: −0.068 overall, −0.091 repeated, −0.010 new, −0.065 low-history, all with both intervals below 0. This fits the partial collapse of JEPA pretraining on uci (Section 6.8).
- **Val disagrees with test for C on wiki:** C − A on val (outside the selection subsample) is +0.057 overall with both intervals above 0, but +0.001 on test.
- **Reading:** the pretrained features alone are no better than training from scratch. Fine-tuning the encoder is needed.
- C was not run on GoogleLocal (optional; not run).

Source: [ST tgbl-wiki-v2_test_C_jepa_frozen_vs_A_scratch], [ST tgbl-uci_test_C_jepa_frozen_vs_A_scratch], [ST tgbl-wiki-v2_val_C_jepa_frozen_vs_A_scratch].

### 6.6 Pair features (exploratory)

Test MRR, mean ± 95% t half-width over 5 seeds. Pair features are three counts (in practice two non-zero counts, Section 3.4).

| dataset | setup | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| wiki | A_pf | 0.8020 ± 0.0025 | 0.8892 ± 0.0030 | 0.0796 ± 0.0017 | 0.4225 ± 0.0275 |
| wiki | B_pf | 0.7987 ± 0.0031 | 0.8855 ± 0.0032 | 0.0798 ± 0.0044 | 0.4153 ± 0.0182 |
| wiki | C_pf | 0.7741 ± 0.0017 | 0.8633 ± 0.0012 | 0.0350 ± 0.0061 | 0.4632 ± 0.0082 |
| wiki | D_pf | 0.8005 ± 0.0013 | 0.8877 ± 0.0018 | 0.0777 ± 0.0081 | 0.4161 ± 0.0174 |
| uci | A_pf | 0.4450 ± 0.0040 | 0.6079 ± 0.0042 | 0.0405 ± 0.0039 | 0.3227 ± 0.0052 |
| uci | B_pf | 0.4437 ± 0.0051 | 0.6054 ± 0.0057 | 0.0421 ± 0.0044 | 0.3201 ± 0.0070 |
| uci | C_pf | 0.4131 ± 0.0040 | 0.5682 ± 0.0051 | 0.0278 ± 0.0035 | 0.3452 ± 0.0254 |
| uci | D_pf | 0.4412 ± 0.0040 | 0.6027 ± 0.0049 | 0.0404 ± 0.0020 | 0.3091 ± 0.0121 |

| X − Y (test) | overall | repeated | new | low-history |
|---|---|---|---|---|
| wiki B_pf − A_pf | **−0.0033** t[−0.0066, −0.0000] boot[−0.0042, −0.0024] | −0.0037 t[−0.0076, +0.0001] boot[−0.0047, −0.0028] | +0.0002 t[−0.0057, +0.0062] boot[−0.0021, +0.0025] | −0.0072 t[−0.0395, +0.0251] boot[−0.0110, −0.0033] |
| wiki C_pf − A_pf | **−0.0279** t[−0.0296, −0.0262] boot[−0.0324, −0.0237] | **−0.0259** t[−0.0280, −0.0237] boot[−0.0297, −0.0222] | **−0.0447** t[−0.0524, −0.0369] boot[−0.0604, −0.0311] | **+0.0407** t[+0.0167, +0.0647] boot[+0.0255, +0.0551] |
| wiki D_pf − A_pf (t only) | −0.0015 ± 0.0030 | −0.0015 ± 0.0036 | −0.0019 ± 0.0071 | −0.0063 ± 0.0363 |
| uci B_pf − A_pf | −0.0013 t[−0.0078, +0.0051] boot[−0.0025, −0.0000] | −0.0025 t[−0.0099, +0.0048] boot[−0.0041, −0.0008] | +0.0016 t[−0.0033, +0.0065] boot[+0.0002, +0.0031] | −0.0026 t[−0.0071, +0.0019] boot[−0.0076, +0.0022] |
| uci C_pf − A_pf (t only) | −0.0319 ± 0.0065 | −0.0397 ± 0.0076 | −0.0127 ± 0.0062 | +0.0224 ± 0.0276 |
| uci D_pf − A_pf (t only) | −0.0038 ± 0.0036 | −0.0053 ± 0.0044 | −0.0001 ± 0.0027 | −0.0136 ± 0.0094 |

Source: [M]; [ST tgbl-wiki-v2_test_B_jepa_ft_pairfeats_vs_A_scratch_pairfeats], [ST tgbl-wiki-v2_test_C_jepa_frozen_pairfeats_vs_A_scratch_pairfeats], [ST tgbl-uci_test_B_jepa_ft_pairfeats_vs_A_scratch_pairfeats]; t-only rows from [FT] paired tables. The wiki B_pf − A_pf t upper end is −0.000005, which shows as −0.0000.

- **Two non-zero counts beat pretraining by far.** They raise A from 0.443 to 0.802 on wiki and from 0.230 to 0.445 on uci. Almost all of it is on repeated pairs (wiki 0.485 → 0.889).
- **They hurt new pairs:** wiki 0.097 → 0.080, uci 0.082 → 0.041. A likely reason: for a new pair the counts of the true partner are 0, while a negative that u met before has non-zero counts and gets ranked above it.
- **With pair features, fine-tuned pretraining adds nothing overall:** wiki B_pf − A_pf = −0.003 (both intervals just below 0); uci −0.001.
- **One exception:** frozen JEPA + pair features is the best wiki setup on low-history sources (C_pf 0.463 vs A_pf 0.423; C_pf − A_pf = +0.041, both intervals above 0), at the cost of new pairs (−0.045) and overall MRR (−0.028). On uci the same difference is +0.022 ± 0.028 (t only, includes 0). So pair features do not remove every pretraining effect.

![Pair features](figures/figS1_pair_features.png)

**Figure S1** (`figures/figS1_pair_features.png`, supplementary). Test MRR with pair features (bars, t 95%) and without (open circles), plus EdgeBank, for wiki and uci.

### 6.7 Wiki with 10% of the labels: the gain size is not established

Test MRR, mean ± 95% t half-width over 5 seeds.

| setup (wiki, 10% labels) | overall | repeated | new | low-history | best epoch | epochs run |
|---|---|---|---|---|---|---|
| A_frac10 | 0.1963 ± 0.0015 | 0.2113 ± 0.0019 | 0.0719 ± 0.0047 | 0.1244 ± 0.0060 | 4, 3, 3, 3, 5 | 9, 8, 8, 8, 10 |
| B_frac10 | 0.3370 ± 0.0134 | 0.3725 ± 0.0157 | 0.0427 ± 0.0096 | 0.1527 ± 0.0052 | 50, 48, 46, 50, 47 | 50 × 5 |
| D_frac10 | 0.2901 ± 0.0707 | 0.3198 ± 0.0811 | 0.0442 ± 0.0163 | 0.1412 ± 0.0203 | 46, 50, 49, 49, 3 | 50, 50, 50, 50, 8 |

| X − Y (test) | overall | repeated | new | low-history |
|---|---|---|---|---|
| B_frac10 − A_frac10 | **+0.1407** t[+0.1277, +0.1538] boot[+0.1299, +0.1510] | **+0.1613** t[+0.1461, +0.1764] boot[+0.1495, +0.1724] | **−0.0292** t[−0.0393, −0.0192] boot[−0.0518, −0.0114] | **+0.0283** t[+0.0214, +0.0352] boot[+0.0072, +0.0467] |
| D_frac10 − A_frac10 | **+0.0938** t[+0.0233, +0.1644] boot[+0.0861, +0.1011] | **+0.1085** t[+0.0273, +0.1897] boot[+0.1006, +0.1161] | **−0.0277** t[−0.0460, −0.0094] boot[−0.0469, −0.0129] | +0.0168 t[−0.0003, +0.0339] boot[−0.0001, +0.0313] |

Source: [M]; [ST tgbl-wiki-v2_test_B_jepa_ft_frac10_vs_A_scratch_frac10], [ST tgbl-wiki-v2_test_D_cpc_ft_frac10_vs_A_scratch_frac10]; validation curves from `epochs[*]` in [M]; [FD].

The +0.141 gain is real in the statistical sense, but it is **partly an artifact of early stopping**. Here is why:

- With 11,023 labelled events there are only 56 training steps per epoch.
- All 5 A_frac10 runs stopped by patience at epochs 8–10 (best epochs 3–5). Their validation MRR sat on a plateau of about 0.18 (best 0.182–0.191). So A_frac10 trained for only 448–560 gradient steps.
- For scale: full-label A is also at about 0.18 after its first epoch (0.184 and 0.181 on seeds 0 and 1), then rises to about 0.47.
- The pretrained runs also sat near 0.18 in epochs 2–5. Then they kept improving and ran into the 50-epoch cap (2,800 steps).
- **D_frac10 seed 4 stayed on the plateau.** It stopped at epoch 8 (best epoch 3) and matched A: test 0.193 vs the A_frac10 mean 0.196.

So the +0.141 largely reflects whether a run left the plateau before patience ran out; how much A_frac10 would gain with more epochs is unknown. A fair comparison needs A_frac10 with a minimum number of epochs (`train.min_epochs`), which was not run. The −0.029 new-pair "loss" at 10% labels may also be an artifact, because on wiki longer training lowers new-pair MRR (A_long − A = −0.019).

![Wiki with 10% labels](figures/fig5_wiki_10pct_labels.png)

**Figure 5** (`figures/fig5_wiki_10pct_labels.png`). Wiki with 10% labels. Left: validation MRR per epoch on the 2,000-event selection subsample for all 15 runs (× = stopped by patience 5; ● = reached the 50-epoch cap). Right three panels: test MRR on overall, new pairs and low-history sources (mean ± t 95%, plus each seed). Show this figure only with its caveat (Section 6.7).

### 6.8 Pretraining collapse metrics (exploratory)

- **Collapse** means the encoder maps different inputs to nearly the same embedding, or to a few directions only.
- **RankMe** (Garrido et al., 2023) measures how many directions the embeddings really use. Take the singular values s_k of the 4,096 × 172 embedding matrix of a fixed probe set of 4,096 (node, time) training anchors. Normalise p_k = s_k / Σ s; RankMe = exp(−Σ p_k log p_k). It ranges from 1 to 172. Low means collapse.
- We also log the mean per-dimension standard deviation and the mean pairwise cosine similarity (high means embeddings point the same way).

| dataset | loss | context RankMe before pretraining | lowest context RankMe (epoch) | context RankMe after epoch 30 | mean per-dimension std of embeddings, epoch 30 | mean pairwise cosine, epoch 30 | target-encoder RankMe, epoch 30 | loss at epoch 30 | wall-clock min per pretraining run |
|---|---|---|---|---|---|---|---|---|---|
| wiki | JEPA | 100.8–103.8 | 54.3–64.4 (1) | 133.8–134.2 | 0.850–0.859 | 0.078–0.090 | 133.5–133.9 | 0.1503–0.1543 | 3.8 |
| wiki | CPC | 100.8–103.8 | 110.5–112.6 (1) | 134.5–134.9 | 0.835–0.839 | 0.057–0.059 | 134.2–134.7 | 1.6938–1.7074 | 3.9 |
| uci | JEPA | 90.2–96.3 | 35.9–41.3 (7–10) | 56.5–72.3 (below start) | 0.613–0.755 | 0.206–0.502 | 48.7–63.2 | 0.0534–0.0805 | 3.2–3.4 |
| uci | CPC | 90.2–96.3 | 93.4–96.5 (1) | 124.1–125.0 | 0.660–0.669 | 0.062–0.070 | 123.7–124.5 | 4.2228–4.2373 | 3.3–3.4 |
| GoogleLocal | JEPA | 93.0–98.5 | 29.3–39.5 (1) | 108.7–114.8 | 0.538–0.592 | 0.173–0.218 | 108.6–114.8 | 0.3172–0.3457 | 123.3–136.7 |
| GoogleLocal | CPC | 93.0–98.5 | 93.7–97.3 (1) | 125.4–127.2 | 0.443–0.481 | 0.211–0.237 | 125.4–127.2 | 4.8456–4.8845 | 130.1–138.4 |

Ranges are over the 5 seeds. All 30 pretraining runs completed 30/30 epochs. JEPA and CPC losses are on different scales (cosine loss 0–2 vs InfoNCE) and cannot be compared. The starting RankMe is identical for JEPA and CPC because both start from the same weights for a given seed.

Source: [M] `runs/<ds>/pretrain_{jepa,cpc}/seed*/metrics.json` (`init_probe`, `epochs[*]`); [FT] collapse tables.

- **No final collapse on wiki and GoogleLocal.** JEPA's RankMe drops sharply in the first epoch on every dataset (wiki to 54.3–64.4, GoogleLocal to 29.3–39.5). It is back above its starting value by epoch 4–5 on wiki and epoch 7–11 on GoogleLocal.
- **JEPA partly collapses on uci.** RankMe keeps falling to 35.9–41.3 at epochs 7–10 and ends at 56.5–72.3, below its starting value on every seed. The mean cosine ends at 0.206–0.502. The planned fallback (a VICReg variance term, `pretrain.var_weight=0.1`) was optional and was not run.
- **CPC barely dips.** Its RankMe rises in epoch 1 on wiki and uci. On GoogleLocal it falls slightly on 2 of 5 seeds (seed 2: 94.9 → 93.7; seed 4: 98.5 → 95.7) and then rises. It ends with a higher RankMe than JEPA on every dataset.
- **The JEPA loss is lowest around the time RankMe is lowest.** On GoogleLocal both are lowest in epoch 1 (loss 0.138–0.167), and the loss then rises to 0.317–0.346. On wiki RankMe is lowest in epoch 1 and the loss in epochs 2–3 (0.044–0.078), final 0.150–0.154. On uci RankMe is lowest in epochs 7–10 and the loss in epochs 6–8 (0.020–0.032), final 0.053–0.081. A collapsed target is easy to predict, so a falling JEPA loss is not a sign of progress. (From `epochs[*].loss` in [M] `pretrain_jepa`.)
- **The collapse metrics do not predict fine-tuning well.** On GoogleLocal, CPC has a lower per-dim std and a higher mean cosine than JEPA, yet it fine-tunes best.

![Pretraining RankMe](figures/fig6_pretraining_rankme.png)

**Figure 6** (`figures/fig6_pretraining_rankme.png`). Context RankMe (maximum 172) per pretraining epoch; epoch 0 is the value before pretraining. Line = mean of 5 seeds, band = min–max over seeds. JEPA solid, CPC dashed. Dotted line = mean starting value over the 5 seeds (the same for JEPA and CPC).

### 6.9 Validation vs test, and time bins (exploratory)

**Validation overstates the wiki gain.** Wiki B − A is +0.089 on val (events outside the selection subsample; both intervals above 0) but +0.050 on test. On all val events it is +0.088, almost the same. So the gap is not an artifact of the 2,000 selection events themselves. Selection on val-period data in general cannot be ruled out, because the excluded events share that period (and its users).

**Time bins.** We split the val and test events into 10 equal-count bins by time and computed B − A per bin (bootstrap within each bin, plus per-seed t). Val bins use only events outside the selection subsample.

B − A (val or test MRR) per time bin:

| bin (early → late) | wiki val: overall | wiki val: new | wiki val: low-history | wiki test: overall | wiki test: new | wiki test: low-history | GoogleLocal test: overall (= new) | GoogleLocal test: low-history |
|---|---|---|---|---|---|---|---|---|
| 0 | **+0.1461** | +0.0094 | **+0.0707** | **+0.0776** | −0.0046 | **+0.0367** | **−0.0218** | −0.0054 |
| 1 | **+0.0782** | +0.0065 | **+0.0810** | +0.0439 | −0.0162 | +0.0260 | **−0.0197** | −0.0063 |
| 2 | **+0.1109** | +0.0099 | **+0.0854** | +0.0252 | **−0.0146** | **+0.0214** | **−0.0200** | +0.0015 |
| 3 | **+0.0681** | +0.0042 | +0.0383 | **+0.0492** | −0.0058 | +0.0358 | **−0.0206** | −0.0058 |
| 4 | **+0.0710** | −0.0006 | +0.0247 | **+0.0646** | **−0.0153** | +0.0094 | **−0.0237** | −0.0092 |
| 5 | **+0.1046** | −0.0053 | **+0.0718** | +0.0332 | −0.0027 | **+0.0237** | **−0.0284** | −0.0020 |
| 6 | **+0.0957** | −0.0080 | **+0.0618** | **+0.0734** | −0.0053 | +0.0140 | −0.0160 | +0.0023 |
| 7 | **+0.1076** | −0.0034 | **+0.0627** | +0.0139 | −0.0075 | **+0.0382** | −0.0157 | −0.0043 |
| 8 | +0.0551 | **−0.0076** | +0.0168 | **+0.0553** | −0.0035 | +0.0259 | **−0.0205** | +0.0031 |
| 9 | **+0.0510** | **+0.0199** | **+0.0698** | **+0.0667** | **−0.0343** | +0.0006 | **−0.0255** | +0.0043 |

Events per bin: wiki val 2,149–2,183; wiki test 2,362–2,363; GoogleLocal test 4,354–4,355 (low-history 425–588). **Bold** = both intervals exclude 0.

Source: [TB tgbl-wiki-v2_val_B_jepa_ft_vs_A_scratch], [TB tgbl-wiki-v2_test_B_jepa_ft_vs_A_scratch], [TB GoogleLocal_test_B_jepa_ft_vs_A_scratch]; rank correlations computed from these values.

- **wiki, overall:** B − A is positive in all 10 val bins and all 10 test bins. On val the gain is largest right after the training period and declines (+0.146 in the first bin; +0.055 and +0.051 in the last two). The rank correlation with bin index is ρ = −0.58 on val (p = 0.08). On test it varies between +0.014 and +0.078 with no trend (ρ = −0.006). Over the 20 val and test bins in time order ρ = −0.66, but this is descriptive only: it partly reflects the val–test level difference itself (bin means: val +0.089, test +0.050). So the val gain is largest right after the training period, which fits the smaller gain on the later test period, but the test bins alone show no trend; the cause of the val–test gap is not established.
- **wiki, new pairs:** negative in all 10 test bins (−0.003 to −0.034; both intervals below 0 in 3 bins); mixed on val (5 of 10 positive).
- **wiki, low-history:** positive in all 10 val bins and all 10 test bins.
- **GoogleLocal:** B − A is negative in all 10 test bins (−0.016 to −0.028), with both intervals below 0 in 8. Low-history is mixed (4 of 10 positive, none with both intervals). GoogleLocal val bins were never computed.
- **uci** (computed in `docs/stats/timebins_tgbl-uci_*.json` but not reported before and not plotted): only about 900 events per bin, so about 2 bootstrap blocks per bin, which makes the bin intervals unreliable. Test: overall positive in 3 of 10 bins, new in 6 of 10, low-history negative in 9 of 10; no bin has both intervals excluding 0. Val (outside the subsample): overall positive in 9 of 10 bins. So val also favours B slightly on uci (val B − A +0.006 vs test −0.003).

![Time bins](figures/fig7_time_bins.png)

**Figure 7** (`figures/fig7_time_bins.png`). B − A in 10 equal-count time bins with bootstrap 95% intervals; x-axis = days since the end of the training data. Columns: overall, new pairs, low-history sources. Top: wiki val (hollow markers; events outside the selection subsample) and test (filled). Bottom: GoogleLocal test, new pairs (= overall) and low-history.

### 6.10 Comparison with published numbers

Published numbers were re-checked online on 2026-12-03 (TGB leaderboard, TGB-Seq arXiv Table 3 in v1–v3, Qarkaxhija & Scholtes 2026, TGTalker). Published "±" is a standard deviation (SD) over runs, so our values below are given as mean (SD over 5 seeds), not ± CI.

**tgbl-wiki-v2** (TGB leaderboard, https://tgb.complexdatalab.com/docs/leader_linkprop/; TGB paper Table 2a)

| model | test MRR | val MRR |
|---|---|---|
| TRACE (per-timestamp; current rank 1, Nov 13, 2026; a leaderboard entry with a technical report, not a peer-reviewed paper) | 0.833 ± 0.001 | 0.849 ± 0.001 |
| TPNet (Lu et al., NeurIPS 2024) | 0.827 ± 0.001 | 0.842 ± 0.001 |
| DyGFormer | 0.798 ± 0.004 | 0.816 ± 0.005 |
| EdgeBank tw | 0.571 | 0.600 |
| EdgeBank ∞ | 0.495 | 0.527 |
| TGN | 0.396 ± 0.060 | 0.435 ± 0.069 |
| TGAT | 0.141 ± 0.007 | 0.131 ± 0.008 |
| GraphMixer | 0.118 ± 0.002 | 0.113 ± 0.003 |
| *ours* A_pf (scratch + pair features) | 0.8020 (SD 0.0020) | 0.8182 (SD 0.0020) |
| *ours* B (JEPA + fine-tune) | 0.4935 (SD 0.0090) | 0.5619 (SD 0.0142) |
| *ours* A (scratch) | 0.4432 (SD 0.0077) | 0.4738 (SD 0.0075) |
| *ours* EdgeBank, TGB protocol (batch 200), ∞ / tw | 0.4947 / 0.5710 | 0.5267 / 0.5997 |
| *ours* EdgeBank, strict time, ∞ / tw | 0.5250 / 0.6440 | 0.5613 / 0.6660 |

Our val values include the 2,000-event early-stopping subsample (all val events); outside it they differ by < 0.001 (Appendix D.1).

Source: TGB leaderboard https://tgb.complexdatalab.com/docs/leader_linkprop/, read 2026-12-03 (`notes/refs.md` section 3.1); our SDs computed from [M]; EdgeBank from `logs/runs/tgbl-wiki-v2/edgebank_tgb_reference_bs{1,200}/seed0/attempt1.log` and [M].

**GoogleLocal** (TGB-Seq, Yi et al. 2025, arXiv:2502.02975v2 Table 3; leaderboard https://tgb-seq.github.io/leaderboard/; test MRR in %, mean ± SD over 3 seeds)

| model | test MRR (%) |
|---|---|
| SGNN-HN (sequential recommender; best overall) | 62.88 ± 0.51 (64.59 ± 0.23 in arXiv v1) |
| TGN (best temporal GNN) | 54.13 ± 1.97 |
| *ours* D (CPC + fine-tune) | 43.73 (SD 0.44) |
| *ours* A (scratch) | 42.15 (SD 1.02) |
| JODIE | 41.86 ± 1.49 |
| *ours* B (JEPA + fine-tune) | 40.04 (SD 0.39) |
| DyRep | 37.73 ± 1.34 |
| smoothed-count model (Qarkaxhija & Scholtes 2026, Table 2) | 31.27 ± 0.02 (marginal; 31.42 ± 0.03 continuation) |
| GraphMixer | 21.31 ± 0.14 |
| TGAT | 19.78 ± 0.24 |
| DyGFormer | 18.39 ± 0.02 |
| TCL / CAWN | 18.30 ± 0.02 / 18.26 ± 0.02 |
| EdgeBank | 1.96 ± 0.00 (ours: 1.96 = 1/51) |

Source: [PG]; `notes/refs.md` section 3.2; our values from [M]. **Cite one version: arXiv:2502.02975v2, Table 3.** It has every value in this table (EdgeBank 1.96 and SGNN-HN 62.88; v1 has SGNN-HN 64.59; v3 drops EdgeBank). [PG] says the ICLR camera-ready has the same values, including EdgeBank; that was not re-checked on 2026-12-03 (OpenReview showed only a browser check), so `references.bib` cites the ICLR paper with the note "values from arXiv v2".

**tgbl-uci** (no official leaderboard; references reused from round 1's report, [R1] section 3, and re-checked; all values converted to the 0–1 scale)

| source | values (test MRR) | comparable? |
|---|---|---|
| Qarkaxhija & Scholtes 2026 (arXiv:2609.35364v1), Table 1, event-wise updates | EdgeBank (time window) 0.3240; heuristic of Cornell et al. 0.5275; Base3 0.3522; smoothed-count model 0.5157 ± 0.0032 (marginal; 0.5125 ± 0.0026 continuation); best neural (TNCN, Zhang et al. 2024, as reported by TGTalker) 0.2450 | EdgeBank yes: equals our batch-1 tw 0.3240. They list only the time-window EdgeBank, not the unlimited one. |
| same paper, Table 5, batch-200 updates | EdgeBank 0.2216 | equals our batch-200 tw 0.2216 |
| TGTalker (Huang et al. 2025, arXiv:2506.05393v1), Table 3, "UCI" | TGN 0.051 ± 0.011; TNCN 0.245 ± 0.040; GraphMixer 0.034 ± 0.062; EdgeBank ∞ 0.079, tw 0.222 | plausible but not established: its EdgeBank equals our batch-200 values (0.0785 / 0.2216) after rounding, but its dataset table lists 1,899 nodes and 26,628 edges |
| *ours* | A 0.2301 (SD 0.0068); A_pf 0.4450 (SD 0.0032); B 0.2268 (SD 0.0117); EdgeBank strict ∞ / tw 0.1084 / 0.3234 | – |

Do not use the UCI numbers of UTG (Huang et al. 2024): that is a discrete-time version of the dataset.

Source: `notes/refs.md` section 3.3 (papers read 2026-12-03); EdgeBank from `logs/runs/tgbl-uci/edgebank_tgb_reference_bs{1,200}/seed0/attempt1.log`; ours from [M].

**How to read these comparisons**

- **Protocol differs.** Our models and our strict-time EdgeBank see every event before t. TGB's leaderboard protocol updates memory once per batch of 200. On wiki this alone moves EdgeBank tw from 0.571 to 0.644 (+0.073). According to [PG], TGB-Seq's neighbour-sampler models (DyGFormer, GraphMixer, TGAT, …) also see all edges before t, while its memory models (TGN, JODIE, DyRep) and EdgeBank update per batch. We did not check which visibility the TGB-leaderboard DyGFormer run uses.
- **TGB-Seq's memory-model numbers may be optimistic.** TGB-Seq's code changed on 2025-03-14 ("fix memorymodel: only use edges before t"), after the published numbers. So the TGN, JODIE and DyRep values may come from code that saw same-timestamp edges ([PG]). TGN is the best temporal GNN we compare against on GoogleLocal.
- **Tuning differs.** Published models were tuned (TGB-Seq grid-searched; selection on val AP/AUC with one random negative). Ours use defaults and select on val MRR.
- **wiki:** A_pf (0.802) is level with DyGFormer (0.798 ± 0.004), with the protocol caveat. Plain A (0.443) and B (0.494) are above TGN (0.396) but below EdgeBank. The gap is on repeated pairs: a per-node encoder plus an MLP scorer cannot see whether v is already in u's history.
- **GoogleLocal:** our three models are above DyRep, GraphMixer, TGAT, DyGFormer, TCL, CAWN and the smoothed-count model. A and D are level with or slightly above JODIE; B is slightly below it. All are below TGN and SGNN-HN.
- **uci:** our learned models are weak. Even A_pf (0.445) is below the 9–13-parameter smoothed-count model (0.516).

---
## 7. What changed since the milestone

The milestone (`/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa/docs/milestone/milestone.tex`, dated 2026-11-11 23:54 PST) reported **round-1 tgbl-wiki-v2 results only**. It was written after the wiki sweep and the first (invalid) uci sweep, before the uci fix. Milestone numbers below are round 1; final numbers are round 2.

| milestone said (round 1, wiki only) | final result (round 2) | why it changed |
|---|---|---|
| "Pretraining helps overall": B − A +0.049 ± 0.016 (about +11%) | wiki B − A is +0.050 again, but A_long − A is +0.037 (about 74% of it); compute-matched B − A_long = +0.013. uci B − A −0.003 (bootstrap below 0). GoogleLocal −0.021. | new compute-matched baseline (A_long); two more datasets |
| Low-history +0.032 ± 0.011: "That part of the hypothesis holds." | **Not shown to improve.** Inconclusive on all 3 datasets. wiki +0.023 (both intervals above 0, survives A_long) fails Holm (0.093); uci −0.008 (leaning negative); GoogleLocal −0.0025. | pre-registered Holm correction over 6 tests; more datasets; a smaller wiki gain in round 2 (note a) |
| "Repeated pairs do not get worse." | wiki: guard met (+0.058). uci: guard **not met** (t lower end −0.021). | uci added |
| "It does not help new pairs" (−0.010 test, +0.007 val) | Now tested properly: GoogleLocal (100% new pairs) is **worse**, −0.021. wiki inconclusive (−0.011), uci no effect (+0.0004). | GoogleLocal run (the milestone's next step 1); wiki label changed (note a) |
| "It is not specific to JEPA. Contrastive pretraining (D) gives almost the same gain." (B − D +0.005 ± 0.024) | wiki: no evidence that JEPA beats CPC (B − D +0.011, t [−0.026, +0.049]); D − A similar to B − A. GoogleLocal: **CPC beats JEPA** (B − D −0.037) **and scratch** (D − A +0.016 new, +0.034 low-history). | GoogleLocal |
| "Frozen JEPA features (C) are as good as scratch overall but worse on new pairs." | Same on wiki (+0.001 overall, −0.044 new). On uci C is worse everywhere (−0.068 overall). | uci added; JEPA partly collapses on uci |
| "With pair features, pretraining adds nothing." | True for fine-tuned pretraining (wiki B_pf − A_pf −0.003). But frozen JEPA + pair features is best on wiki low-history (C_pf − A_pf +0.041, both intervals above 0). | closer look at C_pf |
| "Checks pass": EdgeBank = leaderboard; A_pf 0.801 ≈ DyGFormer 0.798; "Pretraining did not collapse." | EdgeBank gates reproduced exactly; A_pf 0.802. No final collapse on wiki or GoogleLocal, but JEPA partly collapses on uci (final RankMe 56.5–72.3 vs 90.2–96.3 at start). | valid uci rerun |
| Caveat: 89% of wiki test events are repeated, so the new-pair test is weak. | Resolved by GoogleLocal (43,546 test events, all new). | |
| Next steps (four items) | see the table "The milestone's next steps" below | |
| Statistics: per-seed t-intervals, no multiplicity control. | Pre-registered: t + block bootstrap ("both intervals"), Holm over 6 tests, a fixed decision rule. | |
| Hardware: "All runs on Modal GPUs (50 runs, about 4–14 minutes each)." | Round 2 on Sherlock: wiki H100, uci A40, GoogleLocal L40S; 60.62 GPU-h. (Round-1 wiki per-setup means were 5.3–14.1 min; single runs took 4.41–16.64 min.) | cluster availability |

**Note a (two round-1 wiki labels did not replicate).** Round-1 wiki data under the round-2 rules would label new pairs "worse" and low-history "not robust" (Holm p 0.008; "not robust" only because no A_long existed) ([R1S]; Appendix F.3). Round 2 gives "inconclusive" for both. The round-2 per-seed low-history gains are more spread (+0.006 to +0.041, Appendix C) and their mean is smaller (+0.023 vs +0.032; Section 5.6).

**The milestone's next steps**

| milestone next step | status | reason | evidence |
|---|---|---|---|
| (1) "Test on a dataset where most test edges are new pairs (GoogleLocal or tgbl-review)" | **Done with GoogleLocal**, one of the two datasets the milestone named (A, B, D × 5 seeds). tgbl-review-v2, the other, was not run. | tgbl-review-v2: the team left it out during round-1 planning (2026-11-11), before the milestone was written. The milestone, dated later that day, still named "GoogleLocal or tgbl-review"; the exclusion became fixed in `HANDOFF.md` section 8 before round 2. GoogleLocal is the stricter test of new pairs (100% against about 99%) with 2.55× fewer edges; review would have replicated that test in a second domain at a projected 1.7–2.0× GoogleLocal's compute. Reasons, timeline and costs: **Section 2.5**. | Sections 2.5, 6.1, 6.2.3; [H] section 8; [DL] |
| (2) fix uci and rerun | **done** in round 1 (commit `4208591`) and rerun in round 2 | – | Section 2.3 |
| (3) "Ablations on Wikipedia: fine-tuning on 10% of training data (implemented), history length, JEPA horizons, predictor, model width" | **only the 10% one was run**, as "10% labels": 10% of the supervised positives, while histories and pretraining still use all events. Its gain size is not established (Section 6.7). The history-length, width, predictor and horizon plans were written in round 1 (commit `ebc40e1`, "sweep_plan: wiki ablation plans (L, predictor, 10% fine-tune, d, horizons)") but never launched in either round. | the same scope decision ([H] section 8: "ablations of history length (`model.L`), width (`model.d`), predictor, horizons") | `git -C <repo> show ebc40e1`; `round1/logs/launches/` (no ablation launch) |
| (4) "More seeds to separate JEPA from CPC" | **not run**; 5 seeds kept | same scope decision ([H] section 8: "10 seeds") | GoogleLocal separates them anyway (B − D = −0.037, both intervals; Section 6.4). On wiki they stay unresolved (B − D t-interval [−0.026, +0.049]). |

A longer plan with 10 seeds, tgbl-review-v2, tuning parity and the ablations was drafted (`docs/paper_experiments_prompt.md`) and not used. Costed at Modal rates, its wiki, uci, GoogleLocal and tgbl-review-v2 parts came to about $6,000–6,500 (each other TGB-Seq dataset "likely $10k+" on top); the team chose the lean plan (about $300–350) instead ([H] section 8; [DL]; Section 2.5). The table below gives the reason for each experiment it left out.

**Other experiments we chose not to run**

The team's general reason (2026-12-02, [DL]): round 1 had already shown no new-pair gain, CPC ≈ JEPA and no gain with pair features, so the extra runs were judged "unnecessary ablations that won't give anything valuable in return". Each row adds what is specific to that experiment. "Hindsight" marks arguments that use the round-2 results. Text in the "why it was not run" column that is not marked [DL], [H] or "team's general reason" is our own note (2026-12-03), not a recorded reason; it is marked "(our note)".

| experiment | where it was proposed | why it was not run | what it leaves open |
|---|---|---|---|
| **10 seeds** instead of 5 | round-1 handoff item 5 (wiki, if needed); milestone next step (4); Phase-2 plan ("All runs: 10 seeds") | Doubles every block's compute for the same comparisons (our note). | More seeds might have resolved wiki low-history (t p 0.016, Holm p 0.093) and wiki B vs D. Hindsight: they would almost certainly not have made the hypothesis "supported": B − A on GoogleLocal new pairs is negative on all 5 seeds, and without a supported H-new the verdict is at most "partly supported" (Section 4.4). On GoogleLocal 5 seeds already give 5 of 5 negative B − A and separate B from D. Section 9 item 3. |
| **Learning-rate search** ("tuning parity": lr ∈ {3e-5, 1e-4, 3e-4} × 3 seeds for A, B, A_pf, B_pf on each dataset) | Phase-2 plan, 2a item 4 | Round 1 had shown no JEPA-specific effect, so a sweep would only tune a method without one ([DL]). The lean plan addressed a different baseline concern instead: training length (A_long). | Nothing was tuned; JEPA might help at other settings (Section 9 item 1). |
| **Ablations**: history length `model.L` ∈ {16, 32, 64, 128}, width `model.d` ∈ {128, 172, 256}, predictor (MLP; 2 vs 4 layers), horizons ([1], [1, 2], [1, 2, 4, 8]) | round-1 handoff item 2; milestone next step (3); Phase-2 plan 2d | Ablations explain where an effect comes from; round 1 had found none specific to JEPA. Each L or d variant also needs its own pretraining and its own A reference, which multiplies the cost (our note; the requirement is stated in the round-1 handoff). | Hindsight: with no H-new or H-low gain, there is nothing to dissect. Non-default settings remain untested (Section 9 items 1 and 7). |
| **`target_filter` mechanism study** (B and D with new-partner-only or repeat-partner-only pretraining targets) | Phase-2 plan, Phase-1 item 2 and 2c | It explains the wiki gain on repeated pairs, which is not the hypothesis (our note). It also needed new code (`pretrain.target_filter` does not exist in `tgjepa/`). | Hindsight: on GoogleLocal every pair occurs once, so every JEPA pretraining target there is already a new partner (`new_only` would equal the default), and JEPA still lowered new-pair MRR. On wiki, Hypothesis 1 of Section 8.1 stays untested. |
| **1% labels** (A, B, D) | Phase-2 plan, Phase-1 item 3 and 2d | Cost against value (team's general reason). The code exists (`train.train_frac`). | Hindsight: the 10%-label comparison is already confounded by early stopping (Section 6.7). At 1% (about 1,100 labelled wiki events, about 6 steps per epoch) that problem would be worse. |
| **Fine-tuning from the EMA (target) encoder** | round-1 handoff ("an extra diagnostic outside the proposal"); Phase-2 plan 2d | A variant of B; cost against value (team's general reason). The option exists (`--init-encoder-key target_encoder`). | Untested. |
| **GoogleLocal C** (frozen JEPA encoder) | `HANDOFF.md` section 5, optional | Optional, to be offered at CHECK-IN 2; never offered because all blocks were launched at once (Section 4.6 items 3 and 6). | No C − A on GoogleLocal. It cannot change H-new's label, which depends only on B − A. |
| **GoogleLocal A_long** | `HANDOFF.md` section 5e | Its pre-registered trigger failed: B − A had no bootstrap interval above 0 on overall or low-history (Section 3.1). | No B − A_long on GoogleLocal. It cannot change a GoogleLocal label: "worse" depends only on B − A (Section 9 item 6). |
| **uci with the variance term** (`pretrain.var_weight=0.1`) | round-1 handoff item 4 ("only if the collapse metrics show collapse"); `HANDOFF.md` section 5, optional; Phase-2 plan 2d | Optional; never offered (Section 4.6 item 6). | JEPA partly collapses on uci, so uci says little about JEPA in a healthy state (Section 9 item 10). |

Source: [H] sections 5 and 8; `docs/paper_experiments_prompt.md` (Phase 1 items 2–3; Phase 2, 2a–2d); `docs/experiment_handoff_prompt.md` items 2, 4 and 5; [MS] next steps; [DL]; `grep -rn target_filter tgjepa/` (no match); `scripts/train_supervised.py` (`--init-encoder-key`).

**One small typo in the milestone table.** B's repeated-pair MRR is printed as 0.544. The round-1 value is 0.543469, which rounds to 0.543 (`notes/round1.md` section 2.6; `round1/runs/tgbl-wiki-v2/B_jepa_ft/seed*/metrics.json`). Every other milestone number matches round 1 to 3 decimals.

Source: [MS] (`milestone.tex:93-99` for the next steps); `notes/round1.md` section 2.6; [R1S] `verdict.json`, `holm.json`; round-2 sources as in Section 6.

---

## 8. Discussion

Everything in 8.1 and 8.2 is a **hypothesis** that fits the data. None of it was tested directly. Label it that way in the paper.

### 8.1 Why might JEPA pretraining not help new pairs?

- **Hypothesis 1: the pretext task mostly teaches "who you already know".** The j = 1 target is the partner of the current event. On wiki, 88% of training events (the only events that can be targets) are repeated pairs (96,687 of 110,232; recounted from `data/tgbl_wiki/tgbl-wiki_edgelist_v2.csv`), so the j = 1 targets are mostly existing partners. That fits where the wiki gain sits: repeated pairs (+0.058) rather than new pairs (−0.011).
- **Hypothesis 2: more training, of any kind, hurts new pairs on wiki.** Training A longer lowers wiki new-pair MRR (A_long − A = −0.019, t-interval below 0, exploratory) while raising repeated pairs (+0.044). Pretraining plus fine-tuning is also "more training". Against the compute-matched A_long, B's new-pair difference turns positive (+0.008; t-interval includes 0).
- **Hypothesis 3: the model has no way to recognise a node it has not met.** The encoder has no self-ID: a node is only its 32 recent partners and their times. For a new pair, the scorer must judge the match from two history summaries alone. Pretraining does not change this input, so it may have little to offer on new pairs.
- **Hypothesis 4: JEPA's pretext task has no negatives; the downstream task is a ranking.** At test time the true partner competes with 100 to 1,000 negatives. JEPA's cosine loss only pulls a prediction toward one target. Nothing in it pushes other candidates away.

### 8.2 Why might CPC help on GoogleLocal?

- **Hypothesis 5: CPC's loss is a ranking task, like the evaluation.** InfoNCE asks the model to pick the true target among about 1,141 other targets in the batch on GoogleLocal. That is close to ranking the true place among 100 negatives. On GoogleLocal nothing can be memorised, so a ranking-like pretext task may transfer better. B and D differ only in this loss.
- **Hypothesis 6: CPC keeps the representation spread out.** JEPA's RankMe drops to 29.3–39.5 in the first epoch on GoogleLocal (a drop of 53–69 from its start) before recovering; CPC drops at most 2.8 (GoogleLocal seed 4) and ends higher (125.4–127.2 vs 108.7–114.8). Note that the other collapse metrics do not favour CPC on GoogleLocal (lower per-dim std, higher mean cosine), so this is a weak lead.
- **Hypothesis 7: GoogleLocal has much more training data.** Pretraining on GoogleLocal used 1,802,833 training events (270,450 steps): 16 times as many events as wiki (110,232 events, 16,560 steps) and 43 times as many as uci (41,884 events, 6,300 steps). A pretext task may need that much data before it helps on new pairs. But supervised training uses the same events, so GoogleLocal also has about 16 times more labels than wiki; our design cannot separate "more unlabelled data" from "more labelled data". (On wiki, CPC's gain sits on repeated pairs and low-history sources, not on new pairs; on uci, the smallest dataset, CPC does not help at all.)
- **An early-stopping effect is possible but unproven** (Section 6.4). D's best epoch came before A's on all 5 seeds; B's came before A's on 3 of 5 seeds (seeds 2–4).

### 8.3 What the A_long result means for SSL pretraining claims in general

- A pretrain-then-fine-tune model has seen more gradient steps than a scratch model stopped by early stopping. If the scratch model is undertrained, any extra training looks like a "pretraining gain".
- Wiki (Section 6.3: 74% of B's overall gain comes back by training A longer) and the 10%-label runs (Section 6.7: scratch runs stopped on an early plateau) both show this trap; uci does not, because A was not undertrained there (Section 6.2.2).
- **Lesson for the paper:** an SSL claim needs a compute-matched or fully converged supervised baseline, and the early-stopping rule must not favour one side. Reporting per-group results and both seed-level and event-level uncertainty also matters: the wiki overall gain looked solid in the milestone, but it sits on repeated pairs and mostly disappears under compute matching.

### 8.4 What the pair-feature result means

- Three pair features (in practice two non-zero co-occurrence counts) take wiki from 0.443 to 0.802 and uci from 0.230 to 0.445. No pretraining variant comes close.
- This matches recent work showing that simple count and recency baselines match or beat learned models on many temporal benchmarks (Cornell et al. 2025; Kondrup 2025; Qarkaxhija & Scholtes 2026).
- But the counts are useless for new pairs (they are 0 for the true partner), and they even lower new-pair MRR. So on new pairs, the problem our project targets is still open.

---

## 9. Limitations and threats to validity

1. **No tuning.** Every hyperparameter is a default (learning rate, history length 32, width 172, horizons, predictor, 30 pretraining epochs, patience 5). JEPA might help with other settings. We cannot rule that out.
2. **One encoder family.** A per-node Transformer with no self-ID and no co-occurrence features in the main model. The results may not hold for memory-based models (TGN) or for DyGFormer-like encoders.
3. **Only 5 seeds.** The t-intervals have 4 degrees of freedom and are wide. Together with Holm over 6 tests, this limits power: wiki low-history had t p = 0.016 and still failed.
4. **H-new rests on one dataset from one domain.** GoogleLocal (place reviews) is the only dataset we ran on which every test event is a new pair. A second such dataset could extend or qualify the result; under the pre-registered rule (which names GoogleLocal because it was the only all-new dataset in the plan) it could not make H-new "supported". Wiki and uci show no new-pair gain either (Section 2.5). Whether the loss holds in other domains is untested; the cheapest next tests are YouTube and tgbl-review-v2 (projected 67–72 and 80–92 GPU-hours, against 47 measured for GoogleLocal).
5. **Early stopping.** Patience 5 on a fixed 2,000-event val subsample affects the comparisons: A is undertrained on wiki, the 10%-label gain is partly an artifact, and on GoogleLocal B − A varies with the selected epochs. A_long fixes this only for the full-label wiki and uci runs.
6. **No compute matching on GoogleLocal.** A_long was not run there (pre-registered trigger failed). This cannot change the GoogleLocal labels: "worse" depends only on B − A, and A_long only matters for "supported".
7. **Missing runs.** No C on GoogleLocal; no 10%-label A run with a minimum epoch count; no uci run with the anti-collapse variance term; no pair features on GoogleLocal (they would be 0); no ablations of history length, width, predictor or horizons (Section 7).
8. **One GPU type per dataset, and runs are not bit-reproducible.** Paired comparisons never mix hardware, but the same wiki seed-0 run gave 0.445 on an L40S and 0.434 on an H100. That 0.011 difference is as large as some effects we report.
9. **Small groups on uci.** uci test has only 430 low-history events, and uci time bins have about 2 bootstrap blocks each.
10. **uci has no edge features**, and JEPA partly collapses there. uci results say little about JEPA in a healthy state.
11. **Different protocol from leaderboards** (strict per-event history vs batch-200 updates; untuned; selection on val MRR). Published comparisons in Section 6.10 are indicative only.
12. **Pre-registration covers round 2 only, and it is not public.** The plan was fixed and committed (local git: `373477f`, `18658eb`, `5504294`) before the round-2 runs, but after round 1 had shown the wiki and uci patterns, and the repo has no remote, so there is no public timestamp. Seven deviations are listed in Section 4.6. The round-2 wiki and uci runs repeat round-1 designs, so they are not fully independent confirmations. GoogleLocal, A_long and the 10%-label runs are new.
13. **Data unknowns.** We did not verify how TGB-Seq chose GoogleLocal's split boundaries, how py-tgb generated the wiki and uci negatives (we only checked the files), or what wiki's 172 edge features are.

---

## 10. Conclusion

### 10.1 What we can claim

- Under a pre-registered analysis (5 seeds, 3 datasets, two kinds of intervals, Holm correction, a compute-matched baseline), JEPA pretraining of a temporal-graph history encoder did **not** improve future-link-prediction MRR on new pairs (it was worse on GoogleLocal, the pre-registered test). An improvement on low-history sources was **not shown**: inconclusive on all three datasets (wiki +0.023, both intervals above 0, Holm p = 0.093).
- On GoogleLocal, where every test event is a new pair, JEPA pretraining **lowered** test MRR (0.422 → 0.400; B − A = −0.021, t 95% [−0.038, −0.005], bootstrap 95% [−0.023, −0.019]), on all 5 seeds and in all 10 time bins. This meets the pre-registered "worse" rule (both intervals below 0), which does not use the multiplicity correction; its Holm-adjusted p is 0.12.
- On wiki, most of the overall gain from pretraining (+0.050) is reproduced by training the scratch model for the same number of epochs (+0.037). The compute-matched gain B − A_long is +0.013 overall (both intervals above 0). It has a similar size in every group: repeated pairs +0.013 (t-interval includes 0), low-history +0.012 (both intervals above 0), new pairs +0.008 (t-interval includes 0).
- The wiki low-history gain is positive and survives compute matching, but does not survive multiplicity correction. It is a lead, not a finding.
- A contrastive (CPC/InfoNCE) control with the same inputs, targets and predictor beat both scratch and JEPA on GoogleLocal (D − A = +0.016 new pairs, +0.034 low-history; B − D = −0.037 on both; secondary comparisons, no multiplicity correction).
- Three pair features (in practice two non-zero co-occurrence counts) matter far more than pretraining on wiki and uci. With them, our scratch model reaches 0.802 on wiki, similar to published DyGFormer (0.798), although the history protocols differ (Section 6.10).
- (Exploratory) Validation overstated the wiki gain (+0.089 on val vs +0.050 on test). This is not explained by overlap with the 2,000 events used for early stopping (+0.089 without them). On val the gain is largest right after the training period (ρ = −0.58, p = 0.08); within test it shows no trend, so the cause is not established.

### 10.2 What we cannot claim

- "Pretraining improves low-history sources" (not shown; inconclusive on all 3 datasets).
- "Pretraining does not improve low-history sources" (also not shown; write "not shown to improve").
- "JEPA helps new pairs" (the opposite on GoogleLocal).
- "JEPA beats CPC" in general. The one exception is uci new pairs (+0.006, secondary, no multiplicity correction; neither beats scratch there). Also do not write "CPC matches JEPA on wiki": the wiki B − D intervals are too wide for either claim.
- "The GoogleLocal loss survives multiplicity correction" (Holm-adjusted p = 0.12; it meets the pre-registered "worse" rule, which has no Holm step).
- "There is no effect on uci" in general (only uci new pairs is "no effect").
- Any size for the 10%-label gain (+0.141 is partly an early-stopping artifact).
- "Pair features remove every pretraining effect" (C_pf beats A_pf on wiki low-history).
- "Our model matches DyGFormer" without the protocol caveat.
- "The val–test gap is caused by the gain fading with time" (exploratory; the test bins show no trend).
- Anything about tuned models, other encoders or other datasets.

### 10.3 Sentences you can reuse

- "Under a pre-registered analysis with five seeds, three datasets and Holm correction, JEPA pretraining did not improve MRR on new pairs, and an improvement on low-history source nodes was not shown."
- "On GoogleLocal, where every test event is a new pair, JEPA pretraining lowered test MRR from 0.422 to 0.400 (B − A = −0.021; block-bootstrap 95% CI [−0.023, −0.019]; per-seed t 95% CI [−0.038, −0.005]); the difference was negative on all five seeds. This meets our pre-registered 'worse' criterion (both intervals below zero), which does not require multiplicity correction; the Holm-adjusted p is 0.12."
- "On tgbl-wiki-v2, pretraining raised overall test MRR by 0.050, but training the scratch model for the same number of epochs recovered about three quarters of this gain; the compute-matched gain was 0.013."
- "On wiki's low-history sources, the pretrained model was better (+0.023; both 95% intervals above zero; +0.012 against the compute-matched baseline), but the effect did not survive Holm correction (adjusted p = 0.093), so we do not claim it."
- "A contrastive control that differs from TG-JEPA only in its loss outperformed both the scratch model and TG-JEPA on GoogleLocal (D − A = +0.016 on new pairs and +0.034 on low-history sources; secondary comparisons without multiplicity correction)."
- "Three pair co-occurrence counts raised wiki test MRR from 0.443 to 0.802, similar to published DyGFormer (0.798 ± 0.004), although our evaluation sees every earlier event while the TGB leaderboard protocol updates in batches of 200. With the counts, fine-tuned pretraining added nothing overall."
- "Self-supervised pretraining claims for temporal graphs should be checked against compute-matched supervised baselines and reported separately for repeated and new pairs."
- **Datasets paragraph** (for the paper's "Datasets" or "Experimental setup" section; reasons in Section 2.5): "We evaluate on three datasets, fixed in our analysis plan before the final runs. Because the hypothesis concerns new pairs, our primary test is GoogleLocal from TGB-Seq [yi2025tgbseq], a benchmark curated to minimise repeated edges because existing temporal-graph datasets 'often feature excessive repeated edges'. Every (user, place) pair in GoogleLocal occurs once, so all 43,546 test events are new pairs; the benchmark provides official test negatives and published baselines, and GoogleLocal is its smallest dataset (1.9M edges). tgbl-wiki-v2 and tgbl-uci, distributed with the TGB package [huang2023tgb] (tgbl-uci as a supplementary dataset), are smaller datasets on which 89% and 71% of test events are repeated pairs. They add sources with no history at all to the low-history test, and the check that repeated pairs do not get worse. Within our compute budget we ran one dataset made only of new pairs. The other natural candidate, tgbl-review-v2 [huang2023tgb] (98.7% of test edges unseen in training), would have been a replication in a second domain, on 2.5 times as many edges; from our measured run times we estimate, post hoc, that it alone would have needed more GPU time (80–92 GPU-hours) than all of our final experiments together (61). The other TGB-Seq datasets have 1.7 to 18 times as many edges as GoogleLocal, and the other link datasets of the TGB paper are either dominated by repeated pairs (tgbl-coin, tgbl-flight) or 23 times larger (tgbl-comment)." Optional, only if the proposal named review (Section 10.6): before "The other natural candidate", add "Our proposal planned this test on tgbl-review-v2; our milestone named GoogleLocal as the alternative, and we chose it." Do not add the argument about review's historical negatives (Section 2.5, literature point 3): it was not the team's reason and it cuts both ways.
- **Limitations sentence:** "Our test of the new-pair hypothesis rests on one dataset from one domain (GoogleLocal, place reviews). A second dataset of this kind could show whether the loss we observe generalises, but it could not turn that loss into support for the hypothesis; neither tgbl-wiki-v2 nor tgbl-uci shows a new-pair gain either. Whether the result holds on tgbl-review-v2 or the other TGB-Seq datasets is untested."

### 10.4 Draft abstract (about 170 words)

> Self-supervised pretraining is often expected to help models go beyond memorised interactions. We test this for future link prediction on temporal graphs with TG-JEPA, which pretrains a Transformer history encoder to predict the embedding of a node's future interaction partners, as computed by a slowly updated target encoder. Under an analysis plan fixed before the final runs (five seeds; tgbl-wiki-v2, tgbl-uci and GoogleLocal; seed-level and block-bootstrap intervals; Holm correction; a compute-matched baseline), pretraining did not improve MRR on new pairs on any of the three datasets: on GoogleLocal, the only one on which every test pair is new, it lowered test MRR from 0.422 to 0.400 (lower on all five seeds; Holm-adjusted p = 0.12). An improvement for low-history source nodes was not shown (tgbl-wiki-v2: +0.023, Holm-adjusted p = 0.093). On tgbl-wiki-v2, about three quarters of the overall gain (+0.050) came back by simply training the scratch model longer. A contrastive control with the same inputs outperformed JEPA on GoogleLocal, and simple pair co-occurrence counts mattered far more than either form of pretraining. Pretraining claims for temporal graphs need compute-matched baselines and per-group evaluation.

### 10.5 Future work

- **A_frac10 with `train.min_epochs`**, to measure the size of the 10%-label gain without the early-stopping plateau (Section 6.7).
- **Tuning parity**: tune A and B with the same budget (learning rate, epochs, patience), since nothing was tuned (Section 9 item 1).
- **JEPA with a ranking term or in-batch negatives**, to test Hypothesis 4 (Section 8.1) and the CPC result (Section 8.2).
- **uci with the variance term** (`pretrain.var_weight=0.1`), to see whether JEPA helps when it does not partly collapse (Section 6.8).
- **More new-pair datasets**: YouTube (TGB-Seq; projected 67–72 GPU-hours) and tgbl-review-v2 (80–92) first, so H-new does not rest on one domain (Section 9 item 4).
- **A stronger backbone**: an encoder with a self-ID or co-occurrence features (DyGFormer-like), to test whether pretraining helps when the scorer already sees pair co-occurrence.
- **More seeds**, to resolve wiki low-history (Holm p 0.093) and wiki B vs D.
- **GoogleLocal A_long and C**, to complete the GoogleLocal design (compute matching and the frozen encoder).

### 10.6 Still to fill in by the team

- **Team contributions:** [TEAM: who did what — method, code, experiments, analysis, writing].
- **Code availability:** the repo is local only (no git remote). [TEAM: say how the code will be shared, for example a public GitHub repo or a zip file with the submission.]
- **Why tgbl-review-v2 was dropped:** now answered in Section 2.5, from the team decision log. Please check the decision-log facts there (dates, the estimates of about $25, $800 and $6,000–6,500, and the quoted messages); they come from the team's session records, not from a repo file. Two points in particular:
  - **What the round-1 estimate of about $25 covered.** The session note of 2026-11-12 says "main sweeps only, ~$25"; the $80.71 also paid for GoogleLocal pretraining (16.29 GPU-hours, 48% of round 1), the invalid uci sweep and the rerun. Section 2.5 therefore gives no ratio.
  - **What the 2026-12-02 costing covered: confirmed** from the session record (2026-12-02, 11:17 UTC). The $6,000–6,500 total covered only wiki + uci (about 110 GPU-hours, about $250), GoogleLocal (about 1,250, about $2,900) and tgbl-review-v2 (about 1,300, about $3,100). Each other TGB-Seq dataset was costed separately, on top, at "likely $10k+". "Review about 2× GoogleLocal" meant cost per run, assumed from dataset size. Review's block had fewer runs (learning-rate search and main comparison only), so the two block totals are close.
- **Check the proposal.** The round-1 handoff says the proposal committed to tgbl-review-v2 first ("This matters most"). The proposal is not in the repo, so check its wording. If it named review, add the optional sentence to the paper's datasets paragraph (Section 10.3).

## 11. Suggested paper outline

| paper section | content | report sections | tables and figures |
|---|---|---|---|
| 1. Introduction | the task; why new pairs and low-history sources are hard; the question; contributions: (i) TG-JEPA, a JEPA pretext task for temporal graphs; (ii) we evaluate SSL pretraining separately on repeated pairs, new pairs and low-history sources, including a new-pairs-only benchmark; (iii) an analysis plan fixed and committed (local git) before the final runs, with a compute-matched baseline; (iv) a clear negative result | TL;DR, 1 | – |
| 2. Related work | temporal GNNs; benchmarks and simple baselines; JEPA and predictive SSL; SSL on dynamic graphs | 13.2 | – |
| 3. Problem setup | link prediction, MRR, official negatives, groups, hypotheses | 1, 2.4, 4.1 | – |
| 4. Method | history, encoder, scorer; JEPA pretraining; CPC control; fine-tuning | 3.2–3.7 | **Paper Figure 1: method** (milestone figure, redrawn with the edits in Section 3.2) |
| 5. Experimental setup | datasets, and why these three (the "Datasets paragraph" in 10.3); setups A, A_long, B, C, D; EdgeBank; statistics and decision rule (with deviations); compute | 2.1, 2.5, 3.1, 3.8, 4.2–4.6, 5.1 | **Table 1: datasets** (`tables.tex`); setups table (3.1) |
| 6. Results | verdict; compute matching; JEPA vs CPC; frozen encoder; pair features; 10% labels with caveat | 6.1–6.7 | **Table 2: verdict** (`tables.tex`); **paper Figure 2** = report Figure 1 (`fig1_b_minus_a`); **Table 3: main test MRR** (`tables.tex`); **paper Figure 3** = report Figure 3 (`fig3_compute_matching_wiki`) |
| 7. Analysis | val vs test and time bins; collapse; published numbers | 6.8–6.10 | report Figure 7 (time bins) or Figure 6 (RankMe) if space allows |
| 8. Discussion and limitations | hypotheses (clearly marked); A_long lesson; limitations, including "H-new rests on one dataset" (the "Limitations sentence" in 10.3) | 8, 9, 2.5 ("What it does limit") | – |
| 9. Conclusion | can / cannot claim; future work | 10 | – |
| Appendix | dataset choice (candidate table, decision timeline, projected costs); hyperparameters; per-seed numbers; validation tables; GPU runs and both rounds; pair features; 10% labels; collapse; time bins | 2.5, 5, Appendices A–F | candidate-dataset table (2.5); report Figures 2, 4, 5, 6, 7, S1 |

**Main paper: suggested 3 figures and 3 tables.** The paper's figure numbers differ from this report's:

| paper figure | file |
|---|---|
| Figure 1 (method) | milestone `tgjepa_figure.pdf`, redrawn (no editable source exists; Section 3.2) |
| Figure 2 (the verdict at a glance) | `figures/fig1_b_minus_a.pdf` (report Figure 1) |
| Figure 3 (the A_long lesson) | `figures/fig3_compute_matching_wiki.pdf` (report Figure 3) |
| optional Figure 4 (all test MRRs) | `figures/fig2_main_results.pdf` (report Figure 2) |

- **Tables:** `tables.tex` (next to this file) has booktabs versions of (1) the datasets, (2) the verdict and (3) the main test MRR per setup and group, at 3 decimals, with captions. Load `\usepackage{booktabs}`.
- **Appendix figures:** `fig4_googlelocal_per_seed`, `fig5_wiki_10pct_labels` (must go with its caveat), `fig6_pretraining_rankme`, `fig7_time_bins`, `figS1_pair_features`; plus the hyperparameter table, per-seed tables and the GPU-run inventory.
- **Figure size.** Use the PDF versions in LaTeX (fonts embedded). The figures are drawn 5.5 in wide, the text width of the template used by the milestone (`cs229.sty` line 79: `textwidth=5.5in`). After tight cropping the PDFs are 4.8–5.5 in wide (`fig7_time_bins` 4.79 in, the others 5.31–5.48 in), so `\includegraphics[width=\linewidth]` shows them at 100–115% and the 6–8.5 pt text stays readable. If the final template has a different text width, change `FIG_W` in `make_figures.py` and rerun it.
- **Colours:** A dark grey, A_long light grey, B blue, C orange, D aqua; consistent across figures and readable in black and white.

---
## 12. Reproducibility

### 12.0 Source tags

Every table ends with a **Source** line. The tags mean:

| tag | file(s) |
|---|---|
| [M] | `runs/<dataset>/<setup>/seed{0..4}/metrics.json` (round 2) |
| [ST name] | `docs/stats/<name>.json` (paired statistics, round 2) |
| [V] | `docs/stats/verdict.json`, `docs/stats/verdict.md`, `docs/stats/holm_primary.json` |
| [TB name] | `docs/stats/timebins_<name>.json` |
| [FT] | `docs/final_report_tables.md` (tables generated by `scripts/collect_report.py`) |
| [FR] | `docs/final_report.md` (round-2 report; its numbers were verified, some wording is corrected here, see Appendix H.1) |
| [FD] | `docs/paper_report/figures/figure_data.json` (every plotted number and its source file) |
| [AT2] | `logs/runs/<dataset>/<setup>/seed<k>/attempt<n>.json` (round-2 attempt records) |
| [AT1] | `round1/logs/**/attempt<n>.json` (round-1 attempt records) |
| [R1] | `docs/experiment_report.md` (round-1 report) |
| [R1S] | `round1/stats/` (round-1 runs re-analysed with the round-2 statistics) |
| [H] | `HANDOFF.md` (section 4 = the pre-registered analysis plan) |
| [CFG] | `configs/base.yaml` and `configs/<dataset>.yaml` |
| [PG] | `docs/published_googlelocal.md` |
| [MS] | `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa/docs/milestone/milestone.tex` |
| [DL] | team decision log: the project's session records of the scope decisions of 2026-11-11, 2026-11-12 and 2026-12-02 (given by the team; not a repo file; Appendix H.2) |
| [DS] | `docs/paper_report/notes/scope_datasets.md` (dataset facts and quotes from the TGB and TGB-Seq papers, the TGB code and later papers, checked 2026-12-03, each with a status label) |
| [PROJ] | `docs/paper_report/notes/scope_cost.md` and `notes/scripts/scope/project.py` (output `report_out.md`, `results.json`): compute projection for the unrun datasets, made 2026-12-03 from the round-1 and round-2 logs |
| `notes/…` | `docs/paper_report/notes/method.md`, `round1.md`, `refs.md`, `scope_datasets.md`, `scope_cost.md`: the working notes behind this report (data and method checks, round-1 accounting, reference and leaderboard checks, dataset-scope facts and the compute projection, all of 2026-12-03), with their check scripts in `notes/scripts/` |

Paths are relative to the repo root `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/` unless they start with `/`.

### 12.1 Code and plan commits

All commits are in the local repo `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean` (no remote; `git -C <repo> log`).

| commit | date (PST) | what |
|---|---|---|
| `7ae4904` | 2026-11-11 | round 1: benchmark runs and wiki EdgeBank gates |
| `9874b7c` | 2026-11-11 18:54 | round 1: TGB-Seq loader; code of the wiki sweep, the invalid uci sweep, GoogleLocal pretraining, uci EdgeBank |
| `4208591` | 2026-11-12 14:29 | round 1: `use_edge_feat`, off for uci; code of the valid uci rerun |
| `373477f`, `18658eb`, `5504294` | 2026-12-02 04:33–05:07 | `HANDOFF.md` with the pre-registered analysis plan (section 4) |
| `05d730f` … `2096dae` | 2026-12-02 | round-2 bug fixes and new code (Section 5.6) |
| **`c669e8a4b895a93ae9ff4f26dc47507886a96aac`** | 2026-12-02 15:18 | **frozen round-2 code**: last commit touching `tgjepa/`, `configs/`, `pyproject.toml` and the training/EdgeBank scripts; every round-2 run used it. The launcher (`scripts/run_plan.py`, `scripts/slurm/run_plan.sbatch`) changed later (`cd40fb0`, `483792c`); the attempt records show runs launched from repo commits `80a58d8` (149 attempts) and `05880a2` (25), both with `code_commit` `c669e8a` |
| `9548c6f`, `5b1826a`, `a1571e7` | 2026-12-02 | statistics (`scripts/stats.py`), time bins (`scripts/time_bins.py`), report tools (outside the frozen code paths) |
| `dcfbacd` | 2026-12-03 02:25 | round-2 final report, stats JSONs, figures, tables |

Round-1 launcher commits (not model code): `99230d6`, `0c38932`, `b714d29`, `5715c06`.

### 12.2 How to rerun

Environment (from `README.md`; Python 3.10, CUDA 12.x):

```bash
cd /home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean
python -m venv .venv && source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .[dev]
python -m pytest -q
```

On Sherlock the environment was built inside the repo by `.cache/setup/setup_env.sh` (exact versions in `.cache/setup/freeze.txt`). Datasets download on first use into `data/`.

One seed of every round-2 setup (exact command lines from `sweeps/lean_*.json`; replace `0` by the seed, `wiki.yaml` by `uci.yaml` or `googlelocal.yaml`, and `tgbl-wiki-v2` by `tgbl-uci` or `GoogleLocal`):

```bash
# EdgeBank (gates)
python scripts/run_edgebank.py --config configs/wiki.yaml
python scripts/edgebank_tgb_reference.py --config configs/wiki.yaml --bs 1
python scripts/edgebank_tgb_reference.py --config configs/wiki.yaml --bs 200
# pretraining
python scripts/pretrain.py --config configs/wiki.yaml --seed 0 --setup-name pretrain_jepa --no-progress
python scripts/pretrain.py --config configs/wiki.yaml --seed 0 --setup-name pretrain_cpc --set pretrain.loss=infonce --no-progress
# supervised setups
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name A_scratch --no-progress
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name B_jepa_ft --init-encoder runs/tgbl-wiki-v2/pretrain_jepa/seed0/ckpt.pt --no-progress
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name C_jepa_frozen --init-encoder runs/tgbl-wiki-v2/pretrain_jepa/seed0/ckpt.pt --freeze-encoder --no-progress
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name D_cpc_ft --init-encoder runs/tgbl-wiki-v2/pretrain_cpc/seed0/ckpt.pt --no-progress
# pair features: add  --set scorer.pair_feats=true  and the suffix _pairfeats to the setup name
# compute-matched baseline (N = 59 on wiki, 47 on uci)
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name A_long --set train.epochs=59 train.min_epochs=59 --no-progress
# 10% labels (wiki): add  --set train.train_frac=0.1  and the suffix _frac10 (A, B, D)
python scripts/train_supervised.py --config configs/wiki.yaml --seed 0 --setup-name B_jepa_ft_frac10 --init-encoder runs/tgbl-wiki-v2/pretrain_jepa/seed0/ckpt.pt --set train.train_frac=0.1 --no-progress
```

The whole round 2 as Slurm jobs (from `README.md`; plans written by `python scripts/sweep_plan.py lean`, then `python scripts/sweep_plan.py lean --a-long --config configs/<x>.yaml` once a dataset's 5 B runs have finished):

```bash
sbatch --array=0-39 scripts/slurm/run_plan.sbatch --plan sweeps/lean_gates.json --plan sweeps/lean_GoogleLocal.json \
    --plan sweeps/lean_tgbl-wiki-v2.json --plan sweeps/lean_tgbl-uci.json --plan sweeps/lean_tgbl-wiki-v2_frac10.json
python scripts/run_plan.py status --plan sweeps/lean_tgbl-wiki-v2.json
```

The template `scripts/slurm/run_plan.sbatch` requests `-p owners --requeue -G 1 -C GPU_SKU:L40S --cpus-per-task=8 --mem=32G -t 1-00:00:00`. The GPU constraint was relaxed during round 2 (Section 5.6); the exact submit flags were not logged.

Statistics, tables and figures (CPU only; command forms from the scripts' docstrings; the exact command lines used for `docs/stats/` were not logged):

```bash
python scripts/stats.py --runs runs --dataset tgbl-wiki-v2 --split test --x B_jepa_ft --y A_scratch \
    --logs logs --code-commit c669e8a4b895a93ae9ff4f26dc47507886a96aac \
    --out docs/stats/tgbl-wiki-v2_test_B_jepa_ft_vs_A_scratch.json
python scripts/stats.py --holm docs/stats/tgbl-wiki-v2_test_B_jepa_ft_vs_A_scratch.json \
    docs/stats/tgbl-uci_test_B_jepa_ft_vs_A_scratch.json docs/stats/GoogleLocal_test_B_jepa_ft_vs_A_scratch.json \
    --out docs/stats/holm_primary.json
python scripts/stats.py --verdict --ba <3 B-A test JSONs> --ba-long <2 B-A_long test JSONs> --bd <3 B-D test JSONs> \
    --holm-json docs/stats/holm_primary.json --out docs/stats/verdict.json --md docs/stats/verdict.md
python scripts/time_bins.py --runs runs --dataset tgbl-wiki-v2 --split val --x B_jepa_ft --y A_scratch \
    --logs logs --code-commit c669e8a4b895a93ae9ff4f26dc47507886a96aac \
    --out docs/stats/timebins_tgbl-wiki-v2_val_B_jepa_ft_vs_A_scratch.json
python scripts/collect_report.py --runs runs --logs logs --datasets tgbl-wiki-v2 tgbl-uci GoogleLocal \
    --code-commit c669e8a4b895a93ae9ff4f26dc47507886a96aac > docs/final_report_tables.md
    # prints markdown to stdout; the file's header line "# Round-2 tables (generated)" was added by hand
python -I docs/paper_report/make_figures.py                     # all figures of this report (+ figure_data.json)
python -I docs/paper_report/make_tables.py                      # docs/paper_report/tables.tex (3 main-paper tables)
```

### 12.3 Where everything is

| what | absolute path |
|---|---|
| this report and its figures | `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/docs/paper_report/` (`report.md`, `figures/*.png` and `*.pdf`, `figures/figure_data.json`, `make_figures.py`) |
| LaTeX tables and BibTeX for the paper | `…/docs/paper_report/tables.tex` (written by `make_tables.py`), `…/docs/paper_report/references.bib` |
| working notes behind this report | `…/docs/paper_report/notes/` (`method.md`, `round1.md`, `refs.md`, `README.md`; check scripts in `scripts/method/` and `scripts/round1/`) |
| repo (code, configs, round-2 results) | `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/` |
| code | `…/tgjepa/` (`models/encoder.py`, `predictor.py`, `ssl.py`, `scorer.py`, `link_model.py`, `edgebank.py`, `time_encoding.py`; `train/pretrain.py`, `supervised.py`; `data/`; `eval/`) |
| configs | `…/configs/base.yaml`, `wiki.yaml`, `uci.yaml`, `googlelocal.yaml` |
| round-2 runs | `…/runs/<dataset>/<setup>/seed<k>/` (`metrics.json`, `config.yaml`, `rr_{val,test}.npy`, `groups_{val,test}.npz`, `ckpt.pt`; 150 checkpoints, about 12 GB) |
| round-2 logs | `…/logs/runs/…/attempt<n>.{log,json}`, `…/logs/launches/`, `…/logs/slurm/`, `…/logs/prepare/` |
| round-2 statistics | `…/docs/stats/*.json`, `…/docs/stats/verdict.md` |
| round-2 generated tables | `…/docs/final_report_tables.md` |
| round-2 report (verified numbers; some wording corrected here) | `…/docs/final_report.md` |
| pre-registered plan | `…/HANDOFF.md` section 4 |
| published GoogleLocal numbers | `…/docs/published_googlelocal.md` |
| round-1 report | `…/docs/experiment_report.md` |
| round-1 runs, logs, re-analysis | `…/round1/runs/`, `…/round1/logs/` (incl. `runs_bench/`, `runs_smoke/`, `launches/`, `tests/`, `env/`, `prepare/`), `…/round1/stats/` |
| round-1 archive | `…/reference/runs_no_ckpt_20261112-234822.tar.gz` (9.1 MB, 1,061 files; no checkpoints) and `…/reference/README.md` |
| round-2 archive | `…/archive/round2_runs_logs_no_ckpt.tar.gz` (30,555,620 bytes; 2,175 tar entries = 1,660 files + 515 directories; every `metrics.json`, `config.yaml`, `rr_*.npy`, `groups_*.npz` and attempt log/record; no checkpoints). On Sherlock it was made at `/scratch/users/maleeka/TG_JEPA/tg-jepa-lean/archive/` ([FR] section 8). |
| milestone | `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa/docs/milestone/` (`milestone.tex`, `milestone.pdf`, `reference.bib`, `tgjepa_figure.pdf`) |
| old round-2 figures (superseded by `figures/` here) | `…/docs/figures/b_minus_a_test.png`, `…/docs/figures/time_bins_b_minus_a.png` |

(`…` = `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean`)

---

## 13. References

### 13.1 Reference list

All entries below were checked on 2026-12-03 against arXiv, the publisher or proceedings page, or the leaderboard (title, authors, year, id); details in `notes/refs.md`. Entries marked "(added 2026-12-03)" were checked on arXiv or the leaderboard during the revision. BibTeX is in `references.bib` (Appendix G). Notes say what still needs care.

**Benchmarks, baselines, evaluation**
- [huang2023tgb] S. Huang, F. Poursafaei, J. Danovitch, M. Fey, W. Hu, E. Rossi, J. Leskovec, M. Bronstein, G. Rabusseau, R. Rabbany. Temporal Graph Benchmark for Machine Learning on Temporal Graphs. NeurIPS 2023 Datasets and Benchmarks. arXiv:2307.01026.
- [tgb_leaderboard_wiki] TGB leaderboard, tgbl-wiki-v2. https://tgb.complexdatalab.com/docs/leader_linkprop/ (accessed 2026-12-03).
- [poursafaei2022edgebank] F. Poursafaei, S. Huang, K. Pelrine, R. Rabbany. Towards Better Evaluation for Dynamic Link Prediction. NeurIPS 2022 Datasets and Benchmarks. arXiv:2207.10128.
- [yi2025tgbseq] L. Yi, J. Peng, Y. Zheng, F. Mo, Z. Wei, Y. Ye, Yue Zixuan, Z. Huang. TGB-Seq Benchmark: Challenging Temporal GNNs with Complex Sequential Dynamics. ICLR 2025. arXiv:2502.02975. *Notes:* the milestone bib has only "Yi, Lu and others"; use all 8 authors. The 7th author is printed "Yue Zixuan" on arXiv and ICLR; keep it verbatim. Quote Table 3 from **v2** (it has both EdgeBank 1.96 and SGNN-HN 62.88); `references.bib` notes this.
- [tgbseq_leaderboard] TGB-Seq leaderboard. https://tgb-seq.github.io/leaderboard/ (accessed 2026-12-03).
- [rossi2020tgn] E. Rossi, B. Chamberlain, F. Frasca, D. Eynard, F. Monti, M. Bronstein. Temporal Graph Networks for Deep Learning on Dynamic Graphs. arXiv:2006.10637, 2020 (ICML 2020 GRL+ workshop).
- [yu2023dygformer] L. Yu, L. Sun, B. Du, W. Lv. Towards Better Dynamic Graph Learning: New Architecture and Unified Library. NeurIPS 2023. arXiv:2303.13047. (DyGFormer; DyGLib time encoder and MergeLayer.)
- [kumar2019jodie] S. Kumar, X. Zhang, J. Leskovec. Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks. KDD 2019, pp. 1269–1278. (JODIE; also the source of the Wikipedia data.)
- [trivedi2019dyrep] R. Trivedi, M. Farajtabar, P. Biswal, H. Zha. DyRep: Learning Representations over Dynamic Graphs. ICLR 2019.
- [xu2020tgat] D. Xu, C. Ruan, E. Korpeoglu, S. Kumar, K. Achan. Inductive Representation Learning on Temporal Graphs. ICLR 2020. arXiv:2002.07962.
- [wang2021cawn] Y. Wang, Y.-Y. Chang, Y. Liu, J. Leskovec, P. Li. Inductive Representation Learning in Temporal Networks via Causal Anonymous Walks. ICLR 2021. arXiv:2101.05974.
- [wang2021tcl] L. Wang et al. TCL: Transformer-based Dynamic Graph Modelling via Contrastive Learning. arXiv:2105.07944, 2021.
- [cong2023graphmixer] W. Cong, S. Zhang, J. Kang, B. Yuan, H. Wu, X. Zhou, H. Tong, M. Mahdavi. Do We Really Need Complicated Model Architectures For Temporal Networks? ICLR 2023. arXiv:2302.11636. (Fixed cosine time encoding.)
- [pan2020sgnnhn] Z. Pan, F. Cai, W. Chen, H. Chen, M. de Rijke. Star Graph Neural Networks for Session-based Recommendation. CIKM 2020, pp. 1195–1204.
- [qarkaxhija2026smoothed] L. Qarkaxhija, I. Scholtes. Do Temporal Link Predictors Need Learned Memory? A Smoothed-Count Baseline with a Handful of Parameters. arXiv:2609.35364, 2026. *Note:* round 1's report truncates the title.
- [huang2025tgtalker] S. Huang, A. Parviz, E. Kondrup, Z. Yang, Z. Ding, M. Bronstein, R. Rabbany, G. Rabusseau. Are Large Language Models Good Temporal Graph Learners? arXiv:2506.05393, 2025.
- [cornell2025heuristics] F. Cornell, O. Smirnov, G. Zarzar Gandler, L. Cao. On the Power of Heuristics in Temporal Graphs. arXiv:2502.04910, 2025.
- [kondrup2025base3] E. Kondrup. Base3: a simple interpolation-based ensemble method for robust dynamic link prediction. arXiv:2506.12764, 2025.
- [daniluk2023poptrack] M. Daniluk, J. Dąbrowski. Temporal graph models fail to capture global temporal dynamics. arXiv:2309.15730 (v3 read), 2023; no venue listed. (PopTrack; cited only in Section 2.5. Added 2026-12-03; not in `references.bib`, because the suggested paper text in Section 10.3 does not cite it. Add it there if the paper uses the popularity argument.)
- [lu2024tpnet] X. Lu, L. Sun, T. Zhu, W. Lv. Improving Temporal Link Prediction via Temporal Walk Matrix Projection. NeurIPS 2024. arXiv:2410.04013. (TPNet; added 2026-12-03.)
- [zhang2024tncn] X. Zhang, Y. Wang, X. Wang, M. Zhang. Efficient Neural Common Neighbor for Temporal Graph Link Prediction. arXiv:2406.07926, 2024 (v2 December 2025; no venue listed on arXiv). (TNCN; added 2026-12-03.)
- [wu2026trace] K. Wu. TRACE (per-timestamp), TGB leaderboard entry for tgbl-wiki-v2, dated Nov. 13, 2026, with a technical report at https://github.com/KenWuqianghao/trace-tgb/blob/main/report/TRACE-report.pdf. *Note:* not a peer-reviewed paper and the report itself was not read; cite the leaderboard, or drop the TRACE row from tables meant for the paper. (Added 2026-12-03.)

**Self-supervised learning**
- [assran2023ijepa] M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, M. Rabbat, Y. LeCun, N. Ballas. Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. **CVPR 2023**, pp. 15619–15629. arXiv:2301.08243. *Note:* arXiv's comment wrongly says ICCV; cite CVPR.
- [oord2018cpc] A. van den Oord, Y. Li, O. Vinyals. Representation Learning with Contrastive Predictive Coding. arXiv:1807.03748, 2018.
- [grill2020byol] J.-B. Grill et al. Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning. NeurIPS 2020. arXiv:2006.07733. (Our EMA schedule, Section 3.5 here, is exactly BYOL's, from their Sec. 3.3.)
- [garrido2023rankme] Q. Garrido, R. Balestriero, L. Najman, Y. LeCun. RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank. ICML 2023, PMLR 202, pp. 10929–10974.
- [bardes2022vicreg] A. Bardes, J. Ponce, Y. LeCun. VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. ICLR 2022.
- [caron2021dino] M. Caron et al. Emerging Properties in Self-Supervised Vision Transformers. ICCV 2021. (Pages differ between sources; leave them out.)
- [he2022mae] K. He, X. Chen, S. Xie, Y. Li, P. Dollár, R. Girshick. Masked Autoencoders Are Scalable Vision Learners. CVPR 2022, pp. 16000–16009.
- [skenderi2023graphjepa] G. Skenderi, H. Li, J. Tang, M. Cristani. Graph-level Representation Learning with Joint-Embedding Predictive Architectures. arXiv:2309.16014 (accepted in TMLR; the TMLR year is unverified).
- [ma2026tgpm] Y. Ma, Z. Wang, W. Sun, Y. Ye. Temporal Graph Pattern Machine. arXiv:2601.22454, 2026 (GFM @ ICML Workshop, oral).
- [zhang2026sgjepa] H. Zhang, Y. Zhu, H. Zhong, L. Chen, Z. Zheng. Scalable and Efficient Joint Spiking Embedding Predictive Architecture for Large-Scale Dynamic Graphs. arXiv:2607.18412, 2026. (Mainly node classification.)
- [dygwm2026] B. Li, Y. Yang, Y. Huang, S. Liu, D. Lemphers, S. E. Rodriguez Gomez, L. Borgnolo, C. Wang, X. Zheng. Dynamic Graph World Modelling: Learning Future Dynamics from Temporal Context. arXiv:2610.19364, 2026. *Note:* 9 authors; the milestone bib list is incomplete. Closest prior idea to ours.
- [tian2021ddgcl] S. Tian, R. Wu, L. Shi, L. Zhu, T. Xiong. Self-supervised Representation Learning on Dynamic Graphs. CIKM 2021, pp. 1814–1823.
- [alomrani2023dyg2vec] M. A. Alomrani, M. Biparva, Y. Zhang, M. Coates. DyG2Vec: Efficient Representation Learning for Dynamic Graphs. TMLR 2023. arXiv:2210.16906.
- [bei2024cpdg] Y. Bei, H. Xu, S. Zhou, H. Chi, H. Wang, M. Zhang, Z. Li, J. Bu. CPDG: A Contrastive Pre-Training Method for Dynamic Graph Neural Networks. arXiv:2307.02813, 2023; ICDE 2024, pp. 1199–1212 according to DBLP (the DBLP page itself was not opened). (Added 2026-12-03.)
- [chen2021ptdgnn] K.-J. Chen, J. Zhang, L. Jiang, Y. Wang, Y. Dai. Pre-Training on Dynamic Graph Neural Networks. arXiv:2102.12380, 2021. *Note:* a later journal version (Neurocomputing, 2022) is reported by secondary sites with a different author order; unverified, so cite the arXiv version. (Added 2026-12-03.)

**Statistics, data, architecture**
- [holm1979] S. Holm. A Simple Sequentially Rejective Multiple Test Procedure. Scandinavian Journal of Statistics 6(2):65–70, 1979.
- [politis1992circular] D. N. Politis, J. P. Romano. A circular block-resampling procedure for stationary data. In R. LePage, L. Billard (eds.), Exploring the Limits of Bootstrap, Wiley, 1992, pp. 263–270. *Note:* details verified through the reference list of Politis & White (2004), not the book itself.
- [panzarasa2009uci] P. Panzarasa, T. Opsahl, K. M. Carley. Patterns and dynamics of users' behavior and interaction: Network analysis of an online community. JASIST 60(5):911–932, 2009. *Note:* the standard source of the UC Irvine messages data; that py-tgb's tgbl-uci comes from it is not stated in the py-tgb docs we read.
- [vaswani2017attention] A. Vaswani et al. Attention Is All You Need. arXiv:1706.03762, 2017 (NeurIPS 2017 venue not re-checked).
- [loshchilov2019adamw] I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. ICLR 2019. arXiv:1711.05101.
- [kingma2015adam] D. P. Kingma, J. Ba. Adam: A Method for Stochastic Optimization. ICLR 2015. arXiv:1412.6980. (The supervised optimiser; added 2026-12-03.)
- For GoogleLocal's origin, cite TGB-Seq (it cites Li et al. 2022 and Yan et al. 2023 as the source).
- Do **not** use [huang2024utg] (UTG) numbers for uci: its UCI is a different, discrete-time version.

### 13.2 Related work, in one paragraph per theme (verified sources only)

- **Temporal link prediction models.** Memory models (JODIE, DyRep, TGN) keep a per-node state updated by events. TGAT introduced functional time encoding; CAWN and TCL use walks and Transformers. GraphMixer showed that an MLP-mixer with a fixed cosine time encoding is competitive. DyGFormer encodes each node's recent interactions with a Transformer and adds neighbour co-occurrence features. Our encoder is a per-node Transformer over the 32 most recent events (DyGLib time encoding and MLP merge scorer) without the co-occurrence signal; our pair features add it back.
- **Benchmarks and evaluation.** EdgeBank and harder historical/inductive negatives showed that random-negative evaluation overstates progress. TGB fixed datasets, negatives and MRR with public leaderboards. TGB-Seq built datasets with few or no repeated edges (GoogleLocal: none), where most temporal GNNs drop sharply and a sequential recommender (SGNN-HN) is best.
- **Simple baselines are strong.** Recency and popularity heuristics (Cornell et al. 2025), the Base3 ensemble (Kondrup 2025) and a 9–13-parameter smoothed-count model (Qarkaxhija & Scholtes 2026) match or beat learned models on many TGB and TGB-Seq datasets. This fits our pair-feature result.
- **Predictive and joint-embedding SSL.** CPC predicts future latents with a contrastive InfoNCE loss. BYOL predicts an EMA target network's embedding without negatives. I-JEPA predicts EMA-target embeddings of masked image blocks from a context block, and argues that predicting in embedding space (rather than pixels, as in MAE) gives more semantic features; DINO is a related self-distillation method. Graph-JEPA brings JEPA to graph-level tasks. TG-JEPA applies the recipe to time: predict the target-encoder embedding of a node's j-th future partner from its past.
- **SSL on dynamic graphs.** PT-DGNN pretrains dynamic GNNs with a dynamic attributed-graph generation task, and CPDG with contrastive pretraining over sampled structural-temporal subgraphs. DDGCL contrasts nearby temporal views of a node. DyG2Vec uses a non-contrastive joint-embedding objective and evaluates on future link prediction. Recent work moves toward predictive pretraining: TGPM (masked-token and next-time prediction), SG-JEPA (JEPA with spiking encoders, mainly node classification) and DyG-WM (predicts future node and relation representations). Of the works whose abstracts we read (DDGCL, DyG2Vec, TGPM, SG-JEPA, DyG-WM; full text for Qarkaxhija & Scholtes), none reports results split by new vs repeated pairs or low-history sources. CPDG and PT-DGNN were not checked for this.
- **Collapse diagnostics and statistics.** RankMe is a label-free effective-rank measure for joint-embedding SSL. VICReg's variance term is the standard anti-collapse regulariser (our unused fallback). We use Holm's step-down correction and a circular block bootstrap (Politis & Romano) next to per-seed t-intervals.

---

## Appendix A. Glossary

| term | meaning |
|---|---|
| event | one timestamped interaction (u, v, t): source u, destination v, time t |
| TGB / TGB-Seq | Temporal Graph Benchmark (Huang et al. 2023) and its sequel with few or no repeated pairs (Yi et al. 2025); py-tgb is TGB's Python package |
| wiki / uci | tgbl-wiki-v2 / tgbl-uci, two TGB datasets |
| round 1 / round 2 | the Modal runs of November 2026 (superseded) / the Sherlock runs of December 2026 (all final numbers) |
| pre-registered | the hypotheses, tests and decision rules were committed (`HANDOFF.md` section 4, local git) before the round-2 runs started |
| overall | all events of a split |
| temporal graph | a stream of events in time order |
| future link prediction | given u and t, rank the true v above wrong candidates |
| official negatives | the fixed wrong candidates a benchmark provides for each val/test event (999 on wiki, 1,000 on uci, 100 on GoogleLocal) |
| rank, reciprocal rank (RR) | rank = 1 + negatives scored above v + 0.5 × ties; RR = 1/rank |
| MRR | mean reciprocal rank over a split or group; higher is better, 1 is perfect |
| repeated pair | the pair (u, v) had an event strictly before t |
| new pair | not repeated |
| surprise index (TGB) | share of test edges not seen in training; TGB's measure of how many test pairs are new (Section 2.5) |
| repeat ratio (TGB-Seq) | share of all edges whose (source, destination) pair occurred earlier (Section 2.5) |
| lean design | the GoogleLocal round-2 design (pretrain_jepa, pretrain_cpc, A, B, D × 5 seeds), used to project the cost of unrun datasets (Section 2.5) |
| low-history source | the source u has fewer than 5 events strictly before t |
| history | a node's 32 most recent events strictly before the query time |
| self-ID | a learned embedding of the node itself; our encoder does not use one |
| setup A | supervised training from scratch |
| setup A_long | A trained for exactly N epochs (59 wiki, 47 uci): the compute-matched baseline |
| setup B | JEPA pretraining, then fine-tune everything |
| setup C | JEPA pretraining, frozen encoder, train only the scorer |
| setup D | CPC (InfoNCE) pretraining, then fine-tune everything |
| `_pairfeats` / pf | the setup with 3 pair co-occurrence counts added to the scorer |
| `_frac10` | the setup trained on 10% of the supervised positives (wiki) |
| JEPA | joint-embedding predictive architecture: predict the embedding (not the raw data) of a target from a context |
| context encoder f_θ | the encoder being trained; it is the one fine-tuned later |
| target encoder f_ξ | a slowly updated copy of f_θ that produces the targets |
| EMA | exponential moving average: ξ ← m·ξ + (1 − m)·θ after every step |
| stop-gradient | no gradient flows into the target |
| predictor g_φ | a small network that maps context tokens and a horizon query to the predicted embedding |
| horizon j | which future event to predict: the anchor's 1st, 2nd, 4th or 8th event at or after t |
| anchor | a (node, time) pair used as a pretraining example; each training event gives two |
| CPC / InfoNCE | contrastive loss: pick the true target among the other targets in the batch |
| collapse | embeddings become (nearly) identical or use only a few directions |
| RankMe | effective rank of an embedding matrix (1 to 172 here); low means collapse |
| EdgeBank ∞ / tw | memorisation baseline: score 1 if the pair occurred before (∞) or recently (tw = time window) |
| strict time | a model or EdgeBank sees every event with time < t |
| TGB protocol (batch 200) | memory is updated once per batch of 200 events, as on the TGB leaderboard |
| epoch | one pass over the training events |
| patience | stop after this many epochs (5) without a better validation MRR |
| selection subsample | the fixed 2,000 val events used for early stopping |
| val outside the subsample | val events not in the selection subsample |
| per-seed t-interval | 95% interval of the mean over seeds of the paired difference (4 degrees of freedom) |
| block bootstrap | resampling blocks of 500 consecutive test events to get an interval that respects correlation in time |
| both intervals | the t-interval and the bootstrap interval must agree |
| Holm correction | adjusts p-values when testing several hypotheses at once |
| guard | the pre-registered condition that B must not lose more than 0.01 on repeated pairs |
| compute matching | comparing B with a baseline that had as many encoder gradient steps (A_long) |
| primary / secondary / exploratory | the 6 pre-registered tests / other planned comparisons (no correction) / everything else |
| time bins | 10 groups of equal size by event time |
| GPU-hour | one GPU used for one hour |
| preemption | the cluster stops a low-priority job to free its GPU; our runs then resumed |
| half-width | half the length of a 95% interval: x ± h means [x − h, x + h] |
| label | the result of one primary test under the fixed rule in Section 4.4: supported / not robust / worse / no effect / inconclusive |
| fine-tune / frozen | the pretrained encoder keeps training / stays fixed while only the scorer trains |
| t[lo, hi] / boot[lo, hi] | the per-seed t-interval / the block-bootstrap interval |

## Appendix B. Full hyperparameters

All from `configs/base.yaml` (line numbers at commit `c669e8a`). Nothing was tuned. Per-dataset overrides: `uci.yaml` sets `use_edge_feat: false`; `wiki.yaml` and `googlelocal.yaml` set only the dataset. Unknown keys are errors.

| key | value | line |
|---|---|---|
| seed | 0 (runs use 0–4) | 6 |
| deterministic | false | 8 |
| use_edge_feat | true (uci: false) | 9 |
| init_encoder / init_encoder_key | null / encoder | 12–13 |
| freeze_encoder | false (C: true) | 14 |
| allow_incomplete_pretrain | false | 15 |
| model.d | 172 | 18 |
| model.num_layers | 2 | 19 |
| model.num_heads | 4 (head dim 43) | 20 |
| model.dropout | 0.1 | 21 |
| model.L (history length) | 32 | 22 |
| model.d_time | 100 | 23 |
| model.time_trainable | false | 24 |
| model.id_dim | 172 | 25 |
| model.role_dim | 8 | 26 |
| model.use_self_id | false | 27 |
| encoder feed-forward width | 4d = 688 (hard-coded, `encoder.py:55`) | – |
| scorer.hidden | 172 | 30 |
| scorer.pair_feats | false (`*_pairfeats`: true) | 31 |
| train.lr | 1e-4 (Adam, constant) | 34 |
| train.weight_decay | 0.0 | 35 |
| train.batch_size | 200 (1 negative each) | 36 |
| train.epochs | 50 (A_long: 59 wiki / 47 uci) | 37 |
| train.patience | 5 | 38 |
| train.min_epochs | null (A_long: N) | 39 |
| train.val_max_events | 2000 | 40 |
| train.amp | true | 41 |
| train.grad_clip | null | 42 |
| train.max_minutes | null | 43 |
| train.train_frac | null (frac10: 0.1) | 44 |
| train.train_frac_seed | 0 | 46 |
| eval.batch_events | 100 | 49 |
| eval.eval_chunk / eval.pair_chunk | 16384 / 32768 | 50–51 |
| eval.amp | true | 52 |
| eval.subsample_seed | 0 | 53 |
| groups.low_history_threshold | 5 | 56 |
| pretrain.loss | cosine (D: infonce) | 60 |
| pretrain.horizons | [1, 2, 4, 8] | 61 |
| pretrain.epochs | 30 | 62 |
| pretrain.batch_size | 200 events (400 anchors) | 63 |
| pretrain.lr | 1e-4 (AdamW; 1 warm-up epoch, then cosine to 0) | 64 |
| pretrain.warmup_epochs | 1 | 65 |
| pretrain.weight_decay | 0.01 | 66 |
| pretrain.ema_start | 0.996 (cosine to 1.0) | 67 |
| pretrain.temperature | 0.1 (InfoNCE only) | 68 |
| pretrain.var_weight | 0.0 | 69 |
| pretrain.grad_clip | null | 70 |
| pretrain.amp | true | 71 |
| pretrain.max_minutes | null | 72 |
| pretrain.probe_size / probe_seed | 4096 / 0 | 73–74 |
| predictor.type | transformer | 77 |
| predictor.d_pred | 96 | 78 |
| predictor.n_layers | 2 | 79 |
| predictor.n_heads | 4 (feed-forward 384) | 80 |
| predictor.dropout | 0.0 | 81 |
| edgebank.time_window_ratio | 0.15 | 84 |

Derived values:

| | wiki | uci | GoogleLocal |
|---|---|---|---|
| steps per epoch (pretraining and full-label training) | 552 | 210 | 9,015 |
| pretraining steps (30 epochs) | 16,560 | 6,300 | 270,450 |
| warm-up steps | 552 | 210 | 9,015 |
| A_long N | 59 | 47 | not run |
| edge-feature width seen by the encoder | 172 | 0 | 0 |
| encoder input width (172 + edge + 100 + 8) | 452 | 280 | 280 |
| official negatives per event | 999 (998 for 2 events) | 1,000 | 100 |
| training-negative id range | 8,227–9,226 | 1,901–3,798 | 1–267,336 |
| EdgeBank time window | 279,397.8 s (3.23 days) | 575,217.45 s (6.66 days) | 107,279,502.15 s (1,241.7 days) |
| steps per epoch at 10% labels | 56 | – | – |

## Appendix C. Per-seed numbers (round 2, test)

**C.1 B − A per seed**

| dataset | group | s0 | s1 | s2 | s3 | s4 | mean | seeds > 0 |
|---|---|---|---|---|---|---|---|---|
| wiki | overall | +0.0455 | +0.0443 | +0.0556 | +0.0576 | +0.0485 | +0.0503 | 5 |
| wiki | repeated | +0.0513 | +0.0525 | +0.0623 | +0.0668 | +0.0556 | +0.0577 | 5 |
| wiki | new | −0.0019 | −0.0235 | −0.0003 | −0.0191 | −0.0095 | −0.0109 | 0 |
| wiki | low-history | +0.0250 | +0.0194 | +0.0414 | +0.0055 | +0.0254 | +0.0233 | 5 |
| uci | overall | +0.0110 | −0.0139 | −0.0010 | −0.0023 | −0.0098 | −0.0032 | 1 |
| uci | repeated | +0.0139 | −0.0161 | +0.0006 | −0.0039 | −0.0178 | −0.0047 | 2 |
| uci | new | +0.0040 | −0.0085 | −0.0050 | +0.0017 | +0.0099 | +0.0004 | 3 |
| uci | low-history | −0.0071 | −0.0092 | −0.0189 | −0.0023 | −0.0002 | −0.0075 | 0 |
| GoogleLocal | overall = new | −0.0035 | −0.0113 | −0.0362 | −0.0261 | −0.0288 | −0.0212 | 0 |
| GoogleLocal | low-history | +0.0183 | +0.0276 | −0.0310 | −0.0145 | −0.0126 | −0.0025 | 2 |

**C.2 B − A_long per seed** (uci seeds 1–4 equal B − A because A_long = A there)

| dataset | group | s0 | s1 | s2 | s3 | s4 | mean |
|---|---|---|---|---|---|---|---|
| wiki | overall | +0.0057 | +0.0093 | +0.0040 | +0.0210 | +0.0243 | +0.0129 |
| wiki | repeated | +0.0053 | +0.0100 | +0.0020 | +0.0237 | +0.0261 | +0.0134 |
| wiki | new | +0.0093 | +0.0036 | +0.0203 | −0.0009 | +0.0097 | +0.0084 |
| wiki | low-history | +0.0089 | +0.0164 | +0.0147 | +0.0098 | +0.0120 | +0.0124 |
| uci | overall | +0.0178 | −0.0139 | −0.0010 | −0.0023 | −0.0098 | −0.0019 |
| uci | new | +0.0122 | −0.0085 | −0.0050 | +0.0017 | +0.0099 | +0.0020 |
| uci | low-history | +0.0009 | −0.0092 | −0.0189 | −0.0023 | −0.0002 | −0.0059 |

**C.3 Test MRR per seed (overall / new / low-history)**

| dataset | setup | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|---|
| wiki | A | 0.4342 / 0.1027 / 0.2393 | 0.4467 / 0.0913 / 0.2395 | 0.4385 / 0.0923 / 0.2215 | 0.4424 / 0.1023 / 0.2561 | 0.4543 / 0.0964 / 0.2470 |
| wiki | A_long | 0.4740 / 0.0916 / 0.2554 | 0.4816 / 0.0642 / 0.2426 | 0.4901 / 0.0717 / 0.2482 | 0.4790 / 0.0840 / 0.2518 | 0.4785 / 0.0772 / 0.2603 |
| wiki | B | 0.4797 / 0.1008 / 0.2644 | 0.4910 / 0.0678 / 0.2589 | 0.4941 / 0.0920 / 0.2629 | 0.5000 / 0.0831 / 0.2616 | 0.5028 / 0.0869 / 0.2724 |
| wiki | D | 0.5056 / 0.0862 / 0.2777 | 0.4884 / 0.1045 / 0.2811 | 0.4934 / 0.0933 / 0.2741 | 0.4752 / 0.0949 / 0.2642 | 0.4481 / 0.0907 / 0.2477 |
| uci | A | 0.2340 / 0.0851 / 0.1769 | 0.2322 / 0.0850 / 0.1666 | 0.2180 / 0.0751 / 0.1818 | 0.2342 / 0.0838 / 0.1693 | 0.2318 / 0.0784 / 0.1747 |
| uci | B | 0.2450 / 0.0892 / 0.1698 | 0.2183 / 0.0765 / 0.1574 | 0.2170 / 0.0700 / 0.1629 | 0.2319 / 0.0855 / 0.1670 | 0.2220 / 0.0883 / 0.1745 |
| uci | D | 0.2311 / 0.0851 / 0.1727 | 0.2008 / 0.0683 / 0.1448 | 0.2107 / 0.0656 / 0.1581 | 0.2187 / 0.0784 / 0.1519 | 0.2259 / 0.0828 / 0.1643 |
| GoogleLocal | A | 0.4097 / = / 0.2546 | 0.4135 / = / 0.2538 | 0.4354 / = / 0.2968 | 0.4231 / = / 0.2802 | 0.4260 / = / 0.2754 |
| GoogleLocal | B | 0.4062 / = / 0.2729 | 0.4022 / = / 0.2813 | 0.3992 / = / 0.2658 | 0.3970 / = / 0.2657 | 0.3972 / = / 0.2628 |
| GoogleLocal | D | 0.4397 / = / 0.3084 | 0.4369 / = / 0.3089 | 0.4427 / = / 0.3222 | 0.4360 / = / 0.3024 | 0.4310 / = / 0.2885 |

("=" : on GoogleLocal, new equals overall.)

**C.4 GoogleLocal: best epochs and per-seed differences**

| seed | A: best epoch / epochs run | B: best epoch / epochs run | D: best epoch / epochs run | A best − B best | B − A (new) | D − A (new / low-history) | B − D (new / low-history) |
|---|---|---|---|---|---|---|---|
| 0 | 35 / 40 | 36 / 41 | 20 / 25 | −1 | −0.0035 | +0.0300 / +0.0538 | −0.0335 / −0.0355 |
| 1 | 28 / 33 | 41 / 46 | 22 / 27 | −13 | −0.0113 | +0.0234 / +0.0551 | −0.0347 / −0.0276 |
| 2 | 50 / 50 | 31 / 36 | 25 / 30 | +19 | −0.0362 | +0.0073 / +0.0254 | −0.0435 / −0.0563 |
| 3 | 47 / 50 | 25 / 30 | 16 / 21 | +22 | −0.0261 | +0.0129 / +0.0222 | −0.0390 / −0.0367 |
| 4 | 37 / 42 | 33 / 38 | 9 / 14 | +4 | −0.0288 | +0.0050 / +0.0131 | −0.0339 / −0.0257 |

- Correlations (n = 5, exploratory): r(A best − B best, B − A new) = −0.734 (p = 0.158); r(A best, B − A new) = −0.763 (p = 0.134); r(A best − B best, B − A low-history) = −0.888 (p = 0.044).
- Selection-subsample val MRR at the best epoch: A 0.4563 / 0.4531 / 0.4762 / 0.4772 / 0.4707; B 0.4601 / 0.4492 / 0.4444 / 0.4467 / 0.4379; D 0.4830 / 0.4767 / 0.4861 / 0.4696 / 0.4748.

**C.5 Wiki at 10% labels**

| seed | A_frac10: best epoch / epochs run (gradient steps) / test MRR | B_frac10: best epoch / epochs run / test MRR | D_frac10: best epoch / epochs run / test MRR |
|---|---|---|---|
| 0 | 4 / 9 (504) / 0.1962 | 50 / 50 / 0.3253 | 46 / 50 / 0.3222 |
| 1 | 3 / 8 (448) / 0.1969 | 48 / 50 / 0.3404 | 50 / 50 / 0.3294 |
| 2 | 3 / 8 (448) / 0.1948 | 46 / 50 / 0.3275 | 49 / 50 / 0.3200 |
| 3 | 3 / 8 (448) / 0.1978 | 50 / 50 / 0.3403 | 49 / 50 / 0.2863 |
| 4 | 5 / 10 (560) / 0.1956 | 47 / 50 / 0.3516 | 3 / 8 / 0.1926 (stayed on the plateau) |

- B_frac10 and D_frac10 seeds 0–3 ran 2,800 steps (50 × 56).
- Per-seed B_frac10 − A_frac10: overall +0.1291, +0.1435, +0.1327, +0.1425, +0.1560; new −0.0294, −0.0410, −0.0183, −0.0276, −0.0300.
- Best selection-subsample val MRR of A_frac10 per seed: 0.191, 0.183, 0.182, 0.186, 0.185.

Source for Appendix C: [M] (unrounded values, differences computed before rounding); correlations computed from these values.

## Appendix D. Validation results (round 2)

Validation is used only for early stopping and diagnostics. These tables use the val events **outside** the 2,000-event selection subsample. Tables over all val events are in `docs/final_report_tables.md`; they differ little.

**D.1 wiki val, outside the subsample** (21,621 events; 19,646 repeated, 1,975 new, 2,146 low-history)

| setup | overall | repeated | new | low-history |
|---|---|---|---|---|
| A | 0.4731 ± 0.0099 | 0.5132 ± 0.0105 | 0.0736 ± 0.0081 | 0.2242 ± 0.0133 |
| A_long | 0.5331 ± 0.0193 | 0.5798 ± 0.0215 | 0.0686 ± 0.0042 | 0.2602 ± 0.0094 |
| B | 0.5620 ± 0.0175 | 0.6108 ± 0.0195 | 0.0759 ± 0.0032 | 0.2829 ± 0.0125 |
| C | 0.5305 ± 0.0109 | 0.5780 ± 0.0115 | 0.0588 ± 0.0061 | 0.2590 ± 0.0160 |
| D | 0.5289 ± 0.0329 | 0.5745 ± 0.0364 | 0.0756 ± 0.0038 | 0.2714 ± 0.0229 |
| A_pf | 0.8190 ± 0.0025 | 0.8955 ± 0.0028 | 0.0575 ± 0.0052 | 0.4443 ± 0.0309 |
| B_pf | 0.8171 ± 0.0025 | 0.8932 ± 0.0027 | 0.0596 ± 0.0034 | 0.4376 ± 0.0178 |
| C_pf | 0.7916 ± 0.0004 | 0.8673 ± 0.0007 | 0.0381 ± 0.0048 | 0.5100 ± 0.0027 |
| D_pf | 0.8186 ± 0.0013 | 0.8950 ± 0.0013 | 0.0589 ± 0.0034 | 0.4428 ± 0.0235 |
| A_frac10 | 0.1901 ± 0.0020 | 0.2047 ± 0.0022 | 0.0451 ± 0.0028 | 0.0934 ± 0.0054 |
| B_frac10 | 0.3740 ± 0.0140 | 0.4079 ± 0.0154 | 0.0374 ± 0.0075 | 0.1421 ± 0.0104 |
| D_frac10 | 0.3089 ± 0.0914 | 0.3366 ± 0.1009 | 0.0333 ± 0.0074 | 0.1276 ± 0.0296 |

EdgeBank on all wiki val events: ∞ 0.5613 / tw 0.6660 overall; repeated 0.6178 / 0.7331; new 0.0020 / 0.0020; low-history 0.4740 / 0.4292.

**D.2 uci val, outside the subsample** (6,975 events; 4,354 repeated, 2,621 new, 577 low-history)

| setup | overall | repeated | new | low-history |
|---|---|---|---|---|
| A | 0.2039 ± 0.0036 | 0.2786 ± 0.0051 | 0.0798 ± 0.0030 | 0.1106 ± 0.0075 |
| A_long | 0.2047 ± 0.0039 | 0.2793 ± 0.0057 | 0.0807 ± 0.0021 | 0.1130 ± 0.0077 |
| B | 0.2099 ± 0.0054 | 0.2864 ± 0.0068 | 0.0828 ± 0.0034 | 0.1097 ± 0.0018 |
| C | 0.1382 ± 0.0121 | 0.1787 ± 0.0175 | 0.0708 ± 0.0057 | 0.0601 ± 0.0081 |
| D | 0.2079 ± 0.0087 | 0.2822 ± 0.0117 | 0.0846 ± 0.0039 | 0.1128 ± 0.0082 |
| A_pf | 0.3690 ± 0.0039 | 0.5652 ± 0.0049 | 0.0431 ± 0.0029 | 0.2170 ± 0.0098 |
| B_pf | 0.3713 ± 0.0015 | 0.5676 ± 0.0024 | 0.0452 ± 0.0021 | 0.2114 ± 0.0126 |
| C_pf | 0.3335 ± 0.0040 | 0.5196 ± 0.0074 | 0.0245 ± 0.0026 | 0.2476 ± 0.0188 |
| D_pf | 0.3683 ± 0.0024 | 0.5632 ± 0.0042 | 0.0446 ± 0.0027 | 0.2046 ± 0.0126 |

EdgeBank on all uci val events: ∞ 0.1143 / tw 0.2300 overall; repeated 0.1810 / 0.3654; new 0.0019 / 0.0020; low-history 0.2379 / 0.2288.

**D.3 GoogleLocal val** (all new pairs)

| setup | all val (67,588): overall / low-history (8,460) | outside the subsample (65,588): overall / low-history (8,213) |
|---|---|---|
| A | 0.4618 ± 0.0123 / 0.2986 ± 0.0233 | 0.4617 ± 0.0123 / 0.2991 ± 0.0232 |
| B | 0.4445 ± 0.0051 / 0.2981 ± 0.0092 | 0.4444 ± 0.0050 / 0.2984 ± 0.0089 |
| D | 0.4773 ± 0.0057 / 0.3354 ± 0.0150 | 0.4772 ± 0.0056 / 0.3358 ± 0.0151 |
| EdgeBank | 0.0196 | 0.0196 |

**D.4 Paired differences on val (outside the subsample)**

| dataset | X − Y | overall | new | low-history |
|---|---|---|---|---|
| wiki | B − A | **+0.0889** t[+0.0697, +0.1081] boot[+0.0770, +0.1003] | +0.0022 t[−0.0055, +0.0100] boot[−0.0031, +0.0078] | **+0.0587** t[+0.0441, +0.0732] boot[+0.0470, +0.0698] |
| wiki | B − A_long | **+0.0288** t[+0.0012, +0.0564] boot[+0.0226, +0.0348] | **+0.0073** t[+0.0026, +0.0119] boot[+0.0032, +0.0114] | **+0.0227** t[+0.0117, +0.0337] boot[+0.0146, +0.0308] |
| wiki | B − D | +0.0330 t[−0.0137, +0.0797] boot[+0.0291, +0.0371] | +0.0003 t[−0.0062, +0.0068] boot[−0.0036, +0.0043] | +0.0115 t[−0.0193, +0.0423] boot[+0.0056, +0.0173] |
| wiki | D − A | **+0.0559** t[+0.0185, +0.0932] boot[+0.0453, +0.0660] | +0.0019 t[−0.0085, +0.0123] boot[−0.0029, +0.0069] | **+0.0471** t[+0.0178, +0.0765] boot[+0.0368, +0.0568] |
| wiki | C − A | **+0.0575** t[+0.0483, +0.0667] boot[+0.0414, +0.0738] | **−0.0148** t[−0.0173, −0.0124] boot[−0.0243, −0.0052] | **+0.0348** t[+0.0176, +0.0520] boot[+0.0113, +0.0592] |
| wiki | B_frac10 − A_frac10 | **+0.1839** t[+0.1686, +0.1993] boot[+0.1682, +0.1983] | **−0.0077** t[−0.0141, −0.0013] boot[−0.0149, −0.0010] | **+0.0487** t[+0.0409, +0.0565] boot[+0.0321, +0.0625] |
| uci | B − A | +0.0060 t[−0.0023, +0.0142] boot[+0.0035, +0.0084] | +0.0030 t[−0.0023, +0.0084] boot[+0.0008, +0.0051] | −0.0009 t[−0.0078, +0.0060] boot[−0.0081, +0.0054] |
| uci | D − A | +0.0040 t[−0.0050, +0.0131] boot[+0.0004, +0.0075] | **+0.0048** t[+0.0008, +0.0087] boot[+0.0024, +0.0069] | +0.0022 t[−0.0083, +0.0126] boot[−0.0038, +0.0078] |
| uci | C − A | **−0.0657** t[−0.0811, −0.0504] boot[−0.0723, −0.0591] | **−0.0090** t[−0.0171, −0.0009] boot[−0.0150, −0.0035] | **−0.0505** t[−0.0637, −0.0373] boot[−0.0668, −0.0343] |
| GoogleLocal | B − A | **−0.0173** t[−0.0327, −0.0020] boot[−0.0192, −0.0156] | (= overall) | −0.0006 t[−0.0300, +0.0287] boot[−0.0042, +0.0031] |
| GoogleLocal | D − A | **+0.0155** t[+0.0020, +0.0290] boot[+0.0137, +0.0173] | (= overall) | **+0.0368** t[+0.0099, +0.0636] boot[+0.0331, +0.0405] |
| GoogleLocal | B − D | **−0.0329** t[−0.0373, −0.0284] boot[−0.0347, −0.0311] | (= overall) | **−0.0374** t[−0.0581, −0.0167] boot[−0.0408, −0.0339] |

Wiki B − A over all val events (subsample included) is +0.088.

Source: [M] `val_excl_sel` and `val`; [FT]; [ST <dataset>_val_<X>_vs_<Y>] (view `excl_selection`).

## Appendix E. Round-2 run details

**E.1 Per setup** (wall-clock per run = the result's attempt chain, median and range over 5 seeds; the total over all attempts includes killed and superseded attempts)

| dataset | setup | attempts | GPU | wall-clock minutes per run, median (range) | total minutes over all attempts (incl. killed) | peak GPU memory MiB | peak RAM MiB |
|---|---|---|---|---|---|---|---|
| wiki | pretrain_jepa | 5 | H100 | 3.86 (3.84–3.99) | 19.4 | 2,548 | 1,654 |
| wiki | pretrain_cpc | 5 | H100 | 4.00 (3.96–4.16) | 20.1 | 2,549 | 1,701 |
| wiki | A | 6 (1 superseded L40S gate run, 11.67 min) | H100 | 5.02 (4.02–6.22) | 36.9 | 6,695 | 3,324 |
| wiki | A_long | 6 (1 killed + resumed) | H100 | 10.52 (10.48–10.91) | 53.2 | 6,808 | 3,317 |
| wiki | B | 6 (1 killed + resumed) | H100 | 6.09 (5.32–9.13) | 34.4 | 6,700 | 3,295 |
| wiki | C | 5 | H100 | 5.78 (3.78–6.93) | 28.2 | 6,274 | 3,300 |
| wiki | D | 5 | H100 | 6.91 (5.20–8.65) | 35.1 | 6,696 | 3,305 |
| wiki | A_pf | 6 (1 superseded L40S gate run, 6.84 min) | H100 | 3.29 (3.16–3.48) | 23.3 | 6,686 | 3,332 |
| wiki | B_pf | 5 | H100 | 3.33 (3.16–3.48) | 16.6 | 6,687 | 3,335 |
| wiki | C_pf | 5 | H100 | 3.76 (3.38–4.38) | 19.4 | 6,269 | 3,293 |
| wiki | D_pf | 5 | H100 | 3.29 (3.15–3.49) | 16.5 | 6,687 | 3,338 |
| wiki | A_frac10 | 5 | H100 | 2.92 (2.54–3.19) | 14.4 | 6,683 | 3,304 |
| wiki | B_frac10 | 5 | H100 | 6.02 (5.97–6.05) | 30.1 | 6,698 | 3,305 |
| wiki | D_frac10 | 5 | H100 | 6.00 (2.56–6.21) | 26.8 | 6,700 | 3,317 |
| wiki | EdgeBank strict (∞ + tw) | 1 | L40S node | 0.21 | 0.2 | – | 2,646 |
| wiki | EdgeBank TGB batch 1 / 200 | 1 / 1 | CPU | 0.60 / 0.49 | 1.1 | – | 2,325 |
| uci | pretrain_jepa | 5 | A40 | 3.44 (3.25–3.66) | 17.2 | 1,773 | 1,515 |
| uci | pretrain_cpc | 6 (1 killed in epoch 1, restarted) | A40 | 3.47 (3.44–3.66) | 17.8 | 1,773 | 1,495 |
| uci | A | 5 | A40 | 6.84 (5.15–8.32) | 34.6 | 6,309 | 2,093 |
| uci | A_long | 6 (1 killed + resumed) | A40 | 16.05 (15.81–16.46) | 80.3 | 6,309 | 2,095 |
| uci | B | 6 (1 killed + resumed) | A40 | 8.17 (5.95–9.17) | 38.7 | 6,309 | 2,093 |
| uci | C | 6 (1 killed + resumed) | A40 | 14.99 (10.96–15.09) | 70.8 | 5,929 | 2,055 |
| uci | D | 5 | A40 | 7.39 (4.77–7.72) | 34.6 | 6,309 | 2,096 |
| uci | A_pf | 5 | A40 | 6.71 (6.38–7.38) | 33.7 | 6,307 | 2,106 |
| uci | B_pf | 5 | A40 | 6.44 (6.10–7.03) | 32.6 | 6,303 | 2,090 |
| uci | C_pf | 5 | A40 | 8.26 (6.74–15.32) | 48.4 | 5,925 | 2,068 |
| uci | D_pf | 6 (1 killed + resumed) | A40 | 6.48 (6.24–7.31) | 32.9 | 6,313 | 2,100 |
| uci | EdgeBank strict | 1 | L40S node | 0.12 | 0.1 | – | 1,441 |
| uci | EdgeBank TGB batch 1 / 200 | 1 / 1 | CPU | 0.23 / 0.23 | 0.5 | – | 1,144 |
| GoogleLocal | pretrain_jepa | 8 (3 killed + resumed) | L40S | 132.16 (123.50–136.83) | 657.3 | 3,997 | 3,214 |
| GoogleLocal | pretrain_cpc | 8 (3 killed + resumed) | L40S | 135.42 (131.23–140.15) | 677.1 | 3,997 | 3,217 |
| GoogleLocal | A | 6 (1 killed + resumed) | L40S | 121.33 (92.14–144.20) | 610.6 | 6,999 | 3,187 |
| GoogleLocal | B | 6 (1 killed + resumed) | L40S | 109.35 (83.01–125.86) | 534.2 | 7,329 | 3,201 |
| GoogleLocal | D | 5 | L40S | 73.71 (40.15–86.22) | 341.3 | 7,329 | 1,944 |
| GoogleLocal | EdgeBank strict | 1 | L40S node | 0.10 | 0.1 | – | 1,095 |

Source: [AT2]; [FT] "Resources per setup".

**E.2 Killed attempts** (all exit code −15)

| run | killed attempt (min) | cause | follow-up (min) |
|---|---|---|---|
| GoogleLocal pretrain_jepa s0 | 40.44 | our own cancel, 05:05 UTC | resumed, 92.36 |
| GoogleLocal pretrain_jepa s1 | 29.49 | our own cancel | resumed, 102.67 |
| GoogleLocal pretrain_jepa s2 | 20.94 | our own cancel | resumed, 111.09 |
| GoogleLocal pretrain_cpc s0 | 29.50 | our own cancel | resumed, 110.65 |
| GoogleLocal pretrain_cpc s1 | 27.06 | our own cancel | resumed, 108.36 |
| GoogleLocal pretrain_cpc s2 | 18.40 | our own cancel | resumed, 113.24 |
| GoogleLocal A s0 | 101.42 | preemption | resumed, 9.25 |
| GoogleLocal B s1 | 113.50 | preemption | resumed, 12.36 |
| uci pretrain_cpc s3 | 0.14 | preemption | restarted from scratch (no saved state yet) |
| uci B s3 | 5.90 | preemption | resumed, 2.32 |
| uci C s2 | 4.86 | preemption | resumed, 9.90 |
| uci D_pf s2 | 1.78 | preemption | resumed, 5.53 |
| uci A_long s1 | 8.05 | preemption | resumed, 8.41 |
| wiki B s0 | 3.85 | preemption | resumed, 2.02 |
| wiki A_long s3 | 4.26 | preemption | resumed, 6.65 |

Source: [AT2]; causes from `logs/slurm/*.out` ("CANCELLED … DUE TO PREEMPTION" vs "DUE to SIGNAL Terminated").

## Appendix F. Round 1 results (superseded; reference only)

**These are round-1 numbers (Modal, L40S, November 2026). Do not put them in the paper's result tables.** They are here because the milestone used them and because Section 7 compares against them. Wiki code `9874b7c`; uci code `4208591` (valid rerun). "±" = 95% t half-width over 5 seeds.

**F.1 Round-1 test MRR**

| dataset | setup | overall | repeated | new | low-history | epochs run |
|---|---|---|---|---|---|---|
| wiki | A | 0.4456 ± 0.0094 | 0.4876 ± 0.0107 | 0.0973 ± 0.0033 | 0.2408 ± 0.0118 | 20, 18, 15, 21, 30 |
| wiki | B | 0.4943 ± 0.0138 | 0.5435 ± 0.0153 | 0.0874 ± 0.0108 | 0.2724 ± 0.0077 | 42, 31, 26, 29, 29 |
| wiki | C | 0.4443 ± 0.0127 | 0.4918 ± 0.0140 | 0.0511 ± 0.0070 | 0.1953 ± 0.0095 | 39, 29, 48, 29, 40 |
| wiki | D | 0.4892 ± 0.0127 | 0.5376 ± 0.0142 | 0.0886 ± 0.0076 | 0.2648 ± 0.0107 | 30, 47, 36, 46, 36 |
| wiki | A_pf | 0.8009 ± 0.0015 | 0.8880 ± 0.0015 | 0.0793 ± 0.0038 | 0.4125 ± 0.0057 | 8, 9, 8, 9, 8 |
| wiki | B_pf | 0.7980 ± 0.0022 | 0.8848 ± 0.0023 | 0.0789 ± 0.0042 | 0.4153 ± 0.0180 | 10, 9, 9, 9, 8 |
| wiki | C_pf | 0.7733 ± 0.0021 | 0.8622 ± 0.0016 | 0.0364 ± 0.0071 | 0.4593 ± 0.0097 | 14, 16, 24, 32, 15 |
| wiki | D_pf | 0.8001 ± 0.0012 | 0.8873 ± 0.0014 | 0.0781 ± 0.0066 | 0.4132 ± 0.0074 | 8, 9, 8, 9, 8 |
| uci | A | 0.2318 ± 0.0115 | 0.2915 ± 0.0127 | 0.0835 ± 0.0098 | 0.1735 ± 0.0036 | 14, 19, 15, 18, 9 |
| uci | B | 0.2242 ± 0.0115 | 0.2822 ± 0.0130 | 0.0802 ± 0.0097 | 0.1656 ± 0.0180 | 10, 28, 13, 19, 14 |
| uci | C | 0.1637 ± 0.0143 | 0.2002 ± 0.0190 | 0.0730 ± 0.0038 | 0.1099 ± 0.0163 | 35, 48, 45, 50, 50 |
| uci | D | 0.2217 ± 0.0126 | 0.2801 ± 0.0139 | 0.0769 ± 0.0097 | 0.1589 ± 0.0091 | 18, 21, 12, 8, 19 |
| uci | A_pf | 0.4449 ± 0.0037 | 0.6077 ± 0.0038 | 0.0409 ± 0.0038 | 0.3226 ± 0.0045 | 15, 17, 15, 14, 14 |
| uci | B_pf | 0.4435 ± 0.0040 | 0.6047 ± 0.0047 | 0.0430 ± 0.0041 | 0.3177 ± 0.0096 | 13, 14, 13, 15, 13 |
| uci | C_pf | 0.4133 ± 0.0031 | 0.5691 ± 0.0050 | 0.0264 ± 0.0036 | 0.3499 ± 0.0093 | 22, 24, 30, 24, 50 |
| uci | D_pf | 0.4404 ± 0.0061 | 0.6018 ± 0.0068 | 0.0399 ± 0.0044 | 0.3088 ± 0.0198 | 15, 13, 14, 14, 14 |

EdgeBank (round 1 = round 2 exactly): wiki ∞ 0.5250, tw 0.6440; uci ∞ 0.1084, tw 0.3234.

Source: `round1/runs/<ds>/<setup>/seed{0..4}/metrics.json`; [R1] sections 4–5.

**F.2 Round-1 paired differences on test (mean ± t half-width; paired t-test p)**

| dataset | comparison | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| wiki | B − A | +0.0488 ± 0.0160 (p 0.001) | +0.0558 ± 0.0179 | −0.0099 ± 0.0086 (p 0.033) | +0.0317 ± 0.0112 (p 0.001) |
| wiki | D − A | +0.0436 ± 0.0135 | +0.0500 ± 0.0143 | −0.0087 ± 0.0076 | +0.0240 ± 0.0205 |
| wiki | B − D | +0.0051 ± 0.0239 (p 0.585) | +0.0059 ± 0.0259 | −0.0012 ± 0.0128 | +0.0076 ± 0.0163 |
| wiki | C − A | −0.0013 ± 0.0073 | +0.0041 ± 0.0081 | −0.0462 ± 0.0081 | −0.0455 ± 0.0172 |
| wiki | B_pf − A_pf | −0.0030 ± 0.0030 | −0.0033 ± 0.0031 | −0.0004 ± 0.0068 | +0.0028 ± 0.0193 |
| wiki | C_pf − A_pf | −0.0277 ± 0.0023 | −0.0258 ± 0.0019 | −0.0430 ± 0.0079 | +0.0467 ± 0.0103 |
| uci | B − A | −0.0076 ± 0.0143 (p 0.215) | −0.0093 ± 0.0162 | −0.0033 ± 0.0128 | −0.0079 ± 0.0150 |
| uci | D − A | −0.0101 ± 0.0089 | −0.0114 ± 0.0086 | −0.0066 ± 0.0104 | −0.0146 ± 0.0081 |
| uci | B − D | +0.0025 ± 0.0079 | +0.0021 ± 0.0104 | +0.0033 ± 0.0051 | +0.0066 ± 0.0141 |
| uci | C − A | −0.0681 ± 0.0129 | −0.0913 ± 0.0174 | −0.0105 ± 0.0074 | −0.0636 ± 0.0159 |

Round-1 val: wiki B − A +0.085 ± 0.008 overall (vs +0.049 on test).

Source: computed from `round1/runs/*/*/seed*/metrics.json` (means and half-widths equal [R1] sections 4–5).

**F.3 Round-1 data under the round-2 statistics** (`scripts/stats.py` run on the round-1 runs; GoogleLocal counted as "not run", p = 1)

| dataset / group | B − A | t 95% | bootstrap 95% | Holm p | label under the round-2 rule (no A_long existed) |
|---|---|---|---|---|---|
| wiki / new | −0.0099 | [−0.0185, −0.0013] | [−0.0168, −0.0035] | 0.1648 | worse |
| wiki / low-history | +0.0317 | [+0.0205, +0.0428] | [+0.0203, +0.0431] | 0.0084 | not robust (no B − A_long) |
| uci / new | −0.0033 | [−0.0161, +0.0096] | [−0.0055, −0.0011] | 1.0 | inconclusive |
| uci / low-history | −0.0079 | [−0.0230, +0.0071] | [−0.0132, −0.0021] | 0.8669 | inconclusive |

Round-1 verdict under these rules: H-new not tested, H-low not supported, hypothesis not supported. Source: `round1/stats/tgbl-wiki-v2_test_B-A.json`, `tgbl-uci_test_B-A.json`, `holm.json`, `verdict.json`.

**F.4 The invalid first uci sweep** (code `9874b7c`; edge feature = event index; never reported). Test overall MRR, 5-seed mean:

| A | B | C | D | A_pf | B_pf | C_pf | D_pf |
|---|---|---|---|---|---|---|---|
| 0.1823 | 0.1852 | 0.1788 | 0.2171 | 0.4084 | 0.4116 | 0.3920 | 0.4114 |

Pretraining was degenerate from the start: context RankMe 3.29–3.48 at initialisation (mean cosine 0.913–0.922); final JEPA RankMe 3.1–3.8, CPC 4.3–4.5. Source: `[final test]`, `[init]` and `[epoch 30]` lines in `round1/logs/runs/tgbl-uci/*/seed*/attempt*.log`.

**F.5 Round-1 GoogleLocal pretraining** (the only GoogleLocal output of round 1)

| run | status | epochs | context RankMe at start | epoch 1 | final or last logged | final loss |
|---|---|---|---|---|---|---|
| pretrain_jepa s0 | finished | 30/30 | 93.19 | 33.97 | 108.30 | 0.3404 |
| pretrain_jepa s1 | finished | 30/30 | 92.96 | 40.35 | 114.45 | 0.3148 |
| pretrain_cpc s0 | finished | 30/30 | 93.19 | 96.27 | 126.06 | 4.8848 |
| pretrain_jepa s2 / s3 / s4 | killed | 23 / 9 / 9 logged | 94.94 / 93.85 / 98.47 | 27.6 / 32.1 / 31.0 | 107.9 / 97.9 / 96.8 | – |
| pretrain_cpc s1 / s2 / s3 | killed | 23 / 22 / 11 logged | 92.96 / 94.94 / 93.85 | 97.0 / 93.7 / 97.3 | 125.0 / 125.2 / 123.3 | – |
| pretrain_cpc s4 | killed | no record | – | – | – | – |

Round 2 reproduced the same pattern (Section 6.8). Source: `round1/runs/GoogleLocal/pretrain_*/seed*/metrics.json`; `round1/logs/runs/GoogleLocal/*/seed*/attempt1.log`.

**F.6 Round-1 wall-clock per setup** (minutes, mean [min–max] over 5 seeds, L40S)

| setup | wiki (`9874b7c`) | uci rerun (`4208591`) | uci invalid sweep (`9874b7c`) |
|---|---|---|---|
| pretrain_jepa | 5.3 [4.41–6.06] | 2.1 [1.67–2.45] | 2.1 [1.67–2.33] |
| pretrain_cpc | 5.7 [4.52–6.12] | 2.2 [1.67–2.50] | 2.1 [1.69–2.50] |
| A | 9.2 [7.73–11.46] | 4.4 [2.86–5.43] | 3.9 [3.19–6.31] |
| A_pf | 6.7 [6.47–6.86] | 4.6 [3.78–5.16] | 10.0 [7.01–12.01] |
| B | 12.3 [10.46–15.02] | 4.7 [3.05–7.19] | 3.6 [2.95–5.48] |
| B_pf | 6.7 [6.14–7.07] | 4.3 [3.69–4.58] | 11.3 [9.99–12.13] |
| C | 12.1 [10.06–14.50] | 9.9 [8.03–10.75] | 3.8 [2.70–4.51] |
| C_pf | 8.8 [7.29–10.80] | 7.0 [5.15–10.73] | 9.3 [8.26–10.05] |
| D | 14.1 [11.26–16.64] | 4.4 [3.26–5.45] | 7.6 [2.86–11.38] |
| D_pf | 6.6 [6.46–6.80] | 4.4 [3.81–4.74] | 11.3 [9.36–12.02] |

Round-1 resources: supervised runs peaked at about 6.4–6.5 GB GPU memory; wiki and uci pretraining about 2.0 GB; GoogleLocal pretraining 4,005–4,006 MiB GPU memory. Source: [AT1]; `round1/stats/report.md`; [R1] section 7.

---

## Appendix G. BibTeX

The BibTeX is in **`references.bib`** next to this file (42 entries: the 14 milestone keys and 28 new ones). Milestone keys are reused.

Changes relative to the milestone's `reference.bib`:
- full author lists for `yi2025tgbseq` (8 authors) and `dygwm2026` (9 authors);
- `yi2025tgbseq`: note that Table 3 values are quoted from arXiv v2 (Section 6.10);
- pages 15619–15629 for `assran2023ijepa` (the milestone bib already has CVPR; keep it, since arXiv's comment wrongly says ICCV);
- pages, volume and an arXiv note for `garrido2023rankme`; pages and an arXiv note for `he2022mae`; an arXiv note for `bardes2022vicreg`;
- the volume (NeurIPS 35) for `poursafaei2022edgebank`; the venue note (GFM @ ICML Workshop, oral) for `ma2026tgpm`;
- 28 new entries, including `lu2024tpnet`, `zhang2024tncn`, `wu2026trace` (a leaderboard entry, not peer reviewed), `kingma2015adam`, `bei2024cpdg` and `chen2021ptdgnn`, added during this revision.

The `% VERIFY` comments in the milestone bib can be dropped once these are applied. "Sture" in `holm1979` is from general knowledge (the records show "S. Holm").

---

## Appendix H. Wording corrections and open checks

### H.1 Do not copy these phrases from `docs/final_report.md`

Its numbers are correct, but some wording is not. Use the corrected version.

| `docs/final_report.md` says | write instead |
|---|---|
| pretraining "does not improve" low-history sources | "is not shown to improve": inconclusive on all 3 datasets; wiki +0.023 (both intervals above 0), B − A_long +0.012 (both above 0), guard met, fails only Holm (0.093) |
| "On tgbl-uci there is no effect" / "no gain anywhere" | only uci new pairs is "no effect" (+0.0004); uci low-history is inconclusive, leaning negative (−0.008; t [−0.017, +0.002], bootstrap [−0.012, −0.003]); uci overall bootstrap below 0; uci guard not met |
| the 10%-label gain +0.141 as a result | partly an early-stopping artifact; its size is not established (Section 6.7) |
| "A reached the 50-epoch cap on seeds 2 and 3 (still improving)"; the cap "can only make B − A more negative" | only seed 2 was still improving (seed 3's best epoch was 47); the "can only" claim is unsupported; same patience rule for both, so fair by design (Section 6.4) |
| uci "A_long equals A"; "B − A_long ≈ 0 in every group" | A_long is bit-identical to A on seeds 1–4 only; B − A_long low-history −0.006 with bootstrap [−0.011, −0.001] |
| pair features "remove every pretraining gain" | contradicted by wiki C_pf − A_pf low-history +0.041 (both intervals above 0) |
| "CPC matches JEPA on wiki" / "not specific to JEPA" | "no evidence that JEPA beats CPC on wiki; D − A is of similar size" |
| rounding: GoogleLocal low-history −0.003; other interval ends | −0.0025 (also −0.0025 in this report's text; −0.002 is acceptable); GoogleLocal new bootstrap lower end −0.0235; uci new t upper end +0.0095; GoogleLocal D − A new t lower end +0.0025; wiki B − A_long new t lower end −0.0015 |
| "peak GPU memory 7.3 GB"; "2,175 files" | 7,329 MiB (about 7.2 GiB); 2,175 tar entries = 1,660 files + 515 directories |
| the val-to-test gain "shrinks across the board rather than in one period" | the val gain is largest right after the training period and declines (val bins +0.146 … +0.051); test bins (+0.014 … +0.078) show no trend, so the cause of the val–test gap is not established (exploratory); GoogleLocal val bins were never computed; uci bins were computed but not reported before (now in Section 6.9) |
| uci TGB-protocol EdgeBank "matches Qarkaxhija & Scholtes exactly" | that paper lists only the time-window values (0.3240 event-wise, 0.2216 batch-200); uci references are reused from round 1's report |
| "GoogleLocal low-history sources have 2–4 earlier events" (`HANDOFF.md`) | 3–4 earlier events |

### H.2 Things we could not verify

- The round-1 Modal bill ($80.71) is from Modal billing, given by the team; it is not in any repo file. The round-2 cost was not recorded.
- The runtime of one killed round-1 GoogleLocal attempt (`pretrain_cpc` seed 4, 46.15 min estimated) and the exact kill times of the 10 killed or lost round-1 attempts.
- Whether any round-1 run had a NaN positive score counted as rank 1 (fixed in round 2; raw scores were not saved). Round 2 had none.
- `HANDOFF.md`'s claim that i.i.d. resampling gave intervals about 3× too narrow on wiki (no such check found in the round-1 files).
- The reason for the 6 cancellations at 05:05 UTC in round 2 ("job reshuffle", from [FR] only); the cluster OS and per-job CPU/RAM stated in [FR] (the sbatch template says 8 CPUs / 32 GB).
- The CPU test-suite count (210 passed + 2 skipped, [FR]) and the resume bit-identity tests (not rerun; no torch in the checking environment).
- How TGB-Seq chose GoogleLocal's split; how py-tgb generated the wiki and uci negatives; what wiki's 172 edge features are.
- Whether the TGB-leaderboard DyGFormer run uses per-event history like ours; the TGB-Seq ICLR camera-ready values; whether A seed k starts from the same encoder weights as pretraining seed k.
- The TRACE technical report (only the leaderboard entry was read); CPDG's ICDE page numbers (from a DBLP search snippet) and PT-DGNN's journal version.
- The decision history in Section 2.5 (why tgbl-review-v2 and the other datasets were not run) comes from the team decision log ([DL]), not from a repo file: the dates, the round-1 estimate of about $25, the estimate of about $800, the Phase-2 costing of about $6,000–6,500 and the quoted messages. `HANDOFF.md` section 8 records only the outcome. The time of the 2026-11-11 decision is bounded by the file time of the session note that records it (last saved 18:33 PST, before round 1's first run at 18:50 PST).
- The compute projection in Section 2.5 ([PROJ]) is a model fitted on our logs, not a measurement. Its node-table term is inferred from the code, not profiled; its two rate models differ by up to 2.8× (Patent), and the stated ranges span both. Epoch counts on unrun datasets are unknown (the 50-epoch cap is 22–26% above the high case).
- Two literature details behind Section 2.5: Cornell et al. (2025) swap the two single-popularity values for tgbl-review between their Tables 1 and 2 (0.32–0.39 either way), so Section 2.5 cites only their combined value (about 0.52), and the composition of that combined value for review is not stated (by default their combination stacks local and global heuristics, LR → GR → LP → GP, §3.3; Appendix C combines inverse local recency with global recency for review); and no popularity baseline is published for GoogleLocal.
