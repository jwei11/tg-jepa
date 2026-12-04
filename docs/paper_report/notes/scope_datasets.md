> Copied on 2026-12-03 from the temporary workspace where it was written. The downloaded PDFs and text extracts (`dl_*` folders) were not copied; the URLs are listed at the end. `../report.md` Section 2.5 is the reviewed version. Correction: TGB-Seq arXiv **v2** Table 3 does publish EdgeBank for GoogleLocal (1.96 MRR %; `../report.md` Section 6.10); v3, read here, dropped it. No popularity baseline is published for GoogleLocal.

# Research notes: facts for the "why these datasets" section (checked 2026-12-03)

Status labels:
- **VERIFIED**: I read the number in the cited source.
- **DERIVED**: my own arithmetic on verified numbers. It is labelled as such and the formula is given.
- **APPROX**: read off a log-scale figure.
- **UNVERIFIED**: not confirmed.

Searches named only papers and datasets. Nothing about our project was sent anywhere.

Primary sources:
- [TGB] Huang et al., "Temporal Graph Benchmark for Machine Learning on Temporal Graphs", NeurIPS 2023 Datasets and Benchmarks track. arXiv:2307.01026. v1 is 2023-07-03; v2 (2023-09-27) is the camera-ready. https://arxiv.org/abs/2307.01026 (text read from the v1 and v2 PDFs).
- [TGB-web] https://tgb.complexdatalab.com/docs/linkprop/ (datasets) and https://tgb.complexdatalab.com/docs/leader_linkprop/ (leaderboards).
- [TGB-gh] https://github.com/shenyangHuang/TGB: releases (https://api.github.com/repos/shenyangHuang/TGB/releases) and code on `main`.
- [TGB-Seq] Yi et al., "TGB-Seq Benchmark: Challenging Temporal GNNs with Complex Sequential Dynamics", ICLR 2025. arXiv:2502.02975v3. https://arxiv.org/abs/2502.02975 (text read from the v3 PDF). Leaderboard: https://tgb-seq.github.io/leaderboard/
- [DyGLib] Yu et al., "Towards Better Dynamic Graph Learning: New Architecture and Unified Library", NeurIPS 2023. arXiv:2303.13047v3.
- [DGB] Poursafaei et al., "Towards Better Evaluation for Dynamic Link Prediction", NeurIPS 2022 Datasets and Benchmarks. arXiv:2207.10128.
- [PopTrack] Daniluk & Dąbrowski, "Temporal graph models fail to capture global temporal dynamics". arXiv:2309.15730v3, a preprint with no venue listed.
- [Heur] Cornell et al., "On the Power of Heuristics in Temporal Graphs". arXiv:2502.04910v1, a preprint with no venue listed.

---

## 1. TGB link datasets

### 1.1 Core statistics
Source: [TGB] v2 Table 1, "Dataset Statistics" (Section 4). The same values appear in v1 and in the [TGB-web] linkprop table for the -v2 names.

| dataset | TGB scale | # nodes | # edges | # steps | surprise | time span (TGB §4 text) | status |
|---|---|---|---|---|---|---|---|
| tgbl-wiki(-v2) | small | 9,227 | 157,474 | 152,757 | **0.108** | "over one month" | VERIFIED |
| tgbl-review(-v2) | small | 352,637 | 4,873,540 | 6,865 | **0.987** | "from 1997 to 2018" (Amazon, electronics category; users with at least 10 reviews) | VERIFIED |
| tgbl-coin | medium | 638,486 | 22,809,486 | 1,295,720 | 0.120 | 2022-04-01 to 2022-11-01 | VERIFIED |
| tgbl-comment | large | 994,790 | 44,314,507 | 30,998,030 | 0.823 | "starts from 2005 and ends at 2010" | VERIFIED |
| tgbl-flight | large | 18,143 | 67,169,570 | 1,385 | 0.024 | "from 2019 to 2022" | VERIFIED |

**Surprise index.** TGB defines it as |E_test \ E_train| / |E_test|: "the ratio of test edges that are not seen during training" ([TGB] §4, citing [DGB]). VERIFIED.
- TGB §5.1 (v2): "a dataset with a high surprise index requires more inductive reasoning, as most of the test edges are unobserved during training. ... EdgeBank performance is inversely correlated with the surprise index." VERIFIED.
- TGB contributions list (v2): "the best performing model on tgbl-wiki encounters a 40% test MRR drop on tgbl-review" (v1 said 59%). VERIFIED.

**Scale thresholds.** "We consider datasets with more than 5 million edges as medium-size and those with more than 25 million edges as large-size datasets" ([TGB] §4). VERIFIED.
- So tgbl-review is "small" only because it falls just under 5M edges (4.87M).
- [TGB-web] and [PopTrack] also call it "small".
- Expect a reader to object to "review is too big" with "TGB calls it small". The answer is in section 5.

**Extra properties.** [TGB] v2 Appendix G, Table 5:

| dataset | avg edges per timestamp | reoccurrence | test inductive-node ratio |
|---|---|---|---|
| wiki | 1.031 | 0.015 | 0.308 |
| review | **709.911** | 0.0002 | 0.027 |

VERIFIED. Review timestamps are daily: 6,865 steps for 4.87M edges, so on average about 710 events share each timestamp.

### 1.2 Negatives per test event

| dataset | negatives | source | status |
|---|---|---|---|
| tgbl-wiki-v2 | all possible destinations | [TGB] §5.1: "As tgbl-wiki is the smallest dataset in this task, it is computationally feasible to sample all possible destinations". Table 2a caption: "(with all negative edges per each positive edge)". [TGB-web] leaderboard: "we have included all possible negative destinations for each positive edge". Code `tgb/datasets/dataset_scripts/tgbl-wiki_neg_generator.py`: `num_neg_e_per_pos = 12000`, which exceeds the 1,000 pages. Our report's "999" agrees. | VERIFIED |
| tgbl-review-v2 | **100** | [TGB] §5.1: "we sample 100 negative edges per positive edge". Table 2b caption. [TGB-web] leaderboard. Code `tgbl-review_neg_generator.py`: `num_neg_e_per_pos = 100`. | VERIFIED |
| tgbl-coin, tgbl-comment, tgbl-flight | **20** | Code only: `num_neg_e_per_pos = 20` in `tgbl-{coin,comment,flight}_neg_generator.py`. The paper says only that q is chosen "based on the trade-off between evaluation completeness and the test set inference time" (§3.1). | VERIFIED from code; the paper does not state it |
| tgbl-uci | **1,000** | Code `tgb/datasets/tgbl_uci/tgbl-uci_neg_generator.py`: `num_neg_e_per_pos = 1000 # more than half the nodes in the graph`. | VERIFIED |

**How the negatives are chosen.** "We sample equally from historical and random negative edges", where historical negatives are edges "observed in the training set but are not present at the current timestamp t" ([TGB] §3.1). §3.1 adds: "depending on the dataset and the timestamp t, there might not be enough historical negatives to sample from. In this case, we simply increase the ratio of the random negatives". py-tgb `negative_generator.py` takes the historical negatives from the source's own earlier destinations. So **up to** half of the negatives are historical. `info.py` lists the strategy `hist_rnd` for wiki, review and uci. VERIFIED.

**Version 1 used 20 negatives for wiki and review.** v1 §3.1 reads: "We select twenty negatives as a trade-off between evaluation completeness and the test set inference time". VERIFIED.

### 1.3 What changed in the -v2 versions
- The TGB release v0.7.5 (published 2023-07-27T18:19Z) says: "updated `tgbl-wiki` and `tgbl-review` dataset to version 2.0 where we increased the number of negative samples". VERIFIED from [TGB-gh] releases.
  - The change was 20 to all (wiki) and 20 to 100 (review), from v1 §3.1 compared with v2 §5.1 and Appendix H ("results ... with 20 negative samples").
  - The edges and statistics did not change: Table 1 is identical in v1 and v2, and [TGB-web] gives the same numbers for the -v2 names.
- [TGB-web] leaderboard: tgbl-coin-v2 and tgbl-flight-v2 exist for a different reason: "we fixed an error where a small portion of edges are not sorted chronologically". VERIFIED. It does not affect wiki or review.

### 1.4 Memory and time limits in TGB
All VERIFIED from [TGB] v2 Appendix E, "Computing Resources", and §5.1.
- Hardware: A100 40GB (Narval) or V100 16GB (Béluga), 4 CPUs, 100G memory.
- "A five-day time limit is considered for each experiment."
- "except for the TGN and DyRep models that we ported them into the PyTorch Geometric environment, the other models ... throw an out of memory error for the medium and large datasets on both Narval and Béluga clusters."
- §5.1: "some methods, including CAWN, TCL, and GraphMixer, ran out of memory on GPU for these datasets" (coin, comment and flight).
- "The longest experiment takes around 2 days on the tgbl-comment and tgbn-token dataset."
- Figure 5 caption: "Total train and validation time of TG methods can have two orders of magnitude difference."
- **APPROX, read from the log-scale Fig. 5, total train+val seconds:**

| dataset | DyRep | TGN | NAT | TCL | GraphMixer | TGAT | CAWN |
|---|---|---|---|---|---|---|---|
| tgbl-wiki | 3e2 | 1.2e3 | 2e3 | 8e3 | 3e4 | 4.5e4 | 6e4 |
| tgbl-review | 1.2e4 | 1.7e4 (about 4.7 h) | 7e4 | 5e4 | 3e4 | 1.6e5 (about 44 h) | 1.1e5 |

  Review/wiki ratios from these readings: GraphMixer about 1×, CAWN about 2×, TGAT about 4×, TCL about 6×, TGN about 14×, NAT and DyRep about 35–40×. So "roughly an order of magnitude" holds only for some models; do not quote it as a general ratio (corrected 2026-12-03 after review).

### 1.5 Is tgbl-uci part of TGB?
**Yes, but as a supplementary dataset. It is not in the TGB paper and not on the main leaderboard.** VERIFIED.
- TGB 2.1.0 (published 2025-06-05) says: "for research purposes, adding past datasets with pre-generated negative samples in TGB format, including `tgbl-subreddt` ... `tgbl-enron` (Enron dataset), `tgbl-uci` (UCI dataset), `tgbl-lastfm`".
- The [TGB-gh] README / PyPI say: "Includes supplementary datasets `tgbl-lastfm` `tgbl-enron` `tgbl-uci` `tgbl-subreddit` for research purposes."
- The [TGB-web] linkprop page does not list tgbl-uci.
- `tgb/datasets/tgbl_uci/tgbl_uci.py` converts `ml_uci.csv`, the DyGLib/TGN preprocessed file. So it is the classic UCI dataset.

Statistics:

| statistic | value | source | status |
|---|---|---|---|
| nodes | 1,899 | [DyGLib] Table 6, Appendix B.1; [DGB] Table 1 | VERIFIED |
| edges | 59,835 | same | VERIFIED |
| unique edges | 20,296 | [DGB] Table 1 | VERIFIED |
| unique steps | 58,911 | same | VERIFIED |
| duration | 196 days | same | VERIFIED; we recomputed 193.7 days from the raw CSV, a minor difference |
| bipartite | no | [DyGLib] | VERIFIED |
| node / link features | none / none | [DyGLib] | VERIFIED |
| repeat ratio | 66.06% (whole dataset) | [TGB-Seq] Table 5 | VERIFIED |
| negatives | 1,000 hist_rnd | TGB code, see 1.2 | VERIFIED |

The [DGB] surprise index for UCI is 0.56 (wiki 0.42) in the Fig. 3 caption. It uses DGB's own split and counting, which differ from TGB's 0.108 for wiki, so **do not put DGB and TGB surprise values side by side**.

---

## 2. TGB-Seq (ICLR 2025)

### 2.1 Dataset statistics
Source: [TGB-Seq] Table 2, "Statistics of TGB-Seq datasets.", repeated in Appendix Table 5. VERIFIED.

| dataset | users / items (or nodes) | edges | timestamps | repeat ratio % | domain |
|---|---|---|---|---|---|
| ML-20M | 100,785 / 9,646 | 14,494,325 | 9,993,250 | 0 | movie rating |
| Taobao | 760,617 / 863,016 | 18,853,792 | 139,171 | 16.58 | e-commerce |
| Yelp | 1,338,688 / 405,081 | 19,760,293 | 14,646,734 | 25.18 | business review |
| **GoogleLocal** | **206,244 / 267,336** | **1,913,967** | 1,771,060 | **0** | business review |
| Flickr | 233,836 | 7,223,559 | 134 | 0 | who-to-follow |
| YouTube | 402,422 | 3,288,028 | 203 | 0 | who-to-follow |
| Patent | 2,241,784 | 12,749,824 | 1,632 | 0 | citation |
| WikiLink | 1,361,972 | 34,163,774 | 2,198 | 0 | web link |

- **GoogleLocal is the smallest TGB-Seq dataset by edges.** The next smallest is YouTube at 3.29M (1.7×); the largest is WikiLink at 34.2M (17.8×). VERIFIED.
  - It is not the smallest by node count: ML-20M, Flickr and YouTube have fewer nodes.
  - [TGB-Seq] §4.1: GoogleLocal is "a business review dataset derived from Google Maps, with a smaller scale compared to Yelp."
  - [TGB-Seq] §1: "All TGB-Seq datasets are ensured with medium to large scale toward the practical situation, comprising millions to tens of millions of edges."
- **Repeat ratio definition** (§4): "the portion of the number of repeated edges to the total number of edges in the dataset". An edge counts as repeated if the same (s, d) pair occurred at an earlier time. VERIFIED.
  - This matches our recount: 1,913,967 distinct pairs for 1,913,967 events.

### 2.2 Negatives in TGB-Seq
- 100 per positive. §3.1 (corrected from "§2"; §2 is Related Work): "The current temporal graph benchmark study, TGB (Huang et al., 2024b), adopts these settings and sets k to 20. We set k to 100 for a more robust evaluation". VERIFIED.
- They are sampled uniformly from all items (bipartite datasets) or all nodes (non-bipartite).
- Why not historical negatives (§3.1, "Negative Sampling Strategies"): "Previous studies (Poursafaei et al., 2022; Huang et al., 2024b) leverage historical edges as negative samples ... based on the assumption that positive edges are likely repetitions of historical edges. However, this assumption does not hold in the domains covered by our TGB-Seq datasets, where historical edges are unlikely to reoccur in future time steps." VERIFIED.
- The leaderboard page says: "For all datasets, we sample 100 negative destination nodes for each positive sample in the test set." VERIFIED.

### 2.3 What TGB-Seq says about TGB datasets and repeated edges (VERIFIED quotes)
- Abstract: "these datasets often feature excessive repeated edges and lack complex sequential dynamics ... This oversight has led existing methods to inadvertently downplay the importance of learning sequential dynamics, focusing primarily on predicting repeated edges."
- §1: "existing datasets, e.g., Wikipedia and Reddit, contain excessive repetitions of historical edges".
- §1, Figure 2 discussion: models evaluated separately on repeated and unseen edges show "a substantial prediction performance gap between historical and unseen edges, with differences reaching up to eightfold."
- §4 Remark: Poursafaei et al. and Huang et al. (TGB) "propose new datasets from diverse domains and of diverse scales. However, most of the proposed datasets still contain numerous repeated edges as shown in Table 5."
- Conclusion: "existing datasets often contain excessively repeated edges and thus are inadequate for evaluating such abilities of temporal GNNs comprehensively."

**Table 5 repeat ratios for TGB and older datasets.** VERIFIED from the v3 PDF, Appendix Table 5.

| dataset | repeat ratio % |
|---|---|
| tgbl-wiki | 88.41 |
| **tgbl-review** | **0.19** |
| tgbl-coin | 82.93 |
| tgbl-comment | 19.81 |
| tgbl-flight | 96.48 |
| Wikipedia | 88.41 |
| Reddit | 88.32 |
| MOOC | 56.66 |
| LastFM | 88.01 |
| Enron | 90.79 |
| Social Evo. | 99.77 |
| **UCI** | **66.06** |
| Flights | 79.50 |
| Contact | 96.72 |

**tgbl-review is the exception among TGB's link datasets.** It is almost repeat-free: 0.19% repeated edges and surprise 0.987. TGB-Seq does not discuss tgbl-review in its text; it appears only as a Table 5 row.

**Possible TGB-Seq error.** TGB-Seq Table 5 gives tgbl-review as "352,636/298,590" users/items. Those add up to 651,226, which does not match TGB's 352,637 total nodes. **Do not cite TGB-Seq's node split for review; use TGB's 352,637.**

### 2.4 GoogleLocal published baselines
Sources: [TGB-Seq] Table 3 and the leaderboard; MRR in %, 3 seeds. VERIFIED.

| model | MRR % |
|---|---|
| TGN | 54.13 ± 1.97 |
| JODIE | 41.86 |
| DyRep | 37.73 |
| GraphMixer | 21.31 |
| TGAT | 19.78 |
| DyGFormer | 18.39 ± 0.02 (the report says 0.184, which matches) |
| TCL | 18.30 |
| CAWN | 18.26 |
| SGNN-HN (sequential recommender) | 62.88 |

**No popularity or EdgeBank baseline is published for GoogleLocal.** UNVERIFIED how a popularity heuristic would do there.

---

## 3. tgbl-review-v2: leaderboard and known issues

### 3.1 Leaderboard
Source: [TGB-web] leaderboard, tgbl-review-v2, "Package >= 0.7.5", 100 negatives. Read 2026-12-03. VERIFIED.

| rank | method | test MRR | date |
|---|---|---|---|
| 1 | GraphMixer | **0.521 ± 0.015** | 2023-07-27 |
| 2 | CTAN | 0.405 ± 0.004 | |
| 3 | TNCN | 0.377 ± 0.010 | |
| 4 | TGAT | 0.355 ± 0.012 | |
| 5 | TGN | 0.349 ± 0.020 | |
| 6 | NAT | 0.341 ± 0.020 | |
| 7 | DyGFormer | 0.224 ± 0.015 | |
| 8 | DyRep | 0.220 ± 0.030 | |
| 9–12 | EGCNo, CAWN, TCL, GCN | 0.193–0.195 (GCN 0.186) | |
| 13–15 | Base3 0.108; HTGN 0.104; GCLSTM 0.095 | | |
| 16 | **EdgeBank(tw)** | **0.025** | |
| 17 | **EdgeBank(unlimited)** | **0.023** | |

- For comparison on tgbl-wiki-v2 (same page): EdgeBank(tw) 0.571 and EdgeBank(unlimited) 0.495. DyGFormer scores 0.798; the top entry is 0.833, dated Nov 2026.
- **DERIVED:** a random scorer with 100 negatives has expected MRR = H(101)/101 ≈ **0.051**.
  - EdgeBank on review (0.023–0.025) is therefore *below random*.
  - This is consistent with TGB's statement that EdgeBank is inversely correlated with surprise. A plausible mechanism, which I did not check in TGB's text, is that historical negatives are exactly the pairs EdgeBank remembers.

### 3.2 Later papers noting tgbl-review properties
- **[PopTrack], §4.1 and Table 2.**
  - A node-independent popularity tracker ("the predictions are generated independently of the specific node, and remain consistent for all nodes at a given timestep") gets **test MRR 0.414 on tgbl-review-v2** (val 0.341).
  - That is above TGN 0.349, TGAT 0.355, NAT 0.341 and DyGFormer 0.224. In the paper's words, it took "the 2nd place for tgbl-review-v2".
  - It also gets 0.549 on review-v1, which the paper reports as state of the art for v1.
  - "The baseline's runtime is below 10 minutes on all datasets on a single CPU ... in stark contrast to neural approaches requiring days of training on powerful GPUs."
  - Limitations (§8): "Due to extreme compute requirements of graph methods, we limited our experiments with models trained from scratch to the most popular ones: TGN and DyRep and two most challenging datasets."
  - It also says (§1): "Since publication of TGB benchmark, tgbl-wiki and tgbl-review have been modified."
  - VERIFIED, from a preprint.
  - PopTrack does not appear on the current official leaderboard.
- **[Heur], §3.3 and Appendix C, Tables 1–2.**
  - Local-recency heuristics "perform poorly on the tgbl-review dataset because users rarely review the same product twice" (LR = 0.001).
  - Appendix C: "approximately 98% of new edges connecting to previously unseen destination nodes".
  - Global popularity heuristics reach 0.394 / 0.321 on tgbl-review, and their combined heuristic reaches **0.52** (rank 1 in their Table 1), essentially equal to the leaderboard best of 0.521.
  - The combination stacks heuristics in the order LR → GR → LP → GP by default (§3.3), so it includes local (source-specific) heuristics. The paper does not state which combination gives 0.52 for review; Appendix C combines an inverse LR rule with GR for review. Do not call 0.52 "global heuristics" (corrected 2026-12-03).
  - The paper's Tables 1 and 2 swap the GR/GP values for review (0.321 vs 0.394). **Cite only "about 0.32–0.39" for single heuristics and 0.52 combined.**
  - VERIFIED, from a preprint.
- **[TGB-Seq]** never names tgbl-review as flawed. Its argument against historical negatives (2.2) is general. **Do not claim TGB-Seq criticises tgbl-review specifically.**

**Takeaway, my interpretation (not a source claim):**
- On tgbl-review, source-independent global popularity is competitive with the best published models.
- So review's MRR depends heavily on item popularity, which says little about whether a per-source history encoder learned anything.
- Caveat: GoogleLocal's uniform-random negatives may also reward popularity, and no popularity baseline is published for it (UNVERIFIED). Do not claim GoogleLocal is immune.

---

## 4. Published evidence on training cost

**[TGB]** (section 1.4 above):
- 5-day limit per experiment.
- Every model except TGN/DyRep ran out of memory on medium and large datasets with 40GB A100 / 16GB V100 GPUs.
- Longest run about 2 days.
- Train+val time on tgbl-review relative to tgbl-wiki varies by model, from about 1× (GraphMixer) to about 35–40× (NAT, DyRep) (APPROX, Fig. 5; see 1.4).

**[TGB-Seq]**, §5 and §5.2, Table 3, Fig. 4, Appendix D.1:
- Limits: "We limit the running time of each method to 48 hours". "OOT" means "the method failed to complete one epoch of training within 24 hours".
- OOT entries:
  - TGAT on Taobao, Yelp and WikiLink.
  - CAWN on Taobao and WikiLink.
  - DyGFormer on ML-20M, Taobao and WikiLink.
- Batch size: "we set the batch size to 200 for the GoogleLocal dataset across all methods. For larger datasets, however, a batch size of 200 is too small and would incur unacceptable training costs for most methods. Thus, we increase the batch size to 400 for all other datasets".
  - GoogleLocal is the only TGB-Seq dataset run at the standard batch 200, which is also our batch size. VERIFIED.
- Fig. 4, training time per epoch on GoogleLocal (1.9M edges), NVIDIA A800 80GB: JODIE 0.1 h, DyRep 0.2, TGN 0.3, TCL 0.4, GraphMixer 0.4, DyGFormer 0.7, CAWN 2.0, TGAT 3.2. VERIFIED from the rendered figure labels.
  - Patent (12.7M): up to 4.6 h per epoch.
  - Yelp (19.7M): up to 19.2 h per epoch (CAWN).
- §4: "CAWN encounters memory issues on a GPU with 80GB of memory when the walk length is extended to three, even on this small graph" (a toy graph).
- Abstract: current methods "incur substantial training costs on TGB-Seq".

**[DyGLib]**:
- Ran on an NVIDIA T4 15GB.
- §5.4: baselines "raise the out-of-memory error when the lengths are longer"; "TGAT is only computationally feasible when extending the input length to 32".
- Only small datasets were run (the largest is Social Evo., 2.1M edges).

**[PopTrack]**: see section 3.2 (it limited its experiments for compute; "days of training on powerful GPUs").

---

## 5. Derived comparisons for the section (DERIVED; formulas shown)

| comparison | value | formula |
|---|---|---|
| review vs GoogleLocal edges | **2.55×** | 4,873,540 / 1,913,967 |
| review vs wiki edges | **30.9×** | 4,873,540 / 157,474 |
| review vs uci edges | **81×** | 4,873,540 / 59,835 |
| review training events | ~3.41M, **~1.9× GoogleLocal's 1,802,833** | TGB splits at time quantiles 0.70 / 0.85 (`tgb/linkproppred/dataset.py`, `generate_splits`, val_ratio = test_ratio = 0.15) |
| review test events | ~731k, **~17× GoogleLocal's 43,546** | 15% of 4.87M |
| review test candidates per pass | 101 per event, ~73.8M scorings vs 4.40M | same 101 candidates per event on both datasets |
| review val events | ~731k, ~11× GoogleLocal's 67,588 | 15% of 4.87M |
| pretraining steps per epoch at batch 200 | review ~17,060 vs GoogleLocal 9,015 | training events / 200 |

Notes:
- The review event counts are APPROX: daily timestamps make the quantile split inexact. UNVERIFIED exact counts.
- The training-events ratio (~1.9×) **supports the decision log's "review ≈ 2× GoogleLocal" assumption** for training cost.
- Evaluation cost on review would be relatively much larger.
- If round 2 had added a review block of the same design as GoogleLocal's (~47 GPU-h), it would have been on the order of ~90–100 GPU-h for training alone, before the heavier evaluation. This is a DERIVED rough extrapolation; label it so.

**TGB-Seq datasets other than GoogleLocal:** 3.29M–34.16M edges, i.e. **1.7× to 17.8× GoogleLocal**. Several models in TGB-Seq's own runs could not finish one epoch in 24 h on them.

**Other TGB datasets:**

| dataset | edges | × GoogleLocal | surprise | repeat ratio | conclusion |
|---|---|---|---|---|---|
| tgbl-coin | 22.8M | 12× | 0.120 | 82.93% | repeat-dominated like wiki; cannot test the new-pair claim |
| tgbl-flight | 67.2M | 35× | 0.024 | 96.48% | repeat-dominated like wiki; cannot test the new-pair claim |
| tgbl-comment | 44.3M | 23× | 0.823 | 19.81% | mostly new edges, but large; TGB's own runs had most models OOM |

---

## 6. How the facts map onto the section (honesty labels)

**A. Original reason, from the team decision log.** Do not embellish.
- Budget: Modal out of pocket; round 1 cost $80.71 against an estimate of about $25; the ~$6,000–6,500 phase-2 plan was rejected for a ~$300–350 lean plan.
- GoogleLocal was chosen as "the one dataset that actually tests the hypothesis".
- tgbl-review-v2 was out of scope from 2026-11-11, and was fixed out of scope in HANDOFF.md §8 before round 2.
- The round-1 prompt itself said review "matters most" *because* almost all review test edges are new pairs.
  - So the replacement logic is the same: review was wanted for its new pairs, and GoogleLocal supplies 100% new pairs at 2.55× fewer edges.
  - Facts that support this: TGB surprise 0.987 vs TGB-Seq repeat ratio 0% for GoogleLocal; 4.87M vs 1.91M edges.

**B. True scientific justification from the literature.** Present it as justification, not as the original reason.
1. GoogleLocal is a *stricter* new-pair test than review: 100% new pairs vs 98.7% test-unseen. It is the same kind of data (user→business/product reviews, no features) and is the smallest TGB-Seq dataset.
2. Review's TGB protocol uses up to 50% historical negatives, a design TGB-Seq argues assumes repetition "that does not hold" where "historical edges are unlikely to reoccur". Review is such a domain: "users rarely review the same product twice" [Heur], and EdgeBank there is below random.
3. On review, a source-independent popularity tracker reaches 0.414 MRR [PopTrack], and combined heuristics reach 0.52, about equal to the best model, 0.521 [Heur]. A gain or loss there would be hard to attribute to the history encoder.
   - Caveat: GoogleLocal has no published popularity baseline.
4. Cost evidence from the benchmarks themselves: TGB OOMs and its 5-day limit; TGB-Seq's 24 h/epoch OOT and its batch-size increase "for all other datasets" because of cost; review train+val time 1–40× wiki depending on the model in TGB Fig. 5 (not cited in the report).
5. coin and flight are repeat-dominated (82.9% and 96.5% repeat ratio), so they could not test the new-pair claim. comment is 44M edges.

**C. Hindsight, supported by the results.** Label as hindsight.
- GoogleLocal gave a clear negative: B − A = −0.021, both intervals below 0, negative on all 5 seeds.
- The pre-registered rule decides H-new on GoogleLocal alone.
- A second new-pair dataset could at most have added a mixed result; it could not reverse the pre-registered GoogleLocal verdict.
- CPC beating JEPA there (+0.016) further removes the motivation to scale JEPA up.

**Things not to claim:**
- That TGB-Seq or any paper calls tgbl-review flawed.
- That GoogleLocal is immune to popularity effects.
- Exact Fig. 5 seconds.
- TGB-Seq's review node split.
- That uci is a core TGB benchmark (it is supplementary).

---

## 7. Discrepancies and open items
1. TGB-Seq Table 5 gives tgbl-review as "352,636/298,590" users/items, which does not match TGB's 352,637 total nodes. Use TGB's figure.
2. [Heur] Tables 1 and 2 swap GR/GP for tgbl-review.
3. DGB surprise values (wiki 0.42, UCI 0.56) are not comparable with TGB's (wiki 0.108). Do not mix them.
4. uci duration: 196 days (DyGLib/DGB) vs our recomputed 193.7 days. This is minor and probably a rounding or first/last-timestamp convention (UNVERIFIED cause).
5. The leaderboard was read on 2026-12-03 and entries can change. Cite "TGB leaderboard, accessed 2026-12-03".
6. No published popularity or EdgeBank result exists for GoogleLocal (UNVERIFIED).
7. Wiki: TGB surprise 0.108 (test edges unseen in *train*) is consistent with our 10.77% new pairs (unseen anywhere before t). That is 89% repeated, so the "wiki 89% repeated" claim matches TGB's 1 − 0.108 = 0.892. VERIFIED, consistent.
8. The round-1 prompt's "about 4.9M edges, 353k nodes" for review matches TGB (4,873,540; 352,637). VERIFIED.

## Sources
- https://arxiv.org/abs/2307.01026 (TGB; v1 and v2 PDFs; Table 1, §3.1, §5.1, Appendix E, Table 5, Fig. 5)
- https://tgb.complexdatalab.com/docs/linkprop/
- https://tgb.complexdatalab.com/docs/leader_linkprop/
- https://github.com/shenyangHuang/TGB, releases v0.7.5 and v2.1.0 (via https://api.github.com/repos/shenyangHuang/TGB/releases)
- https://raw.githubusercontent.com/shenyangHuang/TGB/main/tgb/datasets/dataset_scripts/tgbl-{wiki,review,coin,comment,flight}_neg_generator.py
- https://raw.githubusercontent.com/shenyangHuang/TGB/main/tgb/datasets/tgbl_uci/tgbl-uci_neg_generator.py
- https://raw.githubusercontent.com/shenyangHuang/TGB/main/tgb/linkproppred/dataset.py
- https://raw.githubusercontent.com/shenyangHuang/TGB/main/tgb/utils/info.py
- https://pypi.org/project/py-tgb
- https://arxiv.org/abs/2502.02975 (TGB-Seq v3: Table 2, Table 3, Table 5, §2, §4, §5, §5.2, Fig. 4, App. D.1)
- https://tgb-seq.github.io/leaderboard/
- https://tgb-seq.github.io/datasets/
- https://arxiv.org/abs/2303.13047 (DyGLib, Table 6)
- https://arxiv.org/abs/2207.10128 (DGB, Table 1)
- https://proceedings.neurips.cc/paper_files/paper/2022/hash/d49042a5d49818711c401d34172f9900-Abstract.html
- https://arxiv.org/abs/2309.15730 (PopTrack v3: §1, §4.1, Table 2, §8)
- https://arxiv.org/abs/2502.04910 (Cornell et al.: §3.3, App. C, Tables 1–2)
