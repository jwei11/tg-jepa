# Published GoogleLocal numbers (TGB-Seq), for the round-2 final report

Read 2026-12-02. Source: Yi et al., "TGB-Seq Benchmark: Challenging Temporal GNNs with Complex Sequential Dynamics",
ICLR 2025 (arXiv 2502.02975 v3, Table 3; same values in the ICLR camera-ready) and the leaderboard
https://tgb-seq.github.io/leaderboard/#googlelocal (entries dated 2024-10-29). Test MRR in percent, mean ± std over
3 seeds (ddof=1). No validation MRR is published.

| model | test MRR (%) |
|---|---|
| TGN (best temporal GNN, leaderboard rank 1) | 54.13 ± 1.97 |
| JODIE | 41.86 ± 1.49 |
| DyRep | 37.73 ± 1.34 |
| GraphMixer | 21.31 ± 0.14 |
| TGAT | 19.78 ± 0.24 |
| DyGFormer | 18.39 ± 0.02 |
| TCL / CAWN | 18.30 ± 0.02 / 18.26 ± 0.02 |
| EdgeBank (v1, v2 and camera-ready only) | 1.96 ± 0.00 |
| SGNN-HN (sequential recommender, best overall) | 62.88 ± 0.51 (64.59 ± 0.23 in v1) |

Comparability notes:
- Same 100 official test negatives per positive (`GoogleLocal_test_ns.npy`); ties get the average rank in their
  evaluator (`0.5 * (optimistic + pessimistic) + 1`), as in ours, so EdgeBank's 1/51 = 0.0196 matches.
- Their models: batch size 200, history from the full-graph neighbour sampler (edges strictly before t, so earlier
  events of the same batch are visible) or DyGLib memory (TGB-style batch updates); model selection on val AP/AUC with
  one random negative, not on MRR; hyperparameters grid-searched (Tables 8/9). Ours: strict per-event history,
  default hyperparameters, early stopping on a 2,000-event val MRR subsample.
- A repo commit of 2025-03-14 ("fix memorymodel: only use edges before t") came after the published numbers, so the
  memory models' numbers (TGN, JODIE, DyRep) may come from code that saw same-timestamp edges.
- Code: https://github.com/TGB-Seq/TGB-Seq (commit c1ee801), `tgb_seq/LinkPred/evaluator.py`, `negsampler.py`.
