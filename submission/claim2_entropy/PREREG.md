# Pre-registration: Claim 2 (target uncertainty) entropy split of saved per-query scores

Written 2026-12-10 00:21 UTC (2026-12-09 16:21 PT), before any per-query B − A value of seeds 5-9 existed locally
and before any B − A by entropy was computed on any data (round 1 included). Any later change to this file is
logged in the "Amendments" section at the bottom with its time and reason; the analysis reported as primary is the
one specified here.

## Claim

Claim 2 ("Four testable claims", `submission/sources/jepa_visual.html`; explainer section 8): JEPA's per-query
deficit relative to scratch is larger for queries whose source node u had more varied partners in the training
period, because one deterministic regression guess averages over many plausible futures.

## Data

- Datasets: `tgbl-wiki-v2` and `tgbl-uci` (TGB, official chronological 70/15/15 split by timestamp quantiles).
- Runs: `<runs-root>/<dataset>/A_scratch/seed{5..9}` and `<runs-root>/<dataset>/B_jepa_ft/seed{5..9}` (the round-2
  Colab batch). Only seeds present in both setups are used (expected: 5 seeds). Round-1 runs (seeds 0-4, older code)
  are a pipeline dry run only and are never reported as evidence.
- Per-query outcome: `rr_<split>.npy` (reciprocal rank of the true destination among TGB's official negatives),
  aligned to `groups_<split>.npz["event_idx"]` (global event indices of the split, in stream order).
- Query: event i = (u_i, v_i, t_i) in the split. u_i = source node.
- Primary split: **test**. Secondary: val, restricted to events outside the early-stopping subsample
  (`groups_val.npz["selection"]`, as in `scripts/stats.py`'s excl_selection view).

## Entropy (the A-independent covariate)

- Partner multiset of u: the destinations v' of all **training-split** events with source u (in TGB's encoding
  sources and destinations have disjoint id ranges for both datasets, so "partner" = destination of u's events).
- Leakage: every training event has t <= val_time < every val/test event time, so training-split events are strictly
  earlier than every query (asserted in code). The covariate uses only node ids and timestamps of training events,
  never scores, labels of the query, or any model output, so it is independent of A and B.
- H(u) = Shannon entropy in nats of the empirical distribution of u's training partners:
  H = −Σ_v p_v log p_v, p_v = count(u, v) / n_u, n_u = number of training events with source u.
- Why the training split (primary) rather than all strictly-earlier events: the claim is about variety learned
  during pretraining/fine-tuning, which only sees training events; the training-split covariate is fixed per node,
  identical for every query of u, and trivially leakage-safe. **Sensitivity (secondary)**: H computed over all
  events (any split) with t strictly < t_i (the model's history at query time, the same "strictly earlier" rule as
  `tgjepa/data/groups.py`).
- No history: queries whose u has n_u = 0 have undefined H; they form a separate "no-history" group, reported
  (count and mean B − A) but excluded from the slope and quintile statistics. n_u = 1 gives H = 0 and is included.
- Activity covariate (confound control): n_u (training events of u), used as log(1 + n_u). Also `repeated`
  (pair {u, v} seen strictly earlier, from `groups_<split>.npz`), because high-entropy sources may have more new
  pairs, and B − A is known to differ between repeated and new pairs.

## Bins

Entropy quintiles over the queries with n_u >= 1 in the split, edges = np.quantile(H, [0.2, 0.4, 0.6, 0.8]),
bin = np.searchsorted(edges, H, side="right") (ties at an edge go to the upper bin; if edges coincide because of
ties, e.g. many H = 0, the merged bins are reported as they come out, with their sizes). The edges depend only on
the data, never on A or B.

## Statistics

Let d_{k,i} = rr_B,k,i − rr_A,k,i for seed k, query i.

1. **Primary**: slope β of d on H (OLS with intercept, H in nats) over test queries with n_u >= 1.
   - per-seed: β_k fitted on d_{k,·} for each common seed; report mean over seeds, 95% t-interval
     (t_{0.975, S−1} · sd / sqrt(S)) and two-sided paired t-test p (the per-seed slopes are paired because A and B
     share the seed).
   - block bootstrap over queries: β fitted on the seed-averaged d̄_i; paired circular block bootstrap over events
     in time order with the conventions of `scripts/stats.py` (blocks of 500 consecutive split events, wrapping,
     ceil(n/500) blocks, 10,000 resamples, np.random.default_rng(0); the no-history events stay in the timeline and
     are dropped within each resample). Report the 95% percentile interval and p = min(1, 2·min(1+#{β*<=0},
     1+#{β*>=0}) / 10,001).
2. **Secondary (binned)**: Q5 − Q1 = mean d in the top entropy quintile minus mean d in the bottom quintile, same
   two intervals. Also mean A, B, B − A and counts per quintile and for the no-history group (descriptive table and
   one plot).
3. **Confound control (pre-specified)**: per seed, OLS d ~ 1 + H + log(1 + n_u) + repeated; coefficient on H, same
   per-seed t-interval and block bootstrap. Also reported: Pearson and Spearman correlation of H with log(1 + n_u),
   and the stratified version: within each activity quintile (quintiles of log(1 + n_u)), slope of d on H, then the
   count-weighted average of the within-stratum slopes (t-interval over seeds).
4. Sensitivity: (1) and (3) with the all-strictly-earlier entropy; (1) on val excl_selection.

## Prediction and decision rule

Prediction: β < 0 (JEPA's deficit grows, or its advantage shrinks, as u's partner entropy rises); Q5 − Q1 < 0.

Per dataset, on the primary test slope β:
- **supported**: t-interval and bootstrap interval both entirely below 0;
- **not robust**: exactly one of the two intervals entirely below 0 and the other not entirely above 0;
- **no effect**: both intervals contain 0;
- **refuted (opposite sign)**: either interval entirely above 0.
"Survives the activity control" additionally requires the controlled H coefficient (statistic 3) to have its
t-interval entirely below 0. If β < 0 but the controlled coefficient's interval contains 0 or is above 0, the
result is reported as "explained by activity / pair novelty, not by entropy per se".
Two datasets are tested; the two-sided bootstrap p values of the primary β are Holm-adjusted over the two datasets
and reported next to the raw values. Claim 2 counts as supported by this test only if it is supported on at least
one dataset after Holm and refuted on none. Everything is reported whatever the outcome.

## Caveats stated in advance

- Correlational: entropy, activity and pair novelty are entangled; the control reduces but cannot remove this.
  E1 (synthetic k) and E3 (multi-guess predictor) are the causal tests.
- On wiki round 1, B beat A overall; a negative slope would then mean JEPA's advantage shrinks with entropy, which
  is still the claimed direction.
- The bootstrap holds trained models fixed; the per-seed t-interval covers seed variance (5 seeds, df 4).
- Each run is checked like `scripts/stats.py` does: same event_idx and t in every run, no NaN rr, and per-run
  mean rr equal to `metrics.json` (tolerance 1e-9). The event stream we load is checked against the run files
  (t at event_idx, `repeated`, `src_num_past` / `low_history` recomputed and compared) before anything is computed.

## Amendments

(none yet)

### Amendment 1 (2026-12-10 ~00:55 UTC), after an independent review of code and PREREG; no seed 5-9 data seen

Clarifications and implementation fixes only; the primary statistic, data, prediction and decision rule are unchanged.
The round-1 dry run (NOT EVIDENCE) had been run once before these changes.
1. Seeds default to 5-9 and other seed dirs are never loaded (a seed-filtered symlink view of the runs root).
2. The claim-level decision of the "Prediction and decision rule" section is computed in code (needs both datasets).
3. "Survives the activity control" uses the controlled H coefficient's per-seed t-interval alone, as written above;
   the two-interval verdict of that row is reported too but is not the control rule.
4. Q5 − Q1 is literally bin 5 minus bin 1. If ties make Q1 empty (e.g. many H = 0 sources on wiki: H = 0 queries
   then fall into the bin above the tied edge) the registered contrast is reported as undefined, and
   "top occupied − lowest occupied bin" is reported as exploratory.
5. Sensitivity entropy (all events strictly before t): the cohort (n_train >= 1) and the activity control
   log(1 + n_train) are kept from the training history; only H is replaced. It is computed on test only.
6. Undefined intervals (non-estimable H coefficient, one seed) give the verdict "indeterminate"; a NaN bootstrap p
   enters Holm as 1. The number of bootstrap resamples with an undefined slope is reported.
7. Runs must be in stream (time) order: event_idx strictly increasing, checked (covers runs without a saved `t`).
8. Interpretation note: `repeated` (pair novelty of the realised destination) and the quintile edges (computed over
   the split's own queries) are retrospective controls/strata, not information available before the query. They
   never enter the entropy covariate itself, which uses training events only.
