# E1 pre-registration: synthetic test of the averaging hypothesis

Written 2026-12-10T00:19Z (UTC), before any code for E1 was written or run.
Nothing in this file will be edited after the first run; any change is logged below under "Deviations", with a date.

## Hypothesis

A deterministic predictor trained with JEPA's cosine regression loss (1 - cos to a stop-gradient target) ranks the
true next partner worse as the number k of equally plausible next partners per context grows, whereas an InfoNCE
(CPC) objective with in-batch negatives degrades much less. At k = 1 both do well. A multi-hypothesis predictor
(M = 8 heads, winner-takes-all cosine loss, scored by the max cosine over heads) removes the averaging without
negatives and should close much of the gap for k <= 8.

Mechanism (docs/explainer/template.html section 8): the cosine-loss optimum is the normalised mean direction
mu(c) of the k plausible normalised targets; scoring candidates by cos(mu, candidate) dilutes the term that
identifies the true partner by 1/k, leaving only "typicality".

## Design

- Nodes: N = 5000 target nodes with FIXED unit target embeddings in d = 32 (no EMA target encoder; idealised).
- Two pre-registered geometries:
  - **iid** (primary): y_i = normalize(z_i), z_i ~ N(0, I_d). Plausible partners nearly orthogonal (rho ~ rho' ~ 0).
  - **hub** (secondary): y_i = normalize(z_i / sqrt(d) + a_i g), g a fixed unit vector, a_i ~ Uniform(0, 2)
    independent of anything else (some nodes are "central"/typical, as hubs are in real data).
- Contexts: C = 1000 contexts; each has a plausible set S_c of k distinct nodes drawn uniformly without replacement
  from the N nodes (sets independent across contexts). A sample is (c, y) with y uniform from S_c.
- Predictor: learned context embedding (dim 64) -> MLP 64-256-256-32 (GELU). Multi-head arm: last layer outputs
  M*32 = 8 heads.
- Arms, all using the repo's loss code where possible (tgjepa/models/ssl.py):
  (a) JEPA: `cosine_loss` (1 - cos).
  (b) CPC: `infonce_loss`, tau = 0.1, in-batch negatives, false negatives masked by partner id.
  (c) WTA-8: per sample, 1 - max_m cos(head_m, y); gradient flows to the best head only. Score = max_m cos(head_m, cand).
- Training: Adam lr 1e-3, batch 512, 1500 steps, fresh samples each step (unlimited-data population setting).
- Evaluation: 5000 fresh held-out samples (c, y) from the same distribution (same contexts and plausible sets; this
  is a test of the population optimum, not of generalisation to new contexts). Rank the true partner y among
  100 negatives drawn uniformly from nodes NOT in S_c (primary, "filtered"). Score = cosine (max over heads for WTA).
  Rank with ties counted pessimistically-averaged (rank = 1 + #greater + 0.5 * #equal). Report MRR.
  Secondary: "unfiltered" negatives drawn uniformly from all nodes except y (other plausible partners may appear).
- Analytic reference: the "oracle mean" predictor mu(c) = mean of normalised targets in S_c, evaluated with the
  same negatives (MRR), plus mean cos(mu, true) and mean cos(mu, negatives). Also the closed-form iid expectation
  cos(mu, true) ~ 1/sqrt(k).
- Sweep: k in {1, 2, 4, 8, 16, 32}; seeds 0-4 (5 seeds) for each arm x k x geometry. Seed controls embeddings,
  plausible sets, init, batches and negatives. Report mean and 95% t-interval over seeds (t, 4 df).

## Predictions (made before running)

My own analytic expectation is partly AGAINST the stated hypothesis in the iid geometry, and I record it here:
- P1 (both geometries): at k = 1 all three arms reach MRR >= 0.9.
- P2 (both): JEPA MRR decreases monotonically with k (allowing noise within the CI) and tracks the oracle-mean MRR
  (within 0.1 absolute at every k).
- P3 (iid): because a single cosine critic with near-orthogonal plausible targets has little to gain from negatives,
  I expect CPC to ALSO degrade, close to JEPA (|CPC - JEPA| < 0.1 at k = 32). The hypothesis's differential claim
  is therefore expected to fail in iid; it is predicted to hold only where geometry has typicality structure.
- P4 (hub): JEPA degrades much faster than CPC: CPC - JEPA >= 0.1 at k = 32, with non-overlapping 95% CIs.
- P5 (both): WTA-8 >= JEPA + 0.1 at k in {4, 8} (non-overlapping CIs); for k > 8 the WTA advantage shrinks.

## Refutation criteria

- The averaging hypothesis (JEPA degrades with k) is refuted if JEPA MRR at k = 32 is within 0.05 of k = 1 in both
  geometries.
- The differential hypothesis (CPC degrades much less) is refuted in a geometry if CPC - JEPA < 0.05 at k = 32 or
  the CIs overlap.
- The "multi-hypothesis removes the averaging" claim is refuted if WTA-8 is not above JEPA at k = 4 and k = 8 with
  non-overlapping CIs.

## Deviations


- 2026-12-10 ~00:40Z, BEFORE the full run (only a 50-step smoke test and a timing check had been run; no full
  results seen). Codex review (codex_review.txt) found that float32 scoring broke genuine ties (e.g. the oracle mean
  at k = 2 has equal cosine to both plausible partners), so the "0.5 * #equal" tie rule was not applied in the
  unfiltered metric. Fix: positives and negatives are scored through one code path, and scores within 1e-6 count
  as ties. Also: `--out` is now required (smoke runs cannot overwrite results), and each geometry runs as a separate
  process (`--geom`, 2 threads each) to fit the compute budget; aggregation (means, 95% t-CIs, the 1/sqrt(k)
  reference) is done in analyze.py. No hyperparameter or design changes.
