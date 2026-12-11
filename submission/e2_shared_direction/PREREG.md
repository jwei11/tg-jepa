# E2 pre-registration: does a shared direction dominate JEPA's direct ranking on real data?

Written 2026-12-10T02:17Z (UTC), before any E2 code was written and before any E2 number was computed on a real
checkpoint. Nothing above the "Deviations" section will be edited after the first real run; any change is logged
below under "Deviations", with a UTC date and a reason. Label: **exploratory mechanism evidence** (not a headline claim).

## Background and hypothesis

E1 (`submission/e1_synthetic/RESULTS.md`) showed that a cosine-regression (JEPA) predictor converges to the
normalised conditional-mean direction of the plausible targets. When the target space has a "typical" direction
shared by many nodes (E1 hub geometry), that mean prediction is pulled toward the shared direction: cos(pred, true)
is barely above cos(pred, random wrong) (0.63 vs 0.61), and ranking suffers; InfoNCE removes the shared direction and
ranks much better. GoogleLocal shows the same signature (JEPA cos 0.77 to true vs 0.67 to the average wrong place).

**Hypothesis H.** In real JEPA checkpoints, a component shared by (nearly) all candidate embeddings dominates the
cosine between the predictor output and the candidates. Removing that component (projecting it out of the prediction
and of every candidate before the cosine) raises direct-ranking MRR, and widens the gap between cos to the true
destination and cos to the negatives.

## Data, checkpoints, queries

- Datasets: tgbl-wiki-v2, tgbl-uci. Checkpoints: `runs_colab/<dataset>/pretrain_jepa/seed{5..9}/ckpt.pt`
  (keys `encoder`, `target_encoder`, `predictor`, `config`; saved by `tgjepa/train/pretrain.py`). The run's own
  `config` (in the checkpoint) defines the model, the horizons and `use_edge_feat`. Only checkpoints with
  `completed=True` are used; an incomplete one is reported and excluded (logged as a deviation).
- Split: **validation only**. Fixed subsample: `subsample_positions(n_val, 5000, seed=0)` from
  `tgjepa/eval/evaluate.py` (the same 5,000 validation events for every arm, seed and model; all events if
  n_val < 5000). No labels are trained, no hyperparameter is chosen on these numbers.
- Candidates: TGB official validation negatives (`data.negatives("val")`), true destination first, padded columns
  masked, exactly as in `tgjepa/eval/evaluate.py`.
- For each query event (u, v, t): context = context encoder `encoder` (eval mode, no dropout) on u's history
  strictly before t; prediction ŷ = predictor output at the index of horizon j = 1 in the run's `pretrain.horizons`.
  Candidate embedding z_c = pooled z of the EMA **target encoder** on c's history strictly before t. This is the
  pretraining target construction: for anchor (u, t) the j = 1 target is the partner of u's first event with time
  >= t, encoded at that event's time (here: t).
- Score = cos(ŷ, z_c). Reciprocal rank with the repo's tie handling (`tgjepa/eval/ranking.py`:
  rank = 1 + #greater + 0.5 #equal). MRR = mean over the 5,000 queries.

## Shared-direction estimates (training period only, leakage-safe)

Fit set: a fixed sample of up to 20,000 training events, `np.random.default_rng(0).choice(n_train, ...)`
(independent of the model seed), drawn from global event indices [0, n_train) where n_train comes from
`train_period_cut` (asserts train events are the first chronological block). For each fit event (s, d, t_e):
target embedding z = target_encoder(d, t_e) (destination side, the same population that the candidates come from;
history strictly before t_e, hence entirely training-period). Embeddings are L2-normalised (cosine scoring
depends only on directions), giving Ẑ (n_fit x 172), per model.

- m = mean of Ẑ rows; m̂ = m / ||m||.
- PCs: top principal components of the **centred** Ẑ (SVD of Ẑ − mean).
- Projection removal: x ↦ x − U(Uᵀx) with U the orthonormal basis of the removed directions, applied to ŷ and to
  every z_c before the cosine. Projection (not subtraction of m) is used because ŷ and z_c have different scales and
  the cosine is scale-free; removing a direction is the scale-free analogue.

## Arms (per dataset, per seed)

0. random-init weights (floor): encoder/predictor built with `seed_everything(seed)` in the same order as
   `pretrain.py` (encoder, predictor, target = deep copy of encoder), raw cosine. (The removal arms are also applied
   to random init as a secondary diagnostic only.)
1. JEPA as is: raw cosine.
2. JEPA, m̂ projected out (primary).
3. JEPA, PC1 projected out (primary).
4. JEPA, top-3 PCs projected out (secondary, no test).

## Diagnostics (reported per arm, per seed; descriptive, no test)

- mean cos(ŷ, z_true), mean cos(ŷ, z_neg) over all real negatives, and their difference; also the per-query
  standardised margin (cos_true − mean cos_neg) / std cos_neg, averaged.
- Fraction of the second moment of Ẑ along m̂: mean (ẑ·m̂)²; PC1's share of the centred variance; the same two
  quantities measured on the validation candidate embeddings; ||m|| (mean resultant length).
- mean pairwise cosine of candidate embeddings, before and after removal; fraction of candidates with empty history.

## Prediction, test, refutation

- **Prediction (from E1 hub):** arm 2 or arm 3 raises direct-ranking MRR over arm 1 on both datasets, and the
  cos(true) − cos(neg) gap (standardised) widens.
- **Statistic:** per-seed paired difference d_k = MRR(arm) − MRR(arm 1), k = 5..9; mean with 95% t-interval
  (t_{0.975,4} = 2.776); two-sided one-sample t-test p-value on the 5 differences; Holm correction over the 4 tests
  {wiki, uci} x {arm 2, arm 3} at family alpha = 0.05.
- **Support on a dataset:** at least one of arm 2 / arm 3 has mean d > 0 and Holm-adjusted p < 0.05.
  **Refutation on a dataset:** both arms have mean d <= 0, or both CIs include 0 (no improvement beyond seed
  noise). A significant **drop** is reported as evidence against H on that dataset.
- Expectation stated in advance: wiki and uci show a much smaller JEPA–CPC direct-ranking gap than GoogleLocal
  (wiki +0.024), so a small or null effect there would not contradict E1; it would say the shared-direction
  mechanism is not what limits JEPA on these datasets. GoogleLocal checkpoints are not in this batch; running E2 on
  them is a possible follow-up, not part of this pre-registration.

## Fixed choices (no tuning)

n_val = 5000 (seed 0), n_fit = 20,000 (seed 0), horizon j = 1, destination-side fit targets, L2-normalised
embeddings, k_PC in {1, 3}. Float32 inference (no autocast) on whatever device is available.

## Deviations

**D1 (2026-12-10 ~02:30Z, before any real run; no real number had been computed).** Codex's independent review
(`codex_review.txt`) of the code against this file led to these clarifications. None changes the arms, the data,
the primary statistic or the support/refutation rules.
- Validation geometry diagnostics are computed over **all real candidate embeddings** (true + negatives) as
  registered above; the first draft used only the true destinations (bug, fixed). The true-destination-only
  version is kept as an extra descriptive field.
- Tied timestamps: when u has several events at the same t, pretraining's j = 1 target for anchor (u, t) is the
  first of them, while the official positive of a later sibling is a different node. MRR keeps the official
  positive (TGB definition). The number of subsample queries where the official positive differs from
  `hist.future(u, t, [1])`'s partner is reported per dataset. The claim "same as the pretraining target" holds
  exactly for the other queries.
- Numerical annihilation: after projection, a vector whose residual norm is < 1e-4 times its original norm is set
  to the zero vector (cosine 0 with everything) and counted per arm; this prevents fp32 roundoff from being
  renormalised into a spurious direction.
- Standardised margin: queries whose negative cosines have std < 1e-6 (or with no negatives) are excluded from the
  margin average and counted per arm.
- Verdicts are issued only when all 5 registered seeds of a dataset are present and complete; otherwise the dataset
  is reported as "partial" with descriptive numbers and no verdict. The Holm family is always exactly
  {wiki, uci} x {arm 2, arm 3}; a missing test counts as p = 1.
- Comparisons arm 4 − arm 1 and arm 1 − arm 0 are descriptive only (per-seed differences and mean, no p-value),
  as registered.
- Each checkpoint's embedded config is checked against the requested dataset and seed, and must have
  `pretrain.loss = cosine`; the dataset is loaded from the first accepted checkpoint.
