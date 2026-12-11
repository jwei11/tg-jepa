# E1 results: synthetic test of the averaging hypothesis

Pre-registration: `PREREG.md` (written 2026-12-10T00:19Z, before any code). One pre-run deviation is logged there:
An independent code review found a tie-handling bug, fixed before the full run, with no design changes. Code: `e1.py`,
unit tests: `test_e1.py` (the loss calls match `tgjepa/models/ssl.py` and hand-written formulas), aggregation and plot:
`analyze.py`. Raw per-seed numbers: `results_iid.json`, `results_hub.json`. Merged summary: `results.json`.
Compute: 60 (geometry, k, seed) cells x 3 arms, about 4.5 min on CPU.

![MRR vs k](e1_mrr_vs_k.png)

## Filtered MRR (true partner vs 100 random non-plausible nodes), mean ± 95% t half-width, 5 seeds

| k | iid: analytic mean | iid: JEPA | iid: CPC | iid: WTA-8 | hub: analytic mean | hub: JEPA | hub: CPC | hub: WTA-8 |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 2 | 0.998 | 0.988 ± .001 | 0.995 ± .001 | 0.998 ± .001 | 0.909 ± .012 | 0.829 ± .015 | 0.955 ± .007 | 0.978 ± .006 |
| 4 | 0.803 ± .007 | 0.759 ± .007 | 0.792 ± .005 | 0.991 ± .002 | 0.291 ± .013 | 0.280 ± .018 | 0.706 ± .010 | 0.794 ± .096 |
| 8 | 0.475 ± .006 | 0.446 ± .008 | 0.452 ± .009 | 0.963 ± .003 | 0.129 ± .007 | 0.121 ± .005 | 0.449 ± .006 | 0.485 ± .030 |
| 16 | 0.279 ± .004 | 0.257 ± .004 | 0.257 ± .004 | 0.811 ± .006 | 0.083 ± .004 | 0.076 ± .003 | 0.267 ± .006 | 0.180 ± .017 |
| 32 | 0.178 ± .004 | 0.157 ± .006 | 0.157 ± .006 | 0.490 ± .007 | 0.067 ± .001 | 0.062 ± .001 | 0.162 ± .004 | 0.073 ± .006 |

Paired CPC − JEPA difference (same seed, batches and negatives): iid k=4 +0.033 ± 0.003, k=8 +0.005 ± 0.006,
k=32 −0.000 ± 0.002. Hub k=4 +0.426 ± 0.022, k=8 +0.328 ± 0.009, k=32 +0.0997 ± 0.0045.

**Analytic check.** The learned JEPA predictor converges to the derived optimum. On iid targets the oracle cosine to the true
partner equals 1/√k (0.705, 0.498, 0.350, 0.247, 0.175 vs 0.707, 0.500, 0.354, 0.250, 0.177), and JEPA's MRR is
0.01–0.04 below the oracle-mean predictor's at every k, in both geometries. On hub targets at k=32, JEPA's
prediction has mean cosine 0.63 with the true partner and 0.61 with a random wrong node: the true partner is barely
more similar than a wrong one, the "typicality only" regime (GoogleLocal measured 0.77 vs 0.67). CPC's prediction
has 0.21 vs 0.10: InfoNCE removes the shared hub direction.

## Did the predictions hold?

- **P1** (all arms ≥ 0.9 at k=1): **held** (all 1.000).
- **P2** (JEPA falls with k and tracks the analytic mean-direction predictor within 0.1): **held** in both geometries
  (largest gap 0.08, at hub k=2).
- **P3** (iid: CPC ≈ JEPA, |diff| < 0.1 at k=32): **held**, with a difference of −0.000. *The stated hypothesis's differential claim
  is refuted for near-orthogonal futures*. A single-vector cosine critic trained with InfoNCE ends up at the same
  mean direction and averages just as much. Negatives do not undo averaging in themselves.
- **P4** (hub: CPC − JEPA ≥ 0.1 at k=32, non-overlapping CIs): **narrowly missed on the stated threshold**
  (0.0997 ± 0.0045; the CIs do not overlap). The refutation criterion (< 0.05) is not met, so the differential
  hypothesis survives in the hub geometry. The gap is much larger at intermediate k (+0.43 at k=4, +0.33 at k=8).
- **P5** (WTA-8 ≥ JEPA + 0.1 at k=4, 8; advantage shrinks for k > 8): **held** at k=4 and 8 in both geometries. The
  advantage shrinks for k > 8 in hub (and ends below CPC at k=16, 32). In iid it is still large at k=16 (+0.55) and
  only shrinks at k=32 (+0.33), so the "shrinks" half holds only loosely there. Hub k=4 WTA has a wide CI
  (seeds range 0.69–0.90), which is consistent with uneven head usage.

## Interpretation

The averaging mechanism behaves as the derivation says: a cosine-regression predictor learns the mean direction, and
its ranking power falls with k. What separates JEPA from CPC is not uncertainty alone but **uncertainty plus
typicality structure** in the target space. When some nodes are central, the averaged prediction is pulled toward the
shared direction and favours central wrong candidates. InfoNCE's negatives push that shared direction out, which
recovers a lot. Removing the averaging itself (8 heads, winner-takes-all, no negatives) helps the most for k ≤ 8,
but it cannot cover k ≫ M.

## Limitations

- Synthetic and idealised: fixed targets (no EMA target encoder, no joint encoder training, no collapse dynamics),
  uniform plausible sets, a memorised context table, unlimited samples, and no temporal structure. The "hub"
  geometry is one hand-picked form of typicality. Its strength (a ~ U(0,2)) was chosen before running and was not
  tuned, but other forms could behave differently.
- This shows that the mechanism *can* produce the GoogleLocal pattern. It does not prove that this is what happens
  in the real TG-JEPA GoogleLocal model.
- Single hyperparameter setting (1500 steps, d=32, tau=0.1, M=8). There was no sensitivity sweep, by design.
- The unfiltered metric (other plausible partners allowed among the negatives) is in `results.json`. It changes the
  numbers little at these sizes.
