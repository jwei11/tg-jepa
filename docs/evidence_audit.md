# Evidence audit: what our results prove, and what is still missing

Written 2026-12-09, before any follow-up run. Sources: `docs/final_report.md` and `docs/paper_report/report.md`
(round 2, 5 seeds, test), `docs/failure_analysis_report.md` (validation only, exploratory), the code at `c669e8a`.
Each claim gets: the evidence, the **strongest wording the evidence supports**, the threats to it, and what would
close them (marked **[no GPU]** when it needs only the round-2 run files).

## Bottom line

- **One claim is solid:** on GoogleLocal, our TG-JEPA configuration made new-pair MRR **worse** than training from
  scratch (pre-registered rule met, 5/5 seeds, 10/10 time bins). Its main open threat is an early-stopping
  confound, which the round-2 learning curves can check without a GPU.
- **Two claims are solid only with narrower wording:** "most of the wiki gain is longer training" (say *epochs*, not
  *compute*; the 74% has no interval) and "the contrastive control beats JEPA on GoogleLocal" (secondary, uncorrected,
  one dataset; the *mechanism* is validation-only).
- **Two claims are not yet supported as usually phrased:** "graph structure matters more than pretraining" (true for
  repeated pairs on wiki/uci; for new pairs it rests on probe results against *uniform* negatives, where paths are
  unusually strong), and anything about the 10%-label gain.
- **The only positive lead** (wiki low-history, +0.023, Holm p 0.093) can be tested again cheaply, and the current
  follow-up plan wastes that chance by reusing seeds 0–4 (section 4).

## 1. Claim by claim

### C1. JEPA pretraining does not help new pairs; on GoogleLocal it hurts

**Evidence.** GoogleLocal B − A = −0.021, t [−0.038, −0.005], bootstrap [−0.024, −0.019]; negative on all 5 seeds
(−0.004, −0.011, −0.036, −0.026, −0.029) and in all 10 time bins. Pre-registered label "worse" (rule without Holm;
Holm-adjusted p 0.12). Wiki new pairs −0.011 (inconclusive), uci +0.0004 (no effect).

**Supported wording.** "With default hyperparameters, initialising our per-node Transformer encoder from TG-JEPA
pretraining lowered new-pair test MRR on GoogleLocal (0.422 → 0.400), on every seed; on wiki and uci it did not
raise it."

**Threats.**
1. **Early stopping.** B − A is most negative on the seeds where A trained longest (r = −0.73 between A's minus B's best
   epoch and B − A; n = 5). A seed 2 was still improving at the 50-epoch cap. So part of "B is worse" may be "A got
   more fine-tuning epochs". The protocol is fair (same rule), but the *mechanism* reading ("a JEPA initialisation is
   worse") needs B below A **at equal fine-tuning epochs**.
   → **[no GPU]** per-epoch validation MRR of A and B on GoogleLocal from the round-2 `metrics.json` files: if B is
   below A at every epoch both reached, the confound is ruled out for the epochs observed.
2. **Defaults only.** No JEPA setting was varied on GoogleLocal. The claim is about *this configuration*. Follow-up F3
   varies three settings on wiki only, which says nothing direct about GoogleLocal.
3. **One dataset, one domain** (place reviews). A stated limitation; not fixable in two days.
4. **Is JEPA implemented correctly?** Positive controls exist: no final collapse on wiki/GoogleLocal; the pretrained
   model ranks GoogleLocal candidates far above chance with no labels (0.246 vs 0.042 for random weights; failure
   analysis, val). Unit tests cover targets and leakage. This is adequate; say it in the paper.

### C2. Most of the wiki gain from pretraining is longer training

**Evidence.** Wiki B − A = +0.050 overall; A_long − A = +0.037 (t-interval only: [+0.025, +0.050]); B − A_long = +0.013
(both intervals above 0). uci: A was not undertrained (A_long = A on 4 of 5 seeds).

**Supported wording.** "On wiki, training the scratch model for the same number of *epochs* as pretraining plus
fine-tuning recovered most of the gain; the remaining gain was +0.013." Avoid "74%" without an interval and avoid
"compute": a pretraining epoch and a supervised epoch do not cost the same.

**Threats / needed.**
- **[no GPU]** block-bootstrap interval for A_long − A (`stats.py` on the round-2 runs); an interval for the ratio, or
  drop the ratio.
- **[no GPU]** wall-clock (`train_minutes`) of A, A_long and B, so "compute" can be stated in GPU-minutes if wanted.
- Wiki only; GoogleLocal A_long was not run (cannot change C1's label, but C2 must not be generalised).

### C3. The failure is specific to the JEPA objective: a contrastive control with the same inputs helps

**Evidence.** GoogleLocal D − A = +0.016 (new) and +0.034 (low-history), B − D = −0.037, every seed; B and D differ only
in the loss. Failure analysis (val): CPC ahead already before fine-tuning (direct ranking 0.383 vs 0.246; frozen probe
0.411 vs 0.301); JEPA's predicted embedding is close to the true place (cos 0.77) but also to the average wrong one (0.67).

**Supported wording.** "On GoogleLocal, replacing the JEPA loss with InfoNCE (same anchors, targets and predictor)
turned a loss into a gain over scratch (secondary comparisons, not corrected for multiplicity). Validation-only
diagnostics suggest the JEPA embedding does not separate the true candidate from others."

**Threats / needed.**
- Secondary and uncorrected; one dataset. On wiki D and B cannot be ranked; on uci D is worse than scratch on
  low-history. So "contrastive helps" does not generalise across our datasets either.
- D also stops much earlier (best epochs 9–25); same early-stopping caveat as C1 in the other direction.
- The mechanism is validation-only, one analysis, code not in the repo (`fa_core.py`). Label it exploratory.
- Follow-up F5b reruns D − A on Colab (a replication on new hardware), but with seeds 0–4 (section 4).

### C4. Graph structure carries more signal than pretraining

**Evidence.** Pair co-occurrence counts: wiki 0.443 → 0.802, uci 0.230 → 0.445, almost all on repeated pairs; they
*lower* new-pair MRR (wiki 0.097 → 0.080). Failure analysis (val, probes): three-hop paths + popularity give 0.537
against 0.477 for fine-tuned CPC on GoogleLocal.

**Supported wording.** "Pair co-occurrence counts, which our per-node encoder cannot compute, dominate on repeated
pairs. For new pairs, a validation-only probe suggests three-hop paths carry strong signal against the benchmark's
uniform negatives."

**Threats / needed.**
- **Uniform negatives inflate path features**: 56% of true places have a path, 1.5% of random wrong places. Against
  popularity-matched wrong places the fine-tuned model wins 90% of comparisons, the path scorer 77%. So "paths beat
  learned models" may be a property of easy negatives. Either evaluate with matched negatives (needs the
  failure-analysis code) or keep the wording tied to "the benchmark's negatives".
- No fully trained model with path features exists yet: that is F5a (wiki, cheap) and F5b (GoogleLocal, expensive).
  Our path definition differs from the failure analysis's, so its numbers are not a reference.

### C5. Lead: pretraining may help low-history sources on wiki

**Evidence.** +0.023 (both intervals), +0.012 against A_long (both intervals), positive on 5/5 seeds and all 10
val and test time bins, guard met; fails only Holm (adjusted p 0.093). uci −0.008, GoogleLocal −0.0025.

**Supported wording.** "A lead, not a finding."

**Needed.** A replication with **new seeds**. The follow-up's F0 reruns B and A on wiki, but on seeds 0–4: same
initialisations, same batches and negatives as round 2, so it mostly re-measures GPU nondeterminism, not seed
variance. With seeds 5–9 the same runs become an independent replication (section 4).

### C6. Pretraining helps with 10% of the labels

**Evidence.** +0.141, but A_frac10 stopped on a plateau after 448–560 steps. **Not supported.** F1 is the right test.
Note: with `min_epochs=50` and the cap at 50, both setups train exactly 50 epochs; if B is still improving at 50, F1
measures "at 50 epochs", not convergence.

### C7. Pretrained features alone are not useful (frozen encoder, C)

**Evidence.** Wiki C − A: overall +0.001 (n.s.), new −0.044, low-history −0.045 (both intervals); uci worse everywhere.
**Supported as worded.** Not run on GoogleLocal (the failure analysis's frozen probe is a partial stand-in, val only).

## 2. Cross-cutting threats

| threat | status | what to do |
|---|---|---|
| Test set seen before pre-registration (round 1 showed wiki/uci patterns) | stated in the report | GoogleLocal is the clean confirmatory result; present wiki/uci as weaker |
| Five seeds, 4 degrees of freedom | stated | report per-seed values next to every primary result; sign counts (5/5 → one-sided p = 1/32) |
| Many secondary comparisons, uncorrected | stated | count them in the paper; call single-group hits leads |
| Hyperparameters never tuned (A or B) | stated | scope every claim to "default configuration"; F3 is a partial check on wiki only |
| Hardware nondeterminism (wiki seed 0: 0.445 L40S vs 0.434 H100) | stated | never pair across machines (already the rule) |
| Early stopping on a 2,000-event val subsample with patience 5 | affects C1, C2, C3, C6 | learning-curve check [no GPU]; F1 |
| Mechanism evidence is validation-only and its code is not in the repo | affects C3, C4 | ask the team for `fa_core.py`; label exploratory |
| "JEPA" in general vs our instantiation | wording | "TG-JEPA (our configuration)" throughout |

## 3. What the current follow-up plan buys

| block | closes | does not close |
|---|---|---|
| F0 | a Colab reference; a weak reproduction | an independent replication (same seeds) |
| F1 | C6 | convergence beyond 50 epochs |
| F2 | uci collapse question (if RankMe shows collapse prevented) | anything on GoogleLocal |
| F3, F4 | "the null depends on one default" — on wiki | GoogleLocal, where C1 lives |
| F5a | C4 for new pairs inside a trained model, wiki | matched negatives |
| F5b | C4 on GoogleLocal (pilot unless ≥ 3 seeds); a D − A reproduction | matched negatives; probably only 1–2 seeds in time |

Nothing in the plan addresses C1's main threat (early stopping) or C2's missing interval; both need only the
round-2 run files.

## 4. Proposed changes before launch (decisions for the team)

1. **Get the round-2 run archive** (`archive/round2_runs_logs_no_ckpt.tar.gz`, 30 MB) from Maleeka and run the
   **[no GPU]** checks: GoogleLocal learning curves (C1), bootstrap for A_long − A and train minutes (C2), sign counts.
   Highest value per hour of everything here.
2. **Run the follow-ups on seeds 5–9 instead of 0–4.** F0 then becomes an independent replication of round 2's wiki and
   uci B − A, including the low-history lead (C5), at no extra cost. Pre-register **one** confirmatory test for it now:
   wiki low-history B − A > 0 with both 95% intervals above 0 (single test, α = 0.05). Every other paired comparison
   is unaffected (variants and references share seeds). Cost: we lose the seed-matched Colab-vs-Sherlock check, which
   only measured hardware noise.
3. **Replace F5b (GoogleLocal paths, ~10 GPU-hours per seed) with an early-stopping check on GoogleLocal, unless the
   no-GPU learning curves settle it.** A and B at fixed length (`train.min_epochs=50`), seeds 5–7; B needs
   `pretrain_jepa` per seed (~2.4 h) unless Maleeka's round-2 checkpoints are used. This tests C1 directly; F5b tests a
   secondary claim. Keep F5a (wiki paths, cheap).
4. **Benchmark path features first** (notebook cell 8b). If they add more than ~25% to a GoogleLocal epoch, F5b cannot
   finish even one seed in time.
5. **Paper wording now, whatever the runs show:** "epochs" not "compute" (C2); "our configuration" (C1, C3); "against
   the benchmark's uniform negatives" (C4); "lead" (C5); drop the 10%-label size until F1 (C6).

Changes 2 and 3 alter FOLLOWUPS.md; if accepted they go into its "Changes" section, dated, before any run starts.
