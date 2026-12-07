# Why did JEPA lose to CPC on new pairs?

Follow-up to round 2, for `failure_analysis_prompt.md`. Exploratory: the round-2 verdict ("not supported") does not change.
Validation data only; the test set was not used. Run on Modal on 2026-12-06: 5.15 L40S GPU-hours for the final jobs, **$12.25** including trials.

## Short answer

1. **JEPA falls behind during pretraining, not during fine-tuning.** Ranking places directly with the pretrained models gives
   CPC 0.383 MRR and JEPA 0.246. With a small scorer on frozen encoders the gap is 0.110, and after full fine-tuning 0.033.
2. **"JEPA learns broad taste but not exact ranking" is at most half right.** JEPA does learn some broad taste, but less than CPC, so it is behind on both. It predicts the broad
   group of the next place correctly 26% of the time (random encoder 8%, CPC 39%, simply counting the user's past groups 55%).
3. **Of the inputs we tested, paths between the user and the candidate place add the most.** A small scorer on popularity, recency and three-hop
   path counts (user → place → other user → candidate place), with no learned embeddings, reaches **0.537** MRR. Our best
   fine-tuned model (CPC) has 0.477. Frozen CPC plus the path features reaches **0.565**. The whole gain comes from queries where such a path exists.
4. **Missing paths are a weakness of both models, not the reason JEPA lost to CPC.** With the same features added to both frozen encoders, CPC is still
   ahead by 0.027 (t interval [+0.023, +0.032]).
5. **Recommended next step: give the scorer the path features.** The JEPA + CPC hybrid comes second.

## What was run

GoogleLocal (every pair is new) is the main test; tgbl-wiki-v2 is a side check on repeated and new pairs.
Round-2 checkpoints, seeds 0–4. `PROTOCOL.md` fixed the methods before the full run.

- **Events:** 65,588 GoogleLocal and 21,621 wiki validation events. The 2,000 events used to pick the best epoch are left out.
- **Intervals:** "t" covers differences between the 5 seeds. "Bootstrap" resamples blocks of 500 events, 10,000 times, as in round 2. No correction for many comparisons.

**Checks**
- Re-scoring the saved GoogleLocal models gives exactly the round-2 numbers (0 of 67,588 events differ). On wiki (H100 in round 2, L40S here)
  101–382 of 23,621 events per model get a different rank; no model's MRR moves by more than 0.00005.
- The new probe code gives 0.525 MRR on wiki with frozen JEPA (mean of 5 seeds), against 0.531 for round 2's `C_jepa_frozen`.
- The path count of the true place was recomputed from the raw file by separate plain-Python code (`check_paths.py`, 1,500 queries): same values, and
  only events strictly before the query time are used. The other two path features were not recomputed separately, but an independent code review found no leak.
- The benchmark does not publish GoogleLocal validation candidates. We use its own recipe; the same generator reproduces the published test candidates exactly.
- Two independent reviewers checked this report: one recomputed the main numbers from the raw outputs, one challenged the conclusions. Their corrections are included.

## 1. Where does CPC's advantage appear? (GoogleLocal, MRR)

| stage | random / scratch | JEPA | CPC | CPC − JEPA | t interval | bootstrap interval |
|---|---|---|---|---|---|---|
| pretrained model ranks directly, no labels | 0.042 | 0.246 | 0.383 | **+0.137** | [+0.124, +0.151] | [+0.134, +0.141] |
| frozen encoder + small scorer | 0.197 | 0.301 | 0.411 | **+0.110** | [+0.094, +0.126] | [+0.107, +0.113] |
| fully fine-tuned (round-2 models) | 0.462 | 0.444 | 0.477 | **+0.033** | [+0.028, +0.037] | [+0.031, +0.035] |

CPC is ahead on all 5 seeds at every stage. The first two "random" numbers use the untrained starting weights; the third is the model trained from scratch.

**The first row favours CPC by design:** its loss trains exactly this kind of ranking (the true place against others), while JEPA's loss never sees a wrong place.
The second row is the fairer comparison of the embeddings, and CPC is still ahead there by 0.110.

- **JEPA's prediction is close to almost every candidate.** Its predicted place has cosine 0.77 with the true place but also 0.67 with the average wrong
  place. For CPC: 0.53 and 0.31. The raw gap to the hardest wrong place is similar (JEPA −0.080, CPC −0.092), but
  CPC's cosines are more spread out, so the ranks are the fair comparison.
- **It is not only popularity.** Against wrong places with similar popularity (and, when possible, similar recency), the pretrained CPC model wins
  83% of comparisons and JEPA 67% (49,591 queries, 76% of all). After fine-tuning: 90% and 89%.
- **It is not collapse.** At the end of pretraining, RankMe is 111 for JEPA and 126 for CPC (out of 172), the average cosine between embeddings is 0.19 and 0.22, and the
  standard deviation is 0.57 and 0.46.
- **It is not clearly training time.** Fine-tuned JEPA picked epochs 25–41 of at most 50 and CPC 9–25, so JEPA runs did not hit the limit. Longer pretraining was not tested.
- **Where the gap is:** it is there for every user-history length. After fine-tuning it is largest for rarely visited places (+0.063 with 3–4 earlier
  visits; no place here has fewer than 3) and gone for places with 50 or more (−0.002, interval includes 0).

- **Checks on the direct ranking.** The first-horizon target is the true next place for every validation query. In training it is the event's own partner for 94.5% of user anchors
  and 99.3% of place anchors (the rest share a timestamp with another event); this is the same for JEPA and CPC. At most 3 queries per model have a tie. No user or candidate has an empty history, so that slice could not be tested on GoogleLocal.

**Wiki tells a different story.** CPC is slightly ahead when the pretrained models rank directly (+0.024, t interval [+0.019, +0.029], 5 of 5 seeds), about level in the frozen
probe (+0.007, t interval includes 0) and not ahead after fine-tuning (−0.033, t interval [−0.080, +0.014]). On wiki new pairs the gap is about 0 at every stage. So a CPC advantage that survives fine-tuning
is seen only on GoogleLocal, and a lead after pretraining does not always carry over.

## 2. Broad preference or exact ranking?

GoogleLocal has no categories, so we built 100 groups of places often visited by the same users, from the first 70% of training events. **These are a
stand-in, not real categories.** A simple linear classifier then predicts the group of the next place from the frozen user embedding (62,218 queries, 95%).

| predictor | top-1 | top-5 |
|---|---|---|
| most common groups overall | 4% | 25% |
| random encoder | 8% | 25% |
| **JEPA** | **26%** | 46% |
| **CPC** | **39%** | 61% |
| counting the groups of the user's last 32 places | **55%** | 75% |

JEPA does learn some broad preference (well above random), but less than CPC. A linear classifier recovers much less from either embedding than a simple count of the
user's past groups. The information may still be in the embeddings in a form a linear classifier cannot read; we did not test that.

**Do the models use the user's history?** Yes, strongly.
- A scorer that only sees the place gets 0.180 (JEPA) and 0.184 (CPC). Adding the user embedding gives 0.301 and 0.411.
- Swapping in the history of another, equally active user drops fine-tuned CPC from 0.473 to 0.081, and fine-tuned JEPA from 0.438 to 0.084
  (58,534 queries, 89%, where an equally active user was found in all 3 draws).
- Shuffling which places and users appear in the histories, with the timing and lengths kept, drops fine-tuned CPC from 0.470 to 0.106–0.137
  (fixed subset of 20,000 queries, 3 shuffles).
  So the models rely on *who and what* is in the history, not just on activity. Swaps and shuffles create inputs the models never saw, so read them as sensitivity checks.

## 3. What does the graph add?

Same small scorer, same candidates; "added" means on top of the row above.

| input (GoogleLocal) | MRR | added | win rate vs. matched places |
|---|---|---|---|
| place popularity and recency | 0.213 | | 60% |
| + user activity | 0.215 | +0.002 | 60% |
| **+ three-hop paths** | **0.537** | **+0.323** (bootstrap [+0.318, +0.327]) | 77% |
| frozen JEPA + paths | 0.539 | +0.002 over the features alone (t interval includes 0) | 81% |
| **frozen CPC + paths** | **0.565** | +0.028 over the features alone; +0.088 over fine-tuned CPC (t interval [+0.083, +0.093]) | 88% |
| fine-tuned CPC, no paths (round 2) | 0.477 | | 90% |

**Why paths are so strong here.** In the 1,500-query check, 56% of true next places are linked to the user by such a path, but
only 1.5% of the wrong places, which are drawn uniformly at random.

| GoogleLocal, MRR | a path exists (36,654 queries) | no path (28,934 queries) |
|---|---|---|
| popularity, recency, user activity | 0.285 | 0.125 |
| + three-hop paths | **0.886** | 0.096 |
| frozen CPC | 0.557 | 0.228 |
| frozen CPC + paths | 0.856 | 0.198 |
| fine-tuned CPC (round 2) | 0.618 | **0.299** |

- **The trade-off:** paths settle the queries that have one, and hurt a little on the other 44%. The fine-tuned model is clearly better there.
- **Against wrong places of similar popularity,** the fine-tuned model also wins more often: 90%, against 88% for frozen CPC + paths and 77% for the path scorer alone.
- **So the two kinds of information add up,** and a model trained with both might do better than either. With harder wrong places the path advantage would probably shrink.
- **Our encoder does not get these paths as an input.** It encodes the user and the place separately, so any link between their histories has to be learned indirectly
  through the ID embeddings. The fine-tuned models may learn part of it (0.618 with a path, 0.299 without).

**Wiki (1,975 new pairs, 19,646 repeated pairs):**

| model | overall | repeated pairs | new pairs |
|---|---|---|---|
| features without repeat count or paths | 0.319 | 0.345 | 0.061 |
| + three-hop paths | 0.364 | 0.391 | **0.098** |
| + repeat count, no paths | **0.805** | 0.882 | 0.040 |
| fine-tuned JEPA (round 2) | 0.562 | 0.611 | 0.076 |
| fine-tuned CPC (round 2) | 0.529 | 0.574 | 0.076 |

Counting repeats explains most of the overall score on wiki but hurts new pairs. Paths help new pairs: +0.036 (bootstrap [+0.027, +0.046], t interval [+0.033, +0.039]).

## Examples of ranking failures (GoogleLocal, seed 0, fine-tuned)

- **CPC ranks the true place first, JEPA below 10th:** 1,240 queries (1.9%). The reverse: 656 (1.0%).
- **Both rank it below 10th:** 10,244 queries (15.6%). Only 20% of these have a path from the user to the true place, against 56% of all queries. These places have also been visited less: 11 earlier visits on average, against 21.
- Example, event 1842084: the user has 52 earlier visits, the place 16, and 9 paths connect them. CPC ranks it 1st, JEPA 20th.
- Example, event 1805295: 5 earlier visits by the user, 5 to the place, no path. JEPA ranks it 22nd, CPC 18th.

## What we decided before the run, and what happened

| rule in `PROTOCOL.md` | result |
|---|---|
| JEPA's direct-ranking MRR and margin are below CPC's, but it predicts groups at least as well → try the hybrid | **Not met.** Its MRR is lower, but its raw margin is not (−0.080 against −0.092), and it is worse at groups (26% against 39%). Our rule is stricter than the task prompt, which asks only for some evidence of broad preference plus weak ranking. JEPA has some, so under the prompt's wording the hybrid is still a reasonable second step. |
| CPC is ahead only after fine-tuning → look at training length | **Not met.** CPC is ahead from the start. |
| Paths help beyond popularity, and on top of the embeddings → improve the pair scorer | **Met** on GoogleLocal, clearly. On wiki, met for new pairs only. |
| Popularity nearly matches the encoders → little left to explain | **Not met on GoogleLocal:** popularity and recency 0.213, frozen JEPA 0.301, frozen CPC 0.411. **Met on wiki new pairs for the frozen encoders:** popularity and recency 0.057, JEPA 0.058, CPC 0.059, random 0.063. Fine-tuned models reach 0.076. |

## Next step

1. **Add the three path features to the scorer and train the full model.** The scorer already has an optional pair-features input (`pair_feats`), so this is a
   small code change. A seed-0 pilot of "scratch + paths" and "CPC + paths" on GoogleLocal would take about 3–4 L40S GPU-hours, roughly $8.
   Five seeds of both: about 16 GPU-hours, roughly $37 (estimated from the round-2 run times).
   Choose everything on validation, then run the test set once.
2. **Hybrid (JEPA + CPC):** second. Nothing here shows whether it would beat CPC alone. One warning sign: on top of all the features, frozen JEPA adds only +0.005 (0.542 against 0.537), while frozen CPC adds +0.032 (0.569).

## Limits

- Exploratory, validation only, many comparisons. Do not present these as confirmed test results.
- No fully fine-tuned model with path features was trained. The 0.565 comes from frozen CPC embeddings plus a small scorer.
- The wrong places are uniform random ones. Paths use the last 32 events of each node.
- The place groups are built from shared visits, not real categories, and probably also reflect location.
- Compared with round 2, the probes reuse 10 sets of random wrong places instead of drawing new ones every epoch.
- On wiki, the scorers on features without the repeat count were still improving slowly at the 50-epoch limit, so their scores are probably a little too low. On GoogleLocal all scorers stopped well before the limit.
- uci was not included.

## Files

- `PROTOCOL.md`: the plan, and what changed before the full run.
- `results/tables.md`: all tables, including history-length slices, matched-place coverage and wiki. `results/results.json`: every number.
- `fa_core.py`, `modal_app.py`, `analyze.py`, `check_paths.py`: the code. `raw/`: per-query outputs from the jobs.
- Modal volume `tgjepa-followup`: the uploaded checkpoints and the same outputs.
