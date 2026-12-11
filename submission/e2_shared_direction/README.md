# E2: does a shared direction dominate JEPA's direct ranking? (real data, exploratory)

Follows E1 (`../e1_synthetic/RESULTS.md`): in the synthetic "hub" geometry the JEPA predictor's cosine to the
true partner was barely above its cosine to wrong nodes, because a direction shared by all targets dominated.
E2 asks whether removing such a direction (projecting it out of the prediction and of every candidate embedding)
restores direct-ranking MRR in the real wiki / uci JEPA checkpoints (seeds 5-9).

- `PREREG.md` — pre-registration (written 2026-12-10T02:17Z, before any code or real number). Design, arms,
  statistic (paired per-seed differences, 95% t-interval, Holm over 2 datasets x 2 arms), support/refutation rules.
- `e2.py` — implementation. Validation split only, fixed 5,000-event subsample, TGB official candidates,
  ŷ = predictor(context encoder) at horizon 1, z_c = EMA target encoder on each candidate's history before t,
  score = cosine. Shared directions (mean, PC1, top-3 PCs) are fit only on target embeddings of training events.
- `test_e2.py` — unit tests (projection correctness, train-only fitting, scoring, ranking ties, Holm/t stats).
- `smoke/` — CPU smoke run on the repo's synthetic stream with 1-epoch toy checkpoints (checks plumbing only;
  its numbers mean nothing).
- `run_on_colab.sh` — exact commands for the real run (GPU, repo at /content/tg-jepa).
- `codex_impl.txt` (Codex draft), `codex_review.txt` (independent Codex review: no leakage found; 1 blocker +
  7 should-fix items), `codex_fix.txt` (fixes). The pre-run clarifications are logged as deviation D1 in PREREG.md.

Status: the real run has not been done locally (py-tgb and the TGB files are not installed here, and the
checkpoints had not arrived). Results go to `results.json` / `results.npz` / `run_log.txt` once the lead runs
`run_on_colab.sh`.
