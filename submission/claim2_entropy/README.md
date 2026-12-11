# Claim 2 (target uncertainty): B − A by source-node partner entropy

Pre-registered test of Claim 2: JEPA's per-query disadvantage vs scratch (B_jepa_ft − A_scratch reciprocal rank)
grows with the entropy of the source node's training-period partner distribution. Everything is specified in
`PREREG.md` (written before any seed 5-9 result existed and before any B − A by entropy was computed).

## Files

| file | what |
|---|---|
| `PREREG.md` | pre-registration: entropy definition, bins, statistics, decision rule, confound control |
| `analyze_entropy.py` | the analysis (CPU, ~1 min for both datasets) |
| `test_analyze_entropy.py` | unit tests (synthetic stream + fake run dirs with a known slope) |

## Command for the lead (once the seed 5-9 runs are in `colab_results`)

From the repo root. The event data are TGB's own edge-list zips (about 40 MB each); `--download` fetches them into
`--data-root` if they are not there (a copy already exists in the scratchpad path below on this machine).

```bash
cd tg-jepa   # repo root
PYTHONPATH=. python submission/claim2_entropy/analyze_entropy.py \
  --runs-root colab_results/runs_colab \
  --data-root colab_results/tgb_data --download \
  --datasets tgbl-wiki-v2 tgbl-uci --seeds 5 6 7 8 9 \
  --out submission/claim2_entropy/results
```

- `--runs-root` must be the directory that contains `tgbl-wiki-v2/` and `tgbl-uci/`, each with
  `A_scratch/seed{5..9}` and `B_jepa_ft/seed{5..9}` (adjust if the download lands at a different depth).
- Optional single-commit check (same as `scripts/stats.py`): add `--logs <logs root> --code-commit <commit>`.
- Data: pass `--download` to fetch the TGB edge lists into `--data-root`.
- If py-tgb is installed, `--loader tgjepa` loads the stream through the repo's `load_dataset` instead.

Outputs in `results/`: `claim2_entropy.md` (tables), `claim2_entropy.json` (everything, incl. per-seed values),
`<dataset>_test_train_entropy.png` (mean B − A per entropy quintile + no-history group).

The primary result is the row "slope of B − A on H (PRIMARY)" of the **test / training-split entropy** block for each
dataset, with the verdict from PREREG's rule, then the "controlled" row (H coefficient with log(1+n) and
`repeated` as covariates) and the Holm line. Everything else is secondary or sensitivity.

Tests: `PYTHONPATH=. python -m pytest -q submission/claim2_entropy/test_analyze_entropy.py` (8 pass, including an end-to-end run on a fake TGB csv + fake A/B run dirs with a known slope of -0.05).

## How alignment is guaranteed

- Runs are loaded with `scripts/stats.py`'s `load_pair` (same event_idx / t / groups in every run, no NaN rr,
  per-run MRR equal to `metrics.json`), so rr arrays, event_idx and the bootstrap timeline are in one time order.
- The event stream is read from TGB's csv with py-tgb 2.x's exact preprocessing (`dst += src.max() + 1`,
  split at `np.quantile(t, [0.70, 0.85])`) and is then checked against the run files before any statistic:
  `event_idx` equals the split's indices, `t` at event_idx equals the npz `t` (round-2 files), `repeated` and
  `low_history` recomputed from the stream equal the npz labels (and `src_num_past` when present), and every training
  event is strictly earlier than every query. Any mismatch aborts.
- In TGB's encoding sources and destinations have disjoint ids on both datasets, so "u's partners" = the
  destinations of u's events.

## Dry run (NOT EVIDENCE)

`dryrun/out/claim2_entropy.md` is the full pipeline on the round-1 archive (seeds 0-4, older code with known bugs).
All stream checks passed on both datasets and both splits, which validates the loader and alignment. Its numbers must
not be quoted as results.

## Review

Codex reviewed PREREG + code for leakage and alignment (`codex_review.txt`, 10 findings, no temporal leakage in the
entropy covariate itself). Fixed (PREREG Amendment 1): default seeds 5-9 with other seeds never loaded; claim-level
decision computed; activity-control rule = controlled t-interval alone; Q5 − Q1 literal (undefined when ties empty
Q1, as on wiki where ~40% of queries have H = 0; "top − lowest occupied" reported as exploratory); sensitivity
entropy keeps the training cohort and control; undefined intervals -> "indeterminate"; chronological-order check.
Not changed, only documented: `repeated` and the quintile edges are retrospective controls/strata (PREREG-registered);
bootstrap resamples with an undefined slope keep `scripts/stats.py`'s denominator convention and are counted in the
report (0 in the dry run).

Outputs: the "Claim-level decision" line at the end of `claim2_entropy.md` applies PREREG's rule to both datasets.
