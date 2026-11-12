You are running the experiments for TG-JEPA, a CS224W course project. The code for the core method is written and unit-tested on synthetic data; no real results exist yet. Your job is to produce them on this machine, carefully enough that the numbers can go straight into a report, and to add the few pieces the project proposal promises that the repo does not have yet.

## The question

Does JEPA-style self-supervised pretraining of a temporal-graph history encoder improve future link prediction over training the same backbone from scratch? The metric is MRR against each benchmark's official negatives, reported overall and for three event groups: repeated pairs, new pairs, and low-history source nodes (fewer than 5 earlier events).

The hypothesis from the proposal is: Δ = MRR(B) − MRR(A) is positive on new pairs and on low-history nodes, with no loss above 0.01 MRR on repeated pairs. A null or negative result is a perfectly acceptable outcome; I want to know what is true, not a favourable table.

The setups are:
- A: supervised from scratch (reference)
- B: JEPA pretrain, then fine-tune
- C: JEPA pretrain, encoder frozen, scorer only (measures what pretraining alone learns)
- D: CPC-style InfoNCE pretrain, then fine-tune (control: same anchors, targets and predictor as JEPA, different loss; tests whether any gain is specific to JEPA)

Each has a variant with `scorer.pair_feats=true`, which adds pair co-occurrence counts to the scorer. These variants are a diagnostic outside the proposal.

## Start here

Read `README.md` in full before doing anything; it documents the commands, the run-dir layout, the design decisions and the full sweep script. Then read `configs/base.yaml`, `tgjepa/train/pretrain.py` and `tgjepa/train/supervised.py` so you know what each run does.

Set up the environment as the README describes and run `python -m pytest -q`. The pins in `pyproject.toml` were chosen on Windows with an RTX 2070 SUPER (torch 2.6.0, CUDA 12.4 wheels). If a pin will not install on this machine, use the nearest version that does and record exactly what you changed. All tests must pass before you go further.

## Sanity gates before the sweep

Do these in order, on `configs/wiki.yaml`, and stop to investigate if any fails:

1. Run `scripts/run_edgebank.py`. This also downloads the dataset, which must be finished before you launch anything in parallel.
2. Run `scripts/edgebank_tgb_reference.py` with `--bs 1` and with `--bs 200`. With `--bs 1` it should match `run_edgebank.py` to 4 decimals. With `--bs 200` it should reproduce the TGB leaderboard EdgeBank values for tgbl-wiki; look those up rather than trusting memory. This is the check that the evaluation pipeline is correct.
3. Run one seed of `A_scratch` and one of `A_scratch_pairfeats`. Confirm the loss falls, validation MRR rises, and the group sizes in `metrics.json` add up. Compare both test MRRs with EdgeBank and with the published DyGFormer and TGN results for tgbl-wiki on the TGB leaderboard (look them up). The encoder here is per-node; DyGFormer's pair co-occurrence signal exists only through `scorer.pair_feats`, so expect `A_scratch_pairfeats` to be the closer match and plain `A_scratch` to be lower. Report the gap and your reading of it. Do not tune hyperparameters to close it; if the gap looks like a bug rather than an architectural difference, stop and tell me.
4. Run one seed of `pretrain_jepa`. Read the per-epoch collapse metrics in its `metrics.json` (context RankMe, mean per-dimension std, mean pairwise cosine, target RankMe) and the valid-target fraction per horizon. If the representations have collapsed, tell me before spending compute on fine-tuning from them.

Note the wall-clock time of each run so you can plan the sweep.

## The main sweep

Run the sweep in the README's "Pretraining" section: 5 seeds (0 to 4), 10 supervised runs and 2 pretraining runs per seed, on tgbl-wiki-v2. Then do the same on `configs/uci.yaml`. First confirm that `tgbl-uci` loads with the installed py-tgb; if it does not, tell me rather than substituting another dataset.

Constraints that matter for the comparison to be valid:

- Use the default hyperparameters for the main sweep. Do not tune anything for it.
- Run setup A on this machine alongside B, C and D, so the paired deltas are free of hardware and software differences.
- Fine-tune seed k must use the pretraining checkpoint of seed k.
- Leave `train.max_minutes` and `pretrain.max_minutes` at null. A capped pretraining run truncates the LR and EMA schedules.
- Never select anything on test metrics. Early stopping already uses a validation subsample; any other choice you make must use validation numbers.

You have more compute than the machine this was developed on, so parallelise across runs, not within them. Each run is one single-GPU process; pin processes with `CUDA_VISIBLE_DEVICES`. The dependency structure is: A runs and both pretraining runs for a seed are independent, and the B, C and D fine-tunes need that seed's pretraining checkpoint to be complete. Two things to avoid:

- Never have two processes write to the same `runs/<dataset>/<setup>/seed<k>/` directory. Starting a run deletes the previous results in its directory.
- There is no resume. A run that dies must be rerun from the start, and fine-tuning refuses a pretraining checkpoint not marked `completed`. Do not pass `--allow-incomplete-pretrain` to get around a crashed pretrain; rerun it.

Write the launcher as a script and keep per-run logs, so that I can see exactly what was executed.

## After the main sweep

The project proposal commits to the following, in this order. Give every variant its own setup name, for both the pretraining run and the fine-tune, so nothing overwrites the main results. Fine-tuning rejects a pretraining checkpoint whose `model` config differs, so every L or d variant needs its own pretraining run and its own setup A reference.

1. Scale to tgbl-review-v2. This matters most: Wikipedia and UCI are mostly repeated pairs, while almost all Review test edges are new pairs, which is where the hypothesis is tested. The loader maps the name, but there is no config and nothing has been tested at this size (about 4.9M edges, 353k nodes). Add `configs/review.yaml`, check memory and evaluation time on one seed of A first, then run A to D with 5 seeds. Make any code changes needed for scale as separate commits with tests.
2. Ablations on tgbl-wiki, each comparing B against A under the same setting, 5 seeds:
   - history length `model.L` in {16, 32, 64, 128}
   - predictor: `predictor.type=mlp`, and `predictor.n_layers` 2 against 4
   - fine-tuning on 10% against 100% of training edges. This option does not exist. Implement it as a config key that subsamples training events with a fixed seed for the supervised stage only (pretraining still sees all training events), with a test, and apply it to A as well as B.
   - width `model.d` in {128, 172, 256}
   - horizons `pretrain.horizons`: [1] and [1, 2] against the default [1, 2, 4, 8]
3. GoogleLocal from TGB-Seq. The repo has no loader for it. Write one that produces the same `TGData` structure with the benchmark's official split and negatives, with tests, and show it to me before running the sweep on it.
4. `pretrain.var_weight=0.1`, only if the collapse metrics show collapse.
5. More seeds (5 to 9) on wiki if the 5-seed intervals are too wide to separate the setups.

Fine-tuning from the EMA target encoder (`--init-encoder-key target_encoder`) is available as an extra diagnostic outside the proposal; run it only if compute is left over, and label it as such.

If you run short of compute or time, stop at the end of whichever item you are on and tell me what is left, rather than running the remaining items with fewer seeds.

## If something looks wrong

If you find a bug, or a result that is implausible (a setup far above published numbers, identical metrics across seeds, a frozen encoder beating fine-tuning by a wide margin), investigate before continuing. If the code needs a fix, make it a separate commit with a test, rerun every run the bug could have affected, and tell me what changed. Do not commit `runs/` or `data/`.

## What I want back

- The output of `scripts/summarize.py` for each dataset, on test and with `--split val`, plus the paired delta tables against `A_scratch` and `A_scratch_pairfeats` as in the README. Include the seed lists and any `!T`, `!I` or `!S` flags as printed.
- A short written reading of the results that tests the hypothesis directly: for each dataset, whether Δ = MRR(B) − MRR(A) is positive on new pairs and on low-history nodes, and whether the loss on repeated pairs stays within 0.01 MRR. Say which differences the paired confidence intervals support and which they do not, and what C and D show about whether any effect comes from the JEPA objective or from pretraining in general.
- The baseline comparison from gate 3: our A numbers next to the published DyGFormer, TGN and EdgeBank numbers, with sources.
- One table per ablation, with the same per-group breakdown.
- The pretraining collapse metrics at the final epoch for each pretraining setup and seed.
- The environment (GPU, driver, Python and package versions, deviations from the pins), the git commit each run used, per-run wall-clock times, and the launcher script.
- Every code change you made, as commits, with a one-line description of each.
- A list of anything that failed, was rerun, or was skipped, and why.
- The `runs/` directory packed as an archive, with the checkpoints excluded if size is a problem, so I can recompute deltas from the `rr_*.npy` files.
