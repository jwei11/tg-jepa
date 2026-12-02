# Round-1 results (reference only)

`runs_no_ckpt_20261112-234822.tar.gz` (9.1 MB, 1,061 files) is the first round's `runs/` and `logs/` trees from
Modal, without checkpoints. Extract it **outside** the repo's `runs/` so it cannot be mixed with this round's runs:

```bash
mkdir -p /tmp/round1 && tar xzf reference/runs_no_ckpt_20261112-234822.tar.gz -C /tmp/round1
python scripts/summarize.py --runs /tmp/round1/runs --delta B_jepa_ft C_jepa_frozen D_cpc_ft --ref A_scratch
```

Contents:
- `runs/tgbl-wiki-v2/`, `runs/tgbl-uci/`: the 8 supervised setups (A/B/C/D, with and without pair features) ×
  seeds 0–4 (`metrics.json`, `config.yaml`, `rr_{val,test}.npy`, `groups_{val,test}.npz`); EdgeBank
  (`edgebank_unlimited`, `edgebank_tw`, seed 0, same files); and `pretrain_jepa` / `pretrain_cpc` × seeds 0–4
  (`metrics.json` with per-epoch collapse metrics, `config.yaml`; no rr files).
  Code commits (`code_commit` in `logs/.../status.json`): wiki learned-model and pretraining runs `9874b7c`; uci
  learned-model and pretraining runs `4208591` (uci with `use_edge_feat: false`); GoogleLocal pretraining `9874b7c`;
  EdgeBank and TGB-reference runs: wiki `7ae4904`, uci `9874b7c` (EdgeBank never uses edge features).
- `runs/GoogleLocal/`: `pretrain_jepa` seeds 0–1 and `pretrain_cpc` seed 0 (`metrics.json`, `config.yaml`).
  Other GoogleLocal pretrains were stopped by the user mid-run; no fine-tunes.
- `logs/runs/...`: per-attempt Modal logs (`attempt<n>.log`, `attempt<n>.json` with argv, commits, GPU,
  wall-clock, utilisation, memory) and `status.json`.

Use these for: comparing this round's gates (section 5a of `HANDOFF.md`), testing `scripts/stats.py` and
`scripts/time_bins.py` on real data, and the "What changed since round 1" note in the final report. **Never** put
round-1 numbers in the final report's result tables.

GoogleLocal note: every (user, place) pair occurs once, so it has no repeated pairs at all (test: 43,546 events, all
new; 4,933 low-history). The round-1 GoogleLocal pretraining `metrics.json` files show the JEPA RankMe dip in the
first epochs and the recovery (section 7 of `HANDOFF.md`).

Round-1 test MRR (seed 0 / mean of 5 seeds):

| setup | tgbl-wiki-v2 | tgbl-uci |
|---|---|---|
| A_scratch | 0.4376 / 0.4456 | 0.2362 / 0.2318 |
| A_scratch_pairfeats | 0.7988 / 0.8009 | 0.4423 / 0.4449 |
| B_jepa_ft | 0.4933 / 0.4943 | 0.2343 / 0.2242 |
| C_jepa_frozen | 0.4297 / 0.4443 | 0.1778 / 0.1637 |
| D_cpc_ft | 0.4785 / 0.4892 | 0.2283 / 0.2217 |
| B_jepa_ft_pairfeats | 0.7983 / 0.7980 | 0.4462 / 0.4435 |

Round-1 `epochs_run` per seed (seeds 0–4), useful for orientation on A_long:
wiki A [20, 18, 15, 21, 30], B [42, 31, 26, 29, 29] (median 29); uci A [14, 19, 15, 18, 9], B [10, 28, 13, 19, 14]
(median 14).

Wiki test groups (seed-independent): 23,621 events, 21,077 repeated, 2,544 new, 2,493 low-history.
uci test groups: 8,976 events, 6,399 repeated, 2,577 new, 430 low-history.
