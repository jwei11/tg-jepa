# DATA and METHOD notes for the TG-JEPA paper (label: method)

Path shorthands (every path below is absolute once these are expanded):
- `$R` = `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean` (repo; code cited at the frozen commit
  `c669e8a4b895a93ae9ff4f26dc47507886a96aac`; `git diff c669e8a -- tgjepa configs pyproject.toml scripts/train_supervised.py
  scripts/pretrain.py scripts/run_edgebank.py scripts/edgebank_tgb_reference.py` is empty, so working-tree line numbers = c669e8a line numbers)
- `$V` = `$R/.venv/lib/python3.10/site-packages` (installed py-tgb 2.3.0 source, read for the split / negative / evaluator rules)
- `$M` = `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa/docs/milestone`
- `$S` = `docs/paper_report/notes/scripts/method` (copied here from the temporary workspace where they were written)
  (my read-only check scripts; numbers marked "recomputed" come from them)

Model architecture and every hyperparameter are identical in round 1 and round 2: `git diff 9874b7c c669e8a -- tgjepa/models configs`
only adds `deterministic`, `use_edge_feat`, `train.min_epochs` (all with old-behaviour defaults) and uci's `use_edge_feat: false`.

---------------------------------------------------------------------------------------------------------------------

## 1. Datasets

### 1.1 Overview table

| | tgbl-wiki-v2 | tgbl-uci | GoogleLocal (TGB-Seq) |
|---|---|---|---|
| Source | py-tgb 2.3.0 (`$R/pyproject.toml:16`), served as py-tgb name `tgbl-wiki`, data version 2 (`$R/tgjepa/data/datasets.py:94-96`; `$V/tgb/utils/info.py:54`); file `tgbl-wiki-v2.zip` (`$V/tgb/utils/info.py:29`) | py-tgb 2.3.0, `tgbl-uci`, data version 1 (`$V/tgb/utils/info.py:28,53`) | HuggingFace dataset repo `TGB-Seq/GoogleLocal` at pinned revision `c818133589f185c48c7e0e602f92d32dffe302cb`, files `GoogleLocal.csv` (sha256 `594ea945…1402`) and `GoogleLocal_test_ns.npy` (sha256 `4d492e08…08b7`), sha256-checked on load (`$R/tgjepa/data/tgbseq.py:32-43, 54-68`) |
| Domain | users editing Wikipedia pages (bipartite user→page) | UCI online-community messages sender→receiver | users reviewing places on Google Maps (user→place) (`$R/tgjepa/data/tgbseq.py:8-9`) |
| Node ids (num_nodes = max id + 1) | 9,227: users 0–8,226 (8,227), pages 8,227–9,226 (1,000) | 3,799: senders 1–1,899 (1,350 occur as src), receivers 1,901–3,798 (1,862 occur as dst); ids 0 and 1,900 unused | 473,581 ids: users 267,337–473,580 (206,244), places 1–267,336 (267,336); id 0 unused |
| Events | 157,474 | 59,835 | 1,913,967 |
| train / val / test | 110,232 / 23,621 / 23,621 (70.00 / 15.00 / 15.00 %) | 41,884 / 8,975 / 8,976 (70.00 / 15.00 / 15.00 %) | 1,802,833 / 67,588 / 43,546 (94.19 / 3.53 / 2.28 %) |
| Timestamps | seconds, 0 – 2,678,373 (31.00 days) | seconds, 0 – 16,736,181 (193.71 days) | Unix seconds, 662,601,600 (1990-12-31) – 1,396,042,952 (2014-03-28 UTC) |
| Split boundaries (event times) | train ≤ 1,862,652; val 1,862,653 – 2,218,288; test 2,218,300 – 2,678,373 | train ≤ 3,834,783; val 3,834,805 – 6,713,850; test 6,714,637 – 16,736,181 | train ≤ 1,377,798,281 (2013-08-29 17:44:41 UTC); val 1,377,798,285 – 1,387,118,780 (2013-12-15); test 1,387,119,188 – 1,396,042,952 |
| Distinct (unordered) pairs | 18,257 | 20,296 | 1,913,967 (every pair occurs exactly once) |
| Events with the same timestamp as the previous event | 4,717 | 924 | 142,907 |
| Edge features fed to the encoder | 172-dim `msg` per event | none (py-tgb's 1-dim `msg` is the event index; dropped, §1.3) | none (none loaded) |
| Official negatives per val/test event | 999 (= every other page; 2 events per split have 998) | 1,000 distinct receiver ids | 100 (sampled with replacement) |
| Training-negative id range [dst_min, dst_max] | [8,227, 9,226] (1,000 ids) | [1,901, 3,798] (1,898 ids) | [1, 267,336] |

Sources for the table:
- Node/event/split counts, edge_dim and dst range: every run log prints them, e.g.
  `$R/logs/prepare/tgbl-wiki-v2/slurm-54505113-0-r0.log`: `[data] tgbl-wiki-v2: 9227 nodes, 157474 events (train 110232 / val 23621 / test 23621), edge_dim=172, dst range [8227, 9226]`;
  uci: `[data] tgbl-uci: 3799 nodes, 59835 events (train 41884 / val 8975 / test 8976), edge_dim=1, dst range [1901, 3798]`;
  GoogleLocal: `[data] GoogleLocal: 473581 node ids, 1913967 events (train 1802833 / val 67588 / test 43546), edge_dim=0, dst range [1, 267336]`
  (same lines in every `$R/logs/runs/<ds>/<setup>/seed<k>/attempt*.log`; printed by `$R/tgjepa/data/datasets.py:174-180`, `$R/tgjepa/data/tgbseq.py:138-143`).
- Id ranges, distinct counts, time spans, split boundaries, distinct pairs, same-timestamp counts: recomputed from the raw files
  `$R/data/tgbl_wiki/tgbl-wiki_edgelist_v2.csv`, `$R/data/tgbl_uci/tgbl-uci_edgelist.csv`, `$R/data/GoogleLocal/GoogleLocal.csv`
  by `$S/recompute_groups.py` and `$S/raw_stats.py` (numpy only), applying py-tgb's id shift (§1.2). The recomputation reproduces
  the run outputs' group labels exactly (§1.5), which confirms the id mapping.
- Negatives: §1.4.

### 1.2 How the data are built and split

- **wiki / uci (py-tgb):** both are read by py-tgb's `load_edgelist_wiki` (`$V/tgb/linkproppred/dataset.py:302-307`;
  `$V/tgb/utils/pre_process.py:416-438`): `src = column 0`, `dst = column 1 + max(src) + 1` (so sources and destinations get
  **disjoint id ranges**, JODIE-style bipartite reindexing, also for uci, where the same person therefore has one id as sender and
  another as receiver), `t = column 2`, `msg = columns 4:` (wiki: the 172 feature columns; uci: the CSV's `idx` column).
  Raw CSV headers: wiki `user_id,item_id,timestamp,state_label,comma_separated_list_of_features` (176 fields, 172 features);
  uci `u,i,ts,label,idx` (`$R/data/tgbl_*/*_edgelist*.csv` line 1).
- **Split (wiki, uci):** py-tgb `generate_splits(val_ratio=0.15, test_ratio=0.15)` (`$V/tgb/linkproppred/dataset.py:403-437`):
  `val_time, test_time = np.quantile(timestamps, [0.70, 0.85])`; train = `t <= val_time`, val = `val_time < t <= test_time`,
  test = `t > test_time`. Recomputed: wiki val_time 1,862,652.1, test_time 2,218,288.6 → 110,232 / 23,621 / 23,621; uci
  3,834,800.6 / 6,714,558.3 → 41,884 / 8,975 / 8,976 (`$S/recompute_groups.py`). Our loader takes the masks from py-tgb
  (`$R/tgjepa/data/datasets.py:128-130`) and asserts events are time-sorted (`:145`).
- **Split (GoogleLocal):** the CSV's official `split` column (0/1/2 = train/val/test) *is* TGB-Seq's split
  (`$R/tgjepa/data/tgbseq.py:4-5, 106-113`); the loader asserts time order and that val does not precede train (`:109-113`).
  How TGB-Seq chose these boundaries: **UNVERIFIED** (not in the repo).
- **Chronology guard used by pretraining:** train events must be exactly global indices `[0, n_train)` and no val/test event may
  precede a train event (`$R/tgjepa/train/pretrain.py:35-42`). Holds on all three (val starts strictly later than the last train
  time: wiki 1,862,653 > 1,862,652; uci 3,834,805 > 3,834,783; GoogleLocal 1,377,798,285 > 1,377,798,281).

### 1.3 Edge features (and why uci's is dropped)

- wiki: 172-dim real edge feature per event (`edge_dim=172` in every wiki `metrics.json`, e.g.
  `$R/runs/tgbl-wiki-v2/A_scratch/seed0/metrics.json`). (That these are LIWC text features of the edit is literature knowledge:
  **UNVERIFIED** here.) The `state_label` column is not used.
- uci: py-tgb's `msg` is the 1-dim CSV column `idx` = event index 1…59,835, not a feature (`$R/configs/uci.yaml:2-3`; raw CSV
  `idx` range 1–59,835, `$S/raw_stats.py`). In round 1 it was fed raw: "encoder outputs degenerate at initialisation, RankMe ~3 of 172"
  (`$R/configs/uci.yaml:3`; `$R/docs/experiment_report.md:237-242`); the first uci sweep was discarded and rerun after commit
  `4208591` added `use_edge_feat` (default true) and set it false for uci (`$R/configs/base.yaml:9`, `$R/configs/uci.yaml:4`,
  `$R/tgjepa/data/datasets.py:71-74`). The loader still loads the column (log says `edge_dim=1`) but the encoder gets
  `edge_feat=None`: every uci run records `edge_dim: 0` (`$R/runs/tgbl-uci/*/seed*/metrics.json`). After the fix, initial RankMe
  is 90.2–96.3 (§7).
- GoogleLocal: no node or edge features loaded (`$R/tgjepa/data/tgbseq.py:19, 120`), as on the TGB-Seq leaderboard.
- No dataset has node features; the model's only node-level input is a learned ID embedding (§2).

### 1.4 Official evaluation negatives

- **wiki / uci:** py-tgb downloads `tgbl-wiki_{val,test}_ns_v2.pkl` / `tgbl-uci_{val,test}_ns.pkl` (`$R/data/tgbl_*/`), loaded with
  `ds.load_val_ns()`, `ds.load_test_ns()` (`$R/tgjepa/data/datasets.py:155-159`) and queried per event by
  `NegativeEdgeSampler.query_batch(src, dst, t, split)` (keyed by the exact `(src, dst, t)` triple;
  `$V/tgb/linkproppred/negative_sampler.py:90-163`), padded to a `(n_split, K)` tensor + mask (`$R/tgjepa/data/datasets.py:77-91`).
  py-tgb's generation strategy for both is `hist_rnd` (`$V/tgb/utils/info.py:104-105`).
  Contents (parsed without unpickling by `$S/pkl_negs.py`):
  - wiki val and test: 23,621 keys each; 23,619 lists of 999 and 2 of 998; ids in [8,227, 9,226]; no list contains the positive
    dst; no duplicates → effectively *all other pages*.
  - uci val: 8,974 keys (8,975 events), uci test: 8,959 keys (8,976 events; events with identical `(src, dst, t)` share a list);
    every list has 1,000 distinct ids from [1,901, 3,798]; never the positive.
- **GoogleLocal:** test negatives = official `GoogleLocal_test_ns.npy`, shape (43,546, 100) int64, row k ↔ k-th test row
  (`$R/tgjepa/data/tgbseq.py:6, 129-130`). Validation negatives are not published; they are regenerated with TGB-Seq's own recipe
  (`np.random.RandomState(0)`, `randint(dst.min(), dst.max())` with exclusive high, so id 267,336 is never drawn, 100 per event,
  whole-row redraw on collision with the positive; val drawn first, then test) and the loader **refuses to run unless the second draw
  reproduces the published test file exactly** (`$R/tgjepa/data/tgbseq.py:11-17, 71-92, 131-134`). Recomputed on the test file
  (`$S/raw_stats.py`): ids in [1, 267,335]; 0 negatives equal the positive; 741 of 43,546 rows contain a repeated id (sampling
  with replacement; every column counts in the rank, as in TGB-Seq's evaluator, `$R/tgjepa/data/tgbseq.py:17`).
- Consequence for EdgeBank on GoogleLocal: no pair ever repeats, so all 101 candidates score 0 and tie → rank 51, MRR = 1/51 =
  0.0196 (`$R/HANDOFF.md:254-256`; measured 0.0196 val and test in both modes, `$R/runs/GoogleLocal/edgebank_*/seed0/metrics.json`).

### 1.5 Evaluation groups: exact definitions (`$R/tgjepa/data/groups.py`)

For event i = (u, v, t) with u = source:
- **repeated** (`groups.py:16-24`): the *unordered* pair {u, v} has an event at a strictly earlier time **anywhere in the stream**
  (train, val or test): `t > min{t' : event (u,v) or (v,u) at t'}`.
- **new** = not repeated (`groups.py:39`). repeated/new partition the events.
- **low_history** (`groups.py:36, 40`): u has fewer than `groups.low_history_threshold` = **5** (`$R/configs/base.yaml:56`)
  events with time strictly < t, counting u in either role (`HistoryIndex.num_past_events`, `$R/tgjepa/data/history.py:108-111`),
  again over the whole stream. Overlaps both repeated and new.
- Computed once on the full event list (`$R/tgjepa/train/supervised.py:220-221`; `$R/scripts/run_edgebank.py:29-30`), saved per run in
  `groups_{val,test}.npz` aligned with `rr_{val,test}.npy` (`$R/tgjepa/eval/evaluate.py:110-114`).
- Because all three datasets have disjoint source and destination id ranges (overlap 0, `$S/recompute_groups.py`), "unordered pair"
  is the same as the directed pair, and "either role" reduces to "as source" (sources never appear as destinations). On uci a
  reply v→u is a *different* pair (receivers have their own ids).

Group sizes (recomputed from raw data by `$S/recompute_groups.py`, identical to
`$R/runs/<ds>/A_scratch/seed0/groups_{val,test}.npz`, and to the `n_*` fields of every run's `metrics.json`):

| split | events | repeated | new | low-history | low ∩ new | low ∩ repeated | sources with 0 earlier events | low-history sources' earlier-event counts (0/1/2/3/4) |
|---|---|---|---|---|---|---|---|---|
| wiki val | 23,621 | 21,453 (90.82 %) | 2,168 (9.18 %) | 2,350 (9.95 %) | 1,157 | 1,193 | 804 | 804 / 522 / 390 / 331 / 303 |
| wiki test | 23,621 | 21,077 (89.23 %) | 2,544 (10.77 %) | 2,493 (10.55 %) | 1,332 | 1,161 | 900 | 900 / 555 / 430 / 328 / 280 |
| uci val | 8,975 | 5,630 (62.73 %) | 3,345 (37.27 %) | 742 (8.27 %) | 528 | 214 | 178 | 178 / 162 / 145 / 131 / 126 |
| uci test | 8,976 | 6,399 (71.29 %) | 2,577 (28.71 %) | 430 (4.79 %) | 282 | 148 | 99 | 99 / 93 / 84 / 82 / 72 |
| GoogleLocal val | 67,588 | 0 | 67,588 (100 %) | 8,460 (12.52 %) | 8,460 | 0 | 0 | 0 / 0 / 0 / 4,338 / 4,122 |
| GoogleLocal test | 43,546 | 0 | 43,546 (100 %) | 4,933 (11.33 %) | 4,933 | 0 | 0 | 0 / 0 / 0 / 2,387 / 2,546 |

Median number of earlier events of the source: wiki val 82 / test 89; uci 62 / 105; GoogleLocal 18 / 18 (`$S/recompute_groups.py`).
Note: `$R/HANDOFF.md:62-63` says GoogleLocal low-history test sources have "2–4 earlier source events"; the recount gives **3 or 4**
(no source with < 3), so there are no cold-start sources on GoogleLocal, while wiki test has 900 and uci test 99.

---------------------------------------------------------------------------------------------------------------------

## 2. Model (same encoder + scorer in every setup)

### 2.1 History construction (`$R/tgjepa/data/history.py`)
- A CSR index over all events of the stream (train+val+test). Every event (u, v, t) is stored twice, in u's history with role 0
  (u was the source) and in v's history with role 1 (destination) (`history.py:12-13, 56-60`), sorted by (node, time, edge index,
  role) (`:64-65`).
- `query(u, t, L)` returns the **L = 32** (`$R/configs/base.yaml:22`) most recent events of u with time **strictly < t**, most recent
  last, left-padded with invalid slots (`history.py:113-139`). Strictness (`searchsorted(..., side="left")`, `:103`) is the leakage
  guard: the event being predicted and every event with the same timestamp are invisible (`:15-18`).
- Each history slot gives: the other endpoint w, Δt = t − t_event (> 0), the event's index (to gather its edge feature), and the role
  r ∈ {0, 1} (`:138`, docstring `:114-119`).
- Streaming visibility: since the index holds every event, at val/test time a node's history contains all earlier train, val and
  test events (not only training events); model weights are fixed during evaluation (`$R/README.md:89-92`).
- With the bipartite id spaces, role is constant per node (users always 0, items always 1).

### 2.2 Event tokens and time encoding
- Token for past event k (`$R/tgjepa/models/encoder.py:3-4, 69-85`):
  `x_k = W_in [ E_id(w_k) ; e_k ; φ(Δt_k) ; E_role(r_k) ] + b_in ∈ R^172`
  with `E_id` a learned node-ID table (|V| × 172, `id_dim: 172`, `encoder.py:44`), `e_k` the raw edge feature (172-dim on wiki, absent
  on uci and GoogleLocal), `E_role` a 2 × 8 table (`role_dim: 8`, `:45`), `W_in` a Linear(172 + d_e + 100 + 8 → 172) (`:47`).
  Input width 452 on wiki, 280 on uci/GoogleLocal.
- Time encoding (`$R/tgjepa/models/time_encoding.py:6-22`, DyGLib-style): `φ(Δt)_i = cos(ω_i Δt + b_i)`, `ω_i = 10^{-9 (i-1)/99}`,
  i = 1…100 (`np.linspace(0, 9, 100)`), b = 0; **fixed** (`time_trainable: false`, `$R/configs/base.yaml:24`); computed in fp32
  outside autocast (Δt up to ~1e9 s). Δt is in raw timestamp units (seconds on all three datasets).
- Padded slots are zeroed and masked (`encoder.py:79, 84`).
- **No positional encoding** anywhere: order/recency enters only through φ(Δt) (`encoder.py:44-62` lists all modules).
- The node's **own** ID is not an input (`use_self_id: false`, `$R/configs/base.yaml:27`; `encoder.py:81-82` unused). A node is
  represented only through its recent partners, their times, roles and edge features; every node with an empty history gets the
  same (CLS-only) embedding.

### 2.3 Encoder f_θ (`HistoryEncoder`, `$R/tgjepa/models/encoder.py:22-94`)
- Sequence = [CLS; x_1 … x_32]; learned CLS token (init N(0, 0.02²), `:48-49`), always valid so empty histories are defined.
- `nn.TransformerEncoder` with **2** layers (`num_layers: 2`), width **d = 172**, **4** heads (head dim 43), feed-forward 4d = **688**,
  GELU, **pre-norm** (`norm_first=True`), dropout **0.1**, key-padding mask (`encoder.py:52-61`; `$R/configs/base.yaml:18-21`).
- Final LayerNorm (`:62`), then **mean pooling over all valid positions including CLS** → `z_u(t) ∈ R^172` (`:91-93`). The forward
  also returns the per-token outputs and mask (used by the JEPA predictor).
- Mixed precision: encoder forward under fp16 autocast on CUDA (`$R/tgjepa/models/link_model.py:43-45`; `train.amp`, `eval.amp`,
  `pretrain.amp` all true, `$R/configs/base.yaml:41, 52, 71`).
- (The milestone figure calls it "DyGFormer-style": it shares DyGFormer's idea of a Transformer over a node's recent interactions
  but has none of DyGFormer's patching or neighbour co-occurrence encoding.)

### 2.4 Scorer (`LinkScorer`, `$R/tgjepa/models/scorer.py:38-53`)
- `s(u, v, t) = w_2ᵀ ReLU( W_1 [ z_u(t) ; z_v(t) ] + b_1 ) + b_2`, W_1: 344 → 172 (`scorer.hidden: 172`), w_2: 172 → 1
  (DyGLib MergeLayer style). Both nodes are encoded at the query time t (`link_model.py:35-41`). Not symmetric in (u, v).

### 2.5 Pair features (`scorer.pair_feats=true`, default false; diagnostic only; `$R/tgjepa/models/scorer.py:1-10, 17-35`)
Computed from the raw neighbour lists of the two L = 32 histories (`link_model.py:29-33`) and appended to the scorer input
(W_1: 347 → 172):
1. `log1p(#times v appears among u's 32 most recent neighbours)` (`scorer.py:26`)
2. `log1p(#times u appears among v's 32 most recent neighbours)` (`:27`)
3. `log1p(#distinct nodes that appear in both histories)` (first occurrences in u's history that also occur in v's, `:29-34`)
Derived consequence (not separately measured): with disjoint source/destination id ranges (all three datasets) feature 3 is always 0
(u's neighbours are items, v's are users), and for a new pair features 1 and 2 are 0, so pair features carry no signal on new pairs.
Pair-feature runs exist only on wiki and uci (not GoogleLocal; `$R/HANDOFF.md:282`).

---------------------------------------------------------------------------------------------------------------------

## 3. Self-supervised pretraining (`$R/tgjepa/train/pretrain.py`, `$R/tgjepa/models/ssl.py`, `$R/tgjepa/models/predictor.py`)

### 3.1 Data used
- Only the **training events** (n_train = 110,232 / 41,884 / 1,802,833); no labels, no negatives (`scripts/pretrain.py` loads the
  dataset with `load_negatives=False`, `$R/scripts/pretrain.py:26`), no validation and **no model selection**: the final-epoch
  checkpoint is used (`pretrain.py:8, 265`).
- Every training event (u, v, t) yields **two anchors** (u, t) and (v, t) (`pretrain.py:209-211`). A batch = 200 events
  (`pretrain.batch_size: 200`) = 400 anchors; events are **shuffled** every epoch (`torch.randperm` with a generator seeded by the
  run seed, `:158-159, 202`). Steps per epoch = ceil(n_train / 200) = 552 (wiki), 210 (uci), 9,015 (GoogleLocal)
  (`steps_per_epoch` in `$R/runs/<ds>/pretrain_jepa/seed0/metrics.json`).
- Leakage: contexts and target histories are queried at training-event times (strictly earlier events only), and targets are restricted
  to training events (`max_edge_idx = n_train`, `pretrain.py:12-14, 212`; `history.py:159-160`), so nothing from val/test is seen.

### 3.2 Context, target, predictor
- **Context**: the anchor's history H_a(t) (strictly before t) through the context encoder f_θ (per-token outputs + mask)
  (`pretrain.py:214-216`), in train mode (dropout 0.1).
- **Horizons** `pretrain.horizons: [1, 2, 4, 8]` (`$R/configs/base.yaml:61`). For horizon j the target event is the anchor's j-th
  event with time ≥ t (`HistoryIndex.future`, `history.py:141-163`: CSR slot `pos + j − 1`). j = 1 is the anchor event itself
  (or a same-timestamp sibling with a smaller event index), i.e. the true partner at the current interaction; j = 2, 4, 8 are later
  interactions. A (anchor, j) cell is valid if that event exists and is a training event.
  Valid fractions per horizon (j = 1/2/4/8; data property, identical every epoch): wiki 1.0 / 0.9661 / 0.9247 / 0.8680;
  uci 1.0 / 0.9698 / 0.9214 / 0.8466; GoogleLocal 1.0 / 0.8696 / 0.6087 / 0.3762
  (`epochs[0].valid_frac` in `$R/runs/<ds>/pretrain_jepa/seed0/metrics.json`).
- **Target**: `y_j = f_ξ(H_{p_j}(t_j))`, the *pooled* embedding z of the target encoder on the history of the j-th partner p_j at that
  event's time t_j (strictly before t_j) (`pretrain.py:3-7, 49-64, 213`), computed under `no_grad` (stop-gradient), deduplicated per
  (partner, time).
- **Target encoder f_ξ (EMA)**: a deep copy of f_θ at initialisation (so f_ξ = f_θ at step 0), no gradients, permanently in eval mode
  (no dropout) (`ssl.py:24-29`; `pretrain.py:135`). After every optimizer step: `ξ ← m ξ + (1 − m) θ` over all parameters including
  the ID table (`ssl.py:32-38`; `pretrain.py:237`), with a cosine momentum schedule from `ema_start = 0.996` to 1.0 over all steps:
  `m(step) = 1 − (1 − 0.996)(cos(π·step/total_steps) + 1)/2` (`ssl.py:41-44`; `$R/configs/base.yaml:67`). Logged final m = 1.0.
- **Predictor g_φ** (`TransformerPredictor`, `$R/tgjepa/models/predictor.py:15-43`; config `$R/configs/base.yaml:76-81`):
  Linear 172 → `d_pred = 96` on the context encoder's per-token outputs; append **one learned query token per horizon** (4 queries,
  init N(0, 0.02²)); **2** pre-norm Transformer layers (4 heads, FF 4·96 = 384, GELU, dropout 0.0) with the history's key-padding
  mask (queries always visible); read the 4 query positions; LayerNorm; Linear 96 → 172 → predictions ŷ_j ∈ R^172.
  (An MLP predictor on [z; horizon embedding] exists as an ablation, `predictor.py:46-57`; **not run**.)

### 3.3 JEPA loss (setups B, C)
`L_JEPA = mean over valid (anchor, j) cells of [ 1 − cos(ŷ_j, sg(y_j)) ]` (`ssl.py:47-53`; `pretrain.loss: cosine`,
`$R/configs/base.yaml:60`). One mean over all valid cells of the batch (horizons pooled, not averaged per horizon).
**Anti-collapse term:** an optional VICReg-style std hinge `var_weight · mean_k relu(1 − std_k(z_context))` (`ssl.py:87-90`;
`pretrain.py:224-227`) exists but **`var_weight = 0.0` in every reported run** (`$R/configs/base.yaml:69`; the optional uci
`var_weight=0.1` rerun was not run, `$R/docs/final_report.md:195`). The only collapse protections are therefore the stop-gradient,
the EMA target and the predictor.

### 3.4 CPC / InfoNCE control (setup D)
Run with `--set pretrain.loss=infonce` (`$R/scripts/sweep_plan.py:107-109`); the resolved configs of `pretrain_jepa` and
`pretrain_cpc` differ **only** in `setup_name` and `pretrain.loss` (`diff $R/runs/tgbl-wiki-v2/pretrain_jepa/seed0/config.yaml
$R/runs/tgbl-wiki-v2/pretrain_cpc/seed0/config.yaml`). For a seed, JEPA and CPC start from bit-identical initial weights (identical
`init_probe` values, e.g. ctx RankMe 102.021 for wiki seed 0 in both `metrics.json`).
- **Identical:** anchors, batch order, horizons, targets (same EMA target encoder and momentum schedule, stop-gradient), predictor,
  optimizer, LR schedule, epochs, batch size, AMP.
- **Different — the loss** (`ssl.py:56-84`, `pretrain.py:219-222`): ŷ and y are L2-normalised; logits = ŷ_i · y_k / τ with
  **τ = 0.1** (`pretrain.temperature`, `$R/configs/base.yaml:68`) over **all valid (anchor, horizon) cells of the batch**; positive =
  the cell's own target; **negatives = every other valid target in the batch** (other anchors and other horizons; up to 1,599 per
  positive; average valid cells per batch ≈ 400 × Σ valid_frac = 1,504 wiki, 1,495 uci, 1,142 GoogleLocal); cross-entropy.
  False negatives are masked to −∞: targets whose partner node id equals the positive's partner, and pairs of targets whose partners
  both have an empty history at their target time (identical CLS-only embeddings) (`ssl.py:66-69, 76-82`; `pretrain.py:220-222`).

### 3.5 Optimisation (both losses)
- **AdamW**, lr **1e-4**, weight decay **0.01** (`$R/configs/base.yaml:64, 66`; `pretrain.py:137-139`), PyTorch default betas/eps
  (not set in code), on the context encoder + predictor (the fixed time-encoding parameters excluded); no gradient clipping
  (`grad_clip: null`, `:70`); fp16 AMP + GradScaler (`pretrain.py:140, 214`).
- LR schedule (`pretrain.py:147-157`): linear warmup over **1 epoch** (`warmup_epochs: 1`: 552 / 210 / 9,015 steps), then cosine
  decay to 0 at the end; logged final lr = 0.0.
- **30 epochs** (`pretrain.epochs: 30`, `$R/configs/base.yaml:62`) → 16,560 (wiki), 6,300 (uci), 270,450 (GoogleLocal) steps.
  All 10 pretraining runs per dataset (5 JEPA + 5 CPC) completed 30/30 epochs (`epochs_run` in `$R/runs/<ds>/pretrain_*/seed*/metrics.json`).
- Wall-clock per pretraining run (`train_minutes`): wiki 3.8–3.9 min (H100), uci 3.2–3.4 min (A40), GoogleLocal JEPA 123.3–136.7 min,
  CPC 130.1–138.4 min (L40S) (`$R/runs/<ds>/pretrain_*/seed*/metrics.json`; GPU per dataset `$R/docs/final_report.md:225-226`).
- Checkpoint `{encoder, target_encoder, predictor, config, epoch, completed}` saved each epoch (`pretrain.py:90-100, 265`).

---------------------------------------------------------------------------------------------------------------------

## 4. Supervised training / fine-tuning (`$R/tgjepa/train/supervised.py`)

- **Setups** (`$R/HANDOFF.md:37-44`; argv in `$R/sweeps/lean_*.json`, built by `$R/scripts/sweep_plan.py:88-117`):
  A `A_scratch` random init; B `B_jepa_ft` init from JEPA, fine-tune all; C `C_jepa_frozen` JEPA encoder frozen, scorer only;
  D `D_cpc_ft` init from CPC, fine-tune all; `A_long`; `*_pairfeats` (`--set scorer.pair_feats=true`); `*_frac10`
  (`--set train.train_frac=0.1`, wiki only, A/B/D). Fine-tune seed k always loads pretraining seed k.
- **Positives / batches:** the training events in **chronological order, not shuffled**, batches of **200** (`train.batch_size`),
  same order every epoch (`supervised.py:244-249, 295-301`). Only the src → dst direction is scored.
- **Negatives:** **one** negative destination per positive, uniform on the integer range **[dst_min, dst_max]** of the dataset
  (wiki [8,227, 9,226], uci [1,901, 3,798], GoogleLocal [1, 267,336]), encoded at the positive's time t (`supervised.py:3-5, 61-79,
  302-305`). **Round-2 fix (commit `ccd5154`, HANDOFF 3.1.3):** a draw equal to the positive's own dst is redrawn (repeatedly) from a
  second generator seeded with `seed + 2654435769` (`REDRAW_SEED_OFFSET`, `supervised.py:58, 252-253`); first draws come from a
  generator seeded with the run seed, so every non-colliding negative equals round 1's and A, A_long, B, C, D of one seed see
  identical batches and negatives (`supervised.py:61-68`; `$R/HANDOFF.md:124-126`). Logged redraws in epoch 1 (seed 0): 134 of 110,232
  (wiki), 25 of 41,884 (uci), 7 of 1,802,833 (GoogleLocal); identical across A/A_long/B/C/D of the same seed
  (`neg_redrawn` in `$R/runs/<ds>/<setup>/seed0/metrics.json`). A negative may still be a past partner of u (not filtered).
- **Loss** (`supervised.py:6, 315-317`): `L = BCEwithlogits(s(u,v,t), 1) + BCEwithlogits(s(u,v',t), 0)`, each term averaged over the
  batch (= −log σ(s⁺) − log(1 − σ(s⁻))).
- **Optimizer:** **Adam** (not AdamW), lr **1e-4**, weight decay **0.0**, constant LR (no schedule), single parameter group (encoder
  and scorer same LR), fp16 AMP + GradScaler, no gradient clipping (`supervised.py:240-242, 318-324`; `$R/configs/base.yaml:34-42`).
- **Epoch cap** `train.epochs: 50`; **early stopping** on validation MRR computed after every epoch on a **fixed 2,000-event
  subsample of the val split** (`train.val_max_events: 2000`, positions `np.sort(np.random.default_rng(0).choice(n_val, 2000,
  replace=False))`, `eval.subsample_seed: 0`; `$R/tgjepa/eval/evaluate.py:23-27`; `supervised.py:141-144, 330`), each event ranked
  against its full official val negatives. Best = strictly higher subsample MRR (`:347`); stop when **5** consecutive epochs
  (`train.patience: 5`) bring no improvement and epoch ≥ `min_epochs` (`:354`). The **best epoch's weights are restored** (`:377`) and
  evaluated on the **full** val and test splits (`:381-392`). Same subsample in every run (verified: the `selection` mask in
  `$R/runs/<ds>/B_jepa_ft/seed3/groups_val.npz` equals the rng(0) draw on all three datasets; it holds 193 new / 204 low-history /
  1,807 repeated events on wiki, 724 / 165 / 1,276 on uci, 2,000 / 247 / 0 on GoogleLocal).
- **val_excl_sel** (round-2 fix 3.1.2, `supervised.py:147-155, 389`): val metrics over the events *outside* the subsample
  (21,621 wiki, 6,975 uci, 65,588 GoogleLocal; `val_excl_sel.n` in the metrics files), because full-val includes the events the
  best epoch was chosen on. Test is the primary metric everywhere.
- **Loading a pretrained encoder** (`supervised.py:97-125, 225-232`): `torch.load` of the pretraining `ckpt.pt`, **strict**
  `load_state_dict` of the **context encoder** f_θ (`init_encoder_key: encoder`; the EMA target encoder and predictor are discarded);
  refuses a checkpoint not marked `completed` (all used checkpoints are epoch 30, `pretrain_epoch: 30`, `pretrain_seed: k` in every
  B/C/D `metrics.json`) and any difference in the `model` config. The scorer is freshly initialised.
- **Frozen variant C** (`supervised.py:233-240`): encoder parameters `requires_grad=False`, excluded from the optimizer, locked in eval
  mode (no dropout) via `lock_eval` (`ssl.py:17-21`); only the scorer's 59,513 parameters (60,029 with pair features) train.
- **A_long (compute-matched baseline, HANDOFF 3.2.1):** A with `train.epochs = train.min_epochs = N` (`supervised.py:211-215, 354`;
  `$R/configs/base.yaml:39`), N = `pretrain.epochs` + median(`epochs_run` of the 5 B_jepa_ft runs) (`$R/scripts/sweep_plan.py:267-337`,
  N at `:332`). wiki: B epochs_run 23, 42, 24, 29, 49 → median 29 → **N = 59**; uci: 20, 24, 12, 15, 17 → median 17 → **N = 47**
  (`$R/runs/<ds>/B_jepa_ft/seed*/metrics.json`; argv `--set train.epochs=59 train.min_epochs=59` in
  `$R/sweeps/lean_tgbl-wiki-v2_along.json`, `=47` in `$R/sweeps/lean_tgbl-uci_along.json`). Every A_long run has `epochs_run = N`;
  best-epoch selection on the val subsample is unchanged (best epochs wiki 48–59, uci 4–23). Rationale: both stages take
  ceil(n_train/200) steps per epoch, so equal epochs = equal encoder gradient steps (`$R/HANDOFF.md:113-118`). GoogleLocal A_long was
  not run (its pre-registered trigger failed, `$R/docs/final_report.md:44-45`).
- **10 % labels** (`train.train_frac: 0.1`, `train.train_frac_seed: 0`; `$R/configs/base.yaml:44-46`; `supervised.py:35-54`): the
  supervised positives are a fixed subsample of round(0.1 × 110,232) = **11,023** training events (`n_train_events` in
  `$R/runs/tgbl-wiki-v2/*_frac10/seed*/metrics.json`), drawn with a generator seeded by `train_frac_seed` only (same subset for every
  setup and seed), kept in chronological order. Histories and pretraining still use every event; B_frac10 / D_frac10 load the
  main `pretrain_jepa` / `pretrain_cpc` checkpoint of the same seed (`$R/sweeps/lean_tgbl-wiki-v2_frac10.json`).
- `train.max_minutes: null` (no wall-clock cap, `$R/configs/base.yaml:43`); `deterministic: false` (`:8`); seeds 0–4.
- Resume after preemption (round 2 only; per-epoch state with all RNGs, so a resumed run takes the same steps; bit-identical on CPU):
  `$R/tgjepa/train/state.py:1-12`; deviation 1 in `$R/docs/final_report.md:244-247`.

---------------------------------------------------------------------------------------------------------------------

## 5. Evaluation

- **Ranking task** (`$R/tgjepa/eval/evaluate.py:39-115`): for each val/test event (u, v, t) the candidates are [v] + its official
  negatives (§1.4); every candidate c is scored with s(u, c, t) using histories strictly before t (`link_model.py:60-81`).
  Batches of 100 positive events (`eval.batch_events: 100`); each distinct (node, time) is encoded once per batch.
  Non-finite scores abort the evaluation (`evaluate.py:89-95`; round-2 fix `d92be12`).
- **Reciprocal rank with ties** (`$R/tgjepa/eval/ranking.py:4-18`): `rank = 1 + #{neg > pos} + 0.5 · #{neg = pos}`, RR = 1/rank;
  identical to TGB's Evaluator (mean of optimistic and pessimistic rank, `$V/tgb/linkproppred/evaluate.py:105-111`) and to TGB-Seq's
  (`$R/docs/published_googlelocal.md:21-22`). Ties can occur because the encoder has no self-ID (candidates with identical, e.g.
  empty, histories get identical embeddings and scores); e.g. `$R/runs/tgbl-uci/A_scratch/seed0/rr_{val,test}.npy` contain 3 val and
  1 test half-integer ranks (`$S/groups_rr.py`; counts only odd numbers of ties, so a lower bound). Duplicate negatives
  (GoogleLocal) each count.
- **MRR** = mean RR over the split's events; **group MRR** = mean RR over the events of that group (`evaluate.py:30-36`).
  Per-event RR saved in `rr_<split>.npy` (aligned to the split's events), used by all statistics.
- **Time order / visibility:** strict per-event history. At test time the model sees every event with time < t, including earlier
  test and val events (streaming), but its weights are frozen (no test-time training, no memory module). This differs from TGB's
  batch-level protocol (memory updated once per batch of 200), see EdgeBank below.
- **Val vs test:** val (full split, plus `val_excl_sel`) is used only for early stopping and reported for diagnostics; test is primary.
- **EdgeBank baselines** (`$R/tgjepa/models/edgebank.py`, `$R/scripts/run_edgebank.py`), strict-time, directed pairs (src, dst)
  like TGB's memory:
  - unlimited: score 1 if (u, v) occurred at a time < t, else 0 (`edgebank.py:3-6, 68-80`);
  - time window (`tw`): additionally the last such occurrence ≥ cur_t − window, cur_t = latest event time strictly before t
    (`:82-93`); window = 0.15 × (max − min training time) (`time_window_ratio: 0.15`, `$R/configs/base.yaml:84`; `edgebank.py:56-60`):
    wiki 279,397.8 s (3.23 days), uci 575,217.45 s (6.66 days), GoogleLocal 107,279,502.15 s (1,241.7 days)
    (`window` in `$R/runs/<ds>/edgebank_tw/seed0/config.yaml`).
  - Same `evaluate()` and negatives as the learned models.
- **TGB-protocol reference** (`$R/scripts/edgebank_tgb_reference.py`, py-tgb datasets only): line-for-line port of TGB's
  `EdgeBankPredictor` (dict memory, window prev_t/cur_t/duration; `:35-77`), memory initialised with the train edges (`:94`); for each
  batch of `--bs` positives, score against the official negatives with TGB's `Evaluator`, *then* add the batch to memory; val then
  test with the growing memory (`:101-109`). Run with `--bs 200` (TGB leaderboard protocol) and `--bs 1`.
  Results (pipeline check; logs `$R/logs/runs/<ds>/edgebank_tgb_reference_bs{1,200}/seed0/attempt1.log`; ours from
  `$R/runs/<ds>/edgebank_{unlimited,tw}/seed0/metrics.json`):

  | | ours (strict time) val ∞ / tw | test ∞ / tw | TGB port `--bs 1` test ∞ / tw | `--bs 200` val ∞ / tw | `--bs 200` test ∞ / tw |
  |---|---|---|---|---|---|
  | wiki | 0.5613 / 0.6660 | 0.5250 / 0.6440 | 0.5250 / 0.6440 | 0.5267 / 0.5997 | 0.4947 / 0.5710 (= TGB leaderboard 0.495 / 0.571) |
  | uci | 0.1143 / 0.2300 | 0.1084 / 0.3234 | 0.1086 / 0.3240 | 0.0817 / 0.1601 | 0.0785 / 0.2216 |
  | GoogleLocal | 0.0196 / 0.0196 | 0.0196 / 0.0196 | (not applicable) | – | – |

  uci `--bs 1` differs from strict time because same-timestamp events can see each other under per-event updates
  (`$R/docs/experiment_report.md:135-137`).
- **Statistics (pointer; pre-registered in `$R/HANDOFF.md:127-144, 186-243`, implemented in `$R/scripts/stats.py`):** paired
  per-seed t-interval (df = 4) and paired circular block bootstrap over events in time order (10,000 resamples, blocks of 500
  events, `np.random.default_rng(0)`; `stats.py:25-37, 56-57`), Holm over the 6 primary tests with p = max(bootstrap p, t p).

---------------------------------------------------------------------------------------------------------------------

## 6. Hyperparameter table (all defaults: `$R/configs/base.yaml`; nothing tuned)

| key | value | base.yaml line | used by / meaning |
|---|---|---|---|
| `seed` | 0 (runs use 0–4) | 6 | python/numpy/torch seeds (`$R/tgjepa/utils/seed.py:8-27`) |
| `deterministic` | false | 8 | cuDNN benchmark off, nondeterministic kernels allowed |
| `use_edge_feat` | true (uci: **false**) | 9 | `$R/configs/uci.yaml:4` |
| `init_encoder` / `init_encoder_key` | null / `encoder` | 12-13 | B/C/D load the context encoder |
| `freeze_encoder` | false (C: true) | 14 | |
| `allow_incomplete_pretrain` | false | 15 | |
| `model.d` | 172 | 18 | encoder width |
| `model.num_layers` | 2 | 19 | |
| `model.num_heads` | 4 | 20 | head dim 43 |
| `model.dropout` | 0.1 | 21 | |
| `model.L` | 32 | 22 | history length |
| `model.d_time` | 100 | 23 | time-encoding dims |
| `model.time_trainable` | false | 24 | |
| `model.id_dim` | 172 | 25 | node-ID embedding dim |
| `model.role_dim` | 8 | 26 | |
| `model.use_self_id` | false | 27 | |
| (FF width) | 4d = 688 | `encoder.py:55` | hard-coded |
| `scorer.hidden` | 172 | 30 | |
| `scorer.pair_feats` | false (`*_pairfeats`: true) | 31 | |
| `train.lr` | 1e-4 | 34 | Adam |
| `train.weight_decay` | 0.0 | 35 | |
| `train.batch_size` | 200 | 36 | positives per step, 1 negative each |
| `train.epochs` | 50 (A_long: 59 wiki / 47 uci) | 37 | cap |
| `train.patience` | 5 | 38 | |
| `train.min_epochs` | null (A_long: = N) | 39 | |
| `train.val_max_events` | 2000 | 40 | early-stopping subsample |
| `train.amp` | true | 41 | fp16 |
| `train.grad_clip` | null | 42 | |
| `train.max_minutes` | null | 43 | |
| `train.train_frac` | null (`*_frac10`: 0.1) | 44 | |
| `train.train_frac_seed` | 0 | 46 | |
| `eval.batch_events` | 100 | 49 | |
| `eval.eval_chunk` | 16384 | 50 | (node, time) per encoder forward (efficiency only) |
| `eval.pair_chunk` | 32768 | 51 | (efficiency only) |
| `eval.amp` | true | 52 | |
| `eval.subsample_seed` | 0 | 53 | val subsample positions |
| `groups.low_history_threshold` | 5 | 56 | |
| `pretrain.loss` | cosine (D: infonce) | 60 | |
| `pretrain.horizons` | [1, 2, 4, 8] | 61 | |
| `pretrain.epochs` | 30 | 62 | |
| `pretrain.batch_size` | 200 events (400 anchors) | 63 | |
| `pretrain.lr` | 1e-4 | 64 | AdamW, warmup + cosine to 0 |
| `pretrain.warmup_epochs` | 1 | 65 | |
| `pretrain.weight_decay` | 0.01 | 66 | |
| `pretrain.ema_start` | 0.996 (→ 1.0, cosine) | 67 | |
| `pretrain.temperature` | 0.1 | 68 | InfoNCE only |
| `pretrain.var_weight` | 0.0 | 69 | |
| `pretrain.grad_clip` | null | 70 | |
| `pretrain.amp` | true | 71 | |
| `pretrain.max_minutes` | null | 72 | |
| `pretrain.probe_size` / `probe_seed` | 4096 / 0 | 73-74 | collapse probe set |
| `predictor.type` | transformer | 77 | |
| `predictor.d_pred` | 96 | 78 | |
| `predictor.n_layers` | 2 | 79 | |
| `predictor.n_heads` | 4 | 80 | (FF 4·96 = 384, `predictor.py:25`) |
| `predictor.dropout` | 0.0 | 81 | |
| `edgebank.time_window_ratio` | 0.15 | 84 | |

Per-dataset overrides: `$R/configs/wiki.yaml:1` `dataset: tgbl-wiki-v2` only; `$R/configs/uci.yaml:1,4` `dataset: tgbl-uci`,
`use_edge_feat: false`; `$R/configs/googlelocal.yaml:1` `dataset: GoogleLocal` only. Unknown keys in a dataset file or `--set` are
errors (`$R/tgjepa/utils/config.py:8-10`). Per-setup overrides are only those listed in §4 (verified by diffing resolved
`config.yaml`s: A vs A_long differ in `train.epochs`/`min_epochs`; A vs frac10 in `train_frac`; A vs C in `init_encoder`,
`freeze_encoder`; wiki vs uci in `dataset`, `use_edge_feat`).

Derived per-dataset quantities:

| | wiki | uci | GoogleLocal |
|---|---|---|---|
| steps / epoch (pretrain and supervised) | 552 | 210 | 9,015 |
| pretraining steps (30 epochs) | 16,560 | 6,300 | 270,450 |
| warmup steps | 552 | 210 | 9,015 |
| A_long N (epochs) | 59 | 47 | not run |
| edge_dim seen by encoder | 172 | 0 | 0 |
| official negatives / event | 999 (998 for 2) | 1,000 | 100 |

---------------------------------------------------------------------------------------------------------------------

## 7. Collapse metrics (`$R/tgjepa/utils/collapse.py`; computed in `$R/tgjepa/train/pretrain.py:67-83, 161-176, 247`)

- **Probe set:** a fixed set of 4,096 (node, time) anchors drawn from the 2·n_train training anchors with `torch.randperm` seeded by
  `probe_seed = 0` (`pretrain.py:161-167`); same set for every run of a dataset. Embeddings Z (4,096 × 172) are the pooled z of the
  **context encoder in eval mode** (no dropout); also the target encoder's RankMe. Measured at initialisation and after every epoch.
- **RankMe** (Garrido et al. 2023; `collapse.py:7-12`): singular values s of Z (float64, **not centred**), `p_k = s_k / Σ s + 1e-7`,
  `RankMe = exp(−Σ_k p_k log p_k)` ∈ [1, min(n, d)] = [1, 172].
- **Per-dim std** (`collapse.py:23`): mean over the 172 dimensions of the (unbiased) standard deviation over the 4,096 embeddings.
- **Mean pairwise cosine** (`collapse.py:19-22`): with ẑ_i = z_i/‖z_i‖, `(‖Σ_i ẑ_i‖² − n) / (n(n − 1))` = mean cosine over the
  n(n − 1) off-diagonal ordered pairs.
- Initial values (`init_probe` in `$R/runs/<ds>/pretrain_*/seed*/metrics.json`): ctx RankMe wiki 100.8–103.8, uci 90.2–96.3,
  GoogleLocal 93.0–98.5 (final-epoch values: `$R/docs/final_report.md:184-191`).

---------------------------------------------------------------------------------------------------------------------

## 8. Model size (derived from the architecture; checked against the checkpoints)

PyTorch layer sizes, d = 172, FF = 688, d_e = edge_dim:
- Transformer encoder layer: self-attention in-proj 3d·d + 3d = 88,752 + 516; out-proj d·d + d = 29,756; linear1 d·688 + 688 =
  119,024; linear2 688·d + d = 118,508; 2 LayerNorms 4d = 688 → **357,244** per layer, **714,488** for 2 layers.
- in_proj: (172 + d_e + 100 + 8)·172 + 172 = **77,916** (wiki, d_e = 172) / **48,332** (uci, GoogleLocal, d_e = 0).
- Other encoder parameters: role table 16, time encoding 200 (**fixed**, not trained), CLS 172, output LayerNorm 344.
- Encoder without the ID table: 16 + 200 + in_proj + 172 + 714,488 + 344 = **793,136** (wiki) / **763,552** (uci, GoogleLocal).
- Node-ID table |V| × 172: wiki 9,227·172 = **1,587,044**; uci 3,799·172 = **653,428**; GoogleLocal 473,581·172 = **81,455,932**.
- Scorer: 344·172 + 172 + 172 + 1 = **59,513** (pair features: 347·172 + 172 + 172 + 1 = **60,029**).
- Predictor (pretraining only): in-proj 172·96 + 96 = 16,608; queries 4·96 = 384; 2 layers × 111,840 (attn 27,936 + 9,312, linear1
  37,248, linear2 36,960, norms 384) = 223,680; LayerNorm 192; out-proj 96·172 + 172 = 16,684 → **257,548**.

| | wiki | uci | GoogleLocal |
|---|---|---|---|
| encoder f_θ | 2,380,180 | 1,416,980 | 82,219,484 |
| link model (encoder + scorer), setups A/B/C/D | **2,439,693** (pair features 2,440,209) | **1,476,493** (pf 1,477,009) | **82,278,997** |
| of which ID table | 65.1 % | 44.3 % | 99.0 % |
| trained in A/B/D (minus 200 fixed time-encoding params) | 2,439,493 | 1,476,293 | 82,278,797 |
| trained in C (scorer only) | 59,513 (pf 60,029) | 59,513 (pf 60,029) | – (C not run) |
| pretraining checkpoint (f_θ + f_ξ + g_φ) | 5,017,908 | 3,091,508 | 164,696,516 |
| trained during pretraining (f_θ minus 200 + g_φ) | 2,637,528 | 1,674,328 | 82,476,832 |

Check: the sum of tensor-storage bytes / 4 in the checkpoints (read with `zipfile`, nothing unpickled, `$S/ckpt_sizes.py`) gives
exactly 2,439,693 (`$R/runs/tgbl-wiki-v2/A_scratch/seed0/ckpt.pt`), 2,440,209 (`…/A_scratch_pairfeats/seed0/ckpt.pt`), 1,476,493
(`$R/runs/tgbl-uci/A_scratch/seed0/ckpt.pt`), 1,477,009 (`…/tgbl-uci/A_scratch_pairfeats/seed0/ckpt.pt`), 82,278,997
(`$R/runs/GoogleLocal/A_scratch/seed0/ckpt.pt`), 5,017,908 / 3,091,508 / 164,696,516 (`$R/runs/<ds>/pretrain_jepa/seed0/ckpt.pt`).
Arithmetic re-run in Python (inline in this session) gives the same numbers.

---------------------------------------------------------------------------------------------------------------------

## 9. The milestone figure (`$M/tgjepa_figure.pdf`, used in `$M/milestone.tex:43-47`)

Rendered and viewed (matplotlib PDF). Two panels:
- **(a) JEPA pretraining.** A timeline for node u: blue dots before time t = "visible: u's past events", grey dots after t =
  "hidden: u's future events", one highlighted orange future dot = "j-th future event: partner v^(j) at time t^(j)". Blue path:
  "History H_u(t) (last L events of u)" → "Context encoder f_θ (DyGFormer-style)" → "Predictor g_φ (2-layer Transformer)", which also
  receives "query token e_j (horizon j)" → ŷ. Orange path: "Partner's history H_{v^(j)}(t^(j))" → "Target encoder f_ξ (EMA copy of
  f_θ)" (arrow from f_θ labelled "EMA: ξ ← mξ + (1 − m)θ") → "stop-gradient" → y. Both go into "L_JEPA = 1 − cos(ŷ, sg(y))".
- **(b) Link prediction.** "H_u(t) and H_v(t)" → "Encoder f_θ, fine-tuned (B) or frozen (C)" → z_u(t), z_v(t) →
  "Scorer s(u, v, t) = MLP([z_u(t); z_v(t)])".
- Caption (`$M/milestone.tex:46`): "(a) JEPA pretraining: from u's past events, predict the embedding of u's future partners.
  (b) Link prediction: the encoder (fine-tuned or frozen) embeds both nodes and an MLP scores the pair."
- Consistent with the code. Details the figure does not show (worth stating in the paper text): both endpoints of every training
  event are anchors; horizons are {1, 2, 4, 8} and j = 1 is the current interaction's partner; targets come only from training events;
  the target is the partner's *pooled* history embedding; the CPC control D and pair features are not drawn; "DyGFormer-style" is
  loose (§2.3). Milestone text (`$M/milestone.tex:49-53`) matches: 32 most recent events, small Transformer, MLP scorer, 3 pair
  counts, four setups; its dataset line (9,227 nodes, 157,474 events) matches the logs; its results table is round 1 (Modal) and is
  superseded by round 2 (`$R/docs/final_report.md`).

---------------------------------------------------------------------------------------------------------------------

## 10. Round 1 → round 2 method changes (affect what the paper should say)

From `git log 4208591..c669e8a -- tgjepa configs` and `$R/docs/final_report.md:273-280`:
- training negatives never equal the positive's dst (`ccd5154`); `train.min_epochs` + A_long (`59673a6`); val metrics outside the
  early-stopping subsample (`66a0f1f`); fail-fast if early stopping never gets a finite val MRR (`06b9eac`); deterministic switch, off
  (`545166a`); strict config keys (`05d730f`); non-finite-score guard (`d92be12`); `edge_dim` and event times recorded (`ce82dc7`,
  `2096dae`); resume after preemption (`c669e8a`).
- Unchanged: architecture, all hyperparameters, data, negatives, groups, evaluation rule.
- uci: round 1's first sweep used the event-index "feature" and is invalid; the round-1 rerun and round 2 both use
  `use_edge_feat: false`.

## 11. UNVERIFIED items and discrepancies found

- UNVERIFIED: how TGB-Seq chose GoogleLocal's split boundaries (only the published `split` column is used).
- UNVERIFIED: the semantics of wiki's 172 edge features (LIWC text features is literature knowledge, not in the repo).
- UNVERIFIED: how py-tgb generated the wiki/uci `hist_rnd` negatives (only the files' contents were checked: counts, ranges, no
  positive, no duplicates).
- UNVERIFIED: whether A seed k starts from the same random encoder weights as pretraining seed k (plausible, both seed with the run
  seed before building the encoder, but not checked); verified only that JEPA and CPC of a seed start identically.
- Discrepancy: `$R/HANDOFF.md:62-63` says GoogleLocal low-history test sources have 2–4 earlier events; recount gives 3–4 (2,387 with
  3, 2,546 with 4).
- Note for the paper: "DyGFormer-style" (milestone figure) overstates the similarity; the encoder has no patching and no
  co-occurrence encoding. Consistent with that, three pair counts lift wiki test MRR of A from 0.4432 to 0.8020
  (`$R/docs/final_report.md:64, 69`).
