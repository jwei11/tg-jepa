# TG-JEPA paper: references, published numbers, related work (label: refs)

Checked 2026-12-03. Every reference below was looked up on arXiv, the publisher or proceedings site, or the leaderboard
page. Only titles and ids were searched; nothing about the project was sent. Abbreviations used below:
`LEAN` = `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean`,
`MS` = `/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa/docs/milestone`.

## 0. Things the paper writers must know (flags)

1. **All 14 milestone bib entries exist, with the right title, year and id.** Fixes are still needed:
   - `yi2025tgbseq`: the author list is just "Yi, Lu and others". The full list has 8 authors (section 2).
   - `dygwm2026`: the author list is incomplete. There are **9** authors, not "Bo Li, Yue Yang and 8 co-authors".
   - `assran2023ijepa`: the venue is CVPR 2023, pp. 15619–15629 (CVF open access). Note that the arXiv comments field
     wrongly says "2023 IEEE/CVF International Conference on Computer Vision". Cite CVPR.
   - `rossi2020tgn`: arXiv only. It was presented at the ICML 2020 Workshop on Graph Representation Learning and Beyond
     (GRL+). Citing the arXiv version is fine.
   - `ma2026tgpm`: arXiv v3 (18 Jun 2026) gives the venue as "GFM @ ICML Workshop (Oral) 2026".
   - `garrido2023rankme` lacks pages, `he2022mae` lacks pages and arXiv id, `poursafaei2022edgebank` lacks the volume.
     All are added in section 5.
   - All `% VERIFY` comments in `MS/reference.bib` can be dropped once the fixes above are applied.
2. **TGB-Seq Table 3 differs between arXiv versions.** v1 has SGNN-HN at 64.59 ± 0.23. v2 and v3 have 62.88 ± 0.51.
   EdgeBank (1.96 ± 0.00) is in Table 3 of v1 and v2 but **not in v3**. Cite **arXiv:2502.02975v2, Table 3** if
   you quote both EdgeBank 1.96 and SGNN-HN 62.88. I could not check the ICLR camera-ready: OpenReview showed only
   a browser check. `LEAN/docs/published_googlelocal.md` says the camera-ready has the same values; that is
   **UNVERIFIED** by me.
3. **The uci "not comparable" claim may be too strong.** TGTalker (arXiv:2506.05393v1, Table 3, "UCI") reports
   EdgeBank∞ 0.079 and EdgeBank_tw 0.222. Our TGB-protocol batch-200 EdgeBank on tgbl-uci test is 0.0785 / 0.2216
   (`LEAN/logs/runs/tgbl-uci/edgebank_tgb_reference_bs200/seed0/attempt1.log`). Both agree after rounding. That
   suggests the same test set and candidates, evaluated with batch-200 updates.
   - However, TGTalker's dataset table describes UCI as 1,899 nodes and 26,628 edges, while ours has 59,835 events.
     So comparability is **PLAUSIBLE, not established**.
   - Both reports currently say TGTalker "uses other negatives" and is "not comparable":
     `LEAN/docs/final_report.md:108` and `LEAN/docs/experiment_report.md:137`.
   - Safer wording for the paper: "TGTalker reports TGN 0.051 ± 0.011 and TNCN 0.245 ± 0.040 on UCI. Its EdgeBank
     values equal ours under the TGB batch-200 protocol, but its models see history only at batch granularity."
4. **Simple count baselines are strong on uci.** Qarkaxhija & Scholtes 2026 (arXiv:2609.35364v1, Table 1,
   event-wise updates) report:
   - tgbl-uci test MRR 51.57 ± 0.32% for a count model with 9–13 parameters, and 52.75% for the heuristic of
     Cornell et al. 2025. Our best uci model, A_scratch_pairfeats, gets 0.4450, and A_scratch gets 0.2301.
   - wiki: count model 82.84 ± 0.04%.
   - GoogleLocal: count model 31.42 ± 0.03% (Table 2). Our GoogleLocal A_scratch (0.4215) and D_cpc_ft (0.4373)
     beat it.

   This belongs in the paper's discussion as context.
5. **Our evaluation protocol differs from the TGB leaderboard's.** Our models and EdgeBank use strict per-event
   history: every event with time < t is visible. TGB's leaderboard protocol updates memory once per batch of 200.
   - Effect on EdgeBank tw, wiki test: 0.5710 with batch 200 vs 0.6440 with strict time (+0.073). Sources:
     `LEAN/logs/runs/tgbl-wiki-v2/edgebank_tgb_reference_bs200/seed0/attempt1.log` and `.../edgebank_tgb_reference_bs1/...`.
   - `LEAN/docs/published_googlelocal.md` says TGB-Seq's neighbour-sampler models (DyGFormer, GraphMixer, TGAT, ...)
     see all edges strictly before t, i.e. the same visibility as ours. Only the memory models (TGN, JODIE, DyRep)
     and EdgeBank update per batch.
   - I did **not** verify that the TGB-leaderboard DyGFormer run uses the same per-event visibility. "A_pf matches
     DyGFormer" should carry this caveat (UNVERIFIED).
6. **The TGB leaderboard has changed since round 1.** Rank 1 on tgbl-wiki-v2 is now TRACE (per-timestamp) at
   0.833 ± 0.001 test, dated Nov. 13th, 2026. TPNet (0.827 ± 0.001) is second. The values we compare against
   (DyGFormer, TGN, EdgeBank) are unchanged.
7. **Truncated title in round 1.** `LEAN/docs/experiment_report.md:585` cites "Do Temporal Link Predictors Need
   Learned Memory?". The full title adds "A Smoothed-Count Baseline with a Handful of Parameters".
8. **Politis & Romano 1992 is verified through a second source only.** The bibliographic details come from the
   reference list of Politis & White 2004 (Econometric Reviews 23(1):53–70, DOI 10.1081/ETC-120028836). The book
   itself was not reachable.
9. **Our EMA momentum schedule is exactly BYOL's.** BYOL, Sec. 3.3, defines
   τ = 1 − (1 − τ_base)·(cos(πk/K) + 1)/2 with τ_base = 0.996. Ours is in `LEAN/tgjepa/models/ssl.py:41-44`, with
   `ema_start: 0.996` in `LEAN/configs/base.yaml:67`. Cite BYOL for the EMA target and its schedule. I-JEPA also
   uses an EMA target.
10. **Our time encoding is the DyGLib/GraphMixer fixed cosine encoding.**
    - DyGLib `TimeEncoder` initialises `1 / 10 ** np.linspace(0, 9, time_dim)` and is trainable by default
      (github.com/yule-BUAA/DyGLib, `models/modules.py`).
    - Ours uses the same weights, frozen: `time_trainable: false` in `LEAN/configs/base.yaml:24`;
      `LEAN/tgjepa/models/time_encoding.py:7`.
    - GraphMixer (ICLR 2023, Sec. 3) introduced the fixed version: cos(tω), ω = {α^{−(i−1)/β}}, d = 100,
      α = β = √d.
    - TGAT (Xu et al. 2020) introduced functional time encoding.

## 1. Citation inventory (where each reference is used in our material)

| key | where cited in our files | what we use it for |
|---|---|---|
| huang2023tgb | MS/milestone.tex:39; LEAN/docs/experiment_report.md:584 [2] (Table 2a) | benchmark (tgbl-wiki-v2, tgbl-uci via py-tgb), MRR protocol, published TGN/EdgeBank numbers |
| tgb_leaderboard (web) | LEAN/docs/experiment_report.md:98,112-114,583 [1]; LEAN/docs/final_report.md:84-85; LEAN/HANDOFF.md:50,249 | published DyGFormer/TGN/EdgeBank numbers on tgbl-wiki-v2; gate 1 (EdgeBank reproduction) |
| rossi2020tgn | MS/milestone.tex:39 | TGN, the main memory-based baseline; published number |
| yu2023dygformer | MS/milestone.tex:39; LEAN/tgjepa/models/time_encoding.py:7 ("DyGLib-style"); LEAN/tgjepa/models/scorer.py:1 ("DyGLib MergeLayer") | DyGFormer baseline number; DyGLib time encoding and MLP merge-layer scorer we copy |
| yi2025tgbseq | MS/milestone.tex:39; LEAN/tgjepa/data/tgbseq.py:1; LEAN/docs/published_googlelocal.md:3-5; LEAN/docs/final_report.md:130 | GoogleLocal dataset and negatives; "new pairs are hard" motivation; published GoogleLocal numbers |
| tgbseq_leaderboard (web) | LEAN/docs/published_googlelocal.md:5 | published GoogleLocal numbers (dates) |
| assran2023ijepa | MS/milestone.tex:39 | the JEPA method we adapt (predict target embeddings, EMA target) |
| oord2018cpc | MS/milestone.tex:51; LEAN/README.md:8; LEAN/tgjepa/train/pretrain.py:1,7 ("CPC-style InfoNCE") | setup D contrastive control (InfoNCE) |
| poursafaei2022edgebank | MS/milestone.tex:57; LEAN/tgjepa/models/edgebank.py:1 | EdgeBank baseline, evaluation sanity gate |
| garrido2023rankme | LEAN/tgjepa/utils/collapse.py:9; LEAN/README.md:118; LEAN/HANDOFF.md:58,260,333 | collapse metric (context/target RankMe) |
| bardes2022vicreg | MS/reference.bib (not cited in milestone text); LEAN/tgjepa/models/ssl.py:88 ("VICReg-style hinge"); LEAN/configs/base.yaml:69 | variance-hinge collapse fallback (`var_weight`, off by default) |
| grill2020byol | not cited by name; LEAN/tgjepa/models/ssl.py:41-44 (exact BYOL schedule) | EMA target encoder and momentum schedule |
| holm1979 | LEAN/scripts/stats.py:7; LEAN/HANDOFF.md:139,201-206; LEAN/docs/final_report.md:10-11,36,46 | multiplicity correction over the 6 primary tests |
| politis1992circular | LEAN/scripts/stats.py:28; LEAN/HANDOFF.md:132; LEAN/docs/final_report.md:20 | paired circular block bootstrap over time-ordered events |
| qarkaxhija2026smoothed | LEAN/docs/experiment_report.md:133,585 [3]; LEAN/docs/final_report.md:107 | tgbl-uci EdgeBank reference values (event-wise 32.40, batch-200 22.16) |
| huang2025tgtalker | LEAN/docs/experiment_report.md:137,586 [4]; LEAN/docs/final_report.md:108 | only published learned-model numbers on (tgbl-)uci |
| ma2026tgpm, zhang2026sgjepa, dygwm2026 | MS/reference.bib only (not cited in milestone text) | related work: SSL / JEPA-like pretraining for temporal graphs |
| caron2021dino, he2022mae | MS/reference.bib only | related work: SSL families (self-distillation, masked reconstruction) |
| kumar2019jodie, trivedi2019dyrep, xu2020tgat, wang2021cawn, wang2021tcl, cong2023graphmixer, pan2020sgnnhn | LEAN/docs/published_googlelocal.md:10-18 (rows of the published table); LEAN/HANDOFF.md:313 (GraphMixer) | models in the published GoogleLocal comparison table |
| tian2021ddgcl, alomrani2023dyg2vec, skenderi2023graphjepa, cornell2025heuristics, kondrup2025base3 | new (not in our files) | related work only (all verified) |
| panzarasa2009uci, kumar2019jodie (Wikipedia data), yan2023showcases + li2022uctopic (GoogleLocal data, as cited by TGB-Seq) | new | dataset origins |
| vaswani2017attention, loshchilov2019adamw | new; LEAN/tgjepa/models/encoder.py:1-8 (pre-norm Transformer), LEAN/configs/base.yaml:64 ("AdamW") | encoder/predictor architecture and optimizer |

## 2. Reference verification (one entry per reference)

Status: **VERIFIED** means title, authors, year and id were checked against the URL given.

### Benchmarks, baselines, evaluation

- **huang2023tgb**: VERIFIED. https://arxiv.org/abs/2307.01026
  - Shenyang Huang, Farimah Poursafaei, Jacob Danovitch, Matthias Fey, Weihua Hu, Emanuele Rossi, Jure Leskovec,
    Michael Bronstein, Guillaume Rabusseau, Reihaneh Rabbany.
  - "Temporal Graph Benchmark for Machine Learning on Temporal Graphs". NeurIPS 2023 Datasets and Benchmarks Track
    (arXiv comment: "accepted at NeurIPS 2023 Datasets and Benchmarks Track"). arXiv:2307.01026 (v1 3 Jul 2023,
    v2 27 Sep 2023).
  - Matches the milestone bib exactly.
  - Table 1: tgbl-wiki has 9,227 nodes, 157,474 edges, 152,757 steps, surprise 0.108. This matches our loader's
    9,227 nodes / 157,474 events (`LEAN/logs/runs/tgbl-wiki-v2/edgebank_tgb_reference_bs1/seed0/attempt1.log`).
  - Use: benchmark, MRR protocol, Table 2a numbers.
- **TGB leaderboard, tgbl-wiki-v2**: VERIFIED, read 2026-12-03. https://tgb.complexdatalab.com/docs/leader_linkprop/
- **poursafaei2022edgebank**: VERIFIED. https://arxiv.org/abs/2207.10128 and
  https://proceedings.neurips.cc/paper_files/paper/2022/hash/d49042a5d49818711c401d34172f9900-Abstract.html
  - Farimah Poursafaei, Shenyang Huang, Kellin Pelrine, Reihaneh Rabbany.
  - "Towards Better Evaluation for Dynamic Link Prediction". Advances in Neural Information Processing Systems 35
    (NeurIPS 2022), Datasets and Benchmarks Track. arXiv:2207.10128.
  - Use: EdgeBank baseline. It also introduced the historical/inductive negative sampling that TGB adopted.
- **yi2025tgbseq**: VERIFIED. https://arxiv.org/abs/2502.02975 and https://iclr.cc/virtual/2025/poster/30756
  - Authors as listed on arXiv and the ICLR page: Lu Yi, Jie Peng, Yanping Zheng, Fengran Mo, Zhewei Wei,
    Yuhang Ye, Yue Zixuan, Zengfeng Huang. The 7th author is printed "Yue Zixuan" on both. One search summary
    rendered it "Zixuan Yue", so the name order is ambiguous; keep it verbatim.
  - "TGB-Seq Benchmark: Challenging Temporal GNNs with Complex Sequential Dynamics". ICLR 2025 (arXiv comment:
    "published at ICLR 2025"). arXiv:2502.02975 (v1 5 Feb 2025, v2 26 Feb 2025, v3 15 Mar 2025).
  - OpenReview forum: https://openreview.net/forum?id=8e2LirwiJT (found by search; the page itself was not readable).
  - Table 2 (verified): GoogleLocal has 206,244 users / 267,336 items, 1,913,967 edges, repeat ratio 0%, bipartite.
    This matches our loader: 1,913,967 events and 473,581 node ids = 206,244 + 267,336 + 1 padding id
    (`LEAN/logs/runs/GoogleLocal/A_scratch/seed0/attempt1.log`).
  - Use: dataset, negatives, published numbers, motivation.
- **TGB-Seq leaderboard, GoogleLocal**: VERIFIED, read 2026-12-03. https://tgb-seq.github.io/leaderboard/
- **rossi2020tgn**: VERIFIED. https://arxiv.org/abs/2006.10637
  - Emanuele Rossi, Ben Chamberlain, Fabrizio Frasca, Davide Eynard, Federico Monti, Michael Bronstein.
  - "Temporal Graph Networks for Deep Learning on Dynamic Graphs". arXiv:2006.10637 (2020). Presented at the
    ICML 2020 GRL+ workshop (https://icml.cc/virtual/2020/7729).
  - Use: baseline.
- **yu2023dygformer**: VERIFIED. https://arxiv.org/abs/2303.13047
  - Le Yu, Leilei Sun, Bowen Du, Weifeng Lv.
  - "Towards Better Dynamic Graph Learning: New Architecture and Unified Library". NeurIPS 2023 (arXiv comment:
    "Accepted at NeurIPS 2023, Camera Ready Version").
  - DyGLib code checked: https://raw.githubusercontent.com/yule-BUAA/DyGLib/master/models/modules.py
    (`TimeEncoder`, `MergeLayer`).
  - Use: baseline number; time encoding and merge-layer scorer.
- **kumar2019jodie**: VERIFIED. https://arxiv.org/abs/1908.01207 and OpenAlex DOI 10.1145/3292500.3330895
  - Srijan Kumar, Xikun Zhang, Jure Leskovec.
  - "Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks". KDD 2019, pp. 1269–1278.
  - Use: JODIE baseline (GoogleLocal table). It is also the source of the Wikipedia interaction data behind
    tgbl-wiki.
- **trivedi2019dyrep**: VERIFIED. https://iclr.cc/virtual/2019/poster/800, OpenReview HyePrhR5KX, arXiv:1803.04051
  - Rakshit Trivedi, Mehrdad Farajtabar, Prasenjeet Biswal, Hongyuan Zha.
  - "DyRep: Learning Representations over Dynamic Graphs". ICLR 2019. The arXiv preprint was titled
    "Representation Learning over Dynamic Graphs".
- **xu2020tgat**: VERIFIED. https://arxiv.org/abs/2002.07962 and https://iclr.cc/virtual/2020/poster/1456
  - Da Xu, Chuanwei Ruan, Evren Korpeoglu, Sushant Kumar, Kannan Achan.
  - "Inductive Representation Learning on Temporal Graphs". ICLR 2020.
  - Use: TGAT baseline; origin of functional time encoding.
- **wang2021cawn**: VERIFIED. https://arxiv.org/abs/2101.05974
  - Yanbang Wang, Yen-Yu Chang, Yunyu Liu, Jure Leskovec, Pan Li.
  - "Inductive Representation Learning in Temporal Networks via Causal Anonymous Walks". ICLR 2021 (arXiv comment).
- **wang2021tcl**: VERIFIED. https://arxiv.org/abs/2105.07944
  - Lu Wang, Xiaofu Chang, Shuang Li, Yunfei Chu, Hui Li, Wei Zhang, Xiaofeng He, Le Song, Jingren Zhou,
    Hongxia Yang.
  - "TCL: Transformer-based Dynamic Graph Modelling via Contrastive Learning". arXiv 2021, no venue listed.
- **cong2023graphmixer**: VERIFIED. https://arxiv.org/abs/2302.11636; the PDF header reads "Published as a
  conference paper at ICLR 2023".
  - Weilin Cong, Si Zhang, Jian Kang, Baichuan Yuan, Hao Wu, Xin Zhou, Hanghang Tong, Mehrdad Mahdavi.
  - "Do We Really Need Complicated Model Architectures For Temporal Networks?". ICLR 2023.
- **pan2020sgnnhn**: VERIFIED. https://dare.uva.nl/id/ff663eeb-11b2-4ad5-ac86-0f82a3809fec, DOI
  10.1145/3340531.3412014
  - Zhiqiang Pan, Fei Cai, Wanyu Chen, Honghui Chen, Maarten de Rijke.
  - "Star Graph Neural Networks for Session-based Recommendation". CIKM 2020, pp. 1195–1204.
  - Use: SGNN-HN, the best GoogleLocal model in TGB-Seq.
- **qarkaxhija2026smoothed**: VERIFIED. https://arxiv.org/abs/2609.35364 (v1, submitted 28 Sep 2026; cs.LG)
  - Lisi Qarkaxhija, Ingo Scholtes.
  - "Do Temporal Link Predictors Need Learned Memory? A Smoothed-Count Baseline with a Handful of Parameters".
  - Use: tgbl-uci EdgeBank reference; strong count baselines.
- **huang2025tgtalker**: VERIFIED. https://arxiv.org/abs/2506.05393 (v1, 3 Jun 2025; no venue listed)
  - Shenyang Huang, Ali Parviz, Emma Kondrup, Zachary Yang, Zifeng Ding, Michael Bronstein, Reihaneh Rabbany,
    Guillaume Rabusseau.
  - "Are Large Language Models Good Temporal Graph Learners?" (the method is called TGTalker).
  - Use: UCI learned-model numbers.
- **cornell2025heuristics**: VERIFIED. https://arxiv.org/abs/2502.04910 (7 Feb 2025; no venue listed)
  - Filip Cornell, Oleg Smirnov, Gabriela Zarzar Gandler, Lele Cao.
  - "On the Power of Heuristics in Temporal Graphs".
  - Related work only.
- **kondrup2025base3**: VERIFIED. https://arxiv.org/abs/2506.12764 (v1 15 Jun 2025, v2 17 Jul 2025; no venue)
  - Emma Kondrup.
  - "Base3: a simple interpolation-based ensemble method for robust dynamic link prediction".
  - Related work only.
- **huang2024utg**: VERIFIED but **not comparable** to our tgbl-uci; listed only so nobody uses it by mistake.
  https://arxiv.org/abs/2407.12269
  - Shenyang Huang, Farimah Poursafaei, Reihaneh Rabbany, Guillaume Rabusseau, Emanuele Rossi.
  - "UTG: Towards a Unified View of Snapshot and Event Based Models for Temporal Graphs". Learning on Graphs
    Conference, PMLR 269 (venue from the search summary).
  - Its "UCI" is a discrete-time version (1,899 nodes, 26,628 edges, weekly, 1000 negatives), so its numbers do
    not apply to us.

### Self-supervised learning (method we build on, controls, collapse)

- **assran2023ijepa**: VERIFIED. https://arxiv.org/abs/2301.08243 and
  https://openaccess.thecvf.com/content/CVPR2023/html/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.html
  - Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun,
    Nicolas Ballas.
  - "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture". CVPR 2023,
    pp. 15619–15629. The arXiv comment says ICCV, which is wrong; the CVF page is authoritative.
- **oord2018cpc**: VERIFIED. https://arxiv.org/abs/1807.03748
  - Aaron van den Oord, Yazhe Li, Oriol Vinyals.
  - "Representation Learning with Contrastive Predictive Coding". arXiv 2018 (v2 Jan 2019).
  - Use: InfoNCE / CPC control (setup D).
- **grill2020byol**: VERIFIED. https://arxiv.org/abs/2006.07733 and
  https://papers.nips.cc/paper/2020/hash/f3ada80d5c4ee70142b17b8192b2958e-Abstract.html
  - Jean-Bastien Grill, Florian Strub, Florent Altché, Corentin Tallec, Pierre H. Richemond, Elena Buchatskaya,
    Carl Doersch, Bernardo Avila Pires, Zhaohan Daniel Guo, Mohammad Gheshlaghi Azar, Bilal Piot,
    Koray Kavukcuoglu, Rémi Munos, Michal Valko.
  - "Bootstrap Your Own Latent - A New Approach to Self-Supervised Learning". NeurIPS 2020 (vol. 33).
  - The τ schedule in Sec. 3.3 was checked on ar5iv.
  - Use: EMA target and momentum schedule.
- **garrido2023rankme**: VERIFIED. https://arxiv.org/abs/2210.02885 and https://proceedings.mlr.press/v202/garrido23a.html
  - Quentin Garrido, Randall Balestriero, Laurent Najman, Yann LeCun.
  - "RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank".
    ICML 2023, PMLR 202, pp. 10929–10974.
  - Use: collapse metric.
- **bardes2022vicreg**: VERIFIED. https://arxiv.org/abs/2105.04906
  - Adrien Bardes, Jean Ponce, Yann LeCun.
  - "VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning". ICLR 2022.
  - Use: variance hinge (`var_weight`).
- **caron2021dino**: VERIFIED. https://arxiv.org/abs/2104.14294 and
  https://openaccess.thecvf.com/content/ICCV2021/html/Caron_Emerging_Properties_in_Self-Supervised_Vision_Transformers_ICCV_2021_paper
  - Mathilde Caron, Hugo Touvron, Ishan Misra, Hervé Jégou, Julien Mairal, Piotr Bojanowski, Armand Joulin.
  - "Emerging Properties in Self-Supervised Vision Transformers". ICCV 2021, pp. 9650–9660 per CVF; researchr gives
    9630–9640, so leave pages out.
- **he2022mae**: VERIFIED. https://arxiv.org/abs/2111.06377 and
  https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper
  - Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, Ross Girshick.
  - "Masked Autoencoders Are Scalable Vision Learners". CVPR 2022, pp. 16000–16009.
- **skenderi2023graphjepa**: VERIFIED (arXiv). https://arxiv.org/abs/2309.16014
  - Geri Skenderi, Hang Li, Jiliang Tang, Marco Cristani.
  - "Graph-level Representation Learning with Joint-Embedding Predictive Architectures". The arXiv comment says
    "Accepted in Transactions of Machine Learning Research (TMLR)". TMLR year UNVERIFIED (v3 is Jan 2025).
- **ma2026tgpm**: VERIFIED. https://arxiv.org/abs/2601.22454
  - Yijun Ma, Zehong Wang, Weixiang Sun, Yanfang Ye.
  - "Temporal Graph Pattern Machine". arXiv 2026 (v1 30 Jan, v3 18 Jun 2026). Comment: "GFM @ ICML Workshop
    (Oral) 2026".
  - Content: random-walk patches + Transformer, pretrained with masked-token and next-time prediction; evaluated on
    temporal link prediction and node classification.
- **zhang2026sgjepa**: VERIFIED. https://arxiv.org/abs/2607.18412 (v1 20 Jul 2026; no venue)
  - Huizhe Zhang, Yuchang Zhu, Huazhen Zhong, Liang Chen, Zibin Zheng.
  - "Scalable and Efficient Joint Spiking Embedding Predictive Architecture for Large-Scale Dynamic Graphs".
  - Content: JEPA-style SSL on dynamic graphs (temporal context and target node sets, spiking encoder). The main
    task is **node classification**, not link prediction.
- **dygwm2026**: VERIFIED, but the bib author list needs fixing. https://arxiv.org/abs/2610.19364 (v1 14 Oct 2026;
  no venue)
  - Bo Li, Yue Yang, Yujin Huang, Siao Liu, David Lemphers, Sara E Rodriguez Gomez, Luke Borgnolo, Can Wang,
    Xin Zheng.
  - "Dynamic Graph World Modelling: Learning Future Dynamics from Temporal Context".
  - Content: predicts future node and relation representations with a joint-embedding objective. Evaluated on 12
    link-prediction and 2 node-classification datasets. This is the closest prior idea to ours.
- **tian2021ddgcl**: VERIFIED. OpenAlex DOI 10.1145/3459637.3482389;
  https://ir.webis.de/anthology/2021.cikm_conference-2021.180/
  - Sheng Tian, Ruofan Wu, Leilei Shi, Liang Zhu, Tao Xiong. OpenAlex spells them "Sheng Feng Tian" and
    "Zhu Liang".
  - "Self-supervised Representation Learning on Dynamic Graphs". CIKM 2021, pp. 1814–1823. Method: DDGCL.
- **alomrani2023dyg2vec**: VERIFIED. https://arxiv.org/abs/2210.16906
  - Mohammad Ali Alomrani, Mahdi Biparva, Yingxue Zhang, Mark Coates.
  - "DyG2Vec: Efficient Representation Learning for Dynamic Graphs". TMLR 2023 (arXiv comment).
  - Content: non-contrastive joint-embedding SSL, evaluated on future link prediction.

### Statistics

- **holm1979**: VERIFIED. JSTOR stable 4615733 (https://www.jstor.org/stable/4615733, via search results).
  - S. Holm. "A Simple Sequentially Rejective Multiple Test Procedure". Scandinavian Journal of Statistics 6(2):65–70,
    1979.
- **politis1992circular**: VERIFIED via a second source (flag 8).
  - Dimitris N. Politis, Joseph P. Romano. "A circular block-resampling procedure for stationary data". In
    R. LePage, L. Billard (eds.), *Exploring the Limits of Bootstrap*, John Wiley, New York, 1992, pp. 263–270.
  - Source: the reference list of Politis & White (2004), Econometric Reviews 23(1):53–70,
    DOI 10.1081/ETC-120028836.

### Datasets and architecture

- **panzarasa2009uci**: VERIFIED. DOI 10.1002/asi.21015 (https://ftp.math.utah.edu/pub/tex/bib/idx/jasist/60/5/911_932.html)
  - Pietro Panzarasa, Tore Opsahl, Kathleen M. Carley.
  - "Patterns and dynamics of users' behavior and interaction: Network analysis of an online community". JASIST
    60(5):911–932, 2009.
  - This is the original UC Irvine messages data behind tgbl-uci (59,835 events in our loader:
    `LEAN/logs/runs/tgbl-uci/edgebank_tgb_reference_bs1/seed0/attempt1.log`).
  - The link from tgbl-uci to this paper is the standard attribution, but it is **not stated in py-tgb docs that I
    read** (UNVERIFIED link).
- **yan2023showcases** and **li2022uctopic**: the two works TGB-Seq cites as GoogleLocal's source ("GoogleLocal (Li
  et al., 2022; Yan et al., 2023) is a business review dataset derived from Google Maps", TGB-Seq Sec. 4).
  Bibliographic details were taken from TGB-Seq v3's reference list (VERIFIED as quoted there, not on the
  publisher pages):
  - An Yan, Zhankui He, Jiacheng Li, Tianyang Zhang, Julian McAuley. "Personalized Showcases: Generating
    Multi-Modal Explanations for Recommendations". SIGIR 2023, pp. 2251–2255.
  - Jiacheng Li, Jingbo Shang, Julian McAuley. "UCTopic: Unsupervised Contrastive Learning for Phrase
    Representations and Topic Mining". ACL 2022, pp. 6159–6169, DOI 10.18653/v1/2022.acl-long.426.
  - Simplest option: cite only TGB-Seq for GoogleLocal.
- **vaswani2017attention**: VERIFIED (arXiv). https://arxiv.org/abs/1706.03762
  - Vaswani, Shazeer, Parmar, Uszkoreit, Jones, Gomez, Kaiser, Polosukhin. "Attention Is All You Need".
  - The arXiv page lists no venue. NeurIPS 2017 is the known venue, but I did not check it.
- **loshchilov2019adamw**: VERIFIED. https://arxiv.org/abs/1711.05101
  - Ilya Loshchilov, Frank Hutter. "Decoupled Weight Decay Regularization". ICLR 2019 (arXiv comment).

### NOT FOUND / MISMATCH summary

- Nothing was NOT FOUND.
- MISMATCH (bib incomplete): `dygwm2026` (9 authors) and `yi2025tgbseq` ("and others").
- MISMATCH (arXiv comment wrong): I-JEPA's arXiv comment says ICCV, but the paper is CVPR 2023.
- MISMATCH (our text): `LEAN/docs/experiment_report.md:585` has a truncated title.
- UNVERIFIED:
  - the TGB-Seq camera-ready values;
  - the claim in `LEAN/docs/published_googlelocal.md:26-27` about a TGB-Seq repo commit of 2025-03-14;
  - DyGFormer's history visibility on the TGB leaderboard;
  - the TMLR year for Graph-JEPA;
  - the Vaswani et al. venue;
  - the tgbl-uci → Panzarasa attribution in py-tgb.

## 3. Published numbers we compare with

Our numbers are round 2, frozen commit c669e8a, 5 seeds. The final report gives mean ± 95% t-CI half-width. The
**SD (ddof=1) values below were computed by me** from `LEAN/runs/<dataset>/<setup>/seed{0..4}/metrics.json`
(`["test"]["mrr"]`, `["val"]["mrr"]`) so that they are comparable with the published ± SD. Our "val" includes the
events of the early-stopping subsample, so it is optimistic.

### 3.1 tgbl-wiki-v2 (TGB leaderboard, read 2026-12-03; also TGB paper Table 2a)

Source: https://tgb.complexdatalab.com/docs/leader_linkprop/. TGB paper Table 2a (tgbl-wiki), checked on ar5iv
https://ar5iv.labs.arxiv.org/html/2307.01026 (the version shown there is not stated; our round-1 report cites v2).
Published ± = SD over runs.

| model | test MRR | val MRR | source (row) |
|---|---|---|---|
| TRACE (per-timestamp), current rank 1 | 0.833 ± 0.001 | 0.849 ± 0.001 | leaderboard rank 1, Nov. 13th, 2026 |
| TPNet | 0.827 ± 0.001 | 0.842 ± 0.001 | leaderboard rank 2, Aug. 14th, 2025 |
| DyGFormer | 0.798 ± 0.004 | 0.816 ± 0.005 | leaderboard rank 5, Aug. 22nd, 2023 |
| EdgeBank(tw) | 0.571 | 0.600 | leaderboard rank 12; TGB Table 2a |
| EdgeBank(unlimited) | 0.495 | 0.527 | leaderboard rank 13; TGB Table 2a |
| TGN | 0.396 ± 0.060 | 0.435 ± 0.069 | leaderboard rank 16, Aug. 7th, 2023; TGB Table 2a |
| GraphMixer / TGAT (for reference) | 0.118 ± 0.002 / 0.141 ± 0.007 | 0.113 ± 0.003 / 0.131 ± 0.008 | leaderboard ranks 21 / 20 |
| *ours* A_scratch | 0.4432 (SD 0.0077) | 0.4738 (SD 0.0075) | runs metrics.json; LEAN/docs/final_report.md:64 |
| *ours* A_scratch_pairfeats | 0.8020 (SD 0.0020) | 0.8182 (SD 0.0020) | runs metrics.json; LEAN/docs/final_report.md:69 |
| *ours* B_jepa_ft | 0.4935 (SD 0.0090) | 0.5619 (SD 0.0142) | runs metrics.json |
| *ours* EdgeBank TGB protocol, batch 200 (∞ / tw) | 0.4947 / 0.5710 | 0.5267 / 0.5997 | LEAN/logs/runs/tgbl-wiki-v2/edgebank_tgb_reference_bs200/seed0/attempt1.log |
| *ours* EdgeBank TGB protocol, batch 1 (∞ / tw) | 0.5250 / 0.6440 | 0.5613 / 0.6660 | LEAN/logs/runs/tgbl-wiki-v2/edgebank_tgb_reference_bs1/seed0/attempt1.log |
| *ours* EdgeBank strict time (∞ / tw) | 0.5250 / 0.6440 | – | LEAN/docs/final_report.md:73 |

- Batch-200 EdgeBank equals the leaderboard to the last published digit (gate 1).
- Qarkaxhija & Scholtes 2026, Table 1, report EdgeBank 64.40 on wiki with event-wise updates. That equals our
  batch-1 / strict-time tw value of 0.6440, an independent confirmation.

### 3.2 GoogleLocal (TGB-Seq)

Sources:
- arXiv:2502.02975 Table 3 (GoogleLocal column, MRR in %, mean ± std over 3 seeds; "Each result is the average of
  three runs with different random seeds", Sec. 5). Checked in v1, v2 and v3:
  https://arxiv.org/html/2502.02975v1, https://arxiv.org/html/2502.02975v2, https://arxiv.org/html/2502.02975v3.
- Leaderboard https://tgb-seq.github.io/leaderboard/ (all entries dated October 29th, 2024).

| model | test MRR (%) | in leaderboard? | note |
|---|---|---|---|
| SGNN-HN (sequential recommender, best overall) | 62.88 ± 0.51 | no | v2, v3 (v1: 64.59 ± 0.23) |
| TGN (leaderboard rank 1) | 54.13 ± 1.97 | rank 1 | v1–v3 |
| JODIE | 41.86 ± 1.49 | rank 2 | v1–v3 |
| DyRep | 37.73 ± 1.34 | rank 3 | v1–v3 |
| GraphMixer | 21.31 ± 0.14 | rank 4 | v1–v3 |
| TGAT | 19.78 ± 0.24 | rank 5 | v1–v3 |
| DyGFormer | 18.39 ± 0.02 | rank 6 | v1–v3 |
| TCL | 18.30 ± 0.02 | rank 7 | v1–v3 |
| CAWN | 18.26 ± 0.02 | rank 8 | v1–v3 |
| EdgeBank | 1.96 ± 0.00 | no | Table 3 of v1 and v2 only (dropped in v3) |
| *ours* A_scratch | 42.15 (SD 1.02) | – | runs metrics.json; LEAN/docs/final_report.md:117 (0.4215 ± 0.0127 CI) |
| *ours* B_jepa_ft | 40.04 (SD 0.39) | – | LEAN/docs/final_report.md:118 |
| *ours* D_cpc_ft | 43.73 (SD 0.44) | – | LEAN/docs/final_report.md:119 |
| *ours* EdgeBank ∞ = tw | 1.96 (= 1/51) | – | LEAN/docs/final_report.md:120 |

Comparability (from `LEAN/docs/published_googlelocal.md:20-29`; the negatives, the tie rule and the seed count
agree with what I saw in the paper):
- Same 100 official test negatives; ties get the average rank.
- Their models are tuned (Tables 8/9) and selected on val AP/AUC with one random negative. Ours are untuned and
  selected on val MRR.
- Memory models use batch-level updates.

Other published GoogleLocal numbers (Qarkaxhija & Scholtes 2026, Table 2, test MRR %, event-wise): EdgeBank 1.96,
Heuristic (Cornell et al. 2025) 18.39, Base3 3.97, smoothed-count model 31.27 ± 0.02 (marginal) / 31.42 ± 0.03
(continuation). Their "best neural" column is SGNN-HN 62.88.

### 3.3 tgbl-uci (no official leaderboard)

| source | value(s) | protocol | comparable? |
|---|---|---|---|
| Qarkaxhija & Scholtes 2026, arXiv:2609.35364v1, Table 1 (TGB, event-wise) | EdgeBank 32.40; Heuristic 52.75; Base3 35.22; smoothed-count 51.57 ± 0.32 (marginal) / 51.25 ± 0.26 (continuation); best neural TNCN 24.50 | TGB candidate files shipped with py-tgb, event-wise updates; EdgeBank = time-window variant (App. I) | EdgeBank yes: equals our `--bs 1` tw 0.3240 (LEAN/logs/runs/tgbl-uci/edgebank_tgb_reference_bs1/seed0/attempt1.log). Counts yes (same protocol as our strict time, up to 144 same-timestamp events, LEAN/docs/experiment_report.md:135-136) |
| same paper, Table 5 (batch-200 row) | EdgeBank 22.16 | TGB batch-200 | equals our `--bs 200` tw 0.2216 (LEAN/logs/runs/tgbl-uci/edgebank_tgb_reference_bs200/seed0/attempt1.log) |
| TGTalker, arXiv:2506.05393v1, Table 3, column "UCI" (test MRR; TGNNs 5 runs) | TGN 0.051 ± 0.011; TNCN 0.245 ± 0.040; GraphMixer 0.034 ± 0.062; EdgeBank∞ 0.079; EdgeBank_tw 0.222; HTGN(UTG) 0.038 ± 0.005; GCLSTM(UTG) 0.013 ± 0.001; GCN(UTG) 0.022 ± 0.001; TGTalker LLMs 0.166–0.220 | "we follow TGB procedure to generate negative samples": 50% historical, 50% random; LLM batch size 200 | PLAUSIBLE (flag 3): its EdgeBank values equal our batch-200 values (0.0785 / 0.2216) after rounding |
| *ours* (final_report.md:93-100) | A_scratch 0.2301 (SD 0.0068); A_scratch_pairfeats 0.4450 (SD 0.0032); B_jepa_ft 0.2268 (SD 0.0117); EdgeBank strict ∞ / tw 0.1084 / 0.3234 | strict per-event history | – |

- Qarkaxhija & Scholtes' "best neural" for uci (TNCN 24.50) is taken "as reported by Huang et al. (2025)", i.e.
  TGTalker (their App. A). They warn that the reference "may differ in the particular candidates and the timing of
  history updates".
- Do **not** use UTG's UCI numbers (EdgeBank∞ 0.055, tw 0.165, TGN 0.091): that is a different, discrete-time UCI
  with 1000 negatives.

## 4. Related work (verified sources only)

- **Temporal graph link prediction models.**
  - Memory-based: JODIE [kumar2019jodie], DyRep [trivedi2019dyrep] and TGN [rossi2020tgn] keep a per-node memory
    updated by events.
  - Attention, walk and sequence models: TGAT [xu2020tgat] (functional time encoding), CAWN [wang2021cawn],
    TCL [wang2021tcl].
  - GraphMixer [cong2023graphmixer] showed that an MLP-mixer with a fixed cosine time encoding is competitive.
  - DyGFormer [yu2023dygformer] encodes each node's recent first-hop interactions with a Transformer and adds
    neighbour co-occurrence features. It comes with the DyGLib library.
  - Our encoder is a per-node Transformer over the 32 most recent events (DyGLib-style time encoding and MLP merge
    scorer) *without* the co-occurrence signal. Our "pair features" restore that signal.
- **Benchmarks and evaluation.**
  - EdgeBank [poursafaei2022edgebank], a pure memorisation baseline, together with harder historical/inductive
    negatives, showed that random-negative AP overstates progress.
  - TGB [huang2023tgb] standardised datasets, fixed negatives and MRR with public leaderboards.
  - TGB-Seq [yi2025tgbseq] built datasets with few or no repeated edges (GoogleLocal: 0%). There most temporal GNNs
    drop sharply (DyGFormer 18.39% MRR), memory models do best (TGN 54.13%), and a sequential recommender is best
    overall (SGNN-HN [pan2020sgnnhn], 62.88%).
  - This is the "new-pair" problem our groups (repeated / new / low-history) target.
- **Simple baselines are strong.**
  - Recency and popularity heuristics [cornell2025heuristics], the Base3 ensemble [kondrup2025base3] and a
    smoothed-count model with 9–13 parameters [qarkaxhija2026smoothed] match or beat learned models on many TGB and
    TGB-Seq datasets. The smoothed-count model has the highest MRR on 7 of 16 and beats EdgeBank on all 16.
  - LLM-based prediction has also been tried (TGTalker [huang2025tgtalker]).
  - This fits our finding that three co-occurrence counts close the whole gap to DyGFormer on wiki.
- **Predictive and joint-embedding SSL.**
  - CPC [oord2018cpc] predicts future latents contrastively with InfoNCE.
  - BYOL [grill2020byol] removes negatives by predicting an EMA target network's embedding.
  - I-JEPA [assran2023ijepa] predicts EMA-target embeddings of masked target blocks from a context block. It argues
    that predicting in latent space rather than pixels (as MAE [he2022mae] does) yields more semantic features.
    DINO [caron2021dino] is a related self-distillation method.
  - Graph-JEPA [skenderi2023graphjepa] brings JEPA to graph-level tasks.
  - TG-JEPA applies the JEPA recipe to time: predict the target-encoder embedding of a node's j-th future partner
    from its past events. Setup D swaps the cosine loss for CPC's InfoNCE.
- **SSL and pretraining on dynamic graphs.**
  - DDGCL [tian2021ddgcl] contrasts two nearby temporal views of the same node, under pretrain/fine-tune and
    multi-task schemes.
  - DyG2Vec [alomrani2023dyg2vec] uses a non-contrastive joint-embedding objective with window-based subgraphs and
    evaluates on future link prediction.
  - Recent work moves toward predictive and foundation-style pretraining:
    - TGPM [ma2026tgpm]: masked-token and next-time prediction over random-walk patches.
    - SG-JEPA [zhang2026sgjepa]: JEPA with spiking encoders on large dynamic graphs, mainly node classification.
    - DyG-WM [dygwm2026]: jointly predicts future node and relation representations from temporal context; link
      prediction and node classification.
  - None of these reports results split by new vs repeated pairs or low-history nodes, the split we evaluate.
    I checked this only for the abstracts and, for Qarkaxhija & Scholtes, the full text.
- **Collapse diagnostics and regularisers.**
  - RankMe [garrido2023rankme] is a label-free effective-rank measure that tracks downstream quality of
    joint-embedding SSL. We log it for context and target encoders.
  - The variance hinge of VICReg [bardes2022vicreg] is our optional collapse fallback.
- **Statistics.**
  - We correct the 6 primary tests with Holm's step-down procedure [holm1979].
  - Event-level uncertainty uses a paired circular block bootstrap [politis1992circular] over time-ordered test
    events (blocks of 500), next to a per-seed paired t-interval.

## 5. BibTeX (verified references; milestone keys reused)

```bibtex
% ---- benchmarks, baselines, evaluation ----
@inproceedings{huang2023tgb,
  title     = {Temporal Graph Benchmark for Machine Learning on Temporal Graphs},
  author    = {Huang, Shenyang and Poursafaei, Farimah and Danovitch, Jacob and Fey, Matthias and Hu, Weihua and Rossi, Emanuele and Leskovec, Jure and Bronstein, Michael and Rabusseau, Guillaume and Rabbany, Reihaneh},
  booktitle = {Advances in Neural Information Processing Systems (Datasets and Benchmarks Track)},
  year      = {2023},
  note      = {arXiv:2307.01026}
}

@misc{tgb_leaderboard_wiki,
  title        = {{TGB} Leaderboard: Dynamic Link Property Prediction, tgbl-wiki-v2},
  howpublished = {\url{https://tgb.complexdatalab.com/docs/leader_linkprop/}},
  note         = {Accessed 2026-12-03}
}

@inproceedings{poursafaei2022edgebank,
  title     = {Towards Better Evaluation for Dynamic Link Prediction},
  author    = {Poursafaei, Farimah and Huang, Shenyang and Pelrine, Kellin and Rabbany, Reihaneh},
  booktitle = {Advances in Neural Information Processing Systems 35 (Datasets and Benchmarks Track)},
  year      = {2022},
  note      = {arXiv:2207.10128}
}

@inproceedings{yi2025tgbseq,
  title     = {{TGB-Seq} Benchmark: Challenging Temporal {GNNs} with Complex Sequential Dynamics},
  author    = {Yi, Lu and Peng, Jie and Zheng, Yanping and Mo, Fengran and Wei, Zhewei and Ye, Yuhang and {Yue Zixuan} and Huang, Zengfeng},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2025},
  note      = {arXiv:2502.02975}
}

@misc{tgbseq_leaderboard,
  title        = {{TGB-Seq} Leaderboard: GoogleLocal},
  howpublished = {\url{https://tgb-seq.github.io/leaderboard/}},
  note         = {Accessed 2026-12-03}
}

@article{rossi2020tgn,
  title   = {Temporal Graph Networks for Deep Learning on Dynamic Graphs},
  author  = {Rossi, Emanuele and Chamberlain, Ben and Frasca, Fabrizio and Eynard, Davide and Monti, Federico and Bronstein, Michael},
  journal = {arXiv preprint arXiv:2006.10637},
  year    = {2020}
}

@inproceedings{yu2023dygformer,
  title     = {Towards Better Dynamic Graph Learning: New Architecture and Unified Library},
  author    = {Yu, Le and Sun, Leilei and Du, Bowen and Lv, Weifeng},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2023},
  note      = {arXiv:2303.13047}
}

@inproceedings{kumar2019jodie,
  title     = {Predicting Dynamic Embedding Trajectory in Temporal Interaction Networks},
  author    = {Kumar, Srijan and Zhang, Xikun and Leskovec, Jure},
  booktitle = {Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery \& Data Mining},
  pages     = {1269--1278},
  year      = {2019},
  doi       = {10.1145/3292500.3330895}
}

@inproceedings{trivedi2019dyrep,
  title     = {{DyRep}: Learning Representations over Dynamic Graphs},
  author    = {Trivedi, Rakshit and Farajtabar, Mehrdad and Biswal, Prasenjeet and Zha, Hongyuan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019}
}

@inproceedings{xu2020tgat,
  title     = {Inductive Representation Learning on Temporal Graphs},
  author    = {Xu, Da and Ruan, Chuanwei and Korpeoglu, Evren and Kumar, Sushant and Achan, Kannan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2020},
  note      = {arXiv:2002.07962}
}

@inproceedings{wang2021cawn,
  title     = {Inductive Representation Learning in Temporal Networks via Causal Anonymous Walks},
  author    = {Wang, Yanbang and Chang, Yen-Yu and Liu, Yunyu and Leskovec, Jure and Li, Pan},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2021},
  note      = {arXiv:2101.05974}
}

@article{wang2021tcl,
  title   = {{TCL}: Transformer-based Dynamic Graph Modelling via Contrastive Learning},
  author  = {Wang, Lu and Chang, Xiaofu and Li, Shuang and Chu, Yunfei and Li, Hui and Zhang, Wei and He, Xiaofeng and Song, Le and Zhou, Jingren and Yang, Hongxia},
  journal = {arXiv preprint arXiv:2105.07944},
  year    = {2021}
}

@inproceedings{cong2023graphmixer,
  title     = {Do We Really Need Complicated Model Architectures For Temporal Networks?},
  author    = {Cong, Weilin and Zhang, Si and Kang, Jian and Yuan, Baichuan and Wu, Hao and Zhou, Xin and Tong, Hanghang and Mahdavi, Mehrdad},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2023},
  note      = {arXiv:2302.11636}
}

@inproceedings{pan2020sgnnhn,
  title     = {Star Graph Neural Networks for Session-based Recommendation},
  author    = {Pan, Zhiqiang and Cai, Fei and Chen, Wanyu and Chen, Honghui and de Rijke, Maarten},
  booktitle = {Proceedings of the 29th ACM International Conference on Information \& Knowledge Management (CIKM)},
  pages     = {1195--1204},
  year      = {2020},
  doi       = {10.1145/3340531.3412014}
}

@article{qarkaxhija2026smoothed,
  title   = {Do Temporal Link Predictors Need Learned Memory? {A} Smoothed-Count Baseline with a Handful of Parameters},
  author  = {Qarkaxhija, Lisi and Scholtes, Ingo},
  journal = {arXiv preprint arXiv:2609.35364},
  year    = {2026}
}

@article{huang2025tgtalker,
  title   = {Are Large Language Models Good Temporal Graph Learners?},
  author  = {Huang, Shenyang and Parviz, Ali and Kondrup, Emma and Yang, Zachary and Ding, Zifeng and Bronstein, Michael and Rabbany, Reihaneh and Rabusseau, Guillaume},
  journal = {arXiv preprint arXiv:2506.05393},
  year    = {2025}
}

@article{cornell2025heuristics,
  title   = {On the Power of Heuristics in Temporal Graphs},
  author  = {Cornell, Filip and Smirnov, Oleg and Zarzar Gandler, Gabriela and Cao, Lele},
  journal = {arXiv preprint arXiv:2502.04910},
  year    = {2025}
}

@article{kondrup2025base3,
  title   = {{Base3}: a simple interpolation-based ensemble method for robust dynamic link prediction},
  author  = {Kondrup, Emma},
  journal = {arXiv preprint arXiv:2506.12764},
  year    = {2025}
}

% ---- self-supervised learning ----
@inproceedings{assran2023ijepa,
  title     = {Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture},
  author    = {Assran, Mahmoud and Duval, Quentin and Misra, Ishan and Bojanowski, Piotr and Vincent, Pascal and Rabbat, Michael and LeCun, Yann and Ballas, Nicolas},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {15619--15629},
  year      = {2023},
  note      = {arXiv:2301.08243}
}

@article{oord2018cpc,
  title   = {Representation Learning with Contrastive Predictive Coding},
  author  = {van den Oord, Aaron and Li, Yazhe and Vinyals, Oriol},
  journal = {arXiv preprint arXiv:1807.03748},
  year    = {2018}
}

@inproceedings{grill2020byol,
  title     = {Bootstrap Your Own Latent -- A New Approach to Self-Supervised Learning},
  author    = {Grill, Jean-Bastien and Strub, Florian and Altch{\'e}, Florent and Tallec, Corentin and Richemond, Pierre H. and Buchatskaya, Elena and Doersch, Carl and Avila Pires, Bernardo and Guo, Zhaohan Daniel and Gheshlaghi Azar, Mohammad and Piot, Bilal and Kavukcuoglu, Koray and Munos, R{\'e}mi and Valko, Michal},
  booktitle = {Advances in Neural Information Processing Systems 33 (NeurIPS)},
  year      = {2020},
  note      = {arXiv:2006.07733}
}

@inproceedings{garrido2023rankme,
  title     = {{RankMe}: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank},
  author    = {Garrido, Quentin and Balestriero, Randall and Najman, Laurent and LeCun, Yann},
  booktitle = {Proceedings of the 40th International Conference on Machine Learning (ICML)},
  series    = {Proceedings of Machine Learning Research},
  volume    = {202},
  pages     = {10929--10974},
  year      = {2023},
  note      = {arXiv:2210.02885}
}

@inproceedings{bardes2022vicreg,
  title     = {{VICReg}: Variance-Invariance-Covariance Regularization for Self-Supervised Learning},
  author    = {Bardes, Adrien and Ponce, Jean and LeCun, Yann},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022},
  note      = {arXiv:2105.04906}
}

@inproceedings{caron2021dino,
  title     = {Emerging Properties in Self-Supervised Vision Transformers},
  author    = {Caron, Mathilde and Touvron, Hugo and Misra, Ishan and J{\'e}gou, Herv{\'e} and Mairal, Julien and Bojanowski, Piotr and Joulin, Armand},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021},
  note      = {arXiv:2104.14294}
}

@inproceedings{he2022mae,
  title     = {Masked Autoencoders Are Scalable Vision Learners},
  author    = {He, Kaiming and Chen, Xinlei and Xie, Saining and Li, Yanghao and Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {16000--16009},
  year      = {2022},
  note      = {arXiv:2111.06377}
}

@article{skenderi2023graphjepa,
  title   = {Graph-level Representation Learning with Joint-Embedding Predictive Architectures},
  author  = {Skenderi, Geri and Li, Hang and Tang, Jiliang and Cristani, Marco},
  journal = {arXiv preprint arXiv:2309.16014},
  year    = {2023},
  note    = {Accepted in Transactions on Machine Learning Research}
}

@article{ma2026tgpm,
  title   = {Temporal Graph Pattern Machine},
  author  = {Ma, Yijun and Wang, Zehong and Sun, Weixiang and Ye, Yanfang},
  journal = {arXiv preprint arXiv:2601.22454},
  year    = {2026},
  note    = {GFM @ ICML Workshop (Oral) 2026}
}

@article{zhang2026sgjepa,
  title   = {Scalable and Efficient Joint Spiking Embedding Predictive Architecture for Large-Scale Dynamic Graphs},
  author  = {Zhang, Huizhe and Zhu, Yuchang and Zhong, Huazhen and Chen, Liang and Zheng, Zibin},
  journal = {arXiv preprint arXiv:2607.18412},
  year    = {2026}
}

@article{dygwm2026,
  title   = {Dynamic Graph World Modelling: Learning Future Dynamics from Temporal Context},
  author  = {Li, Bo and Yang, Yue and Huang, Yujin and Liu, Siao and Lemphers, David and Rodriguez Gomez, Sara E. and Borgnolo, Luke and Wang, Can and Zheng, Xin},
  journal = {arXiv preprint arXiv:2610.19364},
  year    = {2026}
}

@inproceedings{tian2021ddgcl,
  title     = {Self-supervised Representation Learning on Dynamic Graphs},
  author    = {Tian, Sheng and Wu, Ruofan and Shi, Leilei and Zhu, Liang and Xiong, Tao},
  booktitle = {Proceedings of the 30th ACM International Conference on Information \& Knowledge Management (CIKM)},
  pages     = {1814--1823},
  year      = {2021},
  doi       = {10.1145/3459637.3482389}
}

@article{alomrani2023dyg2vec,
  title   = {{DyG2Vec}: Efficient Representation Learning for Dynamic Graphs},
  author  = {Alomrani, Mohammad Ali and Biparva, Mahdi and Zhang, Yingxue and Coates, Mark},
  journal = {Transactions on Machine Learning Research},
  year    = {2023},
  note    = {arXiv:2210.16906}
}

% ---- statistics ----
@article{holm1979,
  title   = {A Simple Sequentially Rejective Multiple Test Procedure},
  author  = {Holm, Sture},
  journal = {Scandinavian Journal of Statistics},
  volume  = {6},
  number  = {2},
  pages   = {65--70},
  year    = {1979}
}

@incollection{politis1992circular,
  title     = {A Circular Block-Resampling Procedure for Stationary Data},
  author    = {Politis, Dimitris N. and Romano, Joseph P.},
  booktitle = {Exploring the Limits of Bootstrap},
  editor    = {LePage, R. and Billard, L.},
  publisher = {John Wiley},
  address   = {New York},
  pages     = {263--270},
  year      = {1992}
}

% ---- datasets and architecture ----
@article{panzarasa2009uci,
  title   = {Patterns and Dynamics of Users' Behavior and Interaction: Network Analysis of an Online Community},
  author  = {Panzarasa, Pietro and Opsahl, Tore and Carley, Kathleen M.},
  journal = {Journal of the American Society for Information Science and Technology},
  volume  = {60},
  number  = {5},
  pages   = {911--932},
  year    = {2009},
  doi     = {10.1002/asi.21015}
}

@article{vaswani2017attention,
  title   = {Attention Is All You Need},
  author  = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and Jones, Llion and Gomez, Aidan N. and Kaiser, Lukasz and Polosukhin, Illia},
  journal = {arXiv preprint arXiv:1706.03762},
  year    = {2017}
}

@inproceedings{loshchilov2019adamw,
  title     = {Decoupled Weight Decay Regularization},
  author    = {Loshchilov, Ilya and Hutter, Frank},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2019},
  note      = {arXiv:1711.05101}
}
```

Notes on the BibTeX:
- `holm1979`: the first name "Sture" is from general knowledge. The JSTOR/search records showed "S. Holm".
- `yan2023showcases` and `li2022uctopic` are left out on purpose; cite TGB-Seq for GoogleLocal. If they are
  needed, use the details in section 2, quoted from TGB-Seq's reference list.
- `huang2024utg` is left out on purpose (its UCI is not ours).
