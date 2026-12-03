# Round-2 tables (generated)

`python scripts/collect_report.py --runs runs --logs logs --datasets tgbl-wiki-v2 tgbl-uci GoogleLocal --code-commit c669e8a4b895a93ae9ff4f26dc47507886a96aac`


## tgbl-wiki-v2

Edge features (learned runs; EdgeBank never uses them): use_edge_feat=true, edge_dim=172: 70 runs.

### tgbl-wiki-v2 (test MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_long | 5 (0,1,2,3,4) | 0.4807 ± 0.0074 | 0.5293 ± 0.0094 | 0.0777 ± 0.0132 | 0.2517 ± 0.0084 | 23621 / 21077 / 2544 / 2493 | 59,59,59,59,59 | yes |
| A_scratch | 5 (0,1,2,3,4) | 0.4432 ± 0.0096 | 0.4850 ± 0.0111 | 0.0970 ± 0.0067 | 0.2407 ± 0.0158 | 23621 / 21077 / 2544 / 2493 | 22,18,14,25,30 | yes |
| A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1963 ± 0.0015 | 0.2113 ± 0.0019 | 0.0719 ± 0.0047 | 0.1244 ± 0.0060 | 23621 / 21077 / 2544 / 2493 | 9,8,8,8,10 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.8020 ± 0.0025 | 0.8892 ± 0.0030 | 0.0796 ± 0.0017 | 0.4225 ± 0.0275 | 23621 / 21077 / 2544 / 2493 | 8,9,10,8,8 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.4935 ± 0.0112 | 0.5427 ± 0.0133 | 0.0861 ± 0.0152 | 0.2640 ± 0.0063 | 23621 / 21077 / 2544 / 2493 | 23,42,24,29,49 | yes |
| B_jepa_ft_frac10 | 5 (0,1,2,3,4) | 0.3370 ± 0.0134 | 0.3725 ± 0.0157 | 0.0427 ± 0.0096 | 0.1527 ± 0.0052 | 23621 / 21077 / 2544 / 2493 | 50,50,50,50,50 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.7987 ± 0.0031 | 0.8855 ± 0.0032 | 0.0798 ± 0.0044 | 0.4153 ± 0.0182 | 23621 / 21077 / 2544 / 2493 | 10,9,8,9,8 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.4446 ± 0.0109 | 0.4919 ± 0.0121 | 0.0529 ± 0.0070 | 0.1961 ± 0.0074 | 23621 / 21077 / 2544 / 2493 | 39,19,43,36,50 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.7741 ± 0.0017 | 0.8633 ± 0.0012 | 0.0350 ± 0.0061 | 0.4632 ± 0.0082 | 23621 / 21077 / 2544 / 2493 | 13,16,22,13,18 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.4821 ± 0.0272 | 0.5290 ± 0.0305 | 0.0939 ± 0.0084 | 0.2689 ± 0.0167 | 23621 / 21077 / 2544 / 2493 | 47,35,32,39,23 | yes |
| D_cpc_ft_frac10 | 5 (0,1,2,3,4) | 0.2901 ± 0.0707 | 0.3198 ± 0.0811 | 0.0442 ± 0.0163 | 0.1412 ± 0.0203 | 23621 / 21077 / 2544 / 2493 | 50,50,50,50,8 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.8005 ± 0.0013 | 0.8877 ± 0.0018 | 0.0777 ± 0.0081 | 0.4161 ± 0.0174 | 23621 / 21077 / 2544 / 2493 | 10,8,8,8,9 | yes |
| edgebank_tw | 1 (0) | 0.6440 | 0.7214 | 0.0020 | 0.3867 | 23621 / 21077 / 2544 / 2493 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.5250 | 0.5881 | 0.0020 | 0.4281 | 23621 / 21077 / 2544 / 2493 | 0 | yes |
### tgbl-wiki-v2: paired test MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0503 ± 0.0074 | 0.0577 ± 0.0083 | -0.0109 ± 0.0128 | 0.0233 ± 0.0160 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | 0.0014 ± 0.0080 | 0.0069 ± 0.0095 | -0.0441 ± 0.0134 | -0.0446 ± 0.0207 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0389 ± 0.0361 | 0.0440 ± 0.0407 | -0.0031 ± 0.0137 | 0.0283 ± 0.0280 |
### tgbl-wiki-v2: paired test MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0033 ± 0.0033 | -0.0037 ± 0.0038 | 0.0002 ± 0.0059 | -0.0072 ± 0.0323 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0279 ± 0.0017 | -0.0259 ± 0.0021 | -0.0447 ± 0.0077 | 0.0407 ± 0.0240 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0015 ± 0.0030 | -0.0015 ± 0.0036 | -0.0019 ± 0.0071 | -0.0063 ± 0.0363 |
### tgbl-wiki-v2: paired test MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0114 ± 0.0374 | 0.0137 ± 0.0427 | -0.0078 ± 0.0233 | -0.0049 ± 0.0223 |
### tgbl-wiki-v2: paired test MRR difference vs A_long (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_long | 5 (0,1,2,3,4) | 0.0129 ± 0.0114 | 0.0134 ± 0.0135 | 0.0084 ± 0.0099 | 0.0124 ± 0.0039 |
| D_cpc_ft - A_long | 5 (0,1,2,3,4) | 0.0015 ± 0.0276 | -0.0003 ± 0.0317 | 0.0162 ± 0.0207 | 0.0173 ± 0.0238 |
### tgbl-wiki-v2: paired test MRR difference vs A_scratch_frac10 (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_frac10 - A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1407 ± 0.0131 | 0.1613 ± 0.0152 | -0.0292 ± 0.0100 | 0.0283 ± 0.0069 |
| D_cpc_ft_frac10 - A_scratch_frac10 | 5 (0,1,2,3,4) | 0.0938 ± 0.0705 | 0.1085 ± 0.0812 | -0.0277 ± 0.0183 | 0.0168 ± 0.0171 |
### tgbl-wiki-v2 (val MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_long | 5 (0,1,2,3,4) | 0.5333 ± 0.0196 | 0.5802 ± 0.0218 | 0.0691 ± 0.0038 | 0.2604 ± 0.0094 | 23621 / 21453 / 2168 / 2350 | 59,59,59,59,59 | yes |
| A_scratch | 5 (0,1,2,3,4) | 0.4738 ± 0.0093 | 0.5142 ± 0.0100 | 0.0748 ± 0.0073 | 0.2252 ± 0.0123 | 23621 / 21453 / 2168 / 2350 | 22,18,14,25,30 | yes |
| A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1897 ± 0.0019 | 0.2042 ± 0.0021 | 0.0462 ± 0.0036 | 0.0939 ± 0.0058 | 23621 / 21453 / 2168 / 2350 | 9,8,8,8,10 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.8182 ± 0.0025 | 0.8950 ± 0.0028 | 0.0577 ± 0.0047 | 0.4438 ± 0.0304 | 23621 / 21453 / 2168 / 2350 | 8,9,10,8,8 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.5619 ± 0.0176 | 0.6110 ± 0.0197 | 0.0758 ± 0.0041 | 0.2823 ± 0.0122 | 23621 / 21453 / 2168 / 2350 | 23,42,24,29,49 | yes |
| B_jepa_ft_frac10 | 5 (0,1,2,3,4) | 0.3741 ± 0.0139 | 0.4081 ± 0.0153 | 0.0379 ± 0.0086 | 0.1418 ± 0.0099 | 23621 / 21453 / 2168 / 2350 | 50,50,50,50,50 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.8160 ± 0.0024 | 0.8925 ± 0.0026 | 0.0598 ± 0.0029 | 0.4366 ± 0.0176 | 23621 / 21453 / 2168 / 2350 | 10,9,8,9,8 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.5295 ± 0.0107 | 0.5772 ± 0.0113 | 0.0581 ± 0.0061 | 0.2586 ± 0.0152 | 23621 / 21453 / 2168 / 2350 | 39,19,43,36,50 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.7906 ± 0.0004 | 0.8667 ± 0.0007 | 0.0378 ± 0.0046 | 0.5098 ± 0.0027 | 23621 / 21453 / 2168 / 2350 | 13,16,22,13,18 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.5294 ± 0.0327 | 0.5752 ± 0.0361 | 0.0760 ± 0.0036 | 0.2707 ± 0.0226 | 23621 / 21453 / 2168 / 2350 | 47,35,32,39,23 | yes |
| D_cpc_ft_frac10 | 5 (0,1,2,3,4) | 0.3091 ± 0.0915 | 0.3369 ± 0.1011 | 0.0338 ± 0.0079 | 0.1269 ± 0.0293 | 23621 / 21453 / 2168 / 2350 | 50,50,50,50,8 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.8176 ± 0.0012 | 0.8943 ± 0.0012 | 0.0591 ± 0.0031 | 0.4414 ± 0.0227 | 23621 / 21453 / 2168 / 2350 | 10,8,8,8,9 | yes |
| edgebank_tw | 1 (0) | 0.6660 | 0.7331 | 0.0020 | 0.4292 | 23621 / 21453 / 2168 / 2350 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.5613 | 0.6178 | 0.0020 | 0.4740 | 23621 / 21453 / 2168 / 2350 | 0 | yes |
### tgbl-wiki-v2: paired val MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0880 ± 0.0192 | 0.0968 ± 0.0207 | 0.0011 ± 0.0068 | 0.0571 ± 0.0140 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | 0.0557 ± 0.0092 | 0.0630 ± 0.0101 | -0.0166 ± 0.0018 | 0.0335 ± 0.0153 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0556 ± 0.0367 | 0.0611 ± 0.0404 | 0.0012 ± 0.0100 | 0.0456 ± 0.0290 |
### tgbl-wiki-v2: paired val MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0022 ± 0.0015 | -0.0026 ± 0.0022 | 0.0021 ± 0.0065 | -0.0072 ± 0.0327 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0276 ± 0.0022 | -0.0284 ± 0.0021 | -0.0198 ± 0.0042 | 0.0660 ± 0.0323 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0005 ± 0.0023 | -0.0007 ± 0.0024 | 0.0014 ± 0.0049 | -0.0024 ± 0.0406 |
### tgbl-wiki-v2: paired val MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0324 ± 0.0466 | 0.0357 ± 0.0517 | -0.0002 ± 0.0071 | 0.0115 ± 0.0313 |
### tgbl-wiki-v2: paired val MRR difference vs A_long (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_long | 5 (0,1,2,3,4) | 0.0286 ± 0.0278 | 0.0308 ± 0.0309 | 0.0068 ± 0.0043 | 0.0219 ± 0.0125 |
| D_cpc_ft - A_long | 5 (0,1,2,3,4) | -0.0039 ± 0.0208 | -0.0049 ± 0.0232 | 0.0069 ± 0.0072 | 0.0103 ± 0.0215 |
### tgbl-wiki-v2: paired val MRR difference vs A_scratch_frac10 (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_frac10 - A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1844 ± 0.0152 | 0.2039 ± 0.0165 | -0.0083 ± 0.0073 | 0.0480 ± 0.0072 |
| D_cpc_ft_frac10 - A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1194 ± 0.0909 | 0.1327 ± 0.1007 | -0.0124 ± 0.0101 | 0.0330 ± 0.0297 |
### tgbl-wiki-v2 (val_excl_sel MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_long | 5 (0,1,2,3,4) | 0.5331 ± 0.0193 | 0.5798 ± 0.0215 | 0.0686 ± 0.0042 | 0.2602 ± 0.0094 | 21621 / 19646 / 1975 / 2146 | 59,59,59,59,59 | NO |
| A_scratch | 5 (0,1,2,3,4) | 0.4731 ± 0.0099 | 0.5132 ± 0.0105 | 0.0736 ± 0.0081 | 0.2242 ± 0.0133 | 21621 / 19646 / 1975 / 2146 | 22,18,14,25,30 | NO |
| A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1901 ± 0.0020 | 0.2047 ± 0.0022 | 0.0451 ± 0.0028 | 0.0934 ± 0.0054 | 21621 / 19646 / 1975 / 2146 | 9,8,8,8,10 | NO |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.8190 ± 0.0025 | 0.8955 ± 0.0028 | 0.0575 ± 0.0052 | 0.4443 ± 0.0309 | 21621 / 19646 / 1975 / 2146 | 8,9,10,8,8 | NO |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.5620 ± 0.0175 | 0.6108 ± 0.0195 | 0.0759 ± 0.0032 | 0.2829 ± 0.0125 | 21621 / 19646 / 1975 / 2146 | 23,42,24,29,49 | NO |
| B_jepa_ft_frac10 | 5 (0,1,2,3,4) | 0.3740 ± 0.0140 | 0.4079 ± 0.0154 | 0.0374 ± 0.0075 | 0.1421 ± 0.0104 | 21621 / 19646 / 1975 / 2146 | 50,50,50,50,50 | NO |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.8171 ± 0.0025 | 0.8932 ± 0.0027 | 0.0596 ± 0.0034 | 0.4376 ± 0.0178 | 21621 / 19646 / 1975 / 2146 | 10,9,8,9,8 | NO |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.5305 ± 0.0109 | 0.5780 ± 0.0115 | 0.0588 ± 0.0061 | 0.2590 ± 0.0160 | 21621 / 19646 / 1975 / 2146 | 39,19,43,36,50 | NO |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.7916 ± 0.0004 | 0.8673 ± 0.0007 | 0.0381 ± 0.0048 | 0.5100 ± 0.0027 | 21621 / 19646 / 1975 / 2146 | 13,16,22,13,18 | NO |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.5289 ± 0.0329 | 0.5745 ± 0.0364 | 0.0756 ± 0.0038 | 0.2714 ± 0.0229 | 21621 / 19646 / 1975 / 2146 | 47,35,32,39,23 | NO |
| D_cpc_ft_frac10 | 5 (0,1,2,3,4) | 0.3089 ± 0.0914 | 0.3366 ± 0.1009 | 0.0333 ± 0.0074 | 0.1276 ± 0.0296 | 21621 / 19646 / 1975 / 2146 | 50,50,50,50,8 | NO |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.8186 ± 0.0013 | 0.8950 ± 0.0013 | 0.0589 ± 0.0034 | 0.4428 ± 0.0235 | 21621 / 19646 / 1975 / 2146 | 10,8,8,8,9 | NO |
### tgbl-wiki-v2: paired val_excl_sel MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0889 ± 0.0192 | 0.0976 ± 0.0208 | 0.0022 ± 0.0078 | 0.0587 ± 0.0146 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | 0.0575 ± 0.0092 | 0.0647 ± 0.0102 | -0.0148 ± 0.0025 | 0.0348 ± 0.0172 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0559 ± 0.0374 | 0.0613 ± 0.0410 | 0.0019 ± 0.0104 | 0.0471 ± 0.0294 |
### tgbl-wiki-v2: paired val_excl_sel MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0019 ± 0.0016 | -0.0023 ± 0.0022 | 0.0021 ± 0.0071 | -0.0067 ± 0.0329 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0274 ± 0.0022 | -0.0282 ± 0.0021 | -0.0194 ± 0.0050 | 0.0657 ± 0.0328 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0004 ± 0.0023 | -0.0006 ± 0.0023 | 0.0014 ± 0.0054 | -0.0016 ± 0.0409 |
### tgbl-wiki-v2: paired val_excl_sel MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0330 ± 0.0467 | 0.0363 ± 0.0518 | 0.0003 ± 0.0065 | 0.0115 ± 0.0308 |
### tgbl-wiki-v2: paired val_excl_sel MRR difference vs A_long (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_long | 5 (0,1,2,3,4) | 0.0288 ± 0.0276 | 0.0310 ± 0.0306 | 0.0073 ± 0.0047 | 0.0227 ± 0.0110 |
| D_cpc_ft - A_long | 5 (0,1,2,3,4) | -0.0042 ± 0.0211 | -0.0053 ± 0.0236 | 0.0069 ± 0.0073 | 0.0112 ± 0.0219 |
### tgbl-wiki-v2: paired val_excl_sel MRR difference vs A_scratch_frac10 (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_frac10 - A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1839 ± 0.0154 | 0.2032 ± 0.0168 | -0.0077 ± 0.0064 | 0.0487 ± 0.0078 |
| D_cpc_ft_frac10 - A_scratch_frac10 | 5 (0,1,2,3,4) | 0.1188 ± 0.0908 | 0.1320 ± 0.1004 | -0.0118 ± 0.0089 | 0.0342 ± 0.0301 |

### tgbl-wiki-v2: EdgeBank

|  | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 1` (attempt 1) | 0.5613 | 0.6660 | 0.5250 | 0.6440 |
| `edgebank_tgb_reference.py --bs 200` (attempt 1) | 0.5267 | 0.5997 | 0.4947 | 0.5710 |


### tgbl-wiki-v2: A_long check (epochs_run == train.min_epochs == train.epochs)

N = 59; all ok

| seed | epochs_run | train.epochs | train.min_epochs | check |
|---|---|---|---|---|
| 0 | 59 | 59 | 59 | ok |
| 1 | 59 | 59 | 59 | ok |
| 2 | 59 | 59 | 59 | ok |
| 3 | 59 | 59 | 59 | ok |
| 4 | 59 | 59 | 59 | ok |


### tgbl-wiki-v2: pretraining collapse metrics, final epoch

| setup | seed | epochs run / pretrain.epochs | loss | ctx RankMe (init) | ctx RankMe | min ctx RankMe (epoch) | ctx mean std | ctx mean cos | tgt RankMe | valid-target frac per horizon | train min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pretrain_cpc | 0 | 30/30 | 1.6974 | 102.0 | 134.8 | 112.6 (ep 1) | 0.837 | 0.059 | 134.5 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.9 |
| pretrain_cpc | 1 | 30/30 | 1.6938 | 103.4 | 134.8 | 111.3 (ep 1) | 0.837 | 0.057 | 134.6 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.9 |
| pretrain_cpc | 2 | 30/30 | 1.7074 | 100.8 | 134.7 | 110.5 (ep 1) | 0.839 | 0.059 | 134.5 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.9 |
| pretrain_cpc | 3 | 30/30 | 1.6983 | 101.3 | 134.5 | 111.3 (ep 1) | 0.838 | 0.058 | 134.2 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.9 |
| pretrain_cpc | 4 | 30/30 | 1.7009 | 103.8 | 134.9 | 112.4 (ep 1) | 0.835 | 0.058 | 134.7 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.9 |
| pretrain_jepa | 0 | 30/30 | 0.1503 | 102.0 | 134.0 | 54.3 (ep 1) | 0.850 | 0.085 | 133.6 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.8 |
| pretrain_jepa | 1 | 30/30 | 0.1527 | 103.4 | 134.2 | 64.4 (ep 1) | 0.850 | 0.090 | 133.9 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.8 |
| pretrain_jepa | 2 | 30/30 | 0.1543 | 100.8 | 133.8 | 58.2 (ep 1) | 0.852 | 0.085 | 133.5 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.8 |
| pretrain_jepa | 3 | 30/30 | 0.1531 | 101.3 | 133.9 | 64.0 (ep 1) | 0.859 | 0.078 | 133.6 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.8 |
| pretrain_jepa | 4 | 30/30 | 0.1514 | 103.8 | 134.2 | 58.0 (ep 1) | 0.853 | 0.079 | 133.9 | 1:1.000 2:0.966 4:0.925 8:0.868 | 3.8 |


## tgbl-uci

Edge features (learned runs; EdgeBank never uses them): use_edge_feat=false, edge_dim=0: 55 runs.

### tgbl-uci (test MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_long | 5 (0,1,2,3,4) | 0.2287 ± 0.0080 | 0.2887 ± 0.0096 | 0.0798 ± 0.0054 | 0.1723 ± 0.0076 | 8976 / 6399 / 2577 / 430 | 47,47,47,47,47 | yes |
| A_scratch | 5 (0,1,2,3,4) | 0.2301 ± 0.0084 | 0.2899 ± 0.0100 | 0.0815 ± 0.0056 | 0.1739 ± 0.0075 | 8976 / 6399 / 2577 / 430 | 15,21,16,16,9 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.4450 ± 0.0040 | 0.6079 ± 0.0042 | 0.0405 ± 0.0039 | 0.3227 ± 0.0052 | 8976 / 6399 / 2577 / 430 | 15,17,15,14,14 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.2268 ± 0.0146 | 0.2852 ± 0.0177 | 0.0819 ± 0.0103 | 0.1663 ± 0.0081 | 8976 / 6399 / 2577 / 430 | 20,24,12,15,17 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.4437 ± 0.0051 | 0.6054 ± 0.0057 | 0.0421 ± 0.0044 | 0.3201 ± 0.0070 | 8976 / 6399 / 2577 / 430 | 13,14,13,15,13 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.1622 ± 0.0140 | 0.1987 ± 0.0188 | 0.0716 ± 0.0050 | 0.1088 ± 0.0139 | 8976 / 6399 / 2577 / 430 | 50,34,48,50,50 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.4131 ± 0.0040 | 0.5682 ± 0.0051 | 0.0278 ± 0.0035 | 0.3452 ± 0.0254 | 8976 / 6399 / 2577 / 430 | 23,23,29,50,17 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.2175 ± 0.0150 | 0.2744 ± 0.0171 | 0.0760 ± 0.0108 | 0.1583 ± 0.0134 | 8976 / 6399 / 2577 / 430 | 18,19,8,17,16 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.4412 ± 0.0040 | 0.6027 ± 0.0049 | 0.0404 ± 0.0020 | 0.3091 ± 0.0121 | 8976 / 6399 / 2577 / 430 | 13,14,15,14,14 | yes |
| edgebank_tw | 1 (0) | 0.3234 | 0.4528 | 0.0020 | 0.2497 | 8976 / 6399 / 2577 / 430 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.1084 | 0.1513 | 0.0019 | 0.2888 | 8976 / 6399 / 2577 / 430 | 0 | yes |

### tgbl-uci: paired test MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | -0.0032 ± 0.0119 | -0.0047 ± 0.0161 | 0.0004 ± 0.0091 | -0.0075 ± 0.0091 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | -0.0678 ± 0.0117 | -0.0912 ± 0.0170 | -0.0099 ± 0.0043 | -0.0651 ± 0.0198 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | -0.0126 ± 0.0142 | -0.0155 ± 0.0168 | -0.0054 ± 0.0102 | -0.0155 ± 0.0101 |

### tgbl-uci: paired test MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0013 ± 0.0064 | -0.0025 ± 0.0074 | 0.0016 ± 0.0049 | -0.0026 ± 0.0045 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0319 ± 0.0065 | -0.0397 ± 0.0076 | -0.0127 ± 0.0062 | 0.0224 ± 0.0276 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0038 ± 0.0036 | -0.0053 ± 0.0044 | -0.0001 ± 0.0027 | -0.0136 ± 0.0094 |

### tgbl-uci: paired test MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0094 ± 0.0105 | 0.0108 ± 0.0144 | 0.0058 ± 0.0022 | 0.0080 ± 0.0089 |

### tgbl-uci: paired test MRR difference vs A_long (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_long | 5 (0,1,2,3,4) | -0.0019 ± 0.0152 | -0.0034 ± 0.0190 | 0.0020 ± 0.0112 | -0.0059 ± 0.0102 |
| D_cpc_ft - A_long | 5 (0,1,2,3,4) | -0.0112 ± 0.0164 | -0.0142 ± 0.0187 | -0.0038 ± 0.0126 | -0.0139 ± 0.0138 |

### tgbl-uci (val MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_long | 5 (0,1,2,3,4) | 0.2040 ± 0.0039 | 0.2767 ± 0.0057 | 0.0815 ± 0.0026 | 0.1127 ± 0.0069 | 8975 / 5630 / 3345 / 742 | 47,47,47,47,47 | yes |
| A_scratch | 5 (0,1,2,3,4) | 0.2033 ± 0.0036 | 0.2759 ± 0.0050 | 0.0812 ± 0.0030 | 0.1119 ± 0.0073 | 8975 / 5630 / 3345 / 742 | 15,21,16,16,9 | yes |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.3688 ± 0.0040 | 0.5619 ± 0.0048 | 0.0439 ± 0.0031 | 0.2208 ± 0.0108 | 8975 / 5630 / 3345 / 742 | 15,17,15,14,14 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.2095 ± 0.0054 | 0.2845 ± 0.0070 | 0.0832 ± 0.0028 | 0.1109 ± 0.0024 | 8975 / 5630 / 3345 / 742 | 20,24,12,15,17 | yes |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.3705 ± 0.0015 | 0.5633 ± 0.0021 | 0.0460 ± 0.0023 | 0.2162 ± 0.0124 | 8975 / 5630 / 3345 / 742 | 13,14,13,15,13 | yes |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.1384 ± 0.0115 | 0.1795 ± 0.0169 | 0.0693 ± 0.0046 | 0.0610 ± 0.0082 | 8975 / 5630 / 3345 / 742 | 50,34,48,50,50 | yes |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.3334 ± 0.0040 | 0.5167 ± 0.0073 | 0.0248 ± 0.0023 | 0.2569 ± 0.0212 | 8975 / 5630 / 3345 / 742 | 23,23,29,50,17 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.2074 ± 0.0080 | 0.2804 ± 0.0107 | 0.0847 ± 0.0040 | 0.1121 ± 0.0080 | 8975 / 5630 / 3345 / 742 | 18,19,8,17,16 | yes |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.3681 ± 0.0022 | 0.5600 ± 0.0038 | 0.0451 ± 0.0027 | 0.2100 ± 0.0111 | 8975 / 5630 / 3345 / 742 | 13,14,15,14,14 | yes |
| edgebank_tw | 1 (0) | 0.2300 | 0.3654 | 0.0020 | 0.2288 | 8975 / 5630 / 3345 / 742 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.1143 | 0.1810 | 0.0019 | 0.2379 | 8975 / 5630 / 3345 / 742 | 0 | yes |

### tgbl-uci: paired val MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0061 ± 0.0081 | 0.0086 ± 0.0109 | 0.0020 ± 0.0049 | -0.0010 ± 0.0053 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | -0.0649 ± 0.0149 | -0.0964 ± 0.0212 | -0.0119 ± 0.0073 | -0.0509 ± 0.0122 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0041 ± 0.0085 | 0.0045 ± 0.0117 | 0.0035 ± 0.0037 | 0.0002 ± 0.0096 |

### tgbl-uci: paired val MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.0016 ± 0.0033 | 0.0014 ± 0.0042 | 0.0021 ± 0.0023 | -0.0046 ± 0.0066 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0355 ± 0.0052 | -0.0452 ± 0.0083 | -0.0191 ± 0.0030 | 0.0361 ± 0.0199 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0007 ± 0.0042 | -0.0019 ± 0.0064 | 0.0012 ± 0.0024 | -0.0108 ± 0.0142 |

### tgbl-uci: paired val MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0020 ± 0.0071 | 0.0041 ± 0.0100 | -0.0015 ± 0.0034 | -0.0012 ± 0.0072 |

### tgbl-uci: paired val MRR difference vs A_long (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_long | 5 (0,1,2,3,4) | 0.0055 ± 0.0082 | 0.0077 ± 0.0112 | 0.0017 ± 0.0045 | -0.0018 ± 0.0052 |
| D_cpc_ft - A_long | 5 (0,1,2,3,4) | 0.0034 ± 0.0079 | 0.0036 ± 0.0110 | 0.0031 ± 0.0034 | -0.0006 ± 0.0108 |

### tgbl-uci (val_excl_sel MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_long | 5 (0,1,2,3,4) | 0.2047 ± 0.0039 | 0.2793 ± 0.0057 | 0.0807 ± 0.0021 | 0.1130 ± 0.0077 | 6975 / 4354 / 2621 / 577 | 47,47,47,47,47 | NO |
| A_scratch | 5 (0,1,2,3,4) | 0.2039 ± 0.0036 | 0.2786 ± 0.0051 | 0.0798 ± 0.0030 | 0.1106 ± 0.0075 | 6975 / 4354 / 2621 / 577 | 15,21,16,16,9 | NO |
| A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.3690 ± 0.0039 | 0.5652 ± 0.0049 | 0.0431 ± 0.0029 | 0.2170 ± 0.0098 | 6975 / 4354 / 2621 / 577 | 15,17,15,14,14 | NO |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.2099 ± 0.0054 | 0.2864 ± 0.0068 | 0.0828 ± 0.0034 | 0.1097 ± 0.0018 | 6975 / 4354 / 2621 / 577 | 20,24,12,15,17 | NO |
| B_jepa_ft_pairfeats | 5 (0,1,2,3,4) | 0.3713 ± 0.0015 | 0.5676 ± 0.0024 | 0.0452 ± 0.0021 | 0.2114 ± 0.0126 | 6975 / 4354 / 2621 / 577 | 13,14,13,15,13 | NO |
| C_jepa_frozen | 5 (0,1,2,3,4) | 0.1382 ± 0.0121 | 0.1787 ± 0.0175 | 0.0708 ± 0.0057 | 0.0601 ± 0.0081 | 6975 / 4354 / 2621 / 577 | 50,34,48,50,50 | NO |
| C_jepa_frozen_pairfeats | 5 (0,1,2,3,4) | 0.3335 ± 0.0040 | 0.5196 ± 0.0074 | 0.0245 ± 0.0026 | 0.2476 ± 0.0188 | 6975 / 4354 / 2621 / 577 | 23,23,29,50,17 | NO |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.2079 ± 0.0087 | 0.2822 ± 0.0117 | 0.0846 ± 0.0039 | 0.1128 ± 0.0082 | 6975 / 4354 / 2621 / 577 | 18,19,8,17,16 | NO |
| D_cpc_ft_pairfeats | 5 (0,1,2,3,4) | 0.3683 ± 0.0024 | 0.5632 ± 0.0042 | 0.0446 ± 0.0027 | 0.2046 ± 0.0126 | 6975 / 4354 / 2621 / 577 | 13,14,15,14,14 | NO |

### tgbl-uci: paired val_excl_sel MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | 0.0060 ± 0.0082 | 0.0077 ± 0.0109 | 0.0030 ± 0.0053 | -0.0009 ± 0.0069 |
| C_jepa_frozen - A_scratch | 5 (0,1,2,3,4) | -0.0657 ± 0.0154 | -0.0999 ± 0.0220 | -0.0090 ± 0.0081 | -0.0505 ± 0.0132 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0040 ± 0.0090 | 0.0036 ± 0.0124 | 0.0048 ± 0.0040 | 0.0022 ± 0.0105 |

### tgbl-uci: paired val_excl_sel MRR difference vs A_scratch_pairfeats (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | 0.0022 ± 0.0034 | 0.0023 ± 0.0041 | 0.0021 ± 0.0026 | -0.0056 ± 0.0069 |
| C_jepa_frozen_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0355 ± 0.0052 | -0.0457 ± 0.0088 | -0.0186 ± 0.0028 | 0.0306 ± 0.0172 |
| D_cpc_ft_pairfeats - A_scratch_pairfeats | 5 (0,1,2,3,4) | -0.0007 ± 0.0050 | -0.0020 ± 0.0076 | 0.0014 ± 0.0029 | -0.0124 ± 0.0146 |

### tgbl-uci: paired val_excl_sel MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | 0.0020 ± 0.0080 | 0.0042 ± 0.0107 | -0.0017 ± 0.0040 | -0.0031 ± 0.0083 |

### tgbl-uci: paired val_excl_sel MRR difference vs A_long (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_long | 5 (0,1,2,3,4) | 0.0052 ± 0.0084 | 0.0070 ± 0.0113 | 0.0021 ± 0.0048 | -0.0033 ± 0.0064 |
| D_cpc_ft - A_long | 5 (0,1,2,3,4) | 0.0032 ± 0.0086 | 0.0029 ± 0.0120 | 0.0039 ± 0.0034 | -0.0002 ± 0.0137 |


### tgbl-uci: EdgeBank

|  | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.1143 | 0.2300 | 0.1084 | 0.3234 |
| `edgebank_tgb_reference.py --bs 1` (attempt 1) | 0.1143 | 0.2300 | 0.1086 | 0.3240 |
| `edgebank_tgb_reference.py --bs 200` (attempt 1) | 0.0817 | 0.1601 | 0.0785 | 0.2216 |


### tgbl-uci: A_long check (epochs_run == train.min_epochs == train.epochs)

N = 47; all ok

| seed | epochs_run | train.epochs | train.min_epochs | check |
|---|---|---|---|---|
| 0 | 47 | 47 | 47 | ok |
| 1 | 47 | 47 | 47 | ok |
| 2 | 47 | 47 | 47 | ok |
| 3 | 47 | 47 | 47 | ok |
| 4 | 47 | 47 | 47 | ok |


### tgbl-uci: pretraining collapse metrics, final epoch

| setup | seed | epochs run / pretrain.epochs | loss | ctx RankMe (init) | ctx RankMe | min ctx RankMe (epoch) | ctx mean std | ctx mean cos | tgt RankMe | valid-target frac per horizon | train min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pretrain_cpc | 0 | 30/30 | 4.2228 | 90.2 | 125.0 | 94.5 (ep 1) | 0.660 | 0.070 | 124.5 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.3 |
| pretrain_cpc | 1 | 30/30 | 4.2358 | 96.3 | 124.1 | 96.5 (ep 1) | 0.660 | 0.067 | 123.7 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.4 |
| pretrain_cpc | 2 | 30/30 | 4.2373 | 93.1 | 124.2 | 94.9 (ep 1) | 0.666 | 0.062 | 123.7 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.4 |
| pretrain_cpc | 3 | 30/30 | 4.2265 | 95.6 | 124.9 | 95.7 (ep 1) | 0.661 | 0.062 | 124.4 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.4 |
| pretrain_cpc | 4 | 30/30 | 4.2343 | 90.7 | 124.5 | 93.4 (ep 1) | 0.669 | 0.069 | 124.0 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.3 |
| pretrain_jepa | 0 | 30/30 | 0.0802 | 90.2 | 71.1 | 41.3 (ep 7) | 0.613 | 0.502 | 61.7 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.4 |
| pretrain_jepa | 1 | 30/30 | 0.0674 | 96.3 | 63.4 | 36.0 (ep 8) | 0.755 | 0.206 | 53.8 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.3 |
| pretrain_jepa | 2 | 30/30 | 0.0707 | 93.1 | 68.6 | 37.4 (ep 9) | 0.699 | 0.320 | 58.3 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.4 |
| pretrain_jepa | 3 | 30/30 | 0.0534 | 95.6 | 56.5 | 35.9 (ep 10) | 0.691 | 0.362 | 48.7 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.2 |
| pretrain_jepa | 4 | 30/30 | 0.0805 | 90.7 | 72.3 | 39.5 (ep 8) | 0.712 | 0.304 | 63.2 | 1:1.000 2:0.970 4:0.921 8:0.847 | 3.2 |


## GoogleLocal

Edge features (learned runs; EdgeBank never uses them): use_edge_feat=true, edge_dim=0: 25 runs.

### GoogleLocal (test MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.4215 ± 0.0127 | - | 0.4215 ± 0.0127 | 0.2722 ± 0.0226 | 43546 / 0 / 43546 / 4933 | 40,33,50,50,42 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.4004 ± 0.0048 | - | 0.4004 ± 0.0048 | 0.2697 ± 0.0093 | 43546 / 0 / 43546 / 4933 | 41,46,36,30,38 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.4373 ± 0.0054 | - | 0.4373 ± 0.0054 | 0.3061 ± 0.0152 | 43546 / 0 / 43546 / 4933 | 25,27,30,21,14 | yes |
| edgebank_tw | 1 (0) | 0.0196 | - | 0.0196 | 0.0196 | 43546 / 0 / 43546 / 4933 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.0196 | - | 0.0196 | 0.0196 | 43546 / 0 / 43546 / 4933 | 0 | yes |

### GoogleLocal: paired test MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | -0.0212 ± 0.0166 | - | -0.0212 ± 0.0166 | -0.0025 ± 0.0304 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0157 ± 0.0132 | - | 0.0157 ± 0.0132 | 0.0339 ± 0.0240 |

WARNING: C_jepa_frozen vs A_scratch: no seeds in common, no delta row (C_jepa_frozen: no run with split 'test'; A_scratch: seeds [0, 1, 2, 3, 4])

### GoogleLocal: paired test MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | -0.0369 ± 0.0053 | - | -0.0369 ± 0.0053 | -0.0364 ± 0.0151 |

### GoogleLocal (val MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.4618 ± 0.0123 | - | 0.4618 ± 0.0123 | 0.2986 ± 0.0233 | 67588 / 0 / 67588 / 8460 | 40,33,50,50,42 | yes |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.4445 ± 0.0051 | - | 0.4445 ± 0.0051 | 0.2981 ± 0.0092 | 67588 / 0 / 67588 / 8460 | 41,46,36,30,38 | yes |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.4773 ± 0.0057 | - | 0.4773 ± 0.0057 | 0.3354 ± 0.0150 | 67588 / 0 / 67588 / 8460 | 25,27,30,21,14 | yes |
| edgebank_tw | 1 (0) | 0.0196 | - | 0.0196 | 0.0196 | 67588 / 0 / 67588 / 8460 | 0 | yes |
| edgebank_unlimited | 1 (0) | 0.0196 | - | 0.0196 | 0.0196 | 67588 / 0 / 67588 / 8460 | 0 | yes |

### GoogleLocal: paired val MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | -0.0174 ± 0.0155 | - | -0.0174 ± 0.0155 | -0.0005 ± 0.0299 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0154 ± 0.0135 | - | 0.0154 ± 0.0135 | 0.0368 ± 0.0264 |

WARNING: C_jepa_frozen vs A_scratch: no seeds in common, no delta row (C_jepa_frozen: no run with split 'val'; A_scratch: seeds [0, 1, 2, 3, 4])

### GoogleLocal: paired val MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | -0.0328 ± 0.0044 | - | -0.0328 ± 0.0044 | -0.0374 ± 0.0206 |

### GoogleLocal (val_excl_sel MRR)

| setup | n (seeds) | overall | repeated | new | low-history | events (all/rep/new/low) | epochs | full split |
|---|---|---|---|---|---|---|---|---|
| A_scratch | 5 (0,1,2,3,4) | 0.4617 ± 0.0123 | - | 0.4617 ± 0.0123 | 0.2991 ± 0.0232 | 65588 / 0 / 65588 / 8213 | 40,33,50,50,42 | NO |
| B_jepa_ft | 5 (0,1,2,3,4) | 0.4444 ± 0.0050 | - | 0.4444 ± 0.0050 | 0.2984 ± 0.0089 | 65588 / 0 / 65588 / 8213 | 41,46,36,30,38 | NO |
| D_cpc_ft | 5 (0,1,2,3,4) | 0.4772 ± 0.0056 | - | 0.4772 ± 0.0056 | 0.3358 ± 0.0151 | 65588 / 0 / 65588 / 8213 | 25,27,30,21,14 | NO |

### GoogleLocal: paired val_excl_sel MRR difference vs A_scratch (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - A_scratch | 5 (0,1,2,3,4) | -0.0173 ± 0.0153 | - | -0.0173 ± 0.0153 | -0.0006 ± 0.0294 |
| D_cpc_ft - A_scratch | 5 (0,1,2,3,4) | 0.0155 ± 0.0135 | - | 0.0155 ± 0.0135 | 0.0368 ± 0.0269 |

WARNING: C_jepa_frozen vs A_scratch: no seeds in common, no delta row (C_jepa_frozen: no run with split 'val_excl_sel'; A_scratch: seeds [0, 1, 2, 3, 4])

### GoogleLocal: paired val_excl_sel MRR difference vs D_cpc_ft (mean ± 95% t-CI over common seeds)

| setup - ref | n (seeds) | overall | repeated | new | low-history |
|---|---|---|---|---|---|
| B_jepa_ft - D_cpc_ft | 5 (0,1,2,3,4) | -0.0329 ± 0.0045 | - | -0.0329 ± 0.0045 | -0.0374 ± 0.0207 |


### GoogleLocal: EdgeBank

|  | val ∞ | val tw | test ∞ | test tw |
|---|---|---|---|---|
| `run_edgebank.py` (strict time) | 0.0196 | 0.0196 | 0.0196 | 0.0196 |



### GoogleLocal: pretraining collapse metrics, final epoch

| setup | seed | epochs run / pretrain.epochs | loss | ctx RankMe (init) | ctx RankMe | min ctx RankMe (epoch) | ctx mean std | ctx mean cos | tgt RankMe | valid-target frac per horizon | train min |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pretrain_cpc | 0 | 30/30 | 4.8845 | 93.2 | 126.4 | 96.2 (ep 1) | 0.449 | 0.224 | 126.4 | 1:1.000 2:0.870 4:0.609 8:0.376 | 136.1 |
| pretrain_cpc | 1 | 30/30 | 4.8623 | 93.0 | 125.5 | 97.0 (ep 1) | 0.481 | 0.211 | 125.4 | 1:1.000 2:0.870 4:0.609 8:0.376 | 133.7 |
| pretrain_cpc | 2 | 30/30 | 4.8456 | 94.9 | 125.4 | 93.7 (ep 1) | 0.457 | 0.217 | 125.4 | 1:1.000 2:0.870 4:0.609 8:0.376 | 130.1 |
| pretrain_cpc | 3 | 30/30 | 4.8497 | 93.8 | 127.2 | 97.3 (ep 1) | 0.451 | 0.223 | 127.2 | 1:1.000 2:0.870 4:0.609 8:0.376 | 138.4 |
| pretrain_cpc | 4 | 30/30 | 4.8785 | 98.5 | 127.1 | 95.7 (ep 1) | 0.443 | 0.237 | 127.1 | 1:1.000 2:0.870 4:0.609 8:0.376 | 131.0 |
| pretrain_jepa | 0 | 30/30 | 0.3457 | 93.2 | 110.0 | 33.9 (ep 1) | 0.574 | 0.185 | 109.9 | 1:1.000 2:0.870 4:0.609 8:0.376 | 131.7 |
| pretrain_jepa | 1 | 30/30 | 0.3215 | 93.0 | 114.8 | 39.5 (ep 1) | 0.538 | 0.173 | 114.8 | 1:1.000 2:0.870 4:0.609 8:0.376 | 128.2 |
| pretrain_jepa | 2 | 30/30 | 0.3273 | 94.9 | 108.7 | 29.3 (ep 1) | 0.592 | 0.174 | 108.6 | 1:1.000 2:0.870 4:0.609 8:0.376 | 128.2 |
| pretrain_jepa | 3 | 30/30 | 0.3233 | 93.8 | 111.0 | 31.8 (ep 1) | 0.572 | 0.176 | 111.0 | 1:1.000 2:0.870 4:0.609 8:0.376 | 123.3 |
| pretrain_jepa | 4 | 30/30 | 0.3172 | 98.5 | 109.0 | 29.7 (ep 1) | 0.572 | 0.218 | 109.0 | 1:1.000 2:0.870 4:0.609 8:0.376 | 136.7 |


## Runs (latest attempt per run dir; wall min = the result's resume chain)

| run dir | state | attempts | result chain | resumes | killed attempts | wall min | wall min (all attempts) | GPU | code commit | launcher commit | env key | GPU util % | GPU mem MiB | RSS MiB | runs in container |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| runs/tgbl-wiki-v2/A_long/seed0 | succeeded | 1 | 1 | 0 | 0 | 10.52 | 10.52 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 05880a28ec | f927e34f053465c1 | 90.7 | 6692.0 | 3299.8 | 1 |
| runs/tgbl-wiki-v2/A_long/seed1 | succeeded | 1 | 1 | 0 | 0 | 10.81 | 10.81 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 05880a28ec | f927e34f053465c1 | 87.2 | 6696.0 | 3315.7 | 1 |
| runs/tgbl-wiki-v2/A_long/seed2 | succeeded | 1 | 1 | 0 | 0 | 10.48 | 10.48 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 05880a28ec | f927e34f053465c1 | 93.2 | 6696.0 | 3290.2 | 1 |
| runs/tgbl-wiki-v2/A_long/seed3 | succeeded | 2 | 1→2 | 1 | 1 | 10.91 | 10.91 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 05880a28ec | f927e34f053465c1 | 92.5 | 6808.0 | 3316.6 | 1 |
| runs/tgbl-wiki-v2/A_long/seed4 | succeeded | 1 | 1 | 0 | 0 | 10.51 | 10.51 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 05880a28ec | f927e34f053465c1 | 88.9 | 6697.0 | 3299.7 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed0 | succeeded | 2 | 2 | 0 | 0 | 5.02 | 16.69 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 95.8 | 6688.0 | 3284.6 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed1 | succeeded | 1 | 1 | 0 | 0 | 4.48 | 4.48 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.9 | 6687.0 | 3295.1 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed2 | succeeded | 1 | 1 | 0 | 0 | 4.02 | 4.02 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 90.1 | 6689.0 | 3324.2 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed3 | succeeded | 1 | 1 | 0 | 0 | 5.45 | 5.45 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 91.0 | 6686.0 | 3276.5 | 1 |
| runs/tgbl-wiki-v2/A_scratch/seed4 | succeeded | 1 | 1 | 0 | 0 | 6.22 | 6.22 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 90.1 | 6695.0 | 3288.3 | 1 |
| runs/tgbl-wiki-v2/A_scratch_frac10/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.19 | 3.19 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 81.8 | 6683.0 | 3293.3 | 1 |
| runs/tgbl-wiki-v2/A_scratch_frac10/seed1 | succeeded | 1 | 1 | 0 | 0 | 2.54 | 2.54 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 99.8 | 6681.0 | 3303.6 | 1 |
| runs/tgbl-wiki-v2/A_scratch_frac10/seed2 | succeeded | 1 | 1 | 0 | 0 | 2.75 | 2.75 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 87.3 | 6680.0 | 3296.8 | 1 |
| runs/tgbl-wiki-v2/A_scratch_frac10/seed3 | succeeded | 1 | 1 | 0 | 0 | 3.01 | 3.01 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 81.8 | 6681.0 | 3297.8 | 1 |
| runs/tgbl-wiki-v2/A_scratch_frac10/seed4 | succeeded | 1 | 1 | 0 | 0 | 2.92 | 2.92 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 89.1 | 6683.0 | 3293.8 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed0 | succeeded | 2 | 2 | 0 | 0 | 3.18 | 10.02 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 97.3 | 6685.0 | 3328.0 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.34 | 3.34 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 88.5 | 6684.0 | 3292.5 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed2 | succeeded | 1 | 1 | 0 | 0 | 3.48 | 3.48 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 89.2 | 6686.0 | 3291.3 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 3.16 | 3.16 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.7 | 6684.0 | 3288.9 | 1 |
| runs/tgbl-wiki-v2/A_scratch_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 3.29 | 3.29 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 86.9 | 6685.0 | 3331.5 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed0 | succeeded | 2 | 1→2 | 1 | 1 | 5.87 | 5.87 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 99.6 | 6690.0 | 3200.4 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed1 | succeeded | 1 | 1 | 0 | 0 | 8.03 | 8.03 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 91.1 | 6694.0 | 3277.4 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed2 | succeeded | 1 | 1 | 0 | 0 | 5.32 | 5.32 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.3 | 6686.0 | 3294.2 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed3 | succeeded | 1 | 1 | 0 | 0 | 6.09 | 6.09 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 94.1 | 6693.0 | 3295.4 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft/seed4 | succeeded | 1 | 1 | 0 | 0 | 9.13 | 9.13 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 92.6 | 6700.0 | 3290.1 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_frac10/seed0 | succeeded | 1 | 1 | 0 | 0 | 6.02 | 6.02 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.9 | 6694.0 | 3298.0 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_frac10/seed1 | succeeded | 1 | 1 | 0 | 0 | 5.98 | 5.98 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 92.5 | 6696.0 | 3285.1 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_frac10/seed2 | succeeded | 1 | 1 | 0 | 0 | 5.97 | 5.97 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 93.6 | 6696.0 | 3298.9 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_frac10/seed3 | succeeded | 1 | 1 | 0 | 0 | 6.05 | 6.05 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 95.2 | 6698.0 | 3190.6 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_frac10/seed4 | succeeded | 1 | 1 | 0 | 0 | 6.03 | 6.03 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 98.3 | 6696.0 | 3304.6 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.48 | 3.48 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 87.0 | 6687.0 | 3311.3 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.33 | 3.33 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 88.6 | 6685.0 | 3334.6 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed2 | succeeded | 1 | 1 | 0 | 0 | 3.16 | 3.16 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.5 | 6684.0 | 3291.3 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 3.34 | 3.34 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 94.1 | 6684.0 | 3306.1 | 1 |
| runs/tgbl-wiki-v2/B_jepa_ft_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 3.25 | 3.25 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 88.7 | 6684.0 | 3294.6 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed0 | succeeded | 1 | 1 | 0 | 0 | 5.78 | 5.78 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 94.4 | 6273.0 | 3300.1 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.78 | 3.78 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.4 | 6258.0 | 3239.4 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed2 | succeeded | 1 | 1 | 0 | 0 | 6.16 | 6.16 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.1 | 6270.0 | 3257.2 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed3 | succeeded | 1 | 1 | 0 | 0 | 5.52 | 5.52 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 95.9 | 6266.0 | 3261.9 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen/seed4 | succeeded | 1 | 1 | 0 | 0 | 6.93 | 6.93 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 94.0 | 6274.0 | 3248.9 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.38 | 3.38 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 95.5 | 6259.0 | 3293.4 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.71 | 3.71 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 92.7 | 6261.0 | 3290.8 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed2 | succeeded | 1 | 1 | 0 | 0 | 4.38 | 4.38 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 83.9 | 6269.0 | 3274.2 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 3.76 | 3.76 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 83.4 | 6260.0 | 3264.9 | 1 |
| runs/tgbl-wiki-v2/C_jepa_frozen_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 4.14 | 4.14 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 89.2 | 6264.0 | 3273.5 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed0 | succeeded | 1 | 1 | 0 | 0 | 8.65 | 8.65 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 91.2 | 6696.0 | 3289.3 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed1 | succeeded | 1 | 1 | 0 | 0 | 6.91 | 6.91 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 94.1 | 6690.0 | 3304.5 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed2 | succeeded | 1 | 1 | 0 | 0 | 6.64 | 6.64 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 94.0 | 6690.0 | 3279.0 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed3 | succeeded | 1 | 1 | 0 | 0 | 7.75 | 7.75 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 87.8 | 6694.0 | 3300.0 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft/seed4 | succeeded | 1 | 1 | 0 | 0 | 5.2 | 5.2 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 95.9 | 6690.0 | 3280.5 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_frac10/seed0 | succeeded | 1 | 1 | 0 | 0 | 6.01 | 6.01 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 98.6 | 6695.0 | 3316.9 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_frac10/seed1 | succeeded | 1 | 1 | 0 | 0 | 6.21 | 6.21 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 90.6 | 6694.0 | 3280.5 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_frac10/seed2 | succeeded | 1 | 1 | 0 | 0 | 5.99 | 5.99 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 95.4 | 6700.0 | 3293.8 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_frac10/seed3 | succeeded | 1 | 1 | 0 | 0 | 6.0 | 6.0 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 90.8 | 6692.0 | 3282.6 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_frac10/seed4 | succeeded | 1 | 1 | 0 | 0 | 2.56 | 2.56 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 99.9 | 6680.0 | 3279.8 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.49 | 3.49 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 90.5 | 6687.0 | 3338.4 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.29 | 3.29 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 87.2 | 6684.0 | 3293.1 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed2 | succeeded | 1 | 1 | 0 | 0 | 3.15 | 3.15 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 96.7 | 6684.0 | 3290.9 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 3.25 | 3.25 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 88.7 | 6684.0 | 3295.0 | 1 |
| runs/tgbl-wiki-v2/D_cpc_ft_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 3.31 | 3.31 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 88.7 | 6684.0 | 3290.8 | 1 |
| runs/tgbl-wiki-v2/edgebank_tgb_reference_bs1/seed0 | succeeded | 1 | 1 | 0 | 0 | 0.6 | 0.6 | cpu | c669e8a4b8 | 80a58d82e4 | c0118fac3ec99b71 | - | - | 2325.1 | 1 |
| runs/tgbl-wiki-v2/edgebank_tgb_reference_bs200/seed0 | succeeded | 1 | 1 | 0 | 0 | 0.49 | 0.49 | cpu | c669e8a4b8 | 80a58d82e4 | c0118fac3ec99b71 | - | - | 2324.7 | 2 |
| runs/tgbl-wiki-v2/edgebank_unlimited/seed0 | succeeded | 1 | 1 | 0 | 0 | 0.21 | 0.21 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | - | - | 2645.8 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.97 | 3.97 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 81.0 | 2548.0 | 1660.4 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.96 | 3.96 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 79.1 | 2548.0 | 1673.2 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed2 | succeeded | 1 | 1 | 0 | 0 | 4.16 | 4.16 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 79.7 | 2549.0 | 1695.1 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed3 | succeeded | 1 | 1 | 0 | 0 | 4.02 | 4.02 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 80.3 | 2549.0 | 1672.1 | 1 |
| runs/tgbl-wiki-v2/pretrain_cpc/seed4 | succeeded | 1 | 1 | 0 | 0 | 4.0 | 4.0 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 77.9 | 2549.0 | 1701.2 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.99 | 3.99 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 77.4 | 2548.0 | 1653.9 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.85 | 3.85 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 81.1 | 2548.0 | 1651.6 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed2 | succeeded | 1 | 1 | 0 | 0 | 3.88 | 3.88 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 81.0 | 2548.0 | 1650.7 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed3 | succeeded | 1 | 1 | 0 | 0 | 3.86 | 3.86 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 77.2 | 2548.0 | 1651.7 | 1 |
| runs/tgbl-wiki-v2/pretrain_jepa/seed4 | succeeded | 1 | 1 | 0 | 0 | 3.84 | 3.84 | NVIDIA H100 80GB HBM3 | c669e8a4b8 | 80a58d82e4 | f927e34f053465c1 | 79.6 | 2548.0 | 1645.8 | 1 |
| runs/tgbl-uci/A_long/seed0 | succeeded | 1 | 1 | 0 | 0 | 16.07 | 16.07 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.4 | 6307.0 | 2056.9 | 1 |
| runs/tgbl-uci/A_long/seed1 | succeeded | 2 | 1→2 | 1 | 1 | 16.46 | 16.46 | NVIDIA A40 | c669e8a4b8 | 05880a28ec | b9f5aca677092e13 | 96.0 | 6309.0 | 2094.7 | 1 |
| runs/tgbl-uci/A_long/seed2 | succeeded | 1 | 1 | 0 | 0 | 15.95 | 15.95 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.8 | 6307.0 | 2092.5 | 1 |
| runs/tgbl-uci/A_long/seed3 | succeeded | 1 | 1 | 0 | 0 | 16.05 | 16.05 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 93.6 | 6307.0 | 2023.3 | 1 |
| runs/tgbl-uci/A_long/seed4 | succeeded | 1 | 1 | 0 | 0 | 15.81 | 15.81 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.6 | 6305.0 | 2004.1 | 1 |
| runs/tgbl-uci/A_scratch/seed0 | succeeded | 1 | 1 | 0 | 0 | 6.68 | 6.68 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 90.2 | 6307.0 | 2059.1 | 1 |
| runs/tgbl-uci/A_scratch/seed1 | succeeded | 1 | 1 | 0 | 0 | 8.32 | 8.32 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.0 | 6309.0 | 2060.5 | 1 |
| runs/tgbl-uci/A_scratch/seed2 | succeeded | 1 | 1 | 0 | 0 | 6.84 | 6.84 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 99.0 | 6307.0 | 2075.2 | 1 |
| runs/tgbl-uci/A_scratch/seed3 | succeeded | 1 | 1 | 0 | 0 | 7.65 | 7.65 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 87.7 | 6307.0 | 2092.8 | 1 |
| runs/tgbl-uci/A_scratch/seed4 | succeeded | 1 | 1 | 0 | 0 | 5.15 | 5.15 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 88.6 | 6305.0 | 2087.5 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed0 | succeeded | 1 | 1 | 0 | 0 | 6.71 | 6.71 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 94.1 | 6303.0 | 2091.3 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 7.38 | 7.38 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 95.7 | 6307.0 | 2105.5 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed2 | succeeded | 1 | 1 | 0 | 0 | 6.8 | 6.8 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 96.4 | 6305.0 | 2089.8 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 6.45 | 6.45 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 91.7 | 6303.0 | 1943.4 | 1 |
| runs/tgbl-uci/A_scratch_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 6.38 | 6.38 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 99.1 | 6303.0 | 2074.1 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed0 | succeeded | 1 | 1 | 0 | 0 | 8.17 | 8.17 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 99.1 | 6305.0 | 2069.3 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed1 | succeeded | 1 | 1 | 0 | 0 | 9.17 | 9.17 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.4 | 6309.0 | 2069.7 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed2 | succeeded | 1 | 1 | 0 | 0 | 5.95 | 5.95 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.0 | 6303.0 | 2085.4 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed3 | succeeded | 2 | 1→2 | 1 | 1 | 8.22 | 8.22 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 99.9 | 6307.0 | 2060.1 | 1 |
| runs/tgbl-uci/B_jepa_ft/seed4 | succeeded | 1 | 1 | 0 | 0 | 7.19 | 7.19 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 95.6 | 6309.0 | 2093.2 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed0 | succeeded | 1 | 1 | 0 | 0 | 6.34 | 6.34 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 94.1 | 6303.0 | 2069.4 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 6.44 | 6.44 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.5 | 6303.0 | 2081.9 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed2 | succeeded | 1 | 1 | 0 | 0 | 6.1 | 6.1 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 99.1 | 6303.0 | 2086.2 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 7.03 | 7.03 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 93.1 | 6303.0 | 2078.8 | 1 |
| runs/tgbl-uci/B_jepa_ft_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 6.65 | 6.65 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 90.8 | 6303.0 | 2089.8 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed0 | succeeded | 1 | 1 | 0 | 0 | 14.99 | 14.99 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.6 | 5929.0 | 2053.4 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed1 | succeeded | 1 | 1 | 0 | 0 | 10.96 | 10.96 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 93.3 | 5905.0 | 2050.7 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed2 | succeeded | 2 | 1→2 | 1 | 1 | 14.76 | 14.76 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 95.3 | 5921.0 | 2054.8 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed3 | succeeded | 1 | 1 | 0 | 0 | 15.09 | 15.09 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.6 | 5923.0 | 2052.7 | 1 |
| runs/tgbl-uci/C_jepa_frozen/seed4 | succeeded | 1 | 1 | 0 | 0 | 15.03 | 15.03 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 99.1 | 5917.0 | 2049.8 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed0 | succeeded | 1 | 1 | 0 | 0 | 8.26 | 8.26 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.3 | 5909.0 | 2060.4 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 8.23 | 8.23 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.9 | 5907.0 | 2055.3 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed2 | succeeded | 1 | 1 | 0 | 0 | 9.81 | 9.81 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.1 | 5907.0 | 2060.8 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 15.32 | 15.32 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.2 | 5925.0 | 2054.1 | 1 |
| runs/tgbl-uci/C_jepa_frozen_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 6.74 | 6.74 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 96.1 | 5905.0 | 2068.4 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed0 | succeeded | 1 | 1 | 0 | 0 | 7.49 | 7.49 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 91.2 | 6307.0 | 2063.9 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed1 | succeeded | 1 | 1 | 0 | 0 | 7.72 | 7.72 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 99.3 | 6309.0 | 2064.4 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed2 | succeeded | 1 | 1 | 0 | 0 | 4.77 | 4.77 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 93.1 | 6303.0 | 2095.7 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed3 | succeeded | 1 | 1 | 0 | 0 | 7.2 | 7.2 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.5 | 6307.0 | 2071.5 | 1 |
| runs/tgbl-uci/D_cpc_ft/seed4 | succeeded | 1 | 1 | 0 | 0 | 7.39 | 7.39 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 91.2 | 6307.0 | 2071.7 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed0 | succeeded | 1 | 1 | 0 | 0 | 6.24 | 6.24 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 95.9 | 6303.0 | 2071.1 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed1 | succeeded | 1 | 1 | 0 | 0 | 6.49 | 6.49 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 95.1 | 6303.0 | 2075.4 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed2 | succeeded | 2 | 1→2 | 1 | 1 | 7.31 | 7.31 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 98.2 | 6313.0 | 2100.4 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed3 | succeeded | 1 | 1 | 0 | 0 | 6.48 | 6.48 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 94.9 | 6303.0 | 2077.0 | 1 |
| runs/tgbl-uci/D_cpc_ft_pairfeats/seed4 | succeeded | 1 | 1 | 0 | 0 | 6.42 | 6.42 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 97.5 | 6303.0 | 2099.6 | 1 |
| runs/tgbl-uci/edgebank_tgb_reference_bs1/seed0 | succeeded | 1 | 1 | 0 | 0 | 0.23 | 0.23 | cpu | c669e8a4b8 | 80a58d82e4 | c0118fac3ec99b71 | - | - | 1144.3 | 2 |
| runs/tgbl-uci/edgebank_tgb_reference_bs200/seed0 | succeeded | 1 | 1 | 0 | 0 | 0.23 | 0.23 | cpu | c669e8a4b8 | 80a58d82e4 | c0118fac3ec99b71 | - | - | 1144.4 | 2 |
| runs/tgbl-uci/edgebank_unlimited/seed0 | succeeded | 1 | 1 | 0 | 0 | 0.12 | 0.12 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | - | - | 1441.1 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.44 | 3.44 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 82.5 | 1773.0 | 1491.0 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.47 | 3.47 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 74.4 | 1773.0 | 1488.3 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed2 | succeeded | 1 | 1 | 0 | 0 | 3.45 | 3.45 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 80.2 | 1773.0 | 1490.7 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed3 | succeeded | 2 | 2 | 0 | 1 | 3.66 | 3.8 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 78.9 | 1773.0 | 1491.7 | 1 |
| runs/tgbl-uci/pretrain_cpc/seed4 | succeeded | 1 | 1 | 0 | 0 | 3.59 | 3.59 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 85.1 | 1773.0 | 1494.8 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed0 | succeeded | 1 | 1 | 0 | 0 | 3.66 | 3.66 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 81.7 | 1773.0 | 1514.8 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed1 | succeeded | 1 | 1 | 0 | 0 | 3.42 | 3.42 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 80.1 | 1773.0 | 1480.0 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed2 | succeeded | 1 | 1 | 0 | 0 | 3.44 | 3.44 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 79.9 | 1773.0 | 1499.8 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed3 | succeeded | 1 | 1 | 0 | 0 | 3.46 | 3.46 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 87.2 | 1773.0 | 1498.9 | 1 |
| runs/tgbl-uci/pretrain_jepa/seed4 | succeeded | 1 | 1 | 0 | 0 | 3.25 | 3.25 | NVIDIA A40 | c669e8a4b8 | 80a58d82e4 | b9f5aca677092e13 | 84.3 | 1773.0 | 1477.9 | 1 |
| runs/GoogleLocal/A_scratch/seed0 | succeeded | 2 | 1→2 | 1 | 1 | 110.67 | 110.67 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 93.5 | 6995.0 | 3186.6 | 1 |
| runs/GoogleLocal/A_scratch/seed1 | succeeded | 1 | 1 | 0 | 0 | 92.14 | 92.14 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 91.0 | 6327.0 | 1942.8 | 1 |
| runs/GoogleLocal/A_scratch/seed2 | succeeded | 1 | 1 | 0 | 0 | 142.27 | 142.27 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 89.0 | 6995.0 | 1972.2 | 1 |
| runs/GoogleLocal/A_scratch/seed3 | succeeded | 1 | 1 | 0 | 0 | 144.2 | 144.2 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 87.7 | 6999.0 | 1942.1 | 1 |
| runs/GoogleLocal/A_scratch/seed4 | succeeded | 1 | 1 | 0 | 0 | 121.33 | 121.33 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 87.3 | 6327.0 | 1933.0 | 1 |
| runs/GoogleLocal/B_jepa_ft/seed0 | succeeded | 1 | 1 | 0 | 0 | 115.03 | 115.03 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 89.9 | 6553.0 | 1935.9 | 1 |
| runs/GoogleLocal/B_jepa_ft/seed1 | succeeded | 2 | 1→2 | 1 | 1 | 125.86 | 125.86 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 89.6 | 6997.0 | 3200.7 | 1 |
| runs/GoogleLocal/B_jepa_ft/seed2 | succeeded | 1 | 1 | 0 | 0 | 100.95 | 100.95 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 90.4 | 7329.0 | 1940.4 | 1 |
| runs/GoogleLocal/B_jepa_ft/seed3 | succeeded | 1 | 1 | 0 | 0 | 83.01 | 83.01 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 92.2 | 6995.0 | 1950.9 | 1 |
| runs/GoogleLocal/B_jepa_ft/seed4 | succeeded | 1 | 1 | 0 | 0 | 109.35 | 109.35 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 87.7 | 6995.0 | 1940.2 | 1 |
| runs/GoogleLocal/D_cpc_ft/seed0 | succeeded | 1 | 1 | 0 | 0 | 73.71 | 73.71 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 86.4 | 7329.0 | 1943.9 | 1 |
| runs/GoogleLocal/D_cpc_ft/seed1 | succeeded | 1 | 1 | 0 | 0 | 79.2 | 79.2 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 86.7 | 6553.0 | 1933.5 | 1 |
| runs/GoogleLocal/D_cpc_ft/seed2 | succeeded | 1 | 1 | 0 | 0 | 86.22 | 86.22 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 88.7 | 6995.0 | 1927.7 | 1 |
| runs/GoogleLocal/D_cpc_ft/seed3 | succeeded | 1 | 1 | 0 | 0 | 62.03 | 62.03 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 87.0 | 6553.0 | 1930.9 | 1 |
| runs/GoogleLocal/D_cpc_ft/seed4 | succeeded | 1 | 1 | 0 | 0 | 40.15 | 40.15 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 90.6 | 6103.0 | 1937.2 | 1 |
| runs/GoogleLocal/edgebank_unlimited/seed0 | succeeded | 1 | 1 | 0 | 0 | 0.1 | 0.1 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | - | - | 1095.0 | 1 |
| runs/GoogleLocal/pretrain_cpc/seed0 | succeeded | 2 | 1→2 | 1 | 1 | 140.15 | 140.15 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 78.4 | 3997.0 | 3217.3 | 1 |
| runs/GoogleLocal/pretrain_cpc/seed1 | succeeded | 2 | 1→2 | 1 | 1 | 135.42 | 135.42 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 79.7 | 3997.0 | 3204.7 | 1 |
| runs/GoogleLocal/pretrain_cpc/seed2 | succeeded | 2 | 1→2 | 1 | 1 | 131.64 | 131.64 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 82.9 | 3997.0 | 3205.6 | 1 |
| runs/GoogleLocal/pretrain_cpc/seed3 | succeeded | 1 | 1 | 0 | 0 | 138.68 | 138.68 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 78.1 | 3997.0 | 1950.8 | 1 |
| runs/GoogleLocal/pretrain_cpc/seed4 | succeeded | 1 | 1 | 0 | 0 | 131.23 | 131.23 | NVIDIA L40S | c669e8a4b8 | 05880a28ec | 249b55fc4ed4c219 | 82.5 | 3997.0 | 1950.8 | 1 |
| runs/GoogleLocal/pretrain_jepa/seed0 | succeeded | 2 | 1→2 | 1 | 1 | 132.8 | 132.8 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 81.5 | 3997.0 | 3213.5 | 1 |
| runs/GoogleLocal/pretrain_jepa/seed1 | succeeded | 2 | 1→2 | 1 | 1 | 132.16 | 132.16 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 83.5 | 3997.0 | 3212.5 | 1 |
| runs/GoogleLocal/pretrain_jepa/seed2 | succeeded | 2 | 1→2 | 1 | 1 | 132.03 | 132.03 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 83.6 | 3997.0 | 3205.5 | 1 |
| runs/GoogleLocal/pretrain_jepa/seed3 | succeeded | 1 | 1 | 0 | 0 | 123.5 | 123.5 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 88.1 | 3997.0 | 1962.2 | 1 |
| runs/GoogleLocal/pretrain_jepa/seed4 | succeeded | 1 | 1 | 0 | 0 | 136.83 | 136.83 | NVIDIA L40S | c669e8a4b8 | 80a58d82e4 | 249b55fc4ed4c219 | 77.9 | 3997.0 | 1936.5 | 1 |

## Resources per setup (succeeded runs; for CHECK-IN 2)

| dataset | setup | succeeded runs | median wall min | wall min range | max GPU mem MiB | max RSS MiB | resumes | killed attempts |
|---|---|---|---|---|---|---|---|---|
| GoogleLocal | A_scratch | 5 | 121.3 | 92.1–144.2 | 6999.0 | 3186.6 | 1 | 1 |
| GoogleLocal | B_jepa_ft | 5 | 109.3 | 83.0–125.9 | 7329.0 | 3200.7 | 1 | 1 |
| GoogleLocal | D_cpc_ft | 5 | 73.7 | 40.1–86.2 | 7329.0 | 1943.9 | 0 | 0 |
| GoogleLocal | edgebank_unlimited | 1 | 0.1 | 0.1–0.1 | - | 1095.0 | 0 | 0 |
| GoogleLocal | pretrain_cpc | 5 | 135.4 | 131.2–140.2 | 3997.0 | 3217.3 | 3 | 3 |
| GoogleLocal | pretrain_jepa | 5 | 132.2 | 123.5–136.8 | 3997.0 | 3213.5 | 3 | 3 |
| tgbl-uci | A_long | 5 | 16.1 | 15.8–16.5 | 6309.0 | 2094.7 | 1 | 1 |
| tgbl-uci | A_scratch | 5 | 6.8 | 5.2–8.3 | 6309.0 | 2092.8 | 0 | 0 |
| tgbl-uci | A_scratch_pairfeats | 5 | 6.7 | 6.4–7.4 | 6307.0 | 2105.5 | 0 | 0 |
| tgbl-uci | B_jepa_ft | 5 | 8.2 | 6.0–9.2 | 6309.0 | 2093.2 | 1 | 1 |
| tgbl-uci | B_jepa_ft_pairfeats | 5 | 6.4 | 6.1–7.0 | 6303.0 | 2089.8 | 0 | 0 |
| tgbl-uci | C_jepa_frozen | 5 | 15.0 | 11.0–15.1 | 5929.0 | 2054.8 | 1 | 1 |
| tgbl-uci | C_jepa_frozen_pairfeats | 5 | 8.3 | 6.7–15.3 | 5925.0 | 2068.4 | 0 | 0 |
| tgbl-uci | D_cpc_ft | 5 | 7.4 | 4.8–7.7 | 6309.0 | 2095.7 | 0 | 0 |
| tgbl-uci | D_cpc_ft_pairfeats | 5 | 6.5 | 6.2–7.3 | 6313.0 | 2100.4 | 1 | 1 |
| tgbl-uci | edgebank_tgb_reference_bs1 | 1 | 0.2 | 0.2–0.2 | - | 1144.3 | 0 | 0 |
| tgbl-uci | edgebank_tgb_reference_bs200 | 1 | 0.2 | 0.2–0.2 | - | 1144.4 | 0 | 0 |
| tgbl-uci | edgebank_unlimited | 1 | 0.1 | 0.1–0.1 | - | 1441.1 | 0 | 0 |
| tgbl-uci | pretrain_cpc | 5 | 3.5 | 3.4–3.7 | 1773.0 | 1494.8 | 0 | 1 |
| tgbl-uci | pretrain_jepa | 5 | 3.4 | 3.2–3.7 | 1773.0 | 1514.8 | 0 | 0 |
| tgbl-wiki-v2 | A_long | 5 | 10.5 | 10.5–10.9 | 6808.0 | 3316.6 | 1 | 1 |
| tgbl-wiki-v2 | A_scratch | 5 | 5.0 | 4.0–6.2 | 6695.0 | 3324.2 | 0 | 0 |
| tgbl-wiki-v2 | A_scratch_frac10 | 5 | 2.9 | 2.5–3.2 | 6683.0 | 3303.6 | 0 | 0 |
| tgbl-wiki-v2 | A_scratch_pairfeats | 5 | 3.3 | 3.2–3.5 | 6686.0 | 3331.5 | 0 | 0 |
| tgbl-wiki-v2 | B_jepa_ft | 5 | 6.1 | 5.3–9.1 | 6700.0 | 3295.4 | 1 | 1 |
| tgbl-wiki-v2 | B_jepa_ft_frac10 | 5 | 6.0 | 6.0–6.0 | 6698.0 | 3304.6 | 0 | 0 |
| tgbl-wiki-v2 | B_jepa_ft_pairfeats | 5 | 3.3 | 3.2–3.5 | 6687.0 | 3334.6 | 0 | 0 |
| tgbl-wiki-v2 | C_jepa_frozen | 5 | 5.8 | 3.8–6.9 | 6274.0 | 3300.1 | 0 | 0 |
| tgbl-wiki-v2 | C_jepa_frozen_pairfeats | 5 | 3.8 | 3.4–4.4 | 6269.0 | 3293.4 | 0 | 0 |
| tgbl-wiki-v2 | D_cpc_ft | 5 | 6.9 | 5.2–8.7 | 6696.0 | 3304.5 | 0 | 0 |
| tgbl-wiki-v2 | D_cpc_ft_frac10 | 5 | 6.0 | 2.6–6.2 | 6700.0 | 3316.9 | 0 | 0 |
| tgbl-wiki-v2 | D_cpc_ft_pairfeats | 5 | 3.3 | 3.1–3.5 | 6687.0 | 3338.4 | 0 | 0 |
| tgbl-wiki-v2 | edgebank_tgb_reference_bs1 | 1 | 0.6 | 0.6–0.6 | - | 2325.1 | 0 | 0 |
| tgbl-wiki-v2 | edgebank_tgb_reference_bs200 | 1 | 0.5 | 0.5–0.5 | - | 2324.7 | 0 | 0 |
| tgbl-wiki-v2 | edgebank_unlimited | 1 | 0.2 | 0.2–0.2 | - | 2645.8 | 0 | 0 |
| tgbl-wiki-v2 | pretrain_cpc | 5 | 4.0 | 4.0–4.2 | 2549.0 | 1701.2 | 0 | 0 |
| tgbl-wiki-v2 | pretrain_jepa | 5 | 3.9 | 3.8–4.0 | 2548.0 | 1653.9 | 0 | 0 |

## Single-commit check

157 run dirs; code commits: `c669e8a4b895` (157 runs)
Expected code commit: `c669e8a4b895a93ae9ff4f26dc47507886a96aac`.
**Single-commit check: passed.**

## Failed / lost / killed attempts

- runs/tgbl-wiki-v2/A_long/seed3 attempt 1: killed (exit -15, launch slurm-54517702-3-r0, 2026-12-03 06:51:51 UTC) resumed by attempt 2 
- runs/tgbl-wiki-v2/B_jepa_ft/seed0 attempt 1: killed (exit -15, launch slurm-54509810-0-r0, 2026-12-03 05:40:10 UTC) resumed by attempt 2 
- runs/tgbl-uci/A_long/seed1 attempt 1: killed (exit -15, launch slurm-54515900-1-r0, 2026-12-03 06:32:44 UTC) resumed by attempt 2 
- runs/tgbl-uci/B_jepa_ft/seed3 attempt 1: killed (exit -15, launch slurm-54509839-1-r0, 2026-12-03 06:03:21 UTC) resumed by attempt 2 
- runs/tgbl-uci/C_jepa_frozen/seed2 attempt 1: killed (exit -15, launch slurm-54509839-9-r0, 2026-12-03 05:58:40 UTC) resumed by attempt 2 
- runs/tgbl-uci/D_cpc_ft_pairfeats/seed2 attempt 1: killed (exit -15, launch slurm-54509839-11-r0, 2026-12-03 06:02:11 UTC) resumed by attempt 2 
- runs/tgbl-uci/pretrain_cpc/seed3 attempt 1: killed (exit -15, launch slurm-54509839-0-r0, 2026-12-03 05:31:34 UTC) 
- runs/GoogleLocal/A_scratch/seed0 attempt 1: killed (exit -15, launch slurm-54509809-9-r0, 2026-12-03 06:54:41 UTC) resumed by attempt 2 
- runs/GoogleLocal/B_jepa_ft/seed1 attempt 1: killed (exit -15, launch slurm-54509809-10-r0, 2026-12-03 06:54:33 UTC) resumed by attempt 2 
- runs/GoogleLocal/pretrain_cpc/seed0 attempt 1: killed (exit -15, launch slurm-54506453-1-r0, 2026-12-03 04:36:07 UTC) resumed by attempt 2 
- runs/GoogleLocal/pretrain_cpc/seed1 attempt 1: killed (exit -15, launch slurm-54506453-3-r0, 2026-12-03 04:38:33 UTC) resumed by attempt 2 
- runs/GoogleLocal/pretrain_cpc/seed2 attempt 1: killed (exit -15, launch slurm-54506453-5-r0, 2026-12-03 04:47:13 UTC) resumed by attempt 2 
- runs/GoogleLocal/pretrain_jepa/seed0 attempt 1: killed (exit -15, launch slurm-54505113-0-r0, 2026-12-03 04:25:13 UTC) resumed by attempt 2 
- runs/GoogleLocal/pretrain_jepa/seed1 attempt 1: killed (exit -15, launch slurm-54506453-2-r0, 2026-12-03 04:36:07 UTC) resumed by attempt 2 
- runs/GoogleLocal/pretrain_jepa/seed2 attempt 1: killed (exit -15, launch slurm-54506453-4-r0, 2026-12-03 04:44:40 UTC) resumed by attempt 2 
