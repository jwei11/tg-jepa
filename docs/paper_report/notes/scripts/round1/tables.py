import json,os,sys
import numpy as np
from scipy import stats
R='/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/round1/runs'
setups=['A_scratch','B_jepa_ft','C_jepa_frozen','D_cpc_ft','A_scratch_pairfeats','B_jepa_ft_pairfeats','C_jepa_frozen_pairfeats','D_cpc_ft_pairfeats']
keys=[('mrr','overall'),('mrr_repeated','repeated'),('mrr_new','new'),('mrr_low_history','low')]
def load(ds,s,split):
    out={}
    for k in range(5):
        p=f'{R}/{ds}/{s}/seed{k}/metrics.json'
        m=json.load(open(p)); out[k]=m
    return out
def ci(x):
    x=np.asarray(x); n=len(x); h=stats.t.ppf(0.975,n-1)*x.std(ddof=1)/np.sqrt(n); return x.mean(),h
for ds in ['tgbl-wiki-v2','tgbl-uci']:
  for split in ['test','val']:
    print(f'## {ds} {split}')
    print('| setup | overall | repeated | new | low-history | seed-0 overall | epochs_run | best_epoch |')
    data={}
    for s in setups:
        m=load(ds,s,split); data[s]=m
        cells=[]
        for k,_ in keys:
            mu,h=ci([m[i][split][k] for i in range(5)]); cells.append(f'{mu:.4f} ± {h:.4f}')
        print(f'| {s} | '+' | '.join(cells)+f' | {m[0][split]["mrr"]:.4f} | {",".join(str(m[i]["epochs_run"]) for i in range(5))} | {",".join(str(m[i]["best_epoch"]) for i in range(5))} |')
    for a,b in [('B_jepa_ft','A_scratch'),('D_cpc_ft','A_scratch'),('C_jepa_frozen','A_scratch'),('B_jepa_ft','D_cpc_ft'),('B_jepa_ft','C_jepa_frozen'),('B_jepa_ft_pairfeats','A_scratch_pairfeats'),('D_cpc_ft_pairfeats','A_scratch_pairfeats'),('C_jepa_frozen_pairfeats','A_scratch_pairfeats')]:
        cells=[]
        for k,_ in keys:
            d=[data[a][i][split][k]-data[b][i][split][k] for i in range(5)]
            mu,h=ci(d); p=stats.ttest_1samp(d,0).pvalue
            cells.append(f'{mu:+.4f} ± {h:.4f} (p={p:.3f})')
        print(f'| {a} − {b} | '+' | '.join(cells)+' |')
    print()
# edgebank
for ds in ['tgbl-wiki-v2','tgbl-uci']:
    for s in ['edgebank_unlimited','edgebank_tw']:
        m=json.load(open(f'{R}/{ds}/{s}/seed0/metrics.json'))
        print(ds,s,{sp:{k:round(m[sp][k],4) for k,_ in keys} for sp in ['val','test']})
