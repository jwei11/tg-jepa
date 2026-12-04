import json,glob,re,collections,statistics as st
L='/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/round1/logs/runs/tgbl-uci'
res=collections.defaultdict(dict)
pre=collections.defaultdict(dict)
for f in sorted(glob.glob(L+'/*/seed*/attempt*.json')):
    d=json.load(open(f))
    if 'edgebank' in f or d['state']!='succeeded': continue
    tag='invalid' if d['code_commit'].startswith('9874b7c') else 'valid'
    setup=f.split('/')[-3]; seed=int(f.split('/')[-2][4:])
    log=open(f.replace('.json','.log')).read()
    m=re.search(r'\[final test\] mrr=([\d.]+) .*?mrr_repeated=([\d.]+) .*?mrr_new=([\d.]+) .*?mrr_low_history=([\d.]+)',log)
    if m:
        res[(setup,tag)][seed]=tuple(float(x) for x in m.groups())
    else:
        mi=re.search(r'\[init\] ctx_rankme=([\d.]+) ctx_std=([\d.]+) ctx_mean_cos=([\d.]+)',log)
        last=re.findall(r'\[epoch (\d+)\] loss=([\d.]+) ctx_rankme=([\d.]+) ctx_std=([\d.]+) ctx_cos=([\d.]+) tgt_rankme=([\d.]+)',log)
        pre[(setup,tag)][seed]=(mi.groups() if mi else None, last[-1] if last else None, min(float(x[2]) for x in last) if last else None)
for (s,t),v in sorted(res.items()):
    if len(v)==5:
        means=[st.mean(v[k][i] for k in v) for i in range(4)]
        print(f'{s:26s} {t:8s} n={len(v)} test overall/rep/new/low = '+' / '.join(f'{x:.4f}' for x in means)+'   seeds overall: '+','.join(f'{v[k][0]:.4f}' for k in sorted(v)))
    else: print(s,t,'n=',len(v))
print()
for (s,t),v in sorted(pre.items()):
    for k in sorted(v):
        print(s,t,k,'init(rankme,std,cos)=',v[k][0],'last epoch=',v[k][1],'min rankme=',v[k][2])
