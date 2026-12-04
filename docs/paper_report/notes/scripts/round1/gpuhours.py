import json,os,glob,datetime,collections
L='/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/round1/logs'
rows=[]
for f in sorted(glob.glob(L+'/**/attempt*.json',recursive=True)):
    d=json.load(open(f))
    logf=f.replace('.json','.log')
    mt=os.path.getmtime(logf) if os.path.exists(logf) else None
    d['_log_mtime']=mt; d['_file']=f[len(L)+1:]
    rows.append(d)
def group(d):
    r=d['run_dir']
    if r.startswith('runs_bench'): return '1 bench'
    if r.startswith('runs_smoke'): return '2 smoke'
    if '/edgebank' in r: return '3 gates (EdgeBank)'
    if 'tgbl-wiki-v2' in r: return '4 wiki main sweep'
    if 'tgbl-uci' in r:
        return '5 uci first sweep (INVALID)' if d['code_commit'].startswith('9874b7c') else '6 uci rerun (valid)'
    if 'GoogleLocal' in r:
        return '7 GoogleLocal pretrain finished' if d['state']=='succeeded' else '8 GoogleLocal pretrain killed'
    return '?'
G=collections.OrderedDict()
detail=[]
for d in rows:
    g=group(d)
    wm=d.get('wall_minutes')
    est=None
    if wm is None:
        est=(d['_log_mtime']-d['start_unix'])/60 if d['_log_mtime'] else 0.0
    gpu = d['kind']!='cpu'
    G.setdefault(g,[]).append((d,wm,est,gpu))
tot=collections.Counter()
print('| group | attempts | GPU attempts | CPU attempts | states | launches | code commits | sum wall min (recorded, GPU attempts) | est. min for unrecorded GPU attempts (start -> last log write) | CPU wall min |')
for g in sorted(G):
    L_=G[g]
    st=collections.Counter(d['state'] for d,_,_,_ in L_)
    la=collections.Counter(d['launch_id'] for d,_,_,_ in L_)
    cc=collections.Counter(d['code_commit'][:7] for d,_,_,_ in L_)
    rec=sum(wm for d,wm,est,gpu in L_ if gpu and wm is not None)
    es=sum(est for d,wm,est,gpu in L_ if gpu and wm is None)
    cpu=sum(wm for d,wm,est,gpu in L_ if not gpu and wm is not None)
    ng=sum(1 for x in L_ if x[3]); nc=len(L_)-ng
    print(f'| {g} | {len(L_)} | {ng} | {nc} | {dict(st)} | {dict(la)} | {dict(cc)} | {rec:.2f} ({rec/60:.3f} h) | {es:.2f} ({es/60:.3f} h) | {cpu:.2f} |')
    tot['att']+=len(L_); tot['rec']+=rec; tot['est']+=es; tot['cpu']+=cpu
print(tot, tot['rec']/60, (tot['rec']+tot['est'])/60)
print()
for g in sorted(G):
    for d,wm,est,gpu in G[g]:
        if wm is None:
            print(g, d['_file'], d['state'], d['start'], 'log mtime UTC', datetime.datetime.utcfromtimestamp(d['_log_mtime']).strftime('%Y-%m-%d %H:%M:%S') if d['_log_mtime'] else 'NO LOG', f'est {est:.2f} min', d.get('found_lost'))
print()
# bench containers
for d in rows:
    if d['run_dir'].startswith('runs_bench') or d['run_dir'].startswith('runs_smoke') or 'edgebank' in d['run_dir']:
        print(d['run_dir'], d['kind'], d['per_gpu'], d['co_running_at_start'], d['container'], d.get('wall_minutes'), d.get('gpu_util_mean'), d.get('gpu_mem_used_max_mib'))
print(collections.Counter(d['kind'] for d in rows))
