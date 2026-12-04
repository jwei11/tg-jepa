import json,os,glob,datetime,collections
UTC=datetime.timezone.utc
L='/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/round1/logs'
KILL=datetime.datetime(2026,11,12,6,26,0,tzinfo=UTC).timestamp()
rows=[]
for f in sorted(glob.glob(L+'/**/attempt*.json',recursive=True)):
    d=json.load(open(f)); logf=f.replace('.json','.log')
    d['_mt']=os.path.getmtime(logf) if os.path.exists(logf) else None
    rows.append(d)
def group(d):
    r=d['run_dir']
    if r.startswith('runs_bench'): return '1 bench'
    if r.startswith('runs_smoke'): return '2 smoke'
    if '/edgebank' in r: return '3 gates EdgeBank'
    if 'tgbl-wiki-v2' in r: return '4 wiki main'
    if 'tgbl-uci' in r: return '5 uci first (invalid)' if d['code_commit'].startswith('9874b7c') else '6 uci rerun'
    if 'GoogleLocal' in r: return '7 GL finished' if d['state']=='succeeded' else '8 GL killed'
G=collections.defaultdict(list)
for d in rows: G[group(d)].append(d)
T=collections.Counter()
for g in sorted(G):
    A=G[g]
    gpuA=[d for d in A if d['kind']!='cpu']
    rec=sum(d['wall_minutes'] for d in gpuA if d.get('wall_minutes') is not None)
    lo=sum(((d['_mt'] or d['start_unix'])-d['start_unix'])/60 for d in gpuA if d.get('wall_minutes') is None)
    est=sum((KILL-d['start_unix'])/60 for d in gpuA if d.get('wall_minutes') is None)
    cpu=sum(d['wall_minutes'] for d in A if d['kind']=='cpu')
    runs=len(set(d['run_dir'] for d in A))
    print(f"{g:24s} runs={runs:3d} attempts={len(A):3d} gpu_att={len(gpuA):3d} rec={rec:8.2f} min ({rec/60:.3f} h)  unrecorded: lower={lo:7.2f} est(to 06:26:00)={est:7.2f} min  cpu={cpu:.2f} min  first start={min(d['start'] for d in A)} last end={max((d.get('end') or '') for d in A)}")
    T['rec']+=rec; T['lo']+=lo; T['est']+=est; T['cpu']+=cpu; T['att']+=len(A); T['gatt']+=len(gpuA)
print(T, 'rec h %.3f'%(T['rec']/60), 'rec+est h %.3f'%((T['rec']+T['est'])/60), 'rec+lo h %.3f'%((T['rec']+T['lo'])/60))
# per-run killed estimates
for d in rows:
    if d.get('wall_minutes') is None:
        print(d['run_dir'], d['state'], d['start'], 'est to 06:26:00 = %.2f min'%((KILL-d['start_unix'])/60), 'lower = %.2f'%(((d['_mt'] or d['start_unix'])-d['start_unix'])/60))
# GL cpc s4 (no attempt record): scheduler start event 05:39:51
s=datetime.datetime(2026,11,12,5,39,51,tzinfo=UTC).timestamp(); print('GL cpc s4 (no record) est %.2f min'%((KILL-s)/60))
# bench occupancy
k3=[d['wall_minutes'] for d in G['1 bench'] if d['per_gpu']==3]; k1=[d['wall_minutes'] for d in G['1 bench'] if d['per_gpu']==1]
print('bench k3 walls',k3,'max',max(k3),'k1',k1, 'occupancy min', max(k3)+sum(k1))
# per launch elapsed
for lid in sorted(set(d['launch_id'] for d in rows)):
    A=[d for d in rows if d['launch_id']==lid]
    st=min(d['start_unix'] for d in A); en=max((d.get('end_unix') or d['_mt'] or d['start_unix']) for d in A)
    print(lid, len(A), 'attempts', datetime.datetime.fromtimestamp(st,UTC).strftime('%m-%d %H:%M'), '->', datetime.datetime.fromtimestamp(en,UTC).strftime('%m-%d %H:%M'), '%.1f min elapsed'%((en-st)/60), 'sum wall %.1f'%sum(d.get('wall_minutes') or 0 for d in A))
# per setup wall stats for wiki/uci-valid/uci-invalid
import statistics
for g in ['4 wiki main','5 uci first (invalid)','6 uci rerun']:
    by=collections.defaultdict(list)
    for d in G[g]:
        if d.get('wall_minutes') is not None: by[d['run_dir'].split('/')[2]].append(d['wall_minutes'])
    print(g, {k:(len(v),round(sum(v),2),round(statistics.mean(v),1),min(v),max(v)) for k,v in sorted(by.items())})
