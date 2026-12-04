import json,glob,sys,os
rows=[]
for f in sorted(glob.glob('**/attempt*.json',recursive=True)):
    d=json.load(open(f))
    rows.append(dict(file=f,run_dir=d['run_dir'],att=d['attempt'],launch=d['launch_id'],plan=d['plan'],code=d['code_commit'][:7],commit=d['commit'][:7],gpu=d['gpu'],gpureq=d['gpu_request'],per_gpu=d['per_gpu'],co=d['co_running_at_start'],state=d['state'],start=d['start'],end=d.get('end'),wall=d.get('wall_minutes'),exit=d.get('exit_code'),kind=d['kind'],found_lost=d.get('found_lost'),start_unix=d['start_unix'],end_unix=d.get('end_unix'),lost_lease=d.get('lost_lease'),argv=' '.join(d['argv'])))
json.dump(rows,open(sys.argv[1],'w'),indent=1)
for r in rows:
    print(r['file'].replace('/attempt','|a'), r['launch'], r['plan'], r['code'], r['gpu'][:12] if r['gpu'] else r['gpu'], r['per_gpu'], r['co'], r['state'], r['start'], r['end'], r['wall'], r['exit'], r['found_lost'] or '', sep=' | ')
