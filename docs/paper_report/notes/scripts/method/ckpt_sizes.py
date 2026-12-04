# Sum tensor-storage bytes in torch zip checkpoints (zipfile listing only; nothing is unpickled).
# Also walks data.pkl opcodes with pickletools (no execution) to list state-dict keys in order and storage dtypes.
import sys, zipfile, pickletools, io, collections
for path in sys.argv[1:]:
    z = zipfile.ZipFile(path)
    data = [i for i in z.infolist() if '/data/' in i.filename and not i.filename.endswith('/')]
    tot = sum(i.file_size for i in data)
    pk = [i for i in z.infolist() if i.filename.endswith('data.pkl')][0]
    raw = z.read(pk)
    strs = []
    dtypes = collections.Counter()
    for op, arg, pos in pickletools.genops(io.BytesIO(raw)):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE'):
            strs.append(arg)
    for s in strs:
        if s.endswith('Storage'):
            dtypes[s] += 1
    keys = [s for s in strs if '.' in s and not s.startswith('torch') and not s.startswith('collections')]
    print(f'{path}\n  storages {len(data)}, total bytes {tot}, = {tot/4:.0f} fp32 values; storage types {dict(dtypes)}')
    print('  first keys:', keys[:6], '... n dotted strings', len(keys))
