# Reads TGB negative-sample pickles WITHOUT unpickling (no code execution): walks opcodes with pickletools.genops,
# takes the three 8-byte int64 key scalars (src, dst, t) preceding each long blob (the value array, float64 per dtype string 'f8').
import sys, pickletools, numpy as np, collections
path = sys.argv[1]
short, rows = [], []
with open(path, 'rb') as f:
    for op, arg, pos in pickletools.genops(f):
        if isinstance(arg, (bytes, bytearray)):
            if len(arg) == 8:
                short.append(arg)
            else:
                k = [int(np.frombuffer(b, dtype='<i8')[0]) for b in short[-3:]]
                vf = np.frombuffer(bytes(arg), dtype="<f8"); vi = np.frombuffer(bytes(arg), dtype="<i8")
                ok_f = bool(np.all(np.isfinite(vf)) and np.all(vf == np.round(vf)) and vf.min() >= 0 and vf.max() < 1e7 and vf.max() >= 1)
                rows.append((k, vf.astype(np.int64) if ok_f else vi.copy()))
                short = []
lens = collections.Counter(len(v) for _, v in rows)
print('entries', len(rows), 'value lengths', dict(lens))
has_pos = sum(int(k[1] in set(v.astype(np.int64).tolist())) for k, v in rows)
dups = sum(int(len(np.unique(v)) < len(v)) for k, v in rows)
allv = np.concatenate([v for _, v in rows]).astype(np.int64)
print('rows containing the positive dst:', has_pos, '| rows with duplicate negatives:', dups, '| negative id range', allv.min(), allv.max(), '| n per row (min,max)', min(len(v) for _,v in rows), max(len(v) for _,v in rows))
print('first key', rows[0][0], 'first 5 negs', rows[0][1][:5])
