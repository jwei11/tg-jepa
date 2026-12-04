import numpy as np
D = '/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/data'
a = np.loadtxt(f'{D}/tgbl_uci/tgbl-uci_edgelist.csv', delimiter=',', skiprows=1, dtype=np.int64)
u, i, ts, lab, idx = a.T
print('uci raw csv: rows', len(a), 'u range', u.min(), u.max(), 'n unique u', len(np.unique(u)), 'i range', i.min(), i.max(), 'n unique i', len(np.unique(i)),
      'n unique u|i', len(np.unique(np.concatenate([u, i]))), 'ts range', ts.min(), ts.max(), 'idx range', idx.min(), idx.max(), 'labels', np.unique(lab))
print('uci: u and i overlap ids:', len(np.intersect1d(u, i)))
print('uci ts sorted:', bool((np.diff(ts) >= 0).all()), 'n events sharing timestamp with previous:', int((np.diff(ts) == 0).sum()))
# GoogleLocal
import csv
g = np.loadtxt(f'{D}/GoogleLocal/GoogleLocal.csv', delimiter=',', skiprows=1, dtype=np.int64)
s, d, t, sp = g.T
print('GoogleLocal: rows', len(g), 'src range', s.min(), s.max(), 'n unique src', len(np.unique(s)), 'dst range', d.min(), d.max(), 'n unique dst', len(np.unique(d)))
print('  split counts', [int((sp == k).sum()) for k in range(3)], 'time range', t.min(), t.max())
for k, name in enumerate(['train', 'val', 'test']):
    m = sp == k
    print(f'  {name}: t range [{t[m].min()}, {t[m].max()}]')
pair = s * (d.max() + 1) + d
print('  unique (src,dst) pairs', len(np.unique(pair)), 'of', len(pair))
ns = np.load(f'{D}/GoogleLocal/GoogleLocal_test_ns.npy', allow_pickle=False)
print('  test_ns shape', ns.shape, ns.dtype, 'range', ns.min(), ns.max())
# frac of rows with a duplicated negative
dup = np.array([len(np.unique(r)) < len(r) for r in ns])
print('  test rows with a repeated negative id:', int(dup.sum()))
print('  test negatives equal to positive:', int((ns == d[sp == 2][:, None]).sum()))
