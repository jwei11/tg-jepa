# Re-derive the group labels of tgjepa/data/groups.py from the raw CSVs (numpy only) and compare to runs/*/groups_*.npz.
import numpy as np
D = '/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/data'
R = '/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/runs'

def load(ds):
    if ds == 'tgbl-uci':
        a = np.loadtxt(f'{D}/tgbl_uci/tgbl-uci_edgelist.csv', delimiter=',', skiprows=1, dtype=np.int64)
        src, dst, t = a[:, 0], a[:, 1] + a[:, 0].max() + 1, a[:, 2]
    elif ds == 'tgbl-wiki-v2':
        a = np.loadtxt(f'{D}/tgbl_wiki/tgbl-wiki_edgelist_v2.csv', delimiter=',', skiprows=1, usecols=(0, 1, 2), dtype=np.float64).astype(np.int64)
        src, dst, t = a[:, 0], a[:, 1] + a[:, 0].max() + 1, a[:, 2]
    else:
        a = np.loadtxt(f'{D}/GoogleLocal/GoogleLocal.csv', delimiter=',', skiprows=1, dtype=np.int64)
        src, dst, t = a[:, 0], a[:, 1], a[:, 2]
    return src, dst, t

def n_past(src, dst, t, q_nodes, q_t):
    node = np.concatenate([src, dst]); time = np.concatenate([t, t])
    T = int(t.max() - t.min()) + 2
    key = node * T + (time - t.min())
    key.sort()
    q = q_nodes * T + (q_t - t.min())
    pos = np.searchsorted(key, q, side='left')
    start = np.searchsorted(key, q_nodes * T, side='left')
    return pos - start

for ds in ['tgbl-wiki-v2', 'tgbl-uci', 'GoogleLocal']:
    src, dst, t = load(ds)
    N = int(max(src.max(), dst.max())) + 1
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    pair = lo * N + hi
    order = np.lexsort((t, pair))
    first_t = {}
    # first time of each pair
    up, inv = np.unique(pair, return_inverse=True)
    ft = np.full(len(up), np.iinfo(np.int64).max); np.minimum.at(ft, inv, t)
    repeated = t > ft[inv]
    npast = n_past(src, dst, t, src, t)
    print(f'== {ds}: E={len(t)}, num_nodes(max id+1)={N}, src ids [{src.min()},{src.max()}] ({len(np.unique(src))} distinct), dst ids [{dst.min()},{dst.max()}] ({len(np.unique(dst))} distinct), overlap src/dst ids={len(np.intersect1d(src, dst))}')
    print(f'   t range [{t.min()}, {t.max()}] span {(t.max()-t.min())/86400:.2f} days; events sharing timestamp with previous: {(np.diff(t)==0).sum()}; distinct (unordered) pairs {len(up)}')
    for split in ['val', 'test']:
        g = np.load(f'{R}/{ds}/A_scratch/seed0/groups_{split}.npz', allow_pickle=False)
        ev = g['event_idx']
        ok_rep = np.array_equal(repeated[ev], g['repeated']); ok_low = np.array_equal(npast[ev] < 5, g['low_history'])
        lowp = npast[ev][g['low_history']]
        print(f'   {split}: matches npz repeated={ok_rep} low_history={ok_low}; low-history src past-event counts: ' +
              ', '.join(f'{k}:{int((lowp==k).sum())}' for k in range(5)) + f'; src with 0 past events (cold start): {int((npast[ev]==0).sum())}; median src past events {np.median(npast[ev]):.0f}')
    # split boundaries
    n_tr = {'tgbl-wiki-v2': 110232, 'tgbl-uci': 41884, 'GoogleLocal': 1802833}[ds]
    print(f'   train t range [{t[:n_tr].min()}, {t[:n_tr].max()}]; val starts t={t[n_tr]}')
    if ds != 'GoogleLocal':
        q70, q85 = np.quantile(t, [0.70, 0.85])
        print(f'   py-tgb quantile split: val_time={q70}, test_time={q85}; train = t<=val_time: {(t<=q70).sum()}, val: {((t>q70)&(t<=q85)).sum()}, test: {(t>q85).sum()}')
