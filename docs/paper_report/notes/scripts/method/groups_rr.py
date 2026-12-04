import numpy as np, sys, json
R = '/home/maleeka/Projects/jacky-TG-JEPA/tg-jepa-lean-results/tg-jepa-lean/runs'
for ds in ['tgbl-wiki-v2', 'tgbl-uci', 'GoogleLocal']:
    for split in ['val', 'test']:
        g = np.load(f'{R}/{ds}/A_scratch/seed0/groups_{split}.npz', allow_pickle=False)
        keys = list(g.keys())
        n = len(g['event_idx'])
        rep, new, low = g['repeated'], g['new'], g['low_history']
        line = f'{ds} {split}: n={n} repeated={rep.sum()} new={new.sum()} low={low.sum()} low&new={(low&new).sum()} low&rep={(low&rep).sum()} keys={keys}'
        if 'selection' in g: line += f' selection={g["selection"].sum()}'
        line += f' event_idx range [{g["event_idx"].min()}, {g["event_idx"].max()}] t range [{g["t"].min()}, {g["t"].max()}]'
        print(line)
        rr = np.load(f'{R}/{ds}/A_scratch/seed0/rr_{split}.npy', allow_pickle=False)
        rank = 1.0/rr
        frac = np.abs(rank*2 - np.round(rank*2))
        half = (np.abs(rank - np.floor(rank) - 0.5) < 1e-6)
        print(f'   rr: n={rr.size} nan={np.isnan(rr).sum()} mean={np.nanmean(rr):.6f} min rank={np.nanmin(rank):.1f} max rank={np.nanmax(rank):.1f} ranks with .5 fraction={half.sum()}')
