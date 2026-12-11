"""How often is a training "negative" actually a link that forms later?

For each training event (u, v, t) we draw negatives w the way three common recipes do, and classify the pair (u, w)
using the full event stream:

  past link       (u, w) already interacted strictly before t   (not a negative under the course's rule, L9 s.35)
  future new link (u, w) never interacted before t, but does interact at some time > t
  never           (u, w) never interacts in the whole stream (to the end of the test period)

Recipes (negative w for the positive (u, v, t)):
  uniform   w ~ U[dst_min, dst_max], w != v        exactly our supervised stage (tgjepa/train/supervised.py)
  in-batch  w = destination of another event in the same chronological batch of 200 training events, w != v
            (an approximation of in-batch negatives as used by the CPC control)
  hard      2-hop, PinSage-style "close but not connected" (L11 s.71): u -> one of u's past items i -> a user u'
            who interacted with i before t -> one of u''s items w before t; w not in u's past items, w != v

"future" is measured only up to the end of the stream, so every rate is a lower bound.

Also reported: of the test-period first-time pairs (u, w) (never interacted before), the expected fraction that a
uniform sampler draws as a training negative at least once in one epoch, and in E epochs.
"""
from __future__ import annotations

import argparse
import bisect
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "claim2_entropy"))
from analyze_entropy import load_events_csv  # noqa: E402


def pair_times(src, dst, t):
    d = defaultdict(list)
    for a, b, c in zip(src.tolist(), dst.tolist(), t.tolist()):
        d[(a, b)].append(c)
    return d  # stream order is time order, so lists are sorted


def classify(times: list | None, t: int) -> str:
    if not times:
        return "never"
    i = bisect.bisect_left(times, t)  # times[:i] < t
    if i > 0:
        return "past"
    return "future" if bisect.bisect_right(times, t) < len(times) else "never"


def run(dataset, data_root, seed, n_hard, epochs):
    ev = load_events_csv(dataset, Path(data_root))
    src, dst, t = ev["src"], ev["dst"], ev["t"]
    tr = np.flatnonzero(ev["masks"]["train"])
    te = np.flatnonzero(ev["masks"]["test"])
    lo, hi = int(dst.min()), int(dst.max())
    P = pair_times(src, dst, t)
    rng = np.random.default_rng(seed)
    out = {"dataset": dataset, "n_train": int(tr.size), "n_dst": hi - lo + 1, "seed": seed}

    def tally(pairs):
        c = {"past": 0, "future": 0, "never": 0}
        fut_test = 0
        t_test0 = int(t[te[0]])
        for (u, w, tt) in pairs:
            k = classify(P.get((u, w)), tt)
            c[k] += 1
            if k == "future" and P[(u, w)][-1] >= t_test0:
                fut_test += 1
        n = sum(c.values())
        return {"n": n, **{f"{k}_frac": v / n for k, v in c.items()}, "future_in_test_period_frac": fut_test / n}

    # uniform
    w = rng.integers(lo, hi + 1, size=tr.size)
    clash = w == dst[tr]
    while clash.any():
        w[clash] = rng.integers(lo, hi + 1, size=int(clash.sum()))
        clash = w == dst[tr]
    out["uniform"] = tally(zip(src[tr].tolist(), w.tolist(), t[tr].tolist()))

    # in-batch (chronological batches of 200)
    pairs = []
    for s in range(0, tr.size, 200):
        b = tr[s:s + 200]
        if b.size < 2:
            continue
        d_b = dst[b]
        for j, e in enumerate(b):
            for _ in range(5):
                k = int(rng.integers(0, b.size))
                if k != j and d_b[k] != dst[e]:
                    pairs.append((int(src[e]), int(d_b[k]), int(t[e])))
                    break
    out["in_batch"] = tally(pairs)

    # hard 2-hop, on a random subsample of training events
    items_of = defaultdict(list)  # u -> [(t, item)] in time order
    users_of = defaultdict(list)  # item -> [(t, user)]
    for a, b, c in zip(src.tolist(), dst.tolist(), t.tolist()):
        items_of[a].append((c, b))
        users_of[b].append((c, a))
    sub = rng.choice(tr, size=min(n_hard, tr.size), replace=False)
    pairs, misses = [], 0
    for e in sub.tolist():
        u, v, tt = int(src[e]), int(dst[e]), int(t[e])
        iu = items_of[u][: bisect.bisect_left(items_of[u], (tt, -1))]
        mine = {x for _, x in iu}
        got = None
        for _ in range(20):
            if not iu:
                break
            i = iu[int(rng.integers(0, len(iu)))][1]
            ui = users_of[i][: bisect.bisect_left(users_of[i], (tt, -1))]
            if not ui:
                continue
            u2 = ui[int(rng.integers(0, len(ui)))][1]
            i2 = items_of[u2][: bisect.bisect_left(items_of[u2], (tt, -1))]
            if not i2:
                continue
            cand = i2[int(rng.integers(0, len(i2)))][1]
            if cand not in mine and cand != v:
                got = cand
                break
        if got is None:
            misses += 1
        else:
            pairs.append((u, got, tt))
    out["hard_2hop"] = tally(pairs) | {"events_without_2hop_negative": misses, "events_tried": int(sub.size)}

    # test-period first-time pairs: chance a uniform sampler trains them as negatives
    n_dst = hi - lo + 1
    n_events_u = defaultdict(int)
    for a in src[tr].tolist():
        n_events_u[a] += 1
    probs = []
    seen = set()
    for e in te.tolist():
        u, v, tt = int(src[e]), int(dst[e]), int(t[e])
        if (u, v) in seen:
            continue
        seen.add((u, v))
        if classify(P[(u, v)], tt) == "past":
            continue  # repeated pair
        n_u = n_events_u.get(u, 0)
        p1 = 1 - (1 - 1 / (n_dst - 1)) ** n_u  # at least once in one epoch over u's training events
        probs.append(p1)
    probs = np.asarray(probs)
    out["test_new_pairs"] = {
        "n_pairs": int(probs.size),
        "frac_source_has_training_events": float((probs > 0).mean()),
        "expected_frac_drawn_as_negative_1_epoch": float(probs.mean()),
        f"expected_frac_drawn_as_negative_{epochs}_epochs": float((1 - (1 - probs) ** epochs).mean()),
    }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["tgbl-wiki-v2", "tgbl-uci"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-hard", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res = [run(d, a.data_root, s, a.n_hard, a.epochs) for d in a.datasets for s in a.seeds]
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in res:
        print(r["dataset"], "seed", r["seed"])
        for k in ("uniform", "in_batch", "hard_2hop"):
            x = r[k]
            print(f"  {k:9s} n={x['n']:7d} past={x['past_frac']:.4f} future_new={x['future_frac']:.4f} "
                  f"(in test period {x['future_in_test_period_frac']:.4f}) never={x['never_frac']:.4f}")
        print("  test new pairs:", r["test_new_pairs"])


if __name__ == "__main__":
    main()
