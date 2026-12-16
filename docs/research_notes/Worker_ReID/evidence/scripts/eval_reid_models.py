"""Step 2: compare pretrained ReID backbones on CMOT GT boxes."""
import json
import os
import sys

import numpy as np

SCR = sys.argv[1]
sys.path.insert(0, SCR)
os.chdir(SCR)
import eval_reid_cmot as E  # noqa: E402
import reid_models as R  # noqa: E402

rng = np.random.default_rng(0)


def features(name):
    cache = {"osnet_x0_25": "osnet_feats.npz", "osnet_x1_0": "osnet_x1_feats.npz"}.get(name, f"feats_{name}.npz")
    if not os.path.exists(cache):
        rec = E.part_a(E.sequences(), {name: R.build(name)})[name]
        np.savez(cache, seq=np.array([r[0] for r in rec]), tid=np.array([r[1] for r in rec]),
                 fr=np.array([r[2] for r in rec]), F=np.stack([r[3] for r in rec]))
    d = np.load(cache)
    return d["seq"], d["tid"], d["fr"], d["F"]


def analyse(S_, T_, F_, X_):
    pos, neg, closed, open_ = [], [], [], []
    r1 = r1n = 0
    for s in np.unique(S_):
        m = S_ == s
        ids, fr, F = T_[m], F_[m], X_[m]
        sim = F @ F.T
        iu, ju = np.triu_indices(len(ids), 1)
        same = ids[iu] == ids[ju]
        far = np.abs(fr[iu] - fr[ju]) >= 50
        pos.extend(sim[iu, ju][same & far]); neg.extend(sim[iu, ju][~same])
        uniq = np.unique(ids)
        if len(uniq) < 2:
            continue
        banks = {u: np.flatnonzero(ids == u) for u in uniq}
        for i in range(len(ids)):
            others = []
            for u in uniq:
                if u == ids[i]:
                    continue
                b = banks[u]
                if len(b) > 12:
                    b = rng.choice(b, 12, replace=False)
                others.append(sim[i, b].max())
            bo = max(others)
            open_.append(bo)
            b = banks[ids[i]][np.abs(fr[banks[ids[i]]] - fr[i]) >= 50]
            if len(b):
                if len(b) > 12:
                    b = rng.choice(b, 12, replace=False)
                t = sim[i, b].max()
                closed.append((t, bo)); r1n += 1; r1 += t > bo
    pos, neg = np.array(pos), np.array(neg)
    scores = np.concatenate([pos, neg]); labels = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    o = np.argsort(-scores); tpr = np.cumsum(labels[o]) / len(pos); fpr = np.cumsum(1 - labels[o]) / len(neg)
    auc = float(np.trapezoid(tpr, fpr))
    closed, open_ = np.array(closed), np.array(open_)
    rows = []
    for thr in np.arange(0.30, 0.981, 0.01):
        c = ((closed[:, 0] >= closed[:, 1]) & (closed[:, 0] >= thr)).mean()
        w = ((closed[:, 1] > closed[:, 0]) & (closed[:, 1] >= thr)).mean()
        fm = (open_ >= thr).mean()
        rows.append((round(float(thr), 2), float(c), float(w), float(fm)))
    def best(limit):
        ok = [r for r in rows if r[3] <= limit]
        return max(ok, key=lambda r: r[1]) if ok else None
    return dict(auc=auc, rank1=r1 / r1n, pos_mean=float(pos.mean()), neg_mean=float(neg.mean()),
                best_fm5=best(0.05), best_fm2=best(0.02), best_fm10=best(0.10), rows=rows)


out = {}
for name in sys.argv[3].split(","):
    st = analyse(*features(name))
    out[name] = st
    fmt = lambda r: None if r is None else f"thr {r[0]:.2f}: returning {r[1]:.1%}, wrong {r[2]:.1%}, newcomer merge {r[3]:.1%}"
    print(f"{name:15s} AUC {st['auc']:.3f} rank1 {st['rank1']:.1%} cos same/diff {st['pos_mean']:.2f}/{st['neg_mean']:.2f}", flush=True)
    print(f"   merge<=10%: {fmt(st['best_fm10'])}\n   merge<= 5%: {fmt(st['best_fm5'])}\n   merge<= 2%: {fmt(st['best_fm2'])}", flush=True)
json.dump(out, open("eval_reid_models.json", "w"), indent=1)
