import sys, os, json
import numpy as np
sys.argv = [sys.argv[0]] + sys.argv[1:]
SCR = sys.argv[1]
sys.path.insert(0, SCR)
import eval_reid_cmot as E
from person_reid import HistogramEmbedder, build_embedder

seqs = E.sequences()
recs = E.part_a(seqs, {"osnet": build_embedder(), "hist": HistogramEmbedder()})
out = {}
rng = np.random.default_rng(0)
for key, rec in recs.items():
    by = {}
    for s, t, f, ft in rec: by.setdefault(s, []).append((t, f, ft))
    closed, open_ = [], []   # (true_score, best_other) ; best impostor score
    for s, items in by.items():
        ids = np.array([t for t, _, _ in items]); fr = np.array([f for _, f, _ in items])
        F = np.stack([ft for _, _, ft in items]); sim = F @ F.T
        uniq = np.unique(ids)
        if len(uniq) < 2: continue
        banks = {}
        for u in uniq:
            idx = np.flatnonzero(ids == u)
            banks[u] = idx
        for i in range(len(items)):
            others = []
            for u in uniq:
                if u == ids[i]: continue
                idx = banks[u]
                if len(idx) > 12: idx = rng.choice(idx, 12, replace=False)
                others.append(sim[i, idx].max())
            best_other = max(others)
            open_.append(best_other)  # this person NOT in gallery -> any accept is a false merge
            idx = banks[ids[i]][np.abs(fr[banks[ids[i]]] - fr[i]) >= 50]
            if len(idx):
                if len(idx) > 12: idx = rng.choice(idx, 12, replace=False)
                closed.append((sim[i, idx].max(), best_other))
    closed = np.array(closed); open_ = np.array(open_)
    rows = []
    for thr in np.arange(0.55, 0.96, 0.05):
        true_s, oth = closed[:, 0], closed[:, 1]
        correct = ((true_s >= oth) & (true_s >= thr)).mean()
        wrong = ((oth > true_s) & (oth >= thr)).mean()
        newid = 1 - correct - wrong
        false_merge = (open_ >= thr).mean()
        rows.append(dict(thr=round(float(thr), 2), returning_correct=round(float(correct), 3),
                         returning_wrong_person=round(float(wrong), 3), returning_new_id=round(float(newid), 3),
                         newcomer_false_merge=round(float(false_merge), 3)))
    out[key] = rows
json.dump(out, open(os.path.join(SCR, "sweep.json"), "w"), indent=1)
for k, rows in out.items():
    print(k)
    for r in rows: print("  ", r)
