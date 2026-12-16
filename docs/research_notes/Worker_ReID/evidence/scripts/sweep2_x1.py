import sys, os, json
import numpy as np
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
from person_reid import build_embedder
cache = os.path.join(SCR, "osnet_x1_feats.npz")
if not os.path.exists(cache):
    rec = E.part_a(E.sequences(), {"osnet": build_embedder(os.path.join(SCR, "models_cmp", "osnet_x1_0_msmt17.onnx"))})["osnet"]
    np.savez(cache, seq=np.array([r[0] for r in rec]), tid=np.array([r[1] for r in rec]),
             fr=np.array([r[2] for r in rec]), F=np.stack([r[3] for r in rec]))
d = np.load(cache); seqs_all, tids, frs, Fs = d["seq"], d["tid"], d["fr"], d["F"]
rng = np.random.default_rng(0)

def score(bank, q, mode):
    s = bank @ q
    if mode == "max": return s.max()
    if mode == "top3": return np.sort(s)[-3:].mean()
    c = bank.mean(0); return float(c @ q / np.linalg.norm(c))

results = {}
for mode in ("max",):
    for nq in (1, 3, 5):
        closed, open_ = [], []
        for s in np.unique(seqs_all):
            m = seqs_all == s; ids, fr, F = tids[m], frs[m], Fs[m]
            uniq = np.unique(ids)
            if len(uniq) < 2: continue
            for u in uniq:
                own = np.flatnonzero(ids == u); own = own[np.argsort(fr[own])]
                # queries: consecutive windows of nq samples
                for start in range(0, len(own) - nq + 1, max(1, nq)):
                    qi = own[start:start + nq]
                    q = F[qi].mean(0); q /= np.linalg.norm(q)
                    others = []
                    for v in uniq:
                        if v == u: continue
                        b = np.flatnonzero(ids == v)
                        if len(b) > 12: b = rng.choice(b, 12, replace=False)
                        others.append(score(F[b], q, mode))
                    bo = max(others); open_.append(bo)
                    t0, t1 = fr[qi].min(), fr[qi].max()
                    b = own[(fr[own] < t0 - 50) | (fr[own] > t1 + 50)]
                    if len(b):
                        if len(b) > 12: b = rng.choice(b, 12, replace=False)
                        closed.append((score(F[b], q, mode), bo))
        closed = np.array(closed); open_ = np.array(open_)
        rows = []
        for thr in np.arange(0.60, 0.951, 0.025):
            c = ((closed[:, 0] >= closed[:, 1]) & (closed[:, 0] >= thr)).mean()
            w = ((closed[:, 1] > closed[:, 0]) & (closed[:, 1] >= thr)).mean()
            fm = (open_ >= thr).mean()
            rows.append((round(float(thr), 3), round(float(c), 3), round(float(w), 3), round(float(fm), 3)))
        # best operating point with newcomer false-merge <= 5% and <= 2%
        ok5 = [r for r in rows if r[3] <= 0.05]; ok2 = [r for r in rows if r[3] <= 0.02]
        results[f"{mode}/q{nq}"] = dict(rows=rows, best_fm5=max(ok5, key=lambda r: r[1]) if ok5 else None,
                                       best_fm2=max(ok2, key=lambda r: r[1]) if ok2 else None)
        print(f"{mode:8s} q{nq}  FM<=5%: {results[f'{mode}/q{nq}']['best_fm5']}   FM<=2%: {results[f'{mode}/q{nq}']['best_fm2']}", flush=True)
json.dump(results, open(os.path.join(SCR, "sweep2_x1.json"), "w"), indent=1)
