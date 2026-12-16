import sys, os, json, collections
import numpy as np, cv2
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
from person_reid import IdentityManager, _Identity, _Pending, _touched_edges
from collections import deque

d = np.load(os.path.join(SCR, "osnet_feats.npz")); S_, T_, F_, X_ = d["seq"], d["tid"], d["fr"], d["F"]

class Dummy:
    default_threshold = 0.75; name = "x"

def run(spatial, thr):
    outcomes = []
    for s in E.sequences():
        key = s["split"] + "/" + s["name"]
        cap = cv2.VideoCapture(s["video"]); vw, vh = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 25
        shape = (vh, vw)
        gt = E.gt_by_frame(s, vw, vh)
        frames_of = collections.defaultdict(list)
        for f, items in gt.items():
            for t, b in items: frames_of[t].append(f)
        # segments: maximal runs per id separated by gaps >= 26 frames
        segs = []
        for t, fs in frames_of.items():
            fs = sorted(fs); start = fs[0]
            for p, n in zip(fs[:-1], fs[1:]):
                if n - p >= 26: segs.append((t, start, p)); start = n
            segs.append((t, start, fs[-1]))
        m = S_ == key
        feats = collections.defaultdict(list)
        for t, f, x in zip(T_[m], F_[m], X_[m]): feats[t].append((f, x))
        for t, sb, eb in segs:
            if sb <= 5: continue
            # hidden candidates: segments ended before sb (latest segment per id), id not visible at sb
            visible = {tt for tt, _ in gt.get(sb, [])} - {t}
            cands = {}
            for t2, s2, e2 in segs:
                if e2 < sb and t2 not in visible and (sb - e2) / fps <= 120:
                    if t2 not in cands or e2 > cands[t2][1]: cands[t2] = (s2, e2)
            if not cands: continue
            q = [x for f, x in feats[t] if sb <= f < sb + 50][:3]
            truth = "reentry" if t in cands else "newcomer"
            if not q:
                outcomes.append((key, t, truth, "no_crop")); continue
            q = np.mean(q, 0); q /= np.linalg.norm(q)
            im = IdentityManager(Dummy(), match_thresh=thr, spatial_prior=spatial, updates_per_second=fps)
            best = None
            for t2, (s2, e2) in cands.items():
                bank = [x for f, x in feats[t2] if s2 <= f <= e2][-12:]
                if not bank: continue
                ident = _Identity(global_id=int(t2), bank=deque(bank, maxlen=12), last_seen=0)
                ident.last_box = dict(gt[e2])[t2]; ident.last_edges = _touched_edges(ident.last_box, shape)
                fb = dict(gt[sb])[t]
                pend = _Pending(first_box=fb, first_edges=_touched_edges(fb, shape))
                im._step = sb - e2
                th = im._threshold_for(ident, pend)
                if th is None: continue
                sc = ident.similarity(q)
                if sc >= th and (best is None or sc - th > best[0]): best = (sc - th, t2)
            if truth == "reentry":
                res = "correct" if best and best[1] == t else ("wrong_person" if best else "new_id")
            else:
                res = "false_merge" if best else "correct_new"
            outcomes.append((key, int(t), truth, res))
    return outcomes

out = {}
for spatial in (False, True):
    for thr in (0.70, 0.75, 0.80):
        o = run(spatial, thr)
        c = collections.Counter((x[2], x[3]) for x in o)
        out[f"spatial={spatial} thr={thr}"] = {f"{a}:{b}": v for (a, b), v in sorted(c.items())}
        print(f"spatial={'ON ' if spatial else 'OFF'} thr={thr:.2f}", dict(sorted(c.items())), flush=True)
json.dump(out, open(os.path.join(SCR, "eval_events.json"), "w"), indent=1)
