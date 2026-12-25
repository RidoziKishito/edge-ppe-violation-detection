import sys, os, cv2, numpy as np
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
d = np.load(os.path.join(SCR, "osnet_feats.npz")); S_, T_, F_, X_ = d["seq"], d["tid"], d["fr"], d["F"]
cands = []
for s in E.sequences():
    key = s["split"] + "/" + s["name"]; g = s["gt"]
    cap = cv2.VideoCapture(s["video"]); n = int(cap.get(7))
    spans = {int(t): (int(g[g[:,1]==t,0].min()), int(g[g[:,1]==t,0].max())) for t in np.unique(g[:,1])}
    for a, (sa, ea) in spans.items():
        for b, (sb, eb) in spans.items():
            if a != b and sb > ea and sb - ea <= 600:
                ma = (S_ == key) & (T_ == a); mb = (S_ == key) & (T_ == b)
                cos = float((X_[ma] @ X_[mb].T).max()) if ma.any() and mb.any() else None
                cands.append((key, a, ea, b, sb, sb - ea, cos))
print("track A ends -> track B (new id) starts later:", len(cands))
for c in sorted(cands, key=lambda c: -(c[6] or 0)): print(c)
