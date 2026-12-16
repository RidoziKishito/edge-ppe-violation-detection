import sys, os, json, cv2, numpy as np
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
seqs = {s["split"]+"/"+s["name"]: s for s in E.sequences()}
items = []
for key, s in seqs.items():
    g = s["gt"]
    spans = {int(t): (int(g[g[:,1]==t,0].min()), int(g[g[:,1]==t,0].max())) for t in np.unique(g[:,1])}
    for a,(sa,ea) in spans.items():
        for b,(sb,eb) in spans.items():
            if a != b and sb > ea and sb - ea <= 600:
                items.append(dict(kind="newid", seq=key, a=a, a_frames=(sa,ea), b=b, b_frames=(sb,eb)))
    for tid, prev, nxt in E.gap_events(s, 26):
        f = g[g[:,1]==tid,0].astype(int)
        items.append(dict(kind="gap", seq=key, a=tid, a_frames=(int(f.min()),prev), b=tid, b_frames=(nxt,int(f.max()))))
cache = {}
def frames_of(key):
    if key not in cache:
        cap = cv2.VideoCapture(seqs[key]["video"]); fr = [None]
        while True:
            ok, x = cap.read()
            if not ok: break
            fr.append(x)
        vw, vh = fr[1].shape[1], fr[1].shape[0]
        cache.clear(); cache[key] = (fr, E.gt_by_frame(seqs[key], vw, vh))
    return cache[key]
def crops(key, tid, lo, hi, n=4):
    fr, gt = frames_of(key)
    fs = [f for f in range(lo, hi+1) if tid in dict(gt.get(f, []))]
    # prefer frames near the boundary of interest plus spread
    pick = sorted(set([fs[int(i)] for i in np.linspace(0, len(fs)-1, n)]))
    out = []
    for f in pick:
        x1,y1,x2,y2 = map(int, dict(gt[f])[tid]); p = 8
        c = fr[f][max(0,y1-p):y2+p, max(0,x1-p):x2+p]
        c = cv2.resize(c, (84, 160)); cv2.putText(c, str(f), (2,12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,255,255), 1)
        out.append(c)
    while len(out) < n: out.append(np.zeros((160,84,3),np.uint8))
    return out
items.sort(key=lambda it: it["seq"])
rows = []
for i, it in enumerate(items):
    A = crops(it["seq"], it["a"], *it["a_frames"]); B = crops(it["seq"], it["b"], *it["b_frames"])
    img = np.hstack(A + [np.full((160,10,3),(0,0,255),np.uint8)] + B)
    bar = np.full((22, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"#{i} {it['kind']} {it['seq']} id{it['a']}{list(it['a_frames'])} -> id{it['b']}{list(it['b_frames'])}", (4,16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)
    rows.append(np.vstack([bar, img]))
json.dump(items, open(os.path.join(SCR, "review_items.json"), "w"), indent=1)
for k in range(0, len(rows), 6):
    cv2.imwrite(os.path.join(SCR, f"review_{k//6}.jpg"), np.vstack(rows[k:k+6]))
print(len(items), "items", (len(rows)+5)//6, "sheets")
