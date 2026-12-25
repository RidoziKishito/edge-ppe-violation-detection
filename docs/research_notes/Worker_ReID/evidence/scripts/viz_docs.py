import sys, os
import cv2, numpy as np
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
d = np.load(os.path.join(SCR, "osnet_feats.npz")); seqs_all, tids, frs, Fs = d["seq"], d["tid"], d["fr"], d["F"]
seqmap = {s["split"] + "/" + s["name"]: s for s in E.sequences()}

def crop(seqkey, tid, frame_id):
    s = seqmap[seqkey]; cap = cv2.VideoCapture(s["video"])
    vw, vh = int(cap.get(3)), int(cap.get(4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1); ok, fr = cap.read()
    box = dict(E.gt_by_frame(s, vw, vh)[frame_id])[tid]
    x1, y1, x2, y2 = map(int, box)
    return cv2.resize(fr[max(0,y1):y2, max(0,x1):x2], (96, 192))

def tile(imgs, caption):
    row = np.hstack([np.pad(i, ((4,4),(4,4),(0,0)), constant_values=255) for i in imgs])
    bar = np.full((28, row.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, caption, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,0), 1, cv2.LINE_AA)
    return np.vstack([bar, row])

rows = []
# 1) real re-appearances (GT gaps), before vs after
for seqkey, tid, prev, nxt in [("test/0053",3,148,491), ("train/0057",1,280,407), ("train/0092",5,556,715), ("test/0067",2,525,637)]:
    m = (seqs_all == seqkey) & (tids == tid)
    fb = frs[m][frs[m] <= prev].max(); fa = frs[m][frs[m] >= nxt].min()
    fbv = Fs[m][frs[m] == fb][0]; fav = Fs[m][frs[m] == fa][0]
    rows.append(tile([crop(seqkey, tid, int(fb)), crop(seqkey, tid, int(fa))],
                     f"SAME {seqkey.split(chr(47))[1]} +{nxt-prev}f cos {fbv@fav:.2f}"))
# 2) hardest impostors: different workers, same video, highest cosine
best = []
for s in np.unique(seqs_all):
    m = np.flatnonzero(seqs_all == s)
    sim = Fs[m] @ Fs[m].T
    diff = tids[m][:, None] != tids[m][None, :]
    sim[~diff] = -1
    i, j = np.unravel_index(np.argmax(sim), sim.shape)
    best.append((sim[i, j], s, m[i], m[j]))
for score, s, i, j in sorted(best, reverse=True)[:4]:
    rows.append(tile([crop(s, int(tids[i]), int(frs[i])), crop(s, int(tids[j]), int(frs[j]))],
                     f"DIFF {s.split(chr(47))[1]} id{tids[i]}/{tids[j]} cos {score:.2f}"))
W = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0,0),(0,W-r.shape[1]),(0,0)), constant_values=255) for r in rows]
# 2 columns
half = len(rows) // 2
H = max(sum(r.shape[0] for r in rows[:half]), sum(r.shape[0] for r in rows[half:]))
col = lambda rs: np.pad(np.vstack(rs), ((0, H - sum(r.shape[0] for r in rs)), (0,0), (0,0)), constant_values=255)
sheet = np.hstack([col(rows[:half]), np.full((H, 20, 3), 255, np.uint8), col(rows[half:])])
cv2.imwrite(os.path.join(SCR, "reid_examples_docs.jpg"), sheet)
print(sheet.shape)
