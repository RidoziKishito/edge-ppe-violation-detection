import sys, os, cv2, numpy as np
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
seqs = {s["split"]+"/"+s["name"]: s for s in E.sequences()}
shots = [("test/0053", 2, 5), ("test/0053", 7, 516), ("train/0013", 1, 200), ("train/0013", 6, 760)]
tiles = []
for key, tid, f in shots:
    s = seqs[key]; cap = cv2.VideoCapture(s["video"]); vw, vh = int(cap.get(3)), int(cap.get(4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f-1); ok, fr = cap.read()
    g = E.gt_by_frame(s, vw, vh)[f]
    for t, b in g:
        col = (0,0,255) if t == tid else (0,200,0)
        cv2.rectangle(fr, tuple(map(int,b[:2])), tuple(map(int,b[2:])), col, 3)
        cv2.putText(fr, f"id{t}", (int(b[0]), int(b[1])-6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
    x1,y1,x2,y2 = map(int, dict(g)[tid]); cx, cy = (x1+x2)//2, (y1+y2)//2
    half = max(300, (y2-y1))
    c = fr[max(0,cy-half):cy+half, max(0,cx-half):cx+half]
    c = cv2.resize(c, (420, int(420*c.shape[0]/c.shape[1])))
    cv2.putText(c, f"{key} id{tid} f{f}", (6,22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)
    tiles.append(c)
h = max(t.shape[0] for t in tiles); tiles = [np.pad(t, ((0,h-t.shape[0]),(0,0),(0,0))) for t in tiles]
cv2.imwrite(os.path.join(SCR, "ctx.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
