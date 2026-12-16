import sys, os, cv2, numpy as np
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
want = sys.argv[4].split(",")
tiles = []
for s in E.sequences():
    key = s["split"] + "/" + s["name"]
    if key not in want: continue
    cap = cv2.VideoCapture(s["video"]); vw, vh = int(cap.get(3)), int(cap.get(4))
    g = E.gt_by_frame(s, vw, vh)
    f = sorted(g, key=lambda k: -len(g[k]))[len(g)//3]
    cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1); ok, fr = cap.read()
    for tid, b in g[f]:
        cv2.rectangle(fr, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 255, 0), 3)
    fr = cv2.resize(fr, (640, int(640 * vh / vw)))
    cv2.putText(fr, f"{key} f{f} {vw}x{vh} GT {s['gt_w']}x{s['gt_h']} n={len(g[f])}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 2)
    tiles.append(fr)
h = max(t.shape[0] for t in tiles)
tiles = [np.pad(t, ((0, h - t.shape[0]), (0,0), (0,0))) for t in tiles]
while len(tiles) % 2: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(os.path.join(SCR, sys.argv[5]), np.vstack([np.hstack(tiles[i:i+2]) for i in range(0, len(tiles), 2)]))
