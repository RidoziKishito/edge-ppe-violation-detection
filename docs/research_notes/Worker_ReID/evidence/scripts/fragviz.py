import sys, os, cv2, numpy as np
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
pairs = [("test/0016",2,342,3,561),("test/0053",4,92,7,504),("train/0011",2,230,4,662),("train/0011",2,230,3,431),
         ("train/0062",5,215,6,547),("test/0083",2,163,3,231),("train/0013",1,237,6,733),("test/0053",2,8,5,325)]
seqs = {s["split"]+"/"+s["name"]: s for s in E.sequences()}
def crop(key, tid, f):
    s = seqs[key]; cap = cv2.VideoCapture(s["video"]); vw, vh = int(cap.get(3)), int(cap.get(4))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f-1); ok, fr = cap.read()
    x1,y1,x2,y2 = map(int, dict(E.gt_by_frame(s, vw, vh)[f])[tid])
    pad = 10
    c = fr[max(0,y1-pad):y2+pad, max(0,x1-pad):x2+pad]
    return cv2.resize(c, (110, 200))
rows = []
for key,a,ea,b,sb in pairs:
    img = np.hstack([crop(key,a,ea), np.full((200,6,3),255,np.uint8), crop(key,b,sb)])
    bar = np.full((24, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"{key} id{a}@{ea} | id{b}@{sb}", (4,17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,0,0), 1)
    rows.append(np.vstack([bar, img]))
grid = [np.hstack(rows[i:i+4]) for i in range(0, len(rows), 4)]
cv2.imwrite(os.path.join(SCR, "frag_pairs.jpg"), np.vstack(grid))
