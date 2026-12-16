"""Step 1: person detector benchmark on CMOT (ByteTrack only and ByteTrack + default ReID)."""
import sys, os, json, time, collections
import numpy as np, cv2, torch
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
mm = E.mm
from scipy.optimize import linear_sum_assignment
from person_reid import IdentityManager, build_embedder
from person_tracker import PersonTracker
from ultralytics import YOLO

CONFIGS = [c.split("@") for c in sys.argv[4].split(",")]   # e.g. yolo11s@960
osnet = build_embedder()
seqs = E.sequences()
results = {}
for name, imgsz in CONFIGS:
    imgsz = int(imgsz)
    model = YOLO(os.path.join(SCR, "dl_yolo", name + ".pt"))
    accs = {"bytetrack": [], "reid": []}; names = []; det_t = 0.0; trk_t = collections.Counter(); nf = 0
    extra = {m: collections.Counter() for m in accs}
    for seq in seqs:
        cap = cv2.VideoCapture(seq["video"]); vw, vh = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 25
        gtf = E.gt_by_frame(seq, vw, vh)
        trk = {"bytetrack": PersonTracker(0.2, 0.1, 0.2),
               "reid": PersonTracker(0.2, 0.1, 0.2, identity_manager=IdentityManager(osnet, memory_updates=int(120 * fps), updates_per_second=fps))}
        acc = {m: mm.MOTAccumulator(auto_id=True) for m in trk}; matched = {m: {} for m in trk}
        fid = 0
        while True:
            ok, frame = cap.read()
            if not ok: break
            fid += 1; nf += 1
            torch.cuda.synchronize(); t0 = time.perf_counter()
            r = model(frame, verbose=False, conf=0.1, classes=[0], imgsz=imgsz)[0]
            torch.cuda.synchronize(); det_t += time.perf_counter() - t0
            persons = [{"box": tuple(map(int, b.xyxy[0])), "conf": float(b.conf[0]), "class_name": "Person"} for b in r.boxes]
            gts = gtf.get(fid, []); gid = [t for t, _ in gts]
            gb = np.array([[b[0], b[1], b[2]-b[0], b[3]-b[1]] for _, b in gts]).reshape(-1, 4)
            for m in trk:
                t0 = time.perf_counter(); res = trk[m].update(persons, frame); trk_t[m] += time.perf_counter() - t0
                pid = [a["track_id"] for a in res.active]
                pb = np.array([[a["box"][0], a["box"][1], a["box"][2]-a["box"][0], a["box"][3]-a["box"][1]] for a in res.active]).reshape(-1, 4)
                dist = mm.distances.iou_matrix(gb, pb, max_iou=0.5); acc[m].update(gid, pid, dist)
                if len(gid) and len(pid):
                    cost = np.where(np.isnan(dist), 1e6, dist); ri, ci = linear_sum_assignment(cost)
                    for i, j in zip(ri, ci):
                        if cost[i, j] < 1: matched[m][(gid[i], fid)] = pid[j]
        for m in trk:
            accs[m].append(acc[m])
            for tid, prev, nxt in E.gap_events(seq, 26):
                b = next((matched[m][(tid, f)] for f in range(prev, max(0, prev-25), -1) if (tid, f) in matched[m]), None)
                a = next((matched[m][(tid, f)] for f in range(nxt, nxt+50) if (tid, f) in matched[m]), None)
                extra[m]["reentry_" + ("not_detected" if b is None or a is None else ("same_id" if a == b else "new_id"))] += 1
        names.append(seq["split"] + seq["name"])
    mh = mm.metrics.create()
    for m in accs:
        o = mh.compute_many(accs[m], names=names, metrics=["idf1", "idp", "idr", "recall", "precision", "mota", "num_switches"], generate_overall=True).loc["OVERALL"].to_dict()
        o.update(extra[m]); o["det_ms"] = det_t / nf * 1000; o["track_ms"] = trk_t[m] / nf * 1000
        results[f"{name}@{imgsz}/{m}"] = o
        print("RESULT", f"{name}@{imgsz}/{m}", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
    json.dump(results, open(os.path.join(SCR, sys.argv[5]), "w"), indent=1, default=float)
print("ALL DONE", flush=True)
