import sys, os, json, time, collections
import numpy as np, cv2
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
mm = E.mm
from person_reid import IdentityManager, build_embedder
from person_tracker import PersonTracker
from ultralytics import YOLO

model = YOLO(sys.argv[3]); osnet = build_embedder()
MODES = ("osnet0.75", "osnet0.75+spatial")
DETAIL = {m: [] for m in MODES}
accs = {m: [] for m in MODES}; names = []
extra = {m: collections.Counter() for m in MODES}; timing = {m: 0.0 for m in MODES}; nf = 0
for seq in E.sequences():
    cap = cv2.VideoCapture(seq["video"]); vw, vh = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 25
    gtf = E.gt_by_frame(seq, vw, vh)
    mk = lambda sp: IdentityManager(osnet, match_thresh=0.75, memory_updates=int(120*fps), spatial_prior=sp, updates_per_second=fps)
    trk = {"osnet0.75": PersonTracker(0.2, 0.1, 0.2, identity_manager=mk(False)),
           "osnet0.75+spatial": PersonTracker(0.2, 0.1, 0.2, identity_manager=mk(True))}
    acc = {m: mm.MOTAccumulator(auto_id=True) for m in MODES}
    pairs = {m: collections.Counter() for m in MODES}   # (gt, pred) -> frames
    matched = {m: {} for m in MODES}
    fid = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        fid += 1; nf += 1
        r = model(frame, verbose=False, conf=0.1, classes=[0])[0]
        persons = [{"box": tuple(map(int, b.xyxy[0])), "conf": float(b.conf[0]), "class_name": "Person"} for b in r.boxes]
        gts = gtf.get(fid, []); gid = [t for t, _ in gts]
        gb = np.array([[b[0], b[1], b[2]-b[0], b[3]-b[1]] for _, b in gts]).reshape(-1, 4)
        for m in MODES:
            t0 = time.perf_counter(); res = trk[m].update(persons, frame); timing[m] += time.perf_counter() - t0
            pid = [a["track_id"] for a in res.active]
            pb = np.array([[a["box"][0], a["box"][1], a["box"][2]-a["box"][0], a["box"][3]-a["box"][1]] for a in res.active]).reshape(-1, 4)
            dist = mm.distances.iou_matrix(gb, pb, max_iou=0.5)
            acc[m].update(gid, pid, dist)
            if len(gid) and len(pid):
                from scipy.optimize import linear_sum_assignment
                cost = np.where(np.isnan(dist), 1e6, dist); ri, ci = linear_sum_assignment(cost)
                for i, j in zip(ri, ci):
                    if cost[i, j] < 1: pairs[m][(gid[i], pid[j])] += 1; matched[m][(gid[i], fid)] = pid[j]
    for m in MODES:
        accs[m].append(acc[m])
        per_pred = collections.defaultdict(set); per_gt = collections.defaultdict(set)
        for (g, p), n in pairs[m].items():
            if n >= 10: per_pred[p].add(g); per_gt[g].add(p)
        extra[m]["false_merge_ids"] += sum(len(v) >= 2 for v in per_pred.values())
        for p, v in per_pred.items():
            if len(v) >= 2:
                DETAIL[m].append(("merge", seq["split"] + "/" + seq["name"], int(p), sorted(int(g) for g in v), {int(g): pairs[m][(g, p)] for g in v}))
        extra[m]["fragmented_people"] += sum(len(v) >= 2 for v in per_gt.values())
        extra[m]["extra_ids_per_person"] += sum(len(v) - 1 for v in per_gt.values())
        for tid, prev, nxt in E.gap_events(seq, 26):
            b = next((matched[m][(tid, f)] for f in range(prev, max(0, prev-25), -1) if (tid, f) in matched[m]), None)
            a = next((matched[m][(tid, f)] for f in range(nxt, nxt+50) if (tid, f) in matched[m]), None)
            res = "not_detected" if b is None or a is None else ("same_id" if a == b else "new_id")
            extra[m]["reentry_" + res] += 1
            DETAIL[m].append(("reentry", seq["split"] + "/" + seq["name"], int(tid), nxt - prev, res))
    names.append(seq["split"] + seq["name"])
    print("done", seq["split"], seq["name"], flush=True)
mh = mm.metrics.create(); out = {}
for m in MODES:
    o = mh.compute_many(accs[m], names=names, metrics=["idf1", "mota", "num_switches"], generate_overall=True).loc["OVERALL"].to_dict()
    o.update(extra[m]); o["ms_per_frame"] = timing[m] / nf * 1000; out[m] = o
    print("RESULT", m, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items()}, flush=True)
json.dump(DETAIL, open(os.path.join(SCR, "eval_sys2_detail.json"), "w"), indent=1, default=int)
