"""Evaluate OSNet ReID on CMOT construction-site videos.

Part A: ReID capability on ground-truth boxes (no detector/tracker errors).
Part B: full system YOLO11n + ByteTrack (+hist / +OSNet ReID) vs CMOT GT.
"""
import configparser
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

ort.preload_dlls()
SCRATCH, EDGE, YOLO_PT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(SCRATCH, "pylib"))
sys.path.insert(0, EDGE)
if not hasattr(np, "asfarray"):
    np.asfarray = lambda a, dtype=float: np.asarray(a, dtype=dtype)  # motmetrics 1.4 + numpy 2
import motmetrics as mm  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from person_reid import HistogramEmbedder, IdentityManager, build_embedder  # noqa: E402
from person_tracker import PersonTracker  # noqa: E402

ROOT = "D:/UTE/TLCN/Dataset/CMOT"
PERSON_CLASSES = (1, 2)  # people-helmet, people-no-helmet
SAMPLE_EVERY = 5
MIN_H = 48


def sequences():
    out = []
    for split, folder in (("test", "CMOT-test"), ("train", "CMOT-train"), ("val", "CMOT-val")):
        for gt_path in sorted(glob.glob(f"{ROOT}/annotations/{folder}/*/gt.txt")):
            name = os.path.basename(os.path.dirname(gt_path))
            video = f"{ROOT}/videos/{split}/{name}.mp4"
            if not os.path.exists(video):
                continue
            ini = configparser.ConfigParser()
            ini.read(os.path.join(os.path.dirname(gt_path), "seqinfo.ini"))
            gt = np.loadtxt(gt_path, delimiter=",", ndmin=2)
            gt = gt[np.isin(gt[:, 7], PERSON_CLASSES)]
            if not len(gt):
                continue
            out.append(dict(split=split, name=name, video=video, gt=gt,
                            gt_w=int(ini["Sequence"]["imWidth"]),
                            gt_h=int(ini["Sequence"]["imHeight"])))
    return out


def gt_by_frame(seq, vw, vh):
    sx, sy = vw / seq["gt_w"], vh / seq["gt_h"]
    frames = {}
    for f, tid, x, y, w, h, *_ in seq["gt"]:
        frames.setdefault(int(f), []).append(
            (int(tid), (x * sx, y * sy, (x + w) * sx, (y + h) * sy)))
    return frames


def gap_events(seq, min_gap):
    events = []
    for tid in np.unique(seq["gt"][:, 1]):
        f = np.sort(seq["gt"][seq["gt"][:, 1] == tid, 0].astype(int))
        for prev, nxt in zip(f[:-1], f[1:]):
            if nxt - prev >= min_gap:
                events.append((int(tid), int(prev), int(nxt)))
    return events


def good_box(box, vw, vh):
    x1, y1, x2, y2 = box
    m = 0.02
    return (y2 - y1) >= MIN_H and x1 > vw * m and y1 > vh * m and x2 < vw * (1 - m) and y2 < vh * (1 - m)


# ----------------------------------------------------------------- Part A
def part_a(seqs, embedders):
    records = {k: [] for k in embedders}  # (seq, tid, frame, feat)
    for seq in seqs:
        cap = cv2.VideoCapture(seq["video"])
        vw, vh = int(cap.get(3)), int(cap.get(4))
        gtf = gt_by_frame(seq, vw, vh)
        fid = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fid += 1
            if fid % SAMPLE_EVERY:
                continue
            items = [(t, b) for t, b in gtf.get(fid, []) if good_box(b, vw, vh)]
            if not items:
                continue
            for key, emb in embedders.items():
                feats = emb(frame, [b for _, b in items])
                for (t, _), ft in zip(items, feats):
                    if ft is not None:
                        records[key].append((seq["split"] + "/" + seq["name"], t, fid, ft))
    return records


def roc_stats(pos, neg, thr):
    pos, neg = np.asarray(pos), np.asarray(neg)
    scores = np.concatenate([pos, neg]); labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores); labels = labels[order]; s = scores[order]
    tp = np.cumsum(labels); fp = np.cumsum(1 - labels)
    tpr, fpr = tp / len(pos), fp / len(neg)
    auc = float(np.trapezoid(tpr, fpr))
    def tpr_at(f):
        idx = np.searchsorted(fpr, f, side="right") - 1
        return float(tpr[max(idx, 0)]), float(s[max(idx, 0)])
    eer_idx = np.argmin(np.abs((1 - tpr) - fpr))
    return dict(
        auc=auc,
        tpr_at_fpr1=tpr_at(0.01), tpr_at_fpr5=tpr_at(0.05),
        eer=float(fpr[eer_idx]), eer_thr=float(s[eer_idx]),
        at_default=dict(thr=thr, tpr=float((pos >= thr).mean()), fpr=float((neg >= thr).mean())),
        pos_mean=float(pos.mean()), neg_mean=float(neg.mean()),
        n_pos=len(pos), n_neg=len(neg),
    )


def analyse_a(records, thr, min_dt=50):
    by_seq = {}
    for s, t, f, ft in records:
        by_seq.setdefault(s, []).append((t, f, ft))
    pos, neg = [], []
    r1_hit = r1_total = 0
    accept_ok = accept_wrong = reject = 0
    rng = np.random.default_rng(0)
    for s, items in by_seq.items():
        ids = np.array([t for t, _, _ in items]); fr = np.array([f for _, f, _ in items])
        F = np.stack([ft for _, _, ft in items]); sim = F @ F.T
        n = len(items)
        iu, ju = np.triu_indices(n, 1)
        same = ids[iu] == ids[ju]
        far = np.abs(fr[iu] - fr[ju]) >= min_dt
        pos.extend(sim[iu, ju][same & far]); neg.extend(sim[iu, ju][~same])
        # identity-level retrieval mirroring the system (max over a 12-crop bank)
        uniq = np.unique(ids)
        if len(uniq) < 2:
            continue
        for i in range(n):
            scores = {}
            for u in uniq:
                if u == ids[i]:
                    mask = (ids == u) & (np.abs(fr - fr[i]) >= min_dt)
                else:
                    mask = ids == u
                idx = np.flatnonzero(mask)
                if not len(idx):
                    continue
                if len(idx) > 12:
                    idx = rng.choice(idx, 12, replace=False)
                scores[u] = sim[i, idx].max()
            if ids[i] not in scores or len(scores) < 2:
                continue
            best = max(scores, key=scores.get)
            r1_total += 1; r1_hit += best == ids[i]
            if scores[best] >= thr:
                if best == ids[i]:
                    accept_ok += 1
                else:
                    accept_wrong += 1
            else:
                reject += 1
    st = roc_stats(pos, neg, thr)
    st.update(rank1=r1_hit / max(1, r1_total), n_queries=r1_total,
              system_like=dict(correct_reuse=accept_ok / max(1, r1_total),
                               wrong_reuse=accept_wrong / max(1, r1_total),
                               new_id=reject / max(1, r1_total)))
    return st


def gap_retrieval(records, seqs, thr, min_gap=26):
    """Real re-appearances in GT: bank = crops before the gap, query = first crops after."""
    by_seq = {}
    for s, t, f, ft in records:
        by_seq.setdefault(s, []).append((t, f, ft))
    out = []
    for seq in seqs:
        key = seq["split"] + "/" + seq["name"]
        items = by_seq.get(key, [])
        for tid, prev, nxt in gap_events(seq, min_gap):
            bank = {}
            for t, f, ft in items:
                if f <= prev:
                    bank.setdefault(t, []).append(ft)
            query = [ft for t, f, ft in items if t == tid and nxt <= f < nxt + 50][:3]
            if tid not in bank or not query:
                out.append(dict(seq=key, tid=tid, gap=nxt - prev, result="no_good_crop"))
                continue
            q = np.mean(query, axis=0); q /= np.linalg.norm(q)
            scores = {t: float(np.max(np.stack(v[-12:]) @ q)) for t, v in bank.items()}
            best = max(scores, key=scores.get)
            res = ("correct" if best == tid else "wrong_person") if scores[best] >= thr else "new_id"
            out.append(dict(seq=key, tid=tid, gap=nxt - prev, result=res,
                            score_true=round(scores[tid], 3), best=int(best),
                            score_best=round(scores[best], 3), n_candidates=len(scores)))
    return out


# ----------------------------------------------------------------- Part B
def part_b(seqs, model, osnet):
    modes = ("bytetrack", "bytetrack+hist", "bytetrack+osnet")
    summary = {m: [] for m in modes}
    reentry = {m: [] for m in modes}
    timing = {m: 0.0 for m in modes}; n_frames = 0
    for seq in seqs:
        cap = cv2.VideoCapture(seq["video"])
        vw, vh = int(cap.get(3)), int(cap.get(4)); fps = cap.get(5) or 25
        gtf = gt_by_frame(seq, vw, vh)
        mem = int(120 * fps)
        trackers = {
            "bytetrack": PersonTracker(0.2, 0.1, 0.2),
            "bytetrack+hist": PersonTracker(0.2, 0.1, 0.2, identity_manager=IdentityManager(HistogramEmbedder(), memory_updates=mem)),
            "bytetrack+osnet": PersonTracker(0.2, 0.1, 0.2, identity_manager=IdentityManager(osnet, memory_updates=mem)),
        }
        accs = {m: mm.MOTAccumulator(auto_id=True) for m in modes}
        matched = {m: {} for m in modes}  # (gt_id, frame) -> pred id
        fid = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fid += 1; n_frames += 1
            r = model(frame, verbose=False, conf=0.1, classes=[0])[0]
            persons = [{"box": tuple(map(int, b.xyxy[0])), "conf": float(b.conf[0]), "class_name": "Person"} for b in r.boxes]
            gts = gtf.get(fid, [])
            gt_ids = [t for t, _ in gts]
            gt_boxes = np.array([[b[0], b[1], b[2] - b[0], b[3] - b[1]] for _, b in gts]).reshape(-1, 4)
            for m in modes:
                t0 = time.perf_counter()
                res = trackers[m].update(persons, frame)
                timing[m] += time.perf_counter() - t0
                p_ids = [a["track_id"] for a in res.active]
                p_boxes = np.array([[a["box"][0], a["box"][1], a["box"][2] - a["box"][0], a["box"][3] - a["box"][1]] for a in res.active]).reshape(-1, 4)
                dist = mm.distances.iou_matrix(gt_boxes, p_boxes, max_iou=0.5)
                accs[m].update(gt_ids, p_ids, dist)
                # record GT->pred matches for this frame
                for g, row in zip(gt_ids, dist):
                    if len(row) and np.nanmin(np.where(np.isnan(row), np.inf, row)) < 1:
                        matched[m][(g, fid)] = p_ids[int(np.nanargmin(np.where(np.isnan(row), np.inf, row)))]
        mh = mm.metrics.create()
        for m in modes:
            s = mh.compute(accs[m], metrics=["idf1", "mota", "num_switches", "num_unique_objects", "recall", "precision"], name=seq["name"])
            row = s.iloc[0].to_dict()
            row["pred_ids"] = len({v for v in matched[m].values()})
            row["seq"] = seq["split"] + "/" + seq["name"]
            summary[m].append(row)
            for tid, prev, nxt in gap_events(seq, 26):
                before = next((matched[m][(tid, f)] for f in range(prev, max(0, prev - 25), -1) if (tid, f) in matched[m]), None)
                after = next((matched[m][(tid, f)] for f in range(nxt, nxt + 50) if (tid, f) in matched[m]), None)
                if before is None or after is None:
                    res = "not_detected"
                else:
                    res = "same_id" if before == after else "new_or_other_id"
                reentry[m].append(dict(seq=seq["split"] + "/" + seq["name"], tid=tid, gap=nxt - prev, result=res))
        # overall metrics over all frames
        summary.setdefault("_accs", {}).setdefault(seq["name"] + seq["split"], accs)
        print(f"done {seq['split']}/{seq['name']}", flush=True)
    mh = mm.metrics.create()
    overall = {}
    for m in modes:
        accs = [v[m] for v in summary["_accs"].values()]
        names = list(summary["_accs"].keys())
        s = mh.compute_many(accs, names=names, metrics=["idf1", "mota", "num_switches", "num_unique_objects", "idp", "idr"], generate_overall=True)
        o = s.loc["OVERALL"].to_dict()
        o["pred_ids_total"] = sum(r["pred_ids"] for r in summary[m])
        o["ms_per_frame_tracking"] = timing[m] / n_frames * 1000
        overall[m] = o
    del summary["_accs"]
    return overall, summary, reentry


def main():
    seqs = sequences()
    print("sequences with people:", len(seqs), flush=True)
    osnet = build_embedder()
    hist = HistogramEmbedder()
    result = {}
    t = time.time()
    records = part_a(seqs, {"osnet": osnet, "hist": hist})
    result["A"] = {
        "osnet": analyse_a(records["osnet"], 0.60),
        "hist": analyse_a(records["hist"], 0.80),
        "crops": {k: len(v) for k, v in records.items()},
        "ids": len({(s, t) for s, t, _, _ in records["osnet"]}),
    }
    result["A_gaps"] = {
        "osnet": gap_retrieval(records["osnet"], seqs, 0.60),
        "hist": gap_retrieval(records["hist"], seqs, 0.80),
    }
    print(f"Part A done in {time.time() - t:.0f}s", flush=True)
    json.dump(result, open(os.path.join(SCRATCH, "eval_A.json"), "w"), indent=1, default=float)
    model = YOLO(YOLO_PT)
    overall, per_seq, reentry = part_b(seqs, model, osnet)
    result["B_overall"] = overall; result["B_per_seq"] = per_seq; result["B_reentry"] = reentry
    json.dump(result, open(os.path.join(SCRATCH, "eval_all.json"), "w"), indent=1, default=float)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
