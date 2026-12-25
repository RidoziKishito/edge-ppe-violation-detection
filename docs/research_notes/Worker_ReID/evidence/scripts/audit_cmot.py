"""Audit CMOT person annotations: alignment, missing labels, ID consistency, scene cuts."""
import json
import os
import sys

import cv2
import numpy as np

SCR = sys.argv[1]
sys.path.insert(0, SCR)
import eval_reid_cmot as E  # noqa: E402
from ultralytics import YOLO  # noqa: E402

STEP = 5


def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, float)[:, None]; b = np.asarray(b, float)[None]
    x1 = np.maximum(a[..., 0], b[..., 0]); y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2]); y2 = np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
    return inter / np.maximum(area(a) + area(b) - inter, 1e-6)


def all_gt(seq, vw, vh):
    """All annotated objects (people + machines) per frame, scaled."""
    import configparser, glob
    split = {"test": "CMOT-test", "train": "CMOT-train", "val": "CMOT-val"}[seq["split"]]
    a = np.loadtxt(f"{E.ROOT}/annotations/{split}/{seq['name']}/gt.txt", delimiter=",", ndmin=2)
    sx, sy = vw / seq["gt_w"], vh / seq["gt_h"]
    out = {}
    for f, tid, x, y, w, h, _, cls, *_ in a:
        out.setdefault(int(f), []).append((int(cls), (x * sx, y * sy, (x + w) * sx, (y + h) * sy)))
    return out


def id_checks(seq, vw, vh):
    sx, sy = vw / seq["gt_w"], vh / seq["gt_h"]
    g = seq["gt"]
    dup = 0
    keys = g[:, :2].astype(int)
    _, counts = np.unique(keys, axis=0, return_counts=True)
    dup = int((counts > 1).sum())
    jumps = []
    for tid in np.unique(g[:, 1]):
        t = g[g[:, 1] == tid]; t = t[np.argsort(t[:, 0])]
        for p, n in zip(t[:-1], t[1:]):
            if n[0] - p[0] != 1:
                continue
            cp = np.array([(p[2] + p[4] / 2) * sx, (p[3] + p[5] / 2) * sy])
            cn = np.array([(n[2] + n[4] / 2) * sx, (n[3] + n[5] / 2) * sy])
            h = max(p[5], n[5]) * sy
            ratio = (n[4] * n[5]) / max(p[4] * p[5], 1)
            if np.linalg.norm(cn - cp) > 0.5 * h or ratio > 2.5 or ratio < 0.4:
                jumps.append(dict(tid=int(tid), frame=int(n[0]), move_over_h=round(float(np.linalg.norm(cn - cp) / h), 2),
                                  area_ratio=round(float(ratio), 2)))
    return dup, jumps


def main():
    model = YOLO(sys.argv[3])
    report = []
    examples = []
    for seq in E.sequences():
        cap = cv2.VideoCapture(seq["video"])
        vw, vh = int(cap.get(3)), int(cap.get(4))
        gtp = E.gt_by_frame(seq, vw, vh)
        gta = all_gt(seq, vw, vh)
        frames, prev_small, cut_scores = {}, None, []
        fid = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            fid += 1
            small = cv2.cvtColor(cv2.resize(fr, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev_small is not None:
                cut_scores.append((fid, float(np.abs(small - prev_small).mean())))
            prev_small = small
            if fid % STEP == 0:
                frames[fid] = fr
        n_frames = fid
        # detections on sampled frames
        dets = {}
        for f, fr in frames.items():
            r = model(fr, verbose=False, conf=0.25, classes=[0])[0]
            dets[f] = [(tuple(map(float, b.xyxy[0])), float(b.conf[0])) for b in r.boxes]
        # alignment: recall of GT people by detections for frame offsets
        align = {}
        for off in (-3, -2, -1, 0, 1, 2, 3):
            hit = tot = 0; ious = []
            for f in frames:
                g = [b for _, b in gtp.get(f + off, [])]
                d = [b for b, c in dets[f] if c >= 0.25]
                if not g:
                    continue
                m = iou(g, d)
                best = m.max(1) if m.size else np.zeros(len(g))
                tot += len(g); hit += int((best >= 0.5).sum()); ious.extend(best.tolist())
            align[off] = (hit / max(tot, 1), float(np.median(ious)) if ious else 0.0)
        # missing annotations: confident person detections not covered by any GT object
        missing = 0; missing_frames = 0
        for f in frames:
            g_all = [b for _, b in gta.get(f, [])]
            bad = []
            for b, c in dets[f]:
                if c < 0.6 or (b[3] - b[1]) < 40:
                    continue
                if not g_all or iou([b], g_all).max() < 0.3:
                    bad.append((b, c))
            if bad:
                missing += len(bad); missing_frames += 1
                if len(examples) < 40:
                    examples.append((seq["split"] + "/" + seq["name"], f, bad, [b for _, b in gtp.get(f, [])]))
        dup, jumps = id_checks(seq, vw, vh)
        cuts = [f for f, s in cut_scores if s > 40]
        ids = np.unique(seq["gt"][:, 1])
        annotated_frames = len(np.unique(seq["gt"][:, 0]))
        report.append(dict(
            seq=seq["split"] + "/" + seq["name"], frames=n_frames, person_ids=len(ids),
            person_boxes=int(len(seq["gt"])), frames_with_people=annotated_frames,
            recall_off0=round(align[0][0], 3), median_iou_off0=round(align[0][1], 3),
            best_offset=max(align, key=lambda k: align[k][0]), recall_best=round(max(v[0] for v in align.values()), 3),
            missing_conf_people=missing, missing_frames=missing_frames, sampled_frames=len(frames),
            dup_id_in_frame=dup, id_jumps=len(jumps), id_jump_examples=jumps[:3], scene_cuts=cuts[:5],
        ))
        print(json.dumps(report[-1]), flush=True)
    json.dump(dict(report=report), open(os.path.join(SCR, "audit_cmot.json"), "w"), indent=1)
    # visual sheet of missing-annotation examples (red = detector person w/o GT, green = GT person)
    tiles = []
    seen = set()
    for key, f, bad, g in examples:
        if key in seen:
            continue
        seen.add(key)
        s = next(x for x in E.sequences() if x["split"] + "/" + x["name"] == key)
        cap = cv2.VideoCapture(s["video"]); cap.set(cv2.CAP_PROP_POS_FRAMES, f - 1); ok, fr = cap.read()
        for b in g:
            cv2.rectangle(fr, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 0), 3)
        for b, c in bad:
            cv2.rectangle(fr, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 0, 255), 3)
        fr = cv2.resize(fr, (640, int(640 * fr.shape[0] / fr.shape[1])))
        cv2.putText(fr, f"{key} f{f}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        tiles.append(fr)
        if len(tiles) == 6:
            break
    if tiles:
        h = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        cv2.imwrite(os.path.join(SCR, "cmot_missing_examples.jpg"), sheet)
    print("AUDIT DONE", flush=True)


if __name__ == "__main__":
    main()
