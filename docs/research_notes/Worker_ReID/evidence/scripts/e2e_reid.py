import sys, time
import cv2, numpy as np
import onnxruntime as ort; ort.preload_dlls()
sys.path.insert(0, sys.argv[1])
from ultralytics import YOLO
from person_tracker import PersonTracker
from person_reid import IdentityManager, build_embedder, HistogramEmbedder

model = YOLO(sys.argv[2])
videos = sys.argv[3:]
def run(video, mode):
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 25
    im = None
    if mode == "osnet": im = IdentityManager(build_embedder(), memory_updates=int(120*fps))
    if mode == "hist": im = IdentityManager(HistogramEmbedder(), memory_updates=int(120*fps))
    tr = PersonTracker(track_high_thresh=0.2, track_low_thresh=0.1, new_track_thresh=0.2, identity_manager=im)
    ids, det_t, trk_t, n = set(), 0.0, 0.0, 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        t0 = time.perf_counter()
        r = model(frame, verbose=False, conf=0.1, classes=[0])[0]
        persons = [{"box": tuple(map(int, b.xyxy[0])), "conf": float(b.conf[0]), "class_name": "Person"} for b in r.boxes]
        t1 = time.perf_counter()
        res = tr.update(persons, frame)
        t2 = time.perf_counter()
        ids |= {a["track_id"] for a in res.active}
        det_t += t1 - t0; trk_t += t2 - t1; n += 1
    return n, len(ids), det_t / n * 1000, trk_t / n * 1000

for v in videos:
    for mode in ("off", "hist", "osnet"):
        n, k, d, t = run(v, mode)
        print(f"{v.split('/')[-1]:10s} {mode:6s} frames={n:4d} unique_ids={k:3d} detect={d:6.2f}ms track+reid={t:6.2f}ms", flush=True)
