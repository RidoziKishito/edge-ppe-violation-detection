import sys, os, json
SCR = sys.argv[1]; sys.path.insert(0, SCR)
import eval_reid_cmot as E
from person_reid import IdentityManager, build_embedder
from person_tracker import PersonTracker
import numpy as np
from ultralytics import YOLO

THRS = [float(t) for t in sys.argv[4].split(",")]
osnet = build_embedder()
orig_im = E.IdentityManager
results = {}
for thr in THRS:
    E.IdentityManager = lambda emb, memory_updates, _t=thr: orig_im(emb, match_thresh=_t if emb is osnet else None, memory_updates=memory_updates)
    overall, per_seq, reentry = E.part_b(E.sequences(), YOLO(sys.argv[3]), osnet)
    results[thr] = dict(overall=overall["bytetrack+osnet"], reentry=reentry["bytetrack+osnet"])
    print("THR", thr, {k: round(v, 3) for k, v in overall["bytetrack+osnet"].items()}, flush=True)
json.dump(results, open(os.path.join(SCR, "eval_b_thr.json"), "w"), indent=1, default=float)
