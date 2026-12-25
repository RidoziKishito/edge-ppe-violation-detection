"""Time the full 4K pipeline with and without worker ReID on the same machine.

Usage: python bench_4k_reid.py <out_dir> <reps>
Runs edge_infer.run_pipeline with the deployed settings of Table 4.8.
"""
import builtins, csv, json, sys, time
from pathlib import Path

ROOT = Path("D:/UTE/TLCN/edge-ppe-violation-detection/edge-pipeline")
sys.path.insert(0, str(ROOT))
import edge_infer  # noqa: E402
import person_tracker  # noqa: E402

CKPT = Path("D:/UTE/TLCN/outputs/drive_upload/Checkpoints edge-ready (Dataset V6.11)")
PPE = CKPT / "01_E0_A1_baseline_sampling (RECOMMENDED)" / "best_fp32.onnx"
PERSON = CKPT / "person_detector" / "yolo11n.onnx"
SRC = ROOT / "media/videos/input/Projectv1/demo_video.mp4"
ZONES = ROOT / "configs/zones/input_0a53331ea6b639fdab06.json"

out_dir = Path(sys.argv[1]); reps = int(sys.argv[2])
out_dir.mkdir(parents=True, exist_ok=True)

marks = {}
_print = builtins.print
def tprint(*a, **k):
    s = " ".join(str(x) for x in a)
    if s.startswith("First detection complete"):
        marks["first"] = time.monotonic()
    if s.startswith("Output video saved"):
        marks["end"] = time.monotonic()
    _print(*a, **k)
edge_infer.print = tprint

track_times = []
_orig_update = person_tracker.PersonTracker.update
def timed_update(self, *a, **k):
    t = time.perf_counter(); r = _orig_update(self, *a, **k)
    track_times.append((time.perf_counter() - t) * 1000); return r
person_tracker.PersonTracker.update = timed_update

configs = [("bytetrack", dict(reid_enabled=False, enable_debug_video=True)),
           ("reid", dict(reid_enabled=True, enable_debug_video=True)),
           ("bytetrack_nodebug", dict(reid_enabled=False, enable_debug_video=False)),
           ("reid_nodebug", dict(reid_enabled=True, enable_debug_video=False))]
results = []
for rep in range(reps):
    for name, kw in configs:
        marks.clear(); track_times.clear()
        log_dir = out_dir / f"{name}_r{rep}"
        t0 = time.monotonic()
        edge_infer.run_pipeline(
            str(PPE), str(SRC), 0.40, 0.45, None, str(ZONES), 5,
            log_dir=str(log_dir), output_path=str(log_dir / "output.mp4"), headless=True,
            inference_interval=3, alert_cooldown=5.0, person_model_path=str(PERSON),
            person_conf_thres=0.20, render_max_width=1280, **kw)
        total = time.monotonic() - t0
        active = marks["end"] - marks["first"]
        frames = 235
        ev = list(csv.DictReader(open(log_dir / "events.csv", encoding="utf-8")))
        starts = [e for e in ev if (e.get("event_action") or "").upper() == "START"]
        ids = {e.get("track_id") for e in ev if e.get("track_id")}
        levels = {}
        for e in starts:
            lv = e.get("alert_level") or e.get("level") or ""
            levels[lv] = levels.get(lv, 0) + 1
        tt = sorted(track_times)
        res = dict(config=name, rep=rep, active_s=round(active, 2), active_fps=round((frames - 1) / active, 2),
                   total_s=round(total, 1), startup_s=round(total - active, 1), ticks=len(tt),
                   track_mean_ms=round(sum(tt) / len(tt), 2), track_p95_ms=round(tt[int(0.95 * (len(tt) - 1))], 2),
                   track_max_ms=round(tt[-1], 2), events=len(ev), start_alerts=len(starts), levels=levels,
                   event_track_ids=len(ids))
        _print("RESULT", json.dumps(res), flush=True)
        results.append(res)
json.dump(results, open(out_dir / "bench_4k_reid.json", "w"), indent=1)
