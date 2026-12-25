"""Detection latency of six person-detector configs on one Kaggle T4, run one after another.

Same sampled frames for every config: every 10th frame of each CMOT video that has
annotated people. Decoding is excluded; each timed call includes Ultralytics
pre-processing, inference and NMS, with CUDA synchronisation around it.
"""
import glob, json, os, subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.56"], check=True)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import cv2, numpy as np, torch
from ultralytics import YOLO

hits = glob.glob("/kaggle/input/**/code/eval_det.py", recursive=True)
code = os.path.dirname(hits[0]); cmot = os.path.join(os.path.dirname(code), "CMOT")
videos = []
for split, folder in (("test", "CMOT-test"), ("train", "CMOT-train"), ("val", "CMOT-val")):
    for gt in sorted(glob.glob(f"{cmot}/annotations/{folder}/*/gt.txt")):
        a = np.loadtxt(gt, delimiter=",", ndmin=2)
        if np.isin(a[:, 7], (1, 2)).any():
            v = f"{cmot}/videos/{split}/{os.path.basename(os.path.dirname(gt))}.mp4"
            if os.path.exists(v):
                videos.append(v)
print("videos with people:", len(videos), flush=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], capture_output=True, text=True).stdout, flush=True)
print("torch", torch.__version__, "cuda", torch.version.cuda, flush=True)

weights = {"yolo11n": "yolo11n.pt", "yolo11s": os.path.join(code, "dl_yolo", "yolo11s.pt"), "yolo11m": os.path.join(code, "dl_yolo", "yolo11m.pt")}
configs = [(m, s, h) for h in (False, True) for m in ("yolo11n", "yolo11s", "yolo11m") for s in (640, 960)]
results = {}
for name, imgsz, half in configs:
    model = YOLO(weights[name])
    warm = cv2.VideoCapture(videos[0]); ok, f0 = warm.read()
    for _ in range(30):
        model(f0, verbose=False, conf=0.1, classes=[0], imgsz=imgsz, half=half)
    total, pre, inf, post = [], [], [], []
    for v in videos:
        cap = cv2.VideoCapture(v); fid = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            fid += 1
            if fid % 10:
                continue
            torch.cuda.synchronize(); t0 = time.perf_counter()
            r = model(frame, verbose=False, conf=0.1, classes=[0], imgsz=imgsz, half=half)[0]
            torch.cuda.synchronize(); total.append((time.perf_counter() - t0) * 1000)
            pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    t = np.array(total)
    key = f"{name}@{imgsz}/{'fp16' if half else 'fp32'}"
    results[key] = dict(frames=len(t), mean_ms=float(t.mean()), p50_ms=float(np.percentile(t, 50)), p95_ms=float(np.percentile(t, 95)),
                        preprocess_ms=float(np.mean(pre)), inference_ms=float(np.mean(inf)), postprocess_ms=float(np.mean(post)),
                        fps=float(1000 / t.mean()))
    print("TIMING", key, {k: round(v, 2) for k, v in results[key].items()}, flush=True)
    del model; torch.cuda.empty_cache()
os.makedirs("/kaggle/working/out", exist_ok=True)
json.dump(results, open("/kaggle/working/out/det_timing_t4.json", "w"), indent=1)
print("ALL DONE", flush=True)
