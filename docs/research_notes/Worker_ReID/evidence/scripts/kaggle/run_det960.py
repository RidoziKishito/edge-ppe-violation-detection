"""Run the 960-pixel person-detector configs of the CMOT ReID study on 2x T4."""
import glob, os, shutil, subprocess, sys, time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics==8.4.56", "lap>=0.5.12", "onnxruntime"], check=True)

hits = glob.glob("/kaggle/input/**/code/eval_det.py", recursive=True)
assert hits, "dataset not mounted"
code = os.path.dirname(hits[0]); root = os.path.dirname(code)
cmot = os.path.join(root, "CMOT")
print("dataset root:", root, "| CMOT entries:", os.listdir(cmot), flush=True)
for sub in ("videos", "annotations"):
    p = os.path.join(cmot, sub)
    print(sub, sorted(os.listdir(p))[:5], flush=True)

run = "/kaggle/working/run"
shutil.copytree(code, run, dirs_exist_ok=True)
out = "/kaggle/working/out"; os.makedirs(out, exist_ok=True)
subprocess.run(["nvidia-smi"], check=False)

jobs = [("0", "yolo11s@960"), ("1", "yolo11m@960")]
procs = []
t0 = time.time()
for gpu, cfg in jobs:
    tag = cfg.replace("@", "_")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CMOT_ROOT=cmot, PYTHONUNBUFFERED="1")
    log = open(os.path.join(out, f"eval_det_{tag}.log"), "w")
    p = subprocess.Popen([sys.executable, os.path.join(run, "eval_det.py"), run, os.path.join(run, "edge-pipeline"), "x", cfg,
                          f"eval_det_{tag}.json"], cwd=run, env=env, stdout=log, stderr=subprocess.STDOUT)
    procs.append((cfg, tag, p, log))
for cfg, tag, p, log in procs:
    rc = p.wait(); log.close()
    src = os.path.join(run, f"eval_det_{tag}.json")
    if os.path.exists(src):
        shutil.copy(src, out)
    print(cfg, "exit", rc, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    print(open(os.path.join(out, f"eval_det_{tag}.log")).read()[-3000:], flush=True)
