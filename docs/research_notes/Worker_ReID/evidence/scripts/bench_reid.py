import sys, time
import numpy as np
sys.path.insert(0, "edge-pipeline")
import onnxruntime as ort; ort.preload_dlls()
from person_reid import build_embedder, HistogramEmbedder

frame = (np.random.rand(1080, 1920, 3) * 255).astype(np.uint8)
def bench(fn, n=200):
    for _ in range(10): fn()
    t = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t) / n * 1000

emb = build_embedder()
print("embedder:", emb.name, "providers:", emb.session.get_providers())
for k in (1, 5, 10):
    boxes = [(100 + 150*i, 200, 220 + 150*i, 600) for i in range(k)]
    print(f"OSNet  default-provider, {k:2d} crops: {bench(lambda: emb(frame, boxes)):6.2f} ms")
cpu = type(emb).__new__(type(emb)); cpu.__dict__.update(emb.__dict__)
cpu.session = ort.InferenceSession(str(__import__('person_reid').DEFAULT_REID_MODEL_PATH), providers=["CPUExecutionProvider"])
for k in (1, 5, 10):
    boxes = [(100 + 150*i, 200, 220 + 150*i, 600) for i in range(k)]
    print(f"OSNet  CPU-only,         {k:2d} crops: {bench(lambda: cpu(frame, boxes)):6.2f} ms")
h = HistogramEmbedder()
boxes = [(100 + 150*i, 200, 220 + 150*i, 600) for i in range(5)]
print(f"HSV histogram,           5 crops: {bench(lambda: h(frame, boxes)):6.2f} ms")
