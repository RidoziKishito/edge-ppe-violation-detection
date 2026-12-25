import sys, time, collections
import numpy as np, onnxruntime as ort; ort.preload_dlls()
m = sys.argv[1]
x = {k: np.random.randn(k, 3, 256, 128).astype(np.float32) for k in range(1, 13)}
for name, opts in [("exhaustive(default)", {}), ("heuristic", {"cudnn_conv_algo_search": "HEURISTIC"})]:
    s = ort.InferenceSession(m, providers=[("CUDAExecutionProvider", opts), "CPUExecutionProvider"])
    first = []
    for k in range(1, 13):
        t = time.perf_counter(); s.run(None, {"images": x[k]}); first.append((time.perf_counter() - t) * 1000)
    steady = []
    for k in range(1, 13):
        t = time.perf_counter()
        for _ in range(20): s.run(None, {"images": x[k]})
        steady.append((time.perf_counter() - t) / 20 * 1000)
    print(name, "first-call ms per batch 1..12:", [round(v) for v in first])
    print(name, "steady ms     per batch 1..12:", [round(v, 1) for v in steady])
