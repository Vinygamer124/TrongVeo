"""Đo 1 file ONNX trong tiến trình riêng, mô phỏng thiết bị yếu."""
import json, sys, time
import numpy as np, onnxruntime as ort

path, threads, tile = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
x = {s.get_inputs()[0].name: np.random.rand(1, 3, tile, tile).astype(np.float32)}
s.run(None, x)
t = []
for _ in range(3):
    a = time.perf_counter(); s.run(None, x); t.append(time.perf_counter() - a)
print(json.dumps({"sec": float(np.median(t)), "ram_mb": int(next(l for l in open("/proc/self/status") if l.startswith("VmHWM")).split()[1]) / 1024}))
