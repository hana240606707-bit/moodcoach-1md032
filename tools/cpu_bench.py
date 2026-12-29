"""S4.6 — CPU fallback benchmark: per-frame cost of the perception pipeline on CPU vs GPU,
and the implied share of one CPU core at 5 Hz / 25 Hz frame rate.

Runs the same operations as perception/live.py (FaceDetector + frozen ResNet-18) on 30 held-out test images.

Outputs: results/cpu_bench.json
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
W = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment0\weights")
sys.path.insert(0, str(ROOT / "perception"))
from live import _patch_openface, classify, load_classifier  # noqa: E402

N = 30


def bench(device: str):
    _patch_openface()
    cwd = os.getcwd(); os.chdir(W.parent)
    from openface.face_detection import FaceDetector
    det = FaceDetector(model_path=str(W / "Alignment_RetinaFace.pth"), device=device)
    os.chdir(cwd)
    model, tf, _ = load_classifier(device)

    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    te = man[(man["split"] == "test") & man["face_found"].astype(bool)].head(N).reset_index(drop=True)

    w_det, w_cls, c_tot = [], [], []
    for p in te["path"]:
        img = cv2.imread(str(A1 / p))
        c0 = time.process_time()
        t0 = time.perf_counter()
        dets, _ = det.detect_faces(img)
        t1 = time.perf_counter()
        if dets is not None and len(dets):
            d = dets[int(np.argmax(dets[:, 4]))]
            x1, y1, x2, y2 = map(int, d[:4]); h, w = img.shape[:2]
            crop = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            classify(model, tf, crop, device)
        t2 = time.perf_counter(); c1 = time.process_time()
        w_det.append((t1 - t0) * 1000); w_cls.append((t2 - t1) * 1000); c_tot.append((c1 - c0) * 1000)

    wall_frame = np.array(w_det) + np.array(w_cls)
    cpu_frame = np.array(c_tot)
    out = {"device": device, "n_frames": N,
           "wall_ms_per_frame_mean": round(float(wall_frame.mean()), 2),
           "wall_ms_detect_mean": round(float(np.mean(w_det)), 2),
           "wall_ms_classify_mean": round(float(np.mean(w_cls)), 2),
           "wall_fps_throughput": round(float(1000 / wall_frame.mean()), 1),
           "cpu_ms_per_frame_mean": round(float(cpu_frame.mean()), 2)}
    for fps in (5, 25):
        out[f"cpu_pct_of_one_core_at_{fps}Hz"] = round(float(cpu_frame.mean() * fps / 1000 * 100), 1)
    return out


def main() -> None:
    res = {"created": datetime.now().isoformat(timespec="seconds"), "script": "tools/cpu_bench.py",
           "note": "perception pipeline on 224x224-referenced test images (face crops); CPU time via time.process_time"}
    for dev in (["cpu", "cuda"] if __import__("torch").cuda.is_available() else ["cpu"]):
        res[dev] = bench(dev)
        print(dev, json.dumps(res[dev]))
    (ROOT / "results" / "cpu_bench.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("wrote results/cpu_bench.json")


if __name__ == "__main__":
    main()
