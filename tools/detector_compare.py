"""S4.5 — face-detector comparison on the 866 DiffusionFER crops: OpenFace RetinaFace vs OpenCV YuNet.

For both detectors: per-image max score, detection rate at several thresholds, latency statistics.
Outputs: results/detector_compare.json

Run: python tools/detector_compare.py
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
W = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment0\weights")
YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
THRESHOLDS = [0.5, 0.8, 0.9]


def main() -> None:
    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    paths = [str(A1 / p) for p in man["path"]]
    imgs = [cv2.imread(p) for p in paths]

    # ---- RetinaFace (OpenFace)
    os.chdir(W.parent)
    from openface.face_detection import FaceDetector
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rf = FaceDetector(model_path=str(W / "Alignment_RetinaFace.pth"), device=dev)
    os.chdir(ROOT)

    rf_scores, rf_t = [], []
    for i, im in enumerate(imgs):
        t0 = time.perf_counter()
        dets, _ = rf.detect_faces(paths[i])          # RetinaFace reads the file path
        rf_t.append((time.perf_counter() - t0) * 1000)
        rf_scores.append(float(np.max(dets[:, 4])) if dets is not None and len(dets) else 0.0)

    # ---- YuNet (OpenCV)
    ynet = cv2.FaceDetectorYN.create(str(YUNET), "", (224, 224), 0.01, 0.3, 100)
    yn_scores, yn_t = [], []
    for im in imgs:
        h, w = im.shape[:2]
        ynet.setInputSize((w, h))
        t0 = time.perf_counter()
        _, faces = ynet.detect(im)
        yn_t.append((time.perf_counter() - t0) * 1000)
        yn_scores.append(float(faces[:, -1].max()) if faces is not None and len(faces) else 0.0)

    rf_scores = np.array(rf_scores); yn_scores = np.array(yn_scores)

    def summarize(scores, t):
        return {"mean_ms": round(float(np.mean(t)), 2), "median_ms": round(float(np.median(t)), 2),
                "p95_ms": round(float(np.percentile(t, 95)), 2),
                "detection_rate": {str(th): round(float((scores >= th).mean()), 4) for th in THRESHOLDS},
                "mean_score": round(float(scores.mean()), 4), "min_score": round(float(scores.min()), 4)}

    # agreement at 0.80
    ag = float(((rf_scores >= 0.8) == (yn_scores >= 0.8)).mean())
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "tools/detector_compare.py",
           "n_images": len(imgs), "device": dev,
           "retinaface_openface": summarize(rf_scores, rf_t),
           "yunet_opencv": summarize(yn_scores, yn_t),
           "agreement_at_0.80": round(ag, 4),
           "retinaface_below_0.8": int((rf_scores < 0.8).sum()), "yunet_below_0.8": int((yn_scores < 0.8).sum()),
           "note": "latency measured on 224x224 crops; YuNet on CPU, RetinaFace on " + dev}
    (ROOT / "results" / "detector_compare.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
