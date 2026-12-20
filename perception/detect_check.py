"""M1 / P2 — face-detection check on the 866 cropped DiffusionFER images.

Why: the DiffusionFER release we use is already face-cropped (224x224).
Before we train on these crops we verify that OpenFace's FaceDetector actually finds a face
in them, using the threshold 0.80 derived in Assignment 1 Task 1
(min TP confidence 0.907, max FP confidence 0.717).

Run:      python perception/detect_check.py
Reads:    data/splits.csv   (path relative to assignment1/), images in assignment1/data/df_cropped/...
Writes:   results/detect_check.json
          data/manifest_3class.csv  (path,label,split,det_score,face_found,n_faces_ge_thr)
          results/detect_misses.txt (paths of images with no detection >= threshold, if any)

Model:    openface-test FaceDetector, Alignment_RetinaFace.pth (from assignment0/weights)
Not used: the lab's numpy-frame patch (Lab 1 cell 3) is only needed for LIVE frames;
          here we pass file paths, which FaceDetector reads with cv2.imread.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from openface.face_detection import FaceDetector

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
WEIGHTS = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment0\weights\Alignment_RetinaFace.pth")
THRESHOLD = 0.80          # Assignment 1 Task 1 recommendation
CLASSES = ["happy", "neutral", "angry"]


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # openface's RetinaFace init hard-codes a relative load of ./weights/mobilenetV1X0.25_pretrain.tar
    # -> run from the directory that contains assignment0/weights/ (same trick as the Lab 1 notebook)
    os.chdir(WEIGHTS.parent.parent)
    det = FaceDetector(model_path=str(WEIGHTS), device=device)

    splits = pd.read_csv(ROOT / "data" / "splits.csv")
    rows, misses = [], []
    t0 = time.perf_counter()

    for i, r in splits.iterrows():
        img_path = A1 / str(r["path"])
        dets, _ = det.detect_faces(str(img_path))
        if dets is None or len(dets) == 0:
            score, n_ok = 0.0, 0
        else:
            scores = np.asarray(dets[:, 4], dtype=float)
            score = float(scores.max())
            n_ok = int((scores >= THRESHOLD).sum())
        found = bool(score >= THRESHOLD)
        rows.append({**r.to_dict(), "det_score": round(score, 4), "face_found": found, "n_faces_ge_thr": int(n_ok)})
        if not found:
            misses.append(str(r["path"]))
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(splits)}  ({time.perf_counter() - t0:.1f}s)", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "manifest_3class.csv", index=False)

    elapsed = time.perf_counter() - t0
    per_class = out.groupby("label")["face_found"].agg(["count", "sum", "mean"]).reindex(CLASSES)
    per_split = out.groupby("split")["face_found"].agg(["count", "sum", "mean"])
    overall = float(out["face_found"].mean())

    report = {
        "check": "OpenFace FaceDetector (RetinaFace MobileNet-0.25) on the 866 cropped DiffusionFER images",
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "perception/detect_check.py",
        "weights": str(WEIGHTS),
        "device": device,
        "threshold": THRESHOLD,
        "threshold_origin": "Assignment 1 Task 1 (min TP conf 0.907, max FP conf 0.717 -> 0.80)",
        "n_images": int(len(out)),
        "overall_detection_rate": round(overall, 4),
        "per_class": {c: {"n": int(per_class.loc[c, "count"]), "detected": int(per_class.loc[c, "sum"]),
                          "rate": round(float(per_class.loc[c, "mean"]), 4)} for c in CLASSES},
        "per_split": {s: {"n": int(per_split.loc[s, "count"]), "detected": int(per_split.loc[s, "sum"]),
                          "rate": round(float(per_split.loc[s, "mean"]), 4)} for s in per_split.index},
        "score_distribution": {
            "min": float(out["det_score"].min()), "p05": float(out["det_score"].quantile(0.05)),
            "median": float(out["det_score"].median()), "max": float(out["det_score"].max()),
        },
        "n_images_with_multiple_faces_ge_thr": int((out["n_faces_ge_thr"] > 1).sum()),
        "n_misses": len(misses),
        "misses": misses,
        "decision_rule": "if overall detection rate >= 95 % -> use the released crops directly as model input",
        "decision": "USE_RELEASED_CROPS" if overall >= 0.95 else "REVIEW_MISSES",
        "elapsed_sec": round(elapsed, 1),
    }
    (ROOT / "results" / "detect_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (ROOT / "results" / "detect_misses.txt").write_text("\n".join(misses), encoding="utf-8")

    print(f"\noverall detection rate @ {THRESHOLD}: {overall * 100:.2f} %  ({(overall * len(out)):.0f}/{len(out)})")
    print(per_class.round(3).to_string())
    print(per_split.round(3).to_string())
    print("score min/p05/median/max:", {k: round(v, 3) for k, v in report["score_distribution"].items()})
    print("multi-face images:", report["n_images_with_multiple_faces_ge_thr"], "| misses:", len(misses))
    print("decision:", report["decision"], f"| elapsed {elapsed:.1f}s")
    print("wrote:", ROOT / "results" / "detect_check.json")
    print("wrote:", ROOT / "data" / "manifest_3class.csv")


if __name__ == "__main__":
    main()
