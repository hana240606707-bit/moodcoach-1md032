"""S3.4 — face alignment with OpenFace LandmarkDetector (98 WFLW landmarks).

For each of the 861 usable DiffusionFER images:
  1) FaceDetector (RetinaFace, 0.80) -> best box
  2) LandmarkDetector (Landmark_98.pkl) -> 98 points
  3) similarity transform that puts the eye-line horizontal and the eye mid-point at the canvas centre
     (the eye distance is preserved -> no change of scale); warp to 224x224.
Outputs:
  data/aligned_224/<orig file name>.png
  data/aligned_manifest.csv   (orig_path, aligned_path, label, split, ok, angle_deg, eye_dist)
  results/alignment_examples.png  (before/after montage)

Run:  python perception/align.py [--limit N]
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
WEIGHTS = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment0\weights")
OUT_DIR = ROOT / "data" / "aligned_224"
L_EYE, R_EYE, NOSE = 60, 72, 54        # WFLW-98 indices (Lab 1 cell 52)
THRESHOLD = 0.80
CANVAS = 224
EYE_Y = 100.0
CX = CANVAS / 2.0


def align_one(det, lmk, img_path: str):
    dets, img_raw = det.detect_faces(img_path)
    if dets is None or len(dets) == 0:
        return None, None
    best = dets[int(np.argmax(dets[:, 4]))]
    if float(best[4]) < THRESHOLD:
        return None, None
    pts = lmk.detect_landmarks(img_raw, [best])[0].astype(np.float32)   # (98, 2)
    le, re = pts[L_EYE], pts[R_EYE]
    d = float(np.linalg.norm(re - le))
    if d < 5:
        return None, None
    angle = math.degrees(math.atan2(re[1] - le[1], re[0] - le[0]))
    src = np.float32([le, re, pts[NOSE]])
    mid = (le + re) / 2.0
    dst = np.float32([[CX - d / 2, EYE_Y], [CX + d / 2, EYE_Y],
                      [CX + (pts[NOSE][0] - mid[0]), EYE_Y + (pts[NOSE][1] - mid[1])]])
    M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if M is None:
        return None, None
    aligned = cv2.warpAffine(img_raw, M, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return aligned, {"angle_deg": round(angle, 2), "eye_dist": round(d, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    os.chdir(WEIGHTS.parent)                              # openface loads ./weights/... at init
    from openface.face_detection import FaceDetector
    from openface.landmark_detection import LandmarkDetector
    device = "cuda" if torch.cuda.is_available() else "cpu"
    det = FaceDetector(model_path=str(WEIGHTS / "Alignment_RetinaFace.pth"), device=device)
    lmk = LandmarkDetector(str(WEIGHTS / "Landmark_98.pkl"), device=device, device_ids=[0])
    os.chdir(ROOT)

    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)
    if a.limit:
        man = man.head(a.limit)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rows, ok = [], 0
    for i, r in man.iterrows():
        img_path = str(A1 / r["path"])
        aligned, info = align_one(det, lmk, img_path)
        out_name = Path(r["path"]).stem + ".png"
        out_path = OUT_DIR / out_name
        if aligned is None:
            rows.append({"orig_path": r["path"], "aligned_path": "", "label": r["label"], "split": r["split"],
                         "ok": False, "angle_deg": None, "eye_dist": None})
        else:
            cv2.imwrite(str(out_path), aligned)
            ok += 1
            rows.append({"orig_path": r["path"], "aligned_path": f"aligned_224/{out_name}", "label": r["label"],
                         "split": r["split"], "ok": True, **info})
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(man)} aligned_ok={ok}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "data" / "aligned_manifest.csv", index=False)
    print(f"aligned {ok}/{len(out)} | angle mean {out.loc[out.ok, 'angle_deg'].abs().mean():.1f} deg")

    # montage
    sample = out[out.ok].head(4)
    fig, axes = plt.subplots(2, len(sample), figsize=(2.3 * len(sample), 4.8))
    for j, (_, r) in enumerate(sample.iterrows()):
        axes[0, j].imshow(cv2.cvtColor(cv2.imread(str(A1 / r["orig_path"])), cv2.COLOR_BGR2RGB)); axes[0, j].axis("off")
        axes[0, j].set_title("original", fontsize=8)
        axes[1, j].imshow(cv2.cvtColor(cv2.imread(str(ROOT / "data" / r["aligned_path"])), cv2.COLOR_BGR2RGB)); axes[1, j].axis("off")
        axes[1, j].set_title(f"aligned ({r['angle_deg']:.0f} deg)", fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "alignment_examples.png", dpi=130); plt.close(fig)
    print("wrote data/aligned_manifest.csv, results/alignment_examples.png")


if __name__ == "__main__":
    main()
