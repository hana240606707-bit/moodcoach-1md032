"""A2 / P7 — In-domain stress test (Metric 5).

Two modes:

1) DEFAULT (no --clips-dir): **degradation proxy** on the 129 held-out test images.
   The frozen main model (checkpoints/final_3class.pt) is re-scored under webcam-like
   degradations (low light, blur, JPEG, downscale, rotation, mixed). No human subjects.
   -> results/degradation_stress.json  +  results/degradation_stress.png

2) --clips-dir <folder>: the pre-registered Metric 5 harness on real webcam clips.
   Files must be named  <label>_<condition>_<anything>.(mp4|avi|jpg|png)  with label in {happy,neutral,angry}.
   For each clip: sample up to --frames frames (0.5 s apart for videos), classify each frame with the
   frozen model (the clip is assumed face-filled; no detector), clip prediction = majority vote.
   -> results/instress_recall.json  (per-class recall + confusion; agreement/coding is manual, see protocol)

Usage:
    python perception/stress_test.py
    python perception/stress_test.py --clips-dir C:\\...\\clips
"""
from __future__ import annotations

import argparse
import io
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CKPT = ROOT / "checkpoints" / "final_3class.pt"
CLASSES = ["happy", "neutral", "angry"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CONDITIONS = ["clean", "low_light", "blur", "jpeg", "downscale", "rotate", "mixed"]


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    return model, tf, device


def degrade(img: Image.Image, name: str) -> Image.Image:
    if name == "clean":
        return img
    if name == "low_light":
        return ImageEnhance.Brightness(img).enhance(0.4)
    if name == "blur":
        return img.filter(ImageFilter.GaussianBlur(2.5))
    if name == "jpeg":
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=20); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if name == "downscale":
        return img.resize((64, 64), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
    if name == "rotate":
        return img.rotate(20, resample=Image.BILINEAR)
    if name == "mixed":
        return degrade(degrade(degrade(img, "low_light"), "blur"), "downscale")
    raise ValueError(name)


@torch.inference_mode()
def predict_probs(model, tf, imgs: list[Image.Image], device, bs=32):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([tf(im) for im in imgs[i:i + bs]]).to(device)
        out.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out, 0)


def metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return {"accuracy": round(float((np.asarray(y_true) == np.asarray(y_pred)).mean()), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "per_class": {c: {"recall": round(float(r[i]), 4), "precision": round(float(p[i]), 4),
                              "support": int(s[i])} for i, c in enumerate(CLASSES)},
            "confusion_matrix": cm.astype(int).tolist()}


# --------------------------------------------------------------------------- #
def run_degradation_proxy(model, tf, device) -> None:
    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    te = man[(man["split"] == "test") & man["face_found"].astype(bool)].reset_index(drop=True)
    y = te["label"].tolist()
    imgs = [Image.open(A1 / p).convert("RGB") for p in te["path"]]

    res = {}
    for cond in CONDITIONS:
        ims = [degrade(im, cond) for im in imgs]
        probs = predict_probs(model, tf, ims, device)
        pred = [CLASSES[i] for i in probs.argmax(1)]
        m = metrics(y, pred)
        m["mean_max_prob"] = round(float(probs.max(1).mean()), 4)
        res[cond] = m
        print(f"{cond:<10} acc {m['accuracy']:.3f} macroF1 {m['macro_f1']:.3f} recall " +
              " ".join(f"{c}:{m['per_class'][c]['recall']:.2f}" for c in CLASSES))

    out = {"kind": "degradation proxy on the 129 held-out test images (no human subjects)",
           "model": "checkpoints/final_3class.pt", "created": datetime.now().isoformat(timespec="seconds"),
           "script": "perception/stress_test.py", "n": len(te),
           "conditions": res,
           "note": "supplementary; the pre-registered Metric 5 (18 real webcam clips, 2 coders) is NOT replaced by this"}
    (ROOT / "results" / "degradation_stress.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(CONDITIONS)); w = 0.26
    for i, c in enumerate(CLASSES):
        vals = [res[cond]["per_class"][c]["recall"] for cond in CONDITIONS]
        ax.bar(x + (i - 1) * w, vals, width=w, label=c)
    ax.set_xticks(x); ax.set_xticklabels(CONDITIONS, rotation=20)
    ax.set_ylim(0, 1.05); ax.set_ylabel("recall"); ax.legend(frameon=False, ncol=3, fontsize=8)
    ax.set_title("Degradation proxy — per-class recall (frozen main model, test N=129)")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "degradation_stress.png", dpi=150); plt.close(fig)
    print("wrote results/degradation_stress.json + .png")


def run_clips(model, tf, device, folder: Path, frames_per_clip: int) -> None:
    import cv2
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in (".mp4", ".avi", ".mov", ".jpg", ".png")])
    y_true, y_pred, missing = [], [], []
    for f in files:
        lab = f.stem.split("_")[0]
        if lab not in CLASSES:
            missing.append(f.name); continue
        ims = []
        if f.suffix.lower() in (".jpg", ".png"):
            ims = [Image.open(f).convert("RGB")]
        else:
            cap = cv2.VideoCapture(str(f)); n = 0
            while len(ims) < frames_per_clip:
                ok, fr = cap.read()
                if not ok:
                    break
                if n % max(1, int(cap.get(cv2.CAP_PROP_FPS) or 30) // 2) == 0:   # ~2 frames/s
                    ims.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)))
                n += 1
            cap.release()
        if not ims:
            missing.append(f.name); continue
        probs = predict_probs(model, tf, ims, device).mean(0)
        y_true.append(lab); y_pred.append(CLASSES[int(probs.argmax())])
    if not y_true:
        raise SystemExit("no labelled clips found")
    m = metrics(y_true, y_pred)
    out = {"kind": "Metric 5 — webcam clips harness", "created": datetime.now().isoformat(timespec="seconds"),
           "script": "perception/stress_test.py", "n_clips": len(y_true), "frames_per_clip": frames_per_clip, **m,
           "skipped_files": missing,
           "note": "per-clip majority vote over sampled frames; coding agreement (κ) must be recorded separately"}
    (ROOT / "results" / "instress_recall.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_clips", "accuracy", "macro_f1")}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips-dir", default=None)
    ap.add_argument("--frames", type=int, default=5)
    a = ap.parse_args()
    model, tf, device = load_model()
    if a.clips_dir:
        run_clips(model, tf, device, Path(a.clips_dir), a.frames)
    else:
        run_degradation_proxy(model, tf, device)


if __name__ == "__main__":
    main()
