"""S2.4 — Error analysis on the test split + Grad-CAM examples (ResNet-18, last conv layer).

Reads results/test_predictions.csv (per-image main/base predictions, confidences).
Writes:
  results/error_analysis.json     error list, counts by (true->pred), mean confidence (errors vs correct)
  results/gradcam_examples.png    Grad-CAM overlays for up to 6 test images (errors first)
  results/error_examples.png      simple grid of the misclassified test images

Run: python perception/error_analysis.py
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CKPT = ROOT / "checkpoints" / "final_3class.pt"
CLASSES = ["happy", "neutral", "angry"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_model(device):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = resnet18(weights=None); m.fc = nn.Linear(m.fc.in_features, 3)
    m.load_state_dict(ck["state_dict"]); m.to(device).eval()
    return m


class GradCam:
    """Minimal Grad-CAM for ResNet-18 (target: layer4[-1] output)."""
    def __init__(self, model):
        self.model = model
        self.acts = None; self.grads = None
        self.h = model.layer4[-1].register_forward_hook(self._fw)
        self.hb = model.layer4[-1].register_full_backward_hook(self._bw)

    def _fw(self, mod, inp, out):
        self.acts = out.detach()

    def _bw(self, mod, gin, gout):
        self.grads = gout[0].detach()

    def __call__(self, x, cls):
        self.model.zero_grad()
        logits = self.model(x)
        logits[0, cls].backward()
        w = self.grads.mean((2, 3), keepdim=True)                       # GAP of gradients
        cam = F.relu((w * self.acts).sum(1, keepdim=True))             # (1,1,H,W)
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        return logits.detach(), cam


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tp = pd.read_csv(ROOT / "results" / "test_predictions.csv")
    err = tp[tp["main_pred"] != tp["label"]].copy()
    corr = tp[tp["main_pred"] == tp["label"]]
    berr = tp[tp["base_pred"] != tp["label"]]

    by_pair = Counter(zip(err["label"], err["main_pred"]))
    b_pair = Counter(zip(berr["label"], berr["base_pred"]))
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/error_analysis.py",
           "n_test": int(len(tp)), "main_errors": int(len(err)), "baseline_errors": int(len(berr)),
           "main_error_pairs": [{"true": k[0], "predicted": k[1], "n": v} for k, v in sorted(by_pair.items(), key=lambda kv: -kv[1])],
           "baseline_error_pairs": [{"true": k[0], "predicted": k[1], "n": v} for k, v in sorted(b_pair.items(), key=lambda kv: -kv[1])],
           "mean_conf_main_correct": round(float(corr["main_conf"].mean()), 4),
           "mean_conf_main_errors": round(float(err["main_conf"].mean()), 4) if len(err) else None,
           "main_error_list": err[["path", "label", "main_pred", "main_conf", "base_pred"]].to_dict(orient="records")}
    (ROOT / "results" / "error_analysis.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("main errors:", len(err), "| pairs:", dict(by_pair))
    print("baseline errors:", len(berr), "| pairs:", dict(b_pair))
    print("mean conf correct %.3f vs errors %s" % (out["mean_conf_main_correct"], out["mean_conf_main_errors"]))

    if len(err):
        n = min(6, len(err))
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.0))
        axes = np.atleast_1d(axes)
        for ax, (_, r) in zip(axes, err.head(n).iterrows()):
            ax.imshow(Image.open(A1 / r["path"]).convert("RGB")); ax.axis("off")
            ax.set_title(f"true {r['label']}\npred {r['main_pred']} ({r['main_conf']:.2f})", fontsize=8)
        fig.tight_layout(); fig.savefig(ROOT / "results" / "error_examples.png", dpi=150); plt.close(fig)

    # Grad-CAM: up to 4 errors + 2 correct (highest confidence)
    model = load_model(device)
    cam = GradCam(model)
    picks = [(r, "error") for _, r in err.head(4).iterrows()] + \
            [(r, "correct") for _, r in corr.sort_values("main_conf", ascending=False).head(2).iterrows()]
    fig, axes = plt.subplots(2, len(picks), figsize=(2.4 * len(picks), 5.0))
    for i, (r, kind) in enumerate(picks):
        img = Image.open(A1 / r["path"]).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        cls = CLASSES.index(r["main_pred"])
        logits, c = cam(x, cls)
        rgb = np.asarray(img.resize((224, 224)), dtype=np.float32) / 255.0
        heat = cv2.applyColorMap(np.uint8(255 * c), cv2.COLORMAP_JET)[:, :, ::-1].astype(np.float32) / 255.0
        over = np.clip(0.55 * rgb + 0.45 * heat, 0, 1)
        axes[0, i].imshow(rgb); axes[0, i].axis("off")
        axes[0, i].set_title(f"{kind}\ntrue {r['label']} → pred {r['main_pred']}", fontsize=8)
        axes[1, i].imshow(over); axes[1, i].axis("off")
        axes[1, i].set_title(f"Grad-CAM '{r['main_pred']}'", fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "gradcam_examples.png", dpi=150); plt.close(fig)
    print("wrote results/error_analysis.json, error_examples.png, gradcam_examples.png")


if __name__ == "__main__":
    main()
