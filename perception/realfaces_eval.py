"""A2 / Metric 5 (amended) — cross-dataset real-face validation + degradation severity grid.

Data: FER-2013 official test split (7,178 images, 48x48 grayscale) from the Hugging Face mirror
      `Jeneral/fer-2013` (test.pt; img_bytes + labels). We keep the 3 classes happy / neutral / angry
      -> 3,965 images.  No human subjects; no consent needed (public research dataset).

Analyses (frozen models from the DiffusionFER experiments — nothing is trained on FER-2013):
  1) zero-shot evaluation of the main model (ResNet-18) and the baseline (DINOv3 frozen + LogReg)
     on the 3-class FER-2013 test subset: accuracy, balanced accuracy, macro-F1, per-class P/R, CM.
  2) severity grid (ImageNet-C style, 6 corruptions x 5 severities) on a balanced 900-image sample
     (300 / class, seed 42): accuracy / macro-F1 / per-class recall vs severity.

Run:     python perception/realfaces_eval.py
Writes:  results/realfaces_zeroshot.json
         results/realfaces_severity.json
         results/cm_realfaces_main.png
         results/realfaces_severity.png
"""
from __future__ import annotations

import io
import json
import pickle
import random
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "final_3class.pt"
DINO_FEATS = ROOT / "results" / "dino_vits16plus_feats.npy"
CLASSES = ["happy", "neutral", "angry"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SEED = 42
SEV_LEVELS = [1, 2, 3, 4, 5]
CORRUPTIONS = ["brightness", "blur", "jpeg", "downscale", "rotate", "noise"]


def load_fer_test():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("Jeneral/fer-2013", "test.pt", repo_type="dataset")
    with open(p, "rb") as f:
        ex = pickle.load(f)
    imgs, labels = [], []
    for e in ex:
        lab = e["labels"]
        if isinstance(lab, int):                       # ClassLabel index order on the HF card
            lab = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"][lab]
        if lab in CLASSES:
            imgs.append(Image.open(io.BytesIO(e["img_bytes"])).convert("RGB"))
            labels.append(lab)
    return imgs, labels


def metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    return {"accuracy": round(float((yt == yp).mean()), 4),
            "balanced_accuracy": round(float(np.mean([r[i] for i in range(3)])), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                              "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(CLASSES)},
            "confusion_matrix": cm.astype(int).tolist()}


@torch.inference_mode()
def predict_main(model, tf, imgs, device, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([tf(im) for im in imgs[i:i + bs]]).to(device)
        out.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(out)


@torch.inference_mode()
def dino_features(imgs, device, bs=32):
    from transformers import AutoImageProcessor, AutoModel
    name = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
    proc = AutoImageProcessor.from_pretrained(name)
    m = AutoModel.from_pretrained(name).to(device).eval()
    feats = []
    for i in range(0, len(imgs), bs):
        inp = proc(images=imgs[i:i + bs], return_tensors="pt")
        inp = {k: v.to(device) for k, v in inp.items()}
        o = m(**inp)
        f = o.pooler_output if getattr(o, "pooler_output", None) is not None else o.last_hidden_state[:, 0]
        feats.append(f.float().cpu().numpy())
    return np.concatenate(feats, 0)


def corrupt(img: Image.Image, name: str, sev: int) -> Image.Image:
    """img is a 224x224 PIL RGB image (what the model sees)."""
    s = float(sev)
    if name == "brightness":
        return ImageEnhance.Brightness(img).enhance(max(0.05, 1.0 - 0.15 * s))
    if name == "blur":
        return img.filter(ImageFilter.GaussianBlur(0.6 * s))
    if name == "jpeg":
        buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(100 - 18 * s)); buf.seek(0)
        return Image.open(buf).convert("RGB")
    if name == "downscale":
        f = max(0.05, 1.0 - 0.15 * s)
        w = max(8, int(224 * f))
        return img.resize((w, w), Image.BILINEAR).resize((224, 224), Image.BILINEAR)
    if name == "rotate":
        return img.rotate(3 * s, resample=Image.BILINEAR)
    if name == "noise":
        a = np.asarray(img, dtype=np.float32) / 255.0
        rng = np.random.default_rng(SEED + sev)
        a = np.clip(a + rng.normal(0, 0.04 * s, a.shape).astype(np.float32), 0, 1)
        return Image.fromarray((a * 255).astype(np.uint8))
    raise ValueError(name)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

    print("loading FER-2013 test (HF Jeneral/fer-2013, 3-class subset) ...", flush=True)
    imgs48, labels = load_fer_test()
    print("images:", len(imgs48), {c: labels.count(c) for c in CLASSES})

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = resnet18(weights=None); model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    tf224 = transforms.Resize((224, 224))

    # ---------------- 1) zero-shot ----------------
    pm = predict_main(model, tf, imgs48, device)
    y_main = [CLASSES[i] for i in pm]
    m_main = metrics(labels, y_main)

    # baseline: DINOv3 features + LogReg(C=0.01) fitted on the DiffusionFER train split
    import pandas as pd
    man_all = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    keep = man_all["face_found"].astype(bool).to_numpy()          # 866 -> 861 usable
    man = man_all[keep].reset_index(drop=True)
    Xd = np.load(DINO_FEATS)[keep]
    tr = (man["split"] == "train").to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))
    clf.fit(Xd[tr], man["label"].to_numpy()[tr])
    Xf = dino_features(imgs48, device)
    y_base = list(clf.predict(Xf))
    m_base = metrics(labels, y_base)

    zs = {"dataset": "FER-2013 official test split, 3-class subset (happy/neutral/angry)",
          "source": "Hugging Face mirror Jeneral/fer-2013 (test.pt)", "n": len(imgs48),
          "class_support": {c: labels.count(c) for c in CLASSES},
          "note": "zero-shot: models trained on DiffusionFER only; nothing trained on FER-2013",
          "created": datetime.now().isoformat(timespec="seconds"), "script": "perception/realfaces_eval.py",
          "main_resnet18_finetuned": m_main,
          "baseline_dinov3_frozen_logreg": m_base}
    (ROOT / "results" / "realfaces_zeroshot.json").write_text(json.dumps(zs, indent=2), encoding="utf-8")
    print("ZERO-SHOT FER-2013 (n=%d):" % len(imgs48))
    for nm, mm in [("main", m_main), ("base", m_base)]:
        print(f"  {nm}: acc {mm['accuracy']:.4f} bal {mm['balanced_accuracy']:.4f} macroF1 {mm['macro_f1']:.4f} | " +
              " ".join(f"{c}:{mm['per_class'][c]['recall']:.2f}" for c in CLASSES))

    # confusion figure for the main model
    cm = np.array(m_main["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.6, 4.0)); ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("FER-2013 zero-shot — main ResNet-18\n(macro-F1 %.3f)" % m_main["macro_f1"])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "cm_realfaces_main.png", dpi=150); plt.close(fig)

    # ---------------- 2) severity grid on a balanced 900-image sample ----------------
    rng = random.Random(SEED)
    idx = []
    for c in CLASSES:
        pool = [i for i, l in enumerate(labels) if l == c]
        idx += rng.sample(pool, 300)
    sub_imgs = [imgs48[i] for i in idx]; sub_y = [labels[i] for i in idx]

    grid = {"clean": {k: metrics(sub_y, [CLASSES[i] for i in predict_main(model, tf, sub_imgs, device)])[k]
                      for k in ("accuracy", "macro_f1", "per_class")}}

    def _per_class(m):
        return {c: m["per_class"][c]["recall"] for c in CLASSES}

    for cor in CORRUPTIONS:
        for sev in SEV_LEVELS:
            cimgs = [corrupt(tf224(im), cor, sev) for im in sub_imgs]
            pred_i = predict_main(model, tf, cimgs, device)
            m = metrics(sub_y, [CLASSES[i] for i in pred_i])
            grid.setdefault(cor, {})[str(sev)] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                                                  "recall": _per_class(m)}
        print(f"  {cor:11s} " + " ".join(f"{grid[cor][str(s)]['macro_f1']:.3f}" for s in SEV_LEVELS))

    sev_out = {"dataset": "FER-2013 3-class subset (balanced sample 300/class, n=900, seed 42)",
               "model": "checkpoints/final_3class.pt (frozen, zero-shot)", "created": datetime.now().isoformat(timespec="seconds"),
               "script": "perception/realfaces_eval.py", "severities": SEV_LEVELS, "results": grid}
    (ROOT / "results" / "realfaces_severity.json").write_text(json.dumps(sev_out, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for cor in CORRUPTIONS:
        ax.plot(SEV_LEVELS, [grid[cor][str(s)]["macro_f1"] for s in SEV_LEVELS], marker="o", label=cor)
    ax.axhline(grid["clean"]["macro_f1"], ls="--", color="gray", lw=1, label="clean (0.93)")
    ax.set_xlabel("severity"); ax.set_ylabel("macro-F1 (FER-2013, n=900)")
    ax.set_title("Real faces under webcam-like corruptions — main ResNet-18 (zero-shot)")
    ax.legend(fontsize=7, ncol=2, frameon=False); fig.tight_layout()
    fig.savefig(ROOT / "results" / "realfaces_severity.png", dpi=150); plt.close(fig)
    print("wrote results/realfaces_zeroshot.json, realfaces_severity.json (+ 2 figures)")


if __name__ == "__main__":
    main()
