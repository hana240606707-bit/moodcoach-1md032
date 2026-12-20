"""M1 / P4 — one-shot evaluation of the frozen models on the held-out split.

Usage (dry run on VAL — always safe):
    python perception/evaluate.py --split val
        -> results/eval_check_val.json  +  results/cm_eval_check_val_main.png

Usage (TEST — the real one-shot evaluation, 2 Jan 2027 only):
    python perception/evaluate.py --split test --confirm-test-run
        -> results/offline_test.json  +  results/cm_test_main.png  (+ cm_test_baseline.png)

Evaluates the two frozen artefacts (nothing is trained or selected here):
  * main     : checkpoints/final_3class.pt   (fine-tuned ResNet-18, selected epoch on val)
  * baseline : results/dino_vits16plus_feats.npy + StandardScaler + LogisticRegression(C=0.01)
               refitted deterministically on the usable train rows (C fixed at the val-selected value)
Usable rows = manifest_3class.csv with face_found == True (n = 861).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CLASSES = ["happy", "neutral", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
BASE_C = 0.01
THRESH = {"macro_f1": 0.80, "per_class_recall": 0.65}


def metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": {"labels": CLASSES, "rows_true_cols_pred": cm.astype(int).tolist()},
    }


def threshold_check(m: dict) -> dict:
    rec = {c: m["per_class"][c]["recall"] for c in CLASSES}
    return {"macro_f1 >= 0.80": bool(m["macro_f1"] >= THRESH["macro_f1"]),
            "all per-class recall >= 0.65": bool(all(v >= THRESH["per_class_recall"] for v in rec.values())),
            "recall": rec}


def cm_figure(cm: list, title: str, path: Path) -> None:
    a = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(a, cmap="Blues")
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, a[i, j], ha="center", va="center",
                    color="white" if a[i, j] > a.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


@torch.inference_mode()
def predict_main(df: pd.DataFrame, device: str) -> np.ndarray:
    ck = torch.load(ROOT / "checkpoints" / "final_3class.pt", map_location="cpu", weights_only=False)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    preds = []
    for p in df["path"]:
        x = tf(Image.open(A1 / p).convert("RGB")).unsqueeze(0).to(device)
        preds.append(int(model(x).argmax(1).item()))
    return np.array(preds)


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip() or None
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--confirm-test-run", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_test_run:
        raise SystemExit("Refusing: --split test requires --confirm-test-run (P4, 2 Jan 2027 only).")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    man_all = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man_all[man_all["face_found"].astype(bool)].reset_index(drop=True)   # 861 usable rows
    rows = man[man["split"] == a.split].reset_index(drop=True)
    y = rows["label"].to_numpy()
    print(f"split={a.split} | n={len(rows)} | " + ", ".join(f"{c}={int((y == c).sum())}" for c in CLASSES))

    # ---- main
    pm = predict_main(rows, device)
    m_main = metrics(y.tolist(), [CLASSES[i] for i in pm])
    # ---- baseline (needs the original row index into the 866-row feature file -> rebuild via mask)
    keep = man_all["face_found"].astype(bool).to_numpy()
    feats = np.load(ROOT / "results" / "dino_vits16plus_feats.npy")[keep]      # 861 x 384, same order as man
    idx = np.where(man["split"].to_numpy() == a.split)[0]
    tr = np.where(man["split"].to_numpy() == "train")[0]
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=BASE_C, class_weight="balanced", max_iter=5000))
    clf.fit(feats[tr], man["label"].to_numpy()[tr])
    pb = np.array([C2I[c] for c in clf.predict(feats[idx])])
    m_base = metrics(y.tolist(), [CLASSES[i] for i in pb])

    suffix = "eval_check_val" if a.split == "val" else "offline_test"
    out = {
        "split": a.split, "n": int(len(rows)),
        "class_support": {c: int((y == c).sum()) for c in CLASSES},
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "perception/evaluate.py",
        "git_commit": git_commit(),
        "usable_rows_rule": "manifest_3class.csv face_found == True (n=861)",
        "main_resnet18_finetuned": {**m_main, "thresholds": threshold_check(m_main)},
        "baseline_dinov3_frozen_logreg_C0.01": {**m_base, "thresholds": threshold_check(m_base)},
        "thresholds_declared_in_protocol": THRESH,
        "note": "one-shot evaluation of frozen artefacts; no training or selection on the evaluated split",
    }
    (ROOT / "results" / f"{suffix}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    cm_figure(m_main["confusion_matrix"]["rows_true_cols_pred"],
              f"{a.split} confusion — main ResNet-18 (macro-F1 {m_main['macro_f1']:.3f})",
              ROOT / "results" / f"cm_{suffix}_main.png")
    cm_figure(m_base["confusion_matrix"]["rows_true_cols_pred"],
              f"{a.split} confusion — baseline DINOv3+LogReg (macro-F1 {m_base['macro_f1']:.3f})",
              ROOT / "results" / f"cm_{suffix}_baseline.png")

    for name, m in [("main ", m_main), ("base ", m_base)]:
        print(f"{name} acc {m['accuracy']:.4f} bal {m['balanced_accuracy']:.4f} macroF1 {m['macro_f1']:.4f} | recall " +
              " ".join(f"{c}:{m['per_class'][c]['recall']:.2f}" for c in CLASSES))
    print("wrote:", ROOT / "results" / f"{suffix}.json")


if __name__ == "__main__":
    main()
