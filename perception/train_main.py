"""M1 / P3 (main model) — fine-tuned ResNet-18 on the 3-class DiffusionFER subset.

- Train split only for fitting; val split for early stopping / model selection; test split NOT touched.
- Rows with face_found == False (5 non-face images, P2) are excluded (same as the baseline).
- Recipe: ImageNet-pretrained ResNet-18 (torchvision), 224 px; augmentation h-flip, +-8 deg rotation,
  colour jitter, random-resized-crop(0.85-1.0); class-weighted cross-entropy (weights from train counts);
  AdamW lr 3e-4, wd 1e-4, cosine schedule, batch 32, <= 10 epochs, early stopping on val macro-F1
  (patience 3); seed 42.

Run:     python perception/train_main.py
Writes:  results/offline_val_main.json
         results/train_log_main.json
         results/cm_val_main.png
         results/val_comparison.json      (baseline vs main)
         checkpoints/final_3class.pt
"""
from __future__ import annotations

import copy
import json
import random
import time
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
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CLASSES = ["happy", "neutral", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
SEED = 42
EPOCHS = 10
PATIENCE = 3
BATCH = 32
LR = 3e-4
WD = 1e-4
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(s: int) -> None:
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


class FER(Dataset):
    def __init__(self, df: pd.DataFrame, tf):
        self.df = df.reset_index(drop=True); self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(A1 / r["path"]).convert("RGB")
        return self.tf(img), C2I[r["label"]]


def compute_metrics(y_true, y_pred) -> dict:
    lab = list(range(len(CLASSES)))  # targets are integer-encoded in training
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=lab, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=lab)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4), "support": int(s[i])} for i, c in enumerate(CLASSES)},
        "confusion_matrix": {"labels": CLASSES, "rows_true_cols_pred": cm.astype(int).tolist()},
    }


@torch.inference_mode()
def predict(model, loader, device):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.extend(logits.argmax(1).cpu().tolist()); ys.extend(y.tolist())
    return np.array(ys), np.array(ps)


def main() -> None:
    t0 = time.perf_counter()
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)      # 861 rows
    tr = man[man["split"] == "train"].reset_index(drop=True)
    va = man[man["split"] == "val"].reset_index(drop=True)
    assert not man.loc[man["split"] == "test"].empty                   # test exists but is not loaded
    print(f"train {len(tr)} | val {len(va)} | usable total {len(man)}")

    counts = tr["label"].value_counts().reindex(CLASSES)
    w = {c: round(len(tr) / (len(CLASSES) * counts[c]), 4) for c in CLASSES}
    print("class counts (train):", counts.to_dict(), "| class weights:", w)

    tf_train = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tf_val = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    g = torch.Generator(); g.manual_seed(SEED)
    dl_tr = DataLoader(FER(tr, tf_train), batch_size=BATCH, shuffle=True, num_workers=0, generator=g)
    dl_va = DataLoader(FER(va, tf_val), batch_size=BATCH, shuffle=False, num_workers=0)
    dl_tr_eval = DataLoader(FER(tr, tf_val), batch_size=BATCH, shuffle=False, num_workers=0)

    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.to(device)

    crit = nn.CrossEntropyLoss(weight=torch.tensor([w[c] for c in CLASSES], dtype=torch.float32, device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    history, best_f1, best_epoch, best_state, bad = [], -1.0, -1, None, 0
    for ep in range(1, EPOCHS + 1):
        model.train(); tot = 0.0; n = 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward(); opt.step()
            tot += float(loss.detach()) * len(y); n += len(y)
        sched.step()
        yv, pv = predict(model, dl_va, device)
        m = compute_metrics(yv.tolist(), pv.tolist())
        history.append({"epoch": ep, "train_loss": round(tot / n, 4),
                        "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"], "lr": round(sched.get_last_lr()[0], 6)})
        print(f"epoch {ep:2d} | loss {tot / n:.4f} | val acc {m['accuracy']:.4f} | val macro-F1 {m['macro_f1']:.4f}")
        if m["macro_f1"] > best_f1:
            best_f1, best_epoch, bad = m["macro_f1"], ep, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"early stop at epoch {ep} (no improvement for {PATIENCE} epochs)")
                break

    model.load_state_dict(best_state); model.to(device)
    yv, pv = predict(model, dl_va, device)
    val_metrics = compute_metrics(yv.tolist(), pv.tolist())
    yt, pt = predict(model, dl_tr_eval, device)
    train_metrics = compute_metrics(yt.tolist(), pt.tolist())

    cm = np.array(val_metrics["confusion_matrix"]["rows_true_cols_pred"])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), CLASSES); ax.set_yticks(range(3), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Val confusion — fine-tuned ResNet-18\n(macro-F1 %.3f)" % val_metrics["macro_f1"])
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "cm_val_main.png", dpi=150); plt.close(fig)

    (ROOT / "checkpoints").mkdir(exist_ok=True)
    ckpt = {"model": "resnet18(IMAGENET1K_V1)->fc Linear(512,3)", "class_names": CLASSES,
            "state_dict": best_state, "best_epoch": best_epoch, "val_macro_f1": val_metrics["macro_f1"],
            "val_accuracy": val_metrics["accuracy"], "input_size": 224,
            "mean": IMAGENET_MEAN, "std": IMAGENET_STD, "seed": SEED}
    torch.save(ckpt, ROOT / "checkpoints" / "final_3class.pt")

    out = {
        "model": "fine-tuned ResNet-18 (ImageNet init) — main model",
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "perception/train_main.py",
        "config": {"epochs_max": EPOCHS, "patience": PATIENCE, "batch": BATCH, "lr": LR, "wd": WD,
                   "optimizer": "AdamW + CosineAnnealingLR", "augmentation": "RandomResizedCrop(0.85-1.0), HFlip, Rotation(8), ColorJitter(0.15)",
                   "class_weights": w, "seed": SEED, "loss": "CrossEntropyLoss(weight=class_weights)"},
        "n_train": len(tr), "n_val": len(va),
        "best_epoch": best_epoch,
        "history": history,
        "val": val_metrics,
        "train_same_transform_sanity": {"accuracy": train_metrics["accuracy"], "macro_f1": train_metrics["macro_f1"]},
        "test_set_used": False,
        "checkpoint": "checkpoints/final_3class.pt",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (ROOT / "results" / "offline_val_main.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (ROOT / "results" / "train_log_main.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # ---- baseline vs main (val only)
    bp = ROOT / "results" / "offline_val_baseline.json"
    comp = {"val_only": True}
    if bp.exists():
        b = json.loads(bp.read_text(encoding="utf-8"))
        comp["baseline_DINOv3_frozen_logreg"] = {"accuracy": b["val"]["accuracy"], "macro_f1": b["val"]["macro_f1"],
                                                 "balanced_accuracy": b["val"]["balanced_accuracy"],
                                                 "per_class_recall": {c: b["val"]["per_class"][c]["recall"] for c in CLASSES}}
        comp["main_resnet18_finetuned"] = {"accuracy": val_metrics["accuracy"], "macro_f1": val_metrics["macro_f1"],
                                           "balanced_accuracy": val_metrics["balanced_accuracy"],
                                           "per_class_recall": {c: val_metrics["per_class"][c]["recall"] for c in CLASSES}}
        comp["winner_on_val_macro_f1"] = ("baseline_DINOv3_frozen_logreg"
                                          if b["val"]["macro_f1"] > val_metrics["macro_f1"] else "main_resnet18_finetuned")
        (ROOT / "results" / "val_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    print(f"\nBEST epoch {best_epoch} | val acc {val_metrics['accuracy']:.4f} | balanced acc {val_metrics['balanced_accuracy']:.4f} | macro-F1 {val_metrics['macro_f1']:.4f}")
    for c in CLASSES:
        pc = val_metrics["per_class"][c]
        print(f"  {c:<8} P {pc['precision']:.3f}  R {pc['recall']:.3f}  F1 {pc['f1']:.3f}")
    print("confusion (true x pred):", cm.tolist(), "| train sanity acc %.3f" % train_metrics["accuracy"])
    print("wrote: offline_val_main.json, train_log_main.json, cm_val_main.png, val_comparison.json, checkpoints/final_3class.pt")
    print(f"elapsed {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
