"""S3.3 — Fine-tune DINOv3 ViT-S/16+ on the 3-class subset (5-fold CV on the 732 usable train+val rows; test NOT used).

Model: facebook/dinov3-vits16plus-pretrain-lvd1689m (AutoModel, pooler_output 384-d) + linear head (384 -> 3).
Training: full fine-tune (backbone lr 1e-5, head lr 1e-3), AdamW, cosine, 3 epochs, class-weighted CE,
          random horizontal flip as the only augmentation, batch 16. The best epoch per fold is chosen on the fold's val.

Run:    python perception/finetune_dinov3.py
Writes: results/dinov3_finetune_cv.json
"""
from __future__ import annotations

import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
NAME = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
CLASSES = ["happy", "neutral", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


class DS(Dataset):
    def __init__(self, paths, labels, train=False):
        self.paths, self.labels, self.train = paths, labels, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(A1 / self.paths[i]).convert("RGB")
        if self.train and random.random() < 0.5:
            im = ImageOps.mirror(im)
        return im, C2I[self.labels[i]]


def make_collate(processor):
    def collate(batch):
        ims = [b[0] for b in batch]
        y = torch.tensor([b[1] for b in batch], dtype=torch.long)
        pv = processor(images=ims, return_tensors="pt")["pixel_values"]
        return pv, y
    return collate


def metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=CLASSES, average="macro")), 4),
            "recall": {c: round(float(r[i]), 4) for i, c in enumerate(CLASSES)}}


def main() -> None:
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(NAME)
    collate = make_collate(proc)

    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)      # 861 usable
    usable = man[man["split"] != "test"].reset_index(drop=True)           # 732; test NOT used
    y_all = usable["label"].to_numpy()
    paths = usable["path"].tolist()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for k, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(usable)), y_all)):
        random.seed(SEED + k); np.random.seed(SEED + k); torch.manual_seed(SEED + k); torch.cuda.manual_seed_all(SEED + k)
        model = AutoModel.from_pretrained(NAME).to(DEV)
        head = nn.Linear(model.config.hidden_size, 3).to(DEV)
        counts = pd.Series(y_all[tr_i]).value_counts().reindex(CLASSES)
        w = torch.tensor([len(tr_i) / (len(CLASSES) * counts[c]) for c in CLASSES], dtype=torch.float32, device=DEV)
        crit = nn.CrossEntropyLoss(weight=w)

        opt = torch.optim.AdamW([
            {"params": model.parameters(), "lr": 1e-5},
            {"params": head.parameters(), "lr": 1e-3},
        ], weight_decay=1e-4)
        EPOCHS = 3
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

        tr_dl = DataLoader(DS([paths[i] for i in tr_i], [y_all[i] for i in tr_i], train=True),
                           batch_size=16, shuffle=True, collate_fn=collate, num_workers=0)
        va_dl = DataLoader(DS([paths[i] for i in va_i], [y_all[i] for i in va_i], train=False),
                           batch_size=16, shuffle=False, collate_fn=collate, num_workers=0)

        best_f1, best_m = -1.0, None
        for ep in range(EPOCHS):
            model.train(); head.train()
            for pv, yb in tr_dl:
                pv, yb = pv.to(DEV), yb.to(DEV)
                opt.zero_grad()
                out = model(pixel_values=pv).pooler_output
                loss = crit(head(out), yb)
                loss.backward(); opt.step()
            sched.step()
            model.eval(); head.eval()
            ys, ps = [], []
            with torch.inference_mode():
                for pv, yb in va_dl:
                    logits = head(model(pixel_values=pv.to(DEV)).pooler_output)
                    ps.extend(logits.argmax(1).cpu().tolist()); ys.extend(yb.tolist())
            m = metrics([CLASSES[i] for i in ys], [CLASSES[i] for i in ps])
            print(f"fold {k} ep {ep}: acc {m['accuracy']:.3f} macro-F1 {m['macro_f1']:.3f}", flush=True)
            if m["macro_f1"] > best_f1:
                best_f1, best_m = m["macro_f1"], m
        folds.append({"fold": k, "n_train": int(len(tr_i)), "n_val": int(len(va_i)), "best": best_m})
        print(f"  fold {k} best macro-F1 {best_f1:.3f} ({time.time() - t0:.0f}s)", flush=True)

    def agg(sub):
        v = np.array([f["best"][sub] for f in folds], dtype=float)
        return {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4), "per_fold": v.round(4).tolist()}

    summ = {"accuracy": agg("accuracy"), "macro_f1": agg("macro_f1")}
    for c in CLASSES:
        v = [f["best"]["recall"][c] for f in folds]
        summ[f"recall_{c}"] = {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4)}

    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/finetune_dinov3.py",
           "model": NAME, "scheme": "5-fold stratified CV on the 732 usable train+val rows (seed 42 folds); test NOT used",
           "config": {"backbone_lr": 1e-5, "head_lr": 1e-3, "epochs": 3, "batch": 16, "aug": "random h-flip",
                      "loss": "class-weighted CE", "optimizer": "AdamW + cosine"},
           "folds": folds, "summary": summ, "elapsed_sec": round(time.time() - t0, 1)}
    (ROOT / "results" / "dinov3_finetune_cv.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("DINOv3 fine-tune CV: acc %.4f +- %.4f | macro-F1 %.4f +- %.4f | %.0fs" % (
        summ["accuracy"]["mean"], summ["accuracy"]["sd"], summ["macro_f1"]["mean"], summ["macro_f1"]["sd"], time.time() - t0))


if __name__ == "__main__":
    main()
