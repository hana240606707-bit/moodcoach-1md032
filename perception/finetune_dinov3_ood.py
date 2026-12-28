"""S3.3 (extra) — DINOv3 ViT-S/16+ fine-tuned on train (603) -> val + FER-2013 zero-shot.

Question: the FROZEN DINOv3 probe is much more robust out of domain than the ResNet-18 (FER-2013
zero-shot 0.699 vs 0.501 macro-F1). Does fine-tuning the DINOv3 backbone (which is slightly worse than
ResNet-18 in-distribution CV: 0.9355 vs 0.9519) preserve that out-of-domain robustness?

Run:    python perception/finetune_dinov3_ood.py
Writes: results/dinov3_finetune_ood.json
"""
from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
NAME = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
CLASSES = ["happy", "neutral", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42


class DS(Dataset):
    def __init__(self, paths, labels, train=False, base=None):
        self.paths, self.labels, self.train, self.base = paths, labels, train, base

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.base / self.paths[i] if self.base is not None else self.paths[i]
        im = Image.open(p).convert("RGB")
        if self.train and random.random() < 0.5:
            im = ImageOps.mirror(im)
        return im, C2I[self.labels[i]]


def met(y, p) -> dict:
    pr, rc, f, s = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    return {"accuracy": round(float(accuracy_score(y, p)), 4),
            "macro_f1": round(float(f1_score(y, p, labels=CLASSES, average="macro")), 4),
            "recall": {c: round(float(rc[i]), 4) for i, c in enumerate(CLASSES)}}


@torch.inference_mode()
def predict(model, head, proc, imgs, bs=16):
    ps = []
    for i in range(0, len(imgs), bs):
        pv = proc(images=imgs[i:i + bs], return_tensors="pt")["pixel_values"].to(DEV)
        ps.extend(head(model(pixel_values=pv).pooler_output).argmax(1).cpu().tolist())
    return ps


def main() -> None:
    t0 = time.time()
    proc = AutoImageProcessor.from_pretrained(NAME)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)
    tr = man[man["split"] == "train"].reset_index(drop=True)
    va = man[man["split"] == "val"].reset_index(drop=True)

    def collate(batch):
        pv = proc(images=[b[0] for b in batch], return_tensors="pt")["pixel_values"]
        return pv, torch.tensor([b[1] for b in batch], dtype=torch.long)

    dl_tr = DataLoader(DS(tr["path"].tolist(), tr["label"].tolist(), train=True, base=A1),
                       batch_size=16, shuffle=True, collate_fn=collate, num_workers=0)
    model = AutoModel.from_pretrained(NAME).to(DEV)
    head = nn.Linear(model.config.hidden_size, 3).to(DEV)
    counts = tr["label"].value_counts().reindex(CLASSES)
    w = torch.tensor([len(tr) / (len(CLASSES) * counts[c]) for c in CLASSES], dtype=torch.float32, device=DEV)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": 1e-5},
                             {"params": head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    EPOCHS = 3
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    for ep in range(EPOCHS):
        model.train(); head.train()
        for pv, yb in dl_tr:
            pv, yb = pv.to(DEV), yb.to(DEV)
            opt.zero_grad(); loss = crit(head(model(pixel_values=pv).pooler_output), yb)
            loss.backward(); opt.step()
        sched.step()
        print(f"epoch {ep} done ({time.time() - t0:.0f}s)", flush=True)

    model.eval(); head.eval()
    va_imgs = [Image.open(A1 / p).convert("RGB") for p in va["path"]]
    pv_pred = predict(model, head, proc, va_imgs)
    val_metrics = met(va["label"].tolist(), [CLASSES[i] for i in pv_pred])
    print("val:", val_metrics)

    from realfaces_eval import load_fer_test
    imgs48, labs = load_fer_test()
    pf = predict(model, head, proc, imgs48)
    fer_metrics = met(labs, [CLASSES[i] for i in pf])
    print("FER-2013 zero-shot:", fer_metrics)

    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/finetune_dinov3_ood.py",
           "model": NAME + " fine-tuned (backbone lr 1e-5, head lr 1e-3, 3 epochs, seed 42; train 603)",
           "val": val_metrics, "fer2013_zeroshot": fer_metrics,
           "reference": {"resnet18_finetuned_fer_zeroshot_macro_f1": 0.5013,
                         "dinov3_frozen_fer_zeroshot_macro_f1": 0.6991},
           "elapsed_sec": round(time.time() - t0, 1)}
    (ROOT / "results" / "dinov3_finetune_ood.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote results/dinov3_finetune_ood.json | %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
