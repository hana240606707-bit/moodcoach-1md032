"""S2.1 — 5-fold stratified cross-validation on the usable train+val images (n = 732; TEST NEVER USED)
+ 3-seed repeat of the main model on the fixed train->val split.

Models
  main  : ResNet-18 (ImageNet init) fine-tuned (same recipe as train_main.py: aug, class-weighted CE,
          AdamW 3e-4, cosine, batch 32, <=10 epochs, early stop on val macro-F1, patience 3)
  base  : DINOv3-vits16plus frozen features + StandardScaler + LogisticRegression(C=0.01, class_weight=balanced)

Fold definitions: StratifiedKFold(5, shuffle=True, random_state=42) over the 732 usable rows with split != "test".

Run:    python perception/cv_eval.py
Writes: results/cv_results.json
"""
from __future__ import annotations

import copy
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
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CLASSES = ["happy", "neutral", "angry"]
C2I = {c: i for i, c in enumerate(CLASSES)}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class FER(Dataset):
    def __init__(self, df, tf):
        self.df = df.reset_index(drop=True); self.tf = tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(A1 / r["path"]).convert("RGB")), C2I[r["label"]]


def transforms_pair():
    tr = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
                             transforms.RandomHorizontalFlip(), transforms.RandomRotation(8),
                             transforms.ColorJitter(0.15, 0.15, 0.15),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    va = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    return tr, va


def metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=CLASSES, average="macro")), 4),
            "recall": {c: round(float(r[i]), 4) for i, c in enumerate(CLASSES)}}


@torch.inference_mode()
def predict(model, loader):
    model.eval(); ys, ps = [], []
    for x, y in loader:
        ps.extend(model(x.to(DEV)).argmax(1).cpu().tolist()); ys.extend(y.tolist())
    return ys, ps


def train_main_fold(tr_df, va_df, seed=42, epochs=10, patience=3, sampler=None, loss_fn=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tf_tr, tf_va = transforms_pair()
    g = torch.Generator(); g.manual_seed(seed)
    dl_tr = DataLoader(FER(tr_df, tf_tr), batch_size=32, shuffle=(sampler is None), sampler=sampler,
                       num_workers=0, generator=g)
    dl_va = DataLoader(FER(va_df, tf_va), batch_size=32, shuffle=False, num_workers=0)

    counts = tr_df["label"].value_counts().reindex(CLASSES)
    w = [len(tr_df) / (len(CLASSES) * counts[c]) for c in CLASSES]
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 3); model.to(DEV)
    crit = loss_fn if loss_fn is not None else nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=DEV))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_f1, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        model.train()
        for x, y in dl_tr:
            x, y = x.to(DEV), y.to(DEV)
            opt.zero_grad(); loss = crit(model(x), y); loss.backward(); opt.step()
        sched.step()
        yv, pv = predict(model, dl_va)
        f1 = f1_score(yv, pv, labels=list(range(3)), average="macro", zero_division=0)
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.to(DEV)
    yv, pv = predict(model, dl_va)
    return metrics([CLASSES[i] for i in yv], [CLASSES[i] for i in pv])


def main() -> None:
    t0 = time.time()
    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)          # 861 usable
    mask_usable = (man["split"] != "test").to_numpy()
    usable = man[mask_usable].reset_index(drop=True)                          # 732 (train + val); test untouched
    idx_in_man = np.where(mask_usable)[0]                                     # positions in `man` (and in F)
    print(f"usable train+val = {len(usable)} (test excluded: {(man['split']=='test').sum()})")

    # DINO features for the 861 usable rows (feature file has 866 rows = manifest_3class order)
    _keep = pd.read_csv(ROOT / "data" / "manifest_3class.csv")["face_found"].astype(bool).to_numpy()
    F = np.load(ROOT / "results" / "dino_vits16plus_feats.npy")[_keep]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_all = usable["label"].to_numpy()
    folds = []
    for k, (tr_i, va_i) in enumerate(skf.split(np.zeros(len(usable)), y_all)):
        tr_df = usable.iloc[tr_i].reset_index(drop=True); va_df = usable.iloc[va_i].reset_index(drop=True)
        # main
        m_main = train_main_fold(tr_df, va_df, seed=42)
        # baseline
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))
        clf.fit(F[idx_in_man[tr_i]], y_all[tr_i])
        pb = clf.predict_proba(F[idx_in_man[va_i]])[:, [list(clf.classes_).index(c) for c in CLASSES]].argmax(1)
        m_base = metrics(y_all[va_i].tolist(), [CLASSES[i] for i in pb])
        folds.append({"fold": k, "n_train": len(tr_df), "n_val": len(va_df), "main": m_main, "baseline": m_base})
        print(f"fold {k}: main acc {m_main['accuracy']:.3f} f1 {m_main['macro_f1']:.3f} | base acc {m_base['accuracy']:.3f} f1 {m_base['macro_f1']:.3f}")

    def agg(key, sub):
        v = np.array([f[key][sub] for f in folds], dtype=float)
        return {"mean": round(float(v.mean()), 4), "sd": round(float(v.std(ddof=1)), 4), "per_fold": v.round(4).tolist()}

    summ = {}
    for model_name in ("main", "baseline"):
        s = {"accuracy": agg(model_name, "accuracy"), "balanced_accuracy": agg(model_name, "balanced_accuracy"),
             "macro_f1": agg(model_name, "macro_f1")}
        for c in CLASSES:
            s[f"recall_{c}"] = {"mean": round(float(np.mean([f[model_name]["recall"][c] for f in folds])), 4),
                                "sd": round(float(np.std([f[model_name]["recall"][c] for f in folds], ddof=1)), 4)}
        summ[model_name] = s

    # 3-seed repeat of the main model on the fixed train->val split (val = 129)
    tr_fix = man[man["split"] == "train"].reset_index(drop=True)
    va_fix = man[man["split"] == "val"].reset_index(drop=True)
    seed_res = []
    for sd in (0, 1, 2):
        m = train_main_fold(tr_fix, va_fix, seed=sd)
        seed_res.append({"seed": sd, **m})
        print(f"seed {sd}: val acc {m['accuracy']:.3f} f1 {m['macro_f1']:.3f}")
    seed_f1 = [s["macro_f1"] for s in seed_res] + [json.loads((ROOT / "results" / "offline_val_main.json").read_text())["val"]["macro_f1"]]
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/cv_eval.py",
           "cv": {"scheme": "StratifiedKFold(5, shuffle, seed 42) on usable train+val (n=732); test not used",
                  "folds": folds, "summary": summ},
           "seed_repeat_fixed_split": {"note": "main model, fixed train(603)->val(129), seeds 0/1/2 + seed 42 (offline_val_main.json)",
                                       "runs": seed_res + [{"seed": 42, "macro_f1": json.loads((ROOT / "results" / "offline_val_main.json").read_text())["val"]["macro_f1"]}],
                                       "macro_f1_mean": round(float(np.mean(seed_f1)), 4),
                                       "macro_f1_sd": round(float(np.std(seed_f1, ddof=1)), 4)},
           "elapsed_sec": round(time.time() - t0, 1)}
    (ROOT / "results" / "cv_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("CV summary main :", {k: summ["main"][k]["mean"] for k in ("accuracy", "macro_f1")}, "sd f1", summ["main"]["macro_f1"]["sd"])
    print("CV summary base :", {k: summ["baseline"][k]["mean"] for k in ("accuracy", "macro_f1")}, "sd f1", summ["baseline"]["macro_f1"]["sd"])
    print("seed repeat macro-F1 mean/sd:", out["seed_repeat_fixed_split"]["macro_f1_mean"], out["seed_repeat_fixed_split"]["macro_f1_sd"])
    print("elapsed %.1fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
