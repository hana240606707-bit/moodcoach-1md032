"""S2.3 — Class-imbalance handling ablation (main model, fixed train -> val split, seed 42).

Variants (same ResNet-18 recipe otherwise):
  A. class weights (current; inverse frequency in the weighted cross-entropy)
  B. balanced sampler (WeightedRandomSampler with replacement) + plain CE
  C. focal loss (gamma = 2) x class weights

Run:    python perception/imbalance_ablation.py
Writes: results/imbalance_ablation.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
from cv_eval import CLASSES, C2I, DEV, train_main_fold  # noqa: E402


class FocalLoss(nn.Module):
    def __init__(self, weight: torch.Tensor, gamma: float = 2.0):
        super().__init__()
        self.weight, self.gamma = weight, gamma

    def forward(self, logits, y):
        logp = F.log_softmax(logits, dim=1)
        lp = logp.gather(1, y[:, None]).squeeze(1)
        pt = lp.exp()
        loss = -((1 - pt) ** self.gamma) * lp
        return (loss * self.weight[y]).mean()


def main() -> None:
    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)
    tr = man[man["split"] == "train"].reset_index(drop=True)
    va = man[man["split"] == "val"].reset_index(drop=True)

    counts = tr["label"].value_counts().reindex(CLASSES)
    w = torch.tensor([len(tr) / (len(CLASSES) * counts[c]) for c in CLASSES], dtype=torch.float32, device=DEV)
    per_sample = tr["label"].map(lambda c: 1.0 / counts[c]).to_numpy()
    g = torch.Generator(); g.manual_seed(42)
    sampler = WeightedRandomSampler(torch.tensor(per_sample, dtype=torch.double), num_samples=len(tr), replacement=True,
                                    generator=g)

    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/imbalance_ablation.py",
           "split": "train 603 -> val 129 (fixed, seed 42); test not used",
           "train_class_counts": {c: int(counts[c]) for c in CLASSES}, "variants": {}}
    print("A. class weights")
    out["variants"]["class_weights"] = train_main_fold(tr, va, seed=42)
    print(out["variants"]["class_weights"])
    print("B. balanced sampler + plain CE")
    out["variants"]["balanced_sampler"] = train_main_fold(tr, va, seed=42, sampler=sampler,
                                                          loss_fn=nn.CrossEntropyLoss())
    print(out["variants"]["balanced_sampler"])
    print("C. focal loss (gamma 2) x class weights")
    out["variants"]["focal_loss_gamma2"] = train_main_fold(tr, va, seed=42, loss_fn=FocalLoss(w, 2.0))
    print(out["variants"]["focal_loss_gamma2"])
    best = max(out["variants"], key=lambda k: out["variants"][k]["macro_f1"])
    out["best_on_val_macro_f1"] = best
    (ROOT / "results" / "imbalance_ablation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("best on val:", best)


if __name__ == "__main__":
    main()
