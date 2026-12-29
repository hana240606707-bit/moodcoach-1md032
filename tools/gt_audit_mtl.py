"""S2.5 (option D) — GT-relability audit with a MACHINE rater: the OpenFace MTL emotion model (Lab 1).

The Lab 1 MultitaskPredictor (MTL_backbone.pth) is an off-the-shelf 8-class emotion model that never saw
DiffusionFER training. We use it as an independent "rater" on the 205-item audit sample
(200 stratified + 5 excluded non-face images): how often does an independent emotion model agree
with the dataset label (which is only the generation prompt)?

Outputs: results/gt_audit_mtl.json
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
W = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment0\weights")
MTL_NAMES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry", "contempt"]  # Lab 1 cell 55 order
IDX3 = {"happy": 1, "neutral": 0, "angry": 6}          # MTL column indices for our 3 classes
CLASSES = ["happy", "neutral", "angry"]


def main() -> None:
    os.chdir(W.parent)                                   # openface loads ./weights/... at import-time paths
    from openface.multitask_model import MultitaskPredictor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mtl = MultitaskPredictor(model_path=str(W / "MTL_backbone.pth"), device=device)

    df = pd.read_csv(ROOT / "results" / "gt_audit_sheet.csv")
    rows = []
    for _, r in df.iterrows():
        img = cv2.imread(str(A1 / r["path"]))
        if img is None:
            continue
        e, _, _ = mtl.predict(img)
        p = F.softmax(e, 1)[0].cpu().numpy()
        top1 = int(p.argmax())
        p3 = np.array([p[IDX3[c]] for c in CLASSES]); p3 = p3 / max(p3.sum(), 1e-9)
        pred3 = CLASSES[int(p3.argmax())]
        rows.append({"item_id": r["item_id"], "path": r["path"], "label": r["label"], "group": r["group"],
                     "mtl_top1": MTL_NAMES[top1], "top1_in_3classes": top1 in IDX3.values(),
                     "p_happy": round(float(p[1]), 4), "p_neutral": round(float(p[0]), 4),
                     "p_angry": round(float(p[6]), 4),
                     "restricted_pred": pred3,
                     "prob_dataset_label_restricted": round(float(p3[CLASSES.index(r["label"])]), 4)})
    d = pd.DataFrame(rows)
    audit = d[d["group"] == "audit_sample"]
    nonface = d[d["group"] == "excluded_nonface"]

    def by_class(sub):
        out = {}
        for c in CLASSES:
            s = sub[sub["label"] == c]
            out[c] = {"n": int(len(s)),
                      "agreement_restricted": round(float((s["restricted_pred"] == c).mean()), 4) if len(s) else None,
                      "top1_3class_agreement": round(float(((s["mtl_top1"] == c)).mean()), 4) if len(s) else None}
        return out

    cm = pd.crosstab(audit["label"], audit["restricted_pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "tools/gt_audit_mtl.py",
           "rater": "OpenFace MultitaskPredictor (MTL_backbone.pth, 8 classes) — machine rater, independent of DiffusionFER training",
           "map_8_to_3": {"happy": MTL_NAMES[1], "neutral": MTL_NAMES[0], "angry": MTL_NAMES[6]},
           "n_audit_sample": int(len(audit)),
           "agreement_restricted_3class": round(float((audit["restricted_pred"] == audit["label"]).mean()), 4),
           "top1_3class_agreement": round(float((audit["mtl_top1"] == audit["label"]).mean()), 4),
           "fraction_top1_outside_3classes": round(float((~audit["top1_in_3classes"]).mean()), 4),
           "mean_prob_of_dataset_label_restricted": round(float(audit["prob_dataset_label_restricted"].mean()), 4),
           "per_class": by_class(audit),
           "confusion_dataset_x_restricted": cm.astype(int).to_dict(),
           "top1_distribution": audit["mtl_top1"].value_counts().to_dict(),
           "excluded_nonface_items": nonface[["item_id", "label", "mtl_top1", "restricted_pred"]].to_dict(orient="records"),
           "per_item": audit[["item_id", "label", "restricted_pred", "mtl_top1", "prob_dataset_label_restricted"]].to_dict(orient="records")}
    (ROOT / "results" / "gt_audit_mtl.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("audit sample n =", len(audit))
    print("MTL agreement (restricted 3-class): %.4f | top1-8class agreement %.4f | top1 outside 3 classes %.4f" % (
        out["agreement_restricted_3class"], out["top1_3class_agreement"], out["fraction_top1_outside_3classes"]))
    print("per class:", out["per_class"])
    print("confusion (dataset label x restricted pred):\n", cm)
    print("MTL top1 distribution:", out["top1_distribution"])
    print("wrote results/gt_audit_mtl.json")


if __name__ == "__main__":
    main()
