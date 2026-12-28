"""S3.4 — does alignment help? 5-fold CV on the 732 usable train+val rows with ALIGNED images.

  1) DINOv3-vits16plus frozen features of the aligned images -> results/dino_feats_aligned.npy
     -> LogReg(C=0.01) CV (same folds as perception/cv_eval.py)
  2) ResNet-18 fine-tune CV on the aligned images (same recipe as cv_eval.train_main_fold)
Compares with the unaligned CV numbers in results/cv_results.json.

Run:    python perception/align_eval.py
Writes: results/dino_feats_aligned.npy, results/alignment_cv.json
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
from cv_eval import CLASSES, DEV, metrics, train_main_fold  # noqa: E402


def main() -> None:
    t0 = time.time()
    am = pd.read_csv(ROOT / "data" / "aligned_manifest.csv")
    am = am[am["ok"].astype(bool)].reset_index(drop=True)
    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)          # 861 usable
    assert len(am) == len(man) and (am["orig_path"].to_numpy() == man["path"].to_numpy()).all()

    # ---- DINO features on aligned images
    from realfaces_eval import dino_features
    imgs = [Image.open(ROOT / "data" / p).convert("RGB") for p in am["aligned_path"]]
    Fa = dino_features(imgs, DEV)
    np.save(ROOT / "results" / "dino_feats_aligned.npy", Fa)
    print("aligned DINO features:", Fa.shape, f"({time.time() - t0:.0f}s)")

    mask_usable = (man["split"] != "test").to_numpy()
    usable = man[mask_usable].reset_index(drop=True)
    pos = np.where(mask_usable)[0]
    y_all = usable["label"].to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [(tr_i, va_i) for tr_i, va_i in skf.split(np.zeros(len(usable)), y_all)]

    # baseline LogReg CV on aligned features
    base_f = []
    for tr_i, va_i in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))
        clf.fit(Fa[pos[tr_i]], y_all[tr_i])
        pb = clf.predict_proba(Fa[pos[va_i]])[:, [list(clf.classes_).index(c) for c in CLASSES]].argmax(1)
        base_f.append(metrics(y_all[va_i].tolist(), [CLASSES[i] for i in pb]))
    print("aligned baseline CV macro-F1 folds:", [round(m["macro_f1"], 3) for m in base_f])

    # ResNet-18 CV on aligned images
    adf = usable.copy()
    adf["path"] = [str(ROOT / "data" / p) for p in am["aligned_path"].to_numpy()[pos]]
    main_f = []
    for k, (tr_i, va_i) in enumerate(folds):
        m = train_main_fold(adf.iloc[tr_i].reset_index(drop=True), adf.iloc[va_i].reset_index(drop=True), seed=42)
        main_f.append(m)
        print(f"aligned ResNet fold {k}: acc {m['accuracy']:.3f} f1 {m['macro_f1']:.3f}", flush=True)

    def summ(ms):
        f1 = np.array([m["macro_f1"] for m in ms]); acc = np.array([m["accuracy"] for m in ms])
        return {"accuracy_mean": round(float(acc.mean()), 4), "accuracy_sd": round(float(acc.std(ddof=1)), 4),
                "macro_f1_mean": round(float(f1.mean()), 4), "macro_f1_sd": round(float(f1.std(ddof=1)), 4)}

    unaligned = json.loads((ROOT / "results" / "cv_results.json").read_text())["cv"]["summary"]
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/align_eval.py",
           "scheme": "5-fold stratified CV on the 732 usable train+val rows (same folds as cv_eval.py); test NOT used",
           "aligned": {"resnet18_finetuned": summ(main_f), "dinov3_frozen_logreg": summ(base_f)},
           "unaligned_reference": {"resnet18_finetuned": unaligned["main"], "dinov3_frozen_logreg": unaligned["baseline"]},
           "delta_macro_f1_aligned_minus_unaligned": {
               "resnet18_finetuned": round(summ(main_f)["macro_f1_mean"] - unaligned["main"]["macro_f1"]["mean"], 4),
               "dinov3_frozen_logreg": round(summ(base_f)["macro_f1_mean"] - unaligned["baseline"]["macro_f1"]["mean"], 4)},
           "elapsed_sec": round(time.time() - t0, 1)}
    (ROOT / "results" / "alignment_cv.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("ALIGNED   ResNet:", summ(main_f), "| DINO:", summ(base_f))
    print("delta macro-F1 vs unaligned:", out["delta_macro_f1_aligned_minus_unaligned"])
    print("elapsed %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
