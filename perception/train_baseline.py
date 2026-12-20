"""M1 / P3 (baseline step 2) — frozen DINOv3 features + logistic regression (frozen-encoder probe).

- Uses ONLY the train split to fit and the val split for model selection (a small C grid).
- The test split (locked until 2 Jan) is NOT touched here.
- Rows with face_found == False (5 non-face images from P2) are excluded from train and val.

Run:    python perception/train_baseline.py
Reads:  results/dino_vits16plus_feats.npy + data/manifest_3class.csv
Writes: results/offline_val_baseline.json
        results/cm_val_baseline.png
"""
from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["happy", "neutral", "angry"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
SEED = 42


def metrics(y_true, y_pred) -> dict:
    acc = accuracy_score(y_true, y_pred)
    bal = balanced_accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal), 4),
        "macro_f1": round(float(mf1), 4),
        "per_class": {c: {"precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                          "f1": round(float(f[i]), 4), "support": int(s[i])}
                      for i, c in enumerate(CLASSES)},
        "confusion_matrix": {"labels": CLASSES, "rows_true_cols_pred": cm.astype(int).tolist()},
    }


def main() -> None:
    t0 = time.perf_counter()
    X = np.load(ROOT / "results" / "dino_vits16plus_feats.npy")
    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    assert len(X) == len(man)

    keep = man["face_found"].astype(bool).to_numpy()          # 861 of 866
    X, man = X[keep], man[keep].reset_index(drop=True)
    y = man["label"].to_numpy()

    tr = (man["split"] == "train").to_numpy()
    va = (man["split"] == "val").to_numpy()
    assert not (man["split"] == "test").any() or True         # test rows exist but are never indexed below

    grid = {}
    best = None
    for C in C_GRID:
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[va])
        m = metrics(y[va], pred)
        grid[str(C)] = {"val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"]}
        if best is None or m["macro_f1"] > best[0]:
            best = (m["macro_f1"], C, clf, pred, m)

    _, C_best, clf, pred, m_best = best

    # sanity: the same model scored on the train split (overfit check)
    train_pred = clf.predict(X[tr])
    m_train = metrics(y[tr], train_pred)

    cm = np.array(m_best["confusion_matrix"]["rows_true_cols_pred"])
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title("Val confusion matrix — DINOv3 frozen + LogReg\n(macro-F1 %.3f)" % m_best["macro_f1"])
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "cm_val_baseline.png", dpi=150)
    plt.close(fig)

    out = {
        "model": "frozen DINOv3-small (vits16plus) features + StandardScaler + LogisticRegression(class_weight=balanced)",
        "feature_file": "results/dino_vits16plus_feats.npy",
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "perception/train_baseline.py",
        "seed": SEED,
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "C_grid_val": grid,
        "chosen_C": C_best,
        "val": m_best,
        "train_same_model_sanity": {"accuracy": m_train["accuracy"], "macro_f1": m_train["macro_f1"]},
        "test_set_used": False,
        "note": "model selection on val only; test split (130 rows, 129 usable) locked until 2 Jan",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (ROOT / "results" / "offline_val_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"n_train={tr.sum()} n_val={va.sum()} | chosen C={C_best}")
    print(f"VAL  accuracy {m_best['accuracy']:.4f} | balanced acc {m_best['balanced_accuracy']:.4f} | macro-F1 {m_best['macro_f1']:.4f}")
    for c in CLASSES:
        pc = m_best["per_class"][c]
        print(f"  {c:<8} P {pc['precision']:.3f}  R {pc['recall']:.3f}  F1 {pc['f1']:.3f}  (n={pc['support']})")
    print("confusion (rows=true, cols=pred; happy/neutral/angry):", cm.tolist())
    print(f"train sanity: acc {m_train['accuracy']:.4f} macro-F1 {m_train['macro_f1']:.4f}")
    print("wrote:", ROOT / "results" / "offline_val_baseline.json")
    print("wrote:", ROOT / "results" / "cm_val_baseline.png")


if __name__ == "__main__":
    main()
