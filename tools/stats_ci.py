"""S1.1 — Uncertainty on every Metric-1 number: per-image predictions, bootstrap CI, McNemar exact test.

Frozen models only (no refit / no re-selection):
  * DiffusionFER test split (n = 129): main ResNet-18 (checkpoint epoch 8) and DINOv3-frozen + LogReg (C = 0.01)
  * FER-2013 3-class zero-shot (n = 3,965): same frozen models

Outputs:
  results/test_predictions.csv          per-image predictions (path, label, main_pred, main_conf, base_pred, base_conf)
  results/realfaces_predictions.csv     same for FER-2013
  results/ci_mcnemar.json               point estimates + 95% bootstrap CI + paired-bootstrap delta CI + McNemar p

Bootstrap: 10,000 resamples, stratified by class (class supports fixed); paired (same resample for both models).
McNemar: exact two-sided binomial test on the discordant pairs.
"""
from __future__ import annotations

import io
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CKPT = ROOT / "checkpoints" / "final_3class.pt"
CLASSES = ["happy", "neutral", "angry"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
N_BOOT = 10000
SEED = 123


def build_main(device):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    m = resnet18(weights=None); m.fc = nn.Linear(m.fc.in_features, 3)
    m.load_state_dict(ck["state_dict"]); m.to(device).eval()
    return m


@torch.inference_mode()
def main_prob(model, tf, imgs, device, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([tf(im) for im in imgs[i:i + bs]]).to(device)
        out.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out, 0)


def cm_from(y_idx: np.ndarray, p_idx: np.ndarray) -> np.ndarray:
    return np.bincount(y_idx * 3 + p_idx, minlength=9).reshape(3, 3)


def metrics_from_cm(cm: np.ndarray) -> dict:
    n = cm.sum()
    acc = np.trace(cm) / n
    rec = np.diag(cm) / np.maximum(cm.sum(1), 1)
    prec = np.diag(cm) / np.maximum(cm.sum(0), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {"accuracy": acc, "balanced_accuracy": rec.mean(), "macro_f1": f1.mean(),
            "recall": {c: rec[i] for i, c in enumerate(CLASSES)}}


def boot_summary(y_idx, preds: dict, seed=SEED, n_boot=N_BOOT):
    """Stratified-by-class paired bootstrap. preds = {name: pred_idx array}. Returns dict of stats."""
    rng = np.random.default_rng(seed)
    cls_idx = [np.where(y_idx == i)[0] for i in range(3)]
    names = list(preds)
    vals = {nm: {k: [] for k in ("accuracy", "balanced_accuracy", "macro_f1", "r_happy", "r_neutral", "r_angry")}
            for nm in names}
    deltas = {k: [] for k in ("accuracy", "macro_f1")}
    a, b = names[0], names[1]
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in cls_idx])
        yb = y_idx[idx]
        cm = {}
        for nm in names:
            cm[nm] = cm_from(yb, preds[nm][idx])
            m = metrics_from_cm(cm[nm])
            vals[nm]["accuracy"].append(m["accuracy"]); vals[nm]["balanced_accuracy"].append(m["balanced_accuracy"])
            vals[nm]["macro_f1"].append(m["macro_f1"])
            for i, c in enumerate(CLASSES):
                vals[nm][f"r_{c}"].append(m["recall"][c])
        deltas["accuracy"].append(metrics_from_cm(cm[a])["accuracy"] - metrics_from_cm(cm[b])["accuracy"])
        deltas["macro_f1"].append(metrics_from_cm(cm[a])["macro_f1"] - metrics_from_cm(cm[b])["macro_f1"])
    return vals, deltas


def summarize(vals, deltas, names, y_idx, preds):
    out = {"bootstrap": {"n_boot": N_BOOT, "seed": SEED, "scheme": "stratified by class, paired (same resample per model)"},
           "models": {}, "delta_first_minus_second": {}}
    for nm in names:
        cm = cm_from(y_idx, preds[nm]); m = metrics_from_cm(cm)
        out["models"][nm] = {"point": {"accuracy": round(float(m["accuracy"]), 4),
                                       "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
                                       "macro_f1": round(float(m["macro_f1"]), 4),
                                       "per_class_recall": {c: round(float(m["recall"][c]), 4) for c in CLASSES},
                                       "confusion": cm.astype(int).tolist()},
                             "ci95": {}}
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "r_happy", "r_neutral", "r_angry"):
            lo, hi = np.percentile(vals[nm][key], [2.5, 97.5])
            k = key if not key.startswith("r_") else f"recall_{key[2:]}"
            out["models"][nm]["ci95"][k] = [round(float(lo), 4), round(float(hi), 4)]
    for k in ("accuracy", "macro_f1"):
        lo, hi = np.percentile(deltas[k], [2.5, 97.5])
        point = out["models"][names[0]]["point"][k] - out["models"][names[1]]["point"][k]
        out["delta_first_minus_second"][k] = {"point": round(float(point), 4),
                                              "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    # McNemar exact
    ya = preds[names[0]] == y_idx; yb = preds[names[1]] == y_idx
    n10 = int((ya & ~yb).sum()); n01 = int((~ya & yb).sum())
    try:
        from scipy.stats import binomtest
        p = float(binomtest(n10, n10 + n01, 0.5).pvalue) if (n10 + n01) > 0 else 1.0
    except Exception:
        from math import comb
        n = n10 + n01
        p = float(min(1.0, 2 * sum(comb(n, k) for k in range(0, min(n10, n01) + 1)) / 2 ** n)) if n else 1.0
    out["mcnemar_exact"] = {"first_correct_second_wrong": n10, "first_wrong_second_correct": n01,
                            "p_value_two_sided": round(p, 6), "method": "exact binomial, two-sided"}
    return out


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    rng = np.random.default_rng(SEED)

    # ---------------- DiffusionFER test (n=129) ----------------
    man_all = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    keep = man_all["face_found"].astype(bool).to_numpy()
    man = man_all[keep].reset_index(drop=True)
    te = man[man["split"] == "test"].reset_index(drop=True)
    y = te["label"].to_numpy()
    y_idx = np.array([CLASSES.index(c) for c in y])

    model = build_main(device)
    imgs = [Image.open(A1 / p).convert("RGB") for p in te["path"]]
    pm = main_prob(model, tf, imgs, device)
    main_pred = pm.argmax(1)

    Xd = np.load(ROOT / "results" / "dino_vits16plus_feats.npy")[keep]
    tr = (man["split"] == "train").to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))
    clf.fit(Xd[tr], man["label"].to_numpy()[tr])
    te_mask = (man["split"] == "test").to_numpy()
    # LogisticRegression.classes_ is alphabetical (['angry','happy','neutral']) -> reorder columns to CLASSES
    order = [list(clf.classes_).index(c) for c in CLASSES]
    pb = clf.predict_proba(Xd[te_mask])[:, order]; base_pred = pb.argmax(1)

    # sanity: aggregated metrics == offline_test.json
    off = json.loads((ROOT / "results" / "offline_test.json").read_text(encoding="utf-8"))
    for nm, p in [("main_resnet18_finetuned", main_pred), ("baseline_dinov3_frozen_logreg_C0.01", base_pred)]:
        m = metrics_from_cm(cm_from(y_idx, p))
        assert abs(m["accuracy"] - off[nm]["accuracy"]) < 1e-4 and abs(m["macro_f1"] - off[nm]["macro_f1"]) < 1e-4, nm

    pd.DataFrame({"path": te["path"], "label": y, "main_pred": [CLASSES[i] for i in main_pred],
                  "main_conf": pm.max(1).round(4), "base_pred": [CLASSES[i] for i in base_pred],
                  "base_conf": pb.max(1).round(4)}).to_csv(ROOT / "results" / "test_predictions.csv", index=False)

    names = ["main", "baseline"]
    vals, deltas = boot_summary(y_idx, {"main": main_pred, "baseline": base_pred})
    s_test = summarize(vals, deltas, names, y_idx, {"main": main_pred, "baseline": base_pred})
    s_test["dataset"] = "DiffusionFER test split (n=129: happy 51, neutral 53, angry 25)"
    print("DiffusionFER test: main acc %.4f %s | base acc %.4f %s | McNemar p=%.4g" % (
        s_test["models"]["main"]["point"]["accuracy"], s_test["models"]["main"]["ci95"]["accuracy"],
        s_test["models"]["baseline"]["point"]["accuracy"], s_test["models"]["baseline"]["ci95"]["accuracy"],
        s_test["mcnemar_exact"]["p_value_two_sided"]))

    # ---------------- FER-2013 zero-shot (n=3,965) ----------------
    from realfaces_eval import load_fer_test, dino_features
    imgs48, labs = load_fer_test()
    y2 = np.array(labs); y2_idx = np.array([CLASSES.index(c) for c in y2])
    pm2 = main_prob(model, tf, imgs48, device).argmax(1)
    Xf = dino_features(imgs48, device)
    pb2 = clf.predict_proba(Xf)[:, order]; base_pred2 = pb2.argmax(1)

    pd.DataFrame({"label": y2, "main_pred": [CLASSES[i] for i in pm2], "base_pred": [CLASSES[i] for i in base_pred2]}
                 ).to_csv(ROOT / "results" / "realfaces_predictions.csv", index=False)
    vals2, deltas2 = boot_summary(y2_idx, {"main": pm2, "baseline": base_pred2})
    s_fer = summarize(vals2, deltas2, names, y2_idx, {"main": pm2, "baseline": base_pred2})
    s_fer["dataset"] = "FER-2013 test, 3-class subset (n=3,965: happy 1,774, neutral 1,233, angry 958)"
    print("FER-2013 zero-shot: main acc %.4f %s | base acc %.4f %s | McNemar p=%.4g" % (
        s_fer["models"]["main"]["point"]["accuracy"], s_fer["models"]["main"]["ci95"]["accuracy"],
        s_fer["models"]["baseline"]["point"]["accuracy"], s_fer["models"]["baseline"]["ci95"]["accuracy"],
        s_fer["mcnemar_exact"]["p_value_two_sided"]))

    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "tools/stats_ci.py",
           "note": "frozen models, no refit; bootstrap CI 95% percentile; McNemar exact two-sided",
           "diffusionfer_test": s_test, "fer2013_zeroshot": s_fer}
    (ROOT / "results" / "ci_mcnemar.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote results/ci_mcnemar.json, results/test_predictions.csv, results/realfaces_predictions.csv")


if __name__ == "__main__":
    main()
