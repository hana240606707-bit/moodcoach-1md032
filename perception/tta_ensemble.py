"""S3.1 TTA + S3.2 ensemble on the held-out test split (n = 129; frozen models only).

S3.1 TTA (horizontal flip, probability averaging):
   main   : ResNet-18 probs averaged over the image and its mirror image
   base   : DINOv3-vits16plus frozen features of the flipped image -> same LogReg -> averaged probs
S3.2 Ensemble: equal-weight probability average of the TTA versions of main + baseline
   (and a plain average without TTA for reference).

Writes: results/tta_results.json, results/ensemble_results.json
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
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "perception"))
sys.path.insert(0, str(ROOT / "tools"))
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CKPT = ROOT / "checkpoints" / "final_3class.pt"
CLASSES = ["happy", "neutral", "angry"]
MEAN = [0.485, 0.456, 0.406]; STD = [0.229, 0.224, 0.225]


def metrics(y_true, y_pred) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, labels=CLASSES, average="macro")), 4),
            "recall": {c: round(float(r[i]), 4) for i, c in enumerate(CLASSES)}}


@torch.inference_mode()
def main_probs(model, tf, imgs, device, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([tf(im) for im in imgs[i:i + bs]]).to(device)
        out.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(out, 0)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = resnet18(weights=None); model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()

    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)
    te = man[man["split"] == "test"].reset_index(drop=True)
    y = te["label"].tolist()
    imgs = [Image.open(A1 / p).convert("RGB") for p in te["path"]]
    imgs_f = [ImageOps.mirror(im) for im in imgs]

    # --- main probabilities (original, flipped, TTA)
    pm = main_probs(model, tf, imgs, device)
    pm_f = main_probs(model, tf, imgs_f, device)
    pm_tta = 0.5 * (pm + pm_f)

    # --- baseline: LogReg on frozen DINO features
    keep = pd.read_csv(ROOT / "data" / "manifest_3class.csv")["face_found"].astype(bool).to_numpy()
    Xd = np.load(ROOT / "results" / "dino_vits16plus_feats.npy")[keep]
    te_mask = (man["split"] == "test").to_numpy()
    tr_mask = (man["split"] == "train").to_numpy()
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=5000))
    clf.fit(Xd[tr_mask], man["label"].to_numpy()[tr_mask])
    order = [list(clf.classes_).index(c) for c in CLASSES]
    pb = clf.predict_proba(Xd[te_mask])[:, order]

    from realfaces_eval import dino_features          # uses the cached DINOv3 model + processor
    Xf = dino_features(imgs_f, device)                # 129 x 384 features of the flipped test images
    pb_f = clf.predict_proba(Xf)[:, order]
    pb_tta = 0.5 * (pb + pb_f)

    def pred(p):
        return [CLASSES[i] for i in p.argmax(1)]

    tta = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/tta_ensemble.py",
           "split": "DiffusionFER test (n=129); frozen models; no refit",
           "main": {"raw": metrics(y, pred(pm)), "hflip": metrics(y, pred(pm_f)), "tta": metrics(y, pred(pm_tta))},
           "baseline": {"raw": metrics(y, pred(pb)), "hflip": metrics(y, pred(pb_f)), "tta": metrics(y, pred(pb_tta))}}
    (ROOT / "results" / "tta_results.json").write_text(json.dumps(tta, indent=2), encoding="utf-8")
    print("TTA main  raw %.4f -> tta %.4f (macro-F1)" % (tta["main"]["raw"]["macro_f1"], tta["main"]["tta"]["macro_f1"]))
    print("TTA base  raw %.4f -> tta %.4f" % (tta["baseline"]["raw"]["macro_f1"], tta["baseline"]["tta"]["macro_f1"]))

    # --- S3.2 ensemble (equal weights)
    ens_tt = 0.5 * (pm_tta + pb_tta)
    ens_raw = 0.5 * (pm + pb)
    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/tta_ensemble.py",
           "split": "DiffusionFER test (n=129)",
           "members": {"main_tta": metrics(y, pred(pm_tta)), "baseline_tta": metrics(y, pred(pb_tta))},
           "ensemble_equal_weights_tta": metrics(y, pred(ens_tt)),
           "ensemble_equal_weights_raw": metrics(y, pred(ens_raw))}
    # paired bootstrap CI for the ensemble vs its best member (accuracy, macro-F1)
    try:
        from stats_ci import boot_summary, summarize
        y_idx = np.array([CLASSES.index(c) for c in y])
        preds = {"ens": ens_tt.argmax(1), "main": pm_tta.argmax(1)}
        vals, deltas = boot_summary(y_idx, preds, n_boot=2000)
        s = summarize(vals, deltas, ["ens", "main"], y_idx, preds)
        out["bootstrap_ens_vs_main_tta"] = {"delta_accuracy_ci95": s["delta_first_minus_second"]["accuracy"]["ci95"],
                                             "delta_macro_f1_ci95": s["delta_first_minus_second"]["macro_f1"]["ci95"],
                                             "mcnemar_p": s["mcnemar_exact"]["p_value_two_sided"],
                                             "n_boot": 2000}
    except Exception as e:
        out["bootstrap_error"] = str(e)
    (ROOT / "results" / "ensemble_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Ensemble (TTA): acc %.4f macro-F1 %.4f" % (out["ensemble_equal_weights_tta"]["accuracy"], out["ensemble_equal_weights_tta"]["macro_f1"]))
    print("Ensemble (raw): acc %.4f macro-F1 %.4f" % (out["ensemble_equal_weights_raw"]["accuracy"], out["ensemble_equal_weights_raw"]["macro_f1"]))
    print("wrote results/tta_results.json, results/ensemble_results.json")


if __name__ == "__main__":
    main()
