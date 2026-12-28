"""S2.2 — Calibration + selective prediction for the frozen main model (ResNet-18, epoch 8).

- Temperature scaling: fit T on the VAL split (minimise NLL); apply to the TEST logits.
- ECE (15 bins), Brier score, reliability diagram (raw vs temperature-scaled).
- Risk–coverage curve on test (confidence threshold sweep): accuracy of the kept subset vs coverage.
- Map the smoothing threshold used by the live pipeline (min_conf = 0.60 on raw softmax) to the
  calibrated probability threshold tau: the tau with the same coverage on val.

Run:    python perception/calibration.py
Writes: results/calibration.json
        results/calibration_reliability.png
        results/risk_coverage.png
"""
from __future__ import annotations

import json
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
from scipy.optimize import minimize_scalar
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CKPT = ROOT / "checkpoints" / "final_3class.pt"
CLASSES = ["happy", "neutral", "angry"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
LIVE_THRESHOLD = 0.60


@torch.inference_mode()
def logits_of(model, tf, paths, device, bs=64):
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([tf(Image.open(A1 / p).convert("RGB")) for p in paths[i:i + bs]]).to(device)
        out.append(model(x).cpu().numpy())
    return np.concatenate(out, 0)


def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(z, y, T=1.0):
    p = softmax(z, T)
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1))))


def ece(conf, correct, n_bins=15):
    bins = np.linspace(0, 1, n_bins + 1)
    out, rel = 0.0, []
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if m.sum() == 0:
            continue
        acc_b, conf_b = correct[m].mean(), conf[m].mean()
        out += abs(acc_b - conf_b) * m.sum() / len(conf)
        rel.append({"bin_lo": round(float(bins[i]), 3), "bin_hi": round(float(bins[i + 1]), 3),
                    "n": int(m.sum()), "acc": round(float(acc_b), 4), "conf": round(float(conf_b), 4)})
    return float(out), rel


def brier(p, y):
    yh = np.eye(3)[y]
    return float(np.mean(np.sum((p - yh) ** 2, axis=1)))


def risk_coverage(conf, correct):
    order = np.argsort(-conf)
    c = correct[order]
    cov = np.arange(1, len(c) + 1) / len(c)
    risk = 1 - np.cumsum(c) / np.arange(1, len(c) + 1)
    return cov.tolist(), risk.tolist()


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = resnet18(weights=None); model.fc = nn.Linear(model.fc.in_features, 3)
    model.load_state_dict(ck["state_dict"]); model.to(device).eval()

    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    man = man[man["face_found"].astype(bool)].reset_index(drop=True)
    va = man[man["split"] == "val"].reset_index(drop=True)
    te = man[man["split"] == "test"].reset_index(drop=True)
    yv = np.array([CLASSES.index(c) for c in va["label"]]); yt = np.array([CLASSES.index(c) for c in te["label"]])

    zv = logits_of(model, tf, va["path"].tolist(), device)
    zt = logits_of(model, tf, te["path"].tolist(), device)

    # temperature scaling on val (minimise NLL)
    res = minimize_scalar(lambda t: nll(zv, yv, t), bounds=(0.05, 10.0), method="bounded")
    T = float(res.x)

    pv_raw, pv_cal = softmax(zv, 1.0), softmax(zv, T)
    pt_raw, pt_cal = softmax(zt, 1.0), softmax(zt, T)
    conf_raw = pt_raw.max(1); conf_cal = pt_cal.max(1)
    correct = (pt_raw.argmax(1) == yt).astype(float)

    ece_raw, rel_raw = ece(conf_raw, correct)
    ece_cal, rel_cal = ece(conf_cal, correct)
    brier_raw, brier_cal = brier(pt_raw, yt), brier(pt_cal, yt)

    # tau: calibrated threshold with the same coverage as raw 0.60 on VAL
    cov_val_raw = float((pv_raw.max(1) >= LIVE_THRESHOLD).mean())
    cv = pv_cal.max(1)
    tau = float(np.quantile(cv, 1 - cov_val_raw)) if 0 < cov_val_raw < 1 else float(np.median(cv))
    cov_test_at_tau = float((conf_cal >= tau).mean())
    acc_test_at_tau = float(correct[conf_cal >= tau].mean()) if (conf_cal >= tau).any() else None
    cov_test_raw = float((conf_raw >= LIVE_THRESHOLD).mean())
    acc_test_raw = float(correct[conf_raw >= LIVE_THRESHOLD].mean()) if (conf_raw >= LIVE_THRESHOLD).any() else None

    # baseline ECE for reference (max-prob from test_predictions.csv)
    tp = pd.read_csv(ROOT / "results" / "test_predictions.csv")
    bcorr = (tp["base_pred"].to_numpy() == tp["label"].to_numpy()).astype(float)
    ece_base, _ = ece(tp["base_conf"].to_numpy(), bcorr)

    cov_r, risk_r = risk_coverage(conf_raw, correct)
    cov_c, risk_c = risk_coverage(conf_cal, correct)

    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "perception/calibration.py",
           "model": "checkpoints/final_3class.pt", "n_val": len(yv), "n_test": len(yt),
           "temperature": round(T, 4), "nll_val_raw": round(nll(zv, yv, 1.0), 4), "nll_val_cal": round(nll(zv, yv, T), 4),
           "test": {"ece_raw": round(ece_raw, 4), "ece_calibrated": round(ece_cal, 4),
                    "brier_raw": round(brier_raw, 4), "brier_calibrated": round(brier_cal, 4),
                    "accuracy_unchanged": round(float(correct.mean()), 4)},
           "baseline_reference": {"ece_uncalibrated_test": round(ece_base, 4)},
           "threshold_map": {"raw_threshold_used_in_live": LIVE_THRESHOLD,
                             "coverage_on_val_at_raw_threshold": round(cov_val_raw, 4),
                             "calibrated_tau_equivalent": round(tau, 4),
                             "coverage_on_test_raw": round(cov_test_raw, 4),
                             "accuracy_on_test_raw_above_threshold": round(acc_test_raw, 4),
                             "coverage_on_test_at_tau": round(cov_test_at_tau, 4),
                             "accuracy_on_test_at_tau": round(acc_test_at_tau, 4)},
           "reliability_curve": {"raw": rel_raw, "calibrated": rel_cal}}
    (ROOT / "results" / "calibration.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # ---- figure: reliability diagrams
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6))
    for ax, rel, title, e in [(axes[0], rel_raw, "raw softmax", ece_raw), (axes[1], rel_cal, f"temperature-scaled (T={T:.2f})", ece_cal)]:
        xs = [0.5 * (r["bin_lo"] + r["bin_hi"]) for r in rel]; ys = [r["acc"] for r in rel]
        ax.plot([0, 1], [0, 1], ls="--", color="gray", lw=1)
        ax.scatter(xs, ys, s=[max(8, r["n"] * 1.2) for r in rel])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
        ax.set_title(f"{title}\nECE = {e:.3f}")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "calibration_reliability.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.plot(cov_r, risk_r, label="raw")
    ax.plot(cov_c, risk_c, label=f"T = {T:.2f}")
    ax.set_xlabel("coverage"); ax.set_ylabel("error on the kept subset")
    ax.set_title("Risk–coverage curve (test, n=129)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(ROOT / "results" / "risk_coverage.png", dpi=150); plt.close(fig)

    print(f"T = {T:.4f} | ECE raw {ece_raw:.4f} -> calibrated {ece_cal:.4f} | Brier {brier_raw:.4f} -> {brier_cal:.4f}")
    print("baseline ECE (uncalibrated, test):", round(ece_base, 4))
    print("threshold map:", out["threshold_map"])
    print("wrote results/calibration.json (+2 figures)")


if __name__ == "__main__":
    main()
