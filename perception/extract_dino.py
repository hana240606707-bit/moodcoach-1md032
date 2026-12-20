"""M1 / P3 (baseline step 1) — frozen DINOv3-small features for the 866 DiffusionFER images.

Model:  facebook/dinov3-vits16plus-pretrain-lvd1689m  (ViT-S/16+, 384-d, ~22 M params)
        NOT the 7B satellite model (facebook/dinov3-vit7b16-pretrain-sat493m).
Recipe: Lab 1 solved notebook, cells 69-71 (AutoImageProcessor + AutoModel -> pooler_output).

Run:     python perception/extract_dino.py
Reads:   data/manifest_3class.csv   (866 rows; face_found column kept for later filtering)
Writes:  results/dino_vits16plus_feats.npy   (866 x 384 float32, same row order as manifest)
         results/dino_feats_meta.json
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
MODEL_NAME = "facebook/dinov3-vits16plus-pretrain-lvd1689m"
BATCH = 32


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    manifest = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    n = len(manifest)

    t0 = time.perf_counter()
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
    print(f"model loaded on {device} ({time.perf_counter() - t0:.1f}s); images: {n}", flush=True)

    feats = []
    with torch.inference_mode():
        for i in range(0, n, BATCH):
            chunk = manifest.iloc[i:i + BATCH]
            imgs = [Image.open(A1 / p).convert("RGB") for p in chunk["path"]]
            inputs = processor(images=imgs, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            out = model(**inputs)
            f = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[:, 0]
            feats.append(f.float().cpu().numpy())
            if (i // BATCH) % 5 == 0:
                print(f"  {min(i + BATCH, n)}/{n}", flush=True)

    X = np.concatenate(feats, axis=0).astype(np.float32)
    assert X.shape == (n, 384), X.shape

    fp = ROOT / "results" / "dino_vits16plus_feats.npy"
    np.save(fp, X)
    sha = hashlib.sha256(fp.read_bytes()).hexdigest()[:16]

    meta = {
        "model": MODEL_NAME, "device": device, "dtype": "float32",
        "n_rows": int(n), "dim": int(X.shape[1]),
        "row_order": "same as data/manifest_3class.csv (866 rows)",
        "extraction": "AutoImageProcessor + AutoModel; out.pooler_output (CLS) ; batch 32; no augmentation; inference_mode",
        "sha256_16": sha, "created": datetime.now().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "script": "perception/extract_dino.py",
    }
    (ROOT / "results" / "dino_feats_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("features:", X.shape, "| std across dims mean %.3f" % float(X.std(axis=0).mean()))
    print("wrote:", fp)


if __name__ == "__main__":
    main()
