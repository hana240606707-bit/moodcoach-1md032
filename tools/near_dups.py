"""S1.4 — near-duplicate check with dHash (64-bit) on the 3-class DiffusionFER subset.

dHash: grayscale -> resize 9x8 -> compare adjacent pixels (8 horizontal comparisons x 8 rows = 64 bits).
Near-duplicate pair: Hamming distance <= 6 bits (threshold fixed in the plan).
Reports all pairs <= 6, whether any pair crosses the train/val/test split (leakage risk) and the
distance distribution summary.

Run:    python tools/near_dups.py
Writes: results/near_dups.json
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
THRESHOLD = 6


def dhash(path: Path) -> np.ndarray:
    im = Image.open(path).convert("L").resize((9, 8), Image.BILINEAR)
    a = np.asarray(im, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).astype(np.uint8).reshape(-1)      # 64 bits


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    n = len(df)
    bits = np.stack([dhash(A1 / p) for p in df["path"]]).astype(np.int16)   # (n, 64)
    ones = bits.sum(1).astype(np.int32)
    dist = ones[:, None] + ones[None, :] - 2 * (bits @ bits.T)              # (n, n) Hamming

    iu = np.triu_indices(n, k=1)
    d = dist[iu]
    pairs = [(int(i), int(j), int(dist[i, j])) for i, j in zip(*iu) if dist[i, j] <= THRESHOLD]
    crosses = [(df.iloc[i]["path"], df.iloc[j]["path"], int(k),
                df.iloc[i]["split"], df.iloc[j]["split"], df.iloc[i]["label"], df.iloc[j]["label"])
               for i, j, k in pairs if df.iloc[i]["split"] != df.iloc[j]["split"]]

    hist = Counter()
    for lo, hi in [(0, 0), (1, 3), (4, 6), (7, 10), (11, 15), (16, 20), (21, 64)]:
        hist[f"{lo}-{hi}"] = int(((d >= lo) & (d <= hi)).sum())

    out = {
        "created": datetime.now().isoformat(timespec="seconds"), "script": "tools/near_dups.py",
        "method": "dHash 64-bit (9x8 grayscale, horizontal gradient)", "threshold_hamming": THRESHOLD,
        "n_images": int(n), "n_pairs_total": int(len(d)),
        "min_hamming": int(d.min()), "median_hamming": float(np.median(d)),
        "n_pairs_le_threshold": len(pairs),
        "n_cross_split_pairs_le_threshold": len(crosses),
        "pairs_le_threshold": [{"path_a": str(df.iloc[i]['path']), "path_b": str(df.iloc[j]['path']),
                                "hamming": k, "label_a": str(df.iloc[i]['label']),
                                "label_b": str(df.iloc[j]['label']),
                                "split_a": str(df.iloc[i]['split']), "split_b": str(df.iloc[j]['split'])}
                               for i, j, k in pairs][:200],
        "cross_split_pairs": [list(map(str, c)) for c in crosses][:200],
        "distance_histogram": hist,
        "verdict": ("NO cross-split near-duplicates at dHash <= %d" % THRESHOLD) if not crosses
                   else ("WARNING: %d cross-split near-duplicate pairs" % len(crosses)),
    }
    # converging evidence: DINOv3 feature cosine similarity for flagged pairs vs random pairs
    try:
        F = np.load(ROOT / "results" / "dino_vits16plus_feats.npy")
        F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
        rng = np.random.default_rng(0)
        rnd = rng.integers(0, n, size=(20000, 2))
        rnd = rnd[rnd[:, 0] != rnd[:, 1]]
        cos_rand = (F[rnd[:, 0]] * F[rnd[:, 1]]).sum(1)
        cos_flag = np.array([(F[i] * F[j]).sum() for i, j, k in pairs]) if pairs else np.array([])
        cos_all = F @ F.T
        np.fill_diagonal(cos_all, -1)
        iu = np.triu_indices(n, 1)
        splits = df["split"].to_numpy(); labels = df["label"].to_numpy()
        blocks = {}
        for th in (0.95, 0.90):
            sel = np.where(np.triu(cos_all, 1)[iu] >= th)[0]
            cross = [k for k in sel if splits[iu[0][k]] != splits[iu[1][k]]]
            blocks[f"cos>={th}"] = {"n_pairs": int(len(sel)), "n_cross_split": int(len(cross)),
                                    "n_same_label": int(sum(labels[iu[0][k]] == labels[iu[1][k]] for k in sel))}
            if th == 0.95:
                blocks["pairs_cos>=0.95"] = [{"cos": round(float(cos_all[iu[0][k], iu[1][k]]), 4),
                                              "a": str(df.iloc[iu[0][k]]["path"]), "sa": str(splits[iu[0][k]]), "la": str(labels[iu[0][k]]),
                                              "b": str(df.iloc[iu[1][k]]["path"]), "sb": str(splits[iu[1][k]]), "lb": str(labels[iu[1][k]])}
                                             for k in sel][:50]
        out["dino_cosine_check"] = {
            "flagged_pairs_mean_cos": round(float(cos_flag.mean()), 4) if len(cos_flag) else None,
            "random_pairs_mean_cos": round(float(cos_rand.mean()), 4),
            "max_cos_any_pair": round(float(cos_all.max()), 4),
            **blocks,
            "note": "high cosine (>=0.95) = same-looking face (likely same prompt / same-looking identity); not a pixel duplicate",
        }
    except Exception as e:
        out["dino_cosine_check"] = {"error": str(e)}
    out["visual_note"] = ("dHash <= 6 is a coarse signal on face crops: visual inspection of the 11 pairs with hamming <= 3 "
                          "shows very similar-looking faces (same prompt/appearance), not identical images; "
                          "MD5 duplicates = 0. Implication: the release has no identity/prompt metadata, so a "
                          "same-looking-face leakage across splits cannot be excluded -> limitation stands.")
    (ROOT / "results" / "near_dups.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"n={n} pairs={len(d)} min_dist={out['min_hamming']} pairs<= {THRESHOLD}: {len(pairs)} | cross-split: {len(crosses)}")
    print("histogram:", dict(hist))
    print("verdict:", out["verdict"])
    if pairs[:5]:
        for p in out["pairs_le_threshold"][:5]:
            print("  ", p)


if __name__ == "__main__":
    main()
