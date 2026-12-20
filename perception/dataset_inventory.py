"""M1 / P1 — build the 3-class split + dataset inventory from Assignment 1's manifest.

Run:      python perception/dataset_inventory.py
Reads:    assignment1/output/task2/manifest.csv  (7 classes, seed-42 70/15/15 split)
Writes:   data/splits.csv                (866 rows: path,label,split)
          results/inventory.json         (counts, duplicates, image stats, prefix check)
          results/class_distribution.png

Notes
- The split is INHERITED from Assignment 1 (train_test_split, random_state=42, stratified).
  We only filter to happy / neutral / angry -> 866 images (606 / 130 / 130).
- Ground truth = folder name (A1 Task 2 finding: dataset_sheet `expression` column is inconsistent).
- Test rows are locked until 2 Jan (P4). This script only counts them.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]          # ...\project_m1
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
MANIFEST = A1 / "output" / "task2" / "manifest.csv"

CLASSES = ["happy", "neutral", "angry"]
SEED = 42                                          # inherited from Assignment 1
SPLIT_ORDER = ["train", "val", "test"]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    df = pd.read_csv(MANIFEST)
    n_all = len(df)

    sub = df[df["label"].isin(CLASSES)].copy()
    sub["abspath"] = sub["path"].map(lambda s: A1 / str(s).replace("\\", "/"))
    sub["exists"] = sub["abspath"].map(lambda p: p.exists())
    missing = sub.loc[~sub["exists"], "path"].tolist()
    sub = sub[sub["exists"]].copy()

    # ---- counts
    crosstab = pd.crosstab(sub["label"], sub["split"]).reindex(
        index=CLASSES, columns=SPLIT_ORDER, fill_value=0
    )
    per_class = sub["label"].value_counts().reindex(CLASSES).to_dict()
    per_split = sub["split"].value_counts().reindex(SPLIT_ORDER).to_dict()

    # ---- duplicates (exact MD5)
    md5_by_file = {str(p): md5(p) for p in sub["abspath"]}
    groups = defaultdict(list)
    for p_str, h in md5_by_file.items():
        groups[h].append(p_str)
    dup_groups = {h: v for h, v in groups.items() if len(v) > 1}
    # for the record: duplicates in the full 7-class release as well
    all_paths = [A1 / str(s).replace("\\", "/") for s in df["path"]]
    all_md5 = defaultdict(list)
    for p in all_paths:
        if p.exists():
            all_md5[md5(p)].append(str(p))
    dup_all = {h: v for h, v in all_md5.items() if len(v) > 1}

    # ---- filename-prefix grouping check (<prefix>_<n>.png)
    pref_class = defaultdict(set)
    for _, r in sub.iterrows():
        stem = Path(str(r["path"]).replace("\\", "/")).stem
        prefix = stem.rsplit("_", 1)[0]
        pref_class[prefix].add(r["label"])
    cross_class_prefixes = sorted(k for k, v in pref_class.items() if len(v) > 1)

    # ---- image stats
    sizes = Counter()
    modes = Counter()
    for p in sub["abspath"]:
        with Image.open(p) as im:
            sizes[f"{im.size[0]}x{im.size[1]}"] += 1
            modes[im.mode] += 1

    imbalance = max(per_class.values()) / min(per_class.values())

    # ---- write splits.csv  (path kept relative to assignment1/, forward slashes)
    out = sub[["path", "label", "split"]].copy()
    out["path"] = out["path"].str.replace("\\", "/", regex=False)
    out = out.sort_values(["split", "label", "path"]).reset_index(drop=True)
    out.to_csv(ROOT / "data" / "splits.csv", index=False)

    # ---- figure
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = range(len(CLASSES))
    w = 0.26
    colors = {"train": "#4c72b0", "val": "#dd8452", "test": "#55a868"}
    for i, s in enumerate(SPLIT_ORDER):
        vals = [int(crosstab.loc[c, s]) for c in CLASSES]
        bars = ax.bar([xi + (i - 1) * w for xi in x], vals, width=w, label=s, color=colors[s])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 3, str(v), ha="center", va="bottom", fontsize=8)
    ax.set_xticks(list(x))
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("images")
    ax.set_title("DiffusionFER 3-class subset — class × split (n = %d)" % len(out))
    ax.legend(frameon=False)
    ax.set_ylim(0, max(crosstab.values.max() for _ in [0]) * 1.15)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "class_distribution.png", dpi=150)
    plt.close(fig)

    # ---- inventory.json
    inventory = {
        "dataset": "DiffusionFER — DiffusionEmotion_S (cropped), 3-class subset",
        "source_manifest": str(MANIFEST),
        "created": datetime.now().isoformat(timespec="seconds"),
        "script": "perception/dataset_inventory.py",
        "split_inherited_from": "Assignment 1 Task 2 manifest (train_test_split, seed 42, stratified)",
        "seed": SEED,
        "n_in_manifest_7class": int(n_all),
        "n_selected_3class": int(len(out)),
        "classes": CLASSES,
        "counts_per_class": {k: int(v) for k, v in per_class.items()},
        "counts_per_split": {k: int(v) for k, v in per_split.items()},
        "crosstab_class_x_split": crosstab.astype(int).to_dict(),
        "imbalance_max_over_min": round(float(imbalance), 3),
        "missing_files": missing,
        "md5_duplicates_3class": {"n_files": len(md5_by_file), "n_unique_md5": len(groups), "n_dup_groups": len(dup_groups)},
        "md5_duplicates_full_7class": {"n_files": sum(len(v) for v in all_md5.values()), "n_dup_groups": len(dup_all)},
        "filename_prefix_shared_across_classes": cross_class_prefixes,
        "image_sizes": dict(sizes),
        "image_modes": dict(modes),
        "identity_or_prompt_metadata_in_release": False,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    # ---- console summary
    print("manifest rows (7-class):", n_all)
    print("selected (3-class):", len(out), "| missing files:", len(missing))
    print(crosstab)
    print("per class:", per_class, "| imbalance: %.2f:1" % imbalance)
    print("MD5 dup groups (3-class):", len(dup_groups), "| (full 7-class):", len(dup_all))
    print("prefixes shared across classes:", cross_class_prefixes)
    print("sizes:", dict(sizes), "| modes:", dict(modes))
    print("wrote:", ROOT / "data" / "splits.csv")
    print("wrote:", ROOT / "results" / "inventory.json")
    print("wrote:", ROOT / "results" / "class_distribution.png")


if __name__ == "__main__":
    main()
