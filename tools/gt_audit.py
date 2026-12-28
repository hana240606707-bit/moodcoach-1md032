"""S2.5 — GT reliability audit: sample + blind rating sheet (for two human raters) + gallery.

Sample: 200 stratified images from the 861 usable rows (happy 67, neutral 67, angry 66; seed 42)
        + the 5 excluded non-face images (face_found == False) -> 205 items.

Outputs:
  results/gt_audit_sheet.csv    analyst copy: item_id, path, label, group, rater1_choice, rater2_choice, notes
  results/gt_audit_blind.csv    blind copy for raters: item_id, path, rater1_choice, rater2_choice (no label column)
  results/gt_audit_gallery.html local gallery with absolute file URLs (open in a browser)

Raters answer (blind): "Which emotion does this face show?"  -> happy | neutral | angry | unsure
Then:  python tools/gt_audit_kappa.py  -> results/gt_audit_kappa.json  (agreement + Cohen's kappa)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
CLASSES = ["happy", "neutral", "angry"]
PER_CLASS = {"happy": 67, "neutral": 67, "angry": 66}
SEED = 42


def main() -> None:
    man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
    ok = man[man["face_found"].astype(bool)].reset_index(drop=True)
    bad = man[~man["face_found"].astype(bool)].reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    parts = []
    for c in CLASSES:
        pool = ok[ok["label"] == c].reset_index(drop=True)
        pick = rng.choice(len(pool), size=PER_CLASS[c], replace=False)
        parts.append(pool.iloc[np.sort(pick)].assign(group="audit_sample"))
    sample = pd.concat(parts, ignore_index=True)
    ex = bad.assign(group="excluded_nonface")

    df = pd.concat([sample, ex], ignore_index=True)
    df.insert(0, "item_id", [f"A{i+1:03d}" for i in range(len(df))])
    df["rater1_choice"] = ""; df["rater2_choice"] = ""; df["rater1_note"] = ""; df["rater2_note"] = ""
    df["abs_path"] = [str(A1 / p) for p in df["path"]]

    full = df[["item_id", "path", "label", "group", "rater1_choice", "rater2_choice", "rater1_note", "rater2_note"]]
    full.to_csv(ROOT / "results" / "gt_audit_sheet.csv", index=False)
    blind = df[["item_id", "path", "rater1_choice", "rater2_choice", "rater1_note", "rater2_note"]]
    blind.to_csv(ROOT / "results" / "gt_audit_blind.csv", index=False)

    rows = []
    for _, r in df.iterrows():
        rows.append(f'<div style="display:inline-block;margin:4px;text-align:center">'
                    f'<img src="file:///{r["abs_path"].replace(chr(92), "/")}" width="112"><br>'
                    f'<b>{r["item_id"]}</b></div>')
    html = ("<html><body><h3>GT audit gallery — rate blindly (happy / neutral / angry / unsure) into gt_audit_blind.csv"
            " by item_id</h3>" + "".join(rows) + "</body></html>")
    (ROOT / "results" / "gt_audit_gallery.html").write_text(html, encoding="utf-8")

    print("audit sample:", len(sample), dict(sample["label"].value_counts()),
          "| excluded non-face:", len(ex), "| total:", len(df))
    print("wrote results/gt_audit_sheet.csv, gt_audit_blind.csv, gt_audit_gallery.html")


if __name__ == "__main__":
    main()
