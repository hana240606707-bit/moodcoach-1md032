"""S2.5 — compute the GT-audit agreement statistics after two raters filled the sheet.

Input : results/gt_audit_sheet.csv   (rater1_choice, rater2_choice in {happy, neutral, angry, unsure, ""})
Output: results/gt_audit_kappa.json   (only when at least some ratings are present)

Reports
  - rater coverage (how many items rated)
  - each rater's "match rate" = fraction of their choices equal to the dataset label (unsure excluded)
  - inter-rater agreement: raw % (both non-blank, same category), Cohen's kappa (4 categories: 3 emotions + unsure)
  - agreement on the binary "does this match the label" question (match vs mismatch) -> Cohen's kappa
  - disagreement lists: rater1 vs rater2, and vs the dataset label
  - per-class breakdown (dataset label -> how often raters agreed with it)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["happy", "neutral", "angry"]
VALID = set(CLASSES + ["unsure"])


def main() -> None:
    df = pd.read_csv(ROOT / "results" / "gt_audit_sheet.csv", dtype=str).fillna("")
    for c in ("rater1_choice", "rater2_choice"):
        df[c] = df[c].str.strip().str.lower()
    df = df[df["rater1_choice"].isin(VALID) | df["rater2_choice"].isin(VALID)]
    if df.empty:
        print("no ratings yet — fill rater1_choice / rater2_choice in results/gt_audit_sheet.csv (values: "
              "happy/neutral/angry/unsure), then re-run.")
        return

    both = df[(df["rater1_choice"].isin(VALID)) & (df["rater2_choice"].isin(VALID))]
    r1 = df[df["rater1_choice"].isin(VALID)]
    r2 = df[df["rater2_choice"].isin(VALID)]

    def match_rate(sub, col):
        s = sub[sub[col] != "unsure"]
        return round(float((s[col] == s["label"]).mean()), 4) if len(s) else None

    k_all = cohen_kappa_score(both["rater1_choice"], both["rater2_choice"]) if len(both) else None
    m1 = (both["rater1_choice"] == both["label"]).astype(int)
    m2 = (both["rater2_choice"] == both["label"]).astype(int)
    k_bin = cohen_kappa_score(m1, m2) if len(both) else None
    raw_agree = round(float((both["rater1_choice"] == both["rater2_choice"]).mean()), 4) if len(both) else None

    per_class = {}
    for c in CLASSES:
        s = both[both["label"] == c]
        per_class[c] = {"n": int(len(s)),
                        "rater1_match": round(float((s["rater1_choice"] == c).mean()), 4) if len(s) else None,
                        "rater2_match": round(float((s["rater2_choice"] == c).mean()), 4) if len(s) else None}

    out = {"created": datetime.now().isoformat(timespec="seconds"), "script": "tools/gt_audit_kappa.py",
           "n_items": int(len(df)), "n_both_rated": int(len(both)),
           "rater1_match_rate_vs_label": match_rate(r1, "rater1_choice"),
           "rater2_match_rate_vs_label": match_rate(r2, "rater2_choice"),
           "inter_rater_raw_agreement": raw_agree,
           "inter_rater_cohen_kappa_4cat": None if k_all is None else round(float(k_all), 4),
           "binary_match_vs_label_cohen_kappa": None if k_bin is None else round(float(k_bin), 4),
           "per_class": per_class,
           "disagreement_examples": both[both["rater1_choice"] != both["rater2_choice"]]
               [["item_id", "label", "rater1_choice", "rater2_choice"]].head(30).to_dict(orient="records"),
           "rater_vs_label_errors_rater1": both[both["rater1_choice"] != both["label"]]
               [["item_id", "label", "rater1_choice", "rater2_choice"]].head(30).to_dict(orient="records")}
    (ROOT / "results" / "gt_audit_kappa.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_items", "n_both_rated", "rater1_match_rate_vs_label",
                                          "rater2_match_rate_vs_label", "inter_rater_raw_agreement",
                                          "inter_rater_cohen_kappa_4cat", "binary_match_vs_label_cohen_kappa")}, indent=2))


if __name__ == "__main__":
    main()
