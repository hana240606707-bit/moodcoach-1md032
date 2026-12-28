"""Table 1 with 95% bootstrap CI (reads results/ci_mcnemar.json).

Run:    python tools/make_table1_ci.py
Writes: results/table1_test_with_ci.csv  + prints the markdown table
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROWS = [("Accuracy", "accuracy"), ("Balanced accuracy", "balanced_accuracy"), ("Macro-F1", "macro_f1"),
        ("Recall — happy", "recall_happy"), ("Recall — neutral", "recall_neutral"), ("Recall — angry", "recall_angry")]


def main() -> None:
    d = json.loads((ROOT / "results" / "ci_mcnemar.json").read_text(encoding="utf-8"))
    t = d["diffusionfer_test"]
    main, base = t["models"]["main"], t["models"]["baseline"]
    out = ROOT / "results" / "table1_test_with_ci.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "baseline", "baseline_ci_lo", "baseline_ci_hi", "main", "main_ci_lo", "main_ci_hi"])
        for label, key in ROWS:
            pt_b, pt_m = base["point"].get(key, None), main["point"].get(key, None)
            if pt_b is None:                              # per-class recall stored nested
                c = key.split("_", 1)[1]
                pt_b = base["point"]["per_class_recall"][c]; pt_m = main["point"]["per_class_recall"][c]
            w.writerow([label, pt_b, base["ci95"][key][0], base["ci95"][key][1], pt_m, main["ci95"][key][0], main["ci95"][key][1]])
    print("| Metric (test, N = 129) | Baseline: DINOv3 frozen + LogReg | Main: ResNet-18 fine-tuned |")
    print("|---|---|---|")
    for label, key in ROWS:
        pt_b, pt_m = base["point"].get(key), main["point"].get(key)
        if pt_b is None:
            c = key.split("_", 1)[1]
            pt_b = base["point"]["per_class_recall"][c]; pt_m = main["point"]["per_class_recall"][c]
        print(f"| {label} | {pt_b:.3f} [{base['ci95'][key][0]:.3f}, {base['ci95'][key][1]:.3f}] | "
              f"{pt_m:.3f} [{main['ci95'][key][0]:.3f}, {main['ci95'][key][1]:.3f}] |")
    dd = t["delta_first_minus_second"]["accuracy"]; mm = t["delta_first_minus_second"]["macro_f1"]
    print(f"\nDelta (main - baseline): accuracy {dd['point']:.3f} [{dd['ci95'][0]:.3f}, {dd['ci95'][1]:.3f}], "
          f"macro-F1 {mm['point']:.3f} [{mm['ci95'][0]:.3f}, {mm['ci95'][1]:.3f}]; "
          f"McNemar exact p = {t['mcnemar_exact']['p_value_two_sided']:.3g}")
    print("wrote:", out)


if __name__ == "__main__":
    main()
