"""Build Table 1 (Metric 1) from results JSON.

If results/offline_test.json exists -> prints the TEST table (Table 1 of the report, after 2 Jan).
Otherwise -> prints a VAL placeholder table so the layout can be fixed now.

Run:      python tools/make_table1.py
Writes:   results/table1_test.csv  (or results/table1_val_placeholder.csv) + markdown on stdout
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["happy", "neutral", "angry"]


def main() -> None:
    res = ROOT / "results"
    if (res / "offline_test.json").exists():
        d = json.loads((res / "offline_test.json").read_text(encoding="utf-8"))
        main_m = d["main_resnet18_finetuned"]
        base_m = d["baseline_dinov3_frozen_logreg_C0.01"]
        tag, n, sup = "test", d["n"], d["class_support"]
        out = res / "table1_test.csv"
    else:
        main_m = json.loads((res / "offline_val_main.json").read_text(encoding="utf-8"))["val"]
        base_m = json.loads((res / "offline_val_baseline.json").read_text(encoding="utf-8"))["val"]
        tag, n = "val_placeholder", sum(main_m["per_class"][c]["support"] for c in CLASSES)
        sup = {c: main_m["per_class"][c]["support"] for c in CLASSES}
        out = res / "table1_val_placeholder.csv"

    # column order: (name, BASELINE value, MAIN value)
    rows = [
        ("Accuracy", base_m["accuracy"], main_m["accuracy"]),
        ("Balanced accuracy", base_m["balanced_accuracy"], main_m["balanced_accuracy"]),
        ("Macro-F1", base_m["macro_f1"], main_m["macro_f1"]),
    ] + [(f"Recall — {c} (n={sup[c]})", base_m["per_class"][c]["recall"], main_m["per_class"][c]["recall"]) for c in CLASSES]

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Metric (%s, N=%d)" % (tag, n), "Baseline: DINOv3 frozen + LogReg", "Main: ResNet-18 fine-tuned"])
        for name, mm, bb in rows:
            w.writerow([name, f"{mm:.3f}", f"{bb:.3f}"])

    print(f"Table 1 [{tag}, N={n}]")
    print(f"| Metric | Baseline: DINOv3 frozen + LogReg | Main: ResNet-18 fine-tuned |")
    print("|---|---|---|")
    for name, mm, bb in rows:
        print(f"| {name} | {mm:.3f} | {bb:.3f} |")
    print("wrote:", out)


if __name__ == "__main__":
    main()
