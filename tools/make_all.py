"""S1.3 — one command to re-run the A-group results.

Default (quick, deterministic, ~3-5 min):
    1. perception/dataset_inventory.py      -> data/splits.csv, results/inventory.json, class_distribution.png
    2. perception/detect_check.py           -> results/detect_check.json, data/manifest_3class.csv
    3. perception/evaluate.py --split val   -> results/eval_check_val.json (dry run, never the test split)
    4. perception/stress_test.py            -> results/degradation_stress.json (proxy)
    5. tools/latency_summary.py ... --warmup 5  (only if logs/latency_*.jsonl exist)
    6. tools/make_table1.py / make_table1_ci.py
    7. tools/stats_ci.py                    -> results/ci_mcnemar.json (bootstrap CI + McNemar)
    8. tools/near_dups.py                   -> results/near_dups.json
    9. tools/number_check.py                -> docs/number_check_report.md
   10. python -m unittest discover tests

--full (WARNING: retrains models and re-runs the one-shot test; overwrites checkpoints/results):
    perception/extract_dino.py, train_baseline.py, train_main.py, evaluate.py --split test --confirm-test-run,
    perception/realfaces_eval.py

Usage:  python tools/make_all.py [--full]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd: list[str], label: str) -> None:
    t0 = time.time()
    print(f"\n=== {label} ===", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    r = subprocess.run([PY] + cmd, cwd=ROOT, env=env)
    print(f"--- {label}: exit {r.returncode} ({time.time() - t0:.1f}s)", flush=True)
    if r.returncode != 0:
        raise SystemExit(f"step failed: {label}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="also retrain models and re-run the one-shot test")
    a = ap.parse_args()

    quick = [
        (["perception/dataset_inventory.py"], "P1 dataset inventory"),
        (["perception/detect_check.py"], "P2 detection check"),
        (["perception/evaluate.py", "--split", "val"], "P4 dry run (val)"),
        (["perception/stress_test.py"], "P7 degradation proxy"),
        (["tools/make_table1.py"], "Table 1 (point)"),
        (["tools/make_table1_ci.py"], "Table 1 (with CI)"),
        (["tools/stats_ci.py"], "S1.1 bootstrap CI + McNemar"),
        (["tools/near_dups.py"], "S1.4 dHash near-duplicates"),
        (["tools/number_check.py"], "number check"),
    ]
    # canonical latency sessions used in the report (the exploratory probe runs are not included)
    CANON = ["live_webcam_12s", "stream_test129"]
    logs = sorted((ROOT / "logs").glob("latency_*.jsonl"))
    present = [p.stem.replace("latency_", "") for p in logs]
    use = [s for s in CANON if s in present]
    if use:
        quick.insert(4, (["tools/latency_summary.py", "--sessions", ",".join(use), "--warmup", "5"], "P8 latency summary"))
    else:
        print("[skip] latency_summary: canonical logs not found")

    for cmd, label in quick:
        run(cmd, label)
    run(["-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py"], "unit tests")

    if a.full:
        print("\n*** --full: retraining models and re-running the one-shot test ***")
        full = [
            (["perception/extract_dino.py"], "P3 DINOv3 features"),
            (["perception/train_baseline.py"], "P3 baseline (LogReg on frozen features)"),
            (["perception/train_main.py"], "P3 main model (ResNet-18 fine-tune)"),
            (["perception/evaluate.py", "--split", "test", "--confirm-test-run"], "P4 one-shot test evaluation"),
            (["perception/realfaces_eval.py"], "Metric 5 FER-2013 zero-shot + severity grid"),
        ]
        for cmd, label in full:
            run(cmd, label)

    print("\nmake_all done.")


if __name__ == "__main__":
    main()
