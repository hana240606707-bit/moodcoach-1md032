"""A2 / P8 + E3 — summarise the perception-stage latency logs (logs/latency_*.jsonl).

Stages recorded by perception/live.py per processed frame:
    dt_detect_ms    : OpenFace FaceDetector on the frame
    dt_classify_ms  : ResNet-18 classify on the face crop (face frames only)
    dt_total_ms     : capture -> prediction ready (detect [+ classify])
Also reports the subset of frames that actually emitted an event (emitted == true).

NOTE (E1 v1.0 §2): the full Metric 2 (frame -> Furhat speech onset, N=20) needs the B-group pipeline
(interaction + Furhat TTS). This script reports the perception stage only.

Usage:  python tools/latency_summary.py [--sessions live_webcam_12s,...] [--pattern logs/latency_*.jsonl]
Writes: results/latency_perception_stage.csv  (+ .json metadata)
"""
from __future__ import annotations

import argparse
import glob
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["happy", "neutral", "angry"]


def stats(vals):
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return {"n": 0, "mean_ms": None, "median_ms": None, "p95_ms": None, "p99_ms": None, "min_ms": None, "max_ms": None}
    return {"n": int(len(v)), "mean_ms": round(float(v.mean()), 2), "median_ms": round(float(np.median(v)), 2),
            "p95_ms": round(float(np.percentile(v, 95)), 2), "p99_ms": round(float(np.percentile(v, 99)), 2),
            "min_ms": round(float(v.min()), 2), "max_ms": round(float(v.max()), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pattern", default=str(ROOT / "logs" / "latency_*.jsonl"))
    ap.add_argument("--sessions", default="", help="comma-separated session ids (default: all found)")
    ap.add_argument("--warmup", type=int, default=0, help="drop the first N frames of each session (GPU warm-up)")
    args = ap.parse_args()

    files = sorted(glob.glob(args.pattern))
    if args.sessions:
        keep = set(args.sessions.split(","))
        files = [f for f in files if Path(f).stem.replace("latency_", "") in keep]
    rows = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise SystemExit("no latency logs found")
    df = pd.DataFrame(rows)
    if args.warmup and "session" in df:
        df = df.sort_values(["session", "frame_id"]).reset_index(drop=True)
        df = df[df.groupby("session").cumcount() >= args.warmup].reset_index(drop=True)

    out_rows = [
        {"stage": "detect (all frames)", **stats(df["dt_detect_ms"].dropna())},
        {"stage": "classify (face frames)", **stats(df.loc[df["face"], "dt_classify_ms"].dropna())},
        {"stage": "capture->prediction (face frames)", **stats(df.loc[df["face"], "dt_total_ms"].dropna())},
        {"stage": "capture->event emit (emitted frames)", **stats(df.loc[df["emitted"], "dt_total_ms"].dropna())},
    ]
    out = pd.DataFrame(out_rows)[["stage", "n", "mean_ms", "median_ms", "p95_ms", "p99_ms", "min_ms", "max_ms"]]
    out.to_csv(ROOT / "results" / "latency_perception_stage.csv", index=False)

    meta = {"created": datetime.now().isoformat(timespec="seconds"), "script": "tools/latency_summary.py",
            "files": [Path(f).name for f in files],
            "sessions": sorted(df["session"].unique().tolist()) if "session" in df else [],
            "n_frames": int(len(df)), "n_face_frames": int(df["face"].sum()),
            "n_emitted": int(df["emitted"].sum()),
            "n_frames_by_source": {k: int(v) for k, v in df["source"].value_counts().items()},
            "warmup_frames_dropped_per_session": args.warmup,
            "note": "perception stage only; full Metric 2 (frame -> Furhat speech onset) pending the B-group pipeline"}
    (ROOT / "results" / "latency_perception_stage.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(out.to_string(index=False))
    print("wrote results/latency_perception_stage.csv")


if __name__ == "__main__":
    main()
