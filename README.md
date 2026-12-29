# project_m1 — M1 working directory (Ruiji) before the team repo is ready

Move these into the team repo (`moodcoach-1md032/`) as soon as M2 delivers I1:
- `perception/dataset_inventory.py` → `perception/`
- `data/splits.csv`, `results/inventory.json`, `results/class_distribution.png`, `docs/dataset_card.md`

## Run

```powershell
cd C:\Users\Ruiji Huang\Documents\1MD032\project_m1
..\.venv\Scripts\python.exe perception\dataset_inventory.py
```

## Contents (P1, done 15 Dec 2026)

| File | What |
|---|---|
| `data/splits.csv` | 866 rows — 3 classes (happy/neutral/angry), split inherited from A1 manifest (seed 42): 606 / 130 / 130 |
| `results/inventory.json` | counts, MD5 duplicate check (0), prefix check, image stats (224×224 RGB), seed |
| `results/class_distribution.png` | class × split bar chart |
| `docs/dataset_card.md` | dataset card v0.1 |
| `perception/dataset_inventory.py` | the script that generates all of the above |

Data root for the paths in `splits.csv`: `C:\Users\Ruiji Huang\Documents\1MD032\assignment1\`
(i.e. `assignment1 / data/df_cropped/happy/xxxx.png`).

## Added 15 Dec: P2 detection check + P3 models + P4 evaluator

| File | What |
|---|---|
| `perception/detect_check.py` → `results/detect_check.json`, `data/manifest_3class.csv`, `results/detect_misses.png` | FaceDetector on 866 crops @0.80 → **99.42 %** detected; 5 non-face images excluded → usable **861 (603/129/129)** |
| `perception/extract_dino.py` → `results/dino_vits16plus_feats.npy` (+ meta) | frozen DINOv3-vits16plus features, 866×384 |
| `perception/train_baseline.py` → `results/offline_val_baseline.json`, `cm_val_baseline.png` | frozen features + LogReg: val acc 0.9225, **macro-F1 0.9158** |
| `perception/train_main.py` → `results/offline_val_main.json`, `train_log_main.json`, `cm_val_main.png`, `checkpoints/final_3class.pt` | fine-tuned ResNet-18 (best epoch 8): val acc 0.9302, **macro-F1 0.9297** |
| `results/val_comparison.json` | baseline vs main (val only) |
| `perception/evaluate.py` | P4 one-shot evaluator. Dry-run: `--split val`; TEST only with `--split test --confirm-test-run` (2 Jan) |
| `docs/evaluation_protocol.md` | E1 protocol v0.1: Metric 1 complete, §2–5 placeholders for M2/M3/M4 |

**Test split (129 rows) is still untouched.**

## Added 20 Dec: A2 (live pipeline, smoothing, latency, stress test)

| File | What |
|---|---|
| `shared/contract.py` | EmotionEvent JSON contract (8 fields) |
| `perception/smoothing.py` + `tests/test_smoothing.py` | temporal smoothing (window 1 s, dwell 2 s, min_conf 0.6, refractory 3 s) — 5/5 tests pass |
| `perception/live.py` | webcam → FaceDetector (Lab 1 patch, 0.80) → frozen classifier → Smoother → events/latency JSONL. `--source webcam\|split:test\|dir:<folder>` |
| `tools/latency_summary.py` | `results/latency_perception_stage.csv` (perception-stage latency; full Metric 2 pending B-group) |
| `perception/stress_test.py` | P7: degradation proxy (default) or `--clips-dir` 18-clip harness → `results/degradation_stress.json` / `instress_recall.json` |
| `docs/stress_test_protocol.md` | Metric 5 protocol + proxy results |
| `results/A2_RESULTS_v1.1.md` | summary of A2 runs and numbers (tag `v1.1-a2`) |

## Added 21 Dec: Metric 5 amended (real-face validation)
- `perception/realfaces_eval.py` → `results/realfaces_zeroshot.json`, `realfaces_severity.json`, figures
- `docs/realfaces_validation.md` — FER-2013 zero-shot (main 0.501 vs baseline 0.699 macro-F1) + severity grid
- `docs/evaluation_protocol.md` §4 amended (v1.1) with changelog entry
- `results/A2_RESULTS_v1.2.md` summary (tag `v1.2-realfaces`)

## Reproduce (S1.3)

Environment: Python 3.12, versions pinned in `requirements.txt` (torch cu126 wheels — see the comment at the top).

```powershell
python tools\make_all.py            # quick deterministic chain (~3-5 min):
                                    # inventory -> detect_check -> eval(val dry run) -> stress proxy
                                    # -> latency_summary(--warmup 5) -> table1 (+CI) -> stats_ci
                                    # -> near_dups -> number_check -> unit tests
python tools\make_all.py --full     # ALSO retrains models and re-runs the one-shot test:
                                    # extract_dino -> train_baseline -> train_main -> evaluate(test) -> realfaces_eval
```

Key artefacts: `results/offline_test.json` + `table1_test_with_ci.csv` (CI) · `results/ci_mcnemar.json` ·
`results/latency_perception_stage.csv` (p99, warm-up excluded) · `results/near_dups.json` ·
`results/realfaces_zeroshot.json` + `realfaces_severity.json` · `docs/number_check_report.md`.

Note: `make_all.py --full` overwrites the checkpoint and the frozen results (same seeds, but GPU training is not
bit-deterministic) — the frozen reference remains the git tag `v1.0-results` (and `v1.2-realfaces`).

## Sprints 2–3 scripts (S2/S3) — run individually
`perception/cv_eval.py` (5-fold CV + seeds) · `perception/calibration.py` · `perception/imbalance_ablation.py` ·
`perception/error_analysis.py` (Grad-CAM) · `tools/gt_audit.py` + `tools/gt_audit_kappa.py` (GT audit) ·
`perception/tta_ensemble.py` · `perception/finetune_dinov3.py` + `finetune_dinov3_ood.py` ·
`perception/align.py` + `perception/align_eval.py` → summary in `docs/S2_S3_results.md`

## Sprint 4 — pipeline / engineering
`perception/face_select.py` (multi-face + IoU tracker) · `perception/live.py --pub tcp://127.0.0.1:5555` (ZMQ PUB) ·
`tests/test_face_selection.py`, `test_inventory.py`, `test_evaluate_consistency.py`, `test_live_replay.py` ·
`.github/workflows/tests.yml` (CI) · `tools/detector_compare.py` (RetinaFace vs YuNet) · `tools/cpu_bench.py` (CPU fallback) ·
summary in `docs/S4_results.md`.
