# Sprint 1 stats pack (tag v1.3-stats, 2026-12-28)

## S1.1 — bootstrap CI + McNemar (results/ci_mcnemar.json, test_predictions.csv)
DiffusionFER test (n=129), stratified paired bootstrap (10k), 95% CI:
- main ResNet-18: accuracy 0.9457 [0.907, 0.9767]; macro-F1 0.9358 [0.8866, 0.9773]
- baseline DINOv3: accuracy 0.9612 [0.9225, 0.9922]; macro-F1 0.9534 [0.9084, 0.9901]
- delta (main-baseline): accuracy -0.0155 [-0.0543, 0.0155]; macro-F1 -0.0176 [-0.0581, 0.0215]
- McNemar exact: main-right/base-wrong 2, main-wrong/base-right 4, p = 0.6875 (not distinguishable)
FER-2013 zero-shot (n=3,965):
- main acc 0.5034 [0.488, 0.5188]; baseline acc 0.7407 [0.7281, 0.7531]
- delta acc -0.2373 [-0.255, -0.2199]; McNemar p < 1e-6
Files: results/ci_mcnemar.json, results/test_predictions.csv, results/realfaces_predictions.csv, results/table1_test_with_ci.csv

## S1.2 — latency p99 + warm-up (results/latency_perception_stage.csv, --warmup 5)
397 frames (124 face + 273 live): detect mean 19.54 (median 20.65, p95 29.63, p99 31.02);
classify 4.21 (median 3.79); capture->prediction 13.76 (median 13.05, p95 18.07);
capture->event emit 22.28 (median 21.63, p95 29.15, p99 29.97, worst 30.39).
(previous 257.6 ms worst was the first-frame GPU warm-up; dropped by --warmup 5.)

## S1.4 — dHash near-duplicates (results/near_dups.json)
dHash<=6: 298 pairs (130 cross-split); visual check = same-looking faces (same prompt), not duplicates.
DINO cosine: 24 pairs >=0.95 (7 cross-split, all same label); 990 pairs >=0.90 (455 cross-split).
-> same-looking-face leakage across splits cannot be excluded (no prompt/identity metadata).

## S1.3 — reproducibility
requirements.txt · tools/make_all.py (quick chain + --full) · README Reproduce section.
`python tools/make_all.py` passes end-to-end (~90 s).
