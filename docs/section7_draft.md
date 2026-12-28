# Section 7 (draft) — Evaluation — §7.1 protocol + §7.2 Metric 1 (M1)

Draft v1.1 — §7.1–7.2 (A1) + §7.3 and §7.5 (A2); §7.4 placeholder for B1. Numbers from tag `v1.0-results` and the A2 results files.
Word budget for all of §7: 600 (+ Table 2). This file covers **§7.1–7.2 only**; §7.3 = M2 (latency), §7.4–7.5 = M4 (dialogue correctness, stress test + pilot) — placeholders at the bottom.

---

## 7. Evaluation

### 7.1 Protocol

The evaluation was pre-registered before the held-out split was opened (`docs/evaluation_protocol.md`, v1.0 frozen 21 Dec 2026). For Metric 1 we report accuracy, balanced accuracy, macro-F1 and per-class precision and recall on the 129-image test split (happy 51, neutral 53, angry 25), against thresholds fixed in advance: macro-F1 ≥ 0.80 and per-class recall ≥ 0.65. Model selection — the fine-tuning epoch and the baseline's regularisation strength C — used the 129-image validation split only; the test split was evaluated exactly once, on the frozen models (seed 42, single run). Metrics 2, 3 and 5 and the pilot follow the same rule: a fixed number of runs, a fixed test set or rubric written before the run, and target values declared in advance.

### 7.2 Metric 1 — held-out classification

Table 1 reports both models on the held-out test split. The frozen DINOv3 probe reaches accuracy 0.961 (95% bootstrap CI 0.923–0.992) and macro-F1 0.953 (0.908–0.990); the fine-tuned ResNet-18 reaches 0.946 (0.907–0.977) and 0.936 (0.887–0.977). Both clear the pre-registered thresholds; the difference between the models is not statistically distinguishable (paired bootstrap CI of the accuracy difference −0.054 to 0.015; McNemar exact p = 0.69). Per-class recall (happy / neutral / angry) is 0.96 / 1.00 / 0.88 for the baseline and 0.98 / 0.92 / 0.92 for the CNN; the CNN's errors concentrate on neutral–angry confusions, the baseline's on angry→neutral. The two models do not keep their validation ordering: on validation the CNN was slightly ahead (macro-F1 0.930 vs 0.916), on test the baseline is (0.953 vs 0.936) — a difference of a few images at N = 129 that we do not over-interpret and do not use for post-hoc selection. With 603 training images of synthetic faces, a frozen foundation representation is at least as effective as a small fine-tuned network; we therefore report the comparison, not a single winner.

---

### 7.3 Metric 2 — Latency (perception stage measured; full run pending)

Latency is defined from the capture timestamp of the webcam frame that triggers a response (`t_frame`) to the onset of Furhat speech (`t_speech_start`); the full end-to-end measurement (N = 20 runs; targets mean ≤ 3 s, worst ≤ 8 s) is taken once the interaction pipeline is connected. The perception half of that budget is measured here on 397 frames after dropping the first 5 warm-up frames of each session (124 face-bearing test frames + 273 live webcam frames): face detection takes 19.54 ms on average (median 20.65 ms, p95 29.63 ms, p99 31.02 ms), classification 4.21 ms (median 3.79 ms), capture→prediction 13.76 ms (median 13.05 ms, p95 18.07 ms), and a smoothed emotion event is emitted 22.28 ms after capture on average (median 21.63 ms, p95 29.15 ms, p99 29.97 ms, worst 30.39 ms).

### 7.4 Metric 3 — Dialogue correctness  【B1 — insert; definition in E1 v1.0 §3】

### 7.5 Metric 5 — Stress test (amended: cross-dataset real-face validation + severity grid)

Because no human subjects could be recorded, Metric 5 was amended (protocol changelog, 21 Dec) to a cross-dataset real-face validation. Both frozen models were evaluated zero-shot on the 3-class subset of the FER-2013 test split (n = 3,965: happy 1,774, neutral 1,233, angry 958; 48-px web-collected greyscale faces). The fine-tuned ResNet-18 collapses from test accuracy 0.946 to 0.503 (macro-F1 0.501), whereas the frozen DINOv3 probe keeps accuracy 0.741 and macro-F1 0.699 — although the two models were within 0.017 macro-F1 in distribution. A severity grid on a balanced 900-image sample (6 corruptions × 5 levels) shows that low light drives the CNN towards neutral (severity-5 neutral recall 0.98) and additive noise towards angry (severity-1 angry recall 0.97), while blur and downscale change little. On the DiffusionFER test images themselves a digitised degradation proxy drops to 0.628 accuracy / 0.605 macro-F1 only when low light, blur and downscale are combined. The synthetic, evenly lit training domain therefore does not transfer to real faces — the domain-gap risk stated in the dataset card is now quantified.

*Cross-reference: Table 2 rows for 7.3/7.5 follow `docs/tables_layout.md`; full numbers in `results/latency_perception_stage.csv` and `results/degradation_stress.json`.*
