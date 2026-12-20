# Section 7 (draft) — Evaluation — §7.1 protocol + §7.2 Metric 1 (M1)

Draft v1.1 — §7.1–7.2 (A1) + §7.3 and §7.5 (A2); §7.4 placeholder for B1. Numbers from tag `v1.0-results` and the A2 results files.
Word budget for all of §7: 600 (+ Table 2). This file covers **§7.1–7.2 only**; §7.3 = M2 (latency), §7.4–7.5 = M4 (dialogue correctness, stress test + pilot) — placeholders at the bottom.

---

## 7. Evaluation

### 7.1 Protocol

The evaluation was pre-registered before the held-out split was opened (`docs/evaluation_protocol.md`, v1.0 frozen 21 Dec 2026). For Metric 1 we report accuracy, balanced accuracy, macro-F1 and per-class precision and recall on the 129-image test split (happy 51, neutral 53, angry 25), against thresholds fixed in advance: macro-F1 ≥ 0.80 and per-class recall ≥ 0.65. Model selection — the fine-tuning epoch and the baseline's regularisation strength C — used the 129-image validation split only; the test split was evaluated exactly once, on the frozen models (seed 42, single run). Metrics 2, 3 and 5 and the pilot follow the same rule: a fixed number of runs, a fixed test set or rubric written before the run, and target values declared in advance.

### 7.2 Metric 1 — held-out classification

Table 1 reports both models on the held-out test split. The frozen DINOv3 probe reaches accuracy 0.961 and macro-F1 0.953; the fine-tuned ResNet-18 reaches 0.946 and 0.936. Both clear the pre-registered thresholds. Per-class recall (happy / neutral / angry) is 0.96 / 1.00 / 0.88 for the baseline and 0.98 / 0.92 / 0.92 for the CNN; the CNN's errors concentrate on neutral–angry confusions, the baseline's on angry→neutral. The two models do not keep their validation ordering: on validation the CNN was slightly ahead (macro-F1 0.930 vs 0.916), on test the baseline is (0.953 vs 0.936) — a difference of a few images at N = 129 that we do not over-interpret and do not use for post-hoc selection. With 603 training images of synthetic faces, a frozen foundation representation is at least as effective as a small fine-tuned network; we therefore report the comparison, not a single winner.

---

### 7.3 Metric 2 — Latency (perception stage measured; full run pending)

Latency is defined from the capture timestamp of the webcam frame that triggers a response (`t_frame`) to the onset of Furhat speech (`t_speech_start`); the full end-to-end measurement (N = 20 runs; targets mean ≤ 3 s, worst ≤ 8 s) is taken once the interaction pipeline is connected. The perception half of that budget is measured here on 407 frames (129 face-bearing test frames + 278 live webcam frames): face detection takes 20.5 ms on average (median 20.6 ms, p95 29.7 ms), classification 4.4 ms (median 3.8 ms), capture→prediction 15.6 ms (median 13.0 ms, p95 18.2 ms), and a smoothed emotion event is emitted 29.2 ms after capture on average (median 21.6 ms, p95 29.7 ms; worst 257.6 ms on the first frame, GPU warm-up).

### 7.4 Metric 3 — Dialogue correctness  【B1 — insert; definition in E1 v1.0 §3】

### 7.5 Metric 5 — In-domain stress test (protocol pending; degradation proxy reported)

Metric 5 was pre-registered as 18 webcam clips (3 recorders × 3 posed expressions × 2 lighting/distance conditions), two independent coders and Cohen's κ; recording is pending. As an interim, subject-free proxy we re-scored the frozen main model on the 129 test images under webcam-like degradations. The clean condition reproduces Table 1 (accuracy 0.946, macro-F1 0.936). Single degradations are mild — low light 0.938/0.930, blur 0.915/0.913, JPEG quality 20 0.938/0.931, 64-px downscale 0.922/0.919, 20° rotation 0.954/0.944 — but the combined condition (low light + blur + downscale) collapses to 0.628/0.605, with happy recall 0.31 and neutral recall 1.00: under degraded input the model falls back on neutral. The synthetic, evenly lit training domain therefore does not transfer to degraded inputs — the limitation the stress test is designed to quantify.

*Cross-reference: Table 2 rows for 7.3/7.5 follow `docs/tables_layout.md`; full numbers in `results/latency_perception_stage.csv` and `results/degradation_stress.json`.*
