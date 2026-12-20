# Section 7 (draft) — Evaluation — §7.1 protocol + §7.2 Metric 1 (M1)

Draft v1.0 — 5 Jan 2027 (M1 → M3 for the report). Numbers = test, frozen tag `v1.0-results`.
Word budget for all of §7: 600 (+ Table 2). This file covers **§7.1–7.2 only**; §7.3 = M2 (latency), §7.4–7.5 = M4 (dialogue correctness, stress test + pilot) — placeholders at the bottom.

---

## 7. Evaluation

### 7.1 Protocol

The evaluation was pre-registered before the held-out split was opened (`docs/evaluation_protocol.md`, v1.0 frozen 21 Dec 2026). For Metric 1 we report accuracy, balanced accuracy, macro-F1 and per-class precision and recall on the 129-image test split (happy 51, neutral 53, angry 25), against thresholds fixed in advance: macro-F1 ≥ 0.80 and per-class recall ≥ 0.65. Model selection — the fine-tuning epoch and the baseline's regularisation strength C — used the 129-image validation split only; the test split was evaluated exactly once, on the frozen models (seed 42, single run). Metrics 2, 3 and 5 and the pilot follow the same rule: a fixed number of runs, a fixed test set or rubric written before the run, and target values declared in advance.

### 7.2 Metric 1 — held-out classification

Table 1 reports both models on the held-out test split. The frozen DINOv3 probe reaches accuracy 0.961 and macro-F1 0.953; the fine-tuned ResNet-18 reaches 0.946 and 0.936. Both clear the pre-registered thresholds. Per-class recall (happy / neutral / angry) is 0.96 / 1.00 / 0.88 for the baseline and 0.98 / 0.92 / 0.92 for the CNN; the CNN's errors concentrate on neutral–angry confusions, the baseline's on angry→neutral. The two models do not keep their validation ordering: on validation the CNN was slightly ahead (macro-F1 0.930 vs 0.916), on test the baseline is (0.953 vs 0.936) — a difference of a few images at N = 129 that we do not over-interpret and do not use for post-hoc selection. With 603 training images of synthetic faces, a frozen foundation representation is at least as effective as a small fine-tuned network; we therefore report the comparison, not a single winner.

---

## §7.3 — Metric 2 — Latency  【M2 — insert; definition in E1 v1.0 §2】

## §7.4 — Metric 3 — Dialogue correctness  【M4 — insert; definition in E1 v1.0 §3】

## §7.5 — Metric 5 — In-domain stress test + pilot  【M4 — insert; definition in E1 v1.0 §4–5】

*Cross-reference: Table 2 (other success metrics) is assembled by M3 from `results/latency_summary.csv`, `results/dialogue_test.json`, `results/instress_recall.json`, `results/pilot_likert.csv` — see `docs/tables_layout.md`.*
