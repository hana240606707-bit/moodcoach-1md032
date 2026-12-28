# Evaluation protocol — MoodCoach (1MD032)

**Status:** v1.0 — **FROZEN** 21 Dec 2026 (Metric 1 by M1; §2 Metric 2 by M2; §3 Metric 3 by M3; §4–§5 Metric 5 + pilot by M4; merged by M1)
**Freeze date:** Mon 21 Dec 2026 · **Owner:** M1 (Ruiji Huang)
**Rule:** after the freeze, no metric definition, threshold, test set or run count changes without a dated entry in the Changelog (§7). Decisions taken during model development (epoch, C, thresholds) were made on the **val** split only.

---

## 0. Data and splits (fixed — see `docs/dataset_card.md` v1.0)

- Dataset: **DiffusionFER** (`DiffusionEmotion_S`, cropped), 3 classes: `happy`, `neutral`, `angry`.
- Splits inherited from Assignment 1 Task 2 (stratified 70/15/15, seed 42): 866 rows → after the P2 face-detection check **5 non-face rows excluded** (rule applied identically to all splits) → **usable n = 861: train 603 / val 129 / test 129**.
  - per class usable: happy 337 (236/50/51), neutral 347 (242/52/53), angry 177 (125/27/25).
  - files: `data/splits.csv` (866 rows, `path,label,split`), `data/manifest_3class.csv` (adds `det_score, face_found, n_faces_ge_thr`; **usable = `face_found == True`**).
- **Test split is locked until 2 Jan 2027** (P4). No test row has been used for training, model selection, threshold choice or any plotted number.
- Class imbalance 1.96:1 (train) → class-weighted loss for the CNN; macro metrics everywhere.

---

## 1. Metric 1 — DiffusionFER held-out classification (owner M1)

### 1.1 Definitions (fixed)

For the 3 classes c ∈ {happy, neutral, angry} on the 129-row test split (usable):

| Quantity | Definition |
|---|---|
| accuracy | (number of correctly classified images) / N |
| precision_c | TP_c / (TP_c + FP_c) |
| recall_c | TP_c / (TP_c + FN_c) |
| F1_c | 2 · P_c · R_c / (P_c + R_c) |
| **macro-F1** | (F1_happy + F1_neutral + F1_angry) / 3 — unweighted; the minority class counts as much as the others |
| balanced accuracy | mean_c recall_c |
| confusion matrix | 3 × 3, rows = true label, columns = predicted label, order happy / neutral / angry |

### 1.2 Models (both reported; both selected on val only)

| Model | Definition | Selection on val | Checkpoint / artefact |
|---|---|---|---|
| **Main** — fine-tuned ResNet-18 | ImageNet-init, 224 px, Aug: RandomResizedCrop(0.85–1.0), H-flip, ±8° rotation, colour jitter 0.15; class-weighted CE (happy 0.852, neutral 0.831, angry 1.608); AdamW lr 3e-4, wd 1e-4, cosine, batch 32, ≤10 epochs, patience 3, seed 42 | best epoch = 8 (val macro-F1 0.9297) | `checkpoints/final_3class.pt` |
| **Baseline** — frozen DINOv3-vits16plus + logistic regression | 384-d pooler features (no augmentation), StandardScaler, `LogisticRegression(class_weight="balanced", max_iter=5000)` | C chosen on val by macro-F1 over {0.001 … 10} → C = 0.01 (val macro-F1 0.9158) | `results/dino_vits16plus_feats.npy`; `results/train_baseline.py` |

Val-only reference numbers (for the record, **not** the reported test result):
main acc 0.9302 / macro-F1 0.9297; baseline acc 0.9225 / macro-F1 0.9158 (`results/val_comparison.json`).
The two models are close on val (≤ 1–3 images) → both reported; difference not over-interpreted.

### 1.3 Success thresholds (fixed before any test number)

- **macro-F1 ≥ 0.80**
- **per-class recall ≥ 0.65** for each of happy / neutral / angry

### 1.4 Test evaluation — one shot (2 Jan 2027)

1. Run `perception/evaluate.py --split test` **once** after the freeze; it evaluates the **frozen** main checkpoint and the **frozen** baseline pipeline; output `results/offline_test.json` + confusion-matrix figures.
2. No training, no re-thresholding, no re-selection after this run.
3. Report in the order: accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1, confusion matrix. State: "single run, fixed seed 42; N = 129 (happy 51 / neutral 53 / angry 25)".
4. Record the git commit hash and the `v1.0-results` tag in the json.

---

## 2. Metric 2 — Latency (owner M2)

- **Start timestamp** `t_frame`: capture time of the webcam frame whose emotion event changed the smoothed state and triggered the response (logged in `logs/events_<session>.jsonl`).
- **End timestamp** `t_speech_start`: onset of Furhat's spoken response (start of TTS audio), taken from the interaction log.
- **N = 20 runs** across the three emotions (happy / neutral / angry; ≥ 6 each), on the live path (not replay).
- **Reported statistics:** mean, median, p95, min and **max (worst case)** in seconds, plus a **stage breakdown**: perception (frame → emit), bus (emit → received), LLM (received → text ready), TTS (text ready → speech onset).
- **State in the report:** hardware (laptop GPU), network, and the LLM model + version.
- **Targets:** mean ≤ 3 s; worst case ≤ 8 s.
- Output: `results/latency_summary.csv` (+ raw `logs/latency_<session>.jsonl`).

## 3. Metric 3 — Dialogue correctness (owner M3)

- **Test set:** 18 fixed cases = 3 detected emotions × 3 user replies × 2 dialogue states (instruction phase S2; check-in S3), listed in `docs/dialogue_testset.md`.
- **Expected behaviour class** (ENCOURAGE / RAISE_PACE / SLOW_AND_REST / PAUSE_ASK) is written for each case **before** running.
- **Pass rate** = number of cases in which the action chosen by the state machine equals the expected class / 18.
- Run in **replay mode with deterministic settings** (template phrasing, fixed seed); wording is not scored — the action class is.
- Ambiguous outputs are rated by a second person; disagreements reported.
- **Target:** pass rate ≥ 85 % (≥ 16 / 18).
- Output: `results/dialogue_test.json`.

## 4. Metric 5 — In-domain stress test — **AMENDED v1.1 (21 Dec 2026)**

*Original pre-registered definition (kept for the record):* 18 webcam clips = 3 recorders × 3 posed expressions × 2 conditions (normal desk light at ~60 cm; dim side light or ~1.5 m), 5 s each; two independent coders + arbiter, Cohen's κ; per-class recall + confusion of the frozen main model; limitations: posed, small n.

**Amendment (v1.1, 21 Dec 2026):** the 18 human-subject clips are not recorded (no human subjects available). Metric 5 is operationalised as:

- **(a) cross-dataset real-face zero-shot validation** — frozen models on the 3-class (happy / neutral / angry) subset of the **FER-2013 official test split** (n = 3,965: happy 1,774, neutral 1,233, angry 958; 48-px web-collected grayscale faces, HF mirror `Jeneral/fer-2013`), reporting accuracy, balanced accuracy, macro-F1, per-class recall and confusion matrix for both the main model and the baseline;
- **(b) degradation severity grid** — 6 corruptions (brightness, blur, JPEG, downscale, rotation, noise) × 5 severities on a balanced 900-image sample (300/class, seed 42), reporting accuracy / macro-F1 / per-class recall vs severity;
- **(c) supplementary:** in-domain degradation proxy on the 129 DiffusionFER test images (`results/degradation_stress.json`).

Outputs: `results/realfaces_zeroshot.json`, `results/realfaces_severity.json`, `results/degradation_stress.json`.
Limitations stated: FER-2013 has known label noise; static 48-px images, not laptop-webcam video; no inter-coder κ (labels come with the dataset).

## 5. Pilot (owner M4)

- n = 3 participants (classmates outside the group), 10 minutes each, written consent, think-aloud optional.
- 5 Likert items (1–5): perceived support, engagement, feeling understood, trust, willingness to use again; plus 2 open questions.
- **Descriptive only** — no significance claims at n = 3.
- Output: `results/pilot_likert.csv`, `docs/pilot_notes.md`; no video kept.

## 6. Reporting rules (all authors)

- A number appears in the report only if it exists in `results/` (generated by a script, with the git commit recorded).
- Round to 3–4 decimals; always give the support (n) of a per-class number.
- Every reported model result states: single run, seed 42, split size, and that model selection used val only.
- Do not change a metric definition after the freeze without a changelog entry.

## 7. Changelog

| Date | Who | Change |
|---|---|---|
| 2026-12-15 | M1 | v0.1 created: §0 data/splits; §1 Metric 1 complete (definitions, models, thresholds, one-shot rule); §2–§5 placeholders sent to M2/M3/M4 |
| 2026-12-21 | M2, M3, M4 (sections) · M1 (merge) | §2–§5 filled from the agreed definitions; **v1.0 FROZEN** |
| 2026-12-21 | A2 | **§4 Metric 5 amended (v1.1)**: 18-clip human recording → FER-2013 real-face zero-shot + severity grid (no human subjects); results in `results/realfaces_*.json` |
