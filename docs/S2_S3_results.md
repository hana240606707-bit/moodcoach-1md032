# Sprints 2–3 results — evaluation rigour + model upgrades (A group)

All comparisons use the 732 usable **train+val** rows (test untouched); test numbers are only reported
where the frozen test result is being described (TTA/ensemble: post-hoc on the single test split, flagged).

## S2.1 — 5-fold stratified CV (732 usable rows, fold seed 42)
| model | accuracy (mean ± sd) | macro-F1 (mean ± sd) | recall happy / neutral / angry |
|---|---|---|---|
| main ResNet-18 fine-tuned | 0.9563 ± 0.0149 | 0.9519 ± 0.0166 | 0.962 / 0.970 / 0.921 |
| baseline DINOv3 frozen + LogReg | 0.9372 ± 0.0101 | 0.9301 ± 0.0121 | 0.965 / 0.935 / 0.888 |

Seed repeat on the fixed train→val split (seeds 0, 1, 2 + 42): macro-F1 **0.9234 ± 0.0173**.
Reading: in CV the CNN is ahead of the frozen probe by 0.022 macro-F1 — the single test split said the
opposite (0.936 vs 0.953; McNemar p = 0.69). The ranking is not stable across a 129-image draw.
File: `results/cv_results.json`.

## S2.2 — Calibration + selective prediction (main model, T fit on val)
- Temperature **T = 1.9138** (val NLL 0.2965 → 0.2196).
- Test: ECE 0.0356 → **0.0450** (slightly worse), Brier 0.0824 → **0.0752** (better). Baseline ECE (raw) 0.0684.
- Threshold map: raw live threshold 0.60 covers 97.67 % of val → equivalent calibrated **τ = 0.5226**;
  on test, raw ≥ 0.60: coverage 1.000, accuracy 0.9457; at τ: coverage 0.9922, accuracy 0.9531.
- Reading: raw softmax is already well calibrated (ECE 0.036); temperature scaling helps Brier but not ECE
  on n = 129 (T fitted on 129 val images). Reported honestly as "calibration already good; T not needed".
Files: `results/calibration.json`, `calibration_reliability.png`, `risk_coverage.png`.

## S2.3 — Class-imbalance ablation (fixed train→val, seed 42)
| variant | val accuracy | val macro-F1 |
|---|---|---|
| class weights (current) | 0.938 | **0.939** |
| balanced sampler + CE | 0.9225 | 0.9158 |
| focal loss (γ=2) × class weights | 0.9225 | 0.9176 |
→ keep class weights. File: `results/imbalance_ablation.json`.

## S2.4 — Error analysis + Grad-CAM (test, n = 129)
- main: 7 errors — neutral→angry 3, angry→neutral 2, happy→angry 1, neutral→happy 1.
- baseline: 5 errors — angry→neutral 3, happy→angry 1, happy→neutral 1.
- mean confidence: correct 0.984 vs errors 0.803 (confidence is informative → supports the reject/unknown design).
Files: `results/error_analysis.json`, `error_examples.png`, `gradcam_examples.png`.

## S2.5 — GT reliability audit (machine-rater variant, option D)
Human two-rater sheets exist (`results/gt_audit_sheet.csv`, `gt_audit_blind.csv`, `gt_audit_gallery.html`,
`tools/gt_audit_kappa.py`) but were not filled; instead an **independent machine rater** was used:
the OpenFace **MTL** emotion model (Lab 1 `MTL_backbone.pth`, 8 classes; never trained on DiffusionFER) on the
205-item audit sample (200 stratified + 5 excluded non-face).

| quantity | value |
|---|---|
| agreement with the dataset label (restricted to 3 classes) | **0.835** |
| top-1 (8-class) agreement | 0.625 |
| top-1 falls outside {happy, neutral, angry} | 0.310 (sad 18, surprise 18, contempt 13, disgust 12, fear 1) |
| per-class restricted agreement | happy 0.955 (64/67) · neutral 0.806 (54/67) · angry 0.742 (49/66) |
| mean restricted probability of the dataset label | 0.762 |

Confusion (dataset label × MTL restricted prediction): happy 64/1/2 · neutral 2/54/11 · angry 0/17/49
(angry↔neutral is the main disagreement family, as in our own models).

Reading: an independent off-the-shelf emotion model agrees with the DiffusionFER label for 83.5 % of the
audit sample (happy 96 %, neutral 81 %, angry 74 %) → the prompt-based ground truth is largely plausible but
not clean; about one in six labels is read differently by an independent model, concentrated on angry↔neutral.
Caveat: MTL is a model, not a human rater (no κ); it also has its own biases (31 % of its top-1 classes are
outside the 3-class set).
Files: `results/gt_audit_mtl.json`, `tools/gt_audit_mtl.py`.

## S3.1 — TTA (h-flip, test only, frozen models)
- main macro-F1 0.9358 → **0.9449**; baseline 0.9534 → **0.9597** (accuracy 0.969).
File: `results/tta_results.json`.

## S3.2 — Ensemble (equal-weight probability average, test only)
- raw: accuracy 0.9612, macro-F1 0.9542; with TTA: accuracy 0.9535, macro-F1 0.9449.
- does NOT beat the best single member (baseline + TTA, 0.9597 macro-F1).
File: `results/ensemble_results.json`.

## S3.3 — DINOv3 ViT-S/16+ fine-tune (5-fold CV, 732 rows)
- accuracy **0.9440 ± 0.0114**, macro-F1 **0.9355 ± 0.0133** (better than frozen probe 0.9301, below ResNet 0.9519).
- OOD check (train on 603, 3 epochs): val 0.907 / 0.8985; **FER-2013 zero-shot accuracy 0.7206, macro-F1 0.6754**
  (frozen DINOv3 0.6991, ResNet 0.5013) → fine-tuning keeps the foundation model's out-of-domain robustness.
Files: `results/dinov3_finetune_cv.json`, `results/dinov3_finetune_ood.json`.

## S3.4 — Face alignment (OpenFace 98 landmarks, similarity transform, 861/861 aligned, mean |angle| 5.4°)
| model | aligned CV macro-F1 | unaligned CV | delta |
|---|---|---|---|
| ResNet-18 | 0.9564 ± 0.0121 | 0.9519 ± 0.0166 | **+0.0045** |
| DINOv3 frozen + LogReg | 0.9343 ± 0.0178 | 0.9301 ± 0.0121 | **+0.0042** |
Small but consistent gain for both models. Files: `results/alignment_cv.json`, `data/aligned_manifest.csv`,
`results/dino_feats_aligned.npy`, `results/alignment_examples.png`.

## S3.5 — Prompt metadata check
- HF `FER-Universe/DiffusionFER` returns **404** (not reachable with our account, Dec 2026);
  the local `DiffusionEmotion_S` release has only `dataset_sheet.csv` (subDirectory_filePath, valence, arousal, expression) —
  **no prompt text, no identity**.
- Filename suffix = emotion code (angry 6, happy 1, neutral 0; 17 happy files carry suffix 0, 1 neutral has "-");
  file-name prefixes are unique (865/866) → no prompt grouping can be reconstructed.
→ the leakage caveat from S1.4 (24 pairs with DINO cosine ≥ 0.95, 7 cross-split) stays a stated limitation.

## Bottom line (what the report should now say)
- In-distribution CV: **main ResNet-18 0.9519 ± 0.0166** (best); DINOv3 fine-tuned 0.9355; DINOv3 frozen 0.9301.
- The single test split (0.936 vs 0.953, p=0.69) is not a stable ranking; report CV mean±sd as the primary evidence.
- Out-of-domain (FER-2013): frozen DINOv3 0.699, DINOv3 fine-tuned 0.675 vs ResNet 0.501 → foundation-model robustness.
- Alignment gives a small consistent gain (+0.004); TTA gives +0.009 (main) / +0.006 (baseline) on test; ensembling no gain.
- Class weighting is the best imbalance strategy; calibration is already good (ECE 0.036 raw).
