# Metric 5 (amended, v1.1) — Cross-dataset real-face validation (FER-2013) + degradation severity grid

**Owner:** A2 · **Amendment of `docs/evaluation_protocol.md` §4 (recorded in its §7 changelog)** · 21 Dec 2026
**Script:** `perception/realfaces_eval.py` → `results/realfaces_zeroshot.json`, `results/realfaces_severity.json`, `results/cm_realfaces_main.png`, `results/realfaces_severity.png`

## Data

- **FER-2013 official test split** (7,178 images, 48×48 grayscale, web-collected real faces), obtained from the Hugging Face mirror `Jeneral/fer-2013` (`test.pt`).
- 3-class subset **happy / neutral / angry**: happy 1,774 · neutral 1,233 · angry 958 → **n = 3,965**.
- Preprocessing identical to the DiffusionFER pipeline: RGB, resize 224, ImageNet normalisation.
- **Zero-shot**: both models were fitted on DiffusionFER only; nothing trained or selected on FER-2013. No human subjects, no consent needed (public research dataset, kept local and not committed).

## 1. Zero-shot on real faces (n = 3,965)

| Model | accuracy | balanced acc | macro-F1 | recall happy / neutral / angry |
|---|---|---|---|---|
| ResNet-18 fine-tuned (main) | 0.503 | 0.519 | 0.501 | 0.42 / 0.58 / 0.55 |
| DINOv3-vits16plus frozen + LogReg (baseline) | 0.741 | 0.702 | 0.699 | 0.84 / 0.85 / 0.41 |

Confusion, main (rows true → cols pred, happy/neutral/angry): `[[751, 441, 582], [91, 716, 426], [86, 343, 529]]`
Confusion, baseline: `[[1493, 219, 62], [104, 1047, 82], [155, 406, 397]]`

95% bootstrap CI (10,000 resamples): main accuracy 0.488–0.519, macro-F1 0.486–0.517; baseline accuracy 0.728–0.753, macro-F1 0.684–0.714. Paired accuracy difference (main − baseline) −0.237 [−0.255, −0.220]; McNemar exact p < 1e-6.

**Reading.** In distribution (DiffusionFER test, Table 1) the CNN and the frozen probe are within 0.017 macro-F1
(0.936 vs 0.953). On real faces the fine-tuned CNN collapses to 0.501, while the frozen DINOv3 probe keeps 0.699.
The frozen foundation features are dramatically more robust out of domain — this is the quantitative version of the
"synthetic → real domain gap" limitation (Spec Issue 1): the in-distribution ranking of the two models is not the
deployment ranking.

## 2. Severity grid (balanced sample 300/class = 900, seed 42; main model, zero-shot)

Clean reference on this sample: accuracy 0.528, macro-F1 0.528.

| corruption \ severity | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| brightness (× 0.85 → 0.25) | 0.491 | 0.420 | 0.320 | 0.256 | 0.180 |
| blur (Gaussian σ = 0.6·s) | 0.520 | 0.490 | 0.489 | 0.486 | 0.448 |
| jpeg (q 82 → 10) | 0.522 | 0.497 | 0.494 | 0.475 | 0.357 |
| downscale (× 0.85 → 0.25, back to 224) | 0.512 | 0.512 | 0.512 | 0.499 | 0.491 |
| rotate (3·s degrees) | 0.509 | 0.494 | 0.464 | 0.446 | 0.412 |
| noise (Gaussian σ = 0.04·s) | 0.202 | 0.212 | 0.238 | 0.251 | 0.269 |

**Failure directions.** Low light drives predictions to **neutral** (severity-5 recall: neutral 0.98, happy 0.00);
additive noise drives them to **angry** (severity-1 recall: angry 0.97, happy 0.01, neutral 0.04);
blur, downscale and small rotations barely move the (already 0.50) accuracy.

## 3. Why this replaces the 18-clip protocol

E1 v1.0 §4 pre-registered 18 human webcam clips (3 recorders × 3 expressions × 2 conditions, 2 coders, Cohen's κ).
Those clips were not recorded (no human subjects available). **Amendment v1.1 (21 Dec 2026):** Metric 5 is
operationalised as (a) cross-dataset real-face zero-shot validation (FER-2013) and (b) the degradation severity grid.
Gains: public benchmark (citable, reproducible), n = 3,965 ≫ 18, no consent/ethics burden.
Limitations to state in the report: FER-2013 labels contain known noise; static 48-px images — not a laptop-webcam
video stream (no motion blur of a moving person); no inter-coder κ because labels come with the dataset.
The earlier in-domain degradation proxy on DiffusionFER test images remains as supplementary:
`results/degradation_stress.json` (mixed condition 0.628 acc / 0.605 macro-F1).
