# A2 results v1.2 — Metric 5 amended: FER-2013 real-face zero-shot + severity grid

Script: `perception/realfaces_eval.py` · run 2026-12-21 · outputs `results/realfaces_zeroshot.json`, `results/realfaces_severity.json`, `results/cm_realfaces_main.png`, `results/realfaces_severity.png`

## Zero-shot on FER-2013 test, 3-class subset (n = 3,965; happy 1,774 / neutral 1,233 / angry 958)
| model | acc | bal.acc | macro-F1 | recall happy/neutral/angry |
|---|---|---|---|---|
| main ResNet-18 (DiffusionFER-trained) | 0.503 | 0.519 | 0.501 | 0.42 / 0.58 / 0.55 |
| baseline DINOv3 frozen + LogReg | 0.741 | 0.702 | 0.699 | 0.84 / 0.85 / 0.41 |

## Severity grid (900-image balanced sample; main model; clean macro-F1 0.528)
brightness .491/.420/.320/.256/.180 · blur .520/.490/.489/.486/.448 · jpeg .522/.497/.494/.475/.357 · downscale .512/.512/.512/.499/.491 · rotate .509/.494/.464/.446/.412 · noise .202/.212/.238/.251/.269
Failure modes: low light → neutral (sev-5 recall 0.98); noise → angry (sev-1 recall 0.97).

## Changes
- `docs/evaluation_protocol.md` §4 amended (v1.1) + changelog
- `docs/section7_draft.md` §7.5 rewritten with real-face numbers
- `docs/realfaces_validation.md` new; `docs/tables_layout.md` Table 2 Metric 5 row
