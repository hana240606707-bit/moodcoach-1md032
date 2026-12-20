# FROZEN — tag v1.0-results (M1, 2 Jan 2027)

All numbers reported in §4 / §7.1–7.2 and in Table 1 come from this commit. Nothing in `results/` changes after this tag.

- code commit: `a49ac9e` (plus this record's commit, which is tagged `v1.0-results`)
- one-shot test run: `python perception/evaluate.py --split test --confirm-test-run` (executed once, 2 Jan 2027)
- checkpoint: `checkpoints/final_3class.pt` (not in git; sha256_16 = `43c886a7d31aaaea`, epoch 8 selected on val)
- E1 protocol: `docs/evaluation_protocol.md` v1.0 FROZEN 21 Dec 2026

## Metric 1 — held-out test split, N = 129 (happy 51 / neutral 53 / angry 25)

| Metric | Baseline: DINOv3 frozen + LogReg | Main: ResNet-18 fine-tuned |
|---|---|---|
| Accuracy | 0.961 | 0.946 |
| Balanced accuracy | 0.947 | 0.942 |
| Macro-F1 | 0.953 | 0.936 |
| Recall — happy | 0.961 | 0.980 |
| Recall — neutral | 1.000 | 0.924 |
| Recall — angry | 0.880 | 0.920 |

Thresholds (fixed before test): macro-F1 ≥ 0.80 ✔ both; per-class recall ≥ 0.65 ✔ both.
Note: on the 129-image val split the main model was ahead (macro-F1 0.9297 vs 0.9158); on test the ordering reverses (0.936 vs 0.953) — a difference of a few images; both reported, no post-hoc re-selection.

## Files
- `results/offline_test.json` (all metrics + confusion matrices)
- `results/table1_test.csv` (Table 1); `results/cm_offline_test_main.png`, `results/cm_offline_test_baseline.png`
- `results/offline_val_main.json`, `results/offline_val_baseline.json`, `results/val_comparison.json`
- `docs/evaluation_protocol.md` (v1.0 frozen), `docs/dataset_card.md` (v1.0)
