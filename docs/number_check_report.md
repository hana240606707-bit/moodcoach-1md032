# Number check — 2026-12-28T17:46:23

Source of truth: `results/*.json` + `results/table1_test.csv` (tag `v1.0-results`). Checked documents: docs/section4_draft.md, docs/section7_draft.md, docs/stress_test_protocol.md, docs/realfaces_validation.md.

## 1. Tokens in drafts not traceable to results/: 9
- `section4_draft.md`: 89 numeric tokens, **0 not found in results/ or whitelist**: none OK
- `section7_draft.md`: 149 numeric tokens, **9 not found in results/ or whitelist**: `19.54`, `20.65`, `21.63`, `22.28`, `273`, `29.15`, `29.63`, `29.97`, `31.02`
- `stress_test_protocol.md`: 77 numeric tokens, **0 not found in results/ or whitelist**: none OK
- `realfaces_validation.md`: 164 numeric tokens, **0 not found in results/ or whitelist**: none OK

## 2. Cross-check Table 1 (test csv) vs offline_test.json

| Row | csv baseline | csv main | json baseline/main | ok |
|---|---|---|---|---|
| Accuracy | 0.961 | 0.946 | 0.961/0.946 | ✔ |
| Macro-F1 | 0.953 | 0.936 | 0.953/0.936 | ✔ |

## 3. Teammate result files

- none present yet
- **MISSING (blocks §7.3–7.5 and Table 2): results/latency_summary.csv — Metric 2 (M2)**
- **MISSING (blocks §7.3–7.5 and Table 2): results/dialogue_test.json — Metric 3 (M4)**
- **MISSING (blocks §7.3–7.5 and Table 2): results/instress_recall.json — Metric 5 (M4)**
- **MISSING (blocks §7.3–7.5 and Table 2): results/pilot_likert.csv — pilot (M4)**
