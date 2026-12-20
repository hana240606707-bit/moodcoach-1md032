# project_m1 — M1 working directory (Ruiji) before the team repo is ready

Move these into the team repo (`moodcoach-1md032/`) as soon as M2 delivers I1:
- `perception/dataset_inventory.py` → `perception/`
- `data/splits.csv`, `results/inventory.json`, `results/class_distribution.png`, `docs/dataset_card.md`

## Run

```powershell
cd C:\Users\Ruiji Huang\Documents\1MD032\project_m1
..\.venv\Scripts\python.exe perception\dataset_inventory.py
```

## Contents (P1, done 15 Dec 2026)

| File | What |
|---|---|
| `data/splits.csv` | 866 rows — 3 classes (happy/neutral/angry), split inherited from A1 manifest (seed 42): 606 / 130 / 130 |
| `results/inventory.json` | counts, MD5 duplicate check (0), prefix check, image stats (224×224 RGB), seed |
| `results/class_distribution.png` | class × split bar chart |
| `docs/dataset_card.md` | dataset card v0.1 |
| `perception/dataset_inventory.py` | the script that generates all of the above |

Data root for the paths in `splits.csv`: `C:\Users\Ruiji Huang\Documents\1MD032\assignment1\`
(i.e. `assignment1 / data/df_cropped/happy/xxxx.png`).

## Added 15 Dec: P2 detection check + P3 models + P4 evaluator

| File | What |
|---|---|
| `perception/detect_check.py` → `results/detect_check.json`, `data/manifest_3class.csv`, `results/detect_misses.png` | FaceDetector on 866 crops @0.80 → **99.42 %** detected; 5 non-face images excluded → usable **861 (603/129/129)** |
| `perception/extract_dino.py` → `results/dino_vits16plus_feats.npy` (+ meta) | frozen DINOv3-vits16plus features, 866×384 |
| `perception/train_baseline.py` → `results/offline_val_baseline.json`, `cm_val_baseline.png` | frozen features + LogReg: val acc 0.9225, **macro-F1 0.9158** |
| `perception/train_main.py` → `results/offline_val_main.json`, `train_log_main.json`, `cm_val_main.png`, `checkpoints/final_3class.pt` | fine-tuned ResNet-18 (best epoch 8): val acc 0.9302, **macro-F1 0.9297** |
| `results/val_comparison.json` | baseline vs main (val only) |
| `perception/evaluate.py` | P4 one-shot evaluator. Dry-run: `--split val`; TEST only with `--split test --confirm-test-run` (2 Jan) |
| `docs/evaluation_protocol.md` | E1 protocol v0.1: Metric 1 complete, §2–5 placeholders for M2/M3/M4 |

**Test split (129 rows) is still untouched.**
