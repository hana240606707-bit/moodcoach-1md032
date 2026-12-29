# Handoff to B group (2+2 split) — A group is done (status after Sprint 4)

**Repo state:** local git `project_m1/` · tags `v1.0-results` → `v1.1-a2` → `v1.2-realfaces` → `v1.3-stats`
→ `v1.4-cv-calibration` → `v1.5-foundation-model` → `v1.6-engineering`
**What remains on A side:** Sprint 5 only = fold the newer numbers into the 4-page report text + appendix
(word-budget edits); no more modelling/engineering is planned.

---

## 1. Numbers cheat sheet (for the report)

| item | value |
|---|---|
| Dataset | DiffusionFER `DiffusionEmotion_S`, 3 classes happy/neutral/angry; 866 rows → **861 usable** (5 non-face excluded after a 99.42 % @0.80 FaceDetector check) → 603 train / 129 val / 129 test |
| **Metric 1 — test (N=129), 95% bootstrap CI** | main ResNet-18: acc 0.9457 [0.907, 0.9767], macro-F1 0.9358 [0.8866, 0.9773]; baseline DINOv3 frozen+LogReg: acc 0.9612 [0.9225, 0.9922], macro-F1 0.9534 [0.9084, 0.9901]; Δ(main−base) acc −0.0155 [−0.0543, 0.0155], McNemar p = 0.688 (not distinguishable) |
| 5-fold CV (732 train+val) | main 0.9563 ± 0.0149 acc / 0.9519 ± 0.0166 macro-F1; baseline 0.9372 ± 0.0101 / 0.9301 ± 0.0121; 3-seed val repeat 0.9234 ± 0.0173 |
| TTA (h-flip, test only) | main macro-F1 0.9449; baseline 0.9597 (acc 0.969) |
| ensemble | equal-weight prob avg: raw 0.9612 / 0.9542, TTA 0.9535 / 0.9449 — no gain over the best member |
| DINOv3 ViT-S/16+ fine-tune (CV) | acc 0.9440 ± 0.0114, macro-F1 0.9355 ± 0.0133; **FER-2013 zero-shot 0.7206 / 0.6754** (frozen 0.6991 / 0.699; ResNet 0.5013) |
| alignment (98-pt, similarity) | CV macro-F1: ResNet 0.9564 ± 0.0121 (+0.0045), DINO 0.9343 ± 0.0178 (+0.0042) |
| calibration | T = 1.9138; ECE raw 0.0356 → 0.0450; Brier 0.0824 → 0.0752; raw 0.60 ↔ calibrated τ 0.5226 |
| imbalance ablation | class weights 0.939 > focal 0.9176 > balanced sampler 0.9158 → keep class weights |
| errors (test) | main 7 errors (neutral→angry 3, angry→neutral 2, happy→angry 1, neutral→happy 1); conf 0.984 correct vs 0.803 wrong |
| **Metric 5 (amended)** | FER-2013 zero-shot n=3,965: main 0.5034 [0.488, 0.5188], baseline 0.7407 [0.7281, 0.7531], McNemar p<1e-6; severity grid 6 corruptions × 5 levels; in-domain degradation proxy: mixed 0.628/0.605 |
| **Metric 2 — perception stage** (397 frames, warm-up 5 dropped) | detect 19.54 ms mean (median 20.65, p95 29.63, p99 31.02); classify 4.21 ms; capture→event emit 22.28 ms (median 21.63, p95 29.15, p99 29.97, worst 30.39 ms). **Full Metric 2 (N=20, frame → Furhat speech onset) is still open — needs your timestamps** |
| GT audit (machine rater, MTL) | agreement with dataset label 0.835 (happy .955 / neutral .806 / angry .742) |
| detector comparison | RetinaFace cuda 11.41 ms vs OpenCV YuNet cpu 1.80 ms; rate @0.80 both 0.9942; agreement 1.000 |
| CPU fallback | cpu 37.8 ms/frame (5 Hz ≈ 0.59 core; 25 Hz ≈ 2.9 cores); cuda 24.6 ms/frame |

## 2. How B consumes A's outputs

- **Contract:** `shared/contract.py` → `EmotionEvent(ts, seq, session, face, emotion, confidence, source, frame_id)`
  with `EMOTIONS = (happy, neutral, angry, unknown)`, `SOURCES = (live, replay)`, `ACTIONS`, `STATES`.
- **Live events:** `python perception/live.py --source webcam --seconds 20 --pub tcp://127.0.0.1:5555`
  (ZMQ PUB, one JSON line per emitted event at 5 Hz; also written to `logs/events_<session>.jsonl`).
  Binding waits 0.3 s (ZMQ slow joiner) — connect your SUB before starting or retry.
- **Sample streams for development (no camera needed):**
  `logs/events_live_webcam_12s.jsonl` (273 frames), `logs/events_stream_test129.jsonl` (129 frames);
  `python perception/live.py --source split:test --limit 20 --session dev` regenerates a replay stream.
- **Classifier (if you want to call it directly):** `checkpoints/final_3class.pt` (ResNet-18, epoch 8);
  preprocessing: PIL RGB → Resize((224,224)) → ToTensor → Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]);
  class order `["happy","neutral","angry"]`; softmax → confidence. (Frozen DINOv3 alternative:
  `results/dino_vits16plus_feats.npy` + LogReg C=0.01, features align with `data/manifest_3class.csv` order.)
- **Smoothing semantics (what the emotion events already reflect):** window 1.0 s majority, dwell 2.0 s,
  min_conf 0.6, refractory 3.0 s, face-lost 0.5 s → `unknown`. The `confidence` field is the mean class
  probability of the current smoothed state.
- **Protocol definitions for your metrics:** `docs/evaluation_protocol.md` v1.1 (frozen):
  §2 Metric 2 (start `t_frame` → end `t_speech_start`, N=20, mean/median/p95/min/max + stages, targets mean ≤ 3 s,
  worst ≤ 8 s); §3 Metric 3 (18 fixed cases, expected action before running, pass rate ≥ 85 %).
- **Report text already written (A):** §4 (`docs/section4_draft.md`, 455 words), §7.1–7.3, §7.5
  (`docs/section7_draft.md`), Table 1 w/ CI (`docs/tables_layout.md`), §7.4 is a **placeholder for B1**,
  Table 2 has A2 rows filled.

## 3. What B must deliver back

| item | detail |
|---|---|
| `interaction/` code | dialogue state machine (5–6 states), furhat client + gestures, adaptation policy, `llm_client.py` (timeout 4 s + template fallback), integration |
| **timestamps** | in the interaction logs: `t_recv`, `t_llm_done`, `t_speech_start` for each response → then A2 runs the full Metric 2 (N=20) via `tools/latency_summary.py` |
| `results/dialogue_test.json` | 18 fixed cases → pass rate (Metric 3) |
| report | §1, §2, §3, §5, §6, §8, §9 + **§7.4**; B1 = editor-in-chief |
| deliverables | slides, 2–3 min demo video, GitHub repo public link + README (+ TA invite if private), LaTeX template (4 pages) |

## 4. Handoff checklist (15-min call)

- [ ] B clones / copies `project_m1` into the team repo (or uses this repo as the team repo)
- [ ] B starts a ZMQ SUB on `tcp://127.0.0.1:5555` and sees events from `live.py --pub` (5 min test)
- [ ] B confirms the `EmotionEvent` fields / states / ACTIONS enums (contract is frozen)
- [ ] B confirms the Metric 2 / Metric 3 definitions in `docs/evaluation_protocol.md` v1.1 (no change without changelog)
- [ ] A tells B where §4 / §7.1–7.3 / §7.5 are and that §7.4 is theirs
- [ ] B tells A when `t_recv / t_llm_done / t_speech_start` are logged so we can run Metric 2 (~30 min work)

## 5. Practical handoff mechanics (what is in git, what is not)

- **In git** (pushed/tagged): all code, docs, results JSON/CSV/PNG, `data/splits.csv`, `data/manifest_3class.csv`,
  `results/dino_vits16plus_feats.npy`, `samples/` (example event logs + `samples/sub_demo.py`).
- **NOT in git** (get separately): `checkpoints/final_3class.pt` (43 MB) — needed to run `live.py`; send via
  drive link or copy. `data/aligned_224/` (69 MB, regenerable with `perception/align.py`). `logs/` (regenerable).
  The raw DiffusionFER images are at `…\1MD032\assignment1\data\…` on Ruiji's machine only.
- **Path constants to change on your machine** (top of `perception/live.py`, `evaluate.py`, `stress_test.py` etc.):
  `A1 = …\1MD032\assignment1` and `WEIGHTS = …\1MD032\assignment0\weights\Alignment_RetinaFace.pth`.
- **Smoke test for B2 (30 s):**
  `python perception/live.py --source split:test --limit 20 --pub tcp://127.0.0.1:5555` in one terminal,
  `python samples/sub_demo.py 5555` in another -> you should see `EmotionEvent` lines printed.
  Or simply replay `samples/events_stream_test129.jsonl` / `samples/events_live_webcam_12s.jsonl` (no camera, no data needed).
