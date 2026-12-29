# Sprint 4 results — pipeline / engineering (tag v1.6-engineering)

## S4.1 — ZMQ PUB/SUB in live.py
`python perception/live.py ... --pub tcp://127.0.0.1:5555` binds a ZMQ PUB socket (pyzmq), sends every
emitted `EmotionEvent` JSON line on it (in addition to `logs/events_<session>.jsonl`); waits 0.3 s after bind
so SUB subscriptions arrive ("slow joiner"). Verified end-to-end by `tests/test_live_replay.py` (a SUB client
receives a valid EmotionEvent).

## S4.2 — tests (16 tests, all pass in ~17 s)
| file | what |
|---|---|
| `tests/test_smoothing.py` | 5 tests for the smoother (flicker / dwell / face lost / low conf / refractory) |
| `tests/test_face_selection.py` | 4 tests for `perception/face_select.py` (threshold, largest-central, tracking, lost-track fallback) |
| `tests/test_inventory.py` | data invariants: splits 866 = 606/130/130; classes 340/348/178; usable 861 = 603/129/129; manifest == splits; inventory.json consistent |
| `tests/test_evaluate_consistency.py` | evaluate.py val dry-run reproduces offline_val_main/baseline; `--split test` without `--confirm-test-run` is refused |
| `tests/test_live_replay.py` | subprocess live.py on 12+ test images: valid events, seq monotonic, 12 latency rows, face=True, ZMQ message received |
Tests that need the checkpoint / OpenFace weights / data `skipUnless(...)` → safe in CI.

## S4.3 — GitHub Actions
`.github/workflows/tests.yml`: python 3.12, CPU-only torch, runs `python -m unittest discover -s tests -p "test_*.py" -v`.
In CI the data/checkpoint-dependent tests are skipped automatically; the pure tests (smoothing, face_select,
inventory — splits.csv is committed) run.

## S4.4 — multi-face selection + IoU tracking
`perception/face_select.py`: candidates = score ≥ 0.80; if a previous box exists and IoU ≥ 0.30 → keep the
tracked face (max IoU); otherwise pick the largest "area × centrality" candidate. live.py uses it
(prev_box resets when the face is lost). Unit-tested (4 tests).

## S4.5 — detector comparison (866 crops)
| detector | device | mean ms | median | p95 | rate @0.5 | @0.8 | @0.9 |
|---|---|---|---|---|---|---|---|
| OpenFace RetinaFace (MobileNet-0.25) | cuda | 11.41 | 10.51 | 15.33 | 0.9954 | 0.9942 | 0.9942 |
| OpenCV YuNet | cpu | **1.80** | 1.68 | 2.28 | 0.9965 | 0.9942 | 0.9931 |

Agreement at 0.80: **1.000** (both flag the same 5 non-face images). YuNet is ~6× faster, runs on CPU,
same detection rate at 0.80 → viable fallback detector. File: `results/detector_compare.json`
(model `models/face_detection_yunet_2023mar.onnx`, 233 KB).

## S4.6 — CPU fallback benchmark (30 test frames)
| device | wall ms/frame | detect | classify | fps | CPU ms/frame | % of one core @5 Hz | @25 Hz |
|---|---|---|---|---|---|---|---|
| cpu | 37.78 | 19.66 | 18.12 | 26.5 | 117.7 (multi-thread sum) | **58.9 %** | 294 % |
| cuda | 24.61 | 18.59 | 6.02 | 40.6 | 24.0 | 12.0 % | 59.9 % |

Reading: a CPU-only fallback is viable at the 5 Hz event rate (~0.6 core, multi-threaded), not at 25 Hz
(would need ~3 cores) → keep the GPU default; document the CPU fallback as "works at the design event rate".
File: `results/cpu_bench.json`.
