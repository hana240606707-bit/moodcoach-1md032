# A2 results — live pipeline, smoothing, latency, stress test (tag v1.1-a2, 2026-12-20)

## Code (A2)
- `shared/contract.py` — `EmotionEvent` (the one interface between Perception and Interaction)
- `perception/smoothing.py` — window (1 s) + dwell (2 s) + min_conf (0.6) + refractory (3 s) + face_lost (0.5 s)
- `perception/live.py` — webcam → OpenFace FaceDetector (Lab 1 cell 3 patch, threshold 0.80) → frozen ResNet-18 → Smoother → EmotionEvent JSON + latency log
- `perception/stress_test.py` — P7: `--clips-dir` (pre-registered 18-clip harness) or default = degradation proxy
- `tools/latency_summary.py` — P8/E3: reads `logs/latency_*.jsonl` → `results/latency_perception_stage.csv`
- `tests/test_smoothing.py` — 5 unit tests, all pass

## Runs done
| Run | Command | Result |
|---|---|---|
| smoothing unit tests | `python tests/test_smoothing.py` | 5/5 OK |
| live webcam (12 s) | `python perception/live.py --source webcam --seconds 12 --session live_webcam_12s` | 278 frames, 54 events @ ~4.2 ev/s, smoother switched 3× (neutral; face was 0 detected after the person left — second run contained no face) |
| test-image stream | `python perception/live.py --source split:test --session stream_test129` | 129 frames, all face=True |
| latency summary | `python tools/latency_summary.py --sessions stream_test129,live_webcam_12s` | `results/latency_perception_stage.csv` |
| degradation proxy | `python perception/stress_test.py` | `results/degradation_stress.json` + `.png` |

## Numbers
- **Perception-stage latency** (407 frames = 129 test + 278 webcam): detect mean 20.5 ms (median 20.6, p95 29.7); classify mean 4.4 ms (median 3.8); capture→prediction mean 15.6 ms (median 13.0, p95 18.2); capture→event emit mean 29.2 ms (median 21.6, p95 29.7, worst 257.6 = first frame).
- **Degradation proxy** (129 test images, frozen main model): clean 0.946 acc / 0.936 macro-F1 (= Table 1 ✓); low light 0.938/0.930; blur 0.915/0.913; JPEG q20 0.938/0.931; 64-px downscale 0.922/0.919; 20° rotation 0.954/0.944; **mixed 0.628/0.605** (happy recall 0.31, neutral 1.00).

## Not done (blocked on the other group)
- Full **Metric 2** (frame → Furhat speech onset, N = 20): needs the interaction pipeline (B1/B2).
- Pre-registered **Metric 5** 18 real webcam clips + 2 coders + κ: no human-subject recording yet; harness ready (`python perception/stress_test.py --clips-dir <folder>`).
- §7.4 dialogue correctness (B1).
