# Handoff: A group is done — here's what's left for B

## How we split the work (in one breath)

- **A (Ruiji) = perception + measurement.** Dataset and splits, the emotion model and its evaluation, the live webcam pipeline (camera → emotion event), and measuring latency / stress tests.
- **B (the other three) = robot + deliverables.** Furhat dialogue and adaptation, the Gemini wrapper, integration, the rest of the report, slides, demo video, repo link, LaTeX template.

So: everything that runs in Python on the perception side is A. Everything Furhat-facing, plus the writing and presentation, is B.

## What A has already finished

- **Data.** DiffusionFER, 3 classes (happy / neutral / angry), 861 usable images, split 603 train / 129 val / 129 test. Details are in `docs/dataset_card.md`.
- **Model + evaluation.** Our ResNet-18: 5-fold CV macro-F1 0.952 ± 0.017, held-out test 0.936 (95% CI 0.887–0.977). A frozen DINOv3 baseline: test 0.953. Calibration, error analysis and a real-face stress test (FER-2013) are done as well.
- **Live pipeline.** `perception/live.py`: webcam → face → emotion → `EmotionEvent` JSON at 5 Hz. It can also publish over ZMQ: `--pub tcp://127.0.0.1:5555`. There's a smoothing step so one noisy frame doesn't flip the emotion.
- **Tests + CI.** 16 tests, all passing. GitHub Actions is set up.
- **Report text.** Sections 4, 7.1–7.3 and 7.5 are written, plus Table 1 (with 95% CI) and the Table 2 template. Every number in them comes from `results/`.
- All of it is committed and tagged (latest tag: `v1.6-engineering`).

## What's left for B

1. **Furhat side.** Dialogue state machine (5–6 states), Furhat client + gestures, adaptation policy, Gemini wrapper (with timeout + template fallback), and the end-to-end integration.
2. **Three timestamps.** In your interaction logs, record `t_recv`, `t_llm_done`, `t_speech_start` for each response. Once they exist, I run the full latency metric (N = 20) — that's the last missing bit of Metric 2.
3. **Dialogue test.** Run the 18 fixed cases → `results/dialogue_test.json` (Metric 3).
4. **The rest of the report.** Sections 1, 2, 3, 5, 6, 8, 9 and 7.4 (7.4 is a placeholder in `docs/section7_draft.md`). Plus slides, a 2–3 min demo video, the public repo link + README, and the 4-page LaTeX template.

## What's left for A

Only the write-up: pulling the newer numbers (CI, CV, calibration, severity, GT audit) into the 4-page report. No more modelling or engineering.

## Where things are

- **Code, docs, results:** GitHub `https://github.com/hana240606707-bit/moodcoach-1md032` — start with this file, then `docs/evaluation_protocol.md` and `shared/contract.py`.
- **Big files not in git** (the model checkpoint, 43 MB; aligned images; DiffusionFER images): the Drive folder `https://drive.google.com/drive/folders/1pQGoymXimMAdnxZ2El3y2dF-LA0PSVQa` — there's a `README.txt` there that says what to do with them.
- If you run `live.py` on your own machine, edit two path constants at the top: `A1` (…\1MD032\assignment1) and `WEIGHTS` (…\1MD032\assignment0\weights\Alignment_RetinaFace.pth).

## Two rules (please don't break)

- `shared/contract.py` (the `EmotionEvent` fields) and `docs/evaluation_protocol.md` v1.1 (Metric 2 / Metric 3 definitions) are frozen. If you really need a change, add a dated line to the changelog and tell me.
- Numbers in the report must come from `results/`. Don't type them by hand.

## Quickest way to check the handoff works (B2, 30 seconds)

Terminal 1: `python perception/live.py --source split:test --limit 20 --pub tcp://127.0.0.1:5555`
Terminal 2: `python samples/sub_demo.py 5555`

You should see `EmotionEvent` lines printed. No camera needed. (You can also just look at `samples/events_stream_test129.jsonl` or `samples/events_live_webcam_12s.jsonl`.)

## Key numbers, if you need them for a slide

- Metric 1 (test, N = 129): main acc 0.946 [0.907, 0.977], macro-F1 0.936 [0.887, 0.977]; baseline acc 0.961 [0.922, 0.992], macro-F1 0.953 [0.908, 0.990]. McNemar p = 0.69 — the two models are not distinguishable.
- 5-fold CV: main 0.952 ± 0.017 macro-F1; baseline 0.930 ± 0.012.
- Real faces (FER-2013, zero-shot): main 0.503, baseline 0.741 → big domain gap.
- Perception latency: 22 ms from frame to event (p99 30 ms). Full latency metric waits for B's timestamps.
- GT audit (machine rater): 83.5% agreement with the dataset labels.
