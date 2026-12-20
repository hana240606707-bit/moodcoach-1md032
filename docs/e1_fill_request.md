# E1 fill request — message for M2 / M3 / M4 (send Mon 15 Dec; needs answers by Sun 20 Dec; freeze Mon 21 Dec)

File to edit: `docs/evaluation_protocol.md` — §2, §3, §4, §5 contain "TODO" placeholders.
Each owner replaces their placeholder with 6–12 lines using the same style as §1 (definitions first, then
numbers/runs, then thresholds). Do not change §1 or §0. Append anything you change to the §7 changelog.

## M2 — §2 Metric 2 (latency)
- start timestamp = ? (we proposed: `t_frame` of the webcam frame that triggered the response)
- end timestamp = ? (we proposed: `t_speech_start`, Furhat speech onset)
- N = 20 runs across the 3 emotions (+ no-face?) — confirm or change
- which statistics: mean, median, p95, min, max (worst case) + stage breakdown (perception / bus / LLM / TTS)
- state the hardware, network, LLM model + version
- targets: mean ≤ 3 s, worst ≤ 8 s — confirm or change

## M3 — §3 Metric 3 (dialogue correctness)
- the 18 cases = 3 emotions × 3 user replies × 2 dialogue states — confirm the exact list exists in `docs/dialogue_testset.md`
- expected behaviour class written BEFORE running
- pass rate = correct action class / 18; ambiguous → second rater
- run in replay mode with deterministic settings (state which: template mode? fixed temperature?)
- target: ≥ 85 % (≥ 16 / 18)

## M4 — §4 Metric 5 (in-domain stress test) + §5 Pilot
- 18 clips = 3 recorders × 3 posed expressions × 2 lighting/distance conditions, 5 s each
- two independent coders + arbiter; report agreement (raw % and Cohen's κ)
- report per-class recall + confusion matrix
- limitation sentence: posed (instructed) expressions, small n
- pilot: n = 3, 10 min, written consent, 5 Likert items (1–5) + 2 open questions, descriptive only

## Freeze procedure (Mon 21 Dec, M1)
1. `grep -n "TODO" docs/evaluation_protocol.md` → must return nothing
2. bump the header to "v1.0 — frozen 21 Dec 2026"; add the changelog row
3. no definition/threshold/test-set change after this without a dated changelog entry
