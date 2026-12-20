# Metric 5 — In-domain stress test: protocol + interim proxy (A2, P7)

**Owner:** A2 · **Definition frozen in `docs/evaluation_protocol.md` v1.0 §4** (21 Dec 2026)
**Status:** harness implemented; the 18 real webcam clips are **not recorded yet**; a **subject-free degradation proxy** was run in the meantime.

---

## 1. Pre-registered protocol (when the clips are recorded)

| Item | Rule |
|---|---|
| Clips | **18 clips** = 3 recorders × 3 posed expressions (happy / neutral / angry) × 2 conditions (C1 normal desk light at ~60 cm; C2 dim side light or ~1.5 m distance), 5 s each |
| Naming | `<label>_<condition>_<id>.mp4` with label ∈ {happy, neutral, angry}, condition ∈ {c1, c2} |
| Coding | two independent coders label each clip (clip-level majority); a third member arbitrates disagreements; report raw agreement and Cohen's κ |
| Model | frozen main model `checkpoints/final_3class.pt` (no re-training) |
| Reported | per-class recall + confusion matrix; compare with the DiffusionFER test numbers (Table 1) |
| Limitation to state | posed (instructed) expressions; small n; single recording setting — evidence about the domain gap, not an estimate of real-world accuracy |
| Consent | consent text `docs/consent.md`; raw clips deleted after coding |

**Run the harness when clips exist:**

```powershell
python perception\stress_test.py --clips-dir <folder-with-clips> --frames 5
# -> results/instress_recall.json  (per-clip majority vote over sampled frames; per-class recall + confusion)
```

## 2. Interim proxy that WAS run (no human subjects)

`python perception/stress_test.py` re-scores the frozen main model on the **129 held-out test images**
after webcam-like degradations (same 224-px pipeline, no re-training).

| condition | accuracy | macro-F1 | recall happy / neutral / angry |
|---|---|---|---|
| clean (reference = Table 1) | 0.946 | 0.936 | 0.98 / 0.92 / 0.92 |
| low_light (brightness ×0.4) | 0.938 | 0.930 | 0.92 / 1.00 / 0.84 |
| blur (Gaussian r = 2.5) | 0.915 | 0.913 | 0.98 / 0.83 / 0.96 |
| jpeg (quality 20) | 0.938 | 0.931 | 0.94 / 0.96 / 0.88 |
| downscale (64 px → 224) | 0.922 | 0.919 | 0.98 / 0.85 / 0.96 |
| rotate (20°) | 0.954 | 0.944 | 0.96 / 0.98 / 0.88 |
| **mixed** (low light + blur + downscale) | **0.628** | **0.605** | **0.31 / 1.00 / 0.48** |

**Reading:** single degradations are mild (recall stays ≥ 0.83); the **combined** condition collapses the model —
and it collapses toward *neutral* (neutral recall 1.00, happy recall 0.31). The synthetic, evenly lit training
domain does not transfer to degraded webcam-like input.
Files: `results/degradation_stress.json`, `results/degradation_stress.png`.

**This is a supplementary analysis — it does not replace the pre-registered 18-clip Metric 5** (and is labelled as a proxy in §7.5 of the report).
