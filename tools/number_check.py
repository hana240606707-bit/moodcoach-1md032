"""Number check — every number quoted in the report sections must exist in results/.

Usage:  python tools/number_check.py
Reads:  results/*.json + results/table1_test.csv;  docs/section4_draft.md, docs/section7_draft.md
Writes: docs/number_check_report.md  (pass/fail + unverified tokens + missing teammate results)
"""
from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DOCS = ROOT / "docs"

DOCS_TO_CHECK = ["section4_draft.md", "section7_draft.md", "stress_test_protocol.md", "realfaces_validation.md"]
# constants that are NOT results (protocol thresholds, hyper-parameters, years, dataset facts)
WHITELIST = {
    "0", "1", "1.0", "2", "3", "4", "5", "6", "7", "8", "10", "12", "14", "15", "16", "18", "20",
    "24", "25", "30", "42", "60", "70", "80", "85", "224", "129", "2026", "2027", "1MD032",
    "0.80", "0.65", "0.85", "0.60", "0.6", "0.15", "0.85", "0.83", "1.61", "0.01", "0.05",
    "0.85–1.0", "1.96", "0.80–", "1–5", "0.8",
    # facts from Assignment 1 Task 1 (threshold derivation) and structural values
    "0.717", "861", "45", "480", "600", "21", "03", "7.1", "7.2", "7.3", "7.4", "7.5",
    # degradation / protocol constants
    "64", "2.5", "1.5", "1.1",
    # FER-2013 / amendment constants
    "2013", "48", "300", "900", "1.2",
    "7178",   # FER-2013 official test split size (7,178) — dataset card fact, not a result
}


def collect(obj, out: set) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            collect(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, out)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        out.add(obj)


def to_strings(values: set) -> set:
    s = set()
    for v in values:
        if isinstance(v, int):
            s.add(str(v)); s.add(f"{v:.4f}"); s.add(f"{v:.3f}"); s.add(f"{v:.2f}"); s.add(f"{v:.1f}")
        else:
            for fmt in (".4f", ".3f", ".2f", ".1f"):
                s.add(format(v, fmt))
                s.add(format(abs(v), fmt))       # "-0.054" also matches the token "0.054"
            if 0 <= v <= 1:
                for fmt in (".1f", ".2f", ".0f"):
                    s.add(format(v * 100, fmt))
            s.add(str(v))
    return s


def tokens(text: str) -> list[str]:
    t = re.sub(r"(?<=\d),(?=\d)", "", text)              # 1,289 -> 1289
    t = re.sub(r"\b10\^|×10−?\d+", " ", t)               # drop 10^-4 style exponents
    return re.findall(r"\d+(?:\.\d+)?", t)


def main() -> None:
    values: set = set()
    for p in RES.glob("*.json"):
        try:
            collect(json.loads(p.read_text(encoding="utf-8")), values)
        except Exception:
            pass
    for p in RES.glob("*.csv"):                     # numeric cells of result tables (e.g. latency csv)
        try:
            for row in csv.reader(open(p, encoding="utf-8")):
                for cell in row:
                    try:
                        values.add(float(cell))
                    except ValueError:
                        pass
        except Exception:
            pass
    allowed = to_strings(values) | WHITELIST

    lines, bad_total, n_tokens_total = [], 0, 0
    for name in DOCS_TO_CHECK:
        p = DOCS / name
        if not p.exists():
            lines.append(f"- `{name}`: MISSING"); continue
        toks = tokens(p.read_text(encoding="utf-8"))
        bad = sorted({t for t in toks if t not in allowed})
        n_tokens_total += len(toks); bad_total += len(bad)
        lines.append(f"- `{name}`: {len(toks)} numeric tokens, **{len(bad)} not found in results/ or whitelist**: "
                     + (", ".join(f"`{b}`" for b in bad) if bad else "none OK"))

    # ---- cross-checks: table1_test.csv vs offline_test.json
    xchecks = []
    t = json.loads((RES / "offline_test.json").read_text(encoding="utf-8"))
    rows = list(csv.reader(open(RES / "table1_test.csv", encoding="utf-8")))[1:]
    exp = {
        "Accuracy": (t["baseline_dinov3_frozen_logreg_C0.01"]["accuracy"], t["main_resnet18_finetuned"]["accuracy"]),
        "Macro-F1": (t["baseline_dinov3_frozen_logreg_C0.01"]["macro_f1"], t["main_resnet18_finetuned"]["macro_f1"]),
    }
    for r in rows:
        if r[0] in exp:
            ok = r[1] == f"{exp[r[0]][0]:.3f}" and r[2] == f"{exp[r[0]][1]:.3f}"
            xchecks.append((r[0], r[1], r[2], f"{exp[r[0]][0]:.3f}/{exp[r[0]][1]:.3f}", ok))
    # ---- required teammate results
    required = {
        "results/latency_summary.csv": "Metric 2 (M2)",
        "results/dialogue_test.json": "Metric 3 (M4)",
        "results/instress_recall.json": "Metric 5 (M4)",
        "results/pilot_likert.csv": "pilot (M4)",
    }
    missing = [f"{k} — {v}" for k, v in required.items() if not (ROOT / k).exists()]
    present = [f"{k} — {v}" for k, v in required.items() if (ROOT / k).exists()]

    md = [f"# Number check — {datetime.now().isoformat(timespec='seconds')}",
          "",
          f"Source of truth: `results/*.json` + `results/table1_test.csv` (tag `v1.0-results`). "
          f"Checked documents: {', '.join('docs/' + d for d in DOCS_TO_CHECK)}.",
          "",
          f"## 1. Tokens in drafts not traceable to results/: {bad_total}",
          *lines,
          "",
          "## 2. Cross-check Table 1 (test csv) vs offline_test.json",
          "", "| Row | csv baseline | csv main | json baseline/main | ok |", "|---|---|---|---|---|"]
    for name, b, m, e, ok in xchecks:
        md.append(f"| {name} | {b} | {m} | {e} | {'✔' if ok else '✘'} |")

    md += ["", "## 3. Teammate result files", ""]
    md += [f"- present: {p}" for p in present] or ["- none present yet"]
    md += [f"- **MISSING (blocks §7.3–7.5 and Table 2): {m}**" for m in missing]

    out = DOCS / "number_check_report.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:6]))
    print("...")
    print("wrote:", out)


if __name__ == "__main__":
    main()
