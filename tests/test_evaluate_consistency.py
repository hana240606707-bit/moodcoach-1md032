"""S4.2 — evaluate.py consistency: the val dry-run reproduces offline_val_*.json, and the test split is guarded."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "checkpoints" / "final_3class.pt"
MAN = ROOT / "data" / "manifest_3class.csv"
VMAIN = ROOT / "results" / "offline_val_main.json"
VBASE = ROOT / "results" / "offline_val_baseline.json"
PY = sys.executable

NEED = CKPT.exists() and MAN.exists() and VMAIN.exists() and VBASE.exists()


def _torch_ok() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(NEED and _torch_ok(), "needs checkpoint + torch + data (not available in CI)")
class TestEvaluateConsistency(unittest.TestCase):
    def test_val_dry_run_matches_offline_val(self):
        r = subprocess.run([PY, "perception/evaluate.py", "--split", "val"], cwd=ROOT,
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        got = json.loads((ROOT / "results" / "eval_check_val.json").read_text(encoding="utf-8"))
        ref_main = json.loads(VMAIN.read_text(encoding="utf-8"))["val"]
        ref_base = json.loads(VBASE.read_text(encoding="utf-8"))["val"]
        self.assertAlmostEqual(got["main_resnet18_finetuned"]["accuracy"], ref_main["accuracy"], places=4)
        self.assertAlmostEqual(got["main_resnet18_finetuned"]["macro_f1"], ref_main["macro_f1"], places=4)
        self.assertAlmostEqual(got["baseline_dinov3_frozen_logreg_C0.01"]["accuracy"], ref_base["accuracy"], places=4)
        self.assertAlmostEqual(got["baseline_dinov3_frozen_logreg_C0.01"]["macro_f1"], ref_base["macro_f1"], places=4)

    def test_test_split_is_guarded(self):
        r = subprocess.run([PY, "perception/evaluate.py", "--split", "test"], cwd=ROOT,
                           capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("confirm-test-run", (r.stdout + r.stderr))


if __name__ == "__main__":
    unittest.main(verbosity=2)
