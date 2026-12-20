"""Unit tests for perception/smoothing.py (P6).

Run:  python tests/test_smoothing.py        (unittest, no pytest needed)
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "perception"))
from smoothing import Smoother  # noqa: E402


def feed(sm, seq):
    out = []
    for ts, lab, conf, face in seq:
        out.append(sm.update(ts, lab, conf, face=face))
    return out


class TestSmoother(unittest.TestCase):
    def test_alternating_flicker_no_switch(self):
        """happy/angry alternating every frame must NOT switch (no stable majority)."""
        sm = Smoother()
        seq = [(i * 0.2, "happy" if i % 2 == 0 else "angry", 0.9, True) for i in range(30)]  # 6 s
        out = feed(sm, seq)
        self.assertEqual(sm.state, "unknown")
        self.assertEqual(sum(1 for _, _, sw in out if sw), 0)

    def test_dwell_and_one_switch_per_change(self):
        """neutral for 2 s, then happy for 3.5 s -> unknown -> neutral -> happy, exactly 2 switches."""
        sm = Smoother()
        seq = [(i * 0.2, "neutral", 0.9, True) for i in range(10)]          # 0 .. 1.8 s
        seq += [(2.0 + i * 0.2, "happy", 0.9, True) for i in range(18)]      # 2.0 .. 5.4 s
        out = feed(sm, seq)
        states = [s for s, _, _ in out]
        switches = [i for i, (_, _, sw) in enumerate(out) if sw]
        self.assertEqual(sm.state, "happy")
        self.assertEqual(len(switches), 2, f"states={states}")
        # state must not change before the dwell is over
        self.assertNotIn("neutral", states[:5])

    def test_face_lost_goes_unknown(self):
        sm = Smoother()
        feed(sm, [(i * 0.2, "neutral", 0.9, True) for i in range(20)])      # 0 .. 3.8 s -> neutral
        self.assertEqual(sm.state, "neutral")
        out = feed(sm, [(4.0 + i * 0.2, "unknown", 0.0, False) for i in range(6)])  # 1.2 s without face
        self.assertEqual(sm.state, "unknown")
        self.assertTrue(any(sw for _, _, sw in out))

    def test_low_confidence_is_unknown(self):
        sm = Smoother()
        feed(sm, [(i * 0.2, "happy", 0.55, True) for i in range(25)])       # 5 s, below min_conf 0.6
        self.assertEqual(sm.state, "unknown")

    def test_refractory_blocks_quick_second_switch(self):
        sm = Smoother()
        seq = [(i * 0.2, "neutral", 0.9, True) for i in range(20)]          # -> neutral (switch ~2 s)
        seq += [(4.0 + i * 0.2, "happy", 0.9, True) for i in range(6)]       # happy just after switch
        out = feed(sm, seq)
        # cannot switch to happy yet inside the 3 s refractory window after the last switch
        self.assertEqual(sm.state, "neutral")


if __name__ == "__main__":
    unittest.main(verbosity=2)
