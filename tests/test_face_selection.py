"""S4.4 unit tests for perception/face_select.py (pure numpy; runs in CI)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "perception"))
from face_select import select_face  # noqa: E402


def det(x1, y1, x2, y2, s):
    return np.array([x1, y1, x2, y2, s, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)


class TestFaceSelect(unittest.TestCase):
    def test_no_candidates_above_threshold(self):
        dets = np.stack([det(10, 10, 50, 50, 0.5)])
        self.assertIsNone(select_face(dets, (100, 100)))

    def test_picks_largest_central_without_track(self):
        # left small face, centre large face, corner tiny face
        dets = np.stack([det(0, 0, 20, 20, 0.99), det(30, 30, 80, 80, 0.90), det(95, 95, 99, 99, 0.99)])
        sel = select_face(dets, (100, 100))
        self.assertEqual(sel["how"], "largest-central")
        self.assertEqual(tuple(sel["box"]), (30.0, 30.0, 80.0, 80.0))

    def test_tracking_follows_previous_box(self):
        # previous box on the left face; left has LOWER score than right but overlaps prev -> tracked left
        dets = np.stack([det(10, 10, 50, 50, 0.85), det(60, 10, 99, 50, 0.99)])
        sel = select_face(dets, (100, 100), prev_box=(12, 12, 48, 48))
        self.assertEqual(sel["how"], "tracked")
        self.assertEqual(tuple(sel["box"]), (10.0, 10.0, 50.0, 50.0))

    def test_lost_track_falls_back_to_largest_central(self):
        dets = np.stack([det(10, 10, 50, 50, 0.99), det(55, 20, 95, 70, 0.90)])
        sel = select_face(dets, (100, 100), prev_box=(0, 90, 5, 99))   # IoU 0 with both
        self.assertEqual(sel["how"], "largest-central")


if __name__ == "__main__":
    unittest.main(verbosity=2)
