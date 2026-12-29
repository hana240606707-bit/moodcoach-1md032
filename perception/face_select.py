"""S4.4 — multi-face selection + simple IoU tracking for live.py.

Rules
  1. Candidates = detections with score >= score_min.
  2. If a previous box exists: choose the candidate with the largest IoU with it (if IoU >= min_iou).
  3. Otherwise (first frame, or the tracked face is lost): choose the candidate with the largest
     "area x centrality" score  (area * 1 / (1 + (dist_centre / (0.25*diag))^2)).
Returns {"score", "box": (x1,y1,x2,y2), "how": "tracked" | "largest-central"} or None.
"""
from __future__ import annotations

import numpy as np


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = max(0, ax2 - ax1) * max(0, ay2 - ay1) + max(0, bx2 - bx1) * max(0, by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def select_face(dets, frame_shape, prev_box=None, score_min: float = 0.80, min_iou: float = 0.30):
    if dets is None or len(dets) == 0:
        return None
    h, w = frame_shape[:2]
    diag = float(np.hypot(w, h)); cx, cy = w / 2.0, h / 2.0
    cands = []
    for d in dets:
        s = float(d[4])
        if s < score_min:
            continue
        box = (float(d[0]), float(d[1]), float(d[2]), float(d[3]))
        cands.append((s, box))
    if not cands:
        return None

    if prev_box is not None:
        best_iou, best = -1.0, None
        for s, box in cands:
            v = _iou(box, prev_box)
            if v > best_iou:
                best_iou, best = v, (s, box)
        if best_iou >= min_iou:
            return {"score": best[0], "box": best[1], "how": "tracked", "iou": round(float(best_iou), 3)}

    def centrality_area(item):
        s, (x1, y1, x2, y2) = item
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        dist = float(np.hypot((x1 + x2) / 2 - cx, (y1 + y2) / 2 - cy))
        return area / (1.0 + (dist / (0.25 * diag)) ** 2)

    s, box = max(cands, key=centrality_area)
    return {"score": s, "box": box, "how": "largest-central"}
