"""A2 / P6 — temporal smoothing of per-frame emotion predictions -> stable state.

Rules (as fixed in the plan / E1):
  - window_s   : majority vote over the predictions of the last `window_s` seconds (default 1.0 s)
  - min_conf   : predictions below this confidence count as "unknown" (default 0.6)
  - dwell_s    : a candidate state must stay the window majority for >= dwell_s before a switch (default 2.0 s)
  - refractory : after a switch, no new switch for >= refractory_s (default 3.0 s)
  - face=False : the state falls back to "unknown" once no face has been seen for face_lost_s (default 0.5 s)

`update(ts, label, conf, face) -> (state, confidence, switched)`
"""
from __future__ import annotations

from collections import deque


class Smoother:
    def __init__(self, window_s: float = 1.0, dwell_s: float = 2.0, min_conf: float = 0.6,
                 refractory_s: float = 3.0, face_lost_s: float = 0.5, min_share: float = 0.6):
        self.window_s = float(window_s)
        self.dwell_s = float(dwell_s)
        self.min_conf = float(min_conf)
        self.refractory_s = float(refractory_s)
        self.face_lost_s = float(face_lost_s)
        self.min_share = float(min_share)

        self.state = "unknown"
        self.state_conf = 0.0
        self.cand = None
        self.cand_since = None
        self.last_switch_ts = -1e18
        self.last_face_ts = -1e18
        self._buf: deque = deque()          # (ts, label, conf)

    # ------------------------------------------------------------------ #
    def _majority(self, ts: float):
        """Return (label, share) of the window majority, or (None, 0) if no clear majority."""
        while self._buf and ts - self._buf[0][0] > self.window_s:
            self._buf.popleft()
        if not self._buf:
            return None, 0.0
        counts = {}
        for _, lab, _ in self._buf:
            counts[lab] = counts.get(lab, 0) + 1
        n = len(self._buf)
        # tie -> keep current state if tied with it; otherwise prefer a real emotion over "unknown"
        best = max(counts.items(), key=lambda kv: (kv[1], kv[0] == self.state, kv[0] != "unknown"))
        share = best[1] / n
        if share < self.min_share:
            return None, share
        return best[0], share

    def update(self, ts: float, label: str, conf: float, face: bool = True):
        """Feed one frame prediction. Returns (state, confidence, switched)."""
        if not face:
            if self.state != "unknown" and (ts - self.last_face_ts) >= self.face_lost_s:
                self.state = "unknown"
                self.state_conf = 0.0
                self.cand = None
                self.cand_since = None
                self.last_switch_ts = ts
                self._buf.clear()
                return self.state, 0.0, True
            self.cand = None
            self.cand_since = None
            return self.state, self.state_conf, False

        self.last_face_ts = ts
        lab = label if (label in ("happy", "neutral", "angry") and conf >= self.min_conf) else "unknown"
        self._buf.append((ts, lab, float(conf)))

        cand, _share = self._majority(ts)
        if cand is None or cand == self.state:
            self.cand = None
            self.cand_since = None
            return self.state, self.state_conf, False

        if cand != self.cand:
            self.cand = cand
            self.cand_since = ts

        if (ts - self.cand_since) >= self.dwell_s and (ts - self.last_switch_ts) >= self.refractory_s:
            # switch
            confs = [c for _, l, c in self._buf if l == cand]
            self.state = cand
            self.state_conf = round(sum(confs) / max(1, len(confs)), 4) if confs else 0.0
            self.last_switch_ts = ts
            self.cand = None
            self.cand_since = None
            return self.state, self.state_conf, True

        return self.state, self.state_conf, False
