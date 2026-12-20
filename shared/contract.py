"""Shared interface contract (MoodCoach) — EmotionEvent (JSON line per event).

The single data contract between the Perception part (A-group) and the Interaction part (B-group).
Transport: newline-delimited JSON over ZMQ PUB/SUB tcp://127.0.0.1:5555 (optional) or a JSONL file.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

EMOTIONS = ("happy", "neutral", "angry", "unknown")
SOURCES = ("live", "replay")
ACTIONS = ("ENCOURAGE", "RAISE_PACE", "SLOW_AND_REST", "PAUSE_ASK")
STATES = ("S0_GREET", "S1_GOAL", "S2_INSTRUCTION", "S3_CHECKIN", "S4_ADAPT", "S5_NEXT", "S6_CLOSE")


@dataclass
class EmotionEvent:
    ts: float          # unix time of the frame capture
    seq: int           # monotonic event counter within the session
    session: str       # session id (shared with all log files of the run)
    face: bool         # a face above threshold was detected in the frame
    emotion: str       # happy | neutral | angry | unknown  (smoothed)
    confidence: float  # mean class probability of the smoothed state (0-1)
    source: str        # live | replay
    frame_id: int

    def __post_init__(self) -> None:
        if self.emotion not in EMOTIONS:
            raise ValueError(f"bad emotion: {self.emotion}")
        if self.source not in SOURCES:
            raise ValueError(f"bad source: {self.source}")
        if not self.face:
            self.emotion = "unknown"

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, line: str) -> "EmotionEvent":
        return cls(**json.loads(line))


def now() -> float:
    return time.time()
