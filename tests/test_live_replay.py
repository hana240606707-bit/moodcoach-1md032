"""S4.2 — end-to-end replay test of perception/live.py (subprocess) + ZMQ PUB check.

Runs live.py on 12 held-out test images as a replay stream and checks:
  - events_<session>.jsonl: valid EmotionEvent records, strictly increasing seq, session/source fields
  - latency_<session>.jsonl: one record per frame, face=True for all 12, timing keys present, non-negative
  - a ZMQ SUB client receives at least one valid EmotionEvent when --pub is used
Skips when the checkpoint / data / OpenFace weights are not present (e.g. GitHub CI).
"""
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shared.contract import EmotionEvent  # noqa: E402

CKPT = ROOT / "checkpoints" / "final_3class.pt"
MAN = ROOT / "data" / "manifest_3class.csv"
W = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment0\weights\Alignment_RetinaFace.pth")
PY = sys.executable
SESSION = "unittest_live"
PORT = 5599


@unittest.skipUnless(CKPT.exists() and MAN.exists() and W.exists(), "needs checkpoint + weights + data")
class TestLiveReplay(unittest.TestCase):
    def test_live_replay_and_zmq(self):
        ev_p = ROOT / "logs" / f"events_{SESSION}.jsonl"
        lat_p = ROOT / "logs" / f"latency_{SESSION}.jsonl"
        for p in (ev_p, lat_p):
            if p.exists():
                p.unlink()
        sub = None
        ctx = None
        try:
            try:
                import zmq
                ctx = zmq.Context(); sub = ctx.socket(zmq.SUB)
                sub.connect(f"tcp://127.0.0.1:{PORT}"); sub.setsockopt_string(zmq.SUBSCRIBE, "")
                sub.setsockopt(zmq.RCVTIMEO, 20000)
            except Exception:
                sub = None

            cmd = [PY, "perception/live.py", "--source", "split:test", "--limit", "20", "--session", SESSION]
            if sub is not None:
                cmd += ["--pub", f"tcp://127.0.0.1:{PORT}"]
            r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
            self.assertEqual(r.returncode, 0, r.stderr[-500:])

            lines = ev_p.read_text(encoding="utf-8").splitlines()
            self.assertGreaterEqual(len(lines), 1)
            events = [EmotionEvent.from_json(l) for l in lines]
            seqs = [e.seq for e in events]
            self.assertEqual(seqs, sorted(seqs))
            self.assertEqual(len(set(seqs)), len(seqs))
            for e in events:
                self.assertIn(e.emotion, ("happy", "neutral", "angry", "unknown"))
                self.assertEqual(e.source, "replay")
                self.assertEqual(e.session, SESSION)
                self.assertTrue(0.0 <= e.confidence <= 1.0)

            lat = [json.loads(l) for l in lat_p.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lat), 20)
            self.assertTrue(all(x["face"] for x in lat))
            for k in ("dt_detect_ms", "dt_total_ms", "dt_classify_ms", "emitted", "emotion"):
                self.assertIn(k, lat[0])
            self.assertTrue(all(x["dt_detect_ms"] >= 0 and x["dt_total_ms"] >= 0 for x in lat))

            if sub is not None:
                msg = sub.recv_string()
                ev = EmotionEvent.from_json(msg)
                self.assertEqual(ev.session, SESSION)
        finally:
            if sub is not None:
                try:
                    sub.close(0); ctx.term()
                except Exception:
                    pass
            for p in (ev_p, lat_p):
                if p.exists():
                    p.unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
