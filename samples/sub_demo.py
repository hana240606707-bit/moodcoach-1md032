"""Minimal ZMQ SUB demo: receive EmotionEvent JSON from perception/live.py --pub.

Terminal 1:  python perception/live.py --source split:test --limit 20 --pub tcp://127.0.0.1:5555
Terminal 2:  python samples/sub_demo.py 5555
"""
import json
import sys

import zmq

port = sys.argv[1] if len(sys.argv) > 1 else "5555"
ctx = zmq.Context()
sub = ctx.socket(zmq.SUB)
sub.connect(f"tcp://127.0.0.1:{port}")
sub.setsockopt_string(zmq.SUBSCRIBE, "")
print(f"listening on tcp://127.0.0.1:{port} ...", flush=True)
while True:
    ev = json.loads(sub.recv_string())
    print(ev["ts"], ev["session"], "face" if ev["face"] else "no-face", ev["emotion"], ev["confidence"], flush=True)
