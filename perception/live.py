"""A2 / P5 — live perception: webcam frame -> FaceDetector -> frozen classifier -> smoothing -> EmotionEvent JSON.

What it does (per processed frame):
    t_frame (capture) -> OpenFace FaceDetector (Lab 1 cell 3 numpy-frame patch) -> crop best face (score >= 0.80)
    -> frozen ResNet-18 (checkpoints/final_3class.pt, 224 px, ImageNet norm) -> softmax -> label/conf
    -> Smoother (perception/smoothing.py) -> EmotionEvent (shared/contract.py) emitted at --fps (default 5 Hz)

Writes:
    logs/events_<session>.jsonl    contract events (ts, seq, session, face, emotion, confidence, source, frame_id)
    logs/latency_<session>.jsonl   per-frame timings (t_frame, dt_detect_ms, dt_classify_ms, dt_total_ms ...)

Usage:
    python perception/live.py --source webcam --seconds 20 --fps 5
    python perception/live.py --source split:test --limit 60        # feed the held-out images as a stream (no camera)
    python perception/live.py --source dir:<folder> --fps 5
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perception"))

from shared.contract import EmotionEvent  # noqa: E402
from smoothing import Smoother  # noqa: E402
from face_select import select_face  # noqa: E402

A1 = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment1")
WEIGHTS = Path(r"C:\Users\Ruiji Huang\Documents\1MD032\assignment0\weights\Alignment_RetinaFace.pth")
CKPT = ROOT / "checkpoints" / "final_3class.pt"
CLASSES = ["happy", "neutral", "angry"]
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FACE_THRESHOLD = 0.80          # A1 Task 1 threshold (min TP 0.907 / max FP 0.717)

# --------------------------------------------------------------------------- #
# Lab 1 cell 3 patch: let FaceDetector.preprocess_image accept a numpy BGR frame
# --------------------------------------------------------------------------- #
import openface.face_detection as _ofd  # noqa: E402


def _patch_openface() -> None:
    """Make FaceDetector read numpy frames directly (no temp file per frame)."""
    if getattr(_ofd.FaceDetector.preprocess_image, "__name__", "") == "override_preprocess_image":
        return
    from typing import Union

    def override_preprocess_image(self, image_path: Union[str, np.ndarray], resize: float = 1.0):
        if isinstance(image_path, (str, os.PathLike)):
            img_raw = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img_raw is None:
                raise ValueError(f"Failed to read image from path: {image_path}")
        elif isinstance(image_path, np.ndarray):
            img_raw = image_path
        else:
            raise TypeError("image_path must be str/Path-like or a numpy.ndarray (BGR frame)")
        if img_raw.ndim == 2:
            img_raw = cv2.cvtColor(img_raw, cv2.COLOR_GRAY2BGR)
        elif img_raw.ndim == 3:
            if img_raw.shape[2] == 4:
                img_raw = cv2.cvtColor(img_raw, cv2.COLOR_BGRA2BGR)
            elif img_raw.shape[2] != 3:
                raise ValueError(f"Unsupported channel count: {img_raw.shape[2]}")

        img = img_raw.astype(np.float32, copy=False)
        if resize != 1.0:
            img = cv2.resize(img, None, fx=resize, fy=resize, interpolation=cv2.INTER_LINEAR)
        img -= (104.0, 117.0, 123.0)
        img = np.ascontiguousarray(img.transpose(2, 0, 1))
        return torch.from_numpy(img).unsqueeze(0).to(self.device), img_raw

    override_preprocess_image.__name__ = "override_preprocess_image"
    _ofd.FaceDetector.preprocess_image = override_preprocess_image


# --------------------------------------------------------------------------- #
def load_classifier(device: str):
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize(MEAN, STD)])
    return model, tf, ck.get("best_epoch")


@torch.inference_mode()
def classify(model, tf, crop_bgr: np.ndarray, device: str):
    """crop_bgr (H,W,3 BGR uint8) -> (label, confidence, probs list)."""
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    x = tf(Image.fromarray(rgb)).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    i = int(probs.argmax())
    return CLASSES[i], float(probs[i]), [round(float(p), 4) for p in probs]


def best_face(dets):
    """dets: (N,15) float array from detect_faces. -> (score, x1,y1,x2,y2) of the best face or None."""
    if dets is None or len(dets) == 0:
        return None
    k = int(np.argmax(dets[:, 4]))
    d = dets[k]
    return float(d[4]), int(d[0]), int(d[1]), int(d[2]), int(d[3])


# --------------------------------------------------------------------------- #
def frame_source(args):
    """Yield (frame_bgr, source_tag)."""
    src = args.source
    if src == "webcam":
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise SystemExit("cannot open camera 0")
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        t0 = time.time()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if args.seconds and (time.time() - t0) > args.seconds:
                    break
                yield frame, "live"
        finally:
            cap.release()
    elif src.startswith("split:"):
        import pandas as pd
        split = src.split(":", 1)[1]
        man = pd.read_csv(ROOT / "data" / "manifest_3class.csv")
        man = man[(man["split"] == split) & man["face_found"].astype(bool)].reset_index(drop=True)
        if args.limit:
            man = man.head(args.limit)
        for _, r in man.iterrows():
            frame = cv2.imread(str(A1 / r["path"]))
            if frame is not None:
                yield frame, "replay"
    elif src.startswith("dir:"):
        folder = Path(src.split(":", 1)[1])
        files = sorted([p for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
        for p in files[: args.limit or None]:
            frame = cv2.imread(str(p))
            if frame is not None:
                yield frame, "replay"
    else:
        raise SystemExit(f"unknown --source {src}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="webcam", help="webcam | split:test | split:val | dir:<folder>")
    ap.add_argument("--fps", type=float, default=5.0, help="event emission rate (Hz)")
    ap.add_argument("--seconds", type=float, default=20.0, help="stop after N seconds (webcam)")
    ap.add_argument("--limit", type=int, default=0, help="max images for split:/dir:")
    ap.add_argument("--session", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--display", action="store_true")
    ap.add_argument("--pub", default=None, help="optional ZMQ PUB address, e.g. tcp://127.0.0.1:5555")
    args = ap.parse_args()

    session = args.session or datetime.now().strftime("s%Y%m%d-%H%M%S")
    (ROOT / "logs").mkdir(exist_ok=True)
    ev_path = ROOT / "logs" / f"events_{session}.jsonl"
    lat_path = ROOT / "logs" / f"latency_{session}.jsonl"

    _patch_openface()
    cwd = Path.cwd()
    os.chdir(WEIGHTS.parent.parent)                  # openface loads ./weights/... at init
    from openface.face_detection import FaceDetector
    det = FaceDetector(model_path=str(WEIGHTS), device=args.device)
    os.chdir(cwd)

    model, tf, best_epoch = load_classifier(args.device)
    smoother = Smoother()
    print(f"session {session} | source {args.source} | device {args.device} | ckpt epoch {best_epoch}", flush=True)

    seq = 0
    frame_id = 0
    n_events = 0
    last_emit = 0.0
    t_start = time.time()
    ev_f = open(ev_path, "w", encoding="utf-8")
    lat_f = open(lat_path, "w", encoding="utf-8")
    pub_sock, zctx = None, None
    if args.pub:
        import zmq
        zctx = zmq.Context(); pub_sock = zctx.socket(zmq.PUB); pub_sock.bind(args.pub)
        time.sleep(0.3)                      # let SUB subscriptions arrive (ZMQ "slow joiner")
        print("ZMQ PUB bound on", args.pub, flush=True)
    prev_box = None
    try:
        for frame, tag in frame_source(args):
            frame_id += 1
            ts_capture = time.time()
            p0 = time.perf_counter()
            try:
                dets, _ = det.detect_faces(frame)
            except Exception:
                dets = None
            p1 = time.perf_counter()
            sel = select_face(dets, frame.shape, prev_box, score_min=FACE_THRESHOLD)
            face = sel is not None
            label, conf = "unknown", 0.0
            box = None
            if face:
                x1, y1, x2, y2 = [int(v) for v in sel["box"]]
                h, w = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                box = (x1, y1, x2, y2)
                prev_box = box
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    label, conf, _ = classify(model, tf, crop, args.device)
            else:
                prev_box = None
            p2 = time.perf_counter()

            state, sconf, switched = smoother.update(ts_capture, label, conf, face=face)

            emit = (ts_capture - last_emit) >= (1.0 / args.fps)
            if emit and n_events < 100000:
                last_emit = ts_capture
                ev = EmotionEvent(ts=round(ts_capture, 3), seq=seq, session=session, face=face,
                                  emotion=state, confidence=round(float(sconf), 4), source=tag, frame_id=frame_id)
                _line = ev.to_json()
                ev_f.write(_line + "\n")
                if pub_sock is not None:
                    try:
                        pub_sock.send_string(_line)
                    except Exception:
                        pass
                seq += 1
                n_events += 1

            lat_f.write(json.dumps({
                "ts": round(ts_capture, 3), "frame_id": frame_id, "session": session, "source": tag,
                "face": face, "emotion": state, "confidence": round(float(sconf), 4), "switched": bool(switched),
                "emitted": bool(emit),
                "dt_detect_ms": round((p1 - p0) * 1000, 2),
                "dt_classify_ms": round((p2 - p1) * 1000, 2) if face else None,
                "dt_total_ms": round((p2 - p0) * 1000, 2),
            }) + "\n")

            if args.display:
                vis = frame.copy()
                if box:
                    cv2.rectangle(vis, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
                cv2.putText(vis, f"{state} {sconf:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2, cv2.LINE_AA)
                cv2.imshow("live (ESC)", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
    finally:
        ev_f.close(); lat_f.close()
        if pub_sock is not None:
            try:
                pub_sock.close(0); zctx.term()
            except Exception:
                pass
        if args.display:
            cv2.destroyAllWindows()

    dt = time.time() - t_start
    print(f"frames {frame_id} | events {n_events} | {dt:.1f}s | events/s {n_events / max(dt, 1e-6):.2f}")
    print("wrote", ev_path)
    print("wrote", lat_path)


if __name__ == "__main__":
    main()
