"""Frame-by-frame server-side shot tracing using the exact browser ShotTracker JS.

Decoding via OpenCV reads every sequential frame without real-time playback drops
or missing-ctts B-frame timestamp skips, while running static/js/shotTracker.js
in V8 (py_mini_racer) keeps a single source of truth with live-camera mode.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
from py_mini_racer import MiniRacer


class UnusableVideo(ValueError):
    """Raised when an uploaded clip cannot be decoded or traced."""

ROOT = Path(__file__).resolve().parent
TRACKER_JS = ROOT / "static" / "js" / "shotTracker.js"
MAX_TRACE_FRAMES = 3600
_V8_LOCK = threading.Lock()


def _probe_monotonic_pts(path: str, limit: int = 120) -> bool:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise UnusableVideo("Couldn't decode this video. Try an H.264 MP4.")
    prev = None
    try:
        for _ in range(limit):
            if not cap.grab():
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC)
            if prev is not None and t <= prev:
                return False
            prev = t
    finally:
        cap.release()
    return True


def trace_video_file(path: str) -> dict:
    started = time.perf_counter()
    monotonic = _probe_monotonic_pts(path)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise UnusableVideo("Couldn't decode this video. Try an H.264 MP4.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not (1.0 <= fps <= 1000.0):
        fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    source = TRACKER_JS.read_text(encoding="utf-8").replace("export ", "")

    saw_ready = False
    frames_read = 0
    rw = rh = 0
    last_t = -1.0
    horizon_bgr = None

    try:
        with _V8_LOCK, MiniRacer() as js:
            js.eval(source + "\nlet _tr = null, _frame = null;")
            push = js.eval("t => { _tr.push(_frame, t); return _tr.phase; }")
            pixels = None
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                if frames_read >= MAX_TRACE_FRAMES:
                    raise UnusableVideo("Video is too long to trace frame-by-frame. Trim to under 30 seconds.")
                h, w = bgr.shape[:2]
                if pixels is None:
                    scale = min(1.0, 768.0 / max(h, w))
                    rw, rh = round(w * scale), round(h * scale)
                    pixels = js.eval(f"_tr = new ShotTracker({rw}, {rh}); _frame = new Uint8Array({rw * rh});")
                if w != rw or h != rh:
                    bgr = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                if monotonic:
                    t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    if frames_read > 0 and t <= last_t:
                        monotonic = False
                        t = last_t + 1.0 / fps
                else:
                    t = frames_read / fps
                if frames_read > 0 and t <= last_t:
                    t = last_t + 1.0 / fps
                last_t = t
                pixels[:] = gray.reshape(-1)
                phase = push(float(t))
                frames_read += 1
                was_ready = saw_ready
                if phase in ("ready", "tracking", "held"):
                    saw_ready = True
                if frames_read == 1 or (saw_ready and not was_ready) or phase == "held":
                    horizon_bgr = cv2.resize(bgr, (64, 128), interpolation=cv2.INTER_AREA)
                if phase == "held":
                    break

            if pixels is None:
                raise UnusableVideo("Couldn't decode any frames from this video. Try an H.264 MP4.")

            js.eval("_tr.flush?.();")
            if js.eval("_tr.phase") == "held":
                saw_ready = True
            if horizon_bgr is not None:
                hor_rgba = cv2.cvtColor(horizon_bgr, cv2.COLOR_BGR2RGBA)
                hor_buf = js.eval("let _hbuf = new Uint8Array(64 * 128 * 4); _hbuf")
                hor_buf[:] = hor_rgba.reshape(-1)
                js.eval("var _hor = estimateHorizonY(_hbuf, 64, 128);")
            else:
                js.eval("var _hor = null;")
            payload = json.loads(
                js.eval(
                    f"""JSON.stringify({{
                      points: _tr.points,
                      confirmed: Number.isFinite(_tr.confirmedAt) ? _tr.confirmedAt : null,
                      tail: (_tr.points.length >= 4 || (_tr.points.length >= 2 && _tr.model?.shortFlight)) ? projectTrajectory(_tr.points, _tr.model, {rw}, {rh}, _hor) : [],
                    }})"""
                )
            )
    finally:
        cap.release()

    duration = (total_frames / fps) if total_frames > 0 else max(last_t, frames_read / fps)
    return {
        "points": payload["points"],
        "tail": payload["tail"],
        "confirmed": payload["confirmed"],
        "saw_ready": saw_ready,
        "width": rw,
        "height": rh,
        "frames_read": frames_read,
        "fps": round(fps, 3),
        "duration": round(duration, 4),
        "monotonic_pts": monotonic,
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
