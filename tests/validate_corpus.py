"""Validate static/js/shotTracker.js against real swing recordings in V8.

Reads a local JSON manifest (default: tests/validation_cases.json, gitignored)
and a local video directory. Skips missing files so the repo stays
self-contained without committing private media or dataset labels.

Usage:
  uv run python tests/validate_corpus.py --corpus-dir /path/to/videos
  uv run python tests/validate_corpus.py --corpus-dir /path/to/videos --extra-dir /path/to/extra --cap30
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import cv2
import numpy as np
from py_mini_racer import MiniRacer

ROOT = Path(__file__).resolve().parents[1]


def decode(path: Path, bilinear: bool = False):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, raw_t = [], []
    rw = rh = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        sc = min(1.0, 768.0 / max(h, w))
        rw, rh = round(w * sc), round(h * sc)
        if bilinear:
            img = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
            b, g, r = (img[:, :, c].astype(np.uint16) for c in (0, 1, 2))
            frames.append(((77 * r + 150 * g + 29 * b) >> 8).astype(np.uint8))
        else:
            img = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        raw_t.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
    cap.release()
    ts = np.asarray(raw_t, dtype=np.float64)
    if not np.all(np.diff(ts) > 0):
        ts = np.arange(len(frames), dtype=np.float64) / fps
    return np.stack(frames), ts, rw, rh, fps


def run_case(js: MiniRacer, frames, ts, w, h, step=1):
    px = js.eval(f"tr=new ShotTracker({w},{h}); f=new Uint8Array({w*h})")
    push = js.eval("t => { tr.push(f, t); return tr.phase }")
    for i in range(0, len(frames), step):
        px[:] = frames[i].reshape(-1)
        if push(float(ts[i])) == "held":
            break
    js.eval("tr.flush?.()")
    pts = json.loads(js.eval("JSON.stringify(tr.points)"))
    tail = json.loads(js.eval(f"JSON.stringify((tr.points.length >= 4 || (tr.points.length >= 2 && tr.model?.shortFlight)) ? projectTrajectory(tr.points, tr.model, {w}, {h}) : [])"))
    return pts, tail


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=ROOT / "tests/validation_cases.json")
    ap.add_argument("--corpus-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--extra-dir", type=Path, default=None, help="directory containing extra clip filenames")
    ap.add_argument("--bilinear", action="store_true", help="use raw bilinear downscale + integer luma")
    ap.add_argument("--cap30", action="store_true", help="subsample high-FPS clips to ~30 fps")
    args = ap.parse_args()

    if not args.manifest.is_file():
        raise SystemExit(f"Manifest not found: {args.manifest} (local dataset files are not committed).")
    cases = json.loads(args.manifest.read_text())
    with MiniRacer() as js:
        js.eval((ROOT / "static/js/shotTracker.js").read_text().replace("export ", ""))
        ok = total_out = ok_in = total_in = skipped = 0
        bad, miss, durs = [], [], []
        for c in cases:
            base = args.corpus_dir if c.get("source") == "corpus" else args.extra_dir
            if base is None:
                skipped += 1
                continue
            path = base / c["file"]
            if not path.exists() and c.get("alt_file"):
                path = base / c["alt_file"]
            if not path.exists():
                skipped += 1
                continue
            frames, ts, w, h, fps = decode(path, bilinear=args.bilinear)
            step = max(1, round(fps / 30.0)) if args.cap30 else 1
            pts, tail = run_case(js, frames, ts, w, h, step=step)
            if c["kind"] == "outdoor":
                total_out += 1
            elif c["kind"] == "indoor":
                total_in += 1
            if pts:
                if c["kind"] == "practice":
                    bad.append((c["id"], c["kind"], len(pts)))
                else:
                    gx, gy = c["target"]
                    err = math.hypot(pts[0]["x"] * w - gx, pts[0]["y"] * h - gy)
                    dt0 = abs(pts[0]["t"] - c["frame"] / fps)
                    if err <= 20 and dt0 <= 0.15:
                        if c["kind"] == "outdoor":
                            ok += 1
                            durs.append(pts[-1]["t"] - pts[0]["t"])
                        else:
                            ok_in += 1
                    else:
                        bad.append((c["id"], c["kind"], f"err={err:.0f}px", f"dt={dt0:.2f}s"))
            elif c["kind"] in ("outdoor", "indoor"):
                miss.append(c["id"])
        med = statistics.median(durs) if durs else 0.0
        print(f"outdoor={ok}/{total_out} indoor={ok_in}/{total_in} bad={len(bad)} {bad} miss={len(miss)} {miss} med_dur={med:.2f}s skipped={skipped}")
        if bad:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
