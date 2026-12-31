"""Local regression checks for the standalone Shot Tracer PWA. No private media required."""
from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

import cv2
from fastapi.testclient import TestClient
from py_mini_racer import MiniRacer

from app import app
from tests import benchmark_tracer as bt

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "static"


def _sw_paths() -> list[str]:
    shell = (STATIC / "sw.js").read_text(encoding="utf-8").split("new Set([", 1)[1].split("]);", 1)[0]
    return json.loads("[" + shell.strip().rstrip(",") + "]")


class ShotTracerTests(unittest.TestCase):
    def test_pwa_assets_and_no_review_links(self) -> None:
        manifest = json.loads((STATIC / "manifest.webmanifest").read_text(encoding="utf-8"))
        self.assertEqual(manifest["id"], "./")
        self.assertEqual(manifest["start_url"], "./")
        self.assertEqual(manifest["scope"], "./")
        self.assertEqual(manifest["display"], "standalone")
        for icon in manifest["icons"]:
            self.assertTrue(icon["src"].startswith("./icons/"), icon["src"])
            img = cv2.imread(str(STATIC / icon["src"].removeprefix("./")))
            self.assertIsNotNone(img, icon["src"])
            self.assertEqual(icon["sizes"], f"{img.shape[1]}x{img.shape[0]}")

        paths = _sw_paths()
        for path in paths:
            self.assertTrue(path.startswith("./"), path)
            target = STATIC / ("index.html" if path == "./" else path.removeprefix("./"))
            self.assertTrue(target.is_file(), f"missing precached asset: {path}")
        for required in ("./", "./js/tracer.js", "./js/clipRecorder.js", "./js/shotTracker.js", "./js/lumaGrabber.js", "./js/mp4Demux.js", "./js/webcodecsTracer.js", "./js/traceWorker.js", "./js/pwa.js", "./css/tracer.css", "./assets/sample-tee-bg.jpg"):
            self.assertIn(required, paths)

        root_rel = ("/review", "/static/", '"/css/', '"/js/', '"/icons/', '"/assets/', '"/manifest.webmanifest"', '"/sw.js"', '"/api/')
        for rel in ("index.html", "css/tracer.css", "js/tracer.js", "js/clipRecorder.js", "js/lumaGrabber.js", "js/traceWorker.js", "js/pwa.js", "manifest.webmanifest", "sw.js"):
            body = (STATIC / rel).read_text(encoding="utf-8")
            for forbidden in root_rel:
                self.assertNotIn(forbidden, body, f"{rel} contains {forbidden}")

    def test_app_routes_and_trace_validation(self) -> None:
        client = TestClient(app)
        root = client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("OpenTracer", root.text)
        self.assertIn("Shot Tracer", root.text)
        self.assertNotIn("/review", root.text)

        self.assertEqual(client.get("/tracer").status_code, 200)
        self.assertEqual(client.get("/review").status_code, 404)
        self.assertEqual(client.get("/api/health").json()["ok"], True)

        sw = client.get("/sw.js")
        self.assertEqual(sw.status_code, 200)
        self.assertEqual(sw.headers.get("service-worker-allowed"), "/")
        self.assertIn("no-cache", sw.headers.get("cache-control", ""))

        # Every precached URL must return 200 without redirect (sw.js uses redirect: "error").
        for path in _sw_paths():
            url = "/" + path.removeprefix("./")
            resp = client.get(url, follow_redirects=False)
            self.assertEqual(resp.status_code, 200, url)

        self.assertEqual(client.post("/api/trace", files={"video": ("e.mp4", b"", "video/mp4")}).status_code, 400)
        self.assertEqual(client.post("/api/trace", files={"video": ("bad.mp4", b"not-a-video", "video/mp4")}).status_code, 422)

    def test_shot_tracker_synthetic_suite(self) -> None:
        source = (STATIC / "js/shotTracker.js").read_text(encoding="utf-8").replace("export ", "")
        with MiniRacer() as js:
            js.eval(source)
            for clip in bt.corpus(83):
                with self.subTest(clip=clip.name):
                    res = bt.replay(js, clip, {})
                    cost, msg = bt.score(clip, res)
                    self.assertLess(cost, 50, f"{clip.name}: {msg} (cost={cost})")

    def test_low_rate_ball_crossing_a_tree_line(self) -> None:
        import numpy as np

        # The ball disappears against grass for three frames, then changes
        # from dark to bright over trees and back to dark against the sky.
        w, h = 288, 512
        tee = (155, 400)
        background = np.full((h, w), 165, np.uint8)
        background[:284] = 52
        background[:251] = 218
        times = np.arange(32) / 20
        impact = 0.57

        def scene(slope, control):
            frames = []
            marks = {}
            for i, t in enumerate(times):
                frame = background.copy()
                if t < impact or control == 'ball stays':
                    cv2.circle(frame, tee, 2, 238, -1)
                if i in (12, 13, 17, 18, 19, 20) and control != 'no flight':
                    dt = t - impact
                    rise = 200 * 9 * dt / (1 + 9 * dt)
                    x, y = round(tee[0] + slope * rise), round(tee[1] - rise)
                    if control == 'unrelated dot' and i >= 17:
                        x += 16
                    shade = 198 if y < 251 else (74 if y < 284 else 149)
                    cv2.circle(frame, (x, y), 1, shade, -1)
                    marks[i] = ((x + .5) / w, (y + .5) / h)
                frames.append(frame)
            return bt.Clip('crossing', np.stack(frames), times, 11, marks)

        with MiniRacer() as js:
            js.eval((STATIC / 'js/shotTracker.js').read_text().replace('export ', ''))
            for slope in (-.2, 0, .2):
                for control in ('shot', 'ball stays', 'no flight', 'unrelated dot'):
                    with self.subTest(slope=slope, control=control):
                        clip = scene(slope, control)
                        points = bt.replay(js, clip, {})['points']
                        if control != 'shot':
                            self.assertEqual(points, [])
                            continue
                        self.assertEqual(len(points), 1 + len(clip.marks))
                        self.assertAlmostEqual(points[0]['t'], impact, delta=.02)
                        self.assertAlmostEqual(points[0]['x'] * w, tee[0] + .5, delta=1)
                        self.assertAlmostEqual(points[0]['y'] * h, tee[1] + .5, delta=1)
                        for p, (i, (x, y)) in zip(points[1:], clip.marks.items()):
                            self.assertAlmostEqual(p['t'], times[i])
                            self.assertLess(math.hypot((p['x'] - x) * w, (p['y'] - y) * h), 2)
                            self.assertEqual(p['gap'], i == 17)

    def test_project_trajectory_contracts(self) -> None:
        source = (STATIC / "js/shotTracker.js").read_text(encoding="utf-8").replace("export ", "")
        with MiniRacer() as js:
            js.eval(source)
            self.assertEqual(js.eval("JSON.stringify(projectTrajectory([], null, 432, 768))"), "[]")
            self.assertEqual(
                js.eval("JSON.stringify(projectTrajectory([{t:0,x:.5,y:.8},{t:.1,x:.5,y:.6},{t:.2,x:.5,y:.4}], null, 432, 768))"),
                "[]",
            )
            self.assertEqual(
                js.eval("JSON.stringify(projectTrajectory([{t:0,x:NaN,y:.8},{t:.1,x:.5,y:.6},{t:.2,x:.5,y:.4},{t:.3,x:.5,y:.3}], null, 432, 768))"),
                "[]",
            )
            pts = [
                {
                    "t": i * 0.05,
                    "x": 0.65 - (1.4 * i * 0.05) / (1 + 0.6 * i),
                    "y": 0.78 - (6.2 * i * 0.05) / (1 + 0.6 * i),
                }
                for i in range(18)
            ]
            for w, h in ((432, 768), (768, 432)):
                tail = json.loads(js.eval(f"JSON.stringify(projectTrajectory({json.dumps(pts)}, null, {w}, {h}))"))
                self.assertGreater(len(tail), 5)
                self.assertAlmostEqual(tail[0]["x"], pts[-1]["x"], places=6)
                self.assertAlmostEqual(tail[0]["y"], pts[-1]["y"], places=6)
                for i, p in enumerate(tail):
                    self.assertTrue(math.isfinite(p["t"]) and math.isfinite(p["x"]) and math.isfinite(p["y"]))
                    if i > 0:
                        self.assertGreater(p["t"], tail[i - 1]["t"])

            # Short-flight continuation allows 2+ points only when model.shortFlight is truthy.
            self.assertEqual(
                js.eval("JSON.stringify(projectTrajectory([{t:0,x:.5,y:.8},{t:.1,x:.5,y:.6},{t:.2,x:.5,y:.4}], {}, 432, 768))"),
                "[]",
            )
            self.assertEqual(
                js.eval("JSON.stringify(projectTrajectory([{t:0,x:.5,y:.8},{t:.03,x:NaN,y:.65}], {shortFlight:true,vx:0,vy:-2000,k:10}, 432, 768))"),
                "[]",
            )
            stail = json.loads(js.eval(
                "JSON.stringify(projectTrajectory([{t:1.0,x:.58,y:.77},{t:1.033,x:.58,y:.64}], {shortFlight:true,vx:10,vy:-2400,k:10}, 432, 768))"
            ))
            self.assertGreater(len(stail), 4)
            self.assertAlmostEqual(stail[0]["t"], 1.033, places=6)
            self.assertAlmostEqual(stail[0]["y"], 0.64, places=6)
            self.assertLess(stail[-1]["y"], stail[0]["y"])
            for i, p in enumerate(stail):
                self.assertTrue(math.isfinite(p["t"]) and math.isfinite(p["x"]) and math.isfinite(p["y"]))
                if i > 0:
                    self.assertGreater(p["t"], stail[i - 1]["t"])

            # Optional horizon shifts landing height cleanly; already-descending low shots return no stub.
            tail_high = json.loads(js.eval(
                f"JSON.stringify(projectTrajectory({json.dumps(pts)}, null, 432, 768, {{y: 0.42, conf: 0.95}}))"
            ))
            tail_low = json.loads(js.eval(
                f"JSON.stringify(projectTrajectory({json.dumps(pts)}, null, 432, 768, {{y: 0.54, conf: 0.95}}))"
            ))
            self.assertLess(tail_high[-1]["y"], tail_low[-1]["y"] - 0.04)
            low_chunk = [
                {"t": 0.0 + i * 0.05, "x": 0.5, "y": 0.78 - 1.4 * (i * 0.05) + 1.8 * (i * 0.05) ** 2}
                for i in range(12)
            ]
            self.assertEqual(
                js.eval(f"JSON.stringify(projectTrajectory({json.dumps(low_chunk)}, null, 432, 768, {{y: 0.45, conf: 0.9}}))"),
                "[]",
            )
            # Low-confidence downward horizon estimate is ignored rather than pulling landing into the ground.
            tail_none = json.loads(js.eval(f"JSON.stringify(projectTrajectory({json.dumps(pts)}, null, 432, 768, null))"))
            tail_noisy_dn = json.loads(js.eval(
                f"JSON.stringify(projectTrajectory({json.dumps(pts)}, null, 432, 768, {{y: 0.58, conf: 0.25}}))"
            ))
            self.assertAlmostEqual(tail_none[-1]["y"], tail_noisy_dn[-1]["y"], places=6)
            # Lateral frame exit clips cleanly to [0, 1] instead of dangling offscreen.
            side_pts = [
                {"t": i * 0.05, "x": 0.72 + 0.08 * i, "y": 0.78 - 0.12 * i + 0.015 * i * i}
                for i in range(4)
            ]
            side_tail = json.loads(js.eval(f"JSON.stringify(projectTrajectory({json.dumps(side_pts)}, null, 432, 768))"))
            self.assertTrue(all(0.0 <= p["x"] <= 1.0 for p in side_tail), side_tail[-1] if side_tail else None)

    def test_estimate_horizon_y(self) -> None:
        import numpy as np
        source = (STATIC / "js/shotTracker.js").read_text(encoding="utf-8").replace("export ", "")
        with MiniRacer() as js:
            js.eval(source)
            buf = js.eval("const _hb = new Uint8Array(64 * 128 * 4); _hb")
            for true_y in (0.43, 0.55):
                img = np.zeros((128, 64, 4), dtype=np.uint8)
                cut = int(round(true_y * 128))
                sky = int(round(0.28 * 128))
                img[:sky, :, :3] = (170, 200, 235)  # sky
                img[sky:cut, :, :3] = (35, 50, 30)  # dark treeline
                # Smooth green turf with a dark golfer column in the center
                img[cut:, :, :3] = (85, 138, 62)
                img[cut - 10:, 24:38, :3] = (30, 32, 36)
                img[:, :, 3] = 255
                buf[:] = img.reshape(-1)
                res = json.loads(js.eval("JSON.stringify(estimateHorizonY(_hb, 64, 128))"))
                self.assertIsNotNone(res)
                self.assertAlmostEqual(res["y"], true_y, delta=0.025)
                self.assertGreater(res["conf"], 0.65)

            # Rough green tree canopy above smooth turf should not trick the horizon into the treetops.
            rng = np.random.default_rng(42)
            img = np.zeros((128, 64, 4), dtype=np.uint8)
            img[:40, :, :3] = (180, 205, 230)
            noise = rng.integers(-45, 46, (24, 64, 1))
            img[40:64, :, :3] = np.clip(np.array([45, 95, 35]) + noise, 0, 255).astype(np.uint8)
            img[64:, :, :3] = (90, 145, 65)
            img[:, :, 3] = 255
            buf[:] = img.reshape(-1)
            res = json.loads(js.eval("JSON.stringify(estimateHorizonY(_hb, 64, 128))"))
            self.assertIsNotNone(res)
            self.assertGreater(res["y"], 0.48)

            # Non-green (brown desert / indoor) scene returns null so caller uses framing prior.
            brown = np.full((128, 64, 4), (130, 118, 98, 255), dtype=np.uint8)
            buf[:] = brown.reshape(-1)
            self.assertEqual(js.eval("estimateHorizonY(_hb, 64, 128)"), None)
            self.assertEqual(js.eval("estimateHorizonY(new Uint8Array(10), 64, 128)"), None)

    def test_shot_tracker_reset_matches_fresh(self) -> None:
        source = (STATIC / "js/shotTracker.js").read_text(encoding="utf-8").replace("export ", "")
        clip = bt.scene(83, 60)
        h, w = clip.frames.shape[1:]
        with MiniRacer() as js:
            js.eval(source)
            px = js.eval(f"const _tr = new ShotTracker({w}, {h}), _fr = new Uint8Array({w * h}); _fr")
            for f, t in zip(clip.frames, clip.times):
                px[:] = f.reshape(-1)
                js.eval(f"_tr.push(_fr, {float(t)})")
            js.eval("_tr.flush()")
            first = js.eval("JSON.stringify({phase:_tr.phase, points:_tr.points, model:_tr.model})")
            js.eval("_tr.reset()")
            for f, t in zip(clip.frames, clip.times):
                px[:] = f.reshape(-1)
                js.eval(f"_tr.push(_fr, {float(t)})")
            js.eval("_tr.flush()")
            second = js.eval("JSON.stringify({phase:_tr.phase, points:_tr.points, model:_tr.model})")
            self.assertEqual(first, second)

    def test_cpu_area_downsampler_matches_opencv(self) -> None:
        import numpy as np
        source = (STATIC / "js/lumaGrabber.js").read_text(encoding="utf-8")
        fn_src = source[source.index("function buildAreaAxis"):].replace("export ", "")
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, (180, 320), dtype=np.uint8)
        cv2.circle(img, (210, 120), 6, 250, -1)
        rot_map = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        with MiniRacer() as js:
            js.eval(fn_src + "\nconst _lut = new Uint8Array(256); for (let i=0;i<256;i++) _lut[i]=i;")
            src_px = js.eval(f"const _s = new Uint8Array({img.size}); _s")
            src_px[:] = img.reshape(-1)
            for rot, cv_rot in rot_map.items():
                rw, rh = (72, 128) if rot in (90, 270) else (128, 72)
                dst_px = js.eval(
                    f"(() => {{ const d = new Uint8Array({rw*rh}); "
                    f"createCpuAreaDownsampler(320, 180, {rot}, {rw}, {rh})(_s, 0, 320, 0, 0, _lut, d); return d; }})()"
                )
                got = np.array(dst_px, dtype=np.uint8).reshape((rh, rw))
                ref = cv2.resize(img if cv_rot is None else cv2.rotate(img, cv_rot), (rw, rh), interpolation=cv2.INTER_AREA)
                mae = float(np.mean(np.abs(got.astype(np.float32) - ref.astype(np.float32))))
                self.assertLess(mae, 0.6, f"rot={rot} mae={mae}")

    def test_clip_recorder_helpers(self) -> None:
        source = (STATIC / "js/clipRecorder.js").read_text(encoding="utf-8").replace("export ", "")
        with MiniRacer() as js:
            js.eval(source)
            self.assertEqual(js.eval("clipWindow([])"), None)
            self.assertEqual(js.eval("clipWindow([{t: NaN}])"), None)
            self.assertAlmostEqual(js.eval("CLIP_PRE"), 1.5, places=6)
            self.assertAlmostEqual(js.eval("CLIP_POST"), 3.5, places=6)
            self.assertAlmostEqual(js.eval("CLIP_DUR"), 5.0, places=6)
            for hit in (0.0, 0.25, 1.5, 12.345):
                win = json.loads(js.eval(f"JSON.stringify(clipWindow([{{t:{hit},x:.5,y:.8}}]))"))
                self.assertAlmostEqual(win["hit"], hit, places=6)
                self.assertAlmostEqual(win["start"], hit - 1.5, places=6)
                self.assertAlmostEqual(win["end"], hit + 3.5, places=6)
                self.assertAlmostEqual(win["duration"], 5.0, places=6)
                self.assertAlmostEqual(win["end"] - win["start"], 5.0, places=6)

            pts = "[{t:1.0,x:.5,y:.8},{t:2.0,x:.5,y:.3}]"
            tail = "[{t:2.0,x:.5,y:.3},{t:3.5,x:.5,y:.6}]"
            self.assertEqual(js.eval(f"tailFractionAt({pts}, {tail}, 1.5)"), 0)
            mid = js.eval(f"tailFractionAt({pts}, {tail}, 2.525)")
            self.assertAlmostEqual(mid, 0.875, places=6)
            self.assertEqual(js.eval(f"tailFractionAt({pts}, {tail}, 4.0)"), 1)
            self.assertEqual(js.eval(f"tailFractionAt({pts}, [], 3.0)"), 0)

            for sw, sh, md, exp in (
                (1080, 1920, 960, {"w": 540, "h": 960}),
                (720, 1280, 720, {"w": 406, "h": 720}),
                (431, 767, 960, {"w": 432, "h": 768}),
                (1920, 1080, 960, {"w": 960, "h": 540}),
            ):
                dims = json.loads(js.eval(f"JSON.stringify(clipDimensions({sw}, {sh}, {md}))"))
                self.assertEqual(dims["w"] % 2, 0)
                self.assertEqual(dims["h"] % 2, 0)
                self.assertLessEqual(max(dims["w"], dims["h"]), md)
                self.assertEqual(dims, exp)

            self.assertEqual(js.eval("baseVideoMime('video/mp4;codecs=avc1.42E01F')"), "video/mp4")
            self.assertEqual(js.eval("baseVideoMime('video/webm;codecs=vp9')"), "video/webm")
            self.assertEqual(js.eval("baseVideoMime('')"), "video/webm")
            self.assertEqual(js.eval("clipExtension('video/mp4;codecs=avc1')"), "mp4")
            self.assertEqual(js.eval("clipExtension('video/webm')"), "webm")
            name = js.eval("clipFilename('video/mp4;codecs=avc1', new Date(2026, 11, 28, 9, 5, 3))")
            self.assertEqual(name, "opentracer-shot-20261228-090503.mp4")

            frames = "[{t:0.5,id:1},{t:0.8,id:2},{t:1.2,id:3}]"
            self.assertEqual(js.eval("frameAt([], 1.0)"), None)
            self.assertEqual(js.eval(f"frameAt({frames}, 0.0).id"), 1)
            self.assertEqual(js.eval(f"frameAt({frames}, 0.8).id"), 2)
            self.assertEqual(js.eval(f"frameAt({frames}, 1.19).id"), 2)
            self.assertEqual(js.eval(f"frameAt({frames}, 5.0).id"), 3)


if __name__ == "__main__":
    unittest.main()
