"""Private-media-free regressions for handheld capture and QuickTime uploads."""
import json
import struct
import unittest
from pathlib import Path

import numpy as np
from py_mini_racer import MiniRacer

from tests import benchmark_tracer as bt

JS = Path(__file__).resolve().parents[1] / 'static/js'


def handheld_scene(fps, axis, negative='', amplitude=1):
    clip = bt.scene(84, fps, bright=True, negative=negative)
    _, h, w = clip.frames.shape
    # A textured background moving one pixel trips both unaligned shake checks.
    border = np.random.default_rng(5).integers(70, 130, (h, round(w * .15)), dtype=np.uint8)
    for i, frame in enumerate(clip.frames):
        frame[:, :border.shape[1]] = border
        frame[:, -border.shape[1]:] = border[::-1]
        offset = amplitude * (-1, 0, 1, 0)[i % 4]
        frame[:] = np.roll(frame, offset, axis=axis)
        if i in clip.marks:
            x, y = clip.marks[i]
            clip.marks[i] = (x + offset / w, y) if axis == 1 else (x, y + offset / h)
    return clip


def reordered_video(brand, version, offsets):
    """One three-sample chunk with dummy payload; only the timeline is parsed."""
    def box(tag, payload):
        return struct.pack('>I4s', 8 + len(payload), tag) + payload

    def words(*values):
        return struct.pack(f'>{len(values)}I', *values)

    ftyp = box(b'ftyp', brand + words(0))
    payload = box(b'mdat', bytes(3))
    avc = box(b'avc1', bytes(24) + struct.pack('>HH', 720, 1280) + bytes(50)
              + box(b'avcC', bytes([1, 77, 0, 31])))
    stbl = box(b'stbl', box(b'stsd', words(0, 1) + avc)
               + box(b'stsz', words(0, 1, 3))
               + box(b'stco', words(0, 1, len(ftyp) + 8))
               + box(b'stsc', words(0, 1, 1, 3, 1))
               + box(b'stts', words(0, 1, 3, 3000))
               + box(b'ctts', words(version << 24, 3)
                     + b''.join(words(1, delta & 0xffffffff) for delta in offsets)))
    mdia = box(b'mdia', box(b'mdhd', words(0, 0, 0, 90000, 9000))
               + box(b'hdlr', words(0, 0) + b'vide') + box(b'minf', stbl))
    return ftyp + payload + box(b'moov', box(b'trak', mdia))


class HandheldTests(unittest.TestCase):
    def test_shot_and_origin_follow_the_image_not_the_camera(self):
        with MiniRacer() as js:
            js.eval((JS / 'shotTracker.js').read_text().replace('export ', ''))
            for fps in (30, 60):
                for axis in (0, 1):
                    with self.subTest(fps=fps, axis=axis):
                        clip = handheld_scene(fps, axis)
                        result = bt.replay(js, clip, {})
                        cost, reason = bt.score(clip, result)
                        self.assertLess(cost, 20, reason)
                        first = result['points'][0]
                        image = clip.frames[clip.strike]
                        h, w = image.shape
                        ground = int(.7 * h)
                        yy, xx = np.where(image[ground:int(.9 * h)] > 210)
                        self.assertAlmostEqual(first['x'] * w, xx.mean() + .5, delta=3)
                        self.assertAlmostEqual(first['y'] * h, yy.mean() + ground + .5, delta=3)
                        self.assertAlmostEqual(first['t'], clip.times[clip.strike], delta=1 / fps)

    def test_moving_background_alone_does_not_launch(self):
        with MiniRacer() as js:
            js.eval((JS / 'shotTracker.js').read_text().replace('export ', ''))
            for kind in ('practice', 'vanish', 'flash'):
                for amplitude in (1, 6):
                    with self.subTest(kind=kind, amplitude=amplitude):
                        clip = handheld_scene(30, 0, kind, amplitude)
                        self.assertEqual(bt.replay(js, clip, {})['points'], [])

    def test_signed_quicktime_offsets_preserve_iso_timing(self):
        with MiniRacer() as js:
            js.eval((JS / 'mp4Demux.js').read_text().replace('export ', ''))
            read = js.eval('''() => demuxMp4({
              size: bytes.length,
              slice: (a,b) => ({arrayBuffer: async () => bytes.slice(a,b).buffer}),
            }).then(info => JSON.stringify(info.samples.map(s => s.timestamp)))''')
            for brand, version, offsets in (
                (b'qt  ', 0, (0, 3000, -3000)),
                (b'isom', 1, (0, 3000, -3000)),
                (b'isom', 0, (3000, 6000, 0)),
                (b'isom', 0, (0x80000000, 0x80000000 + 3000, 0x80000000 - 3000)),
            ):
                with self.subTest(brand=brand, version=version, offsets=offsets):
                    blob = reordered_video(brand, version, offsets)
                    data = js.eval(f'var bytes = new Uint8Array({len(blob)}); bytes')
                    data[:] = blob
                    self.assertEqual(json.loads(read().get()), [0, 66667, 33333])


if __name__ == '__main__':
    unittest.main()
