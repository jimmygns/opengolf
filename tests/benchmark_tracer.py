"""Score the *browser's* causal detector in V8. No model, server or video upload.

uv run --with mini-racer python tests/benchmark_tracer.py --search
uv run --with mini-racer python tests/benchmark_tracer.py --video PATH --labels tests/landmarks.json

Use --labels only with its corresponding video. The default test set is synthetic.
The search set is distinct; neither real footage nor the test set picks a winner.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from py_mini_racer import MiniRacer

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Clip:
    name: str
    frames: np.ndarray
    times: np.ndarray
    strike: int | None
    marks: dict[int, tuple[float, float]]


def scene(seed, fps, *, bright=False, negative='', dim=False, wide=False):
    """Independent projected ball + obstacles. Labels come from rendering, not detection."""
    rng = np.random.default_rng(seed)
    w, h = (384, 216) if wide else (216, 384)
    times = np.arange(0, 1.9, 1 / fps)
    strike = round(.64 * fps)
    ground = round(.80 * h)
    x = round(w * rng.uniform(.57, .78))
    if seed % 2:
        x = w - x
    dx = (w * rng.uniform(.44, .56) - x) * 1.1
    dy = -h * rng.uniform(.55, .72)
    k = rng.uniform(4, 13)
    base = np.full((h, w), 60, np.uint8)
    base[:round(.51*h)] = 232 if bright else 28
    for _ in range(18):
        center = int(rng.integers(w)), int(rng.integers(.52*h, .65*h))
        cv2.circle(base, center, 1, 217, -1)
    base = cv2.add(base, rng.integers(0, 10, base.shape, dtype=np.uint8))
    frames, labels = [], {}
    for f, now in enumerate(times):
        dt = now - times[strike]
        g = base.copy()
        # A nearby moving shaft, including when no shot is played.
        arm = (round(.46 * w), round(.46 * h))
        angle = min(1.7, max(-1.5, dt * 6))
        tip = (round(arm[0]+.32*h*math.sin(angle)), round(arm[1]+.32*h*math.cos(angle)))
        cv2.line(g, arm, tip, 170, 2)
        if dt <= 0 or negative in ('practice', 'shake'):
            cv2.circle(g, (x, ground), 3, 167 if dim else 230, -1)
        elif not negative and dt < .95 and not .195 < dt < .258:
            # Use a perspective curve with a small lateral bend and vertical drop.
            z = 1 + k*dt
            cx = round(x + dx*k*dt/z + .035*w*dt**2)
            cy = round(ground + dy*k*dt/z + .078*h*dt**2)
            shade = 53 if bright and cy < .51*h else 171 if dim else 239
            cv2.circle(g, (cx, cy), max(1,round(3.0/z)), shade, -1)
            labels[f] = ((cx+.5)/w, (cy+.5)/h)
        if negative == 'shake' and dt > 0:
            mat = np.float32([[1,0,round(8*math.sin(dt*8))],[0,1,round(-21*math.sin(dt*6))]])
            g = cv2.warpAffine(g, mat, (w,h), borderMode=cv2.BORDER_REPLICATE)
        if negative == 'flash' and .01 < dt < .14:
            g = cv2.add(g, 75)
        frames.append(np.clip(g.astype(np.int16)+rng.normal(0, 2.5, g.shape), 0, 255).astype(np.uint8))
    return Clip(negative or f"{'wide' if wide else 'tall'}-{fps}-{'sky' if bright else 'dim' if dim else 'night'}",
                np.stack(frames), times, None if negative else strike, labels)


def corpus(seed):
    positive = [scene(seed+i, fps, bright=i in (2, 4), dim=i in (3, 5), wide=i%3==1)
                for i, fps in enumerate([30, 60, 24, 60, 30, 30])]
    negative = [scene(seed+i+8, 30, negative=kind) for i,kind in enumerate(('practice','vanish','shake','flash'))]
    return positive + negative


def recording(path, labels):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f'Cannot open {path}')
    times, frames = [], []
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h,w = bgr.shape[:2]
        scale = min(1.,768/max(h,w))
        img = cv2.resize(bgr, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY))
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
    cap.release()
    if not frames:
        raise ValueError('No frames')
    if not np.all(np.diff(times)>0):
        times = np.arange(len(frames))/fps
    marks, strike = {}, None
    if labels:
        data = json.loads(labels.read_text())
        lw,lh = data.get('size',[540,960])
        marks = {i:(x/lw,y/lh) for i,x,y in data['ball']}
        strike = data['strike']
    if marks and (strike is None or min(marks) < 0 or max(marks) >= len(frames)):
        raise ValueError('Labels do not match this video')
    return Clip(path.name, np.stack(frames), np.asarray(times), strike, marks)


def replay(js, clip, params, stride=1, offset=0):
    _,h,w = clip.frames.shape
    pixels = js.eval(f'detector=new ShotTracker({w},{h},{json.dumps(params)}); frame=new Uint8Array({w*h})')
    step = js.eval('t => { detector.push(frame,t); return detector.phase }')
    for i in range(offset,len(clip.frames),stride):
        pixels[:] = clip.frames[i].reshape(-1)
        if step(float(clip.times[i])) == 'held':
            break
    js.eval('detector.flush?.()')
    return json.loads(js.eval('JSON.stringify({points:detector.points,confirmed:detector.confirmedAt})'))


def score(clip, result):
    points = result['points']
    if not points:
        return (0 if clip.strike is None else 100), 'no trace'
    if clip.strike is None:
        return 200, 'false launch'
    x,y,t = np.array([(p['x'],p['y'],p['t']) for p in points]).T
    assert np.all(np.diff(t)>0) and np.isfinite(x+y).all() and np.all((x>=0)&(x<=1)&(y>=0)&(y<=1))
    delay = result['confirmed']-clip.times[clip.strike]
    if abs(t[0]-clip.times[clip.strike]) > .09 or delay < 0:
        return 150, 'wrong event'
    _,h,w = clip.frames.shape
    errors = [math.hypot((np.interp(at,t,x)-mx)*w, (np.interp(at,t,y)-my)*h)
              for i,(mx,my) in clip.marks.items() if t[0] <= (at:=clip.times[i]) <= t[-1]]
    if not errors:
        return 100,'no labeled frames covered'
    miss = 1 - len(errors)/len(clip.marks)
    overrun = max(0,t[-1]-clip.times[max(clip.marks)]-.08)
    # Coverage alone rewards hallucinated trails; error alone rewards silence.
    cost = 65*miss + 140*np.mean(errors)/min(h,w) + 35*delay + 55*overrun
    return cost, (f'{len(errors)}/{len(clip.marks)} marks in time span, mean {np.mean(errors):.2f}px at {w}x{h}, '
                  f'lock +{delay*1000:.0f}ms, last point {t[-1]:.3f}s')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--search', action='store_true', help='evaluate alternate policies on development scenes')
    parser.add_argument('--video',type=Path)
    parser.add_argument('--labels',type=Path,help='manual ball coordinates; defaults to 540x960 unless size is specified')
    parser.add_argument('--output',type=Path,help='write normalized tracer points for the supplied video')
    args = parser.parse_args()
    with MiniRacer() as js:
        source = (ROOT/'static/js/shotTracker.js').read_text()
        js.eval(source.replace('export ', '') + '\nlet detector, frame;')
        if args.search:
            dev = corpus(7)
            scores = []
            for n,lum,gap in itertools.product((3,4,5),(130,145,160),(.16,.19)):
                policy = dict(minLaunch=n,launchLight=lum,maxGap=gap)
                losses = [score(c,replay(js,c,policy))[0] for c in dev]
                scores.append((float(np.mean(losses)), policy))
            print('Development loss, lower is better (no automatic deployment):')
            for cost,policy in sorted(scores,key=lambda row:row[0]):
                print(f'{cost:.3f}', json.dumps(policy))
        print('Shipped policy on separate synthetic scenes:')
        failed = False
        for clip in corpus(83) + [scene(24, 30, negative='shake')]:
            result = replay(js,clip,{})
            cost, summary = score(clip,result)
            print(f'{clip.name}: {summary}')
            failed |= cost >= 50
        if args.video:
            clip = recording(args.video,args.labels)
            result = replay(js,clip,{})
            if args.output:
                args.output.write_text(json.dumps(result,indent=2)+'\n')
            if args.labels:
                cost,summary = score(clip,result)
                print(f'{clip.name}: {summary}')
                failed |= cost >= 50
            else:
                print(f'{clip.name}: {len(result["points"])} points, no manual labels')
        if failed:
            raise SystemExit('One or more shot checks failed')


if __name__ == '__main__':
    main()
