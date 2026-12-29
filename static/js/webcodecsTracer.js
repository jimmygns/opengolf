// Standalone, zero-dropped-frame on-device video tracer powered by WebCodecs.
// Decodes MP4/MOV sequentially with hardware acceleration preferred, downsamples
// high-FPS recordings to ~30 fps before pixel readback (closing skipped frames
// immediately), and uses a WebGL2 exact INTER_AREA GPU shader (4-pixel RGBA pack)
// with separable CPU INTER_AREA and 2D canvas fallbacks.

import { createCpuAreaDownsampler, createGlLumaGrabber } from "./lumaGrabber.js";
import { demuxMp4 } from "./mp4Demux.js";
import { ShotTracker, estimateHorizonY, projectTrajectory } from "./shotTracker.js";

const TARGET_FPS = 30;
const MAX_TRACE_FRAMES = 3600;
const BATCH_BYTES = 4 * 1024 * 1024;
const YUV_8BIT = new Set(["I420", "I420A", "NV12", "NV21"]);

const FULL_LUT = new Uint8Array(256);
const TV_LUT = new Uint8Array(256);
for (let i = 0; i < 256; i++) {
  FULL_LUT[i] = i;
  TV_LUT[i] = Math.max(0, Math.min(255, Math.round(((i - 16) * 255) / 219)));
}

function drawFallbackGray(frame, rotation, rw, rh, state, dst) {
  if (!state.ctx) {
    const canvas = typeof OffscreenCanvas === "function"
      ? new OffscreenCanvas(rw, rh)
      : Object.assign(document.createElement("canvas"), { width: rw, height: rh });
    state.ctx = canvas.getContext("2d", { willReadFrequently: true });
    state.ctx.imageSmoothingQuality = "medium";
  }
  const ctx = state.ctx;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  const fRot = (((frame.rotation ?? 0) % 360) + 360) % 360;
  const rot = (rotation - fRot + 360) % 360;
  if (rot === 90) {
    ctx.translate(rw, 0);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(frame, 0, 0, rh, rw);
  } else if (rot === 180) {
    ctx.translate(rw, rh);
    ctx.rotate(Math.PI);
    ctx.drawImage(frame, 0, 0, rw, rh);
  } else if (rot === 270) {
    ctx.translate(0, rh);
    ctx.rotate(-Math.PI / 2);
    ctx.drawImage(frame, 0, 0, rh, rw);
  } else {
    ctx.drawImage(frame, 0, 0, rw, rh);
  }
  ctx.restore();
  const { data } = ctx.getImageData(0, 0, rw, rh);
  for (let i = 0, j = 0; i < dst.length; i++, j += 4) {
    dst[i] = (77 * data[j] + 150 * data[j + 1] + 29 * data[j + 2]) >> 8;
  }
}

function sampleHorizon(frame, rotation) {
  try {
    const sw = 64, sh = 128;
    const canvas = typeof OffscreenCanvas === "function"
      ? new OffscreenCanvas(sw, sh)
      : (typeof document !== "undefined" ? Object.assign(document.createElement("canvas"), { width: sw, height: sh }) : null);
    if (!canvas) return null;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    const fRot = (((frame.rotation ?? 0) % 360) + 360) % 360;
    const rot = (rotation - fRot + 360) % 360;
    if (rot === 90) {
      ctx.translate(sw, 0);
      ctx.rotate(Math.PI / 2);
      ctx.drawImage(frame, 0, 0, sh, sw);
    } else if (rot === 180) {
      ctx.translate(sw, sh);
      ctx.rotate(Math.PI);
      ctx.drawImage(frame, 0, 0, sw, sh);
    } else if (rot === 270) {
      ctx.translate(0, sh);
      ctx.rotate(-Math.PI / 2);
      ctx.drawImage(frame, 0, 0, sh, sw);
    } else {
      ctx.drawImage(frame, 0, 0, sw, sh);
    }
    return estimateHorizonY(ctx.getImageData(0, 0, sw, sh).data, sw, sh);
  } catch {
    return null;
  }
}

async function extractGray(frame, rotation, rw, rh, state, dst) {
  if (!state.meta) {
    state.meta = {
      format: frame.format ?? "null",
      fullRange: frame.colorSpace?.fullRange ?? null,
      frameRot: frame.rotation ?? 0,
      coded: `${frame.codedWidth}x${frame.codedHeight}`,
      disp: `${frame.displayWidth}x${frame.displayHeight}`,
      grabber: "unknown",
    };
  }

  // 1. GPU WebGL2 exact fractional INTER_AREA + 4-pixel RGBA pack (avoids full 4K/1080p YUV copy).
  if (!state.glFailed) {
    if (state.gl === undefined) state.gl = createGlLumaGrabber(rw, rh);
    if (state.gl) {
      try {
        const fRot = (((frame.rotation ?? 0) % 360) + 360) % 360;
        const needRot = (rotation - fRot + 360) % 360;
        const srcW = frame.displayWidth || frame.codedWidth;
        const srcH = frame.displayHeight || frame.codedHeight;
        if (state.gl.grab(frame, srcW, srcH, needRot, dst)) {
          state.meta.grabber = "webgl2";
          return;
        }
      } catch { /* Fall through to CPU Y-plane path */ }
      state.gl.dispose();
      state.gl = null;
    }
    state.glFailed = true;
  }

  // 2. Separable fractional INTER_AREA on 8-bit Y plane via copyTo.
  if (!state.forceCanvas && YUV_8BIT.has(frame.format)) {
    try {
      const need = frame.allocationSize();
      if (!state.raw || state.raw.byteLength < need) state.raw = new Uint8Array(need);
      const layout = await frame.copyTo(state.raw);
      const vr = frame.visibleRect;
      const cw = vr?.width || frame.codedWidth;
      const ch = vr?.height || frame.codedHeight;
      const vx = vr?.x || 0;
      const vy = vr?.y || 0;
      const key = `${cw}x${ch}:${rotation}`;
      if (state.cpuKey !== key) {
        state.cpuDown = createCpuAreaDownsampler(cw, ch, rotation, rw, rh);
        state.cpuKey = key;
      }
      const lut = frame.colorSpace?.fullRange === false ? TV_LUT : FULL_LUT;
      state.cpuDown(state.raw, layout[0].offset, layout[0].stride, vx, vy, lut, dst);
      state.meta.grabber = "cpu-area";
      return;
    } catch {
      state.forceCanvas = true;
    }
  }

  // 3. 2D canvas fallback (e.g. 10-bit HDR when WebGL2 is unavailable).
  state.meta.grabber = "canvas";
  drawFallbackGray(frame, rotation, rw, rh, state, dst);
}

async function resolveConfig(info) {
  const candidates = [info.codec];
  if (info.codec.startsWith("hvc1.")) candidates.push(info.codec.replace("hvc1.", "hev1."));
  else if (info.codec.startsWith("hev1.")) candidates.push(info.codec.replace("hev1.", "hvc1."));
  for (const hardwareAcceleration of ["prefer-hardware", "no-preference"]) {
    for (const codec of candidates) {
      const cfg = {
        codec,
        codedWidth: info.width,
        codedHeight: info.height,
        description: info.description,
        hardwareAcceleration,
        optimizeForLatency: false,
      };
      try {
        const res = await VideoDecoder.isConfigSupported(cfg);
        if (res?.supported) return { ...(res.config || cfg), hardwareAcceleration };
      } catch { /* Try next candidate */ }
    }
  }
  return null;
}

async function* readSampleBatches(file, samples, limit) {
  let i = 0;
  while (i < limit) {
    const base = samples[i].offset;
    let end = base + samples[i].size;
    let j = i + 1;
    while (j < limit) {
      const s = samples[j];
      const nextEnd = Math.max(end, s.offset + s.size);
      if (s.offset < base || nextEnd - base > BATCH_BYTES || s.offset - end > 256 * 1024) break;
      end = nextEnd;
      j++;
    }
    const buf = new Uint8Array(await file.slice(base, end).arrayBuffer());
    yield { start: i, end: j, base, buf };
    i = j;
  }
}

export async function traceWithWebCodecs(file, { signal, onProgress } = {}) {
  if (typeof VideoDecoder !== "function" || typeof EncodedVideoChunk !== "function") return null;
  const started = performance.now();
  const info = await demuxMp4(file).catch(() => null);
  if (!info || !info.samples.length) return null;
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");

  const config = await resolveConfig(info);
  if (!config) return null;
  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");

  const swapped = info.rotation === 90 || info.rotation === 270;
  const dispW = swapped ? info.height : info.width;
  const dispH = swapped ? info.width : info.height;
  const scale = Math.min(1, 768 / Math.max(dispW, dispH));
  // Round width to a multiple of 4 so packed RGBA readPixels writes straight into `gray`.
  const rw = Math.max(4, Math.round((dispW * scale) / 4) * 4);
  const rh = Math.max(2, Math.round((dispH * scale) / 2) * 2);
  const stride = Math.max(1, Math.round(info.fps / TARGET_FPS));

  const gray = new Uint8Array(rw * rh);
  const state = { gl: undefined, glFailed: false, raw: null, cpuDown: null, cpuKey: "", ctx: null, forceCanvas: false };
  const sampleLimit = Math.min(info.samples.length, MAX_TRACE_FRAMES);
  const firstKey = info.samples.findIndex((s) => s.key);
  if (firstKey < 0 || firstKey >= sampleLimit) return null;

  let tracker = new ShotTracker(rw, rh);
  let sawReady = false;
  let decodedIndex = 0;
  let processed = 0;
  let monotonic = true;
  let replayed = false;
  let lastRawT = -Infinity;
  let lastT = -1;
  let warmup = [];
  let stop = false;
  let failed = null;
  let inFlight = 0;
  let wake = null;
  let chain = Promise.resolve();
  let lastPct = -1;

  const notify = () => {
    if (wake) { const fn = wake; wake = null; fn(); }
  };
  const onAbort = () => { stop = true; notify(); };
  signal?.addEventListener("abort", onAbort, { once: true });

  const processFrame = async (frame, idx, rawT) => {
    try {
      if (stop || failed) return;
      await extractGray(frame, info.rotation, rw, rh, state, gray);
      if (stop || failed) return;

      if (!monotonic && !replayed && warmup.length) {
        replayed = true;
        tracker = new ShotTracker(rw, rh);
        sawReady = false;
        lastT = -1;
        for (const w of warmup) {
          const wt = w.idx / info.fps;
          tracker.push(w.gray, wt);
          lastT = wt;
          if (tracker.phase === "ready" || tracker.phase === "tracking" || tracker.phase === "held") sawReady = true;
        }
        warmup = [];
      }
      if (monotonic && idx < 20) warmup.push({ gray: gray.slice(), idx });
      else if (warmup.length) warmup = [];

      let t = monotonic ? rawT : idx / info.fps;
      if (lastT >= 0 && t <= lastT) t = lastT + stride / info.fps;
      lastT = t;
      tracker.push(gray, t);
      processed++;
      const wasReady = sawReady;
      if (tracker.phase === "ready" || tracker.phase === "tracking" || tracker.phase === "held") sawReady = true;
      if (processed === 1 || (sawReady && !wasReady) || tracker.phase === "held") {
        const hNow = sampleHorizon(frame, info.rotation);
        if (hNow) state.horizon = hNow;
      }
      if (tracker.phase === "held") stop = true;
      if (onProgress) {
        const pct = Math.min(99, Math.floor(((idx + 1) / sampleLimit) * 100));
        if (pct !== lastPct) { lastPct = pct; onProgress(pct); }
      }
    } catch (err) {
      failed = err;
      stop = true;
    } finally {
      frame.close();
      inFlight--;
      notify();
    }
  };

  const decoder = new VideoDecoder({
    output(frame) {
      if (stop || failed) { frame.close(); return; }
      const idx = decodedIndex++;
      const rawT = frame.timestamp / 1e6;
      if (monotonic && idx > 0 && rawT <= lastRawT) monotonic = false;
      lastRawT = rawT;
      if (idx % stride !== 0) {
        frame.close();
        notify();
        return;
      }
      inFlight++;
      chain = chain.then(() => processFrame(frame, idx, rawT));
    },
    error(err) {
      failed = err;
      stop = true;
      notify();
    },
  });
  decoder.ondequeue = notify;

  try {
    decoder.configure(config);
    for await (const batch of readSampleBatches(file, info.samples, sampleLimit)) {
      for (let i = Math.max(firstKey, batch.start); i < batch.end; i++) {
        if (stop || failed) break;
        while (decoder.decodeQueueSize + inFlight >= 16 && !stop && !failed) {
          await new Promise((resolve) => {
            const timer = setTimeout(() => { if (wake === done) wake = null; resolve(); }, 100);
            const done = () => { clearTimeout(timer); resolve(); };
            wake = done;
          });
        }
        if (stop || failed) break;
        const s = info.samples[i];
        const data = batch.buf.subarray(s.offset - batch.base, s.offset - batch.base + s.size);
        decoder.decode(new EncodedVideoChunk({
          type: s.key ? "key" : "delta",
          timestamp: s.timestamp,
          duration: s.duration,
          data,
        }));
      }
      if (stop || failed) break;
    }
    if (!stop && !failed && decoder.state === "configured") {
      await decoder.flush().catch((err) => { failed = err; });
    }
    await chain;
  } finally {
    signal?.removeEventListener("abort", onAbort);
    state.gl?.dispose();
    if (decoder.state !== "closed") {
      try { decoder.close(); } catch { /* Ignore close errors */ }
    }
  }

  if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
  if (failed || processed === 0) return null;

  tracker.flush?.();
  if (tracker.phase === "held") sawReady = true;
  const points = tracker.points;
  const tail = (points.length >= 4 || (points.length >= 2 && tracker.model?.shortFlight))
    ? projectTrajectory(points, tracker.model, rw, rh, state.horizon ?? null)
    : [];
  return {
    points,
    tail,
    confirmed: Number.isFinite(tracker.confirmedAt) ? tracker.confirmedAt : null,
    saw_ready: sawReady,
    width: rw,
    height: rh,
    frames_read: processed,
    frames_decoded: decodedIndex,
    fps: Math.round((info.fps / stride) * 1000) / 1000,
    duration: Math.round(info.duration * 10000) / 10000,
    monotonic_pts: monotonic,
    elapsed_s: Math.round(performance.now() - started) / 1000,
    engine: "webcodecs",
    debug: { codec: config.codec, hw: config.hardwareAcceleration, stride, rot: info.rotation, hasCtts: info.hasCtts, ...(state.meta || {}) },
  };
}
