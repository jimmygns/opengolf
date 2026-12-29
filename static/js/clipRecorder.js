// Strictly 5.00 s shot-replay window helpers, MediaRecorder wrapper, and
// bounded JPEG rolling frame buffer for live camera capture.

export const CLIP_PRE = 1.5;
export const CLIP_POST = 3.5;
export const CLIP_DUR = CLIP_PRE + CLIP_POST;
export const CLIP_FPS = 30;
export const TAIL_REVEAL_SEC = 1.05;

const MIME_CANDIDATES = [
  "video/mp4;codecs=avc1.42E01F",
  "video/mp4;codecs=avc1.42001F",
  "video/mp4;codecs=avc1",
  "video/mp4",
  "video/mp4;codecs=avc1.42E01E",
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
];

// Return the strictly 5.00 s window [tHit - 1.5, tHit + 3.5] anchored on impact.
// Start may be negative and end may exceed the source video duration; callers
// pad by holding the first/last frame so every replay is strictly 5.00 s.
export function clipWindow(points) {
  if (!Array.isArray(points) || !points.length) return null;
  const hit = Number(points[0]?.t);
  if (!Number.isFinite(hit)) return null;
  return {
    hit,
    start: hit - CLIP_PRE,
    end: hit + CLIP_POST,
    duration: CLIP_DUR,
  };
}

// Deterministic cubic ease-out progress for the projected dashed continuation.
export function tailFractionAt(points, tail, vidT) {
  if (!Array.isArray(points) || !points.length || !Array.isArray(tail) || !tail.length) return 0;
  const endT = Number(points[points.length - 1]?.t);
  if (!Number.isFinite(endT) || !Number.isFinite(vidT) || vidT < endT - 0.0005) return 0;
  const raw = Math.min(1, Math.max(0, (vidT - endT) / TAIL_REVEAL_SEC));
  return 1 - (1 - raw) ** 3;
}

// Scale source dimensions down to maxDim with even width/height for video codecs.
export function clipDimensions(srcW, srcH, maxDim = 960) {
  const sw = Math.max(2, Number(srcW) || 2);
  const sh = Math.max(2, Number(srcH) || 2);
  const scale = Math.min(1, maxDim / Math.max(sw, sh));
  const even = (n) => Math.max(2, Math.round(n / 2) * 2);
  return { w: even(sw * scale), h: even(sh * scale) };
}

export function baseVideoMime(mimeType) {
  const clean = String(mimeType || "").split(";")[0].trim().toLowerCase();
  if (clean.startsWith("video/")) return clean;
  return "video/webm";
}

export function clipExtension(mimeType) {
  return baseVideoMime(mimeType).includes("mp4") ? "mp4" : "webm";
}

export function clipFilename(mimeType, now = new Date()) {
  const pad = (n) => String(n).padStart(2, "0");
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`;
  return `opentracer-shot-${stamp}.${clipExtension(mimeType)}`;
}

// Return the latest buffered entry at or before vidT, clamping to ends for padding.
export function frameAt(frames, vidT) {
  if (!Array.isArray(frames) || !frames.length) return null;
  if (vidT <= frames[0].t) return frames[0];
  const last = frames[frames.length - 1];
  if (vidT >= last.t) return last;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (frames[mid].t <= vidT) lo = mid;
    else hi = mid - 1;
  }
  return frames[lo];
}

export function pickRecorderMime() {
  if (typeof MediaRecorder === "undefined") return "";
  if (typeof MediaRecorder.isTypeSupported !== "function") return "";
  for (const mime of MIME_CANDIDATES) {
    try {
      if (MediaRecorder.isTypeSupported(mime)) return mime;
    } catch { /* Ignore unsupported probe */ }
  }
  return "";
}

export function canRecordCanvas() {
  return typeof MediaRecorder !== "undefined" &&
    typeof HTMLCanvasElement !== "undefined" &&
    typeof HTMLCanvasElement.prototype.captureStream === "function";
}

export function canShareVideoFile(file) {
  if (!file || typeof navigator === "undefined" || typeof navigator.share !== "function") return false;
  if (typeof navigator.canShare !== "function") return false;
  try {
    return Boolean(navigator.canShare({ files: [file] }));
  } catch {
    return false;
  }
}

export function supportsVideoFileShare() {
  if (typeof File === "undefined") return false;
  try {
    const mime = baseVideoMime(pickRecorderMime() || "video/mp4");
    const probe = new File([new Uint8Array(1)], `shot.${clipExtension(mime)}`, { type: mime });
    return canShareVideoFile(probe);
  } catch {
    return false;
  }
}

export function createCanvasRecorder(canvas, { fps = CLIP_FPS, bitrate = 3500000 } = {}) {
  if (!canvas || !canRecordCanvas()) return null;
  let stream;
  try {
    // Pass a positive FPS (not 0) because Safari/WebKit does not support captureStream(0).
    stream = canvas.captureStream(fps);
  } catch {
    return null;
  }
  const preferredMime = pickRecorderMime();
  const optionSets = [];
  if (preferredMime) {
    optionSets.push({ mimeType: preferredMime, videoBitsPerSecond: bitrate });
    optionSets.push({ mimeType: preferredMime });
    const bare = baseVideoMime(preferredMime);
    if (bare !== preferredMime) optionSets.push({ mimeType: bare });
  }
  optionSets.push({ videoBitsPerSecond: bitrate });
  optionSets.push({});

  let recorder = null;
  for (const opts of optionSets) {
    try {
      recorder = new MediaRecorder(stream, opts);
      break;
    } catch { /* Try next option set */ }
  }
  if (!recorder) {
    stream.getTracks().forEach((track) => track.stop());
    return null;
  }

  const chunks = [];
  let state = "idle"; // idle | recording | stopping | stopped | aborted
  let stopPromise = null;
  let resolveStop = null;
  let stopTimer = null;

  const stopTracks = () => {
    stream.getTracks().forEach((track) => {
      try { track.stop(); } catch { /* Ignore */ }
    });
  };

  const finalize = () => {
    clearTimeout(stopTimer);
    stopTimer = null;
    stopTracks();
    const resolve = resolveStop;
    resolveStop = null;
    if (state === "aborted" || !chunks.length) {
      chunks.length = 0;
      state = "aborted";
      resolve?.(null);
      return;
    }
    const mimeType = baseVideoMime(recorder.mimeType || preferredMime || "video/webm");
    const blob = new Blob(chunks, { type: mimeType });
    chunks.length = 0;
    const name = clipFilename(mimeType);
    const file = typeof File === "function"
      ? new File([blob], name, { type: mimeType, lastModified: Date.now() })
      : null;
    const url = URL.createObjectURL(blob);
    state = "stopped";
    resolve?.({ blob, file, url, name, mimeType });
  };

  recorder.ondataavailable = (event) => {
    if (state !== "aborted" && event.data && event.data.size > 0) chunks.push(event.data);
  };
  recorder.onerror = () => {
    state = "aborted";
    finalize();
  };
  recorder.onstop = finalize;

  return {
    mimeType: baseVideoMime(recorder.mimeType || preferredMime || "video/webm"),
    start() {
      if (state !== "idle") return false;
      try {
        recorder.start();
        state = "recording";
        return true;
      } catch {
        state = "aborted";
        stopTracks();
        return false;
      }
    },
    stop() {
      if (stopPromise) return stopPromise;
      if (state === "aborted" || state === "idle") {
        state = "aborted";
        stopTracks();
        return Promise.resolve(null);
      }
      stopPromise = new Promise((resolve) => {
        resolveStop = resolve;
        state = "stopping";
        stopTimer = setTimeout(finalize, 3000);
        try {
          if (recorder.state !== "inactive") recorder.stop();
          else finalize();
        } catch {
          finalize();
        }
      });
      return stopPromise;
    },
    abort() {
      if (state === "aborted") return;
      state = "aborted";
      chunks.length = 0;
      clearTimeout(stopTimer);
      stopTimer = null;
      try {
        if (recorder.state !== "inactive") recorder.stop();
        else finalize();
      } catch {
        finalize();
      }
    },
  };
}

// Memory-bounded rolling JPEG buffer for live camera replay (~25-35 KB/frame).
// preLead includes confirmation latency headroom (windowSeconds + back-projection
// + worker lag) so the full CLIP_PRE lead before impact stays buffered.
export function createLiveFrameBuffer({
  maxDim = 720,
  quality = 0.82,
  fps = CLIP_FPS,
  preLead = CLIP_PRE + 1.5,
  maxFrames = 220,
} = {}) {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  const minGap = 0.85 / fps;
  let frames = [];
  let busy = false;
  let generation = 0;
  let lastCapturedT = -Infinity;
  let latestT = -Infinity;
  let latestKeepFrom = null;

  const trim = () => {
    const cutoff = latestKeepFrom != null ? latestKeepFrom : latestT - preLead;
    // Keep one anchor frame at or before cutoff so frameAt(win.start) matches smoothly.
    while (frames.length > 2 && frames[1].t <= cutoff) frames.shift();
    while (frames.length > maxFrames) frames.shift();
  };

  return {
    push(video, t, keepFrom = null, keepUntil = null) {
      if (!Number.isFinite(t)) return;
      // Once the post-impact target window is complete, stop pushing/trimming so
      // long flights (up to maxDuration = 6 s) never evict the pre-impact lead.
      if (keepUntil != null && Number.isFinite(keepUntil) && t > keepUntil) return;
      latestT = t;
      latestKeepFrom = keepFrom != null && Number.isFinite(keepFrom) ? keepFrom : null;
      if (busy || !ctx || !video || !video.videoWidth || !video.videoHeight || video.readyState < 2) return;
      if (t - lastCapturedT < minGap) return;
      const { w, h } = clipDimensions(video.videoWidth, video.videoHeight, maxDim);
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
        frames = [];
        generation++;
      }
      ctx.drawImage(video, 0, 0, w, h);
      busy = true;
      lastCapturedT = t;
      const gen = generation;
      canvas.toBlob((blob) => {
        busy = false;
        if (!blob || gen !== generation) return;
        if (frames.length && t <= frames[frames.length - 1].t) return;
        frames.push({ t, blob });
        trim();
      }, "image/jpeg", quality);
    },
    snapshot() {
      return frames.slice();
    },
    clear() {
      generation++;
      frames = [];
      lastCapturedT = -Infinity;
      latestT = -Infinity;
      latestKeepFrom = null;
    },
  };
}
