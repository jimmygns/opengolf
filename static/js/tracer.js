import {
  CLIP_DUR,
  CLIP_FPS,
  CLIP_POST,
  CLIP_PRE,
  canRecordCanvas,
  canShareVideoFile,
  clipDimensions,
  clipWindow,
  createCanvasRecorder,
  createLiveFrameBuffer,
  frameAt,
  supportsVideoFileShare,
  tailFractionAt,
} from "./clipRecorder.js";
import { createGlLumaGrabber } from "./lumaGrabber.js";
import { ShotTracker, estimateHorizonY, projectTrajectory } from "./shotTracker.js";
import { traceWithWebCodecs } from "./webcodecsTracer.js";

const APP_BASE = new URL("../", import.meta.url);
const LIVE_MIN_INTERVAL = 0.026; // Cap live camera tracking to ~30 fps with jitter headroom.
let sharedWorker = undefined;
let workerFileId = 1;
let nextLiveSeq = 1;
const pendingFiles = new Map();
let liveMessageHandler = null;

function getWorker() {
  if (sharedWorker !== undefined) return sharedWorker;
  if (typeof Worker !== "function") return (sharedWorker = null);
  try {
    const w = new Worker(new URL("./traceWorker.js", import.meta.url), { type: "module" });
    w.onmessage = ({ data }) => {
      if (!data) return;
      if (data.type === "liveState") {
        liveMessageHandler?.(data);
        return;
      }
      const entry = pendingFiles.get(data.id);
      if (!entry) return;
      if (data.type === "progress") {
        entry.onProgress?.(data.pct);
      } else if (data.type === "aborted") {
        pendingFiles.delete(data.id);
        entry.reject(new DOMException("Aborted", "AbortError"));
      } else if (data.type === "done") {
        pendingFiles.delete(data.id);
        entry.resolve({ handled: true, result: data.result ?? null });
      }
    };
    w.onerror = () => {
      for (const entry of pendingFiles.values()) entry.resolve({ handled: false, result: null });
      pendingFiles.clear();
      liveMessageHandler = null;
      if (session?.live) {
        session.workerLive = false;
        session.workerBusy = false;
        session.tracker = null;
        if (!session.liveBuf && session.gray) session.liveBuf = new ArrayBuffer(session.gray.length);
      }
      try { w.terminate(); } catch { /* Ignore */ }
      sharedWorker = null;
    };
    return (sharedWorker = w);
  } catch {
    return (sharedWorker = null);
  }
}

function traceFileOffThread(file, { signal, onProgress }) {
  const w = getWorker();
  if (!w) return Promise.resolve({ handled: false, result: null });
  return new Promise((resolve, reject) => {
    const id = workerFileId++;
    const onAbort = () => {
      pendingFiles.delete(id);
      w.postMessage({ type: "abortFile", id });
      reject(new DOMException("Aborted", "AbortError"));
    };
    if (signal?.aborted) return onAbort();
    signal?.addEventListener("abort", onAbort, { once: true });
    pendingFiles.set(id, {
      onProgress,
      resolve: (res) => { signal?.removeEventListener("abort", onAbort); resolve(res); },
      reject: (err) => { signal?.removeEventListener("abort", onAbort); reject(err); },
    });
    w.postMessage({ type: "traceFile", id, file });
  });
}

async function ensureFiniteDuration(video) {
  const valid = () => Number.isFinite(video.duration) && video.duration > 0;
  if (valid()) return;
  const seek = (time, ready) => new Promise((resolve, reject) => {
    const events = ["seeked", "durationchange", "timeupdate", "error", "emptied"];
    function finish(event) {
      const failed = !event || event.type === "error" || event.type === "emptied";
      if (!failed && !ready()) return;
      clearTimeout(timer);
      for (const name of events) video.removeEventListener(name, finish);
      if (!failed) resolve();
      else reject(new Error(document.documentElement.lang.startsWith("zh")
        ? "无法读取视频时长，请尝试 MP4 格式。" : "Couldn’t read the clip duration. Try an MP4 recording."));
    }
    const timer = setTimeout(finish, 6000);
    for (const name of events) video.addEventListener(name, finish);
    try { video.currentTime = time; } catch { finish(); }
  });
  await seek(1e9, valid);
  if (video.seeking || video.currentTime !== 0) await seek(0, () => !video.seeking && video.currentTime < 0.05);
}

const $ = (id) => document.getElementById(id);
const trace = $("trace"), ink = trace.getContext("2d");
const replay = $("replay"), replayInk = replay.getContext("2d");
const timeline = $("timeline");
const labels = {
  title: ["OpenTracer · Golf Shot Tracer", "OpenTracer · 高尔夫击球轨迹"],
  language: ["中文", "EN"],
  shot: ["Shot", "击球"], tracer: ["Tracer", "轨迹"],
  intro: ["Choose a swing video or open your camera. Hold steady—the shot line draws automatically after impact.", "选择挥杆视频或打开实时相机。保持画面稳定，击球后会自动画出球路。"],
  choose: ["Choose video", "选择视频"], camera: ["Live camera", "实时相机"],
  drop: ["or drag a video here", "或拖入视频"], dropNow: ["Drop video to trace", "松开即可开始追踪"],
  private: ["Runs on your device · works offline", "在本机逐帧处理 · 支持离线使用"], install: ["Install app", "安装应用"],
  close: ["Close", "关闭"], stop: ["Stop", "停止"], next: ["Next shot", "下一球"],
  play: ["Play", "播放"], pause: ["Pause", "暂停"], replay: ["Replay", "重播"],
  timeline: ["Video position", "视频进度"], speed: ["Playback speed", "播放速度"],
  opening: ["Loading video…", "正在加载视频…"],
  analyzing: ["Analyzing frames…", "正在逐帧分析…"],
  analyzingServer: ["Analyzing on server…", "正在服务器逐帧分析…"],
  allow: ["Allow camera access…", "请允许使用相机…"],
  search: ["Watching for shot…", "正在等待击球…"],
  searchLive: ["Hold camera steady…", "请保持手机稳定…"],
  ready: ["Ready · Watching for hit", "已就绪 · 等待击球"],
  readyLive: ["Steady · Ready to swing", "画面已稳 · 可以击球"],
  paused: ["Paused · Press play to scan", "已暂停 · 点击播放继续追踪"],
  tracking: ["Tracking shot…", "正在追踪球路…"],
  held: ["Shot traced", "追踪完成"],
  beforeImpact: ["Before impact", "击球前"],
  retrying: ["Retrying slowly…", "正在慢速重试…"],
  gaps: ["Gap", "遮挡"], projected: ["Estimated", "预测"],
  missedNoBall: ["Camera moved · Hold steady", "画面晃动 · 请保持稳定"],
  missedDropped: ["Failed · Skipped frames", "追踪失败 · 画面掉帧"],
  missedNoLaunch: ["Couldn’t trace the shot", "未能追踪到球路"],
  tap: ["Press Play to start scanning this video.", "点击播放开始自动追踪。"],
  tipNoBall: ["Keep the camera still (ideally on a tripod or stand) with the ball and launch area in view.", "请保持相机静止（建议使用三脚架或支架），让球和起飞区域处于画面中。"],
  tipDropped: ["Your browser skipped frames around impact. Click Replay or lower the speed to 0.25×.", "浏览器在击球瞬间跳过了画面，请点击重播或将速度调至 0.25×。"],
  tipNoLaunch: ["The ball’s flight wasn’t clear enough to trace (common in deep shadow, indoor simulators/nets, practice swings, or camera shake).", "起飞后的球路不够清晰（常见于强阴影、室内模拟器/球网、空挥或镜头晃动）。"],
  secure: ["Open this page over HTTPS to use the camera, or choose a video.", "请通过 HTTPS 打开此页面以使用相机，或直接选择视频。"],
  denied: ["Camera access is blocked. Allow it in your browser’s site settings and try again.", "相机权限被拒绝。请在浏览器的网站设置中允许访问相机后重试。"],
  unavailable: ["Camera unavailable. Close other camera apps or choose a video.", "相机不可用。请关闭其他相机应用，或选择视频。"],
  lost: ["Camera disconnected. Please reopen it.", "相机已断开，请重新打开。"],
  invalid: ["Can’t read this video. Try an H.264 MP4 clip under 30 seconds.", "无法读取此视频，请尝试 30 秒以内的 H.264 MP4 视频。"],
  tooLarge: ["Video is too large (max 180 MB). Trim it to a single swing.", "视频过大（上限 180 MB），请裁剪为单次挥杆。"],
  failed: ["Couldn’t read the video frames. Try another clip or reopen the camera.", "无法读取画面，请更换视频或重新打开相机。"],
  home: ["OpenTracer — Home", "OpenTracer — 返回首页"],
  bufferingClip: ["Capturing 5s clip…", "正在录制 5 秒回放…"],
  recordingClip: ["Saving 5s clip…", "正在生成 5 秒回放…"],
  clipReady: ["5s replay", "5 秒回放"],
  clipPausedSave: ["Play from start to save", "从头播放即可保存"],
  recordUnsupported: ["Video export isn’t supported here", "当前浏览器不支持导出视频"],
  download: ["Download", "下载"],
  shareApp: ["Share app", "分享应用"],
  shareAppTitle: ["Share OpenTracer", "分享 OpenTracer"],
  copyLink: ["Copy link", "复制链接"],
  linkCopied: ["Link copied", "链接已复制"],
  copyManually: ["Select the link above and copy it manually.", "请选择上方的链接并手动复制。"],
  share: ["Share", "分享"],
  shareTitle: ["OpenTracer Shot", "OpenTracer 击球轨迹"],
  shareFailed: ["Couldn’t open the share sheet. Use Download instead.", "无法打开分享菜单，请改用下载。"],
};
let session = null, errorKey = null, zh = navigator.language.startsWith("zh");
const languageKey = "opengolf_tracer_lang";
try { zh = (localStorage.getItem(languageKey) ?? navigator.language).startsWith("zh"); } catch { /* Private browsing */ }
const text = (key) => labels[key][zh ? 1 : 0];

function translate() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  document.title = text("title");
  for (const el of document.querySelectorAll("[data-text]")) el.textContent = text(el.dataset.text);
  $("home").setAttribute("aria-label", text("home"));
  $("shareApp").setAttribute("aria-label", text("shareApp"));
  $("shareApp").title = text("shareApp");
  timeline.setAttribute("aria-label", text("timeline"));
  $("speed").title = text("speed");
  if (errorKey) $("error").textContent = text(errorKey);
  if (session) updateStatus(session);
}

function atEnd(video) {
  return video.ended || video.currentTime >= video.duration;
}

function updateClipUI(s) {
  const bar = $("clipBar");
  const note = $("clipNote");
  const dl = $("download");
  const sh = $("share");
  const buffering = Boolean(s?.live && s.liveClipTarget != null && !s.clip);
  const clip = s?.clip;
  const visible = Boolean(s?.ready && (buffering || clip));
  bar.hidden = !visible;
  if (!visible) {
    bar.dataset.state = "";
    return;
  }
  if (buffering) {
    bar.dataset.state = "buffering";
    note.dataset.state = "busy";
    note.textContent = text("bufferingClip");
    dl.hidden = false;
    dl.disabled = true;
    sh.hidden = !canRecordCanvas() || !supportsVideoFileShare();
    sh.disabled = true;
    return;
  }
  const state = clip.state;
  bar.dataset.state = state;
  note.dataset.state = state === "recording" ? "busy" : state;
  if (state === "recording") note.textContent = text("recordingClip");
  else if (state === "ready") note.textContent = text("clipReady");
  else if (state === "idle") note.textContent = text("clipPausedSave");
  else note.textContent = text("recordUnsupported");
  dl.hidden = state === "unsupported";
  dl.disabled = state === "recording" || state === "unsupported";
  const shareCapable = state === "ready"
    ? Boolean(clip.canShare)
    : (state !== "unsupported" && supportsVideoFileShare());
  sh.hidden = !shareCapable;
  sh.disabled = state !== "ready";
}

function updateStatus(s) {
  const { video, live, tracker, clip } = s;
  const missed = !live && !clip && s.ready && !tracker?.points.length && !s.retrying && (s.traceDone || atEnd(video));
  const pausedEarly = !live && !clip && s.ready && video.paused && !atEnd(video) && !s.frozen && !tracker?.points.length && !s.retrying;
  let phase = tracker?.phase ?? "search";
  let labelKey = phase;
  let customLabel = null;
  if (s.analyzing) {
    phase = "retrying";
    if (s.analyzingMode === "server") {
      labelKey = "analyzingServer";
    } else if (s.progress > 0) {
      customLabel = zh ? `正在逐帧分析 · ${s.progress}%` : `Analyzing frames · ${s.progress}%`;
    } else {
      labelKey = "analyzing";
    }
  } else if (!s.ready) {
    phase = "search";
    labelKey = live ? "allow" : "opening";
  } else if (s.retrying && !tracker?.points.length && phase === "search") {
    phase = "retrying";
    labelKey = "retrying";
  } else if (missed) {
    phase = "missed";
    labelKey = !s.sawReady ? "missedNoBall" : (s.dropped > 0 || s.maxGap > 0.055) ? "missedDropped" : "missedNoLaunch";
  } else if (pausedEarly) {
    phase = "paused";
    labelKey = "paused";
  } else if (clip || s.frozen) {
    const shown = Math.max(0, s.shown || 0);
    const total = tracker?.points?.length || 0;
    phase = !shown ? "paused" : shown < total ? "tracking" : "held";
    labelKey = !shown ? "beforeImpact" : phase;
  } else if (phase === "search" && live) {
    labelKey = "searchLive";
  } else if (phase === "ready" && live) {
    labelKey = "readyLive";
  }
  const statusEl = $("status");
  statusEl.dataset.phase = phase;
  statusEl.textContent = customLabel ?? text(labelKey);
  $("closeLabel").textContent = text(live ? "stop" : "close");
  const hintEl = $("hint");
  const showError = missed || Boolean(s.shareError);
  hintEl.hidden = !showError && !s.blocked;
  hintEl.dataset.tone = showError ? "error" : "";
  if (s.shareError) {
    hintEl.textContent = text("shareFailed");
  } else if (missed) {
    const reason = labelKey === "missedNoBall" ? "tipNoBall" : labelKey === "missedDropped" ? "tipDropped" : "tipNoLaunch";
    hintEl.textContent = text(reason);
  } else {
    hintEl.textContent = s.blocked ? text("tap") : "";
  }
  const showTransport = Boolean(s.ready && (!live || clip));
  $("fileControls").hidden = !showTransport;
  $("liveControls").hidden = !s.ready || !live;
  if (showTransport) {
    const action = clip
      ? (clip.playing ? "pause" : "play")
      : (atEnd(video) ? "replay" : video.paused ? "play" : "pause");
    for (const icon of ["play", "pause", "replay"]) $(`${icon}Icon`).toggleAttribute("hidden", icon !== action);
    $("play").title = text(action);
    $("play").setAttribute("aria-label", text(action));
    $("speed").disabled = Boolean(clip && clip.state === "recording");
  }
  updateClipUI(s);
}

function clock(time) {
  const ticks = Math.round(time * 100);
  return `${Math.floor(ticks / 6000)}:${((ticks % 6000) / 100).toFixed(2).padStart(5, "0")}`;
}

function cancelTail(s) {
  if (s.tailFrame != null) {
    cancelAnimationFrame(s.tailFrame);
    s.tailFrame = null;
  }
}

let horizonCtx = null;
function sampleVideoHorizon(video) {
  if (!video || video.readyState < 2 || !video.videoWidth || !video.videoHeight) return null;
  try {
    if (!horizonCtx) {
      const canvas = document.createElement("canvas");
      canvas.width = 64;
      canvas.height = 128;
      horizonCtx = canvas.getContext("2d", { willReadFrequently: true });
    }
    if (!horizonCtx) return null;
    horizonCtx.drawImage(video, 0, 0, 64, 128);
    return estimateHorizonY(horizonCtx.getImageData(0, 0, 64, 128).data, 64, 128);
  } catch {
    return null;
  }
}

function ensureTail(s) {
  const pts = s.tracker?.points;
  const canProject = pts && (pts.length >= 4 || (pts.length >= 2 && s.tracker.model?.shortFlight));
  if (s.tail || !canProject) return;
  const { width, height } = s.ctx.canvas;
  const hor = sampleVideoHorizon(s.video) || s.horizon || null;
  if (hor) s.horizon = hor;
  s.tail = projectTrajectory(pts, s.tracker.model, width, height, hor);
}

function revealTail(s) {
  ensureTail(s);
  if (!s.tail?.length || s.tailFrame != null || s.tailFrac >= 1) return;
  const start = performance.now() - (s.tailFrac || 0) * 1050;
  const tick = (now) => {
    s.tailFrame = null;
    if (session !== s || !s.tail?.length) return;
    const raw = Math.min(1, (now - start) / 1050);
    s.tailFrac = 1 - (1 - raw) ** 3;
    paint(s, s.lastPaintTime ?? s.tracker.points.at(-1).t, true);
    if (raw < 1) s.tailFrame = requestAnimationFrame(tick);
  };
  s.tailFrame = requestAnimationFrame(tick);
}

// Gently smooth 1-2 px centroid quantization inside a contiguous observed run
// without shifting any point more than 2.5 px or blurring the origin.
function smoothRun(run, w, h) {
  const pts = run.map((p) => ({ x: p.x * w, y: p.y * h }));
  if (pts.length < 3) return pts;
  const maxShift = 2.5 * (Math.min(w, h) / 432);
  let cur = pts;
  for (let pass = 0; pass < 2; pass++) {
    const next = cur.map((p) => ({ x: p.x, y: p.y }));
    for (let i = 1; i < cur.length - 1; i++) {
      const side = i < 3 ? 0.10 : 0.24;
      const sx = cur[i - 1].x * side + cur[i].x * (1 - 2 * side) + cur[i + 1].x * side;
      const sy = cur[i - 1].y * side + cur[i].y * (1 - 2 * side) + cur[i + 1].y * side;
      const dx = sx - pts[i].x, dy = sy - pts[i].y;
      const d = Math.hypot(dx, dy);
      if (d > maxShift) {
        next[i].x = pts[i].x + (dx / d) * maxShift;
        next[i].y = pts[i].y + (dy / d) * maxShift;
      } else {
        next[i].x = sx;
        next[i].y = sy;
      }
    }
    cur = next;
  }
  return cur;
}

function splineSubpath(pts, i0, i1, extraEnd = null) {
  const path = new Path2D();
  path.moveTo(pts[i0].x, pts[i0].y);
  for (let i = i0 + 1; i < i1; i++) {
    const mx = 0.5 * (pts[i].x + pts[i + 1].x);
    const my = 0.5 * (pts[i].y + pts[i + 1].y);
    path.quadraticCurveTo(pts[i].x, pts[i].y, mx, my);
  }
  if (i1 > i0) {
    if (i1 > i0 + 1) path.lineTo(pts[i1].x, pts[i1].y);
    else path.lineTo(pts[i1].x, pts[i1].y);
  }
  if (extraEnd) path.lineTo(extraEnd.x, extraEnd.y);
  return path;
}

function drawProjected(targetCtx, tail, frac, w, h, anchor = null, glow = true) {
  const total = tail.length - 1;
  const limit = total * frac;
  const whole = Math.min(total, Math.floor(limit));
  if (limit <= 0.01) return null;
  const k = Math.max(w, h) / 1536;
  const ox = anchor ? anchor.x - tail[0].x * w : 0;
  const oy = anchor ? anchor.y - tail[0].y * h : 0;
  const pts = tail.map((p) => ({ x: p.x * w + ox, y: p.y * h + oy }));
  targetCtx.save();
  targetCtx.lineCap = targetCtx.lineJoin = "round";
  targetCtx.setLineDash([13 * k, 10 * k]);
  const bands = 8;
  for (let b = 0; b < bands; b++) {
    const i0 = Math.floor((b * whole) / bands);
    const i1 = b === bands - 1 ? whole : Math.floor(((b + 1) * whole) / bands);
    if (i1 <= i0 && (b !== bands - 1 || limit <= whole)) continue;
    let extra = null;
    if (b === bands - 1 && whole < total) {
      const f = limit - whole;
      const a = pts[whole], c = pts[whole + 1];
      extra = { x: a.x + (c.x - a.x) * f, y: a.y + (c.y - a.y) * f };
    }
    const path = splineSubpath(pts, i0, i1, extra);
    const u = (b + 0.5) / bands;
    targetCtx.globalAlpha = 0.80 - 0.44 * u;
    targetCtx.lineWidth = (7.5 - 3.8 * u) * k;
    targetCtx.strokeStyle = "#4a1400";
    targetCtx.shadowBlur = 0;
    targetCtx.stroke(path);
    targetCtx.lineWidth = (4.6 - 2.2 * u) * k;
    targetCtx.strokeStyle = "#ffb060";
    targetCtx.shadowColor = "#ff6a14";
    targetCtx.shadowBlur = glow ? 9 * k * (1 - 0.5 * u) : 0;
    targetCtx.stroke(path);
  }
  const tip = whole < total ? {
    x: pts[whole].x + (pts[whole + 1].x - pts[whole].x) * (limit - whole),
    y: pts[whole].y + (pts[whole + 1].y - pts[whole].y) * (limit - whole),
  } : pts[total];
  targetCtx.setLineDash([]);
  targetCtx.shadowBlur = 0;
  targetCtx.globalAlpha = frac >= 0.99 ? 0.85 : 0.65;
  targetCtx.beginPath();
  targetCtx.arc(tip.x, tip.y, (frac >= 0.99 ? 6.5 : 4.2) * k, 0, 2 * Math.PI);
  targetCtx.strokeStyle = "#ffd9a0";
  targetCtx.lineWidth = 2.4 * k;
  targetCtx.stroke();
  targetCtx.restore();
  return tip;
}

// Draw smoothed, tapered solid observed segments, dashed gaps, and (once held)
// a fading dashed projected continuation down toward the landing horizon.
function drawTraceOverlay(targetCtx, points, tail, time, tailFrac, w, h, glow = true) {
  if (!points?.length) return { count: 0, broken: false, showTail: false };
  let count = points.length;
  while (count && points[count - 1].t > time + 0.0005) count--;
  if (!count) return { count: 0, broken: false, showTail: false };
  const showTail = Boolean(tail?.length && count === points.length && (tailFrac || 0) > 0);
  const k = Math.max(w, h) / 1536;

  // Split visible observations into contiguous runs and dashed gap bridges.
  const runs = [];
  const gapPairs = [];
  let curRun = [points[0]];
  let curStart = 0;
  for (let i = 1; i < count; i++) {
    if (points[i].gap) {
      runs.push({ pts: smoothRun(curRun, w, h), start: curStart });
      gapPairs.push([runs.length - 1, runs.length]);
      curRun = [points[i]];
      curStart = i;
    } else {
      curRun.push(points[i]);
    }
  }
  runs.push({ pts: smoothRun(curRun, w, h), start: curStart });
  const broken = gapPairs.length > 0;
  const endPt = runs.at(-1).pts.at(-1);
  if (showTail) drawProjected(targetCtx, tail, tailFrac, w, h, endPt, glow);

  targetCtx.save();
  targetCtx.lineCap = targetCtx.lineJoin = "round";
  if (broken) {
    const gaps = new Path2D();
    for (const [a, b] of gapPairs) {
      const p0 = runs[a].pts.at(-1), p1 = runs[b].pts[0];
      gaps.moveTo(p0.x, p0.y);
      gaps.lineTo(p1.x, p1.y);
    }
    targetCtx.setLineDash([9 * k, 13 * k]);
    targetCtx.lineWidth = 6.5 * k;
    targetCtx.strokeStyle = "#501600aa";
    targetCtx.shadowBlur = 0;
    targetCtx.stroke(gaps);
    targetCtx.lineWidth = 3.8 * k;
    targetCtx.strokeStyle = "#ff9a38";
    targetCtx.shadowColor = "#ff5c00";
    targetCtx.shadowBlur = glow ? 8 * k : 0;
    targetCtx.stroke(gaps);
    targetCtx.setLineDash([]);
  }

  const denom = Math.max(1, count - 1);
  const layers = [
    { w0: 14, w1: 7.5, color: "#4a1400a8", blur0: 0, blur1: 0 },
    { w0: 9.5, w1: 4.8, color: "#ff6210", blur0: 16, blur1: 9 },
    { w0: 3.4, w1: 1.6, color: "#ffcf78", blur0: 0, blur1: 0 },
  ];
  for (const layer of layers) {
    targetCtx.strokeStyle = layer.color;
    targetCtx.shadowColor = "#ff5c00";
    for (const run of runs) {
      const pts = run.pts;
      if (pts.length < 2) continue;
      const segs = pts.length - 1;
      const bands = Math.min(8, segs);
      for (let b = 0; b < bands; b++) {
        const i0 = Math.floor((b * segs) / bands);
        const i1 = b === bands - 1 ? segs : Math.floor(((b + 1) * segs) / bands);
        if (i1 <= i0) continue;
        const u = Math.min(1, (run.start + 0.5 * (i0 + i1)) / denom);
        targetCtx.lineWidth = (layer.w0 + (layer.w1 - layer.w0) * u) * k;
        targetCtx.shadowBlur = glow ? (layer.blur0 + (layer.blur1 - layer.blur0) * u) * k : 0;
        targetCtx.stroke(splineSubpath(pts, i0, i1));
      }
    }
  }
  if (!showTail) {
    targetCtx.shadowColor = "#ff6a14";
    targetCtx.shadowBlur = glow ? 12 * k : 0;
    targetCtx.beginPath();
    targetCtx.arc(endPt.x, endPt.y, 5.5 * k, 0, 2 * Math.PI);
    targetCtx.fillStyle = "#fff7c8";
    targetCtx.fill();
    targetCtx.shadowBlur = 0;
    targetCtx.lineWidth = 2 * k;
    targetCtx.strokeStyle = "#ff6000";
    targetCtx.stroke();
  }
  targetCtx.restore();
  return { count, broken, showTail };
}

function paint(s, time, force = false) {
  const points = s.tracker?.points;
  if (!points?.length) return;
  s.lastPaintTime = time;
  let count = points.length;
  while (count && points[count - 1].t > time + 0.0005) count--;
  const showTail = !!(s.tail?.length && count === points.length && (s.tailFrac || 0) > 0);
  const tailKey = showTail ? Math.round(s.tailFrac * 1000) : 0;
  if (!force && s.shown === count && s.shownTail === tailKey) return;
  s.shown = count;
  s.shownTail = tailKey;
  const w = trace.width, h = trace.height;
  ink.clearRect(0, 0, w, h);
  const info = drawTraceOverlay(ink, points, s.tail, time, s.tailFrac, w, h, !s.live);
  $("gaps").hidden = !info.broken;
  $("projected").hidden = !info.showTail;
}

function sync(s, time) {
  if (!s.live) {
    timeline.value = time;
    $("elapsed").textContent = clock(time);
  }
  const points = s.tracker?.points;
  if (points?.length && s.tail?.length) {
    const endT = points.at(-1).t;
    if (time < endT - 0.005) {
      cancelTail(s);
      s.tailFrac = 0;
    } else if (!s.live && s.video.paused && s.tailFrame == null) {
      const span = Math.max(0.25, Math.min(1.2, s.video.duration - endT));
      s.tailFrac = atEnd(s.video) ? 1 : Math.min(1, Math.max(0.2, (time - endT) / span));
    } else if (s.tailFrac < 1) {
      revealTail(s);
    }
  }
  paint(s, time);
}

function seekVideo(video, targetTime, signal) {
  const clamped = Number.isFinite(video.duration) && video.duration > 0
    ? Math.min(video.duration, Math.max(0, targetTime))
    : 0;
  if (!video.seeking && video.readyState >= 2 && Math.abs(video.currentTime - clamped) < 0.015) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    const events = ["seeked", "loadeddata", "canplay", "error", "emptied"];
    let done = false;
    const finish = (event) => {
      if (done) return;
      if (event && (event.type === "seeked" || event.type === "loadeddata" || event.type === "canplay")) {
        if (video.seeking || video.readyState < 2) return;
      }
      done = true;
      clearTimeout(timer);
      for (const name of events) video.removeEventListener(name, finish);
      signal?.removeEventListener("abort", finish);
      resolve();
    };
    if (signal?.aborted) return finish();
    const timer = setTimeout(() => finish(), 2000);
    for (const name of events) video.addEventListener(name, finish);
    signal?.addEventListener("abort", () => finish(), { once: true });
    try { video.currentTime = clamped; } catch { finish(); }
  });
}

function triggerClipDownload(clip) {
  if (!clip?.url) return;
  const link = document.createElement("a");
  link.href = clip.url;
  link.download = clip.name || "opentracer-shot.mp4";
  document.body.append(link);
  link.click();
  link.remove();
}

function abortClipRecording(s, nextState = "idle") {
  const clip = s?.clip;
  if (!clip || clip.finalizing) return;
  clearTimeout(clip.stopTimer);
  clip.stopTimer = null;
  if (clip.recorder) {
    const rec = clip.recorder;
    clip.recorder = null;
    rec.abort();
  }
  if (clip.state === "recording") {
    clip.state = nextState;
    clip.autoDownload = false;
    updateStatus(s);
  }
}

function disposeClip(s) {
  if (!s) return;
  s.liveClipTarget = null;
  s.shareError = false;
  s.liveRing?.clear();
  const clip = s.clip;
  s.clip = null;
  if (clip) {
    clip.disposed = true;
    clip.abort?.abort();
    if (clip.raf != null) cancelAnimationFrame(clip.raf);
    clearTimeout(clip.stopTimer);
    clip.recorder?.abort();
    if (clip.url) URL.revokeObjectURL(clip.url);
    clip.decodedBitmap?.close?.();
    clip.frames = null;
  }
  if (s.video) s.video.style.visibility = "";
  replay.hidden = true;
  trace.hidden = false;
  replayInk.clearRect(0, 0, replay.width, replay.height);
  $("clipBar").hidden = true;
  $("speed").disabled = false;
}

async function finishClipRecording(s, clip) {
  if (clip.disposed || !clip.recorder || clip.finalizing || clip.state !== "recording") return;
  const rec = clip.recorder;
  clip.recorder = null;
  clip.finalizing = true;
  clearTimeout(clip.stopTimer);
  clip.stopTimer = null;
  const shouldDownload = clip.autoDownload;
  clip.autoDownload = false;
  const res = await rec.stop();
  clip.finalizing = false;
  if (!res) {
    if (!clip.disposed && session === s && s.clip === clip && clip.state === "recording") {
      clip.state = "idle";
      updateStatus(s);
    }
    return;
  }
  if (clip.disposed || session !== s || s.clip !== clip) {
    URL.revokeObjectURL(res.url);
    return;
  }
  if (clip.url) URL.revokeObjectURL(clip.url);
  clip.blob = res.blob;
  clip.file = res.file;
  clip.url = res.url;
  clip.name = res.name;
  clip.mimeType = res.mimeType;
  clip.canShare = canShareVideoFile(res.file);
  clip.state = "ready";
  updateStatus(s);
  if (shouldDownload) triggerClipDownload(clip);
}

function startClipRecording(s, clip, targetCanvas) {
  if (!canRecordCanvas()) {
    clip.state = "unsupported";
    return false;
  }
  const bitrate = clip.mode === "live" ? 2600000 : 3500000;
  const rec = createCanvasRecorder(targetCanvas, { fps: CLIP_FPS, bitrate });
  if (!rec || !rec.start()) {
    clip.state = "unsupported";
    return false;
  }
  clip.recorder = rec;
  clip.state = "recording";
  clip.recStartMs = performance.now();
  clip.lastRecOutT = 0;
  clip.stopTimer = setTimeout(() => {
    if (clip.disposed || session !== s || s.clip !== clip || !clip.recorder) return;
    clip.outT = CLIP_DUR;
    renderClipAt(s, clip, CLIP_DUR, { forceBg: true });
    finishClipRecording(s, clip);
  }, Math.round((CLIP_DUR - 0.02) * 1000));
  return true;
}

function renderClipAt(s, clip, outT, { forceBg = false } = {}) {
  const clampedOut = Math.min(CLIP_DUR, Math.max(0, outT));
  const vidT = clip.win.start + clampedOut;
  const points = s.tracker?.points || [];

  if (clip.mode === "live") {
    timeline.value = clampedOut;
    $("elapsed").textContent = clock(clampedOut);
    const entry = frameAt(clip.frames, vidT);
    if (entry && entry !== clip.decodedEntry && entry !== clip.decodingEntry && typeof createImageBitmap === "function") {
      clip.decodingEntry = entry;
      createImageBitmap(entry.blob).then((bmp) => {
        if (clip.disposed || session !== s || s.clip !== clip) { bmp.close?.(); return; }
        if (clip.decodingEntry === entry) clip.decodingEntry = null;
        clip.decodedBitmap?.close?.();
        clip.decodedBitmap = bmp;
        clip.decodedEntry = entry;
        if (!clip.playing) renderClipAt(s, clip, clip.outT, { forceBg: true });
      }).catch(() => {
        if (clip.decodingEntry === entry) clip.decodingEntry = null;
      });
    }
    const tailFrac = tailFractionAt(points, s.tail, vidT);
    let count = points.length;
    while (count && points[count - 1].t > vidT + 0.0005) count--;
    const tailKey = (s.tail?.length && count === points.length && tailFrac > 0) ? Math.round(tailFrac * 1000) : 0;
    const recDue = Boolean(clip.recorder) && (clampedOut >= CLIP_DUR || (clampedOut - (clip.lastRecOutT ?? -1)) >= (1 / CLIP_FPS) - 0.002);
    const changed = forceBg || clip.decodedEntry !== clip.lastDrawnEntry || count !== clip.lastDrawnCount || tailKey !== clip.lastDrawnTailKey;
    if (changed || recDue) {
      if (clip.decodedBitmap) {
        replayInk.drawImage(clip.decodedBitmap, 0, 0, clip.w, clip.h);
      } else if (clip.hasBg) {
        replayInk.drawImage(clip.bgCanvas, 0, 0);
      } else {
        replayInk.fillStyle = "#050d09";
        replayInk.fillRect(0, 0, clip.w, clip.h);
      }
      const info = drawTraceOverlay(replayInk, points, s.tail, vidT, tailFrac, clip.w, clip.h, true);
      $("gaps").hidden = !info.broken;
      $("projected").hidden = !info.showTail;
      clip.lastDrawnEntry = clip.decodedEntry;
      clip.lastDrawnCount = count;
      clip.lastDrawnTailKey = tailKey;
      if (clip.recorder) clip.lastRecOutT = clampedOut;
    }
    const prevShown = s.shown;
    s.shown = count;
    if (prevShown !== s.shown) updateStatus(s);
    return;
  }

  const v = s.video;
  const dur = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : 0;
  const safeEnd = Math.max(0, dur - 0.015);
  if (clip.playing) {
    if (vidT < 0 || vidT >= safeEnd) {
      if (!v.paused) v.pause();
      clip.vPlayRequested = false;
    } else {
      const targetRate = clip.state === "recording" ? 1 : clip.rate;
      if (v.playbackRate !== targetRate) v.playbackRate = targetRate;
      if (v.paused && !clip.vPlayRequested && !s.blocked) {
        clip.vPlayRequested = true;
        v.play().catch((err) => {
          clip.vPlayRequested = false;
          if (session === s && s.clip === clip && err?.name === "NotAllowedError") s.blocked = true;
        });
      }
      if (!v.seeking && Math.abs(v.currentTime - vidT) > (s.blocked ? 0.04 : 0.14)) {
        try { v.currentTime = Math.min(safeEnd, Math.max(0, vidT)); } catch { /* Ignore */ }
      }
    }
  }

  let overlayT;
  if (vidT < 0) overlayT = vidT;
  else if (vidT >= safeEnd || v.ended || v.currentTime >= safeEnd) overlayT = Math.max(dur, vidT);
  else if (!v.seeking && v.readyState >= 2) overlayT = Math.min(clip.win.end, Math.max(0, v.currentTime));
  else overlayT = vidT;

  const tailFrac = tailFractionAt(points, s.tail, overlayT);
  timeline.value = clampedOut;
  $("elapsed").textContent = clock(clampedOut);
  const prevShown = s.shown;
  s.tailFrac = tailFrac;
  paint(s, overlayT);
  if (prevShown !== s.shown) updateStatus(s);

  const recDue = forceBg || clampedOut >= CLIP_DUR || (clampedOut - (clip.lastRecOutT ?? -1)) >= (1 / CLIP_FPS) - 0.002;
  if ((clip.recorder && recDue) || forceBg) {
    if (v.readyState >= 2 && (!v.seeking || forceBg)) {
      clip.bgCtx.drawImage(v, 0, 0, clip.w, clip.h);
      clip.hasBg = true;
    }
    if (clip.hasBg) {
      clip.recCtx.drawImage(clip.bgCanvas, 0, 0);
    } else {
      clip.recCtx.fillStyle = "#050d09";
      clip.recCtx.fillRect(0, 0, clip.w, clip.h);
    }
    drawTraceOverlay(clip.recCtx, points, s.tail, overlayT, tailFrac, clip.w, clip.h, true);
    clip.lastRecOutT = clampedOut;
  }
}

function wrapClipToStart(s, clip) {
  if (clip.disposed || session !== s || s.clip !== clip || !clip.playing) return;
  const shouldRecord = !clip.blob && clip.state === "idle" && (clip.mode === "live" || clip.rate === 1);
  if (clip.mode === "file") startFilePassFrom(s, clip, 0, { record: shouldRecord });
  else startLivePassFrom(s, clip, 0, { record: shouldRecord });
}

function scheduleClipTick(s, clip) {
  if (clip.disposed || session !== s || s.clip !== clip || !clip.playing || clip.raf != null) return;
  clip.raf = requestAnimationFrame((now) => {
    clip.raf = null;
    if (clip.disposed || session !== s || s.clip !== clip || !clip.playing) return;
    if (clip.recorder) {
      clip.outT = Math.max(0, (now - clip.recStartMs) / 1000);
    } else {
      const dt = Math.max(0, (now - clip.lastTick) / 1000) * clip.rate;
      clip.outT += dt;
    }
    clip.lastTick = now;
    if (clip.outT >= CLIP_DUR) {
      clip.outT = CLIP_DUR;
      renderClipAt(s, clip, CLIP_DUR);
      if (clip.recorder) finishClipRecording(s, clip);
      wrapClipToStart(s, clip);
      return;
    }
    renderClipAt(s, clip, clip.outT);
    scheduleClipTick(s, clip);
  });
}

async function startFilePassFrom(s, clip, startOutT, { record = false } = {}) {
  const passId = ++clip.passId;
  if (clip.raf != null) { cancelAnimationFrame(clip.raf); clip.raf = null; }
  const v = s.video;
  v.pause();
  clip.vPlayRequested = false;
  if (record && !clip.blob && clip.state !== "unsupported") {
    clip.rate = 1;
    clip.state = "recording";
    updateStatus(s);
  }
  const dur = Number.isFinite(v.duration) && v.duration > 0 ? v.duration : 0;
  const safeEnd = Math.max(0, dur - 0.015);
  const vidT = clip.win.start + startOutT;
  await seekVideo(v, Math.min(safeEnd, Math.max(0, vidT)), clip.abort.signal);
  if (clip.disposed || session !== s || s.clip !== clip || clip.passId !== passId) return;

  clip.outT = startOutT;
  const rate = record ? 1 : clip.rate;
  clip.rate = rate;
  v.playbackRate = rate;
  $("speed").textContent = `${rate}×`;

  if (clip.playing && vidT >= 0 && vidT < safeEnd) {
    clip.vPlayRequested = true;
    try {
      await v.play();
    } catch (err) {
      clip.vPlayRequested = false;
      if (clip.disposed || session !== s || s.clip !== clip || clip.passId !== passId) return;
      if (err?.name === "NotAllowedError") {
        s.blocked = true;
        clip.playing = false;
        if (clip.state === "recording") clip.state = "idle";
        renderClipAt(s, clip, startOutT, { forceBg: true });
        updateStatus(s);
        return;
      }
    }
    if (clip.disposed || session !== s || s.clip !== clip || clip.passId !== passId) return;
  }

  renderClipAt(s, clip, startOutT, { forceBg: true });
  if (record && startOutT === 0 && clip.playing && !clip.blob && clip.state !== "unsupported") {
    startClipRecording(s, clip, clip.recCanvas);
  }
  updateStatus(s);
  if (clip.playing) {
    clip.lastTick = performance.now();
    scheduleClipTick(s, clip);
  }
}

async function startLivePassFrom(s, clip, startOutT, { record = false } = {}) {
  const passId = ++clip.passId;
  if (clip.raf != null) { cancelAnimationFrame(clip.raf); clip.raf = null; }
  if (record && !clip.blob && clip.state !== "unsupported") {
    clip.rate = 1;
    $("speed").textContent = "1×";
    clip.state = "recording";
    updateStatus(s);
  }
  const first = frameAt(clip.frames, clip.win.start + startOutT);
  if (first && first !== clip.decodedEntry && typeof createImageBitmap === "function") {
    try {
      const bmp = await createImageBitmap(first.blob);
      if (clip.disposed || session !== s || s.clip !== clip || clip.passId !== passId) {
        bmp.close?.();
        return;
      }
      clip.decodedBitmap?.close?.();
      clip.decodedBitmap = bmp;
      clip.decodedEntry = first;
      clip.decodingEntry = null;
    } catch { /* Keep previous bitmap or background fallback */ }
  }
  if (clip.disposed || session !== s || s.clip !== clip || clip.passId !== passId) return;

  clip.outT = startOutT;
  renderClipAt(s, clip, startOutT, { forceBg: true });
  if (record && startOutT === 0 && clip.playing && !clip.blob && clip.state !== "unsupported") {
    startClipRecording(s, clip, replay);
  }
  updateStatus(s);
  if (clip.playing) {
    clip.lastTick = performance.now();
    scheduleClipTick(s, clip);
  }
}

function pauseClip(s) {
  const clip = s?.clip;
  if (!clip) return;
  abortClipRecording(s, "idle");
  clip.playing = false;
  clip.passId++;
  if (clip.raf != null) { cancelAnimationFrame(clip.raf); clip.raf = null; }
  if (clip.mode === "file") {
    s.video.pause();
    clip.vPlayRequested = false;
  }
  updateStatus(s);
}

function restartClipRecording(s, { download = false } = {}) {
  const clip = s?.clip;
  if (!clip || clip.state !== "idle") return;
  clip.autoDownload = download;
  s.blocked = false;
  clip.playing = true;
  if (clip.mode === "file") {
    clip.rate = 1;
    startFilePassFrom(s, clip, 0, { record: true });
  } else {
    startLivePassFrom(s, clip, 0, { record: true });
  }
}

function beginFileClipReplay(s) {
  if (session !== s || s.live || s.clip) return;
  const win = clipWindow(s.tracker?.points);
  if (!win) return;
  cancelFrame(s);
  cancelTail(s);
  const v = s.video;
  const { w, h } = clipDimensions(v.videoWidth, v.videoHeight, 960);
  const recCanvas = document.createElement("canvas");
  recCanvas.width = w;
  recCanvas.height = h;
  const bgCanvas = document.createElement("canvas");
  bgCanvas.width = w;
  bgCanvas.height = h;
  timeline.min = 0;
  timeline.max = CLIP_DUR;
  timeline.value = 0;
  $("elapsed").textContent = clock(0);
  $("duration").textContent = clock(CLIP_DUR);
  s.frozen = true;
  s.traceDone = true;
  s.shown = -1;
  s.shownTail = -1;
  s.tailFrac = 0;
  s.blocked = false;
  s.shareError = false;
  const clip = s.clip = {
    mode: "file", win, w, h,
    recCanvas, recCtx: recCanvas.getContext("2d"),
    bgCanvas, bgCtx: bgCanvas.getContext("2d"), hasBg: false,
    outT: 0, rate: 1, playing: true, vPlayRequested: false,
    state: canRecordCanvas() ? "recording" : "unsupported",
    finalizing: false, passId: 0, raf: null, stopTimer: null, recorder: null,
    blob: null, file: null, url: null, name: "", mimeType: "",
    canShare: false, autoDownload: false, lastTick: 0,
    abort: new AbortController(), disposed: false,
  };
  updateStatus(s);
  startFilePassFrom(s, clip, 0, { record: clip.state === "recording" });
}

function beginLiveClipReplay(s) {
  if (session !== s || !s.live || s.clip) return;
  s.liveClipTarget = null;
  s.liveSeq = nextLiveSeq++;
  clearTimeout(s.timer);
  cancelFrame(s);
  cancelTail(s);
  const win = clipWindow(s.tracker?.points);
  if (!win) return rearm(s);
  const frames = s.liveRing ? s.liveRing.snapshot() : [];
  s.liveRing?.clear();
  const { w, h } = clipDimensions(s.sourceW || s.video.videoWidth, s.sourceH || s.video.videoHeight, 720);
  replay.width = w;
  replay.height = h;
  const bgCanvas = document.createElement("canvas");
  bgCanvas.width = w;
  bgCanvas.height = h;
  const bgCtx = bgCanvas.getContext("2d");
  let hasBg = false;
  if (!frames.length && s.video.readyState >= 2) {
    bgCtx.drawImage(s.video, 0, 0, w, h);
    hasBg = true;
  }
  timeline.min = 0;
  timeline.max = CLIP_DUR;
  timeline.value = 0;
  $("elapsed").textContent = clock(0);
  $("duration").textContent = clock(CLIP_DUR);
  $("speed").textContent = "1×";
  s.frozen = true;
  s.shown = -1;
  s.shareError = false;
  s.video.style.visibility = "hidden";
  trace.hidden = true;
  replay.hidden = false;
  const clip = s.clip = {
    mode: "live", win, w, h,
    recCanvas: replay, recCtx: replayInk,
    bgCanvas, bgCtx, hasBg,
    frames, decodedEntry: null, decodedBitmap: null, decodingEntry: null,
    lastDrawnEntry: null, lastDrawnCount: -1, lastDrawnTailKey: -1,
    outT: 0, rate: 1, playing: true,
    state: canRecordCanvas() ? "recording" : "unsupported",
    finalizing: false, passId: 0, raf: null, stopTimer: null, recorder: null,
    blob: null, file: null, url: null, name: "", mimeType: "",
    canShare: false, autoDownload: false, lastTick: 0,
    abort: new AbortController(), disposed: false,
  };
  updateStatus(s);
  startLivePassFrom(s, clip, 0, { record: clip.state === "recording" });
}

function onLiveShotHeld(s, curTime) {
  if (session !== s || !s.live || s.clip || s.liveClipTarget != null) return;
  const pts = s.tracker?.points;
  const canProject = pts && (pts.length >= 4 || (pts.length >= 2 && s.tracker.model?.shortFlight));
  if (canProject) {
    const hor = sampleVideoHorizon(s.video) || s.horizon || null;
    if (hor) {
      s.horizon = hor;
      cancelTail(s);
      s.tailFrac = 0;
      s.shownTail = -1;
      s.tail = projectTrajectory(pts, s.tracker.model, s.ctx.canvas.width, s.ctx.canvas.height, hor);
    } else if (s.tracker?.model) {
      ensureTail(s);
    }
  }
  revealTail(s);
  const win = clipWindow(s.tracker?.points);
  if (!win) {
    s.timer = setTimeout(() => rearm(s), 4500);
    return;
  }
  const latest = Number.isFinite(s.liveNow) ? s.liveNow : curTime;
  s.liveClipTarget = win.end;
  clearTimeout(s.timer);
  if (latest >= win.end) {
    beginLiveClipReplay(s);
    return;
  }
  updateStatus(s);
  const waitMs = Math.max(400, Math.round((win.end - latest + 0.8) * 1000));
  s.timer = setTimeout(() => {
    if (session === s && s.live && !s.clip && s.liveClipTarget != null) beginLiveClipReplay(s);
  }, waitMs);
}

function rearm(s) {
  clearTimeout(s.timer);
  cancelTail(s);
  disposeClip(s);
  s.tracker = null;
  s.tail = null;
  s.horizon = null;
  s.tailFrac = 0;
  s.shownTail = 0;
  s.frozen = false;
  s.lastTime = -Infinity;
  s.lastRawTime = -Infinity;
  s.lastPresented = -1;
  s.lastNow = null;
  s.badPts = false;
  s.shown = 0;
  s.slowCount = 0;
  s.frameCount = 0;
  s.dropped = 0;
  s.maxGap = 0;
  s.sawReady = false;
  s.workerBusy = false;
  s.liveSeq = nextLiveSeq++;
  if (s.live && s.workerLive) getWorker()?.postMessage({ type: "liveReset" });
  s.baseDropped = s.video.getVideoPlaybackQuality?.().droppedVideoFrames ?? 0;
  $("gaps").hidden = true;
  $("projected").hidden = true;
  ink.clearRect(0, 0, trace.width, trace.height);
  updateStatus(s);
  if (s.live && s.ready) {
    if (s.video.paused) s.video.play().catch(() => {});
    scheduleFrame(s);
  }
}

function sizeOverlay(w, h) {
  const scale = 768 / Math.max(w, h);
  trace.width = Math.round(w * scale * 2);
  trace.height = Math.round(h * scale * 2);
  return scale;
}

function analyze(s, time) {
  const { video, ctx } = s;
  const w = video.videoWidth, h = video.videoHeight;
  if (s.frozen || !w || !h || video.readyState < 2) return;
  if (s.sourceW !== w || s.sourceH !== h) {
    if (s.tracker) rearm(s);
    s.sourceW = w;
    s.sourceH = h;
    // The overlay has its own high-resolution backing store, independent of detection.
    const scale = sizeOverlay(w, h);
    const rw = Math.max(4, Math.round((w * Math.min(1, scale)) / 4) * 4);
    const rh = Math.max(2, Math.round((h * Math.min(1, scale)) / 2) * 2);
    ctx.canvas.width = rw;
    ctx.canvas.height = rh;
    // Mipmap-bilinear avoids 4K aliasing without slow 2D bicubic filtering.
    ctx.imageSmoothingQuality = "medium";
    s.gl?.dispose();
    s.gl = s.live ? createGlLumaGrabber(rw, rh) : null;
    s.gray = new Uint8Array(rw * rh);
    s.liveBuf = s.live ? new ArrayBuffer(rw * rh) : null;
    s.workerLive = false;
    s.workerBusy = false;
    if (s.live) {
      const worker = getWorker();
      if (worker) {
        s.workerLive = true;
        s.tracker = { phase: "search", points: [] };
        worker.postMessage({ type: "liveInit", w: rw, h: rh });
        liveMessageHandler = (msg) => {
          if (msg.buf && session === s && msg.buf.byteLength === rw * rh) s.liveBuf = msg.buf;
          if (session !== s || !s.live || msg.seq !== s.liveSeq || s.clip) return;
          s.workerBusy = false;
          if (msg.error || msg.ignored) return;
          const prevPhase = s.tracker?.phase;
          s.tracker = {
            phase: msg.phase,
            points: msg.points || s.tracker?.points || [],
            confirmedAt: msg.confirmedAt,
            model: msg.model ?? s.tracker?.model ?? null,
          };
          if (msg.phase === "ready" || msg.phase === "tracking" || msg.phase === "held") {
            s.sawReady = true;
            s.retrying = false;
          }
          if (Array.isArray(msg.tail)) s.tail = msg.tail;
          else if (msg.phase === "held") s.tail = [];
          sync(s, msg.t);
          if (prevPhase !== msg.phase || msg.phase === "tracking") updateStatus(s);
          if (msg.phase === "held" && prevPhase !== "held") {
            onLiveShotHeld(s, msg.t);
          }
        };
      }
    }
  }
  if (s.live && !s.clip) {
    s.liveRing ??= createLiveFrameBuffer({ maxDim: 720, quality: 0.82, fps: CLIP_FPS });
    const firstT = s.tracker?.points?.[0]?.t;
    const hasHit = Number.isFinite(firstT);
    const keepFrom = hasHit ? firstT - (CLIP_PRE + 0.15) : null;
    const keepUntil = hasHit ? firstT + (CLIP_POST + 0.15) : null;
    s.liveRing.push(video, time, keepFrom, keepUntil);
    if (s.liveClipTarget != null && time >= s.liveClipTarget) {
      beginLiveClipReplay(s);
      return;
    }
  }
  if (!s.workerLive) s.tracker ??= new ShotTracker(ctx.canvas.width, ctx.canvas.height);
  if (s.tracker?.phase === "held" || time <= s.lastTime) return;
  const gap = time - s.lastTime;
  if (s.live && Number.isFinite(gap) && gap < LIVE_MIN_INTERVAL) return;
  if (s.workerLive && (s.workerBusy || !s.liveBuf)) return;
  const q = video.getVideoPlaybackQuality?.();
  const droppedNow = q ? Math.max(0, q.droppedVideoFrames - s.baseDropped) : 0;
  if (Number.isFinite(gap)) s.maxGap = Math.max(s.maxGap, gap);
  if (!s.live && Number.isFinite(gap) && (gap > 0.046 || droppedNow > s.dropped)) {
    s.slowCount++;
    if (!s.userSpeed && !s.tracker.points.length && video.playbackRate > 0.25 && s.slowCount >= 2) {
      video.playbackRate = 0.25;
      $("speed").textContent = "0.25×";
    }
  }
  s.dropped = droppedNow;
  s.frameCount++;
  s.lastTime = time;
  const t0 = performance.now();
  const { width, height } = ctx.canvas;
  const dst = s.workerLive ? new Uint8Array(s.liveBuf) : s.gray;
  let grabbed = false;
  if (s.gl) {
    try { grabbed = s.gl.grab(video, w, h, 0, dst); } catch { grabbed = false; }
    if (!grabbed) { s.gl.dispose(); s.gl = null; }
  }
  if (!grabbed) {
    ctx.drawImage(video, 0, 0, width, height);
    const { data } = ctx.getImageData(0, 0, width, height);
    for (let i = 0, j = 0; i < dst.length; i++, j += 4) {
      dst[i] = (77 * data[j] + 150 * data[j + 1] + 29 * data[j + 2]) >> 8;
    }
  }
  if (s.workerLive) {
    const worker = getWorker();
    if (worker) {
      const buf = s.liveBuf;
      s.liveBuf = null;
      s.workerBusy = true;
      worker.postMessage({ type: "liveFrame", seq: s.liveSeq, buf, t: time }, [buf]);
      return;
    }
    s.workerLive = false;
    s.gray.set(dst);
    s.tracker = new ShotTracker(width, height);
  }
  s.tracker.push(s.gray, time);
  if (!s.live && performance.now() - t0 > 24 && !s.userSpeed && !s.tracker.points.length && video.playbackRate > 0.25) {
    s.slowCount++;
    if (s.slowCount >= 2) {
      video.playbackRate = 0.25;
      $("speed").textContent = "0.25×";
    }
  }
  if (s.tracker.phase === "ready" || s.tracker.phase === "tracking" || s.tracker.phase === "held") {
    s.sawReady = true;
    s.retrying = false;
  }
  if (s.tracker.phase === "held") {
    if (s.live) {
      onLiveShotHeld(s, time);
    } else if (s.tracker.points.length && !s.clip) {
      s.frozen = true;
      s.traceDone = true;
      s.retrying = false;
      ensureTail(s);
      beginFileClipReplay(s);
    } else {
      revealTail(s);
    }
  }
}

function cancelFrame(s) {
  s.lastNow = null;
  if (s.frame == null) return;
  if (s.frameIsRaf || !s.video.requestVideoFrameCallback) cancelAnimationFrame(s.frame);
  else s.video.cancelVideoFrameCallback(s.frame);
  s.frame = null;
  s.frameIsRaf = false;
}

function scheduleFrame(s) {
  const v = s.video;
  if (s.clip || s.frame != null || v.paused || v.seeking || session !== s) return;
  // Once a trace is precomputed (or finished), drive overlay playback with rAF
  // against video.currentTime so missing-ctts MP4s never jump backwards and no
  // pixels are read back.
  if (s.frozen) {
    s.frameIsRaf = true;
    const draw = () => {
      s.frame = null;
      s.frameIsRaf = false;
      if (session !== s || v.paused || v.seeking) return;
      const shown = s.shown;
      sync(s, v.currentTime);
      if (shown !== s.shown) updateStatus(s);
      scheduleFrame(s);
    };
    s.frame = requestAnimationFrame(draw);
    return;
  }
  const step = (now, metadata) => {
    s.frame = null;
    s.frameIsRaf = false;
    if (session !== s || v.paused || v.seeking) return;
    const presented = metadata?.presentedFrames;
    const prevPresented = s.lastPresented;
    if (presented != null) {
      if (presented === prevPresented) return scheduleFrame(s);
      s.lastPresented = presented;
    }
    let time;
    if (s.live) {
      // Live MediaStream mediaTime can stay stuck at 0 or stall on mobile browsers.
      s.liveT0 ??= now;
      time = (now - s.liveT0) / 1000;
      s.liveNow = time;
    } else {
      time = metadata?.mediaTime ?? v.currentTime;
      // Some B-frame MP4s (missing a ctts box) emit decode-order mediaTime that
      // jumps backwards even though frames are presented smoothly in order.
      if (presented != null && metadata?.mediaTime != null) {
        if (presented > prevPresented && metadata.mediaTime < s.lastRawTime - 0.0005) s.badPts = true;
        s.lastRawTime = metadata.mediaTime;
      }
      if (s.badPts) {
        time = s.lastNow != null && Number.isFinite(s.lastTime)
          ? s.lastTime + Math.max(0.001, ((now - s.lastNow) / 1000) * v.playbackRate)
          : Math.max(Number.isFinite(s.lastTime) ? s.lastTime + 0.001 : 0, v.currentTime);
        if (v.currentTime > time + 0.05) time = v.currentTime;
      }
    }
    s.lastNow = now;
    const frames = !metadata && v.getVideoPlaybackQuality?.().totalVideoFrames;
    if (!frames || s.frames !== frames) {
      s.frames = frames;
      try {
        const phase = s.tracker?.phase, shown = s.shown;
        analyze(s, time);
        if (session !== s || s.clip) return;
        sync(s, time);
        if (phase !== s.tracker?.phase || (s.frozen && shown !== s.shown)) updateStatus(s);
      } catch (error) {
        console.error("Shot tracer", error);
        return closeSession("failed");
      }
    }
    scheduleFrame(s);
  };
  s.frameIsRaf = !v.requestVideoFrameCallback;
  s.frame = v.requestVideoFrameCallback ? v.requestVideoFrameCallback(step) : requestAnimationFrame(step);
}

function closeSession(key = null) {
  const old = session;
  session = null;
  if (old) {
    old.abort?.abort();
    cancelFrame(old);
    cancelTail(old);
    clearTimeout(old.timer);
    disposeClip(old);
    old.gl?.dispose();
    old.wakeLock?.release?.().catch(() => {});
    if (old.live) {
      liveMessageHandler = null;
      if (old.workerLive) sharedWorker?.postMessage({ type: "liveStop" });
    }
    old.stream?.getTracks().forEach((track) => track.stop());
    old.video.pause();
    old.video.srcObject = null;
    old.video.removeAttribute("src");
    old.video.load();
    old.video.remove();
    if (old.url) URL.revokeObjectURL(old.url);
  }
  errorKey = key;
  $("error").hidden = !key;
  if (key) $("error").textContent = text(key);
  $("player").hidden = true;
  $("welcome").hidden = $("footer").hidden = false;
  document.querySelector("main").classList.remove("active");
}

function startSession(live) {
  closeSession();
  const video = document.createElement("video");
  video.playsInline = video.muted = true;
  const ctx = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  const s = session = { live, video, ctx, ready: false, userSpeed: false, slowCount: 0 };
  $("screen").prepend(video);
  $("welcome").hidden = $("footer").hidden = true;
  $("player").hidden = false;
  document.querySelector("main").classList.add("active");
  rearm(s);
  video.onerror = () => { if (session === s) closeSession(live ? "lost" : "invalid"); };
  video.onplay = () => {
    if (session !== s || s.clip) return;
    s.blocked = false;
    updateStatus(s);
    scheduleFrame(s);
  };
  return s;
}

async function playFile(s) {
  try { await s.video.play(); } catch (error) {
    if (session !== s || error.name === "AbortError") return;
    if (error.name !== "NotAllowedError") return closeSession("invalid");
    s.blocked = true;
    updateStatus(s);
  }
}

async function hasServerBackend(signal) {
  if (navigator.onLine === false) return false;
  const controller = new AbortController();
  const onAbort = () => controller.abort();
  const timer = setTimeout(onAbort, 1500);
  signal?.addEventListener("abort", onAbort, { once: true });
  try {
    const response = await fetch(new URL("api/health", APP_BASE), {
      cache: "no-store",
      signal: controller.signal,
    });
    if (!response.ok) return false;
    const data = await response.json();
    return Boolean(data?.ok);
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onAbort);
  }
}

async function traceOnServer(file, signal) {
  const body = new FormData();
  body.append("video", file, file.name || "swing.mp4");
  const response = await fetch(new URL("api/trace", APP_BASE), { method: "POST", body, signal });
  if (response.ok) return { ok: true, data: await response.json() };
  let detail = "";
  try { detail = (await response.json()).detail || ""; } catch { /* Non-JSON error */ }
  return { ok: false, status: response.status, detail };
}

function attachFileHandlers(s) {
  const v = s.video;
  v.onpause = v.onended = () => {
    if (session !== s || v.seeking || s.clip) return;
    cancelFrame(s);
    if (atEnd(v)) {
      if (!s.traceDone) s.tracker?.flush?.();
      if (s.tracker?.points.length) {
        s.frozen = true;
        s.traceDone = true;
        s.retrying = false;
        ensureTail(s);
        beginFileClipReplay(s);
        return;
      } else if (!s.traceDone && !s.retried && !s.userSpeed &&
          (s.dropped > 0 || s.maxGap > 0.046 || s.frameCount < Math.min(45, v.duration * 22))) {
        s.retried = true;
        s.retrying = true;
        v.playbackRate = 0.25;
        $("speed").textContent = "0.25×";
        rearm(s);
        v.currentTime = 0;
        playFile(s);
        return;
      } else {
        s.retrying = false;
      }
    }
    sync(s, v.currentTime);
    updateStatus(s);
  };
  // Keep a finished or server-traced line across replays and scrubs.
  v.onseeking = () => {
    if (session !== s || s.clip) return;
    cancelFrame(s);
    cancelTail(s);
    if (s.tracker?.phase === "held" || s.frozen) s.frozen = true;
    else rearm(s);
  };
  v.onseeked = () => {
    if (session !== s || s.clip) return;
    sync(s, v.currentTime);
    updateStatus(s);
    scheduleFrame(s);
  };
}

async function traceFileExact(s, file) {
  const signal = s.abort.signal;
  // 1. Standalone on-device WebCodecs (works 100% offline with zero dropped frames).
  s.analyzingMode = "local";
  s.progress = 0;
  try {
    const onProgress = (pct) => {
      if (session !== s || !s.analyzing) return;
      s.progress = pct;
      updateStatus(s);
    };
    const off = await traceFileOffThread(file, { signal, onProgress });
    const local = off.handled ? off.result : await traceWithWebCodecs(file, { signal, onProgress });
    if (local) return { ok: true, data: local };
  } catch (error) {
    if (error.name === "AbortError") return { aborted: true };
  }
  // 2. Optional server fallback for unsupported containers/codecs (e.g. WebM).
  // Probe api/health first so static deployments never POST video bytes.
  if (session !== s || signal.aborted) return { aborted: true };
  if (!(await hasServerBackend(signal))) {
    return signal.aborted ? { aborted: true } : { ok: false, offline: true };
  }
  if (session !== s || signal.aborted) return { aborted: true };
  s.analyzingMode = "server";
  s.progress = 0;
  updateStatus(s);
  return traceOnServer(file, signal).catch((error) => {
    if (error.name === "AbortError") return { aborted: true };
    return { offline: true };
  });
}

function openFile(file) {
  const s = startSession(false), v = s.video;
  s.url = URL.createObjectURL(file);
  s.analyzing = true;
  s.progress = 0;
  s.abort = new AbortController();
  updateStatus(s);
  // Start exact frame-by-frame decoding immediately in parallel with video
  // metadata loading (WebCodecs on-device first, then /api/trace if needed).
  const tracePromise = traceFileExact(s, file);
  v.preload = "auto";
  v.onloadedmetadata = async () => {
    if (session !== s) return;
    try { await ensureFiniteDuration(v); } catch {
      if (session === s) closeSession("invalid");
      return;
    }
    if (session !== s) return;
    if (!v.videoWidth) return closeSession("invalid");
    timeline.max = v.duration;
    $("duration").textContent = clock(v.duration);
    sizeOverlay(v.videoWidth, v.videoHeight);
    updateStatus(s);

    const outcome = await tracePromise;
    if (session !== s || outcome.aborted) return;
    s.analyzing = false;

    if (outcome.ok) {
      const { data } = outcome;
      s.traceDone = true;
      s.frozen = true;
      s.ready = true;
      s.sawReady = Boolean(data.saw_ready);
      s.dropped = 0;
      s.maxGap = 0;
      const points = Array.isArray(data.points) ? data.points : [];
      const info = `${data.engine || "server"} pts=${points.length} tail=${(data.tail || []).length} frames=${data.frames_read}${data.frames_decoded ? `/${data.frames_decoded}` : ""} ready=${data.saw_ready} mono=${data.monotonic_pts} ${data.elapsed_s}s ${data.debug ? JSON.stringify(data.debug) : ""}`;
      $("status").dataset.info = info;
      console.info("[OpenTracer]", info);
      s.tracker = { points, phase: points.length ? "held" : "search" };
      s.tail = Array.isArray(data.tail) ? data.tail : [];
      s.tailFrac = 0;
      s.shown = -1;
      s.shownTail = -1;
      v.playbackRate = 0.5;
      $("speed").textContent = "0.5×";
      attachFileHandlers(s);
      if (points.length) {
        beginFileClipReplay(s);
        return;
      }
      sync(s, 0);
      updateStatus(s);
      return;
    }

    if (!outcome.offline && [400, 413, 422].includes(outcome.status)) {
      return closeSession(outcome.status === 413 ? "tooLarge" : "invalid");
    }

    // Offline PWA or unreachable backend: fall back to in-browser scanning.
    const rate = Math.max(v.videoWidth, v.videoHeight) >= 2000 ? 0.25 : 0.5;
    v.playbackRate = rate;
    $("speed").textContent = `${rate}×`;
    s.ready = true;
    attachFileHandlers(s);
    if (v.readyState < 4) {
      await new Promise((resolve) => {
        const events = ["canplaythrough", "error", "emptied"];
        const finish = () => {
          clearTimeout(timer);
          for (const name of events) v.removeEventListener(name, finish);
          resolve();
        };
        const timer = setTimeout(finish, 1500);
        for (const name of events) v.addEventListener(name, finish);
      });
    }
    if (session !== s) return;
    if (v.readyState >= 2) analyze(s, v.currentTime);
    sync(s, 0);
    updateStatus(s);
    playFile(s);
  };
  v.src = s.url;
}

async function openCamera() {
  if (!window.isSecureContext) return closeSession("secure");
  if (!navigator.mediaDevices?.getUserMedia) return closeSession("unavailable");
  const s = startSession(true);
  const baseVideo = { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30, max: 35 } };
  try {
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { ...baseVideo, facingMode: { exact: "environment" } },
      });
    } catch (error) {
      if (error?.name !== "OverconstrainedError") throw error;
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { ...baseVideo, facingMode: { ideal: "environment" } },
      });
    }
    if (session !== s) return stream.getTracks().forEach((track) => track.stop());
    s.stream = stream;
    const track = stream.getVideoTracks()[0];
    track.onended = () => { if (session === s) closeSession("lost"); };
    s.video.srcObject = stream;
    await s.video.play();
    if (session !== s) return;
    s.ready = true;
    navigator.wakeLock?.request?.("screen").then((lock) => {
      if (session === s) s.wakeLock = lock;
      else lock.release().catch(() => {});
    }).catch(() => {});
    updateStatus(s);
  } catch (error) {
    if (session === s) closeSession(error.name === "NotAllowedError" ? "denied" : "unavailable");
  }
}

function togglePlayback() {
  const s = session;
  if (!s?.ready) return;
  if (s.clip) {
    const clip = s.clip;
    if (clip.playing) return pauseClip(s);
    s.blocked = false;
    clip.playing = true;
    const from = clip.outT >= CLIP_DUR - 0.02 ? 0 : clip.outT;
    const shouldRecord = from === 0 && !clip.blob && clip.state === "idle" && (clip.mode === "live" || clip.rate === 1);
    if (clip.mode === "file") startFilePassFrom(s, clip, from, { record: shouldRecord });
    else startLivePassFrom(s, clip, from, { record: shouldRecord });
    return;
  }
  if (s.live) return;
  if (!s.video.paused) return s.video.pause();
  if (atEnd(s.video)) s.video.currentTime = 0;
  playFile(s);
}

$("choose").onclick = () => $("videoInput").click();
$("videoInput").onchange = ({ target }) => {
  const file = target.files[0];
  target.value = "";
  if (file) openFile(file);
};
$("camera").onclick = () => openCamera();
$("rearm").onclick = () => rearm(session);
$("home").onclick = (event) => {
  if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  closeSession();
  if (location.pathname !== APP_BASE.pathname) history.replaceState(null, "", APP_BASE.pathname);
};
$("close").onclick = () => closeSession();
$("play").onclick = $("screen").onclick = togglePlayback;
$("speed").onclick = () => {
  const s = session;
  if (!s) return;
  s.userSpeed = true;
  if (s.clip) {
    if (s.clip.state === "recording") return;
    s.clip.rate = s.clip.rate === 1 ? 0.25 : s.clip.rate * 2;
    if (s.clip.mode === "file") s.video.playbackRate = s.clip.rate;
    $("speed").textContent = `${s.clip.rate}×`;
    return;
  }
  s.video.playbackRate = s.video.playbackRate === 1 ? 0.25 : s.video.playbackRate * 2;
  $("speed").textContent = `${s.video.playbackRate}×`;
};
timeline.oninput = () => {
  const s = session;
  if (!s) return;
  if (s.clip) {
    const clip = s.clip;
    pauseClip(s);
    const outT = Math.min(CLIP_DUR, Math.max(0, timeline.valueAsNumber));
    clip.outT = outT;
    if (clip.mode === "file") {
      const dur = Number.isFinite(s.video.duration) && s.video.duration > 0 ? s.video.duration : 0;
      const safeEnd = Math.max(0, dur - 0.015);
      const vidT = clip.win.start + outT;
      try { s.video.currentTime = Math.min(safeEnd, Math.max(0, vidT)); } catch { /* Ignore */ }
      renderClipAt(s, clip, outT);
    } else {
      renderClipAt(s, clip, outT, { forceBg: true });
    }
    return;
  }
  const { video } = s;
  video.pause();
  video.currentTime = timeline.valueAsNumber;
  $("elapsed").textContent = clock(video.currentTime);
};
$("download").onclick = () => {
  const s = session;
  const clip = s?.clip;
  if (!clip) return;
  if (clip.state === "ready" && clip.url) {
    triggerClipDownload(clip);
  } else if (clip.state === "idle") {
    restartClipRecording(s, { download: true });
  }
};
// Share the public app, never a local preview address, query string or clip URL.
const appLink = $("appLink");
const appLinkDialog = $("appLinkDialog");
appLink.value = document.querySelector('link[rel="canonical"]').href;
appLink.onclick = () => appLink.select();
appLinkDialog.addEventListener("keydown", (event) => event.stopPropagation());
$("shareApp").onclick = async () => {
  const data = { title: document.title, url: appLink.value };
  try {
    if (navigator.share && (!navigator.canShare || navigator.canShare(data))) {
      await navigator.share(data);
      return;
    }
  } catch (error) {
    if (error.name === "AbortError" || error.name === "InvalidStateError") return;
  }
  $("appLinkStatus").textContent = "";
  appLinkDialog.showModal();
};
$("copyAppLink").onclick = async () => {
  try {
    await navigator.clipboard.writeText(appLink.value);
    $("appLinkStatus").textContent = text("linkCopied");
  } catch {
    appLink.focus();
    appLink.select();
    $("appLinkStatus").textContent = text("copyManually");
  }
};
$("share").onclick = () => {
  const s = session;
  const clip = s?.clip;
  if (!clip || clip.state !== "ready" || !clip.file || !canShareVideoFile(clip.file)) return;
  s.shareError = false;
  navigator.share({ files: [clip.file], title: text("shareTitle") }).catch((err) => {
    if (session !== s || err?.name === "AbortError") return;
    s.shareError = true;
    updateStatus(s);
  });
};
$("lang").onclick = () => {
  zh = !zh;
  try { localStorage.setItem(languageKey, zh ? "zh" : "en"); } catch { /* Session only */ }
  translate();
};
document.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  $("drop").hidden = false;
});
document.addEventListener("dragleave", (event) => { if (!event.relatedTarget) $("drop").hidden = true; });
document.addEventListener("drop", (event) => {
  event.preventDefault();
  $("drop").hidden = true;
  if (event.dataTransfer.files.length) openFile(event.dataTransfer.files[0]);
});
document.addEventListener("keydown", (event) => {
  if (!session) return;
  if (event.key === "Escape") closeSession();
  if (event.code === "Space" && event.target === document.body) {
    event.preventDefault();
    togglePlayback();
  }
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden || !session) return;
  if (session.clip) {
    // Keep the recorded 5 s replay intact if the OS share sheet backgrounds the tab.
    if (session.clip.playing || session.clip.state === "recording") pauseClip(session);
  } else if (session.live) {
    closeSession();
  } else {
    session.video.pause();
  }
});
window.addEventListener("pagehide", () => closeSession());
translate();
