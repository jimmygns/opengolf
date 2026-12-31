// Anchor-free, causal 3-frame-difference Track-Before-Detect (TBD) golf shot
// tracker. All geometry is performed in pixels to stay aspect-ratio
// invariant; exported points are normalized to [0, 1].
// Zero imports, zero DOM/Node APIs.

export const TRACE_POLICY = Object.freeze({
  diffFloor: 7,
  noiseMult: 3.4,
  minSnr: 5.0,
  maxMinorFrac: 0.036,
  maxMajorFrac: 0.28,
  maxAreaFrac: 0.0085,
  maxCandsPerFrame: 56,
  windowSeconds: 0.80,
  bgStepSeconds: 0.06,
  bgSlots: 16,
  minSpan: 0.095,
  minDensity: 0.68,
  minRiseFrac: 0.16,
  minLaunchSpeed: 2.4,
  minLaunchVy: 1.6,
  confirmScore: 16.0,
  gateFrac: 0.015,
  flightFloor: 8,
  maxGap: 0.21,
  maxDuration: 6.0,
  cutFrac: 0.30,
  edgeShakeFrac: 0.34,
  borderShakeFrac: 0.11,
});

const DRIFT_RADIUS = 2;
const DRIFT_MIN_HITS = 5;
const clamp = (n, a, b) => (n < a ? a : n > b ? b : n);
const hypot = Math.hypot;
const cmpNum = (a, b) => a - b;
const cmpByR = (u, v) => u._r - v._r;
const cmpRankDesc = (a, b) => b.rank - a.rank;

// Shared scratch buffers for hyperbolic launch fits (never called re-entrantly).
let fitT = new Float64Array(64);
let fitX = new Float64Array(64);
let fitY = new Float64Array(64);
let fitU = new Float64Array(64);
function ensureFitCap(m) {
  if (m <= fitT.length) return;
  let cap = fitT.length;
  while (cap < m) cap <<= 1;
  fitT = new Float64Array(cap);
  fitX = new Float64Array(cap);
  fitY = new Float64Array(cap);
  fitU = new Float64Array(cap);
}

// 16 unit-circle directions for fast background-ring isolation checks.
const RING16_X = new Float32Array(16);
const RING16_Y = new Float32Array(16);
for (let i = 0; i < 16; i++) {
  const ang = (i * Math.PI) / 8;
  RING16_X[i] = Math.cos(ang);
  RING16_Y[i] = Math.sin(ang);
}

// Shift-invariant perspective-deceleration fit:
//   p(t) = o + v * (t - tRef) / (1 + k * (t - tRef))
// Given k, (ox, vx) and (oy, vy) solve in closed form via 2x2 linear least squares.
function fitShiftInvariant(chain, kMin = 0, kMax = 40, out = null) {
  const m = chain.length;
  ensureFitCap(m);
  const tRef = chain[0].t;
  let sx = 0, sy = 0;
  for (let i = 0; i < m; i++) {
    const p = chain[i];
    fitT[i] = p.t - tRef;
    fitX[i] = p.x;
    fitY[i] = p.y;
    sx += p.x;
    sy += p.y;
  }
  let hasBest = false;
  let bestErr = Infinity, bestK = 0, bestOx = 0, bestOy = 0, bestVx = 0, bestVy = 0;
  for (let pass = 0; pass < 2; pass++) {
    if (pass === 1 && !hasBest) break;
    const lo = pass === 0 ? kMin : Math.max(kMin, bestK - 2);
    const hi = pass === 0 ? kMax : Math.min(kMax, bestK + 2);
    const step = pass === 0 ? 2 : 0.5;
    for (let k = lo; k <= hi; k += step) {
      let su = 0, suu = 0, sux = 0, suy = 0;
      for (let i = 0; i < m; i++) {
        const tau = fitT[i];
        const u = tau / (1 + k * tau);
        fitU[i] = u;
        su += u; suu += u * u;
        sux += u * fitX[i]; suy += u * fitY[i];
      }
      const det = m * suu - su * su;
      if (det < 1e-12) continue;
      const invDet = 1 / det;
      const ox = (suu * sx - su * sux) * invDet;
      const vx = (m * sux - su * sx) * invDet;
      const oy = (suu * sy - su * suy) * invDet;
      const vy = (m * suy - su * sy) * invDet;
      let err = 0;
      for (let i = 0; i < m; i++) {
        const u = fitU[i];
        const rx = fitX[i] - (ox + vx * u);
        const ry = fitY[i] - (oy + vy * u);
        err += rx * rx + ry * ry;
      }
      if (err < bestErr) {
        hasBest = true;
        bestErr = err; bestK = k; bestOx = ox; bestOy = oy; bestVx = vx; bestVy = vy;
      }
    }
  }
  if (!hasBest) return null;
  if (out) {
    out.tRef = tRef; out.ox = bestOx; out.oy = bestOy;
    out.vx = bestVx; out.vy = bestVy; out.k = bestK; out.err = bestErr;
    return out;
  }
  return { tRef, ox: bestOx, oy: bestOy, vx: bestVx, vy: bestVy, k: bestK, err: bestErr };
}

// Fit p(t) = origin + v * (t - start) / (1 + k * (t - start)) with fixed origin,
// allowing sub-frame impact timing before the first observation.
function fitLaunchFromOrigin(origin, chain, interval) {
  const m = chain.length;
  ensureFitCap(m);
  const ox = origin.x, oy = origin.y;
  for (let i = 0; i < m; i++) {
    const p = chain[i];
    fitT[i] = p.t;
    fitX[i] = p.x - ox;
    fitY[i] = p.y - oy;
  }
  const firstT = chain[0].t;
  const dt = Math.max(0.008, interval);
  let hasBest = false;
  let bestErr = Infinity, bestStart = 0, bestK = 0, bestVx = 0, bestVy = 0;
  const maxBack = Math.min(0.32, Math.max(0.08, firstT - origin.t + 2.0 * dt));
  const minBack = Math.max(0.002, Math.min(firstT - origin.t - 1.5 * dt, 0.25 * dt));
  const steps = dt > 0.025 ? 16 : 12;
  const kStep = dt > 0.025 ? 1 : 2;
  for (let si = 0; si <= steps; si++) {
    const back = minBack + (maxBack - minBack) * (si / steps);
    const start = firstT - back;
    for (let k = 0; k <= 48; k += kStep) {
      let cx = 0, cy = 0, norm = 0;
      for (let i = 0; i < m; i++) {
        const s = fitT[i] - start;
        const u = s / (1 + k * s);
        fitU[i] = u;
        norm += u * u;
        cx += u * fitX[i];
        cy += u * fitY[i];
      }
      if (norm < 1e-12) continue;
      const vx = cx / norm, vy = cy / norm;
      let err = 0;
      for (let i = 0; i < m; i++) {
        const u = fitU[i];
        const rx = fitX[i] - u * vx;
        const ry = fitY[i] - u * vy;
        err += rx * rx + ry * ry;
      }
      if (err < bestErr) {
        hasBest = true;
        bestErr = err; bestStart = start; bestK = k; bestVx = vx; bestVy = vy;
      }
    }
  }
  return hasBest ? { start: bestStart, k: bestK, vx: bestVx, vy: bestVy, err: bestErr } : null;
}

function medianOf(arr) {
  if (!arr.length) return 0;
  const s = arr.slice().sort(cmpNum);
  return s[s.length >> 1];
}

function medianInPlace(arr) {
  if (!arr.length) return 0;
  arr.sort(cmpNum);
  return arr[arr.length >> 1];
}

// Merge 1..4 collinear within-frame fragments (e.g. a motion-blurred streak
// split across a high-contrast background edge or averaged sub-exposures) into
// a single exposure-midpoint observation.
function mergeCluster(items) {
  if (items.length === 1) return items[0].p;
  let first = items[0], last = items[0];
  let area = 0, maxSnr = 0, maxPeak = 0, maxGray = 0, minRing = 1, minIso = Infinity, maxBg = -999;
  let sumMinor = 0, sumDiff = 0, hasBg = false, ringBg = 0;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    if (it._r < first._r) first = it;
    if (it._r > last._r) last = it;
    const p = it.p;
    area += p.area;
    sumDiff += p.meanDiff * p.area;
    sumMinor += p.minor;
    if (p.snr > maxSnr) maxSnr = p.snr;
    if (p.peakVal > maxPeak) maxPeak = p.peakVal;
    if (p.peakGray > maxGray) maxGray = p.peakGray;
    if (p.ringFill < minRing) minRing = p.ringFill;
    if (p.isoFg < minIso) minIso = p.isoFg;
    if (p.bgDiff > maxBg) maxBg = p.bgDiff;
    if (p.hasBg) { hasBg = true; ringBg += p.ringBg; }
  }
  const fp = first.p, lp = last.p;
  const span = last._r - first._r + 0.5 * (fp.minor + lp.minor);
  const hadPos = fp.pol > 0 || lp.pol > 0;
  return {
    x: 0.5 * (fp.x + lp.x),
    y: 0.5 * (fp.y + lp.y),
    t: fp.t,
    area,
    pol: lp.pol,
    hadPos,
    meanDiff: sumDiff / Math.max(1, area),
    peakVal: maxPeak,
    peakGray: maxGray,
    snr: maxSnr,
    major: Math.max(fp.major, lp.major, span),
    minor: sumMinor / items.length,
    angle: fp.angle,
    cosA: fp.cosA,
    sinA: fp.sinA,
    isoFg: minIso,
    ringFill: minRing,
    ringBg: hasBg ? ringBg / items.length : fp.ringBg,
    bgDiff: hasBg ? maxBg : fp.bgDiff,
    hasBg,
    merged: items.length,
  };
}

export class ShotTracker {
  constructor(width, height, policy = {}) {
    this.w = width;
    this.h = height;
    this.n = width * height;
    this.scale = Math.min(width, height);
    this.policy = { ...TRACE_POLICY, ...policy };

    // 5-slot rolling buffer for 3-frame differencing (lag 1 at <=65fps, lag 2 at >=75fps).
    this.ringLen = 5;
    this.ring = Array.from({ length: this.ringLen }, () => new Uint8Array(this.n));
    this.ringTimes = new Float64Array(this.ringLen);

    // Time-strided snapshot buffer (~0.96s history at any frame rate).
    this.bgSlots = this.policy.bgSlots;
    this.bgRing = Array.from({ length: this.bgSlots }, () => new Uint8Array(this.n));
    this.bgTimes = new Float64Array(this.bgSlots);

    // Reused scratch buffers (avoid per-frame heap/GC spikes in hot loops).
    this.mask = new Uint8Array(this.n);
    this.valBuf = new Uint8Array(this.n);
    this.active = new Int32Array(Math.ceil(this.n * 0.16) + 16);
    this.queue = new Int32Array(this.n);
    this.hist = new Uint16Array(64);
    this.gx = (width + 15) >> 4;
    this.gy = (height + 15) >> 4;
    this.cellCnt = new Uint16Array(this.gx * this.gy);
    this._seen = new Set();
    this._cList = [];
    this._slots = [];
    this._pool = [];
    this._nearRay = [];
    this._avail = [];
    this._cluster = [];
    this._chain = [];
    this._hits = [];
    this._ringFills = [];
    this._upperRingFills = [];
    this._allIso = [];
    this._upperIso = [];
    this._bgDiffs = [];
    this._ringOff = new Int32Array(8);
    this._outOff = new Int32Array(8);
    this._fit0 = { tRef: 0, ox: 0, oy: 0, vx: 0, vy: 0, k: 0, err: 0 };
    this._fit = { tRef: 0, ox: 0, oy: 0, vx: 0, vy: 0, k: 0, err: 0 };
    this._areaWin = [];

    // Precomputed integer offsets for the 16-point isolation ring (~3.2% of scale).
    this.isoR = Math.max(7, Math.round(0.032 * this.scale));
    this.isoDX = new Int16Array(16);
    this.isoDY = new Int16Array(16);
    for (let i = 0; i < 16; i++) {
      this.isoDX[i] = Math.round(RING16_X[i] * this.isoR);
      this.isoDY[i] = Math.round(RING16_Y[i] * this.isoR);
    }

    this.reset();
  }

  // Clear tracking state for a new shot without reallocating frame ring buffers.
  reset() {
    this.phase = 'search';
    this.points = [];
    this.model = null;
    this.origin = null;
    this.bg = null;
    this.track = [];
    this.confirmedAt = undefined;
    this.last = -Infinity;
    this.interval = 1 / 60;
    this.dtReady = false;
    this.noise = 1.5;
    this.noiseInit = false;
    this.motionPoint = null;
    this.lastMotion = -Infinity;
    this.ransacTick = 0;
    this.ringCount = 0;
    this.ringHead = -1;
    this.bgCount = 0;
    this.bgHead = -1;
    this.lastBgTime = -Infinity;
    this.frames = [];
    this.driftFrames = [];
    this.stableSince = Infinity;
    this.lastUnstable = -Infinity;
    this.trackLag = 1;
    this._lastBgFgFrac = 0;
    this._areaWin.length = 0;
    this.mask.fill(0);
    this._seen.clear();
    this._cList.length = this._nearRay.length = this._avail.length = 0;
    this._cluster.length = this._chain.length = this._hits.length = 0;
    for (let i = 0; i < this._pool.length; i++) this._pool[i].p = null;
  }

  resetWindow(keepCurrIdx, t) {
    this.frames = [];
    this.driftFrames = [];
    this.bgCount = 0;
    this.bgHead = -1;
    this.lastBgTime = -Infinity;
    this.stableSince = t;
    this.lastUnstable = t;
    if (keepCurrIdx >= 0) {
      this.ringHead = keepCurrIdx;
      this.ringCount = 1;
      this.saveBg(this.ring[keepCurrIdx], t);
    } else {
      this.ringCount = 0;
      this.ringHead = -1;
    }
    this.phase = 'search';
  }

  ringAt(back) {
    return this.ring[(this.ringHead - back + this.ringLen * 4) % this.ringLen];
  }

  ringTimeAt(back) {
    return this.ringTimes[(this.ringHead - back + this.ringLen * 4) % this.ringLen];
  }

  saveBg(gray, t) {
    this.bgHead = (this.bgHead + 1) % this.bgSlots;
    this.bgRing[this.bgHead].set(gray);
    this.bgTimes[this.bgHead] = t;
    if (this.bgCount < this.bgSlots) this.bgCount++;
    this.lastBgTime = t;
  }

  findBg(targetTime, maxTime = Infinity, minTime = -Infinity) {
    let bestIdx = -1, bestDist = Infinity;
    for (let k = 0; k < this.bgCount; k++) {
      const idx = (this.bgHead - k + this.bgSlots) % this.bgSlots;
      const bt = this.bgTimes[idx];
      if (bt > maxTime || bt < minTime) continue;
      const d = Math.abs(bt - targetTime);
      if (d < bestDist) { bestDist = d; bestIdx = idx; }
    }
    return bestIdx >= 0 ? { buf: this.bgRing[bestIdx], t: this.bgTimes[bestIdx] } : null;
  }

  // Measure border motion, scene cut, uniform exposure flash, and gradient-edge shake.
  // Fine vertical stride (2-4px) catches thin horizontal horizon lines during pan/tilt.
  borderStats(a, b, edgeThresh, diffThresh) {
    const { w, h } = this;
    const margin = Math.max(8, (w * 0.14) | 0);
    const topH = Math.max(6, (h * 0.10) | 0);
    const sx = w < 260 ? 6 : 10;
    const sy = 2;
    let total = 0, changed = 0, cut = 0;
    let sumD = 0, sumD2 = 0;
    let edgeTot = 0, edgeChg = 0;

    for (let y = 3; y < h - 3; y += sy) {
      const row = y * w;
      for (let x = 3; x < margin; x += sx) {
        const i = row + x;
        const av = a[i], d = b[i] - av, ad = d < 0 ? -d : d;
        total++; sumD += d; sumD2 += d * d;
        if (ad >= diffThresh) changed++;
        if (ad > 28) cut++;
        const gx = a[i + 1] - a[i - 1];
        const gy = a[i + w] - a[i - w];
        if ((gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy) >= 22) {
          edgeTot++;
          if (ad >= edgeThresh) edgeChg++;
        }

        const j = row + (w - 1 - x);
        const av2 = a[j], d2 = b[j] - av2, ad2 = d2 < 0 ? -d2 : d2;
        total++; sumD += d2; sumD2 += d2 * d2;
        if (ad2 >= diffThresh) changed++;
        if (ad2 > 28) cut++;
        const gx2 = a[j + 1] - a[j - 1];
        const gy2 = a[j + w] - a[j - w];
        if ((gx2 < 0 ? -gx2 : gx2) + (gy2 < 0 ? -gy2 : gy2) >= 22) {
          edgeTot++;
          if (ad2 >= edgeThresh) edgeChg++;
        }
      }
    }
    for (let y = 3; y < topH; y += 5) {
      const row = y * w;
      for (let x = margin; x < w - margin; x += 2) {
        const i = row + x;
        const av = a[i], d = b[i] - av, ad = d < 0 ? -d : d;
        total++; sumD += d; sumD2 += d * d;
        if (ad >= diffThresh) changed++;
        if (ad > 28) cut++;
        const gx = a[i + 1] - a[i - 1];
        const gy = a[i + w] - a[i - w];
        if ((gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy) >= 22) {
          edgeTot++;
          if (ad >= edgeThresh) edgeChg++;
        }
      }
    }
    const meanD = total ? sumD / total : 0;
    const varD = total ? Math.max(0, sumD2 / total - meanD * meanD) : 0;
    return {
      chgFrac: total ? changed / total : 0,
      cutFrac: total ? cut / total : 0,
      meanD,
      stdD: Math.sqrt(varD),
      edgeTot,
      edgeFrac: edgeTot ? edgeChg / edgeTot : 0,
    };
  }

  updateNoise(a, b) {
    const hist = this.hist;
    hist.fill(0);
    const n = this.n;
    const stride = n < 100000 ? 53 : 107;
    let count = 0;
    for (let i = 0; i < n; i += stride) {
      let d = b[i] - a[i];
      if (d < 0) d = -d;
      hist[d < 63 ? d : 63]++;
      count++;
    }
    let median = 0;
    while ((count -= 2 * hist[median]) > 0 && median < 63) median++;
    if (!this.noiseInit) {
      this.noise = median;
      this.noiseInit = true;
    } else {
      this.noise = 0.6 * this.noise + 0.4 * median;
    }
  }

  // Estimate a small translation on the two image margins. Clipping the cost
  // limits the influence of a passing club or a moving golfer on either side.
  borderShift(mid, neighbor) {
    const { w, h } = this;
    const pad = DRIFT_RADIUS + 1;
    let best = Infinity, unaligned = Infinity, offset = 0;
    for (let dy = -DRIFT_RADIUS; dy <= DRIFT_RADIUS; dy++) {
      for (let dx = -DRIFT_RADIUS; dx <= DRIFT_RADIUS; dx++) {
        const d = dy * w + dx;
        let cost = 0, count = 0;
        for (let y = pad; y < h - pad; y += 10) {
          for (let x = pad; x < w * 0.14; x += 14) {
            const i = y * w + x, j = y * w + w - 1 - x;
            cost += Math.min(30, Math.abs(mid[i] - neighbor[i + d]));
            cost += Math.min(30, Math.abs(mid[j] - neighbor[j + d]));
            count += 2;
          }
        }
        const error = cost / count;
        if (!d) unaligned = error;
        if (error < best) { best = error; offset = d; }
      }
    }
    // Require a low residual and a clear improvement over no shift.
    if (best > 9) return null;
    return best < 0.8 * unaligned ? offset : 0;
  }

  // Signed 3-frame symmetric differencing on `mid` against `(prev, next)`.
  // Also records coarse 16x16 foreground density and 16-point cumulative-bg ring
  // isolation so leading-edge pixels of large moving limbs/shirts are distinguished
  // from compact isolated balls and thin motion-blurred streaks.
  extractCandidates(prev, mid, next, tMid, refBg, prevOffset = 0, nextOffset = 0) {
    const { w, h, n, scale, mask, valBuf, active, queue, cellCnt, gx, gy, policy } = this;
    const floor = this.interval > 0.022 ? Math.max(5, policy.diffFloor - 1) : policy.diffFloor;
    const thresh = Math.max(floor, Math.round(policy.noiseMult * this.noise));
    const maxFg = Math.min(active.length - 1, (n * 0.14) | 0);
    cellCnt.fill(0);
    let fg = 0;

    const pad = prevOffset || nextOffset ? DRIFT_RADIUS + 1 : 1;
    for (let y = pad; y < h - pad; y++) {
      const row = y * w;
      const end = row + w - pad;
      for (let i = row + pad; i < end; i++) {
        const m = mid[i];
        const d1 = m - prev[i + prevOffset];
        if (d1 >= thresh) {
          const d2 = m - next[i + nextOffset];
          if (d2 >= thresh) {
            mask[i] = 1;
            valBuf[i] = d1 < d2 ? d1 : d2;
            active[fg++] = i;
            if (fg >= maxFg) {
              for (let k = 0; k < fg; k++) mask[active[k]] = 0;
              return [];
            }
          }
        } else if (d1 <= -thresh) {
          const d2 = m - next[i + nextOffset];
          if (d2 <= -thresh) {
            mask[i] = 2;
            const ad1 = -d1, ad2 = -d2;
            valBuf[i] = ad1 < ad2 ? ad1 : ad2;
            active[fg++] = i;
            if (fg >= maxFg) {
              for (let k = 0; k < fg; k++) mask[active[k]] = 0;
              return [];
            }
          }
        }
      }
    }
    if (fg === 0) return [];

    const minArea = 2;
    const maxArea = Math.max(40, (policy.maxAreaFrac * scale * scale) | 0);
    const maxMinor = Math.max(6.0, policy.maxMinorFrac * scale);
    const maxMajor = Math.max(14.0, policy.maxMajorFrac * scale);
    const noiseSigma = Math.max(2.0, this.noise * 1.4826);
    const minSnr = policy.minSnr;
    // Use a slightly higher threshold for cumulative-bg ring isolation so faint
    // foliage shimmer over 0.35s doesn't trigger like a moving torso/arm/shirt.
    const bgThresh = Math.max(19, Math.round(5.2 * this.noise));
    const { isoR, isoDX, isoDY } = this;
    const cands = [];

    for (let ai = 0; ai < fg; ai++) {
      const start = active[ai];
      const group = mask[start];
      if (!group) continue;
      mask[start] = 0;
      queue[0] = start;
      const y0 = (start / w) | 0;
      const x0 = start - y0 * w;
      let left = x0, right = x0, top = y0, bottom = y0;
      let qLen = 1;
      let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0, syy = 0;
      let peakVal = 0, peakGray = 0;

      for (let qi = 0; qi < qLen; qi++) {
        const q = queue[qi];
        if (qLen <= maxArea + 2) {
          const iy = (q / w) | 0;
          const ix = q - iy * w;
          if (ix < left) left = ix;
          if (ix > right) right = ix;
          if (iy < top) top = iy;
          if (iy > bottom) bottom = iy;
          const v = valBuf[q];
          if (v > peakVal) peakVal = v;
          const gv = mid[q];
          if (gv > peakGray) peakGray = gv;
          const dx = ix - x0, dy = iy - y0;
          sw += v;
          sx += v * dx;
          sy += v * dy;
          sxx += v * dx * dx;
          sxy += v * dx * dy;
          syy += v * dy * dy;
        }
        const r0 = q - w;
        if (mask[r0 - 1] === group) { mask[r0 - 1] = 0; queue[qLen++] = r0 - 1; }
        if (mask[r0] === group) { mask[r0] = 0; queue[qLen++] = r0; }
        if (mask[r0 + 1] === group) { mask[r0 + 1] = 0; queue[qLen++] = r0 + 1; }
        if (mask[q - 1] === group) { mask[q - 1] = 0; queue[qLen++] = q - 1; }
        if (mask[q + 1] === group) { mask[q + 1] = 0; queue[qLen++] = q + 1; }
        const r2 = q + w;
        if (mask[r2 - 1] === group) { mask[r2 - 1] = 0; queue[qLen++] = r2 - 1; }
        if (mask[r2] === group) { mask[r2] = 0; queue[qLen++] = r2; }
        if (mask[r2 + 1] === group) { mask[r2 + 1] = 0; queue[qLen++] = r2 + 1; }
      }

      // Accumulate structured motion (components >= 5px, ignoring 1-4px sensor noise
      // speckles) into the coarse 16x16 occupancy grid for clutter/isolation scoring.
      if (qLen >= 5) {
        const cap = qLen < 4096 ? qLen : 4096;
        for (let qi = 0; qi < cap; qi++) {
          const q = queue[qi];
          const iy = (q / w) | 0;
          cellCnt[(iy >> 4) * gx + ((q - iy * w) >> 4)]++;
        }
      }

      if (qLen < minArea || qLen > maxArea) continue;
      if (left <= 1 || right >= w - 2 || top <= 1 || bottom >= h - 2) continue;

      const meanDiff = sw / qLen;
      const snr = (meanDiff * Math.sqrt(qLen)) / noiseSigma;
      if (snr < minSnr) continue;

      const ux = sx / sw, uy = sy / sw;
      const cxx = sxx / sw - ux * ux + 0.0833333;
      const cyy = syy / sw - uy * uy + 0.0833333;
      const cxy = sxy / sw - ux * uy;
      const tr = cxx + cyy;
      const disc = Math.sqrt(Math.max(0, (cxx - cyy) * (cxx - cyy) + 4 * cxy * cxy));
      const lam1 = 0.5 * (tr + disc);
      const lam2 = Math.max(0.0833333, 0.5 * (tr - disc));
      const major = 3.6 * Math.sqrt(lam1);
      const minor = 3.6 * Math.sqrt(lam2);
      if (minor > maxMinor || major > maxMajor) continue;
      if (qLen >= 16 && qLen < 0.20 * major * minor) continue;

      const cx = x0 + ux, cy = y0 + uy;
      const icx = Math.round(cx), icy = Math.round(cy);

      // 16-point perimeter ring against earlier background snapshot: separates
      // isolated balls/streaks (0-4/16) from leading edges of large moving limbs (8-16/16).
      let ringFill = 0;
      let ringBg = 0;
      let bgDiff = meanDiff;
      if (refBg) {
        const bd = mid[icy * w + icx] - refBg[icy * w + icx];
        bgDiff = group === 1 ? bd : -bd;
        let chg = 0, cnt = 0, sumB = 0;
        if (icx >= isoR && icx < w - isoR && icy >= isoR && icy < h - isoR) {
          for (let k = 0; k < 16; k++) {
            const pIdx = (icy + isoDY[k]) * w + (icx + isoDX[k]);
            const bv = refBg[pIdx];
            sumB += bv;
            const dd = mid[pIdx] - bv;
            if ((dd < 0 ? -dd : dd) >= bgThresh) chg++;
          }
          cnt = 16;
        }
        ringFill = cnt ? chg / cnt : 0;
        ringBg = cnt ? sumB / cnt : 100;
      }

      if (qLen === 2 && scale >= 260 && (snr < 5.5 || ringFill > 0.20 || bgDiff < 5)) continue;

      const angle = 0.5 * Math.atan2(2 * cxy, cxx - cyy);
      cands.push({
        x: cx,
        y: cy,
        t: tMid,
        area: qLen,
        pol: group === 1 ? 1 : -1,
        meanDiff,
        peakVal,
        peakGray,
        snr,
        major,
        minor,
        angle,
        cosA: Math.cos(angle),
        sinA: Math.sin(angle),
        isoFg: 0,
        ringFill,
        ringBg,
        bgDiff,
        hasBg: Boolean(refBg),
        rank: snr * (1.15 - 0.85 * ringFill),
      });
    }

    // Populate `isoFg` after all structured components (>=5px) have updated `cellCnt`,
    // then rank candidates by SNR discounted by local clutter and background ring fill
    // so isolated small balls aren't evicted by large moving body-edge blobs.
    for (let ci = 0; ci < cands.length; ci++) {
      const p = cands[ci];
      const cgx = Math.round(p.x) >> 4, cgy = Math.round(p.y) >> 4;
      let localFg = 0;
      const cy0 = cgy > 0 ? cgy - 1 : 0, cy1 = cgy + 1 < gy ? cgy + 1 : gy - 1;
      const cx0 = cgx > 0 ? cgx - 1 : 0, cx1 = cgx + 1 < gx ? cgx + 1 : gx - 1;
      for (let yy = cy0; yy <= cy1; yy++) {
        const cr = yy * gx;
        for (let xx = cx0; xx <= cx1; xx++) localFg += cellCnt[cr + xx];
      }
      p.isoFg = Math.max(0, localFg - (p.area >= 5 ? p.area : 0));
      p.rank = (p.snr / (1 + p.isoFg / 55 + p.ringFill * 3.8)) * (p.minor > 7.5 || p.area > 95 ? 0.35 : 1.0);
    }

    if (cands.length > 1) {
      cands.sort(cmpRankDesc);
      if (cands.length > policy.maxCandsPerFrame) cands.length = policy.maxCandsPerFrame;
    }
    return cands;
  }

  // Collect 8-connected components already marked (1=pos, 2=neg) in `this.mask`
  // inside [x0, x1) x [y0, y1), optionally tracking peak temporal novelty vs `ref`.
  _collectFollowBlobs(gray, ref, t, x0, y0, x1, y1) {
    const { w, mask, valBuf, queue, scale } = this;
    const maxArea = Math.max(30, (0.004 * scale * scale) | 0);
    const out = [];
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let x = x0; x < x1; x++) {
        const start = row + x;
        const group = mask[start];
        if (!group) continue;
        mask[start] = 0;
        queue[0] = start;
        let qLen = 1, sw = 0, sx = 0, sy = 0;
        let left = x, right = x, top = y, bottom = y;
        let peakVal = 0, peakGray = 0, peakNov = ref ? -255 : 0;
        for (let qi = 0; qi < qLen; qi++) {
          const q = queue[qi];
          if (qLen <= maxArea + 2) {
            const iy = (q / w) | 0, ix = q - iy * w;
            if (ix < left) left = ix;
            if (ix > right) right = ix;
            if (iy < top) top = iy;
            if (iy > bottom) bottom = iy;
            const v = valBuf[q];
            if (v > peakVal) peakVal = v;
            const gv = gray[q];
            if (gv > peakGray) peakGray = gv;
            if (ref) {
              const nd = group === 1 ? gv - ref[q] : ref[q] - gv;
              if (nd > peakNov) peakNov = nd;
            }
            sw += v; sx += v * ix; sy += v * iy;
          }
          const r0 = q - w;
          if (mask[r0 - 1] === group) { mask[r0 - 1] = 0; queue[qLen++] = r0 - 1; }
          if (mask[r0] === group) { mask[r0] = 0; queue[qLen++] = r0; }
          if (mask[r0 + 1] === group) { mask[r0 + 1] = 0; queue[qLen++] = r0 + 1; }
          if (mask[q - 1] === group) { mask[q - 1] = 0; queue[qLen++] = q - 1; }
          if (mask[q + 1] === group) { mask[q + 1] = 0; queue[qLen++] = q + 1; }
          const r2 = q + w;
          if (mask[r2 - 1] === group) { mask[r2 - 1] = 0; queue[qLen++] = r2 - 1; }
          if (mask[r2] === group) { mask[r2] = 0; queue[qLen++] = r2; }
          if (mask[r2 + 1] === group) { mask[r2 + 1] = 0; queue[qLen++] = r2 + 1; }
        }
        if (qLen < 1 || qLen > maxArea) continue;
        if (left === x0 || right === x1 - 1 || top === y0 || bottom === y1 - 1) continue;
        out.push({
          x: sx / sw,
          y: sy / sw,
          t,
          area: qLen,
          pol: group === 1 ? 1 : -1,
          meanDiff: sw / qLen,
          peakVal,
          peakGray,
          peakNov: ref ? peakNov : peakVal,
        });
      }
    }
    return out;
  }

  // Extract candidates inside a tight ROI comparing `gray` against clean pre-launch `bg`.
  extractFollowCandidates(gray, bg, t, cxPred, cyPred, box, ref = null) {
    const { w, h, mask, valBuf, policy } = this;
    const x0 = Math.max(1, Math.floor(cxPred - box));
    const y0 = Math.max(1, Math.floor(cyPred - box));
    const x1 = Math.min(w - 1, Math.ceil(cxPred + box));
    const y1 = Math.min(h - 1, Math.ceil(cyPred + box));
    this._lastBgFgFrac = 0;
    if (x1 <= x0 + 2 || y1 <= y0 + 2) return [];

    const thresh = Math.max(policy.flightFloor, Math.min(40, Math.round(3.8 * this.noise)));
    const areaBox = (x1 - x0) * (y1 - y0);
    let fg = 0;
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let i = row + x0; i < row + x1; i++) {
        const d = gray[i] - bg[i];
        if (d >= thresh) {
          mask[i] = 1;
          valBuf[i] = d;
          fg++;
        } else if (d <= -thresh && bg[i] > 95) {
          mask[i] = 2;
          valBuf[i] = -d;
          fg++;
        }
      }
    }
    this._lastBgFgFrac = fg / areaBox;
    if (fg === 0) return [];
    if (fg > 0.28 * areaBox) {
      for (let y = y0; y < y1; y++) mask.fill(0, y * w + x0, y * w + x1);
      return [];
    }
    return this._collectFollowBlobs(gray, ref, t, x0, y0, x1, y1);
  }

  // Extract candidates inside a tight ROI using signed 3-frame symmetric differencing
  // on `mid` against `(prev, next)`. Cancels static drift, AE shifts, and trailing ghosts.
  extractFollow3Candidates(prev, mid, next, t, cxPred, cyPred, box) {
    const { w, h, mask, valBuf, policy } = this;
    const x0 = Math.max(1, Math.floor(cxPred - box));
    const y0 = Math.max(1, Math.floor(cyPred - box));
    const x1 = Math.min(w - 1, Math.ceil(cxPred + box));
    const y1 = Math.min(h - 1, Math.ceil(cyPred + box));
    if (x1 <= x0 + 2 || y1 <= y0 + 2) return [];

    const thresh = Math.max(policy.flightFloor, Math.min(40, Math.round(3.8 * this.noise)));
    const areaBox = (x1 - x0) * (y1 - y0);
    let fg = 0;
    for (let y = y0; y < y1; y++) {
      const row = y * w;
      for (let i = row + x0; i < row + x1; i++) {
        const m = mid[i];
        const d1 = m - prev[i];
        if (d1 >= thresh) {
          const d2 = m - next[i];
          if (d2 >= thresh) {
            mask[i] = 1;
            valBuf[i] = d1 < d2 ? d1 : d2;
            fg++;
          }
        } else if (d1 <= -thresh && prev[i] + next[i] > 190) {
          const d2 = m - next[i];
          if (d2 <= -thresh) {
            mask[i] = 2;
            valBuf[i] = d1 > d2 ? -d1 : -d2;
            fg++;
          }
        }
      }
    }
    if (fg === 0) return [];
    if (fg > 0.24 * areaBox) {
      for (let y = y0; y < y1; y++) mask.fill(0, y * w + x0, y * w + x1);
      return [];
    }
    return this._collectFollowBlobs(mid, null, t, x0, y0, x1, y1);
  }

  // Backward-ray search from the first inlier into buffered pre-launch frames to
  // snap the exact ball origin (compact stationary extremum that vanished inside
  // a quiet ground surround).
  snapOrigin(chain, fit, currGray, minKeep = 4, { drift = false, crossing = false } = {}) {
    const { w, h, scale } = this;
    const p1 = chain[0];
    const vMag = hypot(fit.vx, fit.vy);
    if (vMag < 1e-3 || fit.vy >= 0) return null;
    const ux = fit.vx / vMag, uy = fit.vy / vMag;

    // For a weak launch, use nearby pre-impact snapshots: even small drift
    // moves a narrow highlight off the original sampling grid.
    const preSnap = this.findBg(p1.t - (crossing ? 0.10 : 0.24), p1.t - 0.08, p1.t - 0.90) ||
                    this.findBg(p1.t - 0.14, p1.t - 0.02, p1.t - 0.90);
    const pre2Snap = preSnap
      ? this.findBg(preSnap.t - (crossing ? 0.10 : 0.14), preSnap.t - 0.05, p1.t - 1.15)
      : null;

    const minY = 0.51 * h;
    const maxY = 0.955 * h;
    const maxD = Math.min(0.85 * h, (maxY - p1.y) / Math.max(0.25, -uy));
    // Also peek slightly ahead of p1 so a stray tee/club fragment right below the
    // ball at df=0 does not hide the true vanished ball just above it.
    const aheadD = chain.length >= 2 ? Math.min(28, 0.065 * scale, hypot(chain[1].x - p1.x, chain[1].y - p1.y) * 0.9) : 0;
    const minD = Math.max(-aheadD, (minY - p1.y) / Math.max(0.25, -uy));
    const rRing = Math.max(4, Math.round(0.015 * scale));
    // Under camera motion a distant patch of grass can also appear to vanish.
    // Keep the origin near the fitted ray and within one exposure plus jitter.
    const halfW = drift ? rRing : Math.max(8, Math.round(0.036 * scale));
    const rOut = Math.max(9, Math.round(0.044 * scale));
    const k1 = fit.k;
    const vanFloor = Math.max(16, Math.round(4.0 * this.noise));

    let bestDot = null;
    let bestPos = null;
    if (preSnap && maxD > minD + 2) {
      const pre = preSnap.buf;
      const pre2 = pre2Snap ? pre2Snap.buf : null;
      const post = currGray;
      const px = -uy, py = ux;
      const stepD = crossing ? 1 : (scale < 260 ? 2 : 3);
      const stepS = crossing ? 1 : 2;
      const pad = rOut + 2;
      const rOff = this._ringOff;
      const rw = rRing * w;
      rOff[0] = -rRing; rOff[1] = rRing; rOff[2] = -rw; rOff[3] = rw;
      rOff[4] = -rRing - rw; rOff[5] = rRing - rw; rOff[6] = -rRing + rw; rOff[7] = rRing + rw;
      const oOff = this._outOff;
      const orw = rOut * w;
      oOff[0] = -rOut; oOff[1] = rOut; oOff[2] = -orw; oOff[3] = orw;
      oOff[4] = -rOut - orw; oOff[5] = rOut - orw; oOff[6] = -rOut + orw; oOff[7] = rOut + orw;

      for (let d = minD; d <= maxD; d += stepD) {
        const dPos = d > 0 ? d : 0;
        const s1 = dPos / (vMag + k1 * dPos);
        if (s1 > (drift || crossing ? 1.5 * this.interval : 0.36)) break;
        const zInv = vMag / (vMag + k1 * dPos);
        const k0 = k1 / zInv;
        if (k0 > 55) break;

        const rx = p1.x - ux * d;
        const ry = p1.y - uy * d;
        if (ry < minY || ry > maxY) continue;
        if (rx < rRing + 3 || rx >= w - rRing - 3) continue;

        for (let off = -halfW; off <= halfW; off += stepS) {
          const ix = Math.round(rx + px * off);
          const iy = Math.round(ry + py * off);
          if (ix < rRing + 2 || ix >= w - rRing - 2 || iy < rRing + 2 || iy >= h - rRing - 2) continue;
          const idx = iy * w + ix;
          const van = pre[idx] - post[idx];
          const aVan = van < 0 ? -van : van;
          if (aVan < vanFloor) continue;

          if (pre2) {
            const st = pre[idx] - pre2[idx];
            if ((st < 0 ? -st : st) > Math.max(20, 0.42 * aVan)) continue;
          }

          const sign = van > 0 ? 1 : -1;
          const ctrPre = (pre[idx] * 2 + pre[idx - 1] + pre[idx + 1] + pre[idx - w] + pre[idx + w]) / 6;
          const ctrPost = (post[idx] * 2 + post[idx - 1] + post[idx + 1] + post[idx - w] + post[idx + w]) / 6;
          const ctrVan = (ctrPre - ctrPost) * sign;
          if (ctrVan < vanFloor) continue;

          let rimQuiet = 0, rimContrast = 0, ringSum = 0;
          const quietTol = Math.max(16, 0.50 * ctrVan);
          const conTol = Math.max(12, 0.42 * ctrVan);
          for (let j = 0; j < 8; j++) {
            const q = idx + rOff[j];
            const pv = pre[q];
            ringSum += pv;
            const rv = pv - post[q];
            if ((rv < 0 ? -rv : rv) < quietTol) rimQuiet++;
            if ((ctrPre - pv) * sign > conTol) rimContrast++;
          }
          if (rimQuiet < 5 || rimContrast < 4) continue;
          const ringMean = ringSum * 0.125;
          // Dark ball on ground only happens on bright surfaces; penalize dark-on-dark clubheads.
          if (sign < 0 && ringMean < 95) continue;

          // Wider 8-point outer ring checks that the surrounding mat/grass is stationary
          // (rejects a button/glove/clubhead embedded in a moving golfer's torso/arms).
          let outerQuiet = 6;
          if (ix >= pad && ix < w - pad && iy >= pad && iy < h - pad) {
            outerQuiet = 0;
            const outTol = Math.max(18, 0.45 * ctrVan);
            for (let j = 0; j < 8; j++) {
              const q = idx + oOff[j];
              const rv = pre[q] - post[q];
              if ((rv < 0 ? -rv : rv) < outTol) outerQuiet++;
            }
            if (outerQuiet < 5) continue;
          }

          const perpPen = (Math.abs(off) / halfW) * 2.0;
          const kPen = k0 > 32 ? (k0 - 32) * 0.08 : 0;
          const sPen = s1 > 0.18 ? (s1 - 0.18) * 7.0 : 0;
          const polBonus = sign > 0 ? 0.9 : (ringMean >= 120 ? -0.1 : -1.2 + (ringMean - 95) * 0.044);
          const sc =
            Math.min(ctrVan, 140) * 0.038 +
            rimContrast * 0.30 +
            rimQuiet * 0.20 +
            outerQuiet * 0.22 +
            polBonus -
            perpPen - kPen - sPen;
          if (!bestDot || sc > bestDot.score) {
            bestDot = { x: ix, y: iy, t: p1.t - s1, sign, ctrVan, rimQuiet, rimContrast, outerQuiet, score: sc, s1, k0 };
          }
          if (sign > 0 && rimContrast >= 7 && (!bestPos || sc > bestPos.score)) {
            bestPos = bestDot.x === ix && bestDot.y === iy && bestDot.sign === sign
              ? bestDot
              : { x: ix, y: iy, t: p1.t - s1, sign, ctrVan, rimQuiet, rimContrast, outerQuiet, score: sc, s1, k0 };
          }
        }
      }

      // Prefer a crisp bright vanished ball sitting just above a dark vanished blob
      // (a teed sunlit ball sits directly above its own cast shadow on bright grass).
      if (bestDot && bestDot.sign < 0 && bestPos &&
          bestDot.y > bestPos.y && bestDot.y - bestPos.y <= 0.06 * scale &&
          Math.abs(bestDot.x - bestPos.x) <= 0.06 * scale &&
          bestPos.score >= Math.max(7.0, bestDot.score - 1.5)) {
        bestDot = bestPos;
      }

      if (bestDot) {
        const bx = bestDot.x, by = bestDot.y, sign = bestDot.sign;
        let sw = 0, sx = 0, sy = 0;
        const th = Math.max(10, bestDot.ctrVan * 0.35);
        for (let dy = -4; dy <= 4; dy++) {
          const yy = by + dy;
          if (yy < 1 || yy >= h - 1) continue;
          const row = yy * w;
          for (let dx = -4; dx <= 4; dx++) {
            const xx = bx + dx;
            if (xx < 1 || xx >= w - 1) continue;
            const v = (pre[row + xx] - post[row + xx]) * sign;
            if (v >= th) { sw += v; sx += v * xx; sy += v * yy; }
          }
        }
        if (sw > 0) { bestDot.x = sx / sw; bestDot.y = sy / sw; }
        const dRef = (p1.x - bestDot.x) * ux + (p1.y - bestDot.y) * uy;
        bestDot.s1 = clamp(dRef > 0 ? dRef / (vMag + k1 * dRef) : 0.005, 0.004, 0.38);
        bestDot.t = p1.t - bestDot.s1;
      }
    }

    let fallback = null;
    const targetY = clamp(p1.y + 0.06 * h, 0.62 * h, 0.80 * h);
    const dFb = clamp((targetY - p1.y) / Math.max(0.25, -uy), 0, maxD);
    const sFb = dFb > 0 ? dFb / (vMag + k1 * dFb) : 0.005;
    if (dFb >= 0 && sFb <= 0.25) {
      fallback = {
        x: clamp(p1.x - ux * dFb, 2, w - 3),
        y: clamp(p1.y - uy * dFb, 2, h - 3),
        t: p1.t - clamp(sFb, 0.004, 0.25),
        score: 0,
        ctrVan: 0,
        outerQuiet: 0,
        sign: 0,
        s1: sFb,
      };
    }

    const origin = bestDot && bestDot.score >= 3.2 ? bestDot : fallback;
    if (!origin) return null;

    // If the snapped vanished ball sits ahead of a stray df=0 fragment, drop points behind it.
    let dropBefore = 0;
    if (bestDot && bestDot.score >= 3.2) {
      while (dropBefore < chain.length - minKeep) {
        const cp = chain[dropBefore];
        const proj = (cp.x - origin.x) * ux + (cp.y - origin.y) * uy;
        if (proj < Math.max(3, 0.008 * scale)) dropBefore++;
        else break;
      }
      // If the snapped dot is still ahead of chain[dropBefore], reject this origin snap
      // rather than shrinking the track below `minKeep`.
      const lead = chain[dropBefore];
      if (((lead.x - origin.x) * ux + (lead.y - origin.y) * uy) < Math.max(1.5, 0.004 * scale)) {
        return null;
      }
    }
    const useChain = dropBefore > 0 ? chain.slice(dropBefore) : chain;
    const firstP = useChain[0];
    if (dropBefore > 0) {
      const dRef = (firstP.x - origin.x) * ux + (firstP.y - origin.y) * uy;
      origin.s1 = clamp(dRef > 0 ? dRef / (vMag + k1 * dRef) : 0.005, 0.004, 0.38);
      origin.t = firstP.t - origin.s1;
    }

    const model = fitLaunchFromOrigin(origin, useChain, this.interval);
    if (!model || model.vy >= 0 || model.k > 42) return null;
    const rms = Math.sqrt(model.err / useChain.length);
    origin.t = Math.min(model.start, firstP.t - 0.003);
    const trackBg = this.findBg(origin.t - 0.22, origin.t - 0.04, origin.t - 1.2) || preSnap;
    return {
      origin,
      model,
      rms,
      dropBefore,
      verifiedStatic: Boolean(pre2Snap),
      vanished: bestDot && bestDot.score >= 3.2 ? bestDot.score : 0,
      rimContrast: bestDot && bestDot.score >= 3.2 ? bestDot.rimContrast : 0,
      bg: trackBg ? trackBg.buf : null,
    };
  }

  // At low frame rates a ball can disappear in the grass and reappear with
  // reversed contrast over trees or sky. Require two observations on each
  // side of the gap, then independently verify a stationary ball left the tee.
  recoverCrossing(chain, fitChain, fit, gray) {
    let crossing = false;
    for (let i = 1; i < chain.length; i++) {
      const a = chain[i - 1], b = chain[i];
      const gap = b.t - a.t;
      if (gap > this.policy.maxGap) return null;
      if (i < 2 || i > chain.length - 2 || gap < 1.65 * this.interval) continue;
      // The light/dark reversal must agree with the change in the surroundings.
      const change = (a.ringBg - b.ringBg) * b.pol;
      if (a.hasBg && b.hasBg && a.pol !== b.pol && change >= 32) crossing = true;
    }
    if (!crossing) return null;
    const snap = this.snapOrigin(fitChain, fit, gray, fitChain.length, { crossing: true });
    if (!snap?.verifiedStatic || !snap.vanished || snap.rimContrast < 7 ||
        snap.origin.ctrVan < 22 || chain[0].t - snap.origin.t > 1.5 * this.interval) return null;
    const { vx, vy, k } = snap.model;
    if (k < 2 || k > 32 || -vy < this.policy.minLaunchVy * this.scale ||
        hypot(vx, vy) < this.policy.minLaunchSpeed * this.scale || snap.rms > 0.007 * this.scale) return null;
    return snap;
  }

  // Pair/triplet-seeded perspective-deceleration RANSAC over the rolling window.
  searchTrajectory(currGray, tNow, isFlush = false, drift = false) {
    const { scale, h, policy } = this;
    const frames = drift ? this.driftFrames : this.frames;
    const nFrames = frames.length;
    if (nFrames < 3) return false;

    const newest = frames[nFrames - 1];
    if (!newest.cands.length) return false;

    if (!drift && !isFlush && this.interval < 0.012 && (this.ransacTick++ & 1)) return false;

    const sparse = this.interval > 0.022;
    const minHits = drift ? DRIFT_MIN_HITS : (isFlush ? 3 : (sparse ? 4 : 5));
    const minSpan = isFlush ? 0.065 : policy.minSpan;
    const minPairDt = Math.max(0.06, 2.0 * this.interval);
    const maxPairDt = 0.46;
    const minPairRise = Math.max(14, 0.06 * scale);
    const perpTol = Math.max(3.6, 0.013 * scale);
    const sideLitR = Math.max(5.5, 0.016 * scale);
    const sideLitR2 = sideLitR * sideLitR;
    const maxFragSpan = 0.25 * scale;
    const invQPos = 1 / Math.max(3.5, 0.012 * scale);

    const aStride = nFrames > 44 ? 2 : 1;
    const maxCIso = Math.max(120, 0.0014 * scale * scale);
    const maxAIso = Math.max(260, 0.0032 * scale * scale);
    const cCap = sparse ? 28 : 22;
    const cList = this._cList;
    cList.length = 0;
    for (let k = 0; k < newest.cands.length && cList.length < cCap; k++) {
      const cc = newest.cands[k];
      if (cc.ringFill <= 0.56 && cc.isoFg <= maxCIso && (!cc.hasBg || cc.bgDiff >= 0)) cList.push(cc);
    }
    let bestHyp = null, recovered = null;
    const seen = this._seen;
    seen.clear();
    const nearRay = this._nearRay;
    const slots = this._slots;
    const pool = this._pool;
    const avail = this._avail;
    const cluster = this._cluster;
    const chain = this._chain;
    const hits = this._hits;
    const ringFills = this._ringFills;
    const upperRingFills = this._upperRingFills;
    const allIso = this._allIso;
    const upperIso = this._upperIso;
    const bgDiffs = this._bgDiffs;
    const fit0Buf = this._fit0;
    const fitBuf = this._fit;

    for (let ai = nFrames - 3; ai >= 0; ai -= aStride) {
      const fa = frames[ai];
      const dtAC = newest.t - fa.t;
      if (dtAC < minPairDt) continue;
      if (dtAC > maxPairDt) break;
      const aList = fa.cands;
      const aMax = Math.min(aList.length, sparse ? 22 : 18);
      const minD = 0.25 * scale * dtAC;
      const maxD = 11.0 * scale * dtAC;
      const minDist2 = minD * minD;
      const maxDist2 = maxD * maxD;

      for (let ci = 0; ci < cList.length; ci++) {
        const c = cList[ci];
        for (let aj = 0; aj < aMax; aj++) {
          const a = aList[aj];
          if (a.isoFg > maxAIso || a.y < 0.25 * h) continue;
          const dy = a.y - c.y;
          if (dy < minPairRise) continue;
          const dx = c.x - a.x;
          if (Math.abs(dx) > 1.38 * dy) continue;
          if (a.pol < 0 && c.pol > 0) continue;

          const dist2 = dx * dx + dy * dy;
          if (dist2 < minDist2 || dist2 > maxDist2) continue;
          const distAC = Math.sqrt(dist2);
          const invDistAC = 1 / distAC;
          const ux = dx * invDistAC;
          const uy = -dy * invDistAC;

          if (a.major > 2.2 * a.minor && a.major >= 8 && Math.abs(a.sinA * ux - a.cosA * uy) > 0.42) continue;
          if (c.major > 2.2 * c.minor && c.major >= 8 && Math.abs(c.sinA * ux - c.cosA * uy) > 0.42) continue;

          const qAng = Math.round(Math.atan2(dx, dy) * 32);
          const qPos = Math.round((a.x + (a.y - 0.5 * h) * (dx / dy)) * invQPos);
          const key = (qAng * 1024 + qPos) * 4 + (c.pol > 0 ? 2 : 0) + (c.ringFill <= 0.36 ? 1 : 0);
          if (seen.has(key)) continue;

          const px = -uy, py = ux;
          const tol = dtAC > 0.30 ? perpTol * 1.4 : perpTol;
          nearRay.length = 0;
          let prevMaxR = 0;

          if (!sparse) {
            nearRay.push(a);
            let prevPol = a.pol;
            for (let fi = ai + 1; fi < nFrames - 1; fi++) {
              const fc = frames[fi].cands;
              let bestB = null, bestCost = Infinity, bestR = 0;
              for (let bi = 0; bi < fc.length; bi++) {
                const b = fc[bi];
                if (b.ringFill > 0.68 && b.isoFg > 0) continue;
                const bdx = b.x - a.x, bdy = b.y - a.y;
                const r = bdx * ux + bdy * uy;
                if (r <= prevMaxR + 0.5 || r >= distAC - 0.5) continue;
                const perp = Math.abs(bdx * px + bdy * py);
                const bTol = tol + (b.major > 16 ? 0.008 * scale : 0);
                if (perp > bTol) continue;
                if (b.major > 2.4 * b.minor && b.major >= 9 && Math.abs(b.sinA * ux - b.cosA * uy) > 0.45) continue;
                const polPen = b.pol !== prevPol ? (prevPol < 0 ? 3.5 : 0.8) : 0;
                const cost = perp + b.ringFill * 3.0 + polPen - Math.min(b.snr, 60) * 0.025;
                if (cost < bestCost) { bestCost = cost; bestB = b; bestR = r; }
              }
              if (bestB) {
                nearRay.push(bestB);
                prevMaxR = bestR;
                prevPol = bestB.pol;
              }
            }
            nearRay.push(c);
          } else {
            // Fast allocation-free pre-count of intermediate frames hitting the ray.
            const slotCount = nFrames - ai;
            const fastTol = tol + 4.0;
            let quickHits = 0;
            for (let si = 1; si < slotCount - 1; si++) {
              const fc = frames[ai + si].cands;
              for (let bi = 0; bi < fc.length; bi++) {
                const b = fc[bi];
                const bdx = b.x - a.x, bdy = b.y - a.y;
                const r = bdx * ux + bdy * uy;
                if (r <= 0.5 || r >= distAC - 0.5) continue;
                const perp = bdx * px + bdy * py;
                if (perp >= -fastTol && perp <= fastTol) { quickHits++; break; }
              }
            }
            if (quickHits < minHits - 2) continue;

            // On sparse (<=40fps) frames, a fast ball can split into 2-4 collinear
            // sub-dots along the ray (fragmented streak or averaged sub-exposures).
            const rayFragCap = Math.min(maxFragSpan, Math.max(10, (distAC / Math.max(1, slotCount - 1)) * 1.9));
            while (slots.length < slotCount) slots.push([]);
            let poolTop = 0;
            const rMin = -0.08 * scale, rMax = distAC + 0.08 * scale;
            let hitSlots = 0;
            for (let si = 0; si < slotCount; si++) {
              const fc = frames[ai + si].cands;
              const list = slots[si];
              list.length = 0;
              for (let bi = 0; bi < fc.length; bi++) {
                const b = fc[bi];
                if (b.ringFill > 0.68 && b.isoFg > 0) continue;
                const bdx = b.x - a.x, bdy = b.y - a.y;
                const r = bdx * ux + bdy * uy;
                if (r < rMin || r > rMax) continue;
                if (si > 0 && si < slotCount - 1 && (r <= 0.5 || r >= distAC - 0.5)) continue;
                const perp = Math.abs(bdx * px + bdy * py);
                const bTol = tol + (b.major > 16 ? 0.008 * scale : 0);
                if (perp > bTol) continue;
                if (b.major > 2.4 * b.minor && b.major >= 9 && Math.abs(b.sinA * ux - b.cosA * uy) > 0.45) continue;
                let rec;
                if (poolTop < pool.length) rec = pool[poolTop++];
                else { rec = { p: null, _r: 0, along: 0, perp: 0 }; pool[poolTop++] = rec; }
                rec.p = b; rec._r = r; rec.perp = perp;
                list.push(rec);
              }
              if (list.length) {
                if (list.length > 1) list.sort(cmpByR);
                hitSlots++;
              }
            }
            if (hitSlots < minHits) continue;
            let prevPol = a.pol;
            let hasPrev = false;
            for (let si = 0; si < slotCount; si++) {
              const list = slots[si];
              if (!list.length) continue;
              let nextR = distAC + 0.08 * scale;
              for (let ni = si + 1; ni < slotCount; ni++) {
                const nList = slots[ni];
                if (nList.length) {
                  for (let k = 0; k < nList.length; k++) {
                    if (!hasPrev || nList[k]._r > prevMaxR + 2) { nextR = nList[k]._r; break; }
                  }
                  break;
                }
              }
              avail.length = 0;
              for (let k = 0; k < list.length; k++) {
                const it = list[k];
                if (si === 0 && it.p !== a && (it._r < -0.5 || it._r > Math.min(rayFragCap, nextR - 2))) continue;
                if (si > 0 && hasPrev && it._r <= prevMaxR + 1.0) continue;
                if (si < slotCount - 1 && it._r >= nextR - 1.0) continue;
                avail.push(it);
              }
              if (!avail.length) continue;
              let seed = avail[0];
              if (si === 0) {
                for (let k = 0; k < avail.length; k++) if (avail[k].p === a) { seed = avail[k]; break; }
              } else if (si === slotCount - 1) {
                seed = avail[avail.length - 1];
                for (let k = 0; k < avail.length; k++) if (avail[k].p === c) { seed = avail[k]; break; }
              } else if (avail.length > 1) {
                let bestC = Infinity;
                for (let k = 0; k < avail.length; k++) {
                  const z = avail[k];
                  const pp = z.p.pol !== prevPol ? (prevPol < 0 ? 4.0 : 0.8) : 0;
                  const cc = z.perp + pp + z.p.ringFill * 2.5 - Math.min(z.p.snr, 60) * 0.02;
                  if (cc < bestC) { bestC = cc; seed = z; }
                }
              }
              cluster.length = 0;
              cluster.push(seed);
              const sPol = seed.p.pol;
              const sArea = seed.p.area;
              for (let k = 0; k < avail.length && cluster.length < 4; k++) {
                const z = avail[k];
                if (z === seed) continue;
                const dr = z._r - seed._r;
                if (Math.abs(dr) > rayFragCap || Math.abs(z.perp - seed.perp) > 3.5) continue;
                if (z.p.ringFill > 0.56 && z.p.ringFill > seed.p.ringFill + 0.30 && z.p.isoFg > 0) continue;
                // Allow a bright->dark sky transition inside a single exposure, while
                // skipping the adjacent opposite-polarity crescent of a side-lit ball.
                if (z.p.pol !== sPol) {
                  const sdx = z.p.x - seed.p.x, sdy = z.p.y - seed.p.y;
                  if (sdx * sdx + sdy * sdy <= sideLitR2) continue;
                  if ((dr > 0 && sPol < 0 && z.p.pol > 0) || (dr < 0 && z.p.pol < 0 && sPol > 0)) continue;
                  const darkP = z.p.pol < 0 ? z.p : seed.p;
                  if (darkP.ringBg < 140 || darkP.ringFill > 0.45) continue;
                }
                if (z.p.area > sArea * 4.0 + 6 || sArea > z.p.area * 4.0 + 6) continue;
                cluster.push(z);
              }
              const merged = mergeCluster(cluster);
              nearRay.push(merged);
              let cMaxR = seed._r;
              for (let k = 0; k < cluster.length; k++) if (cluster[k]._r > cMaxR) cMaxR = cluster[k]._r;
              prevMaxR = cMaxR;
              prevPol = merged.pol;
              hasPrev = true;
            }
          }

          if (nearRay.length < minHits) continue;
          seen.add(key);

          // Closed-form shift-invariant hyperbolic k from (first, mid, last) of nearRay.
          const nr0 = nearRay[0], nrM = nearRay[nearRay.length >> 1], nrL = nearRay[nearRay.length - 1];
          const dr2 = (nrM.x - nr0.x) * ux + (nrM.y - nr0.y) * uy;
          const dr3 = (nrL.x - nr0.x) * ux + (nrL.y - nr0.y) * uy;
          const dt2 = nrM.t - nr0.t;
          const dt3 = nrL.t - nr0.t;
          if (dr2 <= 1 || dr3 <= dr2 + 1 || dt2 <= 0 || dt3 <= dt2) continue;
          const kRaw = (dr2 / dt2 - dr3 / dt3) / (dr3 - dr2);
          if (kRaw < (sparse ? -3.0 : -1.5) || kRaw > 50) continue;

          const fit0 = fitShiftInvariant(nearRay, 0, 40, fit0Buf);
          if (!fit0 || fit0.vy >= 0) continue;

          // Gather all consistent inliers across the rolling window (including slightly before `a`).
          chain.length = 0;
          const v0Mag = Math.sqrt(fit0.vx * fit0.vx + fit0.vy * fit0.vy);
          const gate = Math.max(3.6, policy.gateFrac * scale);
          const searchStart = Math.max(0, ai - Math.min(14, Math.round(0.20 / Math.max(0.008, this.interval))));
          for (let fi = searchStart; fi < nFrames; fi++) {
            const ft = frames[fi].t;
            const tau = ft - fit0.tRef;
            const denom = 1 + fit0.k * tau;
            if (denom <= 0.16) continue;
            const u = tau / denom;
            const ex = fit0.ox + fit0.vx * u;
            const ey = fit0.oy + fit0.vy * u;
            if (ex < -10 || ex > this.w + 10 || ey < -10 || ey > this.h + 10) continue;
            const localSpeed = v0Mag / (denom * denom);
            const localStep = localSpeed * this.interval;
            const gravTol = tau > 0.25 ? Math.min(0.025 * scale, (tau - 0.25) * 0.06 * scale) : 0;
            const fc = frames[fi].cands;
            const wantPol = chain.length ? chain[chain.length - 1].pol : nr0.pol;
            let picked = null;

            if (!sparse) {
              const g = gate + Math.min(0.032 * scale, 0.12 * localStep);
              const g2 = g * g;
              let bestD = Infinity;
              for (let bi = 0; bi < fc.length; bi++) {
                const p = fc[bi];
                const rx = p.x - ex, ry = p.y - ey;
                const ryEff = ry > 0 ? Math.max(0, ry - gravTol) : ry;
                const d2 = rx * rx + ryEff * ryEff;
                if (d2 > g2) continue;
                if (p.major > 2.4 * p.minor && p.major >= 9 && Math.abs(p.sinA * ux - p.cosA * uy) > 0.45) continue;
                const polAdj = (wantPol < 0 && p.pol > 0) ? sideLitR * 0.7 : 0;
                const d = Math.sqrt(d2);
                if (d + polAdj < bestD) { bestD = d + polAdj; picked = p; }
              }
            } else {
              // Anisotropic gate for sparse frames: tight perpendicular to ray, wide along
              // the single-exposure travel span to capture fragmented/twin streak sub-dots.
              const gPerp = gate + 1.0 + gravTol;
              const gAlong = Math.max(gPerp * 1.4, Math.min(0.20 * scale, 0.58 * localStep));
              hits.length = 0;
              let hitPoolTop = 0;
              for (let bi = 0; bi < fc.length; bi++) {
                const p = fc[bi];
                if (p.ringFill > 0.68 && p.isoFg > 0) continue;
                const rx = p.x - ex, ry = p.y - ey;
                const along = rx * ux + ry * uy;
                if (along < -gAlong || along > gAlong) continue;
                const perp = Math.abs(rx * px + ry * py);
                if (perp > gPerp + (p.major > 16 ? 0.008 * scale : 0)) continue;
                if (p.major > 2.4 * p.minor && p.major >= 9 && Math.abs(p.sinA * ux - p.cosA * uy) > 0.45) continue;
                let rec;
                if (hitPoolTop < pool.length) rec = pool[hitPoolTop++];
                else { rec = { p: null, _r: 0, along: 0, perp: 0 }; pool[hitPoolTop++] = rec; }
                rec.p = p; rec._r = (p.x - a.x) * ux + (p.y - a.y) * uy; rec.along = along; rec.perp = perp;
                hits.push(rec);
              }
              if (hits.length === 1) {
                picked = hits[0].p;
              } else if (hits.length > 1) {
                hits.sort(cmpByR);
                // Pick anchor closest to predicted (ex, ey), preferring consistent polarity.
                let seed = hits[0], bestC = Infinity;
                for (let k = 0; k < hits.length; k++) {
                  const z = hits[k];
                  const polAdj = (z.p.pol !== wantPol) ? (wantPol < 0 ? 12.0 : 1.5) : 0;
                  const cc = z.perp * 2.0 + Math.abs(z.along) * 0.35 + polAdj;
                  if (cc < bestC) { bestC = cc; seed = z; }
                }
                cluster.length = 0;
                cluster.push(seed);
                const maxSpan = Math.min(maxFragSpan, Math.max(8, 0.95 * localStep));
                for (let k = 0; k < hits.length && cluster.length < 4; k++) {
                  const z = hits[k];
                  if (z === seed) continue;
                  const dr = z._r - seed._r;
                  if (Math.abs(dr) > maxSpan || Math.abs(z.perp - seed.perp) > 3.5) continue;
                  if (z.p.ringFill > 0.56 && z.p.ringFill > seed.p.ringFill + 0.30 && z.p.isoFg > 0) continue;
                  if (z.p.pol !== seed.p.pol) {
                    const sdx = z.p.x - seed.p.x, sdy = z.p.y - seed.p.y;
                    if (sdx * sdx + sdy * sdy <= sideLitR2) continue;
                    if ((dr > 0 && seed.p.pol < 0 && z.p.pol > 0) || (dr < 0 && z.p.pol < 0 && seed.p.pol > 0)) continue;
                    const darkP = z.p.pol < 0 ? z.p : seed.p;
                    if (darkP.ringBg < 140 || darkP.ringFill > 0.45) continue;
                  }
                  if (z.p.area > seed.p.area * 4.0 + 6 || seed.p.area > z.p.area * 4.0 + 6) continue;
                  cluster.push(z);
                }
                picked = mergeCluster(cluster);
              }
            }

            if (picked) {
              if (chain.length && picked.t - chain[0].t > 0.52) break;
              if (!chain.length || ((picked.x - chain[chain.length - 1].x) * ux + (picked.y - chain[chain.length - 1].y) * uy) >= 0.4) {
                chain.push(picked);
              }
            }
          }

          // Trim a stray giant dark clubhead/shadow or tiny pre-launch tee fragment prepended to the ball.
          while (chain.length > minHits && (
            (chain[0].pol < 0 && (
              chain[0].area > chain[1].area * 4 + 45 ||
              (chain[1].pol > 0 && (chain[0].area > 60 || chain[0].major > 25))
            )) ||
            (chain[0].area * 2.4 + 4 < chain[1].area && chain[0].t - chain[1].t < 0)
          )) {
            chain.shift();
          }
          if (chain.length < minHits) continue;
          const first = chain[0], last = chain[chain.length - 1];
          const span = last.t - first.t;
          if (span < minSpan) continue;
          const rise = first.y - last.y;
          const tdx = last.x - first.x;
          const travel = Math.sqrt(tdx * tdx + rise * rise);
          if (rise < policy.minRiseFrac * scale * 0.55 && travel < policy.minRiseFrac * scale * 0.85) continue;

          // Fit on the straight ballistic launch window (first <= 0.36s avoids penalizing late gravity arc).
          let fitEnd = chain.length;
          while (fitEnd > minHits && chain[fitEnd - 1].t - first.t > 0.36) fitEnd--;
          let fitChain = chain;
          if (fitEnd !== chain.length) {
            avail.length = fitEnd;
            for (let i = 0; i < fitEnd; i++) avail[i] = chain[i];
            fitChain = avail;
          }
          const fit = fitShiftInvariant(fitChain, 0, 38, fitBuf);
          if (!fit || fit.vy >= 0) continue;
          // Separate perpendicular ray error (tight even under heavy motion blur) from
          // along-track residual. Grant modest along-track exposure slack only when a
          // sparse chain actually exhibits merged sub-exposures or elongated streaks,
          // so crisp sharp dots must stay strictly on the hyperbolic timing curve.
          let hasMergedOrStreak = false;
          for (let i = 0; i < fitChain.length; i++) {
            const p = fitChain[i];
            if (p.merged > 1 || (p.major > 2.3 * p.minor && p.major >= 12)) { hasMergedOrStreak = true; break; }
          }
          let perpErr = 0, effErr = 0;
          const fMag = Math.max(1e-3, Math.sqrt(fit.vx * fit.vx + fit.vy * fit.vy));
          const fux = fit.vx / fMag, fuy = fit.vy / fMag;
          const fpx = -fuy, fpy = fux;
          for (let i = 0; i < fitChain.length; i++) {
            const p = fitChain[i];
            const tau = p.t - fit.tRef;
            const denom = 1 + fit.k * tau;
            const u = tau / denom;
            const rx = p.x - (fit.ox + fit.vx * u);
            const ry = p.y - (fit.oy + fit.vy * u);
            const dp = rx * fpx + ry * fpy;
            let da = Math.abs(rx * fux + ry * fuy);
            if (sparse && hasMergedOrStreak) {
              const lStep = (fMag / (denom * denom)) * this.interval;
              const slack = Math.min(0.038 * scale, 0.12 * lStep);
              da = da > slack ? da - slack : 0;
            }
            perpErr += dp * dp;
            effErr += dp * dp + da * da;
          }
          const normRms = Math.sqrt(effErr / fitChain.length) / scale;
          const perpRms = Math.sqrt(perpErr / fitChain.length) / scale;
          if (normRms > Math.max(sparse ? 0.011 : 0.0085, 2.4 / scale)) continue;
          if (perpRms > Math.max(0.0044, 1.4 / scale)) continue;

          let badFlips = 0, posCount = 0, upperDarkLowBg = 0, upperCount = 0, bgAvail = 0, bgOk = 0;
          let darkEll = 0, horizDark = 0;
          let sumSnr = 0, sumMinor = 0;
          ringFills.length = upperRingFills.length = allIso.length = upperIso.length = bgDiffs.length = 0;
          const halfIdx = chain.length >> 1;
          const bgOkFloor = sparse ? 4 : 5;
          for (let i = 0; i < chain.length; i++) {
            const p = chain[i];
            sumSnr += Math.min(p.snr, 100);
            sumMinor += p.minor;
            if (p.pol > 0 || p.hadPos) posCount++;
            else if (p.area >= 4 && !(p.merged > 1)) {
              darkEll++;
              if (p.major >= 1.55 * p.minor && Math.abs(p.sinA) < 0.35 && Math.abs(p.sinA * ux - p.cosA * uy) > 0.55) {
                horizDark++;
              }
            }
            if (i >= halfIdx) {
              upperCount++;
              if (p.pol < 0 && !p.hadPos && p.ringBg < 105) upperDarkLowBg++;
            }
            if (i > 0 && chain[i - 1].pol < 0 && p.pol > 0) badFlips++;
            if (p.hasBg) {
              bgAvail++;
              bgDiffs.push(p.bgDiff);
              if (p.bgDiff >= bgOkFloor) bgOk++;
            }
            ringFills.push(p.ringFill);
            allIso.push(p.isoFg);
            if (i >= halfIdx) {
              upperRingFills.push(p.ringFill);
              upperIso.push(p.isoFg);
            }
          }
          if (badFlips > (chain.length >= (sparse ? 5 : 8) ? 1 : 0)) continue;
          // Reject ground-projected ball shadows: dark, horizontally foreshortened ellipses
          // whose major axis runs across (not along) the upward flight ray below the horizon.
          if (posCount <= 1 && last.pol < 0 && last.y > 0.46 * h && darkEll >= (sparse ? 2 : 3) && horizDark * 2 >= darkEll) continue;
          if (bgAvail >= 3 && (bgOk / bgAvail < 0.72 || medianInPlace(bgDiffs) < (sparse ? 6 : 9))) continue;

          const medUpperRing = medianInPlace(upperRingFills);
          const medRing = medianInPlace(ringFills);
          const medUpperIso = medianInPlace(upperIso);
          const medAllIso = medianInPlace(allIso);
          if (medUpperRing > 0.36) continue;
          if (medUpperIso > Math.max(120, 0.0014 * scale * scale)) continue;

          // An all-dark chain remaining against a dark/mid background in its upper half
          // is a clubhead/divot/limb rather than a ball silhouetted against sky.
          if (posCount === 0 && upperDarkLowBg > upperCount * 0.5) continue;

          const expectedFrames = Math.max(chain.length, Math.round(span / Math.max(0.008, this.interval)) + 1);
          const density = chain.length / expectedFrames;
          if (!bestHyp && sparse && !isFlush && !drift && chain.length >= 5 && density >= 0.5 &&
              span >= 0.20 && rise >= 0.25 * scale && normRms < 0.006 && perpRms < 0.003 &&
              medUpperIso === 0 && sumSnr >= 14 * chain.length && first.area <= 32 && last.area <= 16) {
            const snap = this.recoverCrossing(chain, fitChain, fit, currGray);
            if (snap && (!recovered || snap.rms < recovered.snapped.rms)) {
              recovered = { chain: chain.slice(), snapped: snap };
            }
          }
          if (density < policy.minDensity) continue;

          const growRatio = (last.area + 4) / (first.area + 4);
          if (growRatio > 2.2 && last.area > 16) continue;

          const meanSnr = sumSnr / chain.length;
          if (meanSnr < 17 && chain.length <= 5) continue;
          const meanMinor = sumMinor / chain.length;
          const isoDenom = Math.max(160, 0.001 * scale * scale);
          const isoNorm = medUpperIso / isoDenom;
          const allIsoNorm = medAllIso / isoDenom;
          const shrinkBonus = first.area > last.area * 1.4 ? 0.8 : (growRatio > 1.25 ? -(growRatio - 1.25) * 2.0 : 0);
          const isolatedDarkSky = posCount === 0 && medUpperRing <= 0.12 && isoNorm <= 0.08;
          const polBonus = (posCount >= 2 ? 1.0 : (posCount === 1 ? 0.3 : (isolatedDarkSky ? -0.2 : -1.2))) - badFlips * 1.5;
          const effHits = sparse ? fitChain.length * 1.40 + Math.min(3, chain.length - fitChain.length) * 0.25
                                 : (this.interval < 0.012 ? chain.length * 0.55 : chain.length * 0.85);
          const kTerm = fit.k >= 1.5 && fit.k <= 30 ? 0.7 : (fit.k > 30 ? -(fit.k - 30) * 0.45 : -0.6);
          const lowSnrPen = meanSnr < 22 ? (22 - meanSnr) * 0.28 : 0;

          const preScore =
            Math.min(effHits, 11) * 0.55 +
            Math.min(span, 0.40) * 6.0 +
            (density - 0.62) * 5.8 +
            Math.min(rise / scale, 0.65) * 3.0 +
            Math.min(Math.log1p(meanSnr), 4.8) * 0.55 +
            shrinkBonus +
            polBonus -
            lowSnrPen -
            normRms * (sparse ? 520 : 660) -
            perpRms * 580 -
            (medUpperIso === 0 && last.area <= 20 ? medUpperRing * 4.5 : medUpperRing * 9.0) -
            medRing * 2.5 -
            isoNorm * 4.0 -
            Math.min(allIsoNorm, 2.0) * 2.5 -
            (meanMinor / scale) * 20 +
            kTerm;

          if (preScore < policy.confirmScore - 10.8) continue;

          const snapped = this.snapOrigin(fitChain, fit, currGray, minHits, { drift });
          if (!snapped) continue;
          const keptFirst = snapped.dropBefore > 0 ? chain[snapped.dropBefore] : first;
          if (chain.length - snapped.dropBefore < minHits || last.t - keptFirst.t < minSpan) continue;
          if (snapped.origin.s1 > 0.28) continue;
          // A merged launch streak or a guessed origin is too ambiguous during a pan.
          if (drift && (!snapped.verifiedStatic || !snapped.vanished || keptFirst.merged > 1 ||
                        keptFirst.t - snapped.origin.t > 1.5 * this.interval)) continue;
          const totalRise = snapped.origin.y - last.y;
          if (totalRise < policy.minRiseFrac * scale) continue;

          const vLaunch = hypot(snapped.model.vx, snapped.model.vy) / scale;
          const vyLaunch = -snapped.model.vy / scale;
          if (vLaunch < policy.minLaunchSpeed || vyLaunch < policy.minLaunchVy) continue;
          const launchRms = snapped.rms / scale;
          const maxLaunchRms = sparse ? Math.max(0.014, 2.8 / scale) : Math.max(0.0085, 2.2 / scale);
          if (launchRms > maxLaunchRms) continue;

          const rimBonus = snapped.vanished > 0 ? (snapped.rimContrast - 5) * 0.7 : 0;
          const staticPen = snapped.vanished > 0 && !snapped.verifiedStatic ? 2.2 : 0;
          const vanBonus = snapped.vanished > 0 ? Math.min(4.6, 1.2 + snapped.vanished * 0.34) + rimBonus - staticPen : -3.2;
          const speedBonus = Math.min(Math.log(vLaunch), 2.8) * 0.9;
          const k0Pen = (snapped.model.k > 32 ? (snapped.model.k - 32) * 0.45 : 0) + (snapped.model.k <= 2 && vLaunch < 3.1 ? 4.0 : 0);
          const keptRise = keptFirst.y - last.y;
          const extrapPen = keptRise < 0.16 * scale && totalRise > 2.8 * Math.max(1, keptRise) ? 2.2 : 0;
          const dropPen = snapped.dropBefore * 0.65;
          const totalScore =
            preScore +
            vanBonus +
            speedBonus +
            Math.min(totalRise / scale, 0.80) * 1.8 -
            launchRms * (sparse ? 280 : 340) -
            k0Pen -
            extrapPen -
            dropPen -
            (snapped.origin.s1 > 0.20 ? (snapped.origin.s1 - 0.20) * 8.0 : 0);

          if (totalScore >= policy.confirmScore && (!bestHyp || totalScore > bestHyp.score)) {
            bestHyp = { score: totalScore, chain: chain.slice(snapped.dropBefore), snapped };
          }
        }
      }
    }

    // A conventional match always takes priority over a gap recovery.
    bestHyp ??= recovered;
    if (!bestHyp) return false;

    const { chain: bestChain, snapped } = bestHyp;
    this.phase = 'tracking';
    this.confirmedAt = tNow;
    this.origin = { x: snapped.origin.x, y: snapped.origin.y, t: snapped.origin.t };
    this.model = {
      start: snapped.model.start,
      k: snapped.model.k,
      vx: snapped.model.vx,
      vy: snapped.model.vy,
    };
    this.bg = snapped.bg ? snapped.bg.slice() : null;
    this.track = [];
    this.points = [];
    this.motionPoint = null;
    this.lastMotion = -Infinity;

    this.append({
      x: this.origin.x,
      y: this.origin.y,
      t: this.origin.t,
      area: bestChain[0].area,
      pol: bestChain[0].pol,
      peakGray: bestChain[0].peakGray,
    }, false);
    for (let i = 0; i < bestChain.length; i++) {
      const p = bestChain[i];
      const prev = this.track[this.track.length - 1];
      if (p.t <= prev.t) continue;
      this.append(p, p.t - prev.t > 1.65 * this.interval);
    }

    const lag = this.interval < 0.013 ? 2 : 1;
    this.trackLag = lag;
    if (isFlush && this.bg) {
      for (let b = lag - 1; b >= 0; b--) {
        if (b >= this.ringCount) continue;
        const bt = this.ringTimeAt(b);
        if (bt > this.track[this.track.length - 1].t) {
          this.follow(this.ringAt(b), bt, this.interval);
        }
      }
    }
    this.frames = [];
    this.driftFrames.length = 0;
    return true;
  }

  // Fraction of pixels in an axis-aligned rectangle where |b - a| >= thresh.
  patchDiffFrac(cx, cy, halfX, halfY, a, b, thresh) {
    const { w, h, scale } = this;
    const x0 = Math.max(0, Math.round(cx - halfX));
    const x1 = Math.min(w, Math.round(cx + halfX));
    const y0 = Math.max(0, Math.round(cy - halfY));
    const y1 = Math.min(h, Math.round(cy + halfY));
    if (x1 <= x0 + 3 || y1 <= y0 + 3) return 0;
    const step = scale < 260 ? 1 : 2;
    let tot = 0, chg = 0;
    for (let y = y0; y < y1; y += step) {
      const row = y * w;
      for (let x = x0; x < x1; x += step) {
        const d = b[row + x] - a[row + x];
        tot++;
        if ((d < 0 ? -d : d) >= thresh) chg++;
      }
    }
    return tot ? chg / tot : 0;
  }

  // Deferred detector for ultra-short indoor/simulator flights (1-4 airborne frames,
  // ~33-80 ms) that terminate at a projection screen or net before searchTrajectory
  // can accumulate a standard 4-5 frame window. Runs strictly after a delay (~0.34-0.46 s)
  // while still in 'search'/'ready' so normal outdoor shots confirm untouched first.
  searchShortFlight(currGray, tNow, isFlush = false) {
    const { frames, w, h, scale } = this;
    if (frames.length < 1 || this.bgCount < 5 || this.ringCount < 3) return false;
    const sparse = this.interval > 0.022;
    const delay = isFlush ? 0.16 : (sparse ? 0.46 : 0.34);

    // Find the oldest unchecked frame that has aged past `delay`.
    let anchorIdx = -1;
    for (let i = 0; i < frames.length; i++) {
      const fo = frames[i];
      if (fo.sfChecked) continue;
      if (tNow - fo.t < delay) break;
      anchorIdx = i;
      break;
    }
    if (anchorIdx < 0) return false;
    const tAnchor = frames[anchorIdx].t;

    // Require no recent camera shake/flash since 0.25 s before the launch burst.
    if (this.lastUnstable >= tAnchor - 0.25) {
      for (let i = anchorIdx; i < frames.length && frames[i].t <= tAnchor + 0.04; i++) {
        if (tNow - frames[i].t >= delay) frames[i].sfChecked = true;
      }
      return false;
    }

    const minSnr = 55;
    const minMinor = Math.max(2.2, 0.0065 * scale);
    const minMajor = Math.max(10.0, 0.028 * scale);
    const maxIso = Math.max(160, 0.001 * scale * scale);
    const burstEnd = tAnchor + 0.085;
    const rRing = Math.max(4, Math.round(0.015 * scale));
    const rOut = Math.max(9, Math.round(0.044 * scale));
    const rw = rRing * w, orw = rOut * w;
    const rOff = this._ringOff;
    rOff[0] = -rRing; rOff[1] = rRing; rOff[2] = -rw; rOff[3] = rw;
    rOff[4] = -rRing - rw; rOff[5] = rRing - rw; rOff[6] = -rRing + rw; rOff[7] = rRing + rw;
    const oOff = this._outOff;
    oOff[0] = -rOut; oOff[1] = rOut; oOff[2] = -orw; oOff[3] = orw;
    oOff[4] = -rOut - orw; oOff[5] = rOut - orw; oOff[6] = -rOut + orw; oOff[7] = rOut + orw;
    const pad = rOut + 2;
    const halfW = Math.max(5, Math.round(0.015 * scale));
    const maxBack = 0.26 * h;
    const gHalf = Math.max(12, Math.round(0.08 * scale));
    const ripHX = Math.max(16, Math.round(0.095 * scale));
    const ripHY = Math.max(12, Math.round(0.032 * h));
    const ripShift = Math.max(10, Math.round(0.026 * h));
    const stepD = scale < 260 ? 1 : 2;
    const stepS = scale < 260 ? 1 : 2;
    const maxGapDt = sparse ? 1.65 * Math.max(0.03, this.interval) : 1.55 * Math.max(0.014, this.interval);

    // Quick check: does the anchor frame even contain an eligible bright upward streak?
    const hasSeed = (fo) => {
      const cs = fo.cands;
      for (let k = 0; k < cs.length; k++) {
        const c = cs[k];
        if (c.pol === 1 && c.snr >= minSnr && c.bgDiff >= 12 && c.ringFill <= 0.28 &&
            c.isoFg <= maxIso && c.minor >= minMinor && c.major >= minMajor &&
            c.major >= 1.9 * c.minor) {
          const auy = c.sinA < 0 ? -c.sinA : c.sinA;
          if (auy >= 0.85) return true;
        }
      }
      return false;
    };
    if (!hasSeed(frames[anchorIdx])) {
      frames[anchorIdx].sfChecked = true;
      return false;
    }

    // Helper: maximum patchDiffFrac over all bgRing snapshots within [tMin, tMax] vs refBuf.
    const maxRipFrac = (cx, cy, refBuf, tMin, tMax) => {
      let mx = 0;
      let any = false;
      for (let k = 0; k < this.bgCount; k++) {
        const bi = (this.bgHead - k + this.bgSlots) % this.bgSlots;
        const bt = this.bgTimes[bi];
        if (bt < tMin || bt > tMax) continue;
        any = true;
        const f = this.patchDiffFrac(cx, cy, ripHX, ripHY, refBuf, this.bgRing[bi], 14);
        if (f > mx) mx = f;
      }
      if (!any && tNow >= tMin && tNow <= tMax) {
        mx = this.patchDiffFrac(cx, cy, ripHX, ripHY, refBuf, currGray, 14);
      }
      return mx;
    };

    // Evaluate all seed streaks in the burst window [tAnchor, tAnchor + 0.085s] together
    // so a slightly earlier follow-through club shaft cannot steal a cleaner ball ray.
    // Cache each frame's best hypothesis once evaluated across overlapping burst windows.
    let best = null;
    for (let fi = anchorIdx; fi < frames.length; fi++) {
      const fo = frames[fi];
      const tS = fo.t;
      if (tS > burstEnd) break;
      if (tNow - tS < (isFlush ? 0.14 : delay - 0.085)) break;
      if (!hasSeed(fo)) { fo.sfEval = true; fo.sfBest = null; continue; }
      if (fo.sfEval && !isFlush) {
        const cached = fo.sfBest;
        if (cached && (!best || cached.score > best.score)) {
          // Re-verify the snapshot slot wasn't overwritten and origin stayed vanished.
          const snap = this.findBg(cached.preT, cached.preT + 1e-6, cached.preT - 1e-6);
          if (snap && snap.buf[cached.vIdx] - currGray[cached.vIdx] >= 35) best = { ...cached, preB: snap.buf };
        }
        continue;
      }
      let frameBest = null;

      const pre = this.findBg(tS - 0.20, tS - 0.06, tS - 0.65);
      const pre2 = pre ? this.findBg(pre.t - 0.14, pre.t - 0.05, tS - 0.85) : null;
      const post1 = this.findBg(tS + 0.10, tS + 0.17, tS + 0.04);
      const post2Snap = this.findBg(tS + 0.20, tS + 0.30, tS + 0.13);
      if (!pre || !pre2 || !post1) { fo.sfEval = true; fo.sfBest = null; continue; }
      const preB = pre.buf, pre2B = pre2.buf, p1B = post1.buf;
      const p2B = post2Snap ? post2Snap.buf : currGray;

      // Reject frames with sudden cumulative border or whole-frame brightness shift.
      const eth = Math.max(14, Math.round(4.5 * this.noise));
      const dth = Math.max(16, Math.round(5.0 * this.noise));
      const stCum = this.borderStats(preB, p2B, eth, dth);
      if (Math.abs(stCum.meanD) > 10 || stCum.chgFrac > 0.12 || stCum.cutFrac > 0.09) {
        fo.sfEval = true; fo.sfBest = null; continue;
      }

      const cs = fo.cands;
      for (let ci = 0; ci < cs.length; ci++) {
        const c = cs[ci];
        if (c.pol !== 1 || c.snr < minSnr || c.bgDiff < 12 || c.ringFill > 0.28 ||
            c.isoFg > maxIso || c.minor < minMinor || c.major < minMajor ||
            c.major < 1.9 * c.minor) continue;
        let ux = c.cosA, uy = c.sinA;
        if (uy > 0) { ux = -ux; uy = -uy; }
        if (-uy < 0.85) continue;
        const px = -uy, py = ux;

        // Backward search along the streak axis for a stationary bright ball that vanished
        // and remained vanished across post1 (~+0.10s), post2 (~+0.20s), and currGray.
        let bestV = null;
        for (let d = Math.max(6, 0.02 * scale); d <= maxBack; d += stepD) {
          const rx = c.x - ux * d, ry = c.y - uy * d;
          if (ry < 0.55 * h || ry > 0.94 * h || rx < pad || rx >= w - pad) continue;
          for (let off = -halfW; off <= halfW; off += stepS) {
            const ix = Math.round(rx + px * off);
            const iy = Math.round(ry + py * off);
            if (ix < pad || ix >= w - pad || iy < pad || iy >= h - pad) continue;
            const idx = iy * w + ix;
            const v2 = preB[idx] - p2B[idx];
            if (v2 < 45) continue;
            if (preB[idx] - p1B[idx] < 38) continue;
            if (preB[idx] - currGray[idx] < 35) continue;
            const st = preB[idx] - pre2B[idx];
            if ((st < 0 ? -st : st) > Math.max(10, 0.20 * v2)) continue;
            const ctrPre = (preB[idx] * 2 + preB[idx - 1] + preB[idx + 1] + preB[idx - w] + preB[idx + w]) / 6;
            if (ctrPre < 175) continue;
            const ctrP2 = (p2B[idx] * 2 + p2B[idx - 1] + p2B[idx + 1] + p2B[idx - w] + p2B[idx + w]) / 6;
            const ctrVan = ctrPre - ctrP2;
            if (ctrVan < 45) continue;

            let rq = 0, rc = 0, oq = 0, oqPre = 0;
            const qt = Math.max(14, 0.45 * ctrVan);
            const ct = Math.max(12, 0.42 * ctrVan);
            const ot = Math.max(16, 0.42 * ctrVan);
            for (let j = 0; j < 8; j++) {
              const q = idx + rOff[j];
              const rv = preB[q] - p2B[q];
              if ((rv < 0 ? -rv : rv) < qt) rq++;
              if (ctrPre - preB[q] > ct) rc++;
              const oqI = idx + oOff[j];
              const ov = preB[oqI] - p2B[oqI];
              if ((ov < 0 ? -ov : ov) < ot) oq++;
              const op = pre2B[oqI] - preB[oqI];
              if ((op < 0 ? -op : op) < ot) oqPre++;
            }
            if (rq < 7 || rc < 7 || oq < 7 || oqPre < 7) continue;
            const sc = ctrVan * 0.05 + rq * 0.4 + rc * 0.6 + oq * 0.4 - Math.abs(off) * 0.8;
            if (!bestV || sc > bestV.sc) {
              bestV = { ix, iy, ctrPre, ctrVan, rq, rc, oq, sc, off: Math.abs(off) };
            }
          }
        }
        if (!bestV) continue;

        // Refine origin sub-pixel centroid using weighted (pre - post2) brightness drop.
        let ox = bestV.ix, oy = bestV.iy;
        {
          let sw = 0, sx = 0, sy = 0;
          const th = Math.max(12, bestV.ctrVan * 0.35);
          for (let dy = -4; dy <= 4; dy++) {
            const yy = bestV.iy + dy;
            if (yy < 1 || yy >= h - 1) continue;
            const row = yy * w;
            for (let dx = -4; dx <= 4; dx++) {
              const xx = bestV.ix + dx;
              if (xx < 1 || xx >= w - 1) continue;
              const v = preB[row + xx] - p2B[row + xx];
              if (v >= th) { sw += v; sx += v * xx; sy += v * yy; }
            }
          }
          if (sw > 0) { ox = sx / sw; oy = sy / sw; }
        }

        // Verify the wider mat/ground patch around the vanished ball stayed quiet
        // (rejects bright buttons/gloves/shoes embedded inside a moving golfer's body).
        const gFrac = this.patchDiffFrac(ox, oy, gHalf, gHalf, preB, p2B, 20);
        if (gFrac > 0.05) continue;

        // Require the refined origin -> streak ray to align tightly with the streak axis.
        const rdx = c.x - ox, rdy = c.y - oy;
        const rLen = hypot(rdx, rdy);
        if (rLen < Math.max(8, 0.02 * scale) || rdy >= 0) continue;
        let rux = rdx / rLen, ruy = rdy / rLen;
        if (-ruy < 0.85) continue;
        const crossAxis = Math.abs(c.sinA * rux - c.cosA * ruy);
        const origPerp = Math.abs(rdx * px + rdy * py);
        if (crossAxis > 0.09 || origPerp > Math.max(4.5, 0.012 * scale)) continue;

        // Collect strictly observed consecutive collinear airborne frames around fi.
        const rpx = -ruy, rpy = rux;
        const perpTol = Math.max(4.0, 0.011 * scale);
        const maxSpd = 20.0 * scale;
        const minSpd = 1.2 * scale;
        const before = [];
        let nextAl = rLen, nextT = tS;
        for (let j = fi - 1; j >= 0 && tS - frames[j].t <= 0.08; j--) {
          const fj = frames[j];
          const dt = nextT - fj.t;
          if (dt > maxGapDt) break;
          let pick = null, pickAl = 0, pickCost = Infinity;
          for (let k = 0; k < fj.cands.length; k++) {
            const b = fj.cands[k];
            if (b.pol !== 1 || b.ringFill > 0.35 || b.bgDiff < 4 || b.isoFg > maxIso * 2.2) continue;
            const bdx = b.x - ox, bdy = b.y - oy;
            const al = bdx * rux + bdy * ruy;
            const pp = Math.abs(bdx * rpx + bdy * rpy);
            if (al < Math.max(4, 0.01 * scale) || al >= nextAl - 4 || pp > perpTol) continue;
            const spd = (nextAl - al) / dt;
            if (spd < minSpd || spd > maxSpd) continue;
            if (b.major > 2.2 * b.minor && b.major >= 10 && Math.abs(b.sinA * rux - b.cosA * ruy) > 0.38) continue;
            const cost = pp + b.ringFill * 3.0 - Math.min(b.snr, 120) * 0.02;
            if (cost < pickCost) { pickCost = cost; pick = b; pickAl = al; }
          }
          if (!pick) break;
          before.push(pick);
          nextAl = pickAl;
          nextT = fj.t;
        }
        before.reverse();

        const after = [];
        let prevAl = rLen, prevT = tS;
        const seedTopAl = rLen + 0.5 * c.major;
        for (let j = fi + 1; j < frames.length && frames[j].t - tS <= 0.08; j++) {
          const fj = frames[j];
          const dt = fj.t - prevT;
          if (dt > maxGapDt) break;
          // If the lever arm from origin to seed is short (first frame right off tee),
          // allow slightly wider forward gate before refitting the ray direction.
          const fwdPerp = rLen < 0.08 * scale ? perpTol * 1.45 : perpTol;
          let pick = null, pickAl = 0, pickCost = Infinity;
          for (let k = 0; k < fj.cands.length; k++) {
            const b = fj.cands[k];
            if (b.pol !== 1 || b.ringFill > 0.25 || b.bgDiff < 4 || b.isoFg > 120) continue;
            const bdx = b.x - ox, bdy = b.y - oy;
            const al = bdx * rux + bdy * ruy;
            const pp = Math.abs(bdx * rpx + bdy * rpy);
            const tinyTol = b.area < 12 ? Math.min(fwdPerp, Math.max(3.2, 0.0085 * scale)) : fwdPerp;
            if (al <= prevAl + 4 || al > maxBack * 1.15 || pp > tinyTol) continue;
            const spd = (al - prevAl) / dt;
            if (spd < minSpd || spd > maxSpd) continue;
            if (b.major > 2.2 * b.minor && b.major >= 10 && Math.abs(b.sinA * rux - b.cosA * ruy) > 0.38) continue;
            const cost = pp - Math.min(b.snr, 120) * 0.03;
            if (cost < pickCost) { pickCost = cost; pick = b; pickAl = al; }
          }
          if (!pick) break;
          after.push(pick);
          prevAl = pickAl;
          prevT = fj.t;
          // Stop once a compact screen-hit blob is reached past the streak's leading edge.
          if (pick.area < 20 && pickAl >= seedTopAl - 2) break;
        }

        const chain = before.concat([c], after);
        // Refit launch unit direction from origin through all collected airborne points.
        let sdx = 0, sdy = 0;
        for (let k = 0; k < chain.length; k++) {
          sdx += chain[k].x - ox;
          sdy += chain[k].y - oy;
        }
        const sumL = hypot(sdx, sdy);
        if (sumL < 1e-3 || sdy >= 0) continue;
        rux = sdx / sumL;
        ruy = sdy / sumL;
        if (-ruy < 0.85) continue;
        // Re-check perpendicular residuals against the refitted ray.
        const lastP = chain[chain.length - 1];
        const tipAl = Math.max(seedTopAl, (lastP.x - ox) * rux + (lastP.y - oy) * ruy);
        const totalRise = oy - Math.min(lastP.y, c.y + uy * 0.5 * c.major);
        if (totalRise < Math.max(24, 0.065 * scale)) continue;

        let maxPerp = 0;
        for (let k = 0; k < chain.length; k++) {
          const pp = Math.abs((chain[k].x - ox) * (-ruy) + (chain[k].y - oy) * rux);
          if (pp > maxPerp) maxPerp = pp;
        }
        if (maxPerp > Math.max(4.5, 0.012 * scale)) continue;

        // Check sudden persistent localized impact/ripple just above the trajectory tip
        // (simulator screen or net rippling after ball impact from a previously quiet state).
        const tipX = ox + rux * tipAl;
        const tipY = oy + ruy * tipAl;
        const rcX = tipX + rux * ripShift;
        const rcY = tipY + ruy * ripShift;
        const ripPre = maxRipFrac(rcX, rcY, preB, tS - 0.36, tS - 0.06);
        const ripP1 = maxRipFrac(rcX, rcY, preB, tS + 0.04, tS + 0.17);
        const ripP2 = maxRipFrac(rcX, rcY, preB, tS + 0.13, tS + 0.30);
        const hasRipple = ripPre <= 0.06 && ripP1 >= 0.18 && ripP2 >= 0.12;
        if (!hasRipple) continue;
        // For single-frame (30 fps) detections without a second airborne frame, require
        // tighter streak-axis alignment and stronger screen-impact ripple.
        if (chain.length < 2 && (crossAxis > 0.075 || ripP1 < 0.22 || ripP2 < 0.15 || bestV.ctrPre < 190)) continue;

        const score =
          chain.length * 4.5 +
          Math.min(Math.log1p(c.snr), 6.0) * 1.4 +
          Math.min(c.major / scale, 0.25) * 20.0 +
          Math.min(ripP1, 0.7) * 12.0 +
          (-ruy - 0.85) * 28.0 -
          crossAxis * 65.0 -
          origPerp * 1.2 -
          gFrac * 40.0;

        if (!frameBest || score > frameBest.score) {
          frameBest = { score, ox, oy, rux, ruy, chain, preB, preT: pre.t, tipAl, vIdx: bestV.iy * w + bestV.ix };
        }
      }
      if (!isFlush && tNow - tS >= 0.30) { fo.sfEval = true; fo.sfBest = frameBest; }
      if (frameBest && (!best || frameBest.score > best.score)) best = frameBest;
    }

    // Mark anchor frame (and earlier checked burst frames if emitting) consumed.
    frames[anchorIdx].sfChecked = true;
    if (!best) return false;

    const { ox, oy, rux, ruy, chain, preB, tipAl } = best;
    const firstP = chain[0];
    const lastP = chain[chain.length - 1];
    let model = chain.length >= 2 ? fitLaunchFromOrigin({ x: ox, y: oy, t: firstP.t - 0.5 * this.interval }, chain, this.interval) : null;
    const span = lastP.t - firstP.t;
    const estDt = Math.max(0.008, this.interval * 0.5);
    const estV = chain.length >= 2 && span > 0.005
      ? clamp(((lastP.x - ox) * rux + (lastP.y - oy) * ruy) / (span + estDt), 1.5 * scale, 18 * scale)
      : clamp(((firstP.x - ox) * rux + (firstP.y - oy) * ruy) / estDt, 2.0 * scale, 18 * scale);
    const t0 = model && Number.isFinite(model.start) ? Math.min(model.start, firstP.t - 0.003) : (firstP.t - estDt);
    const kUse = model && model.k >= 0 && model.k <= 42 ? model.k : 10;

    this.origin = { x: ox, y: oy, t: t0 };
    this.model = {
      start: t0,
      k: kUse,
      vx: rux * estV,
      vy: ruy * estV,
      shortFlight: true,
      tipY: clamp((oy + ruy * tipAl) / h, 0, 1),
    };
    this.bg = preB.slice();
    this.track = [];
    this.points = [];
    this.motionPoint = null;
    this.lastMotion = -Infinity;
    this.confirmedAt = tNow;

    this.append({
      x: ox, y: oy, t: t0,
      area: firstP.area, pol: firstP.pol, peakGray: firstP.peakGray,
    }, false);
    for (let i = 0; i < chain.length; i++) {
      const p = chain[i];
      const prev = this.track[this.track.length - 1];
      if (p.t <= prev.t) continue;
      this.append(p, false);
    }
    this.phase = 'held';
    this.frames = [];
    this.driftFrames.length = 0;
    return true;
  }

  append(p, gap) {
    if (!this.motionPoint || hypot(this.motionPoint.x - p.x, this.motionPoint.y - p.y) > 0.75) {
      this.motionPoint = p;
      this.lastMotion = p.t;
    }
    this.track.push(p);
    this.points.push({
      t: p.t,
      x: clamp((p.x + 0.5) / this.w, 0, 1),
      y: clamp((p.y + 0.5) / this.h, 0, 1),
      gap: Boolean(gap),
    });
  }

  follow(gray, t, dt, prev = null, next = null) {
    const { track, origin, scale, policy } = this;
    const last = track[track.length - 1];
    const span = t - last.t;
    if (span <= 0) return;

    const stationary = track.length > 5 && last.t - this.lastMotion > 0.34;
    if (stationary || span > policy.maxGap || t - origin.t > policy.maxDuration || track.length >= 720 || (!this.bg && !(prev && next))) {
      this.phase = 'held';
      return;
    }

    const { k, start, vx, vy } = this.model;
    const travel = span / ((1 + k * (t - start)) * (1 + k * (last.t - start)));
    const earlier = track[Math.max(1, track.length - 5)];
    const eDt = Math.max(0.004, last.t - earlier.t);
    const a = span / eDt;
    const mix = clamp((t - origin.t - 0.22) * 2.0, 0, 0.82) * Math.min(1, dt / span);
    const px = last.x + vx * travel * (1 - mix) + (last.x - earlier.x) * a * mix;
    const py = last.y + vy * travel * (1 - mix) + (last.y - earlier.y) * a * mix;
    const step = hypot(px - last.x, py - last.y);
    const radius = clamp(0.45 * step + scale * policy.gateFrac, 5, scale * 0.14);
    const box = radius + clamp(step * 0.9, 6, scale * 0.12);

    // Robust recent area prevents a single 1-frame partial-occlusion dip from rejecting the true ball.
    const areaWin = this._areaWin;
    areaWin.length = 0;
    const aStart = Math.max(1, track.length - 5);
    for (let i = aStart; i < track.length; i++) areaWin.push(track[i].area);
    const refArea = areaWin.length ? Math.max(last.area, medianInPlace(areaWin)) : last.area;
    const maxCandArea = refArea * 2.6 + 8;

    const speed = step / span;
    const frameDt = Math.max(0.004, Math.min(dt, span));
    const frameStep = speed * frameDt;
    const lagStep = speed * Math.min(span, this.trackLag * Math.max(0.004, this.interval));
    const has3 = Boolean(prev && next);

    // Select a recent reference frame where the moving ball was >= ~3 px away to reject
    // static gray-bg residuals (drifted edges, clouds, swaying foliage).
    let novRef = null;
    if (prev && lagStep >= 2.5) {
      novRef = prev;
    } else if (speed >= 12) {
      const wantBack = clamp(3.0 / speed, 0.08, 0.22);
      const snap = this.findBg(t - wantBack, t - 0.05, t - 0.40);
      if (snap && speed * (t - snap.t) >= 2.0) novRef = snap.buf;
    }
    const novFloor = Math.max(5, Math.round(2.5 * this.noise));

    const isGap = span >= Math.max(0.045, 1.65 * dt);
    const vMag = Math.max(1, hypot(vx, vy));
    const age = t - origin.t;
    const pickBest = (cands, is3, checkNov) => {
      let maxPk = 0, secPk = 0, nStr = 0;
      for (let i = 0; i < cands.length; i++) {
        const q = cands[i];
        if (q.area >= 2 || q.peakVal >= 22) nStr++;
        if (q.peakVal >= maxPk) { secPk = maxPk; maxPk = q.peakVal; }
        else if (q.peakVal > secPk) secPk = q.peakVal;
      }
      const crowded = cands.length >= 8;
      const cluttered = crowded && nStr >= 5;
      const crowded3 = is3 && crowded;
      const crowdedGap = isGap && crowded;
      let best = null, bestCost = Infinity;
      for (let i = 0; i < cands.length; i++) {
        const p = cands[i];
        const dev = hypot(p.x - px, p.y - py);
        if (dev > radius) continue;
        if (p.area > maxCandArea) continue;
        if (last.pol < 0 && p.pol > 0 && p.peakVal < 40) continue;
        if (age < 0.36) {
          const rayPerp = Math.abs((p.x - origin.x) * vy - (p.y - origin.y) * vx) / vMag;
          if (rayPerp > Math.max(6, scale * 0.022)) continue;
          if (p.y > last.y + Math.max(2.5, step * 0.7)) continue;
        }
        if (age > 0.35 && frameStep < 4 && p.area > 14 && p.area > refArea * 1.6) continue;
        if (this.noise > 2 && p.meanDiff < 4.5 * this.noise && p.area < 3) continue;
        if (crowded3 && p.area === 1 && p.peakVal < 16) continue;
        if (crowdedGap && (p.peakVal < 55 || (checkNov && p.peakNov < 40))) continue;
        // Reject off-ray, post-gap, and oversized/polarity-flipped jumps inside
        // contested structured clutter (never drop a lone dominant ball in uniform noise).
        const contested = (p.peakVal === maxPk ? secPk : maxPk) > 0.4 * p.peakVal;
        if (cluttered && contested) {
          if (is3 && age < 0.50 && dev > Math.max(4.0, scale * 0.0095)) {
            const rayPerp = Math.abs((p.x - origin.x) * vy - (p.y - origin.y) * vx) / vMag;
            if (rayPerp > Math.max(3.0, scale * 0.0072)) continue;
          }
          if (isGap && ((cands.length >= 12 && dev > Math.max(4.0, scale * 0.0095)) || (age > 0.28 && p.area > refArea * 2.5 + 3))) continue;
          if (is3 && age > 0.28 && (p.area > refArea * 2.5 + 3 || (p.pol !== last.pol && (dev > Math.max(3.5, scale * 0.0085) || isGap)))) continue;
        }
        if (checkNov && p.peakNov < Math.max(novFloor, 0.30 * p.peakVal)) continue;

        const areaPen = 0.12 * Math.abs(Math.log((p.area + 1) / (last.area + 1)));
        const polPen = p.pol !== last.pol ? 0.12 : 0;
        const cost = dev / radius + areaPen + polPen - Math.min(p.peakVal, 150) * 0.001;
        if (cost < bestCost) { bestCost = cost; best = p; }
      }
      return best;
    };

    const cands3 = has3 ? this.extractFollow3Candidates(prev, gray, next, t, px, py, box) : null;
    const best3 = cands3 && cands3.length ? pickBest(cands3, true, false) : null;
    let best = null, srcCands = null, srcCheckNov = false;
    if (best3 && lagStep >= 2.2) {
      best = best3; srcCands = cands3;
    } else if (this.bg) {
      const candsBg = this.extractFollowCandidates(gray, this.bg, t, px, py, box, novRef);
      const bestBg = candsBg.length ? pickBest(candsBg, false, Boolean(novRef)) : null;
      if (best3 && this._lastBgFgFrac > 0.16) {
        best = best3; srcCands = cands3;
      } else if (bestBg) {
        best = bestBg; srcCands = candsBg; srcCheckNov = Boolean(novRef);
      } else if (best3) {
        best = best3; srcCands = cands3;
      }
    } else if (best3) {
      best = best3; srcCands = cands3;
    }
    if (!best) return;

    // Merge split single-exposure sub-dots on sparse frames using single-frame travel span.
    if (age < 0.38 && dt > 0.022 && frameStep > 6 && step > 1 && srcCands.length > 1) {
      const dux = (px - last.x) / step, duy = (py - last.y) / step;
      const maxAlong = Math.max(10, Math.min(0.12 * scale, 0.85 * frameStep));
      let twin = null, twinD = Infinity;
      for (let i = 0; i < srcCands.length; i++) {
        const p = srcCands[i];
        if (p === best || p.pol !== best.pol) continue;
        if (srcCheckNov && p.peakNov < Math.max(novFloor, 0.30 * p.peakVal)) continue;
        const dx = p.x - best.x, dy = p.y - best.y;
        const along = Math.abs(dx * dux + dy * duy);
        const perp = Math.abs(-dx * duy + dy * dux);
        if (perp <= 4.5 && along >= 2 && along <= maxAlong && along < twinD) {
          if (p.area <= best.area * 3.5 + 6 && best.area <= p.area * 3.5 + 6) {
            twin = p; twinD = along;
          }
        }
      }
      if (twin) {
        best = { ...best, x: 0.5 * (best.x + twin.x), y: 0.5 * (best.y + twin.y), area: best.area + twin.area };
      }
    }

    this.append(best, span > 1.65 * dt);
    if (track.length <= 18 && age < 0.40) {
      const refit = fitLaunchFromOrigin(origin, track.slice(1), this.interval);
      if (refit && refit.vy < 0 && refit.k <= 48) {
        this.model = { start: refit.start, k: refit.k, vx: refit.vx, vy: refit.vy };
      }
    }
  }

  // Only try this when the stable window cannot supply even a 3-point fit.
  // Align the neighboring frames to the middle one, keeping its coordinates
  // unchanged for rendering. Never mix these candidates into the normal search.
  searchDrift(prev, mid, next, tMid, t) {
    const frames = this.driftFrames;
    const before = this.borderShift(mid, prev);
    const after = this.borderShift(mid, next);
    if (before === null || after === null || (!before && !after)) {
      frames.length = 0;
      return;
    }
    const ref = this.findBg(tMid - 0.38, tMid - 0.14, tMid - 1.0);
    const cands = this.extractCandidates(prev, mid, next, tMid, ref?.buf, before, after);
    frames.push({ t: tMid, cands });
    while (frames[0].t < tMid - 0.25) frames.shift();
    if (frames.length >= DRIFT_MIN_HITS && cands.length) this.searchTrajectory(next, t, false, true);
  }

  push(gray, t) {
    if (this.phase === 'held' || !Number.isFinite(t) || t <= this.last) return;
    if (gray.length !== this.n) throw new RangeError('Frame dimensions changed');

    const dt = t - this.last;
    if (Number.isFinite(dt) && dt > 0.001 && dt < 0.25) {
      this.interval = this.dtReady ? 0.85 * this.interval + 0.15 * dt : dt;
      this.dtReady = true;
    }

    const nextHead = (this.ringHead + 1) % this.ringLen;
    this.ring[nextHead].set(gray);
    this.ringTimes[nextHead] = t;
    const prevBuf = this.ringCount >= 1 ? this.ring[this.ringHead] : null;
    this.ringHead = nextHead;
    if (this.ringCount < this.ringLen) this.ringCount++;

    if (this.phase === 'tracking') {
      if (prevBuf) {
        const st = this.borderStats(prevBuf, gray, 16, 18);
        if (st.cutFrac > this.policy.cutFrac && (st.stdD > 18 || Math.abs(st.meanD) <= 22)) {
          this.phase = 'held';
          this.last = t;
          return;
        }
      }
      if (t - this.lastBgTime >= this.policy.bgStepSeconds) {
        this.saveBg(gray, t);
      }
      const lag = this.trackLag;
      if (this.ringCount > lag) {
        const mid = this.ringAt(lag);
        const tMid = this.ringTimeAt(lag);
        const dtMid = this.ringCount > lag + 1 ? Math.max(0.001, tMid - this.ringTimeAt(lag + 1)) : this.interval;
        if (this.ringCount >= 2 * lag + 1 && t - this.ringTimeAt(2 * lag) <= 0.35) {
          this.follow(mid, tMid, dtMid, this.ringAt(2 * lag), gray);
        } else {
          this.follow(mid, tMid, dtMid, null, null);
        }
      }
      this.last = t;
      return;
    }

    if (Number.isFinite(dt) && dt > 0.35) {
      this.resetWindow(this.ringHead, t);
      this.last = t;
      return;
    }

    let isFlash = false;
    let prevSt = null;
    if (prevBuf) {
      this.updateNoise(prevBuf, gray);
      const eth = Math.max(14, Math.round(4.5 * this.noise));
      const dth = Math.max(16, Math.round(5.0 * this.noise));
      prevSt = this.borderStats(prevBuf, gray, eth, dth);
      if (prevSt.cutFrac > this.policy.cutFrac && (prevSt.stdD > 18 || Math.abs(prevSt.meanD) <= 22)) {
        this.resetWindow(this.ringHead, t);
        this.last = t;
        return;
      }
      if (Math.abs(prevSt.meanD) > 15 || (prevSt.cutFrac > 0.25 && prevSt.stdD <= 18)) {
        isFlash = true;
        this.lastUnstable = t;
      }
    }

    if (!isFlash && t - this.lastBgTime >= this.policy.bgStepSeconds) {
      this.saveBg(gray, t);
    }

    const lag = this.interval < 0.013 ? 2 : 1;
    if (this.ringCount >= 2 * lag + 1) {
      const prev = this.ringAt(2 * lag);
      const mid = this.ringAt(lag);
      const next = this.ringAt(0);
      const tMid = this.ringTimeAt(lag);
      const span3 = t - this.ringTimeAt(2 * lag);

      if (span3 <= 0.35) {
        const eth = Math.max(14, Math.round(4.5 * this.noise));
        const dth = Math.max(16, Math.round(5.0 * this.noise));
        const st1 = this.borderStats(prev, mid, eth, dth);
        const st2 = lag === 1 && prevSt ? prevSt : this.borderStats(mid, next, eth, dth);
        const flash3 = Math.abs(st1.meanD) > 14 || Math.abs(st2.meanD) > 14;
        const shakeEdge = (st1.edgeTot >= 5 && st1.edgeFrac > this.policy.edgeShakeFrac) ||
                          (st2.edgeTot >= 5 && st2.edgeFrac > this.policy.edgeShakeFrac);
        const shakeChg = st1.chgFrac > this.policy.borderShakeFrac || st2.chgFrac > this.policy.borderShakeFrac;

        if (!flash3 && !shakeEdge && !shakeChg) {
          this.driftFrames.length = 0;
          if (!Number.isFinite(this.stableSince)) this.stableSince = tMid;
          const refSnap = this.findBg(tMid - 0.38, tMid - 0.14, tMid - 1.0) ||
                          this.findBg(tMid - 0.18, tMid - 0.05, tMid - 1.0);
          const cands = this.extractCandidates(prev, mid, next, tMid, refSnap ? refSnap.buf : null);
          this.frames.push({ t: tMid, cands });
          const cutoff = tMid - this.policy.windowSeconds;
          while (this.frames.length && this.frames[0].t < cutoff) this.frames.shift();

          if (cands.length && this.frames.length >= 3 && this.bgCount >= 2) {
            if (this.searchTrajectory(gray, t, false)) {
              this.last = t;
              return;
            }
          }
          if (this.frames.length >= 1 && this.bgCount >= 5) {
            if (this.searchShortFlight(gray, t, false)) {
              this.last = t;
              return;
            }
          }
        } else {
          this.lastUnstable = t;
          const cutoff = tMid - this.policy.windowSeconds;
          while (this.frames.length && this.frames[0].t < cutoff) this.frames.shift();
          if (!isFlash && !flash3 && this.bgCount >= 5 && this.frames.length < 3) {
            this.searchDrift(prev, mid, next, tMid, t);
          } else {
            this.driftFrames.length = 0;
          }
        }
      }
    }

    if (this.phase === 'search' && this.bgCount >= 3 && t - this.stableSince >= 0.14) {
      this.phase = 'ready';
    }
    this.last = t;
  }

  flush() {
    if (this.phase === 'held') return;
    if (this.phase === 'tracking') {
      if (this.bg) {
        for (let b = this.trackLag - 1; b >= 0; b--) {
          if (b >= this.ringCount || this.phase !== 'tracking') break;
          const bt = this.ringTimeAt(b);
          if (bt > this.track[this.track.length - 1].t) {
            const pRef = b + this.trackLag < this.ringCount ? this.ringAt(b + this.trackLag) : null;
            this.follow(this.ringAt(b), bt, this.interval, pRef, null);
          }
        }
      }
      this.phase = 'held';
      return;
    }
    if (this.ringCount >= 1 && this.frames.length >= 3) {
      if (this.searchTrajectory(this.ringAt(0), this.last, true)) {
        this.phase = 'held';
        return;
      }
    }
    if (this.ringCount >= 3 && this.frames.length >= 1 && this.bgCount >= 5) {
      const lastBuf = this.ringAt(0);
      while (this.phase !== 'held') {
        const before = this.frames.findIndex((f) => !f.sfChecked && this.last - f.t >= 0.16);
        if (before < 0) break;
        if (this.searchShortFlight(lastBuf, this.last, true)) {
          this.phase = 'held';
          break;
        }
        if (!this.frames[before] || !this.frames[before].sfChecked) break;
      }
    }
  }
}

function solveSym3(a00, a01, a02, a11, a12, a22, b0, b1, b2) {
  const c00 = a11 * a22 - a12 * a12;
  const c01 = a02 * a12 - a01 * a22;
  const c02 = a01 * a12 - a02 * a11;
  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (!(Math.abs(det) > 1e-24)) return null;
  const c11 = a00 * a22 - a02 * a02;
  const c12 = a01 * a02 - a00 * a12;
  const c22 = a00 * a11 - a01 * a01;
  const x0 = (c00 * b0 + c01 * b1 + c02 * b2) / det;
  const x1 = (c01 * b0 + c11 * b1 + c12 * b2) / det;
  const x2 = (c02 * b0 + c12 * b1 + c22 * b2) / det;
  return Number.isFinite(x0) && Number.isFinite(x1) && Number.isFinite(x2) ? [x0, x1, x2] : null;
}

// Continue a finished trace down toward the landing horizon using the closed-form
// perspective projection of a quadratic-drag golf ball with decaying v^2*omega
// Magnus backspin lift and sidespin curve (integrating factor u = 1 + c*s,
// a_M(s) = a_M0 / u^4 capturing v^2 drag and spin decay):
//   d(s) = ln(u) / c,   z(s) = 1 + k * d(s)
//   U(s) = d(s) / z(s)
//   G(s) = (0.25 * s^2 + (s - d(s)) / (2 * c)) / z(s)        (dragged gravity)
//   M(s) = (ln(u) + 0.5 / u^2 - 0.5) / (2 * c^2 * z(s))      (decaying Magnus)
//   x(s) = x0 + vx*U(s) + ax*M(s),   y(s) = y0 + vy*U(s) + g*G(s) - aL*M(s)
// Fitted with time-step-normalized (FPS-invariant), physically scaled Bayesian MAP
// priors, 2-pass Huber IRLS outlier weighting, and a C2-continuous late-flight
// spin-decay fallback. Returns normalized points starting at the last observation
// (high shots may briefly dip below y = 0 before re-entering); never modifies
// ShotTracker.points.
// Estimate the normalized vertical horizon y in [0.32, 0.62] from a single small
// RGBA frame (recommended 64x128) by finding the topmost sustained transition into
// smooth green turf across 16 vertical strips. Uses horizontal roughness only so a
// sharp horizontal horizon edge does not erode the first turf row, and skips scenes
// without green turf (e.g. brown desert, snow, indoor bays) or high cross-frame MAD.
export function estimateHorizonY(rgba, w, h) {
  if (!rgba || !(w >= 16) || !(h >= 32) || rgba.length < w * h * 4) return null;
  const n = w * h;
  const luma = new Float32Array(n);
  const exg = new Float32Array(n);
  const gx = new Float32Array(n);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      const j = i * 4;
      const r = rgba[j], g = rgba[j + 1], b = rgba[j + 2];
      const lv = 0.299 * r + 0.587 * g + 0.114 * b;
      luma[i] = lv;
      exg[i] = 2 * g - r - b;
      gx[i] = x > 0 ? Math.abs(lv - luma[i - 1]) : 0;
    }
  }
  const medOf = (arr) => {
    arr.sort((a, b) => a - b);
    const mid = arr.length >> 1;
    return arr.length & 1 ? arr[mid] : 0.5 * (arr[mid - 1] + arr[mid]);
  };

  // Sample reference turf from outer columns below the expected horizon (avoiding
  // the golfer near center and dark foreground tee mats near the bottom edge).
  const ry0 = Math.floor(0.55 * h);
  const ry1 = Math.floor(0.70 * h);
  const lx0 = Math.max(0, Math.round(w * (2 / 64)));
  const lx1 = Math.max(lx0 + 1, Math.round(w * (18 / 64)));
  const rx0 = Math.min(w - 1, Math.round(w * (46 / 64)));
  const rx1 = Math.min(w, Math.round(w * (62 / 64)));
  const refExg = [];
  const refY = [];
  const refGx = [];
  for (let y = ry0; y < ry1; y++) {
    const row = y * w;
    for (let x = lx0; x < lx1; x++) {
      refExg.push(exg[row + x]); refY.push(luma[row + x]); refGx.push(gx[row + x]);
    }
    for (let x = rx0; x < rx1; x++) {
      refExg.push(exg[row + x]); refY.push(luma[row + x]); refGx.push(gx[row + x]);
    }
  }
  if (!refExg.length) return null;
  const turfExg = medOf(refExg.slice());
  if (turfExg < 14) return null;

  const greenGate = Math.max(8, 0.5 * turfExg);
  const gY = [], gGx = [];
  for (let i = 0; i < refExg.length; i++) {
    if (refExg[i] >= greenGate) { gY.push(refY[i]); gGx.push(refGx[i]); }
  }
  if (gY.length < Math.max(16, Math.round(refExg.length * 0.065))) return null;
  const thExg = Math.max(10, 0.38 * turfExg);
  const thY = Math.max(22, 0.30 * medOf(gY));
  const thGx = Math.max(10, 2.8 * medOf(gGx));

  const isTurf = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (exg[i] >= thExg && luma[i] >= thY && gx[i] <= thGx) isTurf[i] = 1;
  }

  const band = Math.max(2, Math.round(h * (3 / 128)));
  const stripW = Math.max(1, Math.floor(w / 16));
  const i0 = Math.max(band, Math.round(0.32 * h));
  const i1 = Math.min(h - band - 1, Math.round(0.62 * h));
  const col = new Float32Array(h);
  const cands = [];
  for (let cx = 0; cx < w; cx += stripW) {
    const cxEnd = Math.min(w, cx + stripW);
    const invSw = 1 / (cxEnd - cx);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      let sum = 0;
      for (let x = cx; x < cxEnd; x++) sum += isTurf[row + x];
      col[y] = sum * invSw;
    }
    for (let y = i0; y <= i1; y++) {
      let above = 0, below = 0;
      for (let k = 0; k < band; k++) { above += col[y - band + k]; below += col[y + k]; }
      if (above < 0.25 * band && below >= 0.65 * band) {
        const y2End = Math.min(h, y + band * 2);
        let below2 = below;
        for (let yy = y + band; yy < y2End; yy++) below2 += col[yy];
        if (below2 >= 0.55 * (y2End - y)) {
          cands.push(y / h);
          break;
        }
      }
    }
  }
  if (cands.length < 4) return null;
  const med = medOf(cands.slice());
  const mad = medOf(cands.map((v) => Math.abs(v - med)));
  const madMax = 0.055;
  if (mad > madMax) return null;
  const conf = Math.min(1, cands.length / 10) * Math.max(0, 1 - mad / madMax);
  return { y: med, conf };
}

export function projectTrajectory(points, model, w, h, horizon = null) {
  if (!points || !(w > 0) || !(h > 0)) return [];
  const isShort = Boolean(model?.shortFlight);
  if (points.length < (isShort ? 2 : 4)) return [];
  const origin = points[0], last = points.at(-1);
  if (!Number.isFinite(origin.t) || !Number.isFinite(last.t) || !Number.isFinite(points[1].t)) return [];
  const x0 = origin.x * w, y0 = origin.y * h;
  const xl = last.x * w, yl = last.y * h, tl = last.t;
  if (!Number.isFinite(x0) || !Number.isFinite(y0) || !Number.isFinite(xl) || !Number.isFinite(yl)) return [];
  if (isShort) {
    for (let i = 1; i < points.length; i++) {
      const p = points[i];
      if (!Number.isFinite(p.t) || !Number.isFinite(p.x) || !Number.isFinite(p.y) || p.t <= points[i - 1].t) return [];
    }
    const dx = Number.isFinite(model.vx) ? model.vx : (xl - x0);
    const dy = Number.isFinite(model.vy) ? model.vy : (yl - y0);
    const vLen = Math.hypot(dx, dy);
    if (!(vLen > 1e-3) || !(dy < -0.15 * vLen)) return [];
    const ux = dx / vLen, uy = dy / vLen;
    const yStop = clamp(0.45 * h + 0.08 * (y0 - 0.65 * h), 0.44 * h, 0.48 * h);
    if (yl <= yStop + 0.015 * h) return [];
    const dist = Math.min(0.32 * h, (yl - yStop) / (-uy));
    if (!(dist > 4)) return [];
    const k = clamp(Number.isFinite(model.k) ? model.k : 10, 6, 18);
    const dur = 0.50;
    const uMax = dur / (1 + k * dur);
    const steps = 16;
    const tail = [{ t: tl, x: xl / w, y: yl / h }];
    for (let i = 1; i <= steps; i++) {
      const s = (dur * i) / steps;
      const frac = (s / (1 + k * s)) / uMax;
      const px = xl + ux * dist * frac;
      const py = yl + uy * dist * frac;
      if (!Number.isFinite(px) || !Number.isFinite(py) || px < -0.02 * w || px > 1.02 * w || py < -0.02 * h) break;
      tail.push({ t: tl + s, x: px / w, y: py / h });
    }
    return tail.length > 1 ? tail : [];
  }
  const modelStart = Number.isFinite(model?.start) ? model.start : origin.t;
  const t0Base = Math.min(modelStart, origin.t, points[1].t - 0.004);
  const slBase = tl - t0Base;
  if (slBase <= 0.02 || yl >= y0 - 0.05 * h) return [];

  const maxDim = Math.max(w, h);
  const sc = maxDim / 768;
  const fPx = 0.82 * maxDim;
  const sig2 = (1.5 * sc) ** 2;
  const c = 0.30; // quadratic drag rate rho*A*Cd*v0/(2*m), ~0.26-0.32 s^-1
  const invC = 1 / c;
  const inv2c = 0.5 / c;
  const inv2c2 = 0.5 / (c * c);
  const L0 = 1.60; // initial Magnus lift-to-weight ratio (scaled for u^-4 spin decay)
  const gMult = 1.10;
  const vz0 = 55; // representative forward launch speed (m/s)

  const m = points.length - 1;
  const tsAbs = new Float64Array(m);
  const dxAll = new Float64Array(m);
  const dyAll = new Float64Array(m);
  let ymin = y0;
  let prevT = origin.t;
  for (let i = 0; i < m; i++) {
    const p = points[i + 1];
    if (!Number.isFinite(p.t) || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !(p.t > prevT)) return [];
    prevT = p.t;
    tsAbs[i] = p.t;
    const px = p.x * w, py = p.y * h;
    dxAll[i] = px - x0;
    dyAll[i] = py - y0;
    if (py < ymin) ymin = py;
  }
  const descending = points.length >= 8 && yl > ymin + 0.025 * h;

  // Exclude a dead-stalled trailing run (pinned to a static pixel within ~1.8 px
  // for >= 0.25 s) or an early/mid-flight static-pixel freeze (<= 0.5 px for
  // >= 0.10 s before drifting onto noise). Also drop the latch frame and later
  // start the physics rollout at tsAbs[stallIdx] while keeping tail[0] at last.
  let fitN = m;
  let stallIdx = -1;
  if (fitN >= 8) {
    const lx = dxAll[fitN - 1], ly = dyAll[fitN - 1];
    let j = fitN - 1;
    while (j > 4 && Math.hypot(dxAll[j - 1] - lx, dyAll[j - 1] - ly) <= 1.8 * sc) j--;
    if (tsAbs[fitN - 1] - tsAbs[j] >= 0.25 && j >= 4 && fitN - 1 - j >= 3) {
      stallIdx = j;
      fitN = j;
    }
  }
  if (stallIdx < 0 && fitN >= 10) {
    let runStart = 0;
    for (let i = 1; i < fitN; i++) {
      if (Math.hypot(dxAll[i] - dxAll[runStart], dyAll[i] - dyAll[runStart]) > 0.5 * sc) {
        runStart = i;
      } else {
        const sRun = tsAbs[runStart] - t0Base;
        if (runStart >= 4 && sRun >= 0.12 && sRun <= 0.75 && tsAbs[i] - tsAbs[runStart] >= 0.10 && i - runStart >= 3) {
          stallIdx = runStart;
          fitN = runStart;
          break;
        }
      }
    }
  }

  // Ignore model.k if it falls outside typical camera-depth range or if a stall
  // occurred inside ShotTracker's initial 18-point launch-refit window.
  const slFitBase = tsAbs[fitN - 1] - t0Base;
  const rawMk = Number.isFinite(model?.k) ? model.k : NaN;
  const useMk = rawMk >= 3.5 && rawMk <= 36 && !(stallIdx >= 0 && stallIdx < 18);
  const kHint = clamp(useMk ? rawMk : 12, 3, 32);
  const kLo = slFitBase >= 0.45 && useMk ? Math.max(3, Math.round(kHint * 0.45)) : 3;
  const kHi = slFitBase >= 0.45 && useMk ? Math.min(40, Math.round(kHint * 1.9)) : 32;
  const kPrior = useMk ? (slFitBase >= 0.35 ? kHint : 0.6 * kHint + 0.4 * 12) : 12;
  const sigLogK = (useMk ? 0.25 : 0.45) + 0.30 * Math.min(1, slFitBase / 0.8);

  const s1Base = tsAbs[0] - t0Base;
  const tLo = -0.010;
  const tHi = Math.min(s1Base > 0.04 ? 0.025 : 0.010, s1Base - 0.004);
  const tSteps = tHi > tLo + 1e-4 ? 5 : 1;

  const dArr = new Float64Array(fitN);
  const gArr = new Float64Array(fitN);
  const mArr = new Float64Array(fitN);
  const wTime = new Float64Array(fitN);
  const wt = new Float64Array(fitN);
  const rMag = new Float64Array(fitN);
  const rSort = new Float64Array(fitN);

  const solve2 = (sUU, sUQ, sQQ, sUY, sQY, a0, sigA) => {
    const lam = sig2 / (sigA * sigA);
    const qq = sQQ + lam, qy = sQY + lam * a0;
    const det = sUU * qq - sUQ * sUQ;
    if (Math.abs(det) < 1e-18) return [sUY / Math.max(1e-12, sUU), a0];
    return [(qq * sUY - sUQ * qy) / det, (-sUQ * sUY + sUU * qy) / det];
  };

  let best = null;
  for (let ti = 0; ti < tSteps; ti++) {
    const dt0 = tSteps === 1 ? 0 : tLo + ((tHi - tLo) * ti) / (tSteps - 1);
    const t0 = t0Base + dt0;
    if (tsAbs[0] - t0 < 0.003) continue;
    const slFit = tsAbs[fitN - 1] - t0;
    const invSl = 1 / Math.max(0.05, slFit);
    let prevS = 0;
    for (let i = 0; i < fitN; i++) {
      const s = tsAbs[i] - t0;
      const cs = c * s;
      const lnU = Math.log1p(cs);
      const d = lnU * invC;
      const invU = 1 / (1 + cs);
      dArr[i] = d;
      gArr[i] = 0.25 * s * s + (s - d) * inv2c;
      mArr[i] = (lnU - 0.5 * cs * (2 + cs) * invU * invU) * inv2c2;
      const dt = s - prevS;
      prevS = s;
      // Time-step normalization keeps prior strength consistent from 24 to 120 fps.
      wTime[i] = clamp(dt / 0.02, 0.25, 4.0) * (0.75 + 0.85 * s * invSl);
    }
    const tPrior = (dt0 / 0.010) ** 2;

    for (let k = kLo; k <= kHi; k++) {
      const g0 = (gMult * fPx * 9.81 * k) / vz0;
      const aL0 = L0 * g0;
      const sg = g0 * 0.22;
      const sL = g0 * 0.35;
      const sax = g0 * 0.22;
      const ivV = sig2 / ((1e5 * sc) ** 2);
      const ivG = sig2 / (sg * sg);
      const ivL = sig2 / (sL * sL);
      const kPriorTerm = (Math.log(k / kPrior) / sigLogK) ** 2;

      for (let i = 0; i < fitN; i++) wt[i] = wTime[i];
      let vx = 0, ax = 0, vy = 0, g = g0, aL = aL0;
      const iters = fitN >= 8 ? 2 : 1;
      for (let it = 0; it < iters; it++) {
        let u2 = 0, ug = 0, um = 0, g2 = 0, gm = 0, m2 = 0;
        let uy = 0, gy = 0, my = 0, ux = 0, mx = 0;
        for (let i = 0; i < fitN; i++) {
          const invZ = 1 / (1 + k * dArr[i]);
          const u = dArr[i] * invZ, gv = gArr[i] * invZ, mv = mArr[i] * invZ;
          const wi = wt[i], dy = dyAll[i], dx = dxAll[i];
          const wu = wi * u, wg = wi * gv, wm = wi * mv;
          u2 += wu * u; ug += wu * gv; um += wu * mv;
          g2 += wg * gv; gm += wg * mv; m2 += wm * mv;
          uy += wu * dy; gy += wg * dy; my += wm * dy;
          ux += wu * dx; mx += wm * dx;
        }
        const sol = solveSym3(u2 + ivV, ug, -um, g2 + ivG, -gm, m2 + ivL, uy, gy + ivG * g0, -my + ivL * aL0);
        if (sol) { vy = sol[0]; g = sol[1]; aL = sol[2]; }
        else { vy = uy / Math.max(1e-12, u2); g = g0; aL = aL0; }

        const gc = clamp(g, 0.65 * g0, 1.9 * g0);
        const aLc = clamp(aL, 0.15 * gc, 2.1 * gc);
        if (gc !== g || aLc !== aL) {
          g = gc; aL = aLc;
          // Re-solve vy against the clamped (g, aL) so residuals stay unbiased.
          vy = (uy - g * ug + aL * um) / Math.max(1e-12, u2);
        }

        [vx, ax] = solve2(u2, um, m2, ux, mx, 0, sax);
        const axLim = g0 * 0.75;
        if (Math.abs(ax) > axLim) {
          ax = clamp(ax, -axLim, axLim);
          vx = (ux - ax * um) / Math.max(1e-12, u2);
        }

        if (it === 0 && iters === 2) {
          for (let i = 0; i < fitN; i++) {
            const invZ = 1 / (1 + k * dArr[i]);
            const rx = (vx * dArr[i] + ax * mArr[i]) * invZ - dxAll[i];
            const ry = (vy * dArr[i] + g * gArr[i] - aL * mArr[i]) * invZ - dyAll[i];
            const rm = Math.hypot(rx, ry);
            rMag[i] = rm; rSort[i] = rm;
          }
          rSort.sort();
          const delta = Math.max(2.5 * sc, 2.0 * rSort[fitN >> 1]);
          for (let i = 0; i < fitN; i++) {
            wt[i] = rMag[i] <= delta ? wTime[i] : (wTime[i] * delta) / rMag[i];
          }
        }
      }
      if (!Number.isFinite(vy) || vy >= -30 * sc) continue;
      let err = 0;
      for (let i = 0; i < fitN; i++) {
        const invZ = 1 / (1 + k * dArr[i]);
        const rx = (vx * dArr[i] + ax * mArr[i]) * invZ - dxAll[i];
        const ry = (vy * dArr[i] + g * gArr[i] - aL * mArr[i]) * invZ - dyAll[i];
        err += wt[i] * (rx * rx + ry * ry);
      }
      const nll = err / sig2 + ((g - g0) / sg) ** 2 + ((aL - aL0) / sL) ** 2 + (ax / sax) ** 2 + kPriorTerm + tPrior;
      if (!best || nll < best.nll) best = { nll, k, vx, ax, vy, g, aL, g0, t0 };
    }
  }
  if (!best) return [];

  const { k, vx, ax, vy, g, aL, g0, t0 } = best;
  const sAnchor = stallIdx >= 0 ? tsAbs[stallIdx] - t0 : tl - t0;
  const evalRaw = (s) => {
    const cs = c * s;
    const lnU = Math.log1p(cs);
    const d = lnU * invC;
    const invU = 1 / (1 + cs);
    const invZ = 1 / (1 + k * d);
    const gv = 0.25 * s * s + (s - d) * inv2c;
    const mv = (lnU - 0.5 * cs * (2 + cs) * invU * invU) * inv2c2;
    return [x0 + (vx * d + ax * mv) * invZ, y0 + (vy * d + g * gv - aL * mv) * invZ, invZ];
  };
  const [rxl, ryl] = evalRaw(sAnchor);
  const ox = xl - rxl, oy = yl - ryl;

  // Estimate predicted apex y (normalized) to place the landing horizon from
  // tee framing (capped at 0.80 where closer/elevated cameras keep the horizon
  // near mid-frame) and shot height (low/short shots land below the far horizon).
  const rise = clamp((y0 - ymin) / h - 0.45, 0, 1);
  const sCap = clamp(Math.max(sAnchor + 2.2, 5.8 + 0.8 * rise), sAnchor + 2.0, 6.6);
  let yApex = ymin;
  for (let i = 1; i <= 80; i++) {
    const ss = sAnchor + ((sCap - sAnchor) * i) / 80;
    const [, ry] = evalRaw(ss);
    const py = ry + oy;
    if (py < yApex) yApex = py;
  }
  const y0Eff = Math.min(y0 / h, 0.80);
  const yApNorm = clamp(yApex / h, 0, 0.70);
  let yLand = clamp((0.02 + 0.55 * y0Eff + 0.17 * yApNorm) * h, 0.41 * h, 0.58 * h);
  if (horizon && Number.isFinite(horizon.y) && Number.isFinite(horizon.conf) && horizon.conf > 0) {
    const yh = clamp(horizon.y, 0.30, 0.65);
    const yf = yLand / h;
    const diff = yh - yf;
    // Smooth Cauchy blend toward the measured turf horizon; slightly tighter
    // downward so foreground shadows/ponds do not push landing into the ground.
    const c0 = clamp(horizon.conf, 0, 1);
    const sig = diff <= 0 ? 0.14 : 0.10;
    const weight = (diff > 0.025 && c0 < 0.35) ? 0 : c0 / (1 + (diff / sig) ** 2);
    yLand = (yf + weight * diff) * h;
  }
  // If the ball is already observed descending at or below yLand (e.g. a low or
  // chunked shot landing short of the far horizon), stop at the last observed point
  // instead of extending a projected stub into the ground.
  if (descending && yl >= yLand) return [];

  // C2-continuous late-flight spin-decay fallback (zero position, slope, or
  // curvature jump at s = sAnchor) only when the unconstrained model exceeds sCap.
  const smoothDrop = (s, eg) => {
    const e = s - sAnchor;
    if (e <= 0 || eg <= 0) return 0;
    return (0.5 * eg * e * e * e) / (e + 0.7);
  };
  const yAt = (s, eg) => {
    const [, ry, invZ] = evalRaw(s);
    return ry + oy + smoothDrop(s, eg) * invZ;
  };
  let extraG = 0;
  if (yAt(sCap, 0) < yLand) {
    let lo = 0, hi = Math.max(8000 * sc, 5 * g0);
    for (let i = 0; i < 20; i++) {
      const mid = 0.5 * (lo + hi);
      if (yAt(sCap, mid) < yLand) lo = mid; else hi = mid;
    }
    extraG = hi;
  }

  const tail = [{ t: tl, x: last.x, y: last.y }];
  const step = 0.035;
  let prevY = yl;
  let roseAbove = yl < yLand;
  let hasDescended = descending;
  for (let n = 1; n <= 220; n++) {
    const e = n * step;
    const s = sAnchor + e;
    const [rx, ry, invZ] = evalRaw(s);
    const px = rx + ox;
    const py = ry + oy + smoothDrop(s, extraG) * invZ;
    if (!Number.isFinite(px) || !Number.isFinite(py)) break;
    if (py < -0.55 * h) break;
    if (px < 0 || px > w) {
      const prevX = tail.at(-1).x * w;
      const dx = px - prevX;
      if (Math.abs(dx) > 1e-6) {
        const edge = px < 0 ? 0 : w;
        const frac = clamp((edge - prevX) / dx, 1e-4, 1);
        tail.push({ t: tl + (n - 1 + frac) * step, x: edge / w, y: (prevY + frac * (py - prevY)) / h });
      }
      break;
    }
    if (py < yLand) roseAbove = true;
    if (py > prevY) hasDescended = true;
    if (py >= yLand && py >= prevY && (roseAbove || (hasDescended && e > 0.15))) {
      if (prevY < yLand) {
        const frac = clamp((yLand - prevY) / Math.max(1e-6, py - prevY), 1e-4, 1);
        const lx = tail.at(-1).x * w + frac * (px - tail.at(-1).x * w);
        tail.push({ t: tl + (n - 1 + frac) * step, x: lx / w, y: yLand / h });
      } else {
        tail.push({ t: tl + e, x: px / w, y: py / h });
      }
      break;
    }
    tail.push({ t: tl + e, x: px / w, y: py / h });
    prevY = py;
  }
  while (tail.length > 2 && tail.at(-1).y < -0.02 && tail.at(-2).y < -0.02) tail.pop();
  return tail.length > 1 ? tail : [];
}
