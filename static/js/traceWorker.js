// Dedicated Web Worker running WebCodecs video tracing and live-camera
// ShotTracker off the main UI thread so previews and controls stay smooth.

import { ShotTracker, projectTrajectory } from "./shotTracker.js";
import { traceWithWebCodecs } from "./webcodecsTracer.js";

const fileAborts = new Map();
let liveTracker = null;
let liveW = 0, liveH = 0;

self.onmessage = async ({ data }) => {
  if (!data) return;

  if (data.type === "traceFile") {
    const { id, file } = data;
    const ctrl = new AbortController();
    fileAborts.set(id, ctrl);
    try {
      const result = await traceWithWebCodecs(file, {
        signal: ctrl.signal,
        onProgress: (pct) => self.postMessage({ type: "progress", id, pct }),
      });
      self.postMessage({ type: "done", id, result });
    } catch (err) {
      if (err?.name === "AbortError") {
        self.postMessage({ type: "aborted", id });
      } else {
        self.postMessage({ type: "done", id, result: null, error: String(err?.message || err) });
      }
    } finally {
      fileAborts.delete(id);
    }
    return;
  }

  if (data.type === "abortFile") {
    fileAborts.get(data.id)?.abort();
    return;
  }

  if (data.type === "liveInit") {
    liveW = data.w;
    liveH = data.h;
    liveTracker = new ShotTracker(liveW, liveH);
    return;
  }

  if (data.type === "liveReset") {
    if (liveTracker) liveTracker.reset();
    else if (liveW && liveH) liveTracker = new ShotTracker(liveW, liveH);
    return;
  }

  if (data.type === "liveStop") {
    liveTracker = null;
    liveW = liveH = 0;
    return;
  }

  if (data.type === "liveFrame") {
    const { seq, buf, t } = data;
    const gray = new Uint8Array(buf);
    if (!liveTracker || gray.length !== liveW * liveH) {
      self.postMessage({ type: "liveState", seq, buf, ignored: true }, [buf]);
      return;
    }
    try {
      liveTracker.push(gray, t);
      const phase = liveTracker.phase;
      const sendPts = phase === "tracking" || phase === "held";
      const points = sendPts ? liveTracker.points : null;
      const tail = phase === "held" && (points.length >= 4 || (points.length >= 2 && liveTracker.model?.shortFlight))
        ? projectTrajectory(points, liveTracker.model, liveW, liveH)
        : null;
      self.postMessage({
        type: "liveState",
        seq,
        t,
        phase,
        points,
        model: phase === "held" ? liveTracker.model : null,
        tail,
        confirmedAt: Number.isFinite(liveTracker.confirmedAt) ? liveTracker.confirmedAt : null,
        buf,
      }, [buf]);
    } catch (err) {
      self.postMessage({ type: "liveState", seq, buf, error: String(err?.message || err) }, [buf]);
    }
  }
};
