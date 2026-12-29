// Minimal, zero-dependency ISO BMFF (MP4/MOV/M4V) video track demuxer for
// WebCodecs VideoDecoder. Streams only top-level box headers and the moov atom
// so large 4K/120 fps clips never need to be buffered whole in memory.

const MAX_MOOV_BYTES = 32 * 1024 * 1024;
const TOP_TYPES = new Set(["ftyp", "free", "skip", "wide", "mdat", "moov", "uuid", "meta", "pdin"]);
const VIDEO_ENTRIES = new Set(["avc1", "avc3", "hvc1", "hev1"]);

function fourcc(view, pos) {
  return String.fromCharCode(
    view.getUint8(pos), view.getUint8(pos + 1),
    view.getUint8(pos + 2), view.getUint8(pos + 3),
  );
}

function readU64(view, pos) {
  return view.getUint32(pos) * 0x100000000 + view.getUint32(pos + 4);
}

function hex2(n) {
  return n.toString(16).toUpperCase().padStart(2, "0");
}

function* iterBoxes(view, start, end) {
  let pos = start;
  while (pos + 8 <= end) {
    let size = view.getUint32(pos);
    const type = fourcc(view, pos + 4);
    let header = 8;
    if (size === 1) {
      if (pos + 16 > end) break;
      size = readU64(view, pos + 8);
      header = 16;
    } else if (size === 0) {
      size = end - pos;
    }
    if (size < header || pos + size > end) break;
    yield { type, start: pos + header, end: pos + size };
    pos += size;
  }
}

function findBox(view, start, end, target) {
  for (const box of iterBoxes(view, start, end)) {
    if (box.type === target) return box;
  }
  return null;
}

// Build RFC 6381 / ISO 14496-15 HEVC codec string from hvcC payload bytes.
function hevcCodec(entryType, b) {
  if (b.length < 13) return null;
  const general = b[1];
  const space = ["", "A", "B", "C"][general >> 6];
  const tier = (general & 0x20) ? "H" : "L";
  const profile = general & 0x1f;
  const compat = ((b[2] << 24) | (b[3] << 16) | (b[4] << 8) | b[5]) >>> 0;
  let reversed = 0;
  for (let i = 0; i < 32; i++) {
    if ((compat >>> i) & 1) reversed = (reversed | (1 << (31 - i))) >>> 0;
  }
  const level = b[12];
  const parts = [entryType, `${space}${profile}`, reversed.toString(16).toUpperCase(), `${tier}${level}`];
  let lastNonZero = -1;
  for (let i = 5; i >= 0; i--) {
    if (b[6 + i] !== 0) { lastNonZero = i; break; }
  }
  for (let i = 0; i <= lastNonZero; i++) parts.push(hex2(b[6 + i]));
  return parts.join(".");
}

function parseRotation(view, box) {
  if (!box || box.end - box.start < 76) return 0;
  const version = view.getUint8(box.start);
  const mat = box.start + (version === 1 ? 52 : 40);
  if (mat + 16 > box.end) return 0;
  const a = view.getInt32(mat);
  const b = view.getInt32(mat + 4);
  const deg = Math.round((Math.atan2(b, a) * 180) / Math.PI);
  const norm = ((deg % 360) + 360) % 360;
  if (norm >= 45 && norm < 135) return 90;
  if (norm >= 135 && norm < 225) return 180;
  if (norm >= 225 && norm < 315) return 270;
  return 0;
}

function parseVideoEntry(bytes, view, stsd) {
  if (!stsd || stsd.end - stsd.start < 16) return null;
  const count = view.getUint32(stsd.start + 4);
  if (count < 1) return null;
  for (const entry of iterBoxes(view, stsd.start + 8, stsd.end)) {
    if (!VIDEO_ENTRIES.has(entry.type) || entry.end - entry.start < 78) continue;
    const width = view.getUint16(entry.start + 24);
    const height = view.getUint16(entry.start + 26);
    const want = entry.type.startsWith("avc") ? "avcC" : "hvcC";
    const cfg = findBox(view, entry.start + 78, entry.end, want);
    if (!cfg) continue;
    const description = bytes.slice(cfg.start, cfg.end);
    let codec = null;
    if (want === "avcC") {
      if (description.length < 4) continue;
      codec = `${entry.type}.${hex2(description[1])}${hex2(description[2])}${hex2(description[3])}`;
    } else {
      codec = hevcCodec(entry.type, description);
    }
    if (!codec || !width || !height) continue;
    return { codec, description, width, height };
  }
  return null;
}

// Parse a moov payload (bytes strictly inside the moov box header).
// Exported separately so tests can verify the exact JS demuxer in V8.
export function parseMoov(moovBytes, fileSize = Infinity, quickTime = false) {
  const bytes = moovBytes instanceof Uint8Array ? moovBytes : new Uint8Array(moovBytes);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (findBox(view, 0, bytes.byteLength, "mvex")) return null; // Fragmented MP4 unsupported.

  let chosen = null;
  for (const trak of iterBoxes(view, 0, bytes.byteLength)) {
    if (trak.type !== "trak") continue;
    const mdia = findBox(view, trak.start, trak.end, "mdia");
    if (!mdia) continue;
    const hdlr = findBox(view, mdia.start, mdia.end, "hdlr");
    if (!hdlr || hdlr.end - hdlr.start < 12) continue;
    if (fourcc(view, hdlr.start + 8) !== "vide") continue;
    chosen = { trak, mdia };
    break;
  }
  if (!chosen) return null;

  const { trak, mdia } = chosen;
  const rotation = parseRotation(view, findBox(view, trak.start, trak.end, "tkhd"));

  const mdhd = findBox(view, mdia.start, mdia.end, "mdhd");
  if (!mdhd || mdhd.end - mdhd.start < 20) return null;
  const mdhdVer = view.getUint8(mdhd.start);
  const timescale = mdhdVer === 1
    ? (mdhd.end - mdhd.start >= 32 ? view.getUint32(mdhd.start + 20) : 0)
    : view.getUint32(mdhd.start + 12);
  if (!timescale) return null;

  const minf = findBox(view, mdia.start, mdia.end, "minf");
  const stbl = minf && findBox(view, minf.start, minf.end, "stbl");
  if (!stbl) return null;

  const video = parseVideoEntry(bytes, view, findBox(view, stbl.start, stbl.end, "stsd"));
  if (!video) return null;

  // Sample sizes (stsz).
  const stsz = findBox(view, stbl.start, stbl.end, "stsz");
  if (!stsz || stsz.end - stsz.start < 12) return null;
  const fixedSize = view.getUint32(stsz.start + 4);
  const sampleCount = view.getUint32(stsz.start + 8);
  if (!sampleCount || sampleCount > 200000) return null;
  const sizes = new Uint32Array(sampleCount);
  if (fixedSize > 0) {
    sizes.fill(fixedSize);
  } else {
    if (stsz.start + 12 + sampleCount * 4 > stsz.end) return null;
    for (let i = 0; i < sampleCount; i++) sizes[i] = view.getUint32(stsz.start + 12 + i * 4);
  }

  // Chunk offsets (stco or co64).
  const stco = findBox(view, stbl.start, stbl.end, "stco");
  const co64 = !stco ? findBox(view, stbl.start, stbl.end, "co64") : null;
  const chunkBox = stco || co64;
  if (!chunkBox || chunkBox.end - chunkBox.start < 8) return null;
  const chunkCount = view.getUint32(chunkBox.start + 4);
  const chunkEntryBytes = stco ? 4 : 8;
  if (!chunkCount || chunkBox.start + 8 + chunkCount * chunkEntryBytes > chunkBox.end) return null;
  const chunkOffsets = new Float64Array(chunkCount);
  for (let i = 0; i < chunkCount; i++) {
    const p = chunkBox.start + 8 + i * chunkEntryBytes;
    chunkOffsets[i] = stco ? view.getUint32(p) : readU64(view, p);
  }

  // Sample-to-chunk (stsc).
  const stsc = findBox(view, stbl.start, stbl.end, "stsc");
  if (!stsc || stsc.end - stsc.start < 8) return null;
  const stscCount = view.getUint32(stsc.start + 4);
  if (!stscCount || stsc.start + 8 + stscCount * 12 > stsc.end) return null;
  const stscEntries = [];
  for (let i = 0; i < stscCount; i++) {
    const p = stsc.start + 8 + i * 12;
    stscEntries.push({ firstChunk: view.getUint32(p), perChunk: view.getUint32(p + 4) });
  }
  const offsets = new Float64Array(sampleCount);
  let sampleIdx = 0;
  for (let e = 0; e < stscEntries.length && sampleIdx < sampleCount; e++) {
    const first = stscEntries[e].firstChunk - 1;
    const last = e + 1 < stscEntries.length ? stscEntries[e + 1].firstChunk - 1 : chunkCount;
    const per = stscEntries[e].perChunk;
    for (let c = first; c < last && c < chunkCount && sampleIdx < sampleCount; c++) {
      let off = chunkOffsets[c];
      for (let k = 0; k < per && sampleIdx < sampleCount; k++) {
        if (off + sizes[sampleIdx] > fileSize) return null;
        offsets[sampleIdx] = off;
        off += sizes[sampleIdx];
        sampleIdx++;
      }
    }
  }
  if (sampleIdx !== sampleCount) return null;

  // Decoding timestamps (stts).
  const stts = findBox(view, stbl.start, stbl.end, "stts");
  if (!stts || stts.end - stts.start < 8) return null;
  const sttsCount = view.getUint32(stts.start + 4);
  if (stts.start + 8 + sttsCount * 8 > stts.end) return null;
  const dts = new Float64Array(sampleCount);
  const durations = new Float64Array(sampleCount);
  let curDts = 0, ti = 0;
  for (let i = 0; i < sttsCount && ti < sampleCount; i++) {
    const p = stts.start + 8 + i * 8;
    const cnt = view.getUint32(p);
    const delta = view.getUint32(p + 4);
    for (let k = 0; k < cnt && ti < sampleCount; k++) {
      dts[ti] = curDts;
      durations[ti] = delta;
      curDts += delta;
      ti++;
    }
  }
  if (ti !== sampleCount) return null;

  // Composition offsets (ctts, optional).
  const ctts = findBox(view, stbl.start, stbl.end, "ctts");
  const pts = new Float64Array(dts);
  let hasCtts = false;
  if (ctts && ctts.end - ctts.start >= 8) {
    // QuickTime writers can encode signed offsets in a version-0 ctts.
    // ISO MP4 version 0 still requires unsigned offsets.
    const signed = quickTime || view.getUint8(ctts.start) === 1;
    const cnt = view.getUint32(ctts.start + 4);
    if (ctts.start + 8 + cnt * 8 <= ctts.end) {
      hasCtts = true;
      let ci = 0;
      for (let i = 0; i < cnt && ci < sampleCount; i++) {
        const p = ctts.start + 8 + i * 8;
        const run = view.getUint32(p);
        const off = signed ? view.getInt32(p + 4) : view.getUint32(p + 4);
        for (let k = 0; k < run && ci < sampleCount; k++) pts[ci++] += off;
      }
    }
  }
  let minPts = Infinity;
  for (let i = 0; i < sampleCount; i++) if (pts[i] < minPts) minPts = pts[i];
  if (Number.isFinite(minPts) && minPts !== 0) {
    for (let i = 0; i < sampleCount; i++) pts[i] -= minPts;
  }

  // Sync / keyframe table (stss, optional; if absent, every sample is a sync sample).
  const stss = findBox(view, stbl.start, stbl.end, "stss");
  let keys = null;
  if (stss && stss.end - stss.start >= 8) {
    const cnt = view.getUint32(stss.start + 4);
    if (stss.start + 8 + cnt * 4 <= stss.end) {
      keys = new Uint8Array(sampleCount);
      for (let i = 0; i < cnt; i++) {
        const idx = view.getUint32(stss.start + 8 + i * 4) - 1;
        if (idx >= 0 && idx < sampleCount) keys[idx] = 1;
      }
    }
  }

  const samples = new Array(sampleCount);
  const toUs = 1e6 / timescale;
  for (let i = 0; i < sampleCount; i++) {
    samples[i] = {
      offset: offsets[i],
      size: sizes[i],
      timestamp: Math.round(pts[i] * toUs),
      duration: Math.max(1, Math.round(durations[i] * toUs)),
      key: keys ? keys[i] === 1 : true,
    };
  }
  const duration = curDts / timescale;
  const rawFps = duration > 0 ? sampleCount / duration : 30;
  const fps = rawFps >= 1 && rawFps <= 1000 ? rawFps : 30;

  return {
    codec: video.codec,
    description: video.description,
    width: video.width,
    height: video.height,
    rotation,
    timescale,
    fps,
    duration,
    hasCtts,
    samples,
  };
}

export async function demuxMp4(file) {
  if (!file || file.size < 16) return null;
  let pos = 0;
  let quickTime = false;
  while (pos + 8 <= file.size) {
    const hdrBuf = await file.slice(pos, Math.min(file.size, pos + 20)).arrayBuffer();
    if (hdrBuf.byteLength < 8) return null;
    const view = new DataView(hdrBuf);
    let size = view.getUint32(0);
    const type = fourcc(view, 4);
    let header = 8;
    if (pos === 0 && !TOP_TYPES.has(type)) return null;
    if (size === 1) {
      if (hdrBuf.byteLength < 16) return null;
      size = readU64(view, 8);
      header = 16;
    } else if (size === 0) {
      size = file.size - pos;
    }
    if (size < header || pos + size > file.size) return null;
    if (type === "ftyp" && size >= header + 4) quickTime = fourcc(view, header) === "qt  ";
    if (type === "moov") {
      const payloadSize = size - header;
      if (payloadSize > MAX_MOOV_BYTES) return null;
      const moovBuf = await file.slice(pos + header, pos + size).arrayBuffer();
      return parseMoov(new Uint8Array(moovBuf), file.size, quickTime);
    }
    pos += size;
  }
  return null;
}
