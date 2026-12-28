// Exact fractional INTER_AREA downscaling + rotation + BT.601 grayscale conversion.
// Prefers a WebGL2 shader that packs 4 grayscale pixels per RGBA output texel
// (cutting readback 4x to rw*rh bytes with zero CPU luma loop and zero full-frame
// 4K/1080p YUV copy), with a fast separable CPU INTER_AREA fallback for Y planes.

const VERT_SRC = `#version 300 es
out vec2 v_uv;
void main() {
  vec2 p = vec2((gl_VertexID == 1) ? 3.0 : -1.0, (gl_VertexID == 2) ? 3.0 : -1.0);
  v_uv = 0.5 * (p + 1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const FRAG_SRC = `#version 300 es
precision highp float;
precision highp int;
uniform sampler2D u_tex;
uniform vec2 u_srcSize;
uniform vec2 u_dstSize;
uniform int u_rot;
out vec4 o_luma;

float sampleBox(float ox, float oy) {
  float rw = u_dstSize.x;
  float rh = u_dstSize.y;
  float u0, u1, v0, v1;
  if (u_rot == 0) {
    u0 = ox / rw; u1 = (ox + 1.0) / rw;
    v0 = oy / rh; v1 = (oy + 1.0) / rh;
  } else if (u_rot == 1) {
    u0 = oy / rh; u1 = (oy + 1.0) / rh;
    v0 = (rw - 1.0 - ox) / rw; v1 = (rw - ox) / rw;
  } else if (u_rot == 2) {
    u0 = (rw - 1.0 - ox) / rw; u1 = (rw - ox) / rw;
    v0 = (rh - 1.0 - oy) / rh; v1 = (rh - oy) / rh;
  } else {
    u0 = (rh - 1.0 - oy) / rh; u1 = (rh - oy) / rh;
    v0 = ox / rw; v1 = (ox + 1.0) / rw;
  }
  float sx0 = u0 * u_srcSize.x, sx1 = u1 * u_srcSize.x;
  float sy0 = v0 * u_srcSize.y, sy1 = v1 * u_srcSize.y;
  int ix0 = int(floor(sx0));
  int ix1 = int(ceil(sx1)) - 1;
  int iy0 = int(floor(sy0));
  int iy1 = int(ceil(sy1)) - 1;
  int maxX = int(u_srcSize.x) - 1;
  int maxY = int(u_srcSize.y) - 1;
  int stepX = max(1, (ix1 - ix0 + 8) / 8);
  int stepY = max(1, (iy1 - iy0 + 8) / 8);
  float sum = 0.0;
  float wsum = 0.0;
  for (int j = 0; j < 8; j++) {
    int y = iy0 + j * stepY;
    if (y > iy1) break;
    float wy = min(sy1, float(y + stepY)) - max(sy0, float(y));
    int cy = clamp(y, 0, maxY);
    for (int i = 0; i < 8; i++) {
      int x = ix0 + i * stepX;
      if (x > ix1) break;
      float wx = min(sx1, float(x + stepX)) - max(sx0, float(x));
      float w = wx * wy;
      vec3 rgb = texelFetch(u_tex, ivec2(clamp(x, 0, maxX), cy), 0).rgb;
      sum += dot(rgb, vec3(0.299, 0.587, 0.114)) * w;
      wsum += w;
    }
  }
  return wsum > 0.0 ? clamp(sum / wsum, 0.0, 1.0) : 0.0;
}

void main() {
  // With UNPACK_FLIP_Y_WEBGL = false, texture y = 0 is the top image row, and
  // readPixels writes gl_FragCoord.y = 0.5 into output byte row 0.
  float px = floor(gl_FragCoord.x) * 4.0;
  float oy = floor(gl_FragCoord.y);
  float mx = u_dstSize.x - 1.0;
  o_luma = vec4(
    sampleBox(min(px, mx), oy),
    sampleBox(min(px + 1.0, mx), oy),
    sampleBox(min(px + 2.0, mx), oy),
    sampleBox(min(px + 3.0, mx), oy)
  );
}`;

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    gl.deleteShader(sh);
    return null;
  }
  return sh;
}

// Create a GPU WebGL2 packed-RGBA luma grabber (works on both DOM and Worker OffscreenCanvas).
// Returns null if WebGL2 is unavailable.
export function createGlLumaGrabber(rw, rh) {
  const pw = Math.ceil(rw / 4);
  let canvas, gl;
  try {
    canvas = typeof OffscreenCanvas === "function"
      ? new OffscreenCanvas(pw, rh)
      : (typeof document !== "undefined"
        ? Object.assign(document.createElement("canvas"), { width: pw, height: rh })
        : null);
    if (!canvas) return null;
    gl = canvas.getContext("webgl2", {
      alpha: true, depth: false, stencil: false, antialias: false,
      premultipliedAlpha: false, preserveDrawingBuffer: false,
      powerPreference: "high-performance",
    });
    if (!gl) return null;
  } catch {
    return null;
  }

  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SRC);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SRC);
  if (!vs || !fs) return null;
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }

  const tex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);

  gl.useProgram(prog);
  gl.uniform1i(gl.getUniformLocation(prog, "u_tex"), 0);
  gl.uniform2f(gl.getUniformLocation(prog, "u_dstSize"), rw, rh);
  const uSrcSize = gl.getUniformLocation(prog, "u_srcSize");
  const uRot = gl.getUniformLocation(prog, "u_rot");
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  // Render into an explicit RGBA8 FBO so the alpha channel (every 4th luma pixel)
  // is never altered by a default canvas backbuffer's alpha/compositor path.
  const outTex = gl.createTexture();
  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, outTex);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, pw, rh);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, outTex, 0);
  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(outTex);
    gl.deleteTexture(tex);
    gl.deleteVertexArray(vao);
    gl.deleteProgram(prog);
    return null;
  }
  gl.activeTexture(gl.TEXTURE0);
  gl.viewport(0, 0, pw, rh);
  gl.disable(gl.BLEND);
  gl.disable(gl.DEPTH_TEST);

  const packed = rw % 4 === 0 ? null : new Uint8Array(pw * 4 * rh);
  const rowBytes = pw * 4;
  let lastW = 0, lastH = 0, lastRot = -1, checked = false;

  return {
    grab(source, srcW, srcH, rotation, dst) {
      if (gl.isContextLost()) return false;
      const rotIdx = (((rotation % 360) + 360) % 360 / 90) | 0;
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, source);
      if (srcW !== lastW || srcH !== lastH) {
        gl.uniform2f(uSrcSize, srcW, srcH);
        lastW = srcW; lastH = srcH;
      }
      if (rotIdx !== lastRot) {
        gl.uniform1i(uRot, rotIdx);
        lastRot = rotIdx;
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      if (!packed) {
        gl.readPixels(0, 0, pw, rh, gl.RGBA, gl.UNSIGNED_BYTE, dst);
      } else {
        gl.readPixels(0, 0, pw, rh, gl.RGBA, gl.UNSIGNED_BYTE, packed);
        for (let y = 0; y < rh; y++) {
          dst.set(packed.subarray(y * rowBytes, y * rowBytes + rw), y * rw);
        }
      }
      if (!checked) {
        checked = true;
        if (gl.getError() !== gl.NO_ERROR) return false;
      }
      return true;
    },
    dispose() {
      try {
        gl.deleteFramebuffer(fbo);
        gl.deleteTexture(outTex);
        gl.deleteTexture(tex);
        gl.deleteVertexArray(vao);
        gl.deleteProgram(prog);
        gl.getExtension("WEBGL_lose_context")?.loseContext();
      } catch { /* Ignore cleanup errors */ }
    },
  };
}

// Build a precomputed 1D fractional INTER_AREA kernel table mapping `srcN -> dstN`.
function buildAreaAxis(srcN, dstN, flip) {
  const maxTaps = Math.max(1, Math.min(8, Math.ceil(srcN / dstN) + 1));
  const starts = new Int32Array(dstN);
  const counts = new Uint8Array(dstN);
  const weights = new Float32Array(dstN * maxTaps);
  const scale = srcN / dstN;
  const step = Math.max(1, Math.ceil((scale + 1) / maxTaps));
  for (let o = 0; o < dstN; o++) {
    const a = flip ? dstN - 1 - o : o;
    const s0 = a * scale, s1 = (a + 1) * scale;
    const i0 = Math.floor(s0);
    const i1 = Math.min(srcN - 1, Math.ceil(s1) - 1);
    starts[o] = i0;
    let c = 0, wsum = 0;
    const base = o * maxTaps;
    for (let i = i0; i <= i1 && c < maxTaps; i += step) {
      const w = Math.min(s1, i + step) - Math.max(s0, i);
      weights[base + c] = w;
      wsum += w;
      c++;
    }
    const inv = wsum > 0 ? 1 / wsum : 0;
    for (let k = 0; k < c; k++) weights[base + k] *= inv;
    counts[o] = c;
  }
  return { starts, counts, weights, maxTaps, step };
}

// Fast separable fractional INTER_AREA CPU downscaler for an 8-bit luma Y plane
// (matches cv2.INTER_AREA closely and uses row-major access + tiled transpose).
export function createCpuAreaDownsampler(cw, ch, rotation, rw, rh) {
  const rot = ((rotation % 360) + 360) % 360;
  const swapped = rot === 90 || rot === 270;
  const outW = swapped ? rh : rw;
  const outH = swapped ? rw : rh;
  const flipX = rot === 180 || rot === 270;
  const flipY = rot === 180 || rot === 90;
  const ax = buildAreaAxis(cw, outW, flipX);
  const ay = buildAreaAxis(ch, outH, flipY);
  const hBuf = new Float32Array(outW * ch);
  const acc = new Float32Array(outW);
  const tmp = swapped ? new Uint8Array(outW * outH) : null;

  return (src, offset, stride, vx, vy, lut, dst) => {
    const { starts: xs, counts: xc, weights: xw, maxTaps: xm, step: xst } = ax;
    const { starts: ys, counts: yc, weights: yw, maxTaps: ym, step: yst } = ay;
    // Pass 1: horizontal weighted average (row-major on src).
    for (let sy = 0; sy < ch; sy++) {
      const sRow = offset + (vy + sy) * stride + vx;
      const dRow = sy * outW;
      for (let ox = 0; ox < outW; ox++) {
        let sum = 0;
        const i0 = sRow + xs[ox], cnt = xc[ox], wb = ox * xm;
        for (let k = 0; k < cnt; k++) sum += src[i0 + k * xst] * xw[wb + k];
        hBuf[dRow + ox] = sum;
      }
    }
    // Pass 2: vertical weighted average (row-major accumulation for L1 cache locality).
    const target = tmp || dst;
    for (let oy = 0; oy < outH; oy++) {
      const i0 = ys[oy], cnt = yc[oy], wb = oy * ym;
      const r0 = i0 * outW, w0 = yw[wb];
      for (let ox = 0; ox < outW; ox++) acc[ox] = hBuf[r0 + ox] * w0;
      for (let k = 1; k < cnt; k++) {
        const rk = (i0 + k * yst) * outW, wk = yw[wb + k];
        for (let ox = 0; ox < outW; ox++) acc[ox] += hBuf[rk + ox] * wk;
      }
      const dRow = oy * outW;
      for (let ox = 0; ox < outW; ox++) {
        const idx = (acc[ox] + 0.5) | 0;
        target[dRow + ox] = lut[idx < 0 ? 0 : idx > 255 ? 255 : idx];
      }
    }
    // Pass 3: 16x16 cache-friendly transpose for 90/270 degree rotations.
    if (tmp) {
      for (let oy = 0; oy < outH; oy += 16) {
        const ye = oy + 16 < outH ? oy + 16 : outH;
        for (let ox = 0; ox < outW; ox += 16) {
          const xe = ox + 16 < outW ? ox + 16 : outW;
          for (let y = oy; y < ye; y++) {
            const sb = y * outW;
            for (let x = ox; x < xe; x++) dst[x * rw + y] = tmp[sb + x];
          }
        }
      }
    }
  };
}
