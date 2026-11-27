// Shared DOM, numeric, formatting, and WASM memory utilities (ES module).

export const $ = (id) => document.getElementById(id);

export function escapeHtml(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

/** Escapes all HTML and restores only bare safe tags (<b>, <code>, <i>) with no attributes. */
export function formatSafeRichText(s) {
  return escapeHtml(s).replace(/&lt;(\/?(?:b|code|i))&gt;/g, '<$1>');
}

/**
 * Safely renders prose containing only simple <b>, <i>, and <code> spans into `el`
 * without using innerHTML.
 */
export function setSafeRichText(el, s) {
  if (!el) return;
  const str = String(s ?? '');
  const frag = document.createDocumentFragment();
  const re = /<(b|code|i)>([\s\S]*?)<\/\1>/g;
  let last = 0;
  let m;
  while ((m = re.exec(str)) !== null) {
    if (m.index > last) frag.append(document.createTextNode(str.slice(last, m.index)));
    const tag = document.createElement(m[1]);
    tag.textContent = m[2];
    frag.append(tag);
    last = re.lastIndex;
  }
  if (last < str.length) frag.append(document.createTextNode(str.slice(last)));
  el.replaceChildren(frag);
}

export function readFinite(id, fallback, min = -Infinity, max = Infinity) {
  const el = $(id);
  const v = el ? parseFloat(el.value) : NaN;
  if (!Number.isFinite(v)) return fallback;
  return Math.min(max, Math.max(min, v));
}

export function readInt(id, fallback, min = -Infinity, max = Infinity) {
  const el = $(id);
  const v = el ? parseInt(el.value, 10) : NaN;
  if (!Number.isFinite(v)) return fallback;
  return Math.min(max, Math.max(min, Math.trunc(v)));
}

export function withAux(u, fn) {
  try {
    return fn(u);
  } finally {
    if (u) {
      try { u.free(); } catch (_) { /* ignore */ }
    }
  }
}

export async function withAuxAsync(u, fn) {
  try {
    return await fn(u);
  } finally {
    if (u) {
      try { u.free(); } catch (_) { /* ignore */ }
    }
  }
}

export class CancelledError extends Error {
  constructor(message = 'Cancelled by user') {
    super(message);
    this.name = 'CancelledError';
  }
}

/** Updates `.on` class AND `aria-pressed` on a segmented button group. */
export function setSegActive(buttons, predicate) {
  for (const btn of buttons) {
    const active = Boolean(predicate(btn));
    btn.classList.toggle('on', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  }
}

/** Bounds-checked copy of `len` f64 elements from WASM linear memory. */
export function readF64SliceSafe(memBuf, ptr, len) {
  if (!Number.isInteger(len) || len < 0 || len > 10_000_000) {
    throw new RangeError(`Invalid f64 slice length: ${len}`);
  }
  if (len === 0) return new Float64Array(0);
  const bytes = len * 8;
  if (!Number.isInteger(ptr) || ptr <= 0 || (ptr & 7) !== 0 || ptr + bytes > memBuf.byteLength) {
    throw new RangeError(`Out-of-bounds WASM f64 read: ptr=${ptr}, bytes=${bytes}, mem=${memBuf.byteLength}`);
  }
  return new Float64Array(memBuf, ptr, len).slice();
}

/**
 * Defensive reader accepting either a direct TypedArray (e.g. Float64Array from Rust Vec<f64>)
 * or a raw WASM `*const f64` pointer with known length `len`.
 */
export function readF64PtrOrView(wasm, res, len) {
  if (ArrayBuffer.isView(res)) return res.slice();
  return readF64SliceSafe(wasm.memory.buffer, res, len);
}

// ---------------------------------------------------------------- numeric utilities
export function linFit(xs, ys) {
  const n = Math.min(xs ? xs.length : 0, ys ? ys.length : 0);
  if (n === 0) return { a: NaN, b: NaN };
  if (n === 1) return { a: ys[0], b: 0 };
  let mx = 0;
  let my = 0;
  let cnt = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) continue;
    mx += xs[i];
    my += ys[i];
    cnt++;
  }
  if (cnt === 0) return { a: NaN, b: NaN };
  if (cnt === 1) return { a: my, b: 0 };
  mx /= cnt;
  my /= cnt;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) continue;
    const dx = xs[i] - mx;
    sxx += dx * dx;
    sxy += dx * (ys[i] - my);
  }
  const b = sxx > 0 ? sxy / sxx : 0;
  return { a: my - b * mx, b };
}

export function solveN(M, r) {
  const n = r.length;
  M = M.map((x) => x.slice());
  r = r.slice();
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let k = c + 1; k < n; k++) {
      if (Math.abs(M[k][c]) > Math.abs(M[p][c])) p = k;
    }
    [M[c], M[p]] = [M[p], M[c]];
    [r[c], r[p]] = [r[p], r[c]];
    if (Math.abs(M[c][c]) < 1e-30) continue;
    for (let k = c + 1; k < n; k++) {
      const f = M[k][c] / M[c][c];
      for (let j = c; j < n; j++) M[k][j] -= f * M[c][j];
      r[k] -= f * r[c];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    if (Math.abs(M[i][i]) < 1e-30) {
      x[i] = 0;
      continue;
    }
    let s = r[i];
    for (let k = i + 1; k < n; k++) s -= M[i][k] * x[k];
    x[i] = s / M[i][i];
  }
  return x;
}

export function solve3(m, r) {
  return solveN(m, r);
}

/** Quadratic fit y = a + b x + c x². */
export function quadFit(xs, ys) {
  const n = Math.min(xs ? xs.length : 0, ys ? ys.length : 0);
  if (n < 3) return { a: NaN, b: NaN, c: NaN };
  const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const r = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const f = [1, xs[i], xs[i] * xs[i]];
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) m[a][b] += f[a] * f[b];
      r[a] += f[a] * ys[i];
    }
  }
  const p = solve3(m, r);
  return { a: p[0], b: p[1], c: p[2] };
}

export function quad3(ts, ys) {
  const f = quadFit(ts, ys);
  return { c0: f.a, c1: f.b, c2: f.c };
}

/** Fit y ≈ c + d·t + a·cos(Ωt) + b·sin(Ωt) (sinusoid with linear drift). */
export function sinFitDrift(ts, ys, wlo, whi) {
  const fit = (w) => {
    const M = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
    const r = [0, 0, 0, 0];
    for (let i = 0; i < ts.length; i++) {
      const f = [1, ts[i], Math.cos(w * ts[i]), Math.sin(w * ts[i])];
      for (let a = 0; a < 4; a++) {
        for (let b = 0; b < 4; b++) M[a][b] += f[a] * f[b];
        r[a] += f[a] * ys[i];
      }
    }
    const p = solveN(M, r);
    let s2 = 0;
    for (let i = 0; i < ts.length; i++) {
      const e = ys[i] - (p[0] + p[1] * ts[i] + p[2] * Math.cos(w * ts[i]) + p[3] * Math.sin(w * ts[i]));
      s2 += e * e;
    }
    return { s: s2, p };
  };
  let best = { s: Infinity, w: wlo };
  const N = 300;
  for (let i = 0; i <= N; i++) {
    const w = wlo + (whi - wlo) * i / N;
    const f = fit(w);
    if (f.s < best.s) best = { s: f.s, w };
  }
  let a = best.w - (whi - wlo) / N;
  let b = best.w + (whi - wlo) / N;
  const g = 0.6180339887;
  for (let it = 0; it < 50; it++) {
    const c = b - g * (b - a);
    const d = a + g * (b - a);
    if (fit(c).s < fit(d).s) b = d;
    else a = c;
  }
  const w = (a + b) / 2;
  const p = fit(w).p;
  return { w, amp: Math.hypot(p[2], p[3]), drift: p[1] };
}

export function sinFit(ts, ys, wlo, whi) {
  const resid = (w) => {
    const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const r = [0, 0, 0];
    for (let i = 0; i < ts.length; i++) {
      const f = [1, Math.cos(w * ts[i]), Math.sin(w * ts[i])];
      for (let a = 0; a < 3; a++) {
        for (let b = 0; b < 3; b++) m[a][b] += f[a] * f[b];
        r[a] += f[a] * ys[i];
      }
    }
    const p = solve3(m, r);
    let s = 0;
    for (let i = 0; i < ts.length; i++) {
      const e = ys[i] - (p[0] + p[1] * Math.cos(w * ts[i]) + p[2] * Math.sin(w * ts[i]));
      s += e * e;
    }
    return { s, amp: Math.hypot(p[1], p[2]) };
  };
  let best = { s: Infinity, w: wlo };
  const N = 300;
  for (let i = 0; i <= N; i++) {
    const w = wlo + (whi - wlo) * i / N;
    const r = resid(w);
    if (r.s < best.s) best = { s: r.s, w };
  }
  let a = best.w - (whi - wlo) / N;
  let b = best.w + (whi - wlo) / N;
  const g = 0.6180339887;
  for (let it = 0; it < 50; it++) {
    const c = b - g * (b - a);
    const d = a + g * (b - a);
    if (resid(c).s < resid(d).s) b = d;
    else a = c;
  }
  const w = (a + b) / 2;
  return { w, amp: resid(w).amp };
}

/** Hann window + fine sweep + golden section: peak frequency of `ys` in [lo, hi]. */
export function peakFreq(ys, lo, hi) {
  const n = ys.length;
  if (n < 2) return NaN;
  const mean = ys.reduce((a, b) => a + b, 0) / n;
  const pw = (w) => {
    let re = 0;
    let im = 0;
    for (let t = 0; t < n; t++) {
      const h = 0.5 - 0.5 * Math.cos(2 * Math.PI * t / (n - 1));
      const y = h * (ys[t] - mean);
      re += y * Math.cos(w * t);
      im -= y * Math.sin(w * t);
    }
    return re * re + im * im;
  };
  const step = Math.PI / (4 * n);
  let best = [-Infinity, lo];
  for (let w = lo; w <= hi; w += step) {
    const p = pw(w);
    if (p > best[0]) best = [p, w];
  }
  let a = Math.max(lo, best[1] - step);
  let b = Math.min(hi, best[1] + step);
  const g = 0.6180339887;
  for (let it = 0; it < 50; it++) {
    const c = b - g * (b - a);
    const d = a + g * (b - a);
    if (pw(c) > pw(d)) b = d;
    else a = c;
  }
  return (a + b) / 2;
}

/** Amplitudes of fit y = c + Σ a_k cos ω_k t + b_k sin ω_k t. */
export function ampsAt(ys, oms) {
  const m = 1 + 2 * oms.length;
  const M = Array.from({ length: m }, () => new Array(m).fill(0));
  const r = new Array(m).fill(0);
  ys.forEach((y, t) => {
    const f = [1];
    for (const w of oms) f.push(Math.cos(w * t), Math.sin(w * t));
    for (let i = 0; i < m; i++) {
      r[i] += f[i] * y;
      for (let j = 0; j < m; j++) M[i][j] += f[i] * f[j];
    }
  });
  const p = solveN(M, r);
  return oms.map((_, k) => Math.hypot(p[1 + 2 * k], p[2 + 2 * k]));
}

export const leapOmega = (kappa, k, m, s = 1) =>
  2 * s * Math.asin(Math.sqrt(4 * kappa * Math.sin(k / 2) ** 2 + m * m) / (2 * s));

export function besselK0(x) {
  if (x <= 2) {
    const t = x / 3.75;
    const t2 = t * t;
    const i0 = 1 + t2 * (3.5156229 + t2 * (3.0899424 + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))));
    const y = x * x / 4;
    return -Math.log(x / 2) * i0 + (-0.57721566 + y * (0.42278420 + y * (0.23069756 + y * (0.03488590 + y * (0.00262698 + y * (0.00010750 + y * 0.0000074))))));
  }
  const y = 2 / x;
  return Math.exp(-x) / Math.sqrt(x) * (1.25331414 + y * (-0.07832358 + y * (0.02189568 + y * (-0.01062446 + y * (0.00587872 + y * (-0.00251540 + y * 0.00053208))))));
}

export function forgacsF(r) {
  const X = [0, 1, 2, 4];
  const Y = [1, 1.2377, 1.3510, 1.4750];
  if (r >= 4) return Math.min(1.786609, 1.4750 + (1.786609 - 1.4750) * (1 - 4 / r));
  const d = [0, 1, 2].map((i) => (Y[i + 1] - Y[i]) / (X[i + 1] - X[i]));
  const mt = [d[0], (d[0] + d[1]) / 2, (d[1] + d[2]) / 2, d[2]];
  const i = r < 1 ? 0 : r < 2 ? 1 : 2;
  const h = X[i + 1] - X[i];
  const t = (r - X[i]) / h;
  const h00 = 2 * t ** 3 - 3 * t ** 2 + 1;
  const h10 = t ** 3 - 2 * t ** 2 + t;
  const h01 = -2 * t ** 3 + 3 * t ** 2;
  const h11 = t ** 3 - t ** 2;
  return h00 * Y[i] + h10 * h * mt[i] + h01 * Y[i + 1] + h11 * h * mt[i + 1];
}

export function erfc(x) {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

export function ewaldGreen3(d, L) {
  const al = 6 / L;
  const V = L ** 3;
  let s = 0;
  for (let i = -1; i <= 1; i++) {
    for (let j = -1; j <= 1; j++) {
      for (let k = -1; k <= 1; k++) {
        const r = Math.hypot(d + i * L, j * L, k * L);
        s += erfc(al * r) / (4 * Math.PI * r);
      }
    }
  }
  for (let i = -8; i <= 8; i++) {
    for (let j = -8; j <= 8; j++) {
      for (let k = -8; k <= 8; k++) {
        if (!i && !j && !k) continue;
        const kx = 2 * Math.PI * i / L;
        const k2 = (4 * Math.PI * Math.PI * (i * i + j * j + k * k)) / (L * L);
        s += Math.exp(-k2 / (4 * al * al)) * Math.cos(kx * d) / (k2 * V);
      }
    }
  }
  return s;
}

/** Seeded Gaussian PRNG (mulberry32 + Box–Muller). */
export function gaussRng(seed) {
  let s = seed >>> 0;
  const uni = () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    let u1 = uni();
    if (u1 < 1e-300) u1 = 1e-300;
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * uni());
  };
}

export function gaussRand() {
  let u = 0;
  while (u === 0) u = Math.random();
  const v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

export function minImage(d, L) {
  d %= L;
  if (d > L / 2) d -= L;
  else if (d < -L / 2) d += L;
  return d;
}

export function wrapAngle(a) {
  a %= 2 * Math.PI;
  if (a <= -Math.PI) a += 2 * Math.PI;
  else if (a > Math.PI) a -= 2 * Math.PI;
  return a;
}

export function circularCentroid(ys, L) {
  if (!ys || ys.length === 0) return 0;
  let sc = 0;
  let ss = 0;
  for (const y of ys) {
    const th = 2 * Math.PI * y / L;
    sc += Math.cos(th);
    ss += Math.sin(th);
  }
  let c0 = Math.atan2(ss, sc) / (2 * Math.PI) * L;
  c0 = ((c0 % L) + L) % L;
  let s1 = 0;
  for (const y of ys) s1 += minImage(y - c0, L);
  return (((c0 + s1 / ys.length) % L) + L) % L;
}

export const nextFrame = () => new Promise((r) => requestAnimationFrame(r));

export const fmt = (x, d = 4) =>
  (x === undefined || x === null || Number.isNaN(x))
    ? '—'
    : (Math.abs(x) >= 1e4 || (Math.abs(x) < 1e-3 && x !== 0))
      ? x.toExponential(2)
      : x.toFixed(d);

export const e3 = (x) => (Number.isFinite(x) ? x.toExponential(2) : '—');
export const pct = (x) => (Number.isFinite(x) ? `${(100 * x).toFixed(3)} %` : '—');
