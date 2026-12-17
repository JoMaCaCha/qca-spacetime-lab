// Shared DOM, numeric, and formatting utilities (ES module).

export const $ = (id) => document.getElementById(id);

/** Cross-browser own-property check without prototype lookup (safe on Safari < 15.4 / Chrome < 93). */
export const hasOwn = (obj, key) => obj != null && Object.prototype.hasOwnProperty.call(obj, key);

/** Device pixel ratio capped at 2 to bound GPU canvas backing-store memory under 3x/4x zoom. */
export const safeDpr = () => {
  const raw = typeof window !== 'undefined' ? Number(window.devicePixelRatio) : 1;
  return Number.isFinite(raw) && raw > 0 ? Math.min(raw, 2) : 1;
};

/** Amortized O(1) push into a bounded history array, compacting only in chunks instead of per-tick shift(). */
export function pushCapped(arr, item, maxLen) {
  arr.push(item);
  const slack = Math.max(32, maxLen >> 2);
  if (arr.length > maxLen + slack) {
    arr.splice(0, arr.length - maxLen);
  }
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
  if (n === 0 || !Array.isArray(M) || M.length < n) return [];
  M = M.map((x) => x.slice());
  r = r.slice();
  let scale = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(r[i]) || !Array.isArray(M[i]) || M[i].length < n) {
      return new Array(n).fill(NaN);
    }
    for (let j = 0; j < n; j++) {
      const a = Math.abs(M[i][j]);
      if (!Number.isFinite(a)) return new Array(n).fill(NaN);
      if (a > scale) scale = a;
    }
  }
  if (scale <= 0) return new Array(n).fill(NaN);
  const pivTol = Math.max(scale * 1e-13, 1e-300);
  for (let c = 0; c < n; c++) {
    let p = c;
    let pAbs = Math.abs(M[c][c]);
    for (let k = c + 1; k < n; k++) {
      const v = Math.abs(M[k][c]);
      if (v > pAbs) {
        pAbs = v;
        p = k;
      }
    }
    [M[c], M[p]] = [M[p], M[c]];
    [r[c], r[p]] = [r[p], r[c]];
    if (!Number.isFinite(M[c][c]) || Math.abs(M[c][c]) <= pivTol) {
      return new Array(n).fill(NaN);
    }
    for (let k = c + 1; k < n; k++) {
      const f = M[k][c] / M[c][c];
      for (let j = c; j < n; j++) M[k][j] -= f * M[c][j];
      r[k] -= f * r[c];
    }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    if (!Number.isFinite(M[i][i]) || Math.abs(M[i][i]) <= pivTol) {
      return new Array(n).fill(NaN);
    }
    let s = r[i];
    for (let k = i + 1; k < n; k++) s -= M[i][k] * x[k];
    const xi = s / M[i][i];
    if (!Number.isFinite(xi)) return new Array(n).fill(NaN);
    x[i] = xi;
  }
  return x;
}

export function solve3(m, r) {
  return solveN(m, r);
}

/** Quadratic fit y = a + b x + c x² (centered & scaled in x for numerical stability). */
export function quadFit(xs, ys) {
  const n = Math.min(xs ? xs.length : 0, ys ? ys.length : 0);
  if (n < 3) return { a: NaN, b: NaN, c: NaN };
  let mx = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(xs[i]) || !Number.isFinite(ys[i])) return { a: NaN, b: NaN, c: NaN };
    mx += xs[i];
  }
  mx /= n;
  let sx = 0;
  for (let i = 0; i < n; i++) sx = Math.max(sx, Math.abs(xs[i] - mx));
  if (!(sx > 0 && Number.isFinite(sx))) return { a: NaN, b: NaN, c: NaN };
  const invSx = 1 / sx;
  const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const r = [0, 0, 0];
  for (let i = 0; i < n; i++) {
    const u = (xs[i] - mx) * invSx;
    const f = [1, u, u * u];
    for (let a = 0; a < 3; a++) {
      for (let b = 0; b < 3; b++) m[a][b] += f[a] * f[b];
      r[a] += f[a] * ys[i];
    }
  }
  const p = solve3(m, r);
  const c = p[2] * invSx * invSx;
  const b = p[1] * invSx - 2 * c * mx;
  const a = p[0] - p[1] * mx * invSx + c * mx * mx;
  return { a, b, c };
}

export function quad3(ts, ys) {
  const f = quadFit(ts, ys);
  return { c0: f.a, c1: f.b, c2: f.c };
}

/** 1-evaluation-per-iteration golden-section search on [a, b] (2x fewer evals). */
function goldenSection(a, b, fn, maximize = false, iters = 50) {
  const g = (Math.sqrt(5) - 1) / 2;
  let c = b - g * (b - a);
  let d = a + g * (b - a);
  let fc = fn(c);
  let fd = fn(d);
  for (let it = 0; it < iters; it++) {
    const pickLeft = maximize ? fc > fd : fc < fd;
    if (pickLeft) {
      b = d;
      d = c;
      fd = fc;
      c = b - g * (b - a);
      fc = fn(c);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + g * (b - a);
      fd = fn(d);
    }
  }
  return 0.5 * (a + b);
}

/** Fit y ≈ c + d·t + a·cos(Ωt) + b·sin(Ωt) (sinusoid with linear drift, centered in t and y). */
export function sinFitDrift(ts, ys, wlo, whi) {
  const n = Math.min(ts ? ts.length : 0, ys ? ys.length : 0);
  if (n < 4 || !Number.isFinite(wlo) || !Number.isFinite(whi) || !(whi > wlo)) {
    return { w: NaN, amp: NaN, drift: NaN };
  }
  let tSum = 0;
  let ySum = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(ts[i]) || !Number.isFinite(ys[i])) {
      return { w: NaN, amp: NaN, drift: NaN };
    }
    tSum += ts[i];
    ySum += ys[i];
  }
  const t0 = tSum / n;
  const y0 = ySum / n;
  const dt = new Float64Array(n);
  const dy = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    dt[i] = ts[i] - t0;
    dy[i] = ys[i] - y0;
  }
  const fit = (w) => {
    const M = Array.from({ length: 4 }, () => [0, 0, 0, 0]);
    const r = [0, 0, 0, 0];
    for (let i = 0; i < n; i++) {
      const f = [1, dt[i], Math.cos(w * dt[i]), Math.sin(w * dt[i])];
      for (let a = 0; a < 4; a++) {
        for (let b = 0; b < 4; b++) M[a][b] += f[a] * f[b];
        r[a] += f[a] * dy[i];
      }
    }
    const p = solveN(M, r);
    if (!p.every(Number.isFinite)) return { s: Infinity, p };
    let s2 = 0;
    for (let i = 0; i < n; i++) {
      const e = dy[i] - (p[0] + p[1] * dt[i] + p[2] * Math.cos(w * dt[i]) + p[3] * Math.sin(w * dt[i]));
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
  if (!Number.isFinite(best.s)) return { w: NaN, amp: NaN, drift: NaN };
  const a = Math.max(wlo, best.w - (whi - wlo) / N);
  const b = Math.min(whi, best.w + (whi - wlo) / N);
  const w = Math.min(whi, Math.max(wlo, goldenSection(a, b, (x) => fit(x).s, false, 50)));
  const p = fit(w).p;
  return { w, amp: Math.hypot(p[2], p[3]), drift: p[1] };
}

export function sinFit(ts, ys, wlo, whi) {
  const n = Math.min(ts ? ts.length : 0, ys ? ys.length : 0);
  if (n < 3 || !Number.isFinite(wlo) || !Number.isFinite(whi) || !(whi > wlo)) {
    return { w: NaN, amp: NaN };
  }
  let t0 = 0;
  let y0 = 0;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(ts[i]) || !Number.isFinite(ys[i])) {
      return { w: NaN, amp: NaN };
    }
    t0 += ts[i];
    y0 += ys[i];
  }
  t0 /= n;
  y0 /= n;
  const resid = (w) => {
    const m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
    const r = [0, 0, 0];
    for (let i = 0; i < n; i++) {
      const dt = ts[i] - t0;
      const dy = ys[i] - y0;
      const f = [1, Math.cos(w * dt), Math.sin(w * dt)];
      for (let a = 0; a < 3; a++) {
        for (let b = 0; b < 3; b++) m[a][b] += f[a] * f[b];
        r[a] += f[a] * dy;
      }
    }
    const p = solve3(m, r);
    if (!p.every(Number.isFinite)) return { s: Infinity, amp: NaN };
    let s = 0;
    for (let i = 0; i < n; i++) {
      const dt = ts[i] - t0;
      const e = (ys[i] - y0) - (p[0] + p[1] * Math.cos(w * dt) + p[2] * Math.sin(w * dt));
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
  if (!Number.isFinite(best.s)) return { w: NaN, amp: NaN };
  const a = Math.max(wlo, best.w - (whi - wlo) / N);
  const b = Math.min(whi, best.w + (whi - wlo) / N);
  const w = Math.min(whi, Math.max(wlo, goldenSection(a, b, (x) => resid(x).s, false, 50)));
  return { w, amp: resid(w).amp };
}

/** Hann window + fine sweep + golden section: peak frequency of `ys` in [lo, hi]. */
export function peakFreq(ys, lo, hi) {
  const n = ys ? ys.length : 0;
  if (n < 2 || !Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) return NaN;
  let sum = 0;
  for (let t = 0; t < n; t++) {
    if (!Number.isFinite(ys[t])) return NaN;
    sum += ys[t];
  }
  const mean = sum / n;
  const wy = new Float64Array(n);
  const invNm1 = (2 * Math.PI) / (n - 1);
  for (let t = 0; t < n; t++) {
    wy[t] = (0.5 - 0.5 * Math.cos(invNm1 * t)) * (ys[t] - mean);
  }
  // Singleton trigonometric recurrence: zero Math.cos/Math.sin inside the O(n) loop and exact
  // conditioning even as w -> 0 (via a = 2·sin²(w/2)).
  const pw = (w) => {
    const sinHalf = Math.sin(0.5 * w);
    const a = 2 * sinHalf * sinHalf;
    const b = Math.sin(w);
    let cr = 1;
    let ci = 0;
    let re = 0;
    let im = 0;
    for (let t = 0; t < n; t++) {
      const y = wy[t];
      re += y * cr;
      im -= y * ci;
      const nr = cr - (a * cr + b * ci);
      ci = ci - (a * ci - b * cr);
      cr = nr;
    }
    return re * re + im * im;
  };
  const baseStep = Math.PI / (4 * n);
  const steps = Math.min(Math.max(1, Math.ceil((hi - lo) / baseStep)), 200_000);
  const step = (hi - lo) / steps;
  let best = [-Infinity, lo];
  for (let k = 0; k <= steps; k++) {
    const w = lo + k * step;
    const p = pw(w);
    if (p > best[0]) best = [p, w];
  }
  if (!Number.isFinite(best[0])) return NaN;
  const a = Math.max(lo, best[1] - step);
  const b = Math.min(hi, best[1] + step);
  return goldenSection(a, b, pw, true, 50);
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

export const leapOmega = (kappa, k, m, s = 1) => {
  if (!Number.isFinite(kappa) || !Number.isFinite(k) || !Number.isFinite(m) || !Number.isFinite(s) || !(s > 0)) {
    return NaN;
  }
  const rad = 4 * kappa * Math.sin(k / 2) ** 2 + m * m;
  if (!(rad >= 0)) return NaN;
  const arg = Math.sqrt(rad) / (2 * s);
  return 2 * s * Math.asin(Math.min(1, Math.max(-1, arg)));
};

export function besselK0(x) {
  if (!Number.isFinite(x) || x < 0) return NaN;
  if (x === 0) return Infinity;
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
  if (!Number.isFinite(r) || r < 0) return NaN;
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
  if (!Number.isFinite(d) || !Number.isFinite(L) || L <= 0) return NaN;
  const al = 6 / L;
  const V = L ** 3;
  let s = 0;
  for (let i = -1; i <= 1; i++) {
    for (let j = -1; j <= 1; j++) {
      for (let k = -1; k <= 1; k++) {
        const r = Math.hypot(d + i * L, j * L, k * L);
        if (r <= 0) return Infinity;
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

/** Seeded uniform PRNG in [0, 1) (mulberry32). */
export function uniformRng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Seeded Gaussian PRNG (mulberry32 + Box–Muller). */
export function gaussRng(seed) {
  const uni = uniformRng(seed);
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
  if (!Number.isFinite(d) || !Number.isFinite(L) || !(L > 0)) return NaN;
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

export const nextFrame = () => new Promise((resolve) => {
  if (typeof document !== 'undefined' && document.hidden) {
    setTimeout(resolve, 0);
    return;
  }
  if (typeof requestAnimationFrame !== 'function') {
    setTimeout(resolve, 0);
    return;
  }
  let settled = false;
  let rafId = null;
  let timerId = null;
  const hasVis = typeof document !== 'undefined'
    && typeof document.addEventListener === 'function'
    && typeof document.removeEventListener === 'function';
  const cleanup = () => {
    if (hasVis) document.removeEventListener('visibilitychange', onVis);
    if (rafId !== null && typeof cancelAnimationFrame === 'function') {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
    if (timerId !== null) {
      clearTimeout(timerId);
      timerId = null;
    }
  };
  const finish = () => {
    if (settled) return;
    settled = true;
    cleanup();
    resolve();
  };
  const onVis = () => {
    if (document.hidden && !settled) {
      if (rafId !== null && typeof cancelAnimationFrame === 'function') {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      if (timerId === null) {
        timerId = setTimeout(finish, 0);
      }
    }
  };
  if (hasVis) document.addEventListener('visibilitychange', onVis);
  rafId = requestAnimationFrame(() => {
    rafId = null;
    finish();
  });
});

export const fmt = (x, d = 4) => {
  if (typeof x !== 'number' || !Number.isFinite(x)) return '—';
  return (Math.abs(x) >= 1e4 || (Math.abs(x) < 1e-3 && x !== 0))
    ? x.toExponential(2)
    : x.toFixed(d);
};

export const e3 = (x) => (Number.isFinite(x) ? x.toExponential(2) : '—');
export const pct = (x) => (Number.isFinite(x) ? `${(100 * x).toFixed(3)} %` : '—');

/**
 * Unpack flat `[x, y, q, ...]` vortex triples from a numeric view.
 * Clamps safely to `Math.min(count, Math.floor(view.length / 3))`.
 */
export function unpackVortices(view, count) {
  if (!view || !(count > 0)) return [];
  const n = Math.min(Math.floor(count), Math.floor(view.length / 3));
  const out = new Array(n);
  for (let k = 0; k < n; k++) {
    out[k] = [view[3 * k], view[3 * k + 1], view[3 * k + 2]];
  }
  return out;
}

/**
 * Effective Unruh mode temperature T = x / ln((1 - occ) / occ) in units of 1 / (2*pi).
 * Returns NaN when inputs are non-finite or when `occ` lies outside (0, 1) / hits log(1) = 0.
 */
export function unruhModeTemperature(x, occ) {
  if (!Number.isFinite(x) || !Number.isFinite(occ) || occ <= 1e-15 || occ >= 1 - 1e-15) return NaN;
  const denom = Math.log((1 - occ) / occ);
  return (Number.isFinite(denom) && Math.abs(denom) > 1e-15) ? x / denom : NaN;
}

/**
 * Unpack flat `[x_0, n_0, x_1, n_1, ...]` Unruh occupation pairs into `{ x, n, T }`.
 */
export function unpackUnruhModes(lv, maxModes = 10) {
  if (!lv || !lv.length || !(maxModes > 0)) return [];
  const count = Math.min(Math.floor(maxModes), Math.floor(lv.length / 2));
  const out = new Array(count);
  for (let k = 0; k < count; k++) {
    const x = lv[2 * k];
    const n = lv[2 * k + 1];
    out[k] = { x, n, T: unruhModeTemperature(x, n) };
  }
  return out;
}
