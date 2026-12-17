// Canvas plotting utilities with zero-size, empty-array, and non-finite guards.

import { fmt, safeDpr } from './utils.js';
import { tr } from './i18n.js';

const HIST_RECT_CACHE = new WeakMap();
const PLOT_SPEC_CACHE = new WeakMap();
const pendingPlotRedraws = new Set();
let plotRedrawRaf = null;
let histObserved = new WeakSet();
let histResizeObserver = null;
let histResizeObserverCtor = null;

function scheduleCachedPlotRedraw(target) {
  if (!target || !PLOT_SPEC_CACHE.has(target)) return;
  pendingPlotRedraws.add(target);
  if (plotRedrawRaf !== null) return;
  const flush = () => {
    plotRedrawRaf = null;
    const targets = Array.from(pendingPlotRedraws);
    pendingPlotRedraws.clear();
    for (const c of targets) {
      redrawCachedCanvas(c);
    }
  };
  plotRedrawRaf = typeof requestAnimationFrame === 'function'
    ? requestAnimationFrame(flush)
    : setTimeout(flush, 16);
}

function getCanvasCssRect(c) {
  if (typeof ResizeObserver !== 'undefined') {
    if (histResizeObserverCtor !== ResizeObserver) {
      histResizeObserver = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const cr = entry && entry.contentRect;
          if (!entry || !entry.target) continue;
          const prev = HIST_RECT_CACHE.get(entry.target);
          if (cr && cr.width > 0 && cr.height > 0) {
            const changed = !prev || Math.abs(prev.width - cr.width) > 0.5 || Math.abs(prev.height - cr.height) > 0.5;
            HIST_RECT_CACHE.set(entry.target, { width: cr.width, height: cr.height });
            if (changed) scheduleCachedPlotRedraw(entry.target);
          } else {
            HIST_RECT_CACHE.delete(entry.target);
          }
        }
      });
      histResizeObserverCtor = ResizeObserver;
      histObserved = new WeakSet();
    }
    if (!histObserved.has(c)) {
      try {
        histResizeObserver.observe(c);
        histObserved.add(c);
      } catch {
        // Plain mock objects in non-DOM tests fall back to getBoundingClientRect().
      }
    }
    const cached = HIST_RECT_CACHE.get(c);
    if (cached && cached.width > 0 && cached.height > 0) return cached;
  }
  const r = c.getBoundingClientRect();
  if (histObserved.has(c) && r.width > 0 && r.height > 0) {
    HIST_RECT_CACHE.set(c, { width: r.width, height: r.height });
  }
  return r;
}

export function drawAxes(ctx, x0, y0, w, h, title) {
  const dpr = safeDpr();
  ctx.strokeStyle = '#2a3240';
  ctx.lineWidth = Math.max(1, dpr);
  ctx.strokeRect(x0, y0, w, h);
  ctx.fillStyle = '#8b95a7';
  ctx.fillText(title, x0 + 6 * dpr, y0 + 14 * dpr);
}

function heatmapRgb(raw, vmax) {
  const v = Number.isFinite(raw) ? raw / vmax : 0;
  if (v < 0) {
    const t = Math.min(1, -v);
    return [
      Math.round(18 * (1 - t) + 45 * t),
      Math.round(22 * (1 - t) + 140 * t),
      Math.round(30 * (1 - t) + 255 * t),
    ];
  }
  const t = Math.min(1, v);
  return [
    Math.round(18 * (1 - t) + 245 * t),
    Math.round(22 * (1 - t) + 125 * t),
    Math.round(30 * (1 - t) + 55 * t),
  ];
}

export function drawLocalizedPlot(c, makePlot) {
  if (!c || typeof makePlot !== 'function') return;
  PLOT_SPEC_CACHE.set(c, { kind: 'plotFactory', makePlot });
  drawPlot(c, makePlot(), true);
}

export function redrawCachedCanvas(c) {
  if (!c) return false;
  const cached = PLOT_SPEC_CACHE.get(c);
  if (!cached) return false;
  if (cached.kind === 'plotFactory') {
    drawPlot(c, cached.makePlot(), true);
    return true;
  }
  if (cached.kind === 'plot') {
    drawPlot(c, cached.spec, true);
    return true;
  }
  if (cached.kind === 'hist') {
    drawHistogram(c, cached.sol);
    return true;
  }
  return false;
}

export function drawPlot(c, plot, keepCached = false) {
  if (!c || !plot) return;
  if (!keepCached) {
    PLOT_SPEC_CACHE.set(c, { kind: 'plot', spec: plot });
  }
  const r = getCanvasCssRect(c);
  if (!(r.width > 0 && r.height > 0)) return;
  const dpr = safeDpr();
  const cw = Math.max(100, Math.round(r.width * dpr));
  const ch = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== cw || c.height !== ch) {
    c.width = cw;
    c.height = ch;
  }
  const ctx = c.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.font = `${10 * dpr}px system-ui`;

  if (plot.heatmap) {
    const hm = plot.heatmap;
    const N = hm.n;
    if (!Number.isInteger(N) || N <= 0 || !hm.data || hm.data.length < N * N) return;
    const pad = 30 * dpr;
    const legendW = 104 * dpr;
    const S = Math.min(c.width - pad - legendW, c.height - pad - 14 * dpr);
    if (!(S > 0)) return;
    const ox = pad;
    const oy = 8 * dpr;
    let vmax = 0;
    for (let i = 0; i < N * N; i++) {
      const val = Math.abs(hm.data[i]);
      if (Number.isFinite(val) && val > vmax) vmax = val;
    }
    if (!(vmax > 0)) vmax = 1;
    ctx.save();
    ctx.beginPath();
    ctx.rect(ox, oy, S, S);
    ctx.clip();
    const canImageData = typeof document !== 'undefined'
      && typeof document.createElement === 'function'
      && typeof ctx.drawImage === 'function';
    let blitted = false;
    if (canImageData) {
      const off = document.createElement('canvas');
      off.width = N;
      off.height = N;
      try {
        const octx = typeof off.getContext === 'function' ? off.getContext('2d') : null;
        if (octx && typeof octx.createImageData === 'function' && typeof octx.putImageData === 'function') {
          const img = octx.createImageData(N, N);
          const px = img.data;
          for (let iy = 0; iy < N; iy++) {
            const dstRow = (N - 1 - iy) * N;
            const srcRow = iy * N;
            for (let ix = 0; ix < N; ix++) {
              const [R, G, B] = heatmapRgb(hm.data[srcRow + ix], vmax);
              const o = (dstRow + ix) * 4;
              px[o] = R;
              px[o + 1] = G;
              px[o + 2] = B;
              px[o + 3] = 255;
            }
          }
          octx.putImageData(img, 0, 0);
          const prevSmooth = ctx.imageSmoothingEnabled;
          ctx.imageSmoothingEnabled = false;
          ctx.drawImage(off, ox, oy, S, S);
          ctx.imageSmoothingEnabled = prevSmooth;
          blitted = true;
        }
      } finally {
        off.width = 0;
        off.height = 0;
      }
    }
    if (!blitted) {
      const cellW = S / N;
      const cellH = S / N;
      for (let iy = 0; iy < N; iy++) {
        for (let ix = 0; ix < N; ix++) {
          const [R, G, B] = heatmapRgb(hm.data[iy * N + ix], vmax);
          ctx.fillStyle = `rgb(${R},${G},${B})`;
          ctx.fillRect(ox + ix * cellW, oy + (N - 1 - iy) * cellH, Math.ceil(cellW), Math.ceil(cellH));
        }
      }
    }
    ctx.restore();
    ctx.strokeStyle = '#2a3240';
    ctx.lineWidth = Math.max(1, dpr);
    ctx.strokeRect(ox, oy, S, S);
    ctx.fillStyle = '#8b95a7';
    ctx.fillText(plot.xlabel || 'q', ox + S - 24 * dpr, oy + S + 14 * dpr);
    ctx.fillText(plot.ylabel || 'p', ox + 4 * dpr, oy + 12 * dpr);
    if (hm.lim) {
      ctx.fillText(fmt(hm.lim, 1), 2 * dpr, oy + 10 * dpr);
      ctx.fillText(fmt(-hm.lim, 1), 2 * dpr, oy + S);
    }
    const bx = ox + S + 8 * dpr;
    ctx.fillStyle = '#f57d37';
    ctx.fillText(`+W (${fmt(vmax, 3)})`, bx, oy + 14 * dpr);
    ctx.fillStyle = '#2d8cff';
    ctx.fillText(`−W (${tr('plot_min')} ${fmt(hm.wmin ?? -vmax, 3)})`, bx, oy + 30 * dpr);
    if (hm.caption) {
      ctx.fillStyle = '#8b95a7';
      ctx.fillText(hm.caption, bx, oy + 48 * dpr);
    }
    return;
  }

  const series = Array.isArray(plot.series) ? plot.series : [];
  const padL = 42 * dpr;
  const padT = 8 * dpr;
  const padR = 8 * dpr;
  const padB = 22 * dpr;
  const W = Math.max(1, c.width - padL - padR);
  const H = Math.max(1, c.height - padT - padB);
  let xmin = Infinity;
  let xmax = -Infinity;
  let ymin = Infinity;
  let ymax = -Infinity;
  for (const s of series) {
    if (!s || !s.x || !s.y) continue;
    const len = Math.min(s.x.length, s.y.length);
    for (let i = 0; i < len; i++) {
      if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.y[i])) continue;
      if (s.x[i] < xmin) xmin = s.x[i];
      if (s.x[i] > xmax) xmax = s.x[i];
      if (s.y[i] < ymin) ymin = s.y[i];
      if (s.y[i] > ymax) ymax = s.y[i];
    }
  }
  ctx.strokeStyle = '#2a3240';
  ctx.lineWidth = Math.max(1, dpr);
  ctx.strokeRect(padL, padT, W, H);
  if (!Number.isFinite(xmin) || !Number.isFinite(ymin)) {
    ctx.fillStyle = '#8b95a7';
    ctx.fillText(plot.xlabel || '', padL + Math.max(0, W - 120 * dpr), c.height - 4 * dpr);
    ctx.fillText(plot.ylabel || '', padL + 4 * dpr, padT + 12 * dpr);
    return;
  }
  if (!(xmax > xmin)) {
    const xSpan = Math.max(1, Math.abs(xmin) * 1e-6);
    xmin -= 0.5 * xSpan;
    xmax += 0.5 * xSpan;
  }
  if (!(ymax > ymin)) {
    const ySpan = Math.max(1, Math.abs(ymin) * 1e-6);
    ymin -= 0.5 * ySpan;
    ymax += 0.5 * ySpan;
  }
  const yr = ymax - ymin;
  ymin -= 0.05 * yr;
  ymax += 0.05 * yr;
  const X = (x) => padL + (x - xmin) / (xmax - xmin) * W;
  const Y = (y) => padT + H - (y - ymin) / (ymax - ymin) * H;
  const mr = 2 * dpr;

  ctx.save();
  ctx.beginPath();
  ctx.rect(padL, padT, W, H);
  ctx.clip();
  for (const s of series) {
    if (!s || !s.x || !s.y) continue;
    const len = Math.min(s.x.length, s.y.length);
    ctx.strokeStyle = s.color || '#6cb6ff';
    ctx.fillStyle = s.color || '#6cb6ff';
    ctx.lineWidth = 1.5 * dpr;
    ctx.setLineDash(s.dash ? [4 * dpr, 3 * dpr] : []);
    if (s.points) {
      for (let i = 0; i < len; i++) {
        if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.y[i])) continue;
        ctx.fillRect(X(s.x[i]) - mr, Y(s.y[i]) - mr, 2 * mr, 2 * mr);
      }
    } else {
      ctx.beginPath();
      let st = false;
      for (let i = 0; i < len; i++) {
        if (!Number.isFinite(s.x[i]) || !Number.isFinite(s.y[i])) {
          st = false;
          continue;
        }
        if (st) ctx.lineTo(X(s.x[i]), Y(s.y[i]));
        else {
          ctx.moveTo(X(s.x[i]), Y(s.y[i]));
          st = true;
        }
      }
      ctx.stroke();
    }
  }
  ctx.restore();
  ctx.setLineDash([]);
  ctx.fillStyle = '#8b95a7';
  const xl = plot.xlabel || '';
  const xlW = ctx.measureText(xl).width;
  ctx.fillText(xl, Math.max(padL, padL + W - xlW), c.height - 4 * dpr);
  ctx.fillText(plot.ylabel || '', padL + 4 * dpr, padT + 12 * dpr);
  const yMaxW = Math.max(12 * dpr, padL - 4 * dpr);
  ctx.fillText(fmt(ymax, 3), 2 * dpr, padT + 10 * dpr, yMaxW);
  ctx.fillText(fmt(ymin, 3), 2 * dpr, padT + H, yMaxW);
  series.forEach((s, i) => {
    if (!s || !s.label) return;
    ctx.fillStyle = s.color || '#6cb6ff';
    ctx.fillText(s.label, padL + 8 * dpr, padT + 24 * dpr + i * 12 * dpr);
  });
}

export function drawHistogram(c, sol) {
  if (!c) return;
  PLOT_SPEC_CACHE.set(c, { kind: 'hist', sol });
  const r = getCanvasCssRect(c);
  if (!(r.width > 0 && r.height > 0)) return;
  const dpr = safeDpr();
  const cw = Math.max(100, Math.round(r.width * dpr));
  const ch = Math.max(1, Math.round(r.height * dpr));
  if (c.width !== cw || c.height !== ch) {
    c.width = cw;
    c.height = ch;
  }
  const ctx = c.getContext('2d');
  if (!ctx) return;
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.font = `${10 * dpr}px system-ui`;
  const padX = 6 * dpr;
  ctx.fillStyle = '#8b95a7';
  ctx.fillText(tr('hist_title'), padX, 12 * dpr);
  if (!sol || !sol.length) return;
  const Ns = sol.map((s) => s.N).filter((n) => Number.isFinite(n) && n >= 0);
  if (!Ns.length) return;
  let rawMax = 0;
  for (const n of Ns) {
    if (n > rawMax) rawMax = n;
  }
  if (!(rawMax > 0)) return;
  const nmax = rawMax * 1.05;
  const B = 24;
  const bins = new Array(B).fill(0);
  for (const N of Ns) {
    bins[Math.min(B - 1, Math.max(0, Math.floor(N / nmax * B)))]++;
  }
  let bmax = 0;
  for (const b of bins) {
    if (b > bmax) bmax = b;
  }
  if (!(bmax > 0)) return;
  const bw = Math.max(1, (c.width - 2 * padX) / B);
  const hh = Math.max(1, c.height - 30 * dpr);
  ctx.fillStyle = '#6cb6ff';
  bins.forEach((b, i) => {
    const h = b / bmax * hh;
    ctx.fillRect(padX + i * bw, c.height - 14 * dpr - h, Math.max(1, bw - 2 * dpr), h);
  });
  ctx.fillStyle = '#8b95a7';
  ctx.fillText('0', padX, c.height - 2 * dpr);
  ctx.fillText(nmax.toFixed(0), c.width - 40 * dpr, c.height - 2 * dpr);
}

/** Right diagnostic panel: autocorrelation spectrum S(ω) for Dirac/Weyl. */
export function drawAutoSpec(dctx, x1, y0, w, h, sp) {
  const dpr = safeDpr();
  drawAxes(dctx, x1, y0, w, h, tr('diag_autospec_title'));
  if (!sp || sp.length < 2) return;
  let lmin = Infinity;
  let lmax = -Infinity;
  const pts = [];
  for (let i = 0; i + 1 < sp.length; i += 2) {
    const om = sp[i];
    const s = sp[i + 1];
    if (!Number.isFinite(om) || Math.abs(om) > 1) continue;
    const l = s > 0 ? Math.log10(s) : Number.NaN;
    pts.push([om, l]);
    if (Number.isFinite(l)) {
      if (l < lmin) lmin = l;
      if (l > lmax) lmax = l;
    }
  }
  if (!pts.length || !Number.isFinite(lmin) || !Number.isFinite(lmax)) return;
  lmin = Math.max(lmin, lmax - 8);
  const span = lmax > lmin ? (lmax - lmin) : 1;
  dctx.save();
  dctx.beginPath();
  dctx.rect(x1, y0, w, h);
  dctx.clip();
  dctx.strokeStyle = '#d2a8ff';
  dctx.lineWidth = 1 * dpr;
  dctx.beginPath();
  let st = false;
  for (const [om, l] of pts) {
    if (!Number.isFinite(l)) {
      st = false;
      continue;
    }
    const x = x1 + (om + 1) / 2 * w;
    const y = y0 + h - (Math.max(l, lmin) - lmin) / span * Math.max(1, h - 20 * dpr);
    if (st) dctx.lineTo(x, y);
    else {
      dctx.moveTo(x, y);
      st = true;
    }
  }
  dctx.stroke();
  dctx.strokeStyle = '#7d8796';
  dctx.beginPath();
  dctx.moveTo(x1 + w / 2, y0 + 18 * dpr);
  dctx.lineTo(x1 + w / 2, y0 + h);
  dctx.stroke();
  dctx.restore();
  dctx.fillStyle = '#8b95a7';
  dctx.fillText(tr('diag_autospec_foot'), x1 + 6 * dpr, y0 + h - 4 * dpr);
}

/** n vs ω/T with Fermi–Dirac curve at T = 1/(2π). Accepts an array of sets or a localized factory () => sets. */
export function unruhPlot(cv, setsOrFactory) {
  const makePlot = () => {
    const sets = typeof setsOrFactory === 'function' ? setsOrFactory() : setsOrFactory;
    const xs = [];
    for (let x = -8; x <= 8; x += 0.1) xs.push(x);
    const series = [
      { x: xs, y: xs.map((x) => 1 / (Math.exp(x) + 1)), label: 'Fermi–Dirac, T = 1/2π', color: '#8b95a7', dash: true },
    ];
    const cols = ['#6cb6ff', '#f0883e', '#c3e88d'];
    (sets || []).forEach((s, j) => {
      series.push({
        x: s.pts.map((p) => p.x),
        y: s.pts.map((p) => p.n),
        points: true,
        label: s.label,
        color: cols[j % 3],
      });
    });
    return { xlabel: tr('unruh_xlabel'), ylabel: tr('unruh_ylabel'), series };
  };
  drawLocalizedPlot(cv, makePlot);
}
