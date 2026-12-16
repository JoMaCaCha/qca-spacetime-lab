// Shared helpers used across multiple experiment submodules.

import { $, minImage } from '../utils.js';

export const MS2 = 2 * Math.tan(0.5);
export const MS3 = 3 * Math.tan(0.5);

export function createExperimentHelpers(api) {
  const { Universe } = api;

  function tracker(u, x, y, z, win) {
    const t = { pos: [x, y, z], un: [x, y, z] };
    t.update = () => {
      const dims = [u.width(), u.height(), u.depth()];
      const dim = u.dim();
      const np = t.pos.slice();
      for (let a = 0; a < dim; a++) np[a] = u.centroid_window(a, t.pos[0], t.pos[1], t.pos[2], win, 2);
      for (let a = 0; a < dim; a++) t.un[a] += minImage(np[a] - t.pos[a], dims[a]);
      t.pos = np;
      return t.un;
    };
    return t;
  }

  function auxUniverse(w, h, d, m = 0.5, g = 0.1) {
    const a = new Universe(w, h, d, m, g, 1);
    try {
      a.set_neighbor_coupling(0);
      a.set_capacity(0);
      return a;
    } catch (err) {
      a.free();
      throw err;
    }
  }

  function setEMUI(mode, q, kappa, s) {
    $('em-mode').value = String(mode);
    const subsEl = $('s-subs');
    if (Number.isFinite(s) && s > Number(subsEl.max || 4)) subsEl.max = String(s);
    subsEl.value = String(s);
    $('o-subs').textContent = subsEl.value;
    const qEl = $('s-q');
    if (Number.isFinite(q) && q > Number(qEl.max || 0.01)) qEl.max = String(q);
    qEl.value = String(q);
    $('o-q').textContent = Number(qEl.value).toFixed(4);
    const cgamEl = $('s-cgam');
    const cgam = Math.sqrt(Math.max(0, kappa));
    const dim = (api.S && api.S.dim) || 2;
    const maxCgam = Math.max(cgam, (Number(s) || 1) / Math.sqrt(dim));
    cgamEl.max = maxCgam.toFixed(3);
    cgamEl.value = String(cgam);
    $('o-cgam').textContent = Number(cgamEl.value).toFixed(2);
  }

  function emOn(u, mode, q, kappa, s = 1) {
    u.set_field_substeps(s);
    u.set_em(mode, q, kappa);
    setEMUI(mode, q, kappa, s);
    return u;
  }

  /** Auxiliary off-screen universe initialized to a given scenario. */
  function auxScenario(W, H, D, sc, m) {
    const u = new Universe(W, H, D, m, 0, 1);
    try {
      u.set_scenario(sc);
      u.set_mass(m);
      return u;
    } catch (err) {
      u.free();
      throw err;
    }
  }

  /** Espectro [ω, S] de autocorrelación del universo `u`. */
  function autoSpectrum(u) {
    const nb = u.autocorrelation_spectrum();
    return Array.from(api.f32view(u.autocorrelation_spectrum_ptr(), 2 * nb));
  }

  /** Picos locales de un espectro [ω, S] por encima de `frac` del máximo dentro de |ω| < wmax. */
  function specPeaks(sp, frac, wmax = Math.PI, refMaxW = wmax) {
    let mx = 0;
    for (let i = 0; i < sp.length; i += 2) {
      if (Math.abs(sp[i]) < refMaxW) mx = Math.max(mx, sp[i + 1]);
    }
    const pk = [];
    for (let i = 2; i < sp.length - 2; i += 2) {
      const s = sp[i + 1];
      if (Math.abs(sp[i]) < wmax && s > frac * mx && s >= sp[i - 1] && s > sp[i + 3]) pk.push(sp[i]);
    }
    return pk;
  }

  /** Desenvuelve una secuencia periódica `vals` módulo `period` usando `minImage`. */
  function unwrapPeriodic(vals, period) {
    if (!vals.length) return [];
    const out = [vals[0]];
    for (let i = 1; i < vals.length; i++) {
      out.push(out[i - 1] + minImage(vals[i] - vals[i - 1], period));
    }
    return out;
  }

  /** Ejecuta `total` pasos de `u.step_n` por bloques cediendo al bucle UI en cada bloque. */
  async function stepChunked(u, total, chunk, onFrac) {
    let done = 0;
    while (done < total) {
      const n = Math.min(chunk, total - done);
      const r = u.step_n(n);
      const ran = (typeof r === 'number' && Number.isFinite(r) && r >= 0) ? r : n;
      if (ran === 0) break;
      done += ran;
      if (onFrac) onFrac(Math.min(1, done / total));
      await api.yieldFrame();
    }
  }

  return {
    tracker,
    auxUniverse,
    MS2,
    MS3,
    setEMUI,
    emOn,
    auxScenario,
    autoSpectrum,
    specPeaks,
    unwrapPeriodic,
    stepChunked,
  };
}
