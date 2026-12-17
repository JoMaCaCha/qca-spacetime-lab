// Shared helpers used across multiple experiment submodules.

import { $, minImage, unpackVortices, unpackUnruhModes } from '../utils.js';

export { unpackUnruhModes };

/** Lee los puntos 3D de líneas de vórtice como `Float32Array` desacoplado de la memoria WASM. */
export function readVortexLinePoints(u, f32view) {
  if (typeof u.vortex_line_points_ptr === 'function' && typeof u.vortex_line_points_len === 'function') {
    const len = u.vortex_line_points_len();
    return len > 0 ? f32view(u.vortex_line_points_ptr(), len).slice() : new Float32Array(0);
  }
  return u.vortex_line_points();
}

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

  function assertAuxAllocated(u) {
    const uw = u.width();
    const uh = u.height();
    if (typeof u.get_image_len === 'function' && u.get_image_len() < uw * uh * 4) {
      const msg = typeof u.take_message === 'function' ? u.take_message() : '';
      throw new RangeError(msg || `Insufficient WASM memory for auxiliary ${uw}×${uh} universe`);
    }
    return u;
  }

  function auxUniverse(w, h, d, m = 0.5, g = 0.1) {
    const a = new Universe(w, h, d, m, g, 1);
    try {
      assertAuxAllocated(a);
      a.set_neighbor_coupling(0);
      a.set_capacity(0);
      return a;
    } catch (err) {
      a.free();
      throw err;
    }
  }

  function setEMUI(mode, q, kappa, s) {
    if (typeof api.syncEmControlsFromUniverse === 'function' && api.S && api.S.u) {
      api.syncEmControlsFromUniverse();
      return;
    }
    if ($('em-mode')) $('em-mode').value = String(mode);
    const subsEl = $('s-subs');
    if (subsEl) {
      if (Number.isFinite(s) && s > Number(subsEl.max || 4)) subsEl.max = String(s);
      subsEl.value = String(s);
      if ($('o-subs')) $('o-subs').textContent = subsEl.value;
    }
    const qEl = $('s-q');
    if (qEl) {
      if (Number.isFinite(q) && q > Number(qEl.max || 0.01)) qEl.max = String(q);
      qEl.value = String(q);
      if ($('o-q')) $('o-q').textContent = Number(qEl.value).toFixed(4);
    }
    const cgamEl = $('s-cgam');
    if (cgamEl) {
      const cgam = Math.sqrt(Math.max(0, kappa));
      const dim = (api.S && api.S.dim) || 2;
      const maxCgam = Math.max(cgam, (Number(s) || 1) / Math.sqrt(dim));
      cgamEl.max = maxCgam.toFixed(3);
      cgamEl.value = String(cgam);
      if ($('o-cgam')) $('o-cgam').textContent = Number(cgamEl.value).toFixed(2);
    }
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
      assertAuxAllocated(u);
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
    let nb = u.autocorrelation_spectrum();
    if (typeof u.autocorrelation_spectrum_len === 'function') {
      nb = Math.min(nb, Math.floor(u.autocorrelation_spectrum_len() / 2));
    }
    return nb > 0 ? Array.from(api.f32view(u.autocorrelation_spectrum_ptr(), 2 * nb)) : [];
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

  /** Lee los vórtices 2D del último `analyze_vortices()` con cota de longitud segura. */
  function readVortices(u) {
    let n = u.analyze_vortices();
    if (typeof u.vortex_data_len === 'function') {
      n = Math.min(n, Math.floor(u.vortex_data_len() / 3));
    }
    return n > 0 ? unpackVortices(api.f32view(u.vortex_data_ptr(), 3 * n), n) : [];
  }

  /** Calcula y lee el perfil radial `[bin, densidad]` centrado en `(x, y, z)`. */
  function readRadialProfile(u, x, y, z) {
    let nb = u.compute_radial_profile(x, y, z);
    if (typeof u.radial_profile_len === 'function') {
      nb = Math.min(nb, Math.floor(u.radial_profile_len() / 2));
    }
    const pr = nb > 0 ? api.f64view(u.radial_profile_ptr(), 2 * nb) : new Float64Array(0);
    const prof = new Array(nb);
    for (let b = 0; b < nb; b++) prof[b] = [b, pr[2 * b]];
    return prof;
  }

  /** Lee las fracciones de ramificación del bosón Z para un valor dado de `sin² θ_W`. */
  function readZBranching(u, s2w) {
    const ptr = u.z_branching_ptr(s2w);
    const len = typeof u.z_branching_len === 'function' ? Math.min(4, u.z_branching_len()) : 4;
    return len > 0 ? Array.from(api.f64view(ptr, len)) : [];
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
    readVortices,
    readRadialProfile,
    readVortexLinePoints: (u) => readVortexLinePoints(u, api.f32view),
    readZBranching,
    unpackUnruhModes,
  };
}
