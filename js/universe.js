// Layer 2a: Universe lifecycle, live physics parameter controls (EM, Higgs, Yukawa, Gravity), and busy gating.

import {
  $,
  setSafeRichText,
  readFinite,
  readInt,
  setSegActive,
} from './utils.js';
import {
  bi,
} from './i18n.js';
import {
  Universe,
  S,
  viewCanvas,
  markDirty,
  markLiveDirty,
  isBusy,
  haltWithFatalError,
  cancelBackgroundWork,
  showToast,
  consumeWasmMessage,
  takeTranslatedWasmMessage,
  U,
  setCanvasAspect,
  clearAnalogTimer,
  resetRenderViewCache,
  resetScenarioSubstate,
  resetHistory,
  updateSeedPlaceholder,
  resizeOverlay,
} from './state.js';

// ---------------------------------------------------------------- busy state management
const SAFE_WHEN_BUSY_IDS = new Set([
  'btn-exp-cancel',
  'btn-aside-cancel',
  'btn-pl-stop',
  'color-mode',
  's-gamma',
]);

export const PLACE_BTNS = [
  ['btn-tube', 'tube'],
  ['btn-charge', 'charge'],
  ['btn-quark', 'quark'],
  ['btn-ctube', 'ctube'],
];

export function setPlacement(mode) {
  S.place = mode || null;
  for (const [id, tag] of PLACE_BTNS) {
    const btn = $(id);
    if (btn) btn.setAttribute('aria-pressed', S.place === tag ? 'true' : 'false');
  }
}

export function clearPlacement() {
  setPlacement(null);
}

export function setBusy(on, source = null) {
  S.busy = on;
  if (on) {
    clearAnalogTimer();
    cancelBackgroundWork();
  } else {
    S.cancelRequested = false;
  }

  const locked = Boolean(on || S.crashed);
  document.querySelectorAll('button[data-exp]').forEach((b) => {
    b.disabled = locked;
  });

  document.querySelectorAll('#lang-seg button').forEach((b) => {
    b.disabled = locked;
  });

  const aside = document.querySelector('aside');
  if (aside) {
    const controls = aside.querySelectorAll('button, select, input');
    for (const el of controls) {
      if (SAFE_WHEN_BUSY_IDS.has(el.id)) continue;
      if (el.closest('#view-seg')) continue;
      if (on) {
        if (!el.disabled) {
          el.dataset.busyDisabled = '1';
          el.disabled = true;
        }
      } else if (el.dataset.busyDisabled === '1') {
        delete el.dataset.busyDisabled;
        if (!S.crashed) el.disabled = false;
      }
    }
  }

  const showGlobalCancel = Boolean(on && source && source !== 'pl');
  const expCancel = $('btn-exp-cancel');
  if (expCancel) {
    expCancel.hidden = !showGlobalCancel;
  }
  const asideBar = $('aside-busy-bar');
  if (asideBar) {
    asideBar.hidden = !showGlobalCancel;
  }
  const plStop = $('btn-pl-stop');
  if (plStop) {
    plStop.hidden = !(on && source === 'pl');
  }

  if (!on && S.u && !S.crashed) {
    try {
      const sc = S.scenario;
      if ($('s-m')) $('s-m').disabled = sc >= 3;
      if ($('s-g')) $('s-g').disabled = sc >= 2;
      if ($('s-emax')) $('s-emax').disabled = sc >= 2;
      if ($('s-alpha')) $('s-alpha').disabled = sc >= 2;
      if ($('s-cap')) $('s-cap').disabled = S.u.gauge_group() > 1 && sc === 0;
      higgsUI(sc === 0 ? S.u.higgs_mode() : 0);
    } catch (err) {
      if (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) {
        haltWithFatalError(err);
        return;
      }
      console.error('setBusy UI sync failed:', err);
    }
  }
  markDirty();
}


// ---------------------------------------------------------------- universe creation
export const DEF = {
  2: { m: 0.5, g: 0.1, emax: 1, alpha: 0.5, cap: 20, spf: 4, soup: 0.5 },
  3: { m: 0.5, g: 0.1, emax: 1, alpha: 0.5, cap: 30, spf: 1, soup: 0.5 },
};

export const SCEN_DEF = {
  0: { m: 0.5, g: 0.1, alpha: 0.5, cap: null, color: 0 },
  1: { m: 0.5, g: -0.03, alpha: 0, cap: 0, color: 0 },
  2: { m: 0.1, g: 0, alpha: 0, cap: 0, color: 3 },
  3: { m: 0, g: 0, alpha: 0, cap: 0, color: 3, spf: 2 },
  4: { m: 0, g: 0, alpha: 0, cap: 0, color: 0, spf: 1 },
  5: { m: 0.3, g: 0, alpha: 0, cap: 0, color: 0, spf: 1 },
  6: { m: 0, g: 0, alpha: 0, cap: 0, color: 0, spf: 1 },
  7: { m: 0, g: 0, alpha: 0, cap: 0, color: 0, spf: 2 },
  8: { m: 0, g: 0, alpha: 0, cap: 0, color: 0, spf: 1 },
  9: { m: 0, g: 0, alpha: 0, cap: 0, color: 0, spf: 1 },
  10: { m: 1.4, g: -0.005, alpha: 0, cap: 0, color: 0, spf: 1 },
};

export function sliderSet(id, v) {
  const el = $(id);
  if (!el) return;
  el.value = String(v);
  el.dispatchEvent(new Event('input'));
}


export function createUniverse(grid, opts = {}) {
  clearAnalogTimer();
  clearPlacement();
  S.bandPop = undefined;
  S.skyB = undefined;
  const [kind, size] = grid.split('-');
  const reqDim = kind === '3d' ? 3 : 2;
  let reqW;
  let reqH;
  let reqD;
  if (size.includes('x')) {
    [reqW, reqH, reqD] = size.split('x').map(Number);
    reqD = reqDim === 3 ? (reqD || 1) : 1;
  } else {
    const n = parseInt(size, 10);
    reqW = n;
    reqH = n;
    reqD = reqDim === 3 ? n : 1;
  }
  if (S.u) {
    try { S.u.free(); } catch (_) { /* ignore */ }
    S.u = null;
  }
  const makeUniverse = typeof opts.factory === 'function'
    ? opts.factory
    : (w, h, dep, m, g, e) => new Universe(w, h, dep, m, g, e);
  const checkAllocated = (u) => {
    const uw = u.width();
    const uh = u.height();
    const needImg = uw * uh * 4;
    if (typeof u.get_image_len === 'function' && u.get_image_len() < needImg) {
      const msg = takeTranslatedWasmMessage(u);
      try { u.free(); } catch (_) { /* ignore */ }
      throw new RangeError(msg || `Insufficient WASM memory for ${uw}×${uh} image buffer`);
    }
    return u;
  };
  const restoreFallback = () => {
    try {
      clearAnalogTimer();
      const fb = DEF[2];
      S.u = checkAllocated(makeUniverse(128, 128, 1, fb.m, fb.g, fb.emax));
      Object.assign(S, {
        W: S.u.width(),
        H: S.u.height(),
        D: S.u.depth(),
        dim: S.u.dim(),
        nc: S.u.channels(),
        grid: '2d-128',
        scenario: 0,
        place: null,
      });
      resetRenderViewCache();
      resetScenarioSubstate({ clearConfigs: true });
      if ($('scenario')) $('scenario').value = '0';
      if ($('grid')) $('grid').value = '2d-128';
      if ($('view3d')) $('view3d').hidden = true;
      if ($('color-mode')) $('color-mode').value = '0';
      if (typeof S.u.set_render_mode === 'function') S.u.set_render_mode(0);
      if (viewCanvas) {
        viewCanvas.width = S.W;
        viewCanvas.height = S.H;
      }
      setCanvasAspect(S.W, S.H);
      scenarioPanels(0);
      syncControlsFromUniverse();
      resetHistory();
      markDirty();
    } catch (fallbackErr) {
      haltWithFatalError(fallbackErr);
    }
  };
  let activeGrid = grid;
  let activeDim = reqDim;
  let d = DEF[activeDim];
  let fellBack = false;
  try {
    S.u = checkAllocated(makeUniverse(reqW, reqH, reqD, d.m, d.g, d.emax));
  } catch (err) {
    console.error(`Failed to allocate Universe(${reqW}x${reqH}x${reqD}):`, err);
    const isTrap = typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError;
    if (isTrap) {
      haltWithFatalError(err);
      throw err;
    }
    if (opts.strict) {
      // Restore a safe interactive 128² fallback if WASM is still healthy, but still reject the
      // strict caller (experiments) so it never runs with a silently mismatched grid geometry.
      restoreFallback();
      throw err;
    }
    if (grid !== '2d-128') {
      try {
        activeGrid = '2d-128';
        activeDim = 2;
        d = DEF[2];
        S.u = checkAllocated(makeUniverse(128, 128, 1, d.m, d.g, d.emax));
        fellBack = true;
      } catch (fallbackErr) {
        haltWithFatalError(fallbackErr);
        throw fallbackErr;
      }
    } else {
      haltWithFatalError(err);
      throw err;
    }
  }
  // Read back actual (possibly clamped) dimensions from WASM (M-4)
  const W = S.u.width();
  const H = S.u.height();
  const D = S.u.depth();
  if (opts.strict && (W !== reqW || H !== reqH || D !== reqD)) {
    try { S.u.free(); } catch (_) { /* ignore */ }
    S.u = null;
    restoreFallback();
    throw new RangeError(`Requested grid ${reqW}×${reqH}×${reqD} was clamped to ${W}×${H}×${D}`);
  }
  const dim = S.u.dim();
  const nc = S.u.channels();
  Object.assign(S, { W, H, D, dim, nc, grid: activeGrid });
  if (fellBack && $('grid')) {
    $('grid').value = activeGrid;
  }
  resetRenderViewCache();
  resetScenarioSubstate({ clearConfigs: true });
  if (viewCanvas) {
    viewCanvas.width = W;
    viewCanvas.height = H;
  }
  setCanvasAspect(W, H);
  if (!opts.keepSliders) {
    sliderSet('s-m', d.m);
    sliderSet('s-g', d.g);
    sliderSet('s-emax', d.emax);
    sliderSet('s-alpha', d.alpha);
    sliderSet('s-cap', d.cap);
    sliderSet('s-spf', d.spf);
  } else {
    applyAllSliders();
  }
  $('view3d').hidden = dim !== 3;
  $('s-slice').max = String(Math.max(0, D - 1));
  S.slice = Math.floor(D / 2);
  $('s-slice').value = String(S.slice);
  $('o-slice').textContent = String(S.slice);
  S.u.set_view(S.view, S.slice);
  S.u.set_render_mode(readInt('color-mode', 0, 0, 6));
  autoGamma();
  gravityDefaults();
  S.scenario = typeof S.u.scenario === 'function' ? S.u.scenario() : 0;
  emDefaults();
  $('gauge-group').value = '1';
  $('dirac-colour').value = '1';
  S.bath = false;
  applyGroupUI();
  $('higgs-mode').value = '0';
  higgsUI(0);
  S.relaxLeft = 0;
  $('scenario').value = String(S.scenario);
  resetHistory();
  resizeOverlay();
  scenarioPanels(S.scenario);
  consumeWasmMessage(S.u, 'w-warn');
  if (fellBack) {
    showToast(bi(
      'No se pudo asignar la malla solicitada (memoria insuficiente); se restauró 128².',
      'Could not allocate the requested grid (insufficient memory); restored 128².',
    ), 'w-warn');
  }
  markDirty();
}

/** Creates a universe and enters a scenario with default parameters, without seeding. */
export function scenarioUniverse(grid, sc, opts = {}) {
  const strict = opts.strict ?? Boolean(S.labRunning);
  createUniverse(grid, { ...opts, strict });
  S.u.set_scenario(sc);
  const msg = takeTranslatedWasmMessage(S.u);
  const actualSc = S.u.scenario();
  if (actualSc !== sc) {
    if (strict) {
      throw new Error(msg || `No se pudo activar el escenario ${sc} en ${grid}.`);
    }
    if (msg) showToast(msg, 'w-warn');
  } else if (msg) {
    showToast(msg, 'w-warn');
  }
  S.scenario = actualSc;
  S.nc = S.u.channels();
  $('scenario').value = String(actualSc);
  const d = SCEN_DEF[actualSc];
  sliderSet('s-m', d.m);
  sliderSet('s-g', d.g);
  sliderSet('s-alpha', d.alpha);
  sliderSet('s-cap', d.cap === null ? DEF[S.dim].cap : d.cap);
  $('color-mode').value = String(d.color);
  S.u.set_render_mode(d.color);
  emDefaults();
  scenarioPanels(actualSc);
  markDirty();
  return S.u;
}


export function seedSoup() {
  if (!S.u) return;
  if (S.scenario !== 0) {
    showToast(bi('La sopa primordial solo aplica en el escenario Materia.', 'Primordial soup is only available in the Matter scenario.'), 'w-info');
    return;
  }
  let s = parseInt($('seed').value, 10);
  if (!Number.isFinite(s)) s = Math.random() * 2 ** 31;
  s = s >>> 0;
  S.seed = s;
  S.hasSeed = true;
  updateSeedPlaceholder();
  $('seed').value = '';
  S.u.seed_random_soup(DEF[S.dim].soup, s);
  resetHistory();
}


export function autoGamma() {
  sliderSet('s-gamma', S.dim === 3 && S.view === 0 ? 2 : 0.5);
}

export function applyCap(live = false) {
  if (!S.u) return;
  let r = readFinite('s-cap', 20, 0, 60);
  if (r > 0 && r < 10) r = 10;
  S.u.set_capacity(r === 0 ? 0 : r * readFinite('s-emax', 1, 0.1, 4));
  consumeWasmMessage(S.u, 'w-warn');
  if (live) markLiveDirty();
  else markDirty();
}

export function applyAllSliders() {
  if (!S.u) return;
  S.u.set_g(readFinite('s-g', 0.1, -0.2, 0.5));
  S.u.set_e_max(readFinite('s-emax', 1, 0.1, 4));
  S.u.set_mass(readFinite('s-m', 0.5, 0, 1.5));
  S.u.set_neighbor_coupling(readFinite('s-alpha', 0.5, 0, 1));
  applyCap();
  S.spf = readInt('s-spf', 4, 1, 64);
}

// ---------------------------------------------------------------- electromagnetism (§2.9)
export function emKappa() {
  const c = readFinite('s-cgam', 0.5, 0.01, 4);
  return c * c;
}

function setSliderDisplay(id, val, digits) {
  const el = $(id);
  if (!el || !Number.isFinite(val)) return;
  if (el.dataset) {
    if (el.dataset.defaultMin === undefined && el.min !== undefined) el.dataset.defaultMin = String(el.min);
    if (el.dataset.defaultMax === undefined && el.max !== undefined) el.dataset.defaultMax = String(el.max);
    if (el.dataset.defaultMin !== undefined) el.min = el.dataset.defaultMin;
    if (el.dataset.defaultMax !== undefined) el.max = el.dataset.defaultMax;
  }
  const lo = parseFloat(el.min);
  const hi = parseFloat(el.max);
  if (Number.isFinite(lo) && val < lo) el.min = String(val);
  if (Number.isFinite(hi) && val > hi) el.max = String(val);
  el.value = String(val);
  const out = $('o' + id.slice(1));
  if (out) out.textContent = digits === 0 ? val.toFixed(0) : val.toFixed(digits);
}

/** Pure UI synchronization for EM controls from WASM getters (does not mutate S.u or emit events). */
export function syncEmControlsFromUniverse() {
  if (!S.u) return;
  if (typeof S.u.em_mode === 'function' && $('em-mode')) {
    $('em-mode').value = String(S.u.em_mode());
  }
  const n = typeof S.u.gauge_group === 'function' ? S.u.gauge_group() : (S.ncol || 1);
  if ($('s-q')) {
    if (n > 1 && S.scenario === 0) {
      $('s-q').max = '0.05';
    } else if (n === 1 && S.scenario === 0) {
      $('s-q').max = '0.01';
    }
  }
  if (typeof S.u.em_q === 'function' && $('s-q')) {
    const q = S.u.em_q();
    if (Number.isFinite(q)) {
      if (q > Number($('s-q').max || 0.01)) $('s-q').max = String(q);
      $('s-q').value = String(q);
      if ($('o-q')) $('o-q').textContent = q.toFixed(4);
    }
  }
  let subs = 1;
  if (typeof S.u.field_substeps === 'function') {
    const sVal = S.u.field_substeps();
    if (Number.isFinite(sVal) && sVal >= 1) subs = Math.round(sVal);
    if ($('s-subs')) {
      $('s-subs').value = String(subs);
      if ($('o-subs')) $('o-subs').textContent = String(subs);
    }
  }
  const cgamEl = $('s-cgam');
  if (cgamEl && typeof S.u.em_kappa === 'function') {
    const actualC = Math.sqrt(Math.max(0, S.u.em_kappa()));
    if (Number.isFinite(actualC)) {
      const cflMax = subs / Math.sqrt(S.dim || 2);
      cgamEl.max = Math.max(cflMax, actualC).toFixed(3);
      cgamEl.value = String(actualC);
      if ($('o-cgam')) $('o-cgam').textContent = actualC.toFixed(2);
    }
  }
}

export function applyEM(live = false) {
  if (!S.u) return;
  const s = readInt('s-subs', 1, 1, 4);
  if (typeof S.u.set_field_substeps === 'function') S.u.set_field_substeps(s);
  const cgamEl = $('s-cgam');
  if (cgamEl) {
    cgamEl.max = (s / Math.sqrt(S.dim)).toFixed(3);
    if ($('o-cgam')) $('o-cgam').textContent = Number(cgamEl.value).toFixed(2);
  }
  const mode = readInt('em-mode', 0, 0, 2);
  const hm = typeof S.u.higgs_mode === 'function' ? S.u.higgs_mode() : 0;
  // While Higgs owns the U(1) coupling (q = g'/2 in mode 2 or s-hq in mode 1), preserve WASM's q
  // so moving #s-subs or #s-cgam cannot overwrite higgs.gp from a stale #s-q slider value.
  const qArg = hm > 0 && typeof S.u.em_q === 'function' && Number.isFinite(S.u.em_q())
    ? S.u.em_q()
    : readFinite('s-q', 0.004, 0, 2);
  S.u.set_em(mode, qArg, emKappa());
  consumeWasmMessage(S.u, 'w-warn');
  syncEmControlsFromUniverse();
  S.emRmsHist = [];
  S.lastEmRmsStep = -1;
  if (live) markLiveDirty();
  else markDirty();
}

export function updateEmHint() {
  const el = $('em-hint');
  if (!el) return;
  const dirac = S.scenario === 2 || S.scenario === 3;
  el.textContent = dirac
    ? bi(
      'Escenario Dirac con U(1): κ = 1 y s = 2, así que c_γ = c, el mismo cono de luz que la materia (§2.10). Es la electrodinámica clásica de una onda de espín ½: no hay pares (la norma se conserva) ni QED.',
      'Dirac scenario with U(1): κ = 1 and s = 2, so c_γ = c, sharing the light cone with matter (§2.10). Classical electrodynamics of a spin-½ wave: no pair creation (norm is conserved) and not QED.',
    )
    : bi(
      'Electromagnetismo clásico real: invariancia gauge y ley de Gauss exactas en la red, fotones y efecto Aharonov–Bohm sobre la onda de materia. No es QED: no hay creación de pares ni correcciones cuánticas. En el escenario materia el fotón viaja a c_γ = √κ = 0,5·c, no a c (§1.1).',
      'True classical electromagnetism: exact lattice gauge invariance and Gauss’s law, photons, and Aharonov–Bohm effect on the matter wave. Not QED: no pair creation or quantum loops. In the Matter scenario photons travel at c_γ = √κ = 0.5·c, not c (§1.1).',
    );
}

export function emDefaults() {
  const dirac = S.scenario === 2 || S.scenario === 3;
  const subs = dirac ? 2 : 1;
  if ($('s-q')) {
    $('s-q').max = dirac ? '2' : '0.01';
    $('s-q').step = dirac ? '0.05' : '0.0005';
  }
  if ($('em-mode')) $('em-mode').value = '0';
  if ($('s-cgam')) $('s-cgam').max = (subs / Math.sqrt(S.dim || 2)).toFixed(3);
  setSliderDisplay('s-subs', subs, 0);
  setSliderDisplay('s-q', dirac ? 1 : 0.004, 4);
  setSliderDisplay('s-cgam', dirac ? 1 : 0.5, 2);
  applyEM();
  updateEmHint();
}

export function colourOptions(n) {
  const sel = $('inj-colour');
  if (!sel) return;
  const names = n === 2
    ? [bi('↑ (arriba)', '↑ (up)'), bi('↓ (abajo)', '↓ (down)')]
    : n === 3
      ? [bi('rojo', 'red'), bi('verde', 'green'), bi('azul', 'blue')]
      : ['—'];
  const prevVal = sel.value;
  const existing = sel.options || sel.children;
  if (
    existing
    && existing.length === names.length
    && Array.from(existing).every((o, i) => o.value === String(i) && o.textContent === names[i])
  ) {
    return;
  }
  const opts = names.map((t, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = t;
    return o;
  });
  sel.replaceChildren(...opts);
  const prevIdx = Number(prevVal);
  if (prevVal !== '' && Number.isInteger(prevIdx) && prevIdx >= 0 && prevIdx < names.length) {
    sel.value = String(prevIdx);
  } else {
    sel.value = '0';
  }
}

/** Pure UI synchronization for gauge group state (does not mutate S.u). */
export function syncGroupUI() {
  if (!S.u) return;
  const n = typeof S.u.gauge_group === 'function' ? S.u.gauge_group() : (S.ncol || 1);
  S.ncol = n;
  if ($('gauge-group') && S.scenario === 0) $('gauge-group').value = String(n);
  if ($('sun-tools')) $('sun-tools').hidden = n === 1 || S.scenario !== 0;
  if ($('row-inj-colour')) {
    $('row-inj-colour').hidden = !(n > 1 && (S.scenario === 0 || S.scenario === 2));
  }
  colourOptions(n);
  if (!isBusy() && $('s-cap')) $('s-cap').disabled = n > 1 && S.scenario === 0;
  syncEmControlsFromUniverse();
}

export function applyGroupUI() {
  if (!S.u) return;
  const n = S.u.gauge_group();
  syncGroupUI();
  if (n > 1) sliderSet('s-spf', 1);
  if (n > 1 && S.scenario === 0) {
    setSliderDisplay('s-subs', 2, 0);
    if ($('s-q')) $('s-q').max = '0.05';
    setSliderDisplay('s-q', 0.007, 4);
    applyEM();
  }
  if (n > 1 && S.scenario === 2) {
    setSliderDisplay('s-subs', 2, 0);
    setSliderDisplay('s-cgam', 1, 2);
    setSliderDisplay('s-q', 0.5, 4);
    applyEM();
  }
}

// ---------------------------------------------------------------- Higgs (§2.12)
export function higgsUI(mode) {
  $('row-hq').hidden = mode !== 1;
  $('row-hg').hidden = mode < 2;
  $('row-hgp').hidden = mode !== 2;
  if (!isBusy()) {
    if ($('btn-higgs-apply')) $('btn-higgs-apply').disabled = mode === 0;
    $('btn-hflux').disabled = mode !== 1 && mode !== 2;
    $('btn-mpair').disabled = mode !== 1 || S.dim !== 3;
    $('btn-hedgehog').disabled = mode !== 3;
    if ($('s-q')) $('s-q').disabled = mode > 0;
  }
  $('ew-boson-tools').hidden = mode !== 2;
}

export function applyHiggs(mode) {
  if (!S.u) return;
  const v = readFinite('s-hv', 1, 0, 2);
  const lam = readFinite('s-hl', 0.00125, 0, 0.06);
  S.diagSeries = null;
  if (mode === 0) {
    S.u.set_higgs(0, v, lam);
    consumeWasmMessage(S.u, 'w-warn');
    const actual = typeof S.u.higgs_mode === 'function' ? S.u.higgs_mode() : 0;
    if ($('higgs-mode')) $('higgs-mode').value = String(actual);
    if (actual !== 0) {
      higgsUI(actual);
      syncGroupUI();
      markDirty();
      return;
    }
    if ($('s-q')) {
      $('s-q').max = '0.01';
      $('s-q').step = '0.0005';
    }
    const qReset = typeof S.u.em_q === 'function' && Number.isFinite(S.u.em_q())
      ? Math.min(0.01, Math.max(0, S.u.em_q()))
      : 0.004;
    S.u.set_em(0, qReset, 0.25);
    syncGroupUI();
    applyCap();
    seedSoup();
    $('color-mode').value = '0';
    S.u.set_render_mode(0);
    higgsUI(0);
    markDirty();
    return;
  }
  if (mode === 3 && S.dim !== 3) {
    showToast(bi(
      "El monopolo de 't Hooft–Polyakov es 3D: elige una malla 3D.",
      "The 't Hooft–Polyakov monopole is 3D: choose a 3D grid.",
    ), 'w-warn');
    $('higgs-mode').value = String(typeof S.u.higgs_mode === 'function' ? S.u.higgs_mode() : 0);
    return;
  }
  S.u.set_field_substeps(S.dim === 3 ? 2 : 1);
  if (mode === 1) {
    S.u.set_em(2, readFinite('s-hq', 0.1, 0, 0.4), 0.25);
    S.u.set_compact_magnetic_energy($('chk-compact').checked);
    S.u.set_higgs(1, v, lam);
  } else if (mode === 2) {
    S.u.set_em(2, 0, 0.25);
    S.u.set_electroweak_couplings(readFinite('s-hg', 0.3, 0.05, 1), readFinite('s-hgp', 0.18, 0, 0.6));
    S.u.set_higgs(2, v, lam);
  } else {
    S.u.set_em(2, 0, 0.25);
    S.u.set_adjoint_higgs(readFinite('s-hg', 0.5, 0.05, 1), v, lam);
  }
  consumeWasmMessage(S.u, 'w-warn');
  const actual = typeof S.u.higgs_mode === 'function' ? S.u.higgs_mode() : mode;
  if ($('higgs-mode')) $('higgs-mode').value = String(actual);
  higgsUI(actual);
  syncGroupUI();
  if (actual !== mode) {
    markDirty();
    return;
  }
  S.u.add_higgs_noise(0.01, (Math.random() * 2 ** 31) >>> 0);
  $('color-mode').value = '6';
  S.u.set_render_mode(6);
  resetHistory();
}

export function higgsDefaults(mode) {
  if (mode === 1) { sliderSet('s-hv', 1); sliderSet('s-hl', 0.00125); sliderSet('s-hq', 0.1); }
  if (mode === 2) { sliderSet('s-hv', 1); sliderSet('s-hl', 0.0056); sliderSet('s-hg', 0.3); sliderSet('s-hgp', 0.18); }
  if (mode === 3) { sliderSet('s-hv', 1); sliderSet('s-hl', 0.05); sliderSet('s-hg', 0.5); }
}

// ---------------------------------------------------------------- domain walls & Yukawa (§2.13)
export function applyYukawa(live = false) {
  if (!S.u) return;
  const mode = readInt('mass-mode', 0, 0, 2);
  S.u.set_yukawa(mode, readFinite('s-yy', 0.3, 0.05, 0.8), readFinite('s-yv', 1, 0.2, 2), readFinite('s-ymh', 0.3, 0.05, 1));
  consumeWasmMessage(S.u, 'w-warn');
  if (live) markLiveDirty();
  else markDirty();
}

// ---------------------------------------------------------------- gravity (§2.6)
export function gravGamma() {
  const maxAttr = $('s-gamma-g') ? Number($('s-gamma-g').max) : 5e-6;
  const hi = Number.isFinite(maxAttr) && maxAttr > 5e-6 ? maxAttr : 5e-6;
  return readFinite('s-gamma-g', 1e-6, 0, hi);
}

export function applyGravity(live = false) {
  if (!S.u) return;
  const mode = readInt('grav-mode', 0, 0, 2);
  S.u.set_gravity(mode, gravGamma());
  consumeWasmMessage(S.u, 'w-warn');
  if (mode !== 1 && $('chk-exp').checked) $('chk-exp').checked = false;
  if (live) markLiveDirty();
  else markDirty();
}

export function gravityDefaults() {
  $('s-cg').max = (1 / Math.sqrt(S.dim)).toFixed(3);
  $('grav-mode').value = '0';
  $('chk-exp').checked = false;
  $('s-gamma-g').max = '5e-6';
  $('s-gamma-g').value = '1e-6';
  $('o-gamma-g').textContent = '1.0e-6';
  sliderSet('s-cg', 0.5);
}

export function setGravUI(mode, gamma) {
  if ($('grav-mode')) $('grav-mode').value = String(mode);
  const gNum = Number(gamma);
  const sl = $('s-gamma-g');
  if (sl && Number.isFinite(gNum)) {
    if (sl.dataset && sl.dataset.defaultMax === undefined) {
      sl.dataset.defaultMax = sl.max || '5e-6';
    }
    if (gNum > Number(sl.max || 5e-6)) sl.max = String(gNum);
    sl.value = String(gNum);
  }
  if ($('o-gamma-g') && Number.isFinite(gNum)) {
    $('o-gamma-g').textContent = gNum.toExponential(1);
  }
}


/** Single source of truth for panel visibility per scenario (§4.5, M-4). */
export function syncControlsFromUniverse() {
  if (!S.u) return;
  S.W = S.u.width();
  S.H = S.u.height();
  S.D = S.u.depth();
  S.dim = S.u.dim();
  S.nc = S.u.channels();
  S.scenario = S.u.scenario();
  if ($('scenario')) $('scenario').value = String(S.scenario);
  const gridSel = $('grid');
  if (gridSel) {
    const existingCustom = gridSel.querySelector('option[data-custom-grid="1"]');
    const hasOpt = Array.from(gridSel.options).some((o) => o.dataset.customGrid !== '1' && o.value === S.grid);
    if (hasOpt) {
      if (existingCustom) existingCustom.remove();
      gridSel.value = S.grid;
    } else if (S.grid) {
      const opt = existingCustom || document.createElement('option');
      opt.dataset.customGrid = '1';
      opt.value = S.grid;
      opt.textContent = S.dim === 3 ? `${S.W}×${S.H}×${S.D} (exp)` : `${S.W}×${S.H} (exp)`;
      if (!existingCustom) gridSel.append(opt);
      gridSel.value = S.grid;
    }
  }
  const grp = String(S.u.gauge_group());
  if ($('gauge-group')) $('gauge-group').value = grp;
  if ($('dirac-colour')) $('dirac-colour').value = grp;
  const hm = S.scenario === 6 ? 0 : S.u.higgs_mode();
  if ($('higgs-mode')) $('higgs-mode').value = String(hm);
  if (typeof S.u.compact_magnetic_energy === 'function' && $('chk-compact')) {
    $('chk-compact').checked = Boolean(S.u.compact_magnetic_energy());
  }
  if (typeof S.u.weyl_variant === 'function' && $('weyl-var')) {
    $('weyl-var').value = String(S.u.weyl_variant());
  }
  if (typeof S.u.weyl_kz === 'function' && $('s-kz')) {
    const kz = S.u.weyl_kz();
    if (Number.isFinite(kz)) {
      $('s-kz').value = String(kz);
      if ($('o-kz')) $('o-kz').textContent = kz.toFixed(2);
    }
  }
  if (typeof S.u.dirac_order_fixed === 'function' && $('order-seg')) {
    const fixed = Boolean(S.u.dirac_order_fixed());
    setSegActive($('order-seg').querySelectorAll('button'), (b) => (b.dataset.order === '1') === fixed);
  }
  if (S.scenario === 10 && S.an) {
    const st = S.an.setup;
    const si = st <= 1 && Array.isArray(S.an.info) ? S.an.info : null;
    const mm = (st <= 1 && si && si.length > 12)
      ? si[12]
      : (typeof S.u.mass === 'function' ? S.u.mass() : NaN);
    if (Number.isFinite(mm)) setSliderDisplay('s-m', mm, 3);
    if (st <= 1) {
      if ($('o-g')) $('o-g').textContent = bi('perfil g(x)', 'g(x) profile');
    } else if (typeof S.u.g === 'function') {
      setSliderDisplay('s-g', S.u.g(), 5);
    }
  } else {
    if (typeof S.u.mass === 'function') setSliderDisplay('s-m', S.u.mass(), 3);
    if (typeof S.u.g === 'function') setSliderDisplay('s-g', S.u.g(), 3);
  }
  const emaxVal = typeof S.u.e_max === 'function' ? S.u.e_max() : NaN;
  if (Number.isFinite(emaxVal)) setSliderDisplay('s-emax', emaxVal, 3);
  if (typeof S.u.alpha === 'function') setSliderDisplay('s-alpha', S.u.alpha(), 2);
  if (typeof S.u.capacity === 'function') {
    const capVal = S.u.capacity();
    if (Number.isFinite(capVal)) {
      const capRatio = capVal <= 0 ? 0 : (Number.isFinite(emaxVal) && emaxVal > 0 ? capVal / emaxVal : capVal);
      setSliderDisplay('s-cap', capRatio, 0);
    }
  }
  if (typeof S.u.gravity_mode === 'function' && $('grav-mode')) {
    $('grav-mode').value = String(S.u.gravity_mode());
  }
  if (typeof S.u.expansion_active === 'function' && $('chk-exp')) {
    $('chk-exp').checked = Boolean(S.u.expansion_active());
  }
  if (typeof S.u.gravity_gamma === 'function') {
    const gm = S.u.gravity_gamma();
    if (Number.isFinite(gm)) {
      const sl = $('s-gamma-g');
      if (sl) {
        if (sl.dataset) {
          if (sl.dataset.defaultMax === undefined) sl.dataset.defaultMax = sl.max || '5e-6';
          sl.max = sl.dataset.defaultMax;
        }
        if (gm > Number(sl.max || 5e-6)) sl.max = String(gm);
        sl.value = String(gm);
      }
      if ($('o-gamma-g')) $('o-gamma-g').textContent = gm.toExponential(1);
    }
  }
  if ($('nord-kind')) $('nord-kind').value = String(S.nordKind || 0);
  if ($('sky-cen')) $('sky-cen').checked = Boolean(S.skyCentered);
  higgsUI(hm);
  syncPanelsUI(S.scenario);
  syncGroupUI();
}

/** Pure panel visibility synchronization (does not clear overlays or mutate S.u). */
export function syncPanelsUI(sc) {
  const d3 = S.dim === 3;
  if ($('p-vortex')) $('p-vortex').hidden = sc !== 1;
  if ($('p-dirac')) $('p-dirac').hidden = !(sc === 2 || sc === 3);
  if ($('p-dirac3d')) $('p-dirac3d').hidden = !(sc === 2 && d3);
  if ($('p-weyl')) $('p-weyl').hidden = sc !== 3;
  if ($('row-kz')) $('row-kz').hidden = !(sc === 3 && !d3);
  if ($('p-nord')) $('p-nord').hidden = !(sc === 2 && !d3);
  if ($('p-light')) $('p-light').hidden = sc !== 4;
  if ($('p-kaplan')) $('p-kaplan').hidden = sc !== 5;
  if ($('p-sm')) $('p-sm').hidden = sc !== 6;
  if ($('p-flavour')) $('p-flavour').hidden = !(sc === 2 && !d3);
  if ($('p-twd')) $('p-twd').hidden = sc !== 7;
  if ($('p-sky')) $('p-sky').hidden = sc !== 8;
  if ($('p-flq')) $('p-flq').hidden = sc !== 9;
  if ($('p-analog')) $('p-analog').hidden = sc !== 10;
  if ($('p-em')) $('p-em').hidden = !(sc === 0 || sc === 2 || sc === 3);
  if ($('p-grav')) $('p-grav').hidden = sc !== 0 && sc !== 1;
  if ($('p-higgs')) $('p-higgs').hidden = sc !== 0;
  if ($('p-walls')) $('p-walls').hidden = !(sc === 2 && !d3);
  if ($('dirac-colour-tools')) $('dirac-colour-tools').hidden = sc !== 2;
  if ($('row-group')) $('row-group').hidden = sc !== 0;
  if ($('row-inj-colour')) {
    $('row-inj-colour').hidden = !(S.ncol > 1 && (sc === 0 || sc === 2));
  }
  if (!isBusy()) {
    if ($('s-m')) $('s-m').disabled = sc >= 3;
    if ($('s-g')) $('s-g').disabled = sc >= 2;
    if ($('s-emax')) $('s-emax').disabled = sc >= 2;
    if ($('s-alpha')) $('s-alpha').disabled = sc >= 2;
  }
  weylWarning();
}

export function scenarioPanels(sc) {
  syncPanelsUI(sc);
  resetScenarioSubstate({ keepAnalog: sc === 10 });
}

export function weylWarning() {
  const el = $('weyl-warn');
  if (!el) return;
  const fixed = readInt('weyl-var', 0, 0, 2) === 0;
  const msg = bi(
    (fixed ? '<b>Orden fijo:</b> es anisótropo y supera c fuera de los ejes (velocidad de grupo hasta 1,22; exacta en los ejes). ' : '')
      + 'La quiralidad neta es 0 en cada cuasi-energía: el compañero de cada nodo está en la misma cuasi-energía (Nielsen–Ninomiya, también en las redes de Floquet). La caminata no tiene un fermión de Weyl sin compañero; el de Higashikawa et al. vive en media zona, que no es local. La anomalía es cuántica.',
    (fixed ? '<b>Fixed order:</b> anisotropic and superluminal off-axis (group velocity up to 1.22; exact along axes). ' : '')
      + 'Net chirality is 0 at every quasi-energy: each node’s partner lies at the same quasi-energy (Nielsen–Ninomiya, including Floquet lattices). The walk has no unpaired Weyl fermion; Higashikawa et al.’s lives on half the Brillouin zone and is non-local. The chiral anomaly is quantum.',
  );
  setSafeRichText(el, msg);
}


export function imprintNeutral(x, y, q) {
  S.u.imprint_vortex(x, y, q);
  S.u.imprint_vortex((x + S.W / 2) % S.W, (y + S.H / 2) % S.H, -q);
  markDirty();
}

export function collision(phase) {
  if (!S.u || S.crashed || isBusy()) return;
  if (S.scenario !== 0) {
    showToast(bi('Las colisiones de paquetes solo aplican en el escenario Materia.', 'Wavepacket collisions are only available in the Matter scenario.'), 'w-info');
    return;
  }
  S.u.clear();
  resetHistory();
  const cx = S.W / 2;
  const cy = S.H / 2;
  const cz = Math.floor(S.D / 2);
  const amount = S.dim === 3 ? 3000 : 300;
  const sep = S.dim === 3 ? 12 : 15;
  S.u.inject_wavepacket(cx - sep, cy, cz, 6, amount, 0.15, 0, 0, 0);
  S.u.inject_wavepacket(cx + sep, cy, cz, 6, amount, -0.15, 0, 0, phase);
  markDirty();
}

