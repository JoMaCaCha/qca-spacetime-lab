// Layer 1: Shared simulation state, WASM handles, canvas views, worker client, and pointer/unit helpers.

import * as wasmPkg from '../pkg/qca_spacetime_lab.js';
const Universe = wasmPkg.QuantumSpacetimeUniverse;
import {
  readU8ClampedView,
  readF32View,
  readF64View,
} from './wasm-mem.js';
import {
  $,
  readFinite,
  readInt,
  safeDpr,
  CancelledError,
  nextFrame,
  fmt,
  unpackVortices,
} from './utils.js';
import {
  tr,
  translateWasmMessage,
} from './i18n.js';
import {
  createWorkerClient,
} from './worker-client.js';
export { Universe };

const SELF_ALIAS_GUARDED = Symbol('qcaSelfAliasGuarded');

/**
 * Runtime defense-in-depth use-after-free (`__wbg_ptr === 0`) and self-alias guards on
 * `QuantumSpacetimeUniverse.prototype`. Complements the build-time guard in `scripts/build_wasm.mjs`
 * so even a raw `wasm-pack` build cannot brick the module via freed handles or self-aliasing.
 */
export function hardenUniversePrototype(Ctor = Universe) {
  const proto = Ctor && Ctor.prototype;
  if (!proto || proto[SELF_ALIAS_GUARDED]) return;
  const assertLivePair = (selfObj, otherObj) => {
    if (!selfObj || selfObj.__wbg_ptr === 0 || !otherObj || otherObj.__wbg_ptr === 0) {
      throw new Error('Use-after-free on QuantumSpacetimeUniverse handle');
    }
  };
  for (const name of ['copy_field_from', 'copy_em_from', 'copy_gauge_from']) {
    const orig = proto[name];
    if (typeof orig !== 'function') continue;
    proto[name] = function guardedCopyFrom(other) {
      assertLivePair(this, other);
      if (other === this || (typeof this.__wbg_ptr === 'number' && other.__wbg_ptr === this.__wbg_ptr)) {
        return;
      }
      return orig.call(this, other);
    };
  }
  if (typeof proto.add_field_from === 'function') {
    const origAdd = proto.add_field_from;
    proto.add_field_from = function guardedAddFieldFrom(other, dx, dy, dz, phase) {
      assertLivePair(this, other);
      if (other === this || (typeof this.__wbg_ptr === 'number' && other.__wbg_ptr === this.__wbg_ptr)) {
        if (typeof this.add_self_shifted === 'function') {
          this.add_self_shifted(dx, dy, dz, phase);
          return;
        }
        throw new Error('Self-aliasing add_field_from requires add_self_shifted export');
      }
      return origAdd.call(this, other, dx, dy, dz, phase);
    };
  }
  for (const name of ['plaquette_distance', 'sm_density_distance', 'spinor_density_distance']) {
    const orig = proto[name];
    if (typeof orig !== 'function') continue;
    proto[name] = function guardedCrossRead(other) {
      assertLivePair(this, other);
      return orig.call(this, other);
    };
  }
  proto[SELF_ALIAS_GUARDED] = true;
}

hardenUniversePrototype(Universe);

let wasm = null;
let wasmModule = null;

export function getWasm() {
  return wasm;
}

export function setWasm(instance) {
  wasm = instance;
}

export function getWasmModule() {
  return wasmModule;
}

export function setWasmModule(mod) {
  wasmModule = mod;
}

// Pre-flight WebAssembly SIMD (simd128) probe module (16 bytes)
export const WASM_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123,
  3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
]);

// Physical constants (§1.1)
export const PL = { lP: 1.616e-35, tP: 5.391e-44, EP_J: 1.956e9, EP_GeV: 1.221e19, mP_kg: 2.176e-8 };
export const ALL = 4294967295; // part_centroid(ALL, axis): full-state centroid
export const SM_SPECIES = ['ν_L', 'e_L', 'e_R', 'u_L', 'd_L', 'u_R', 'd_R'];

// ---------------------------------------------------------------- state (grouped by domain; flat keys preserved for module compatibility)
export const S = {
  // --- WASM handles & lattice geometry ---
  u: null,
  plU: null,
  W: 256,
  H: 256,
  D: 1,
  dim: 2,
  nc: 4,
  ncol: 1,
  grid: '2d-256',
  scenario: 0,
  seed: 0,
  hasSeed: false,

  // --- Simulation loop, render cache & dirty flags ---
  paused: false,
  spf: 4,
  frame: 0,
  fps: 0,
  fpsAcc: 0,
  fpsFrames: 0,
  lastT: performance.now(),
  rafId: null,
  crashed: false,
  memBuf: null,
  imgPtr: 0,
  imgW: 0,
  imgH: 0,
  imageData: null,
  view: 0,
  slice: 24,
  dirty: true,
  overlayDirty: true,
  diagDirty: true,
  spectrumDirty: true,
  diagPending: false,
  spectrumPending: false,

  // --- Interaction, pointer & UI preferences ---
  tool: 'inject',
  units: 'lattice',
  place: null,
  pointer: null,
  pointerId: null,
  rightDown: false,
  shiftDrag: null,
  sortKey: 'N',
  sortDir: -1,
  inspectId: null,
  toast: null,
  toastLevel: 'w-info',

  // --- Analysis, HUD memoization & diagnostics ---
  hist: [],
  solCount: 0,
  sol: [],
  solVersion: 0,
  firstSeen: new Map(),
  lastAnalysedStep: -1,
  lastEmRmsStep: -1,
  lastDiagStep: -1,
  lastSpectrumStep: -1,
  diracBandPop: NaN,
  diracBandPopStep: -1,
  adjHiggsKey: '',
  adjHiggsMass: NaN,
  adjHiggsFlux: NaN,
  lastHudText: '',
  lastWarnKey: '',
  lastInspKey: '',
  popSig: '',
  popHeadSig: '',
  diagSeries: null,
  emRmsHist: [],
  autoSpec: null,
  autoCollect: 0,

  // --- Busy / experiment / Pair-Lab lifecycle ---
  labRunning: false,
  busy: false,
  plBusy: false,
  plStop: false,
  plWalk: 1,
  cancelRequested: false,
  activeExpId: null,
  lastExpResults: new Map(),

  // --- Scenario-specific transient substate ---
  vort: [],
  hvort: [],
  vortCharge: 0,
  vortImprinted: 0,
  bath: false,
  relaxLeft: 0,
  wallX: null,
  wallTrack: null,
  lightTraj: [],
  nordHist: [],
  nordKind: 0,
  stringOn: false,
  flavourOn: false,
  flavourN: 0,
  smCfg: null,
  smYseed: undefined,
  twdCfg: null,
  kapCfg: null,
  skyCentered: false,
  skyB: undefined,
  bandPop: undefined,
  an: null,
  anTimer: null,
};

export let viewCanvas = typeof document !== 'undefined' ? $('view') : null;
export let vctx = viewCanvas && typeof viewCanvas.getContext === 'function' ? viewCanvas.getContext('2d') : null;
export let overlay = typeof document !== 'undefined' ? $('overlay') : null;
export let octx = overlay && typeof overlay.getContext === 'function' ? overlay.getContext('2d') : null;
export let diag = typeof document !== 'undefined' ? $('diag') : null;
export let dctx = diag && typeof diag.getContext === 'function' ? diag.getContext('2d') : null;

/** Re-binds canvas elements and 2D contexts from the active `document` (used by tests and DOM swaps). */
export function refreshCanvasBindings() {
  viewCanvas = typeof document !== 'undefined' ? $('view') : null;
  vctx = viewCanvas && typeof viewCanvas.getContext === 'function' ? viewCanvas.getContext('2d') : null;
  overlay = typeof document !== 'undefined' ? $('overlay') : null;
  octx = overlay && typeof overlay.getContext === 'function' ? overlay.getContext('2d') : null;
  diag = typeof document !== 'undefined' ? $('diag') : null;
  dctx = diag && typeof diag.getContext === 'function' ? diag.getContext('2d') : null;
}

let frameWakeHook = null;

/** Registers the animation-loop wake callback (wired by `render.js` without circular imports). */
export function registerFrameWake(fn) {
  frameWakeHook = typeof fn === 'function' ? fn : null;
}

/** Schedules a render/animation frame on demand when the loop is idle. */
export function requestRenderFrame() {
  if (frameWakeHook) frameWakeHook();
}

export function markDirty() {
  S.dirty = true;
  S.overlayDirty = true;
  S.diagDirty = true;
  S.spectrumDirty = true;
  S.diagPending = false;
  S.spectrumPending = false;
  requestRenderFrame();
}

/** Marks canvas/overlay for immediate 60fps redraw while throttling heavy FFT/DOM diagnostics. */
export function markLiveDirty() {
  S.dirty = true;
  S.overlayDirty = true;
  S.diagPending = true;
  S.spectrumPending = true;
  requestRenderFrame();
}

export function markRenderDirty() {
  S.dirty = true;
  S.overlayDirty = true;
  requestRenderFrame();
}

export function markOverlayDirty() {
  S.overlayDirty = true;
  requestRenderFrame();
}

export function isBusy() {
  return Boolean(S.busy || S.labRunning || S.plBusy);
}

export function resetPlLabBuffers() {
  if (S.plU && typeof S.plU.reset_lab_buffers === 'function') {
    try { S.plU.reset_lab_buffers(); } catch (_) { /* ignore */ }
  }
}

export function plLab() {
  if (!S.plU) S.plU = new Universe(8, 8, 1, 0.5, 0, 1);
  return S.plU;
}

export function freePlLab() {
  if (S.plU) {
    try { S.plU.free(); } catch (_) { /* ignore */ }
    S.plU = null;
  }
}

if (typeof window !== 'undefined' && typeof window.addEventListener === 'function') {
  window.addEventListener('pagehide', freePlLab);
}

export function f32view(ptr, len) {
  if (!wasm || !Number.isInteger(len) || len <= 0) return new Float32Array(0);
  return readF32View(wasm.memory.buffer, ptr, len);
}

export function f64view(ptr, len) {
  if (!wasm || !Number.isInteger(len) || len <= 0) return new Float64Array(0);
  return readF64View(wasm.memory.buffer, ptr, len);
}

export async function yieldFrame() {
  if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
  await nextFrame();
  if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
}

// ---------------------------------------------------------------- boot & fatal banners
export function renderBootError(kind, err) {
  const root = document.createElement('div');
  root.className = 'boot-err';

  const h2 = document.createElement('h2');
  const pEs = document.createElement('p');
  const pEn = document.createElement('p');
  pEn.className = 'boot-err-en';

  if (kind === 'file') {
    h2.textContent = 'No se puede abrir directamente como archivo local (file://) / Cannot run directly from file://';
    pEs.textContent = 'Has abierto index.html directamente desde file://. Los navegadores bloquean los módulos ES, Web Workers y WebAssembly por CORS en file://. Ejecútalo desde un servidor HTTP local (por ejemplo: python -m http.server 8000 en esta carpeta) y abre http://localhost:8000.';
    pEn.textContent = 'You opened index.html directly via file://. Browsers block ES modules, Web Workers, and WebAssembly over file:// due to CORS. Serve this folder over HTTP (e.g. python -m http.server 8000) and open http://localhost:8000.';
  } else if (kind === 'simd') {
    h2.textContent = 'Navegador sin soporte WebAssembly SIMD (simd128) / WebAssembly SIMD not supported';
    pEs.textContent = 'Este simulador requiere WebAssembly SIMD (simd128), disponible en Chrome 91+, Firefox 89+, Safari 16.4+ y Edge 91+. Actualiza el navegador o activa WebAssembly SIMD.';
    pEn.textContent = 'This simulator requires WebAssembly SIMD (simd128), supported in Chrome 91+, Firefox 89+, Safari 16.4+, and Edge 91+. Please update your browser or enable WebAssembly SIMD.';
  } else {
    h2.textContent = 'Error de red o carga de WebAssembly / Failed to load WebAssembly module';
    pEs.textContent = 'No se pudo descargar o inicializar el binario WebAssembly (pkg/qca_spacetime_lab_bg.wasm). Comprueba que el servidor HTTP local sirve la carpeta pkg/ con MIME application/wasm y recarga la página.';
    pEn.textContent = 'Could not fetch or initialize the WebAssembly binary (pkg/qca_spacetime_lab_bg.wasm). Check that your HTTP server serves the pkg/ directory with application/wasm MIME type and reload.';
  }

  root.append(h2, pEs, pEn);
  if (err !== undefined && err !== null) {
    const pre = document.createElement('pre');
    pre.className = 'boot-err-pre';
    pre.textContent = String(err && err.message ? err.message : err);
    root.append(pre);
  }
  document.body.replaceChildren(root);
}

export function showFatalBanner(err) {
  const banner = $('fatal-banner');
  if (!banner) return;
  const wrap = document.createElement('div');
  const title = document.createElement('strong');
  title.textContent = tr('fatal_title');
  const pre = document.createElement('pre');
  pre.textContent = String(err && err.message ? err.message : err);
  wrap.append(title, pre);

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'primary';
  btn.textContent = tr('reload');
  btn.addEventListener('click', () => location.reload());

  banner.replaceChildren(wrap, btn);
  banner.hidden = false;
  const live = $('fatal-live');
  if (live) {
    live.textContent = `${tr('fatal_title')} ${String(err && err.message ? err.message : err)}`;
  }
}

function lockUiAfterCrash() {
  if (typeof document === 'undefined') return;
  if (typeof document.querySelectorAll === 'function') {
    for (const b of document.querySelectorAll('button[data-exp]')) b.disabled = true;
    for (const b of document.querySelectorAll('#lang-seg button')) b.disabled = true;
    for (const b of document.querySelectorAll('#exp-toolbar .filter-btn')) b.disabled = true;
    for (const b of document.querySelectorAll('#pop-table thead button')) b.disabled = true;
  }
  for (const id of ['btn-jump-research', 'exp-search', 'btn-exp-cancel', 'btn-aside-cancel', 'btn-pl-stop']) {
    const el = $(id);
    if (el) el.disabled = true;
  }
  const viewEl = $('view');
  if (viewEl && typeof viewEl.setAttribute === 'function') {
    viewEl.setAttribute('aria-disabled', 'true');
  }
  if (typeof document.querySelector === 'function') {
    const aside = document.querySelector('aside');
    if (aside && typeof aside.querySelectorAll === 'function') {
      for (const el of aside.querySelectorAll('button, select, input')) {
        el.disabled = true;
      }
    }
  }
}

export function haltWithFatalError(err) {
  S.crashed = true;
  S.paused = true;
  const isWasmTrap = typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError;
  if (!isWasmTrap) {
    if (S.u && typeof S.u.free === 'function') {
      try { S.u.free(); } catch (_) { /* ignore */ }
    }
    if (S.plU && typeof S.plU.free === 'function') {
      try { S.plU.free(); } catch (_) { /* ignore */ }
    }
  }
  S.u = null;
  S.plU = null;
  S.memBuf = null;
  S.imageData = null;
  S.imgPtr = 0;
  clearAnalogTimer();
  if (toastTimer !== null) {
    clearTimeout(toastTimer);
    toastTimer = null;
  }
  S.toast = null;
  renderToast();
  cancelActiveWork();
  if (S.rafId !== null && typeof cancelAnimationFrame === 'function') {
    cancelAnimationFrame(S.rafId);
    S.rafId = null;
  }
  lockUiAfterCrash();
  showFatalBanner(err);
}


// ---------------------------------------------------------------- toast & worker client
let hudUpdater = null;
export function registerHudUpdater(fn) {
  hudUpdater = fn;
}

export function renderToast() {
  if (typeof document === 'undefined') return;
  const el = $('toast');
  if (!el || typeof el.replaceChildren !== 'function') return;
  if (!S.toast) {
    el.replaceChildren();
    return;
  }
  const d = document.createElement('div');
  d.className = S.toastLevel === 'w-warn' ? 'w-warn' : 'w-info';
  d.textContent = S.toast;
  el.replaceChildren(d);
}

let toastTimer = null;
export function showToast(t, level = 'w-info') {
  if (S.crashed) return;
  S.toast = translateWasmMessage(t);
  S.toastLevel = level === 'w-warn' ? 'w-warn' : 'w-info';
  clearTimeout(toastTimer);
  renderToast();
  const hasToastEl = typeof document !== 'undefined' && Boolean($('toast'));
  if (!hasToastEl && S.u && hudUpdater) hudUpdater();
  toastTimer = setTimeout(() => {
    toastTimer = null;
    S.toast = null;
    renderToast();
    const stillHasToast = typeof document !== 'undefined' && Boolean($('toast'));
    if (!stillHasToast && S.u && hudUpdater) hudUpdater();
  }, 3500);
  if (toastTimer && typeof toastTimer.unref === 'function') toastTimer.unref();
}

export function takeTranslatedWasmMessage(u = S.u) {
  if (!u || typeof u.take_message !== 'function') return '';
  const msg = u.take_message();
  return msg ? translateWasmMessage(msg) : '';
}

export function consumeWasmMessage(u = S.u, level = 'w-warn') {
  const msg = takeTranslatedWasmMessage(u);
  if (msg) showToast(msg, level);
  return msg;
}

export const workerClient = createWorkerClient({
  getWasm: () => wasm,
  getWasmModule: () => wasmModule,
  getWasmExports: () => wasmPkg,
  getPlLab: plLab,
  resetPlLabBuffers,
  isCancelled: () => S.cancelRequested,
  isBusy,
  getCancelMessage: () => tr('cancelled_msg'),
  onCancel: () => {
    if (!S.crashed) showToast(tr('cancel_requested'), 'w-info');
  },
  onFatal: haltWithFatalError,
});

export const { runInWorker, cancelBackgroundWork } = workerClient;

export function cancelActiveWork() {
  S.cancelRequested = true;
  S.plStop = true;
  workerClient.cancelActiveWork();
}


// ---------------------------------------------------------------- units (§1.1)
export const U = {
  time(steps) {
    if (S.units === 'planck') return `${fmt(steps, 0)} t_P`;
    if (S.units === 'si') return Number.isFinite(steps) ? `${(steps * PL.tP).toExponential(3)} s` : '—';
    return `${fmt(steps, 0)} ${tr('units_steps')}`;
  },
  len(cells) {
    if (S.units === 'planck') return `${fmt(cells, 2)} ℓ_P`;
    if (S.units === 'si') return Number.isFinite(cells) ? `${(cells * PL.lP).toExponential(3)} m` : '—';
    return `${fmt(cells, 2)} ${tr('units_cells')}`;
  },
  energy(rad) {
    if (S.units === 'planck') return `${fmt(rad, 4)} E_P`;
    if (S.units === 'si') return Number.isFinite(rad) ? `${(rad * PL.EP_GeV).toExponential(3)} GeV` : '—';
    return `${fmt(rad, 4)} ${tr('units_rad_step')}`;
  },
  vel(v) {
    return S.units === 'lattice'
      ? `${fmt(v, 4)} ${tr('units_cells_step')} (${fmt(v, 4)} c)`
      : `${fmt(v, 4)} c`;
  },
  norm(N) {
    const rawCap = S.u ? (S.u.capacity() > 0 ? S.u.capacity() : 20 * S.u.e_max()) : 20;
    const cap = Number.isFinite(rawCap) && rawCap > 0 ? rawCap : 20;
    if (S.units === 'planck') return `${fmt(N / cap, 4)} E_P*`;
    if (S.units === 'si') return Number.isFinite(N) ? `${(N / cap * PL.EP_GeV).toExponential(3)} GeV*` : '—';
    return `${fmt(N, 1)}`;
  },
  mass(m) {
    if (S.units === 'planck') return `${fmt(m, 3)} m_P`;
    if (S.units === 'si') return Number.isFinite(m) ? `${(m * PL.mP_kg).toExponential(3)} kg` : '—';
    return `${fmt(m, 3)}`;
  },
};

export function unitsHint() {
  const el = $('units-hint');
  if (!el) return;
  const key = S.units === 'planck'
    ? 'units_hint_planck'
    : S.units === 'si'
      ? 'units_hint_si'
      : 'units_hint_lattice';
  el.textContent = tr(key);
}

// ---------------------------------------------------------------- aspect ratio helper (strict CSP)
const AR_CLASSES = ['ar-1-1', 'ar-7-4', 'ar-1-2', 'ar-2-1', 'ar-4-1', 'ar-8-1', 'ar-16-1', 'ar-strip'];

export function setCanvasAspect(W, H) {
  const wrap = $('canvas-wrap');
  if (!wrap) return;
  wrap.classList.remove(...AR_CLASSES);
  const ratio = H > 0 ? W / H : 1;
  let cls = 'ar-1-1';
  if (Math.abs(ratio - 1) < 0.02) cls = 'ar-1-1';
  else if (Math.abs(ratio - 1.75) < 0.05) cls = 'ar-7-4';
  else if (Math.abs(ratio - 0.5) < 0.05) cls = 'ar-1-2';
  else if (Math.abs(ratio - 2) < 0.05) cls = 'ar-2-1';
  else if (Math.abs(ratio - 4) < 0.1) cls = 'ar-4-1';
  else if (Math.abs(ratio - 8) < 0.2) cls = 'ar-8-1';
  else if (Math.abs(ratio - 16) < 0.5) cls = 'ar-16-1';
  else if (ratio > 16) cls = 'ar-strip';
  wrap.classList.add(cls);
}


export function clearAnalogTimer() {
  if (S.anTimer !== null) {
    clearTimeout(S.anTimer);
    S.anTimer = null;
    if (S.an && S.an.probeState === 'pending') {
      S.an.probeState = 'failed';
      S.lastHudText = '';
      if (typeof document !== 'undefined') {
        const el = $('an-out');
        if (el && (el.textContent.startsWith('calculando la tasa') || el.textContent.startsWith('computing background'))) {
          el.textContent = '';
        }
      }
    }
  }
}

/** Invalidates cached WASM RGBA memory views (call after recreating or freeing `S.u`). */
export function resetRenderViewCache() {
  S.memBuf = null;
  S.imageData = null;
  S.imgPtr = 0;
  S.imgW = 0;
  S.imgH = 0;
}

/**
 * Resets transient per-scenario overlay/tracking state in one canonical place so
 * universe recreation, fallback recovery, and scenario switches never leak stale fields.
 */
export function resetScenarioSubstate({ keepAnalog = false, clearConfigs = false } = {}) {
  if (!keepAnalog) {
    clearAnalogTimer();
    S.an = null;
  }
  S.vort = [];
  S.hvort = [];
  S.vortCharge = 0;
  S.vortImprinted = 0;
  S.wallX = null;
  S.wallTrack = null;
  S.lightTraj = [];
  S.nordHist = [];
  S.nordKind = 0;
  S.stringOn = false;
  S.flavourOn = false;
  S.flavourN = 0;
  S.autoSpec = null;
  S.autoCollect = 0;
  S.diagSeries = null;
  resetUiCaches();
  if (clearConfigs) {
    S.smCfg = null;
    S.smYseed = undefined;
    S.twdCfg = null;
    S.kapCfg = null;
    S.skyCentered = false;
    S.relaxLeft = 0;
    S.bath = false;
  }
}

/**
 * Invalidates all memoized HUD/analysis/physics UI caches in one canonical place so manual steps,
 * scenario transitions, and experiment teardown never leak stale readouts across modules (LOW-07).
 */
export function resetUiCaches() {
  S.popSig = '';
  S.popHeadSig = '';
  S.lastHudText = '';
  S.lastWarnKey = '';
  S.lastInspKey = '';
  S.diracBandPop = NaN;
  S.diracBandPopStep = -1;
  S.adjHiggsKey = '';
  S.adjHiggsMass = NaN;
  S.adjHiggsFlux = NaN;
  S.bandPop = undefined;
  S.skyB = undefined;
}

export function clearSolitons() {
  if (S.sol.length !== 0 || S.solCount !== 0) {
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
  }
}

export function resetHistory() {
  S.hist = [];
  S.diagSeries = null;
  S.firstSeen.clear();
  S.inspectId = null;
  const insp = $('insp-body');
  if (insp) {
    const sp = document.createElement('span');
    sp.className = 'hint';
    sp.textContent = tr('insp_hint');
    insp.replaceChildren(sp);
  }
  S.sol = [];
  S.solCount = 0;
  S.solVersion++;
  S.lastAnalysedStep = -1;
  S.lastEmRmsStep = -1;
  S.lastDiagStep = -1;
  S.lastSpectrumStep = -1;
  S.emRmsHist = [];
  resetUiCaches();
  markDirty();
}


export function ensureViews() {
  const ptr = S.u.get_image_ptr();
  const w = S.W;
  const h = S.H;
  if (!(Number.isInteger(w) && w > 0 && Number.isInteger(h) && h > 0)) {
    throw new RangeError(`Invalid canvas dimensions: ${w}x${h}`);
  }
  const needBytes = w * h * 4;
  if (typeof S.u.get_image_len === 'function') {
    const actualBytes = S.u.get_image_len();
    if (!Number.isInteger(actualBytes) || actualBytes < needBytes) {
      throw new RangeError(`WASM image buffer unallocated or truncated: expected ${needBytes} bytes, got ${actualBytes}`);
    }
  }
  if (S.memBuf !== wasm.memory.buffer || S.imgPtr !== ptr || S.imgW !== w || S.imgH !== h) {
    const buf = wasm.memory.buffer;
    const rgba = readU8ClampedView(buf, ptr, needBytes);
    const img = new ImageData(rgba, w, h);
    S.memBuf = buf;
    S.imgPtr = ptr;
    S.imgW = w;
    S.imgH = h;
    S.imageData = img;
  }
}

export function updateSeedPlaceholder() {
  const el = $('seed');
  if (!el) return;
  el.placeholder = S.hasSeed ? tr('seed_last', S.seed) : tr('seed_random');
}


// ---------------------------------------------------------------- pointer events
export function cellOf(e) {
  const r = viewCanvas.getBoundingClientRect();
  if (!(r.width > 0 && r.height > 0)) return { x: 0, y: 0, fx: 0, fy: 0 };
  const fx = Math.min(S.W - 1e-6, Math.max(0, (e.clientX - r.left) / r.width * S.W));
  const fy = Math.min(S.H - 1e-6, Math.max(0, (e.clientY - r.top) / r.height * S.H));
  const x = Math.min(S.W - 1, Math.max(0, Math.floor(fx)));
  const y = Math.min(S.H - 1, Math.max(0, Math.floor(fy)));
  return { x, y, fx, fy };
}

export function depthAt(x, y) {
  return S.dim === 3 ? (S.view === 1 ? S.slice : S.u.mip_depth(x, y)) : 0;
}

export function resetPointerState() {
  S.pointer = null;
  S.pointerId = null;
  S.rightDown = false;
  S.shiftDrag = null;
  markDirty();
}

export function paintBarrier(c) {
  const t = 3;
  const x = c.x - 1;
  const y = c.y - 1;
  const mip = S.dim === 3 && S.view !== 1;
  const z = S.dim === 3 ? (mip ? 0 : S.slice) : 0;
  const d = S.dim === 3 ? (mip ? S.D : 1) : 1;
  if ($('bar-type').value === 'mass') {
    if (S.scenario === 2) S.u.paint_dirac_mass(x, y, t, t, -readFinite('s-wm', 0.3, 0.05, 0.8));
    return;
  }
  if ($('bar-type').value === 'wall') S.u.add_wall(x, y, z, t, t, d);
  else S.u.add_barrier(x, y, z, t, t, d, readFinite('s-v', 0.5, -1, 1));
}

export function applyPointer() {
  if (!S.pointer || S.tool !== 'inject' || S.scenario !== 0) return false;
  const { x, y } = S.pointer;
  if (S.u.gauge_group() > 1) {
    S.u.inject_colour_wavepacket(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200), 0, 0, 0, readInt('inj-colour', 0, 0, 2));
  } else {
    S.u.inject_energy_blob(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200));
  }
  return true;
}

// ---------------------------------------------------------------- analysis, HUD & diagnostics
export function readHiggsVortices(u = S.u, cap = 4096) {
  if (!u) return [];
  let n = Math.min(u.higgs_vortex_count(), cap);
  if (typeof u.higgs_vortices_len === 'function') {
    n = Math.min(n, Math.floor(u.higgs_vortices_len() / 3));
  }
  if (!(n > 0)) return [];
  return unpackVortices(f32view(u.higgs_vortices_ptr(), 3 * n), n);
}

export function drawVortexRings(ctx, list, sx, sy, dpr, radius = 5) {
  if (!ctx || !list || !list.length) return;
  ctx.lineWidth = 2 * dpr;
  for (const [x, y, q] of list) {
    ctx.strokeStyle = q > 0 ? '#ffffff' : '#000000';
    ctx.beginPath();
    ctx.arc(x * sx, y * sy, radius * dpr, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

export function refreshVortices() {
  let count = Math.min(S.u.analyze_vortices(), 4096);
  if (typeof S.u.vortex_data_len === 'function') {
    count = Math.min(count, Math.floor(S.u.vortex_data_len() / 3));
  }
  S.vort = count > 0 ? unpackVortices(f32view(S.u.vortex_data_ptr(), 3 * count), count) : [];
  S.vortCharge = S.u.total_topological_charge();
  S.vortImprinted = S.u.imprinted_vortex_count();
}


export function resizeDiag() {
  if (!diag) return;
  const r = diag.getBoundingClientRect();
  if (!(r.width > 0 && r.height > 0)) return;
  const dpr = safeDpr();
  const w = Math.max(300, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (diag.width !== w || diag.height !== h) {
    diag.width = w;
    diag.height = h;
  }
}

export function resizeOverlay() {
  if (!overlay) return;
  const r = overlay.getBoundingClientRect();
  if (!(r.width > 0 && r.height > 0)) return;
  const dpr = safeDpr();
  const w = Math.max(1, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (overlay.width !== w || overlay.height !== h) {
    overlay.width = w;
    overlay.height = h;
  }
}

