import init, { QuantumSpacetimeUniverse as Universe } from '../pkg/qca_spacetime_lab.js';
import {
  $,
  setSafeRichText,
  readFinite,
  readInt,
  CancelledError,
  setSegActive,
  linFit,
  quad3,
  minImage,
  nextFrame,
  fmt,
  e3,
  gaussRand,
} from './utils.js';
import {
  I18N_EN,
  HEADER_SUB_TEXT,
  EXP_EN,
  getLang,
  setLangState,
  tr,
} from './i18n.js';
import {
  drawAxes,
  drawPlot,
  drawHistogram,
  drawAutoSpec,
  unruhPlot,
} from './plots.js';
import { createWorkerClient } from './worker-client.js';
import { registerExperiments } from './experiments.js';

let wasm = null;

// Pre-flight WebAssembly SIMD (simd128) probe module (16 bytes)
const WASM_SIMD_PROBE = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123,
  3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
]);

// Physical constants (§1.1)
const PL = { lP: 1.616e-35, tP: 5.391e-44, EP_J: 1.956e9, EP_GeV: 1.221e19, mP_kg: 2.176e-8 };
const ALL = 4294967295; // part_centroid(ALL, axis): full-state centroid
const SM_SPECIES = ['ν_L', 'e_L', 'e_R', 'u_L', 'd_L', 'u_R', 'd_R'];

// ---------------------------------------------------------------- state
const S = {
  u: null,
  plU: null,
  W: 256,
  H: 256,
  D: 1,
  dim: 2,
  nc: 4,
  ncol: 1,
  grid: '2d-256',
  paused: false,
  spf: 4,
  frame: 0,
  fps: 0,
  fpsAcc: 0,
  fpsFrames: 0,
  lastT: performance.now(),
  memBuf: null,
  imgPtr: 0,
  imageData: null,
  view: 0,
  slice: 24,
  tool: 'inject',
  units: 'lattice',
  pointer: null,
  rightDown: false,
  shiftDrag: null,
  hist: [],
  solCount: 0,
  sol: [],
  solVersion: 0,
  firstSeen: new Map(),
  inspectId: null,
  labRunning: false,
  busy: false,
  plBusy: false,
  plStop: false,
  plWalk: 1,
  cancelRequested: false,
  activeExpId: null,
  seed: 0,
  hasSeed: false,
  sortKey: 'N',
  sortDir: -1,
  scenario: 0,
  vort: [],
  hvort: [],
  vortCharge: 0,
  vortImprinted: 0,
  rafId: null,
  crashed: false,
  dirty: true,
  diagDirty: true,
  anTimer: null,
  lastAnalysedStep: -1,
  lastEmRmsStep: -1,
  lastDiagStep: -1,
  lastHudText: '',
  lastWarnKey: '',
  popSig: '',
  popHeadSig: '',
  toast: null,
  toastLevel: 'w-info',
  place: null,
  bath: false,
  relaxLeft: 0,
  wallX: null,
  wallTrack: null,
  autoSpec: null,
  autoCollect: 0,
  lightTraj: [],
  nordHist: [],
  stringOn: false,
  flavourOn: false,
  smCfg: null,
  smYseed: undefined,
  diagSeries: null,
  emRmsHist: [],
  an: null,
  bandPop: undefined,
  skyB: undefined,
  lastExpResults: new Map(),
};

const viewCanvas = $('view');
const vctx = viewCanvas ? viewCanvas.getContext('2d') : null;
const overlay = $('overlay');
const octx = overlay ? overlay.getContext('2d') : null;
const diag = $('diag');
const dctx = diag ? diag.getContext('2d') : null;

function markDirty() {
  S.dirty = true;
  S.diagDirty = true;
}

function isBusy() {
  return Boolean(S.busy || S.labRunning || S.plBusy);
}

function resetPlLabBuffers() {
  if (S.plU && typeof S.plU.reset_lab_buffers === 'function') {
    try { S.plU.reset_lab_buffers(); } catch (_) { /* ignore */ }
  }
}

function plLab() {
  if (!S.plU) S.plU = new Universe(8, 8, 1, 0.5, 0, 1);
  return S.plU;
}

function f32view(ptr, len) {
  return new Float32Array(wasm.memory.buffer, ptr, len);
}

function f64view(ptr, len) {
  return new Float64Array(wasm.memory.buffer, ptr, len);
}

async function yieldFrame() {
  if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
  await nextFrame();
  if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
}

// ---------------------------------------------------------------- boot & fatal banners
function renderBootError(kind, err) {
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

function showFatalBanner(err) {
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
}

// ---------------------------------------------------------------- toast & worker client
let toastTimer = null;
function showToast(t, level = 'w-info') {
  S.toast = t;
  S.toastLevel = level === 'w-warn' ? 'w-warn' : 'w-info';
  clearTimeout(toastTimer);
  if (S.u) updateHUD();
  markDirty();
  toastTimer = setTimeout(() => {
    S.toast = null;
    if (S.u) updateHUD();
    markDirty();
  }, 3500);
}

const workerClient = createWorkerClient({
  getWasm: () => wasm,
  getPlLab: plLab,
  resetPlLabBuffers,
  isCancelled: () => S.cancelRequested,
  getCancelMessage: () => tr('cancelled_msg'),
  onCancel: () => {
    showToast(tr('cancel_requested'), 'w-info');
  },
});

const { runInWorker } = workerClient;

function cancelActiveWork() {
  S.cancelRequested = true;
  S.plStop = true;
  workerClient.cancelActiveWork();
}

// ---------------------------------------------------------------- busy state management
const SAFE_WHEN_BUSY_IDS = new Set([
  'btn-exp-cancel',
  'btn-pl-stop',
  'btn-pause',
  'color-mode',
  'units',
  's-gamma',
  's-slice',
]);

function setBusy(on, source = null) {
  S.busy = on;
  if (!on) S.cancelRequested = false;

  document.querySelectorAll('button[data-exp]').forEach((b) => {
    b.disabled = on;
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
        el.disabled = false;
      }
    }
  }

  const expCancel = $('btn-exp-cancel');
  if (expCancel) {
    expCancel.hidden = !(on && source && source !== 'pl');
  }
  const plStop = $('btn-pl-stop');
  if (plStop) {
    plStop.hidden = !(on && source === 'pl');
  }

  if (!on && S.u) {
    const sc = S.scenario;
    $('s-m').disabled = sc >= 3;
    $('s-g').disabled = sc >= 2;
    $('s-emax').disabled = sc >= 2;
    $('s-alpha').disabled = sc >= 2;
    $('s-cap').disabled = S.u.gauge_group() > 1 && sc === 0;
    if (sc === 0) higgsUI(S.u.higgs_mode());
  }
  markDirty();
}

// ---------------------------------------------------------------- units (§1.1)
const U = {
  time(steps) {
    if (S.units === 'planck') return `${fmt(steps, 0)} t_P`;
    if (S.units === 'si') return `${(steps * PL.tP).toExponential(3)} s`;
    return `${fmt(steps, 0)} ${tr('units_steps')}`;
  },
  len(cells) {
    if (S.units === 'planck') return `${fmt(cells, 2)} ℓ_P`;
    if (S.units === 'si') return `${(cells * PL.lP).toExponential(3)} m`;
    return `${fmt(cells, 2)} ${tr('units_cells')}`;
  },
  energy(rad) {
    if (S.units === 'planck') return `${fmt(rad, 4)} E_P`;
    if (S.units === 'si') return `${(rad * PL.EP_GeV).toExponential(3)} GeV`;
    return `${fmt(rad, 4)} ${tr('units_rad_step')}`;
  },
  vel(v) {
    return S.units === 'lattice'
      ? `${fmt(v, 4)} ${tr('units_cells_step')} (${fmt(v, 4)} c)`
      : `${fmt(v, 4)} c`;
  },
  norm(N) {
    const cap = S.u ? (S.u.capacity() > 0 ? S.u.capacity() : 20 * S.u.e_max()) : 20;
    if (S.units === 'planck') return `${fmt(N / cap, 4)} E_P*`;
    if (S.units === 'si') return `${(N / cap * PL.EP_GeV).toExponential(3)} GeV*`;
    return `${fmt(N, 1)}`;
  },
  mass(m) {
    if (S.units === 'planck') return `${fmt(m, 3)} m_P`;
    if (S.units === 'si') return `${(m * PL.mP_kg).toExponential(3)} kg`;
    return `${fmt(m, 3)}`;
  },
};

function unitsHint() {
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

function setCanvasAspect(W, H) {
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

// ---------------------------------------------------------------- universe creation
const DEF = {
  2: { m: 0.5, g: 0.1, emax: 1, alpha: 0.5, cap: 20, spf: 4, soup: 0.5 },
  3: { m: 0.5, g: 0.1, emax: 1, alpha: 0.5, cap: 30, spf: 1, soup: 0.5 },
};

const SCEN_DEF = {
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

function sliderSet(id, v) {
  const el = $(id);
  if (!el) return;
  el.value = String(v);
  el.dispatchEvent(new Event('input'));
}

function clearAnalogTimer() {
  if (S.anTimer !== null) {
    clearTimeout(S.anTimer);
    S.anTimer = null;
  }
}

function resetHistory() {
  S.hist = [];
  S.firstSeen.clear();
  S.inspectId = null;
  S.sol = [];
  S.solCount = 0;
  S.solVersion++;
  S.popSig = '';
  S.lastAnalysedStep = -1;
  S.lastEmRmsStep = -1;
  S.lastDiagStep = -1;
  S.emRmsHist = [];
  markDirty();
}

function createUniverse(grid, opts = {}) {
  clearAnalogTimer();
  S.place = null;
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
    S.u.free();
    S.u = null;
  }
  const d = DEF[reqDim];
  S.u = new Universe(reqW, reqH, reqD, d.m, d.g, d.emax);
  // Read back actual (possibly clamped) dimensions from WASM (M-4)
  const W = S.u.width();
  const H = S.u.height();
  const D = S.u.depth();
  const dim = S.u.dim();
  const nc = S.u.channels();
  Object.assign(S, { W, H, D, dim, nc, grid });
  S.memBuf = null;
  S.diagSeries = null;
  viewCanvas.width = W;
  viewCanvas.height = H;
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
  S.scenario = 0;
  emDefaults();
  $('gauge-group').value = '1';
  $('dirac-colour').value = '1';
  S.bath = false;
  applyGroupUI();
  $('higgs-mode').value = '0';
  higgsUI(0);
  S.relaxLeft = 0;
  $('scenario').value = '0';
  resetHistory();
  resizeOverlay();
  scenarioPanels(0);
  markDirty();
}

/** Creates a universe and enters a scenario with default parameters, without seeding. */
function scenarioUniverse(grid, sc) {
  createUniverse(grid);
  S.u.set_scenario(sc);
  S.scenario = sc;
  S.nc = S.u.channels();
  $('scenario').value = String(sc);
  const d = SCEN_DEF[sc];
  sliderSet('s-m', d.m);
  sliderSet('s-g', d.g);
  sliderSet('s-alpha', d.alpha);
  sliderSet('s-cap', d.cap === null ? DEF[S.dim].cap : d.cap);
  $('color-mode').value = String(d.color);
  S.u.set_render_mode(d.color);
  emDefaults();
  scenarioPanels(sc);
  markDirty();
  return S.u;
}

function ensureViews() {
  const ptr = S.u.get_image_ptr();
  if (S.memBuf !== wasm.memory.buffer || S.imgPtr !== ptr) {
    S.memBuf = wasm.memory.buffer;
    S.imgPtr = ptr;
    S.imageData = new ImageData(new Uint8ClampedArray(S.memBuf, ptr, S.W * S.H * 4), S.W, S.H);
  }
}

function updateSeedPlaceholder() {
  const el = $('seed');
  if (!el) return;
  el.placeholder = S.hasSeed ? tr('seed_last', S.seed) : tr('seed_random');
}

function seedSoup() {
  if (!S.u) return;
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

// ---------------------------------------------------------------- sliders
const SLIDER_SPECS = [
  ['s-g', (v) => S.u && S.u.set_g(v), 3, true],
  ['s-emax', (v) => { if (!S.u) return; S.u.set_e_max(v); applyCap(); }, 3, true],
  ['s-m', (v) => S.u && S.u.set_mass(v), 3, true],
  ['s-alpha', (v) => S.u && S.u.set_neighbor_coupling(v), 2, true],
  ['s-cap', () => applyCap(), 0, true],
  ['s-spf', (v) => { S.spf = v; }, 0, true],
  ['s-br', () => {}, 0, false],
  ['s-ba', () => {}, 0, false],
  ['s-v', () => {}, 2, false],
  ['s-gamma', (v) => S.u && S.u.set_brightness_gamma(v), 2, false],
  ['s-phi', () => {}, 2, false],
  ['s-qe', () => {}, 4, false],
  ['s-q', () => applyEM(), 4, true],
  ['s-cgam', () => applyEM(), 2, true],
  ['s-subs', () => applyEM(), 0, true],
  ['s-ctheta', () => {}, 2, false],
  ['s-hv', () => {}, 2, false],
  ['s-hl', () => {}, 5, false],
  ['s-hq', () => {}, 3, false],
  ['s-hg', () => {}, 2, false],
  ['s-hgp', () => {}, 2, false],
  ['s-wm', () => {}, 2, false],
  ['s-yy', () => {}, 2, false],
  ['s-yv', () => {}, 2, false],
  ['s-ymh', () => {}, 2, false],
  ['s-kv', () => {}, 2, false],
  ['s-cg', (v) => S.u && S.u.set_gravity_speed(v, 0.02), 2, true],
  ['s-vd', () => {}, 0, false],
  ['s-dsig', () => {}, 0, false],
  ['s-sm0', () => {}, 2, false],
  ['s-sxi', () => {}, 1, false],
  ['s-kz', (v) => S.u && S.scenario === 3 && S.u.set_weyl_kz(v), 3, true],
  ['s-nord', () => applyNordstrom(), 3, true],
  ['s-lgm', () => {}, 1, false],
  ['s-lq', () => {}, 2, false],
  ['s-smg', () => {}, 2, false],
  ['s-smgp', () => {}, 2, false],
  ['s-smgs', () => {}, 2, false],
  ['s-sye', () => smYukawa(), 2, true],
  ['s-syd', () => smYukawa(), 2, true],
  ['s-syu', () => smYukawa(), 2, true],
  ['s-plth', () => {}, 2, false],
  ['s-plm', () => {}, 2, false],
  ['s-plqe', () => {}, 3, false],
  ['s-plmf', () => {}, 3, false],
  ['s-plmb', () => {}, 2, false],
  ['s-pls2', () => {}, 4, false],
  ['s-hd0', () => {}, 2, false],
  ['s-twm', () => {}, 2, false],
  ['s-twdt', () => {}, 2, false],
  ['s-twq', () => {}, 2, false],
];

function initSliderDisplays() {
  for (const [id, , digits] of SLIDER_SPECS) {
    const el = $(id);
    const out = $('o' + id.slice(1));
    if (!el || !out) continue;
    const v = parseFloat(el.value);
    out.textContent = digits === 0 ? v.toFixed(0) : v.toFixed(digits);
  }
  const gravOut = $('o-gamma-g');
  if (gravOut) gravOut.textContent = gravGamma().toExponential(1);
}

function bindSlider(id, fn, digits = 3, mutates = true) {
  const el = $(id);
  const out = $('o' + id.slice(1));
  if (!el || !out) return;
  const upd = (e) => {
    if (e && e.isTrusted && (S.crashed || (mutates && isBusy()))) return;
    const v = parseFloat(el.value);
    out.textContent = digits === 0 ? v.toFixed(0) : v.toFixed(digits);
    fn(v);
    markDirty();
  };
  el.addEventListener('input', upd);
  upd(null);
}

function autoGamma() {
  sliderSet('s-gamma', S.dim === 3 && S.view === 0 ? 2 : 0.5);
}

function applyCap() {
  if (!S.u) return;
  let r = readFinite('s-cap', 20, 0, 60);
  if (r > 0 && r < 10) r = 10;
  S.u.set_capacity(r === 0 ? 0 : r * readFinite('s-emax', 1, 0.1, 4));
  markDirty();
}

function applyAllSliders() {
  if (!S.u) return;
  S.u.set_g(readFinite('s-g', 0.1, -0.2, 0.5));
  S.u.set_e_max(readFinite('s-emax', 1, 0.1, 4));
  S.u.set_mass(readFinite('s-m', 0.5, 0, 1.5));
  S.u.set_neighbor_coupling(readFinite('s-alpha', 0.5, 0, 1));
  applyCap();
  S.spf = readInt('s-spf', 4, 1, 64);
}

// ---------------------------------------------------------------- electromagnetism (§2.9)
function emKappa() {
  const c = readFinite('s-cgam', 0.5, 0.01, 4);
  return c * c;
}

function applyEM() {
  if (!S.u) return;
  const s = readInt('s-subs', 1, 1, 4);
  S.u.set_field_substeps(s);
  $('s-cgam').max = (s / Math.sqrt(S.dim)).toFixed(3);
  const mode = readInt('em-mode', 0, 0, 2);
  S.u.set_em(mode, readFinite('s-q', 0.004, 0, 2), emKappa());
  S.emRmsHist = [];
  S.lastEmRmsStep = -1;
  markDirty();
}

function emDefaults() {
  const dirac = S.scenario === 2 || S.scenario === 3;
  $('s-q').max = dirac ? '2' : '0.01';
  $('s-q').step = dirac ? '0.05' : '0.0005';
  $('em-mode').value = '0';
  sliderSet('s-subs', dirac ? 2 : 1);
  sliderSet('s-q', dirac ? 1 : 0.004);
  sliderSet('s-cgam', dirac ? 1 : 0.5);
  $('em-hint').textContent = dirac
    ? 'Escenario Dirac con U(1): κ = 1 y s = 2, así que c_γ = c, el mismo cono de luz que la materia (§2.10). Es la electrodinámica clásica de una onda de espín ½: no hay pares (la norma se conserva) ni QED.'
    : 'Electromagnetismo clásico real: invariancia gauge y ley de Gauss exactas en la red, fotones y efecto Aharonov–Bohm sobre la onda de materia. No es QED: no hay creación de pares ni correcciones cuánticas. En el escenario materia el fotón viaja a c_γ = √κ = 0,5·c, no a c (§1.1).';
}

function colourOptions(n) {
  const sel = $('inj-colour');
  if (!sel) return;
  const names = n === 2 ? ['↑ (arriba)', '↓ (abajo)'] : n === 3 ? ['rojo', 'verde', 'azul'] : ['—'];
  const opts = names.map((t, i) => {
    const o = document.createElement('option');
    o.value = String(i);
    o.textContent = t;
    return o;
  });
  sel.replaceChildren(...opts);
}

function applyGroupUI() {
  if (!S.u) return;
  const n = S.u.gauge_group();
  S.ncol = n;
  $('sun-tools').hidden = n === 1 || S.scenario !== 0;
  colourOptions(n);
  $('s-cap').disabled = n > 1 && S.scenario === 0;
  if (n > 1) sliderSet('s-spf', 1);
  if (n > 1 && S.scenario === 0) {
    sliderSet('s-subs', 2);
    $('s-q').max = '0.05';
    sliderSet('s-q', 0.007);
  }
  if (n > 1 && S.scenario === 2) {
    sliderSet('s-subs', 2);
    sliderSet('s-cgam', 1);
    sliderSet('s-q', 0.5);
  }
}

// ---------------------------------------------------------------- Higgs (§2.12)
function higgsUI(mode) {
  $('row-hq').hidden = mode !== 1;
  $('row-hg').hidden = mode < 2;
  $('row-hgp').hidden = mode !== 2;
  $('btn-hflux').disabled = mode !== 1 && mode !== 2;
  $('btn-mpair').disabled = mode !== 1 || S.dim !== 3;
  $('btn-hedgehog').disabled = mode !== 3;
  $('ew-boson-tools').hidden = mode !== 2;
}

function applyHiggs(mode) {
  if (!S.u) return;
  const v = readFinite('s-hv', 1, 0, 2);
  const lam = readFinite('s-hl', 0.00125, 0, 0.06);
  S.diagSeries = null;
  if (mode === 0) {
    S.u.set_higgs(0, v, lam);
    S.u.set_em(0, S.u.em_q(), 0.25);
    seedSoup();
    $('color-mode').value = '0';
    S.u.set_render_mode(0);
    higgsUI(0);
    markDirty();
    return;
  }
  if (mode === 3 && S.dim !== 3) {
    showToast("El monopolo de 't Hooft–Polyakov es 3D: elige una malla 3D.", 'w-warn');
    $('higgs-mode').value = '0';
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
  S.u.add_higgs_noise(0.01, (Math.random() * 2 ** 31) >>> 0);
  $('color-mode').value = '6';
  S.u.set_render_mode(6);
  higgsUI(mode);
  resetHistory();
}

function higgsDefaults(mode) {
  if (mode === 1) { sliderSet('s-hv', 1); sliderSet('s-hl', 0.00125); sliderSet('s-hq', 0.1); }
  if (mode === 2) { sliderSet('s-hv', 1); sliderSet('s-hl', 0.0056); sliderSet('s-hg', 0.3); sliderSet('s-hgp', 0.18); }
  if (mode === 3) { sliderSet('s-hv', 1); sliderSet('s-hl', 0.05); sliderSet('s-hg', 0.5); }
}

// ---------------------------------------------------------------- domain walls & Yukawa (§2.13)
function applyYukawa() {
  if (!S.u) return;
  const mode = readInt('mass-mode', 0, 0, 2);
  S.u.set_yukawa(mode, readFinite('s-yy', 0.3, 0.05, 0.8), readFinite('s-yv', 1, 0.2, 2), readFinite('s-ymh', 0.3, 0.05, 1));
  markDirty();
}

// ---------------------------------------------------------------- gravity (§2.6)
function gravGamma() {
  return readFinite('s-gamma-g', 1e-6, 0, 5e-6);
}

function applyGravity() {
  if (!S.u) return;
  const mode = readInt('grav-mode', 0, 0, 2);
  S.u.set_gravity(mode, gravGamma());
  if (mode !== 1 && $('chk-exp').checked) $('chk-exp').checked = false;
  markDirty();
}

function gravityDefaults() {
  $('s-cg').max = (1 / Math.sqrt(S.dim)).toFixed(3);
  $('grav-mode').value = '0';
  $('chk-exp').checked = false;
  $('s-gamma-g').value = '1e-6';
  $('o-gamma-g').textContent = '1.0e-6';
  sliderSet('s-cg', 0.5);
}

function setGravUI(mode, gamma) {
  $('grav-mode').value = String(mode);
  $('s-gamma-g').value = String(gamma);
  $('o-gamma-g').textContent = Number(gamma).toExponential(1);
}

// ---------------------------------------------------------------- Phase 7: Dirac 3D, Weyl, light, Kaplan, Nordström
const SPIN_DIR = { z: [0, 0, 1], '-z': [0, 0, -1], x: [1, 0, 0] };

function applyPacketSpin(kx, ky, kz) {
  const v = $('pk-spin').value;
  if (v === 'hel' && Math.hypot(kx, ky, kz) > 1e-9) S.u.set_packet_spin(kx, ky, kz);
  else {
    const d = SPIN_DIR[v] || [0, 0, 1];
    S.u.set_packet_spin(d[0], d[1], d[2]);
  }
}

function spinorInject(x, y, z, kx = 0, ky = 0, kz = 0) {
  applyPacketSpin(kx, ky, kz);
  const sig = Math.min(readFinite('s-dsig', 12, 3, 60), 12);
  const band = S.scenario === 3 ? 1 : (readInt('dirac-band', 1, -1, 1) < 0 ? -1 : 1);
  S.u.inject_dirac_packet_3d(x, y, z, sig, kx, ky, kz, band, readInt('inj-colour', 0, 0, 2));
}

/** Single source of truth for panel visibility per scenario (§4.5, M-4). */
function scenarioPanels(sc) {
  const d3 = S.dim === 3;
  $('p-vortex').hidden = sc !== 1;
  $('p-dirac').hidden = !(sc === 2 || sc === 3);
  $('p-dirac3d').hidden = !(sc === 2 && d3);
  $('p-weyl').hidden = sc !== 3;
  $('row-kz').hidden = !(sc === 3 && !d3);
  $('p-nord').hidden = !(sc === 2 && !d3);
  $('p-light').hidden = sc !== 4;
  $('p-kaplan').hidden = sc !== 5;
  $('p-sm').hidden = sc !== 6;
  $('p-flavour').hidden = !(sc === 2 && !d3);
  $('p-twd').hidden = sc !== 7;
  $('p-sky').hidden = sc !== 8;
  $('p-flq').hidden = sc !== 9;
  $('p-analog').hidden = sc !== 10;
  $('p-em').hidden = !(sc === 0 || sc === 2 || sc === 3);
  $('p-grav').hidden = sc !== 0 && sc !== 1;
  $('p-higgs').hidden = sc !== 0;
  $('p-walls').hidden = !(sc === 2 && !d3);
  $('dirac-colour-tools').hidden = sc !== 2;
  $('row-group').hidden = sc !== 0;
  $('s-m').disabled = sc >= 3;
  $('s-g').disabled = sc >= 2;
  $('s-emax').disabled = sc >= 2;
  $('s-alpha').disabled = sc >= 2;
  S.flavourOn = false;
  S.autoSpec = null;
  S.autoCollect = 0;
  S.lightTraj = [];
  S.nordHist = [];
  S.stringOn = false;
  S.bandPop = undefined;
  S.skyB = undefined;
  weylWarning();
}

function weylWarning() {
  const el = $('weyl-warn');
  if (!el) return;
  const fixed = readInt('weyl-var', 0, 0, 2) === 0;
  const msg = (fixed ? '<b>Orden fijo:</b> es anisótropo y supera c fuera de los ejes (velocidad de grupo hasta 1,22; exacta en los ejes). ' : '')
    + 'La quiralidad neta es 0 en cada cuasi-energía: el compañero de cada nodo está en la misma cuasi-energía (Nielsen–Ninomiya, también en las redes de Floquet). La caminata no tiene un fermión de Weyl sin compañero; el de Higashikawa et al. vive en media zona, que no es local. La anomalía es cuántica.';
  setSafeRichText(el, msg);
}

function applyKaplan() {
  if (!S.u) return;
  S.u.set_scenario_kaplan(
    readInt('kap-l', 64, 16, 256),
    readFinite('kap-m', 0.3, 0, 1.5),
    readFinite('kap-k1', 0.1, -Math.PI, Math.PI),
    readFinite('kap-k2', 0, -Math.PI, Math.PI),
    readFinite('kap-k3', 0, -Math.PI, Math.PI),
    $('kap-fixed').checked,
  );
}

function applyNordstrom() {
  if (!S.u || S.scenario !== 2 || S.dim !== 2) return;
  const k = readInt('nord-kind', 0, 0, 2);
  const a = readFinite('s-nord', -0.05, -0.1, 0.1);
  S.u.set_conformal_potential(k, a, S.W / 2, S.H / 2, S.W / 8);
  S.nordHist = [];
}

function phase7Click(c) {
  const sc = S.scenario;
  if (sc === 2 && S.dim === 3) { spinorInject(c.fx, c.fy, depthAt(c.x, c.y)); return true; }
  if (sc === 3) { spinorInject(c.fx, c.fy, S.dim === 3 ? depthAt(c.x, c.y) : 0); return true; }
  if (sc === 4) { S.u.inject_light_packet(c.fx, c.fy, 10, 20, readFinite('s-lq', 0.4, 0.1, 0.5)); S.lightTraj = []; return true; }
  return sc === 5;
}

function phase7Drag(d, kx, ky) {
  const sc = S.scenario;
  if ((sc === 2 && S.dim === 3) || sc === 3) {
    const x = Math.floor(d.x0);
    const y = Math.floor(d.y0);
    spinorInject(d.x0, d.y0, S.dim === 3 ? depthAt(x, y) : 0, kx, ky, 0);
    return true;
  }
  if (sc === 4) {
    S.u.inject_light_packet(d.x0, d.y0, 10, 20, Math.max(0.1, Math.hypot(kx, ky)));
    S.lightTraj = [];
    return true;
  }
  return sc === 5;
}

function phase7Analysis(stepChanged) {
  const sc = S.scenario;
  const u = S.u;
  if (sc === 2 && S.dim === 3) {
    if (stepChanged && S.frame % 120 === 0 && u.gauge_group() === 1 && S.W <= 48) {
      S.bandPop = u.spinor_band_population();
    }
  }
  if (sc === 2 && S.dim === 2 && readInt('nord-kind', 0, 0, 2) !== 0) {
    if (stepChanged) {
      S.nordHist.push([u.time_step(), u.center_of_mass(0)]);
      if (S.nordHist.length > 60) S.nordHist.shift();
    }
  }
  if (sc >= 3 || (sc === 2 && S.dim === 3)) {
    if (stepChanged) {
      S.hist.push({ t: u.time_step(), ipr: sc === 2 || sc === 3 ? u.ipr() : 0, n: 0 });
      if (S.hist.length > 600) S.hist.shift();
      S.sol = [];
      S.solCount = 0;
      S.solVersion++;
    }
    return true;
  }
  return false;
}

function phase7HUD(lines) {
  const u = S.u;
  const sc = S.scenario;
  if (sc === 2 && S.dim === 3) {
    const g = u.gauge_group();
    lines[1] = `Dirac 3D (4 componentes${g > 1 ? ` × ${g} colores, SU(${g})` : ''}): orden ${u.dirac_order_fixed() ? 'fijo (x, y, z)' : 'alternado'}   norma = ${fmt(u.spinor_norm(), 6)}`;
    lines[2] = `⟨Σ⟩ = (${fmt(u.spinor_spin(0), 3)}, ${fmt(u.spinor_spin(1), 3)}, ${fmt(u.spinor_spin(2), 3)})   centroide = (${fmt(u.part_centroid(ALL, 0), 1)}, ${fmt(u.part_centroid(ALL, 1), 1)}, ${fmt(u.part_centroid(ALL, 2), 1)})`;
    lines[3] = `m = ${U.energy(u.mass())}   c = 1 celda/paso   ω(k = 0) = m${S.bandPop !== undefined && g === 1 && !S.stringOn ? `   población de la banda +1 (FFT, con A = 0) = ${fmt(S.bandPop, 4)}` : ''}`;
  }
  if (sc === 3) {
    lines[1] = `Weyl (2 componentes, ${['orden fijo', 'orden alternado', 'bombeos de Higashikawa'][u.weyl_variant()]})${S.dim === 2 ? `   k_z = ${fmt(u.weyl_kz(), 3)}` : ''}   norma = ${fmt(u.spinor_norm(), 6)}`;
    lines[2] = `⟨σ⟩ = (${fmt(u.spinor_spin(0), 3)}, ${fmt(u.spinor_spin(1), 3)}, ${fmt(u.spinor_spin(2), 3)})   centroide = (${fmt(u.part_centroid(ALL, 0), 1)}, ${fmt(u.part_centroid(ALL, 1), 1)}${S.dim === 3 ? ', ' + fmt(u.part_centroid(ALL, 2), 1) : ''})`;
    lines[3] = `sin masa: h = σ·k cerca de k = 0 (c = 1)${S.autoCollect > 0 ? `   autocorrelación: ${u.autocorrelation_length()} / 4096 pasos` : ''}`;
  }
  if (sc === 4) {
    lines[1] = `Luz: ${u.light_rounds()} rondas (4 pasos de caminata cada una)   c₀ = cos θ₀/2 = ${fmt(Math.cos(0.3) / 2, 4)} celdas/paso`;
    lines[2] = `centroide (sin envolver) = (${fmt(u.light_centroid(0), 1)}, ${fmt(u.light_centroid(1), 1)})   n en el centroide = ${fmt(u.light_index_at(((Math.round(u.light_centroid(0)) % S.W) + S.W) % S.W, ((Math.round(u.light_centroid(1)) % S.H) + S.H) % S.H), 4)}`;
    lines[3] = 'fermión sin masa en la métrica óptica ds² = dt² − n(r)²·dx² (no es conformemente plana)';
  }
  if (sc === 5) {
    lines[1] = `Kaplan 4+1D: tira de L_s = ${u.kaplan_length()} en la quinta dirección, k físico = (${$('kap-k1').value}, ${$('kap-k2').value}, ${$('kap-k3').value}), m₀ = ±${$('kap-m').value}`;
    lines[2] = `⟨γ⁵⟩ en la pared A = ${fmt(u.kaplan_chirality(0), 3)} (norma ${fmt(u.kaplan_wall_fraction(0), 3)})   en la pared B = ${fmt(u.kaplan_chirality(1), 3)} (norma ${fmt(u.kaplan_wall_fraction(1), 3)})`;
    lines[3] = 'cada pared atrapa un Weyl: levógiro en A, dextrógiro en B (velocidad cos m₀)';
  }
  if (sc === 2 && S.dim === 2 && readInt('nord-kind', 0, 0, 2) !== 0 && S.nordHist.length > 10) {
    const h = S.nordHist;
    const f = quad3(h.map((p) => p[0] - h[0][0]), h.map((p) => p[1]));
    const x = h[h.length - 1][1];
    const om = (x0) => u.conformal_omega_at(x0, S.H / 2);
    lines.push(`Nordström: Φ en el paquete = ${fmt(om(x) - 1, 4)}   aceleración medida = ${fmt(2 * f.c2, 3)}   −∂Φ/∂x = ${fmt(-(om(x + 1) - om(x - 1)) / 2, 3)} celdas/paso²`);
  }
}

function phase7Overlay(sx, sy, dpr) {
  if (S.scenario === 4 && S.lightTraj && S.lightTraj.length > 1) {
    octx.fillStyle = '#f2cc60';
    for (const [x, y] of S.lightTraj) {
      const xx = ((x % S.W) + S.W) % S.W;
      const yy = ((y % S.H) + S.H) % S.H;
      octx.fillRect(xx * sx - dpr, yy * sy - dpr, 2 * dpr, 2 * dpr);
    }
  }
  if (S.scenario === 2 && S.dim === 3 && S.stringOn) {
    for (const k of [0, 1]) {
      const c = S.u.higgs_string_core(k);
      octx.strokeStyle = k === 0 ? '#ffffff' : '#000000';
      octx.lineWidth = 2 * dpr;
      octx.beginPath();
      octx.arc((c[0] + 0.5) * sx, (c[1] + 0.5) * sy, 5 * dpr, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
}

function phase7Frame(advanced) {
  const u = S.u;
  if (S.scenario === 4 && advanced && !S.paused) {
    S.lightTraj.push([u.light_centroid(0), u.light_centroid(1)]);
    if (S.lightTraj.length > 4000) S.lightTraj.shift();
  }
  if (S.autoCollect > 0 && u.autocorrelation_length() >= S.autoCollect) {
    const nb = u.autocorrelation_spectrum();
    S.autoSpec = Array.from(f32view(u.autocorrelation_spectrum_ptr(), 2 * nb));
    u.stop_autocorrelation();
    S.autoCollect = 0;
    drawDiag();
  }
}

// ---------------------------------------------------------------- Phase 8: Classical Standard Model & flavour mixing
function smConfigure() {
  const u = S.u;
  const ng = readInt('sm-gen', 1, 1, 3);
  const cfg = {
    ng,
    quarks: $('sm-quarks').checked,
    colour: $('sm-colour').checked,
    g: readFinite('s-smg', 0.6, 0, 5),
    gp: readFinite('s-smgp', 0.4, 0, 5),
    gs: readFinite('s-smgs', 0.8, 0, 5),
  };
  u.set_scenario_sm(cfg.ng, cfg.quarks, cfg.colour, cfg.g, cfg.gp, cfg.gs);
  const msg = u.take_message();
  if (msg) {
    showToast(msg, 'w-warn');
    cfg.ng = 1;
    $('sm-gen').value = '1';
  }
  S.smCfg = cfg;
  $('sm-y3').hidden = cfg.ng !== 3;
  document.querySelectorAll('.sm-y1').forEach((e) => { e.hidden = cfg.ng === 3; });
  if (cfg.ng === 3) smRandomYukawa(false);
  else smYukawa();
  smSeed();
  markDirty();
}

function smYukawa() {
  if (S.u && S.scenario === 6 && S.smCfg && S.smCfg.ng === 1) {
    S.u.set_yukawa_sm(
      readFinite('s-sye', 0.4, 0, 1),
      readFinite('s-syd', 0.3, 0, 1),
      readFinite('s-syu', 0.5, 0, 1),
    );
  }
}

function smRandomYukawa(real) {
  if (!real || S.smYseed === undefined) S.smYseed = (Math.random() * 2 ** 31) >>> 0;
  const m = S.u.random_yukawa_matrices(S.smYseed, real);
  S.u.set_yukawa_matrices_sm(m.slice(0, 18), m.slice(18, 36), m.slice(36, 54));
}

function smSeed() {
  const u = S.u;
  u.clear();
  u.set_packet_norm(1);
  u.inject_sm_packet(1, 0.3 * S.W, 0.5 * S.H, 0.5 * S.D, 2.5, 0.4, 0, 0, 0);
  if (S.smCfg.quarks) u.inject_sm_packet(3, 0.7 * S.W, 0.5 * S.H, 0.5 * S.D, 2.5, -0.4, 0, 0, 0);
  u.sm_store_gauss_reference();
}

function smInject(x, y, z, kx, ky, kz) {
  const sp = readInt('sm-species', 0, 0, 6);
  if (!S.smCfg || (!S.smCfg.quarks && sp >= 3)) {
    showToast('Sin quarks: solo ν_L, e_L y e_R.', 'w-warn');
    return;
  }
  S.u.set_packet_norm(1);
  S.u.inject_sm_packet(sp, x, y, z, 2.5, kx, ky, kz, readInt('sm-qcol', 0, 0, 2));
  S.u.sm_store_gauss_reference();
}

const parseList = (s) => s.split(/[,;\s]+/).filter(Boolean).map(Number);

function flavourInject(x, k0) {
  S.u.inject_flavour_packet(x, Math.max(6, S.W / 16), k0, readInt('fl-f', 0, 0, 2));
}

function phase8Click(c) {
  if (S.scenario === 6) { smInject(c.fx, c.fy, depthAt(c.x, c.y), 0, 0, 0); return true; }
  if (S.scenario === 2 && S.dim === 2 && S.flavourOn) {
    flavourInject(c.fx, readFinite('fl-k', 0.5, -Math.PI, Math.PI));
    return true;
  }
  return false;
}

function phase8Drag(d, kx, ky) {
  if (S.scenario === 6) {
    smInject(d.x0, d.y0, depthAt(Math.floor(d.x0), Math.floor(d.y0)), kx, ky, 0);
    return true;
  }
  if (S.scenario === 2 && S.dim === 2 && S.flavourOn) {
    flavourInject(d.x0, kx);
    return true;
  }
  return false;
}

function phase8Analysis(stepChanged) {
  if (S.scenario !== 6) return false;
  if (stepChanged) {
    S.hist.push({ t: S.u.time_step(), ipr: 0, n: 0 });
    if (S.hist.length > 600) S.hist.shift();
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
  }
  return true;
}

function phase8HUD(lines) {
  const u = S.u;
  if (S.scenario === 6 && S.smCfg) {
    const c = S.smCfg;
    const gr = u.sm_gauss_residuals();
    const s2 = c.gp * c.gp / (c.g * c.g + c.gp * c.gp);
    lines[1] = `Modelo estándar clásico: ${c.ng} ${c.ng > 1 ? 'generaciones' : 'generación'}${c.quarks ? ' con quarks' : ', solo leptones'}   normas: ${SM_SPECIES.map((s, i) => `${s} ${fmt(u.species_norm(i), 3)}`).join('  ')}`;
    const gs = (x, why) => (Number.isNaN(x) ? `— (${why})` : x.toExponential(2));
    const ms = Array.from(u.sm_masses()).map((x) => fmt(x, 3));
    lines[2] = Number.isNaN(gr[1])
      ? 'residuos de Gauss: — (bosones fijos: campos externos)'
      : `residuos de Gauss: SU(3) ${gs(gr[0], 'color fijo')}   SU(2) ${gs(gr[1], '')}   U(1)_Y ${gs(gr[2], '')}`;
    lines[3] = `g = ${fmt(c.g, 2)}   g′ = ${fmt(c.gp, 2)} (sin²θ_W = ${fmt(s2, 4)})   g_s = ${fmt(c.gs, 2)}   v = 1   masas y·v: e ${ms.slice(0, c.ng).join(', ')}; d ${ms.slice(c.ng, 2 * c.ng).join(', ')}; u ${ms.slice(2 * c.ng).join(', ')}; ν sin masa`;
    if (c.ng === 3) {
      const v = u.ckm();
      lines.push(`|V_CKM| = [${[0, 1, 2].map((i) => [0, 1, 2].map((j) => fmt(v[3 * i + j], 4)).join(' ')).join(' | ')}]   J = ${fmt(v[9], 6)}`);
    }
  }
  if (S.scenario === 2 && S.dim === 2 && S.flavourOn) {
    const n = u.flavour_norms();
    const nf = readInt('fl-n', 0, 0, 3);
    lines.push(`sabores: e ${fmt(n[0], 4)}   μ ${fmt(n[1], 4)}${nf === 3 ? `   τ ${fmt(n[2], 4)}` : ''}${nf === 3 ? `   J = ${fmt(u.flavour_jarlskog(), 4)}` : ''}`);
  }
}

function phase8Warnings(warn) {
  if (S.scenario === 6) {
    warn.push(['w-info', 'Teoría clásica de campos: un campo por especie, sin estadística de Fermi ni creación de pares. Los dobladores de la red también se acoplan a los W, así que la teoría gauge quiral no es exacta en la red, y la anomalía (cuántica) no se simula (§2.21).']);
  }
}

// ---------------------------------------------------------------- Phase 9: Pair laboratory & boson production
const NODE_V = ['0', 'π/2', 'π', '−π/2'];
const nodeLabel = (n) => `(${NODE_V[n >> 4]}, ${NODE_V[(n >> 2) & 3]}, ${NODE_V[n & 3]})`;
const nodeOdd = (n) => [n >> 4, (n >> 2) & 3, n & 3].filter((i) => i === 1 || i === 3).length % 2 === 1;
const schPred = (m, qe, c) => qe / (2 * Math.PI) * Math.exp(-Math.PI * m * m / (c * qe));
const higgsPred = (mf, mh, dm) => {
  const b = Math.sqrt(Math.max(0, 1 - 4 * mf * mf / (mh * mh)));
  return mh * mh * dm * dm * b ** 3 / (16 * Math.PI);
};
const wPred = (M, th) => M * M * th * th / (96 * Math.PI);
const zPred = (M, ph) => M * M * ph * ph / (48 * Math.PI);

function resWindow(kind, mf, mb) {
  const e = mb / 2;
  const q = Math.sqrt(Math.max(1e-6, e * e - (kind === 0 ? mf * mf : 0)));
  return [Math.max(0.005, q - 0.05), q + 0.05];
}

function decayRate(u, kind, node, mf, mb, amp, steps = 2000) {
  const [a, b] = resWindow(kind, mf, mb);
  return u.pair_rate_decay_window(kind, node, mf, mb, amp, steps, a, b, 0.0004);
}

function decayPred(kind, mf, mb, amp) {
  return kind === 0 ? higgsPred(mf, mb, amp) : kind === 1 ? wPred(mb, amp) : zPred(mb, amp);
}

function colourDir(kind) {
  const n = new Float32Array(8);
  if (kind === '3') n[2] = 1;
  else if (kind === '8') n[7] = 1;
  else for (let i = 0; i < 8; i++) n[i] = gaussRand();
  return n;
}

const cubicInv = (l) => l.reduce((s, x) => s + x * x * x, 0);

function plUI() {
  const p = $('pl-proc').value;
  const show = (cls, on) => document.querySelectorAll('.' + cls).forEach((e) => { e.hidden = !on; });
  show('pl-1d', p === 'sch' || p === 'col' || p === 'str');
  show('pl-sch', p === 'sch' || p === 'col');
  show('pl-col', p === 'col');
  show('pl-3d', p === 'hig' || p === 'w' || p === 'z');
  show('pl-z', p === 'z');
  show('pl-str', p === 'str');
  $('pl-node-row').hidden = !(p === 'hig' || p === 'w' || p === 'z');
  $('pl-walk-row').hidden = !(p === 'sch' || p === 'str');
  if (p === 'str') { sliderSet('s-plm', 0.3); sliderSet('s-plth', 0.5); }
  else if (p === 'sch' || p === 'col') { sliderSet('s-plm', 0.1); sliderSet('s-plth', 0.3); }
}

async function plCompute() {
  const u = plLab();
  const p = $('pl-proc').value;
  const st = $('pl-status');
  const cv = $('pl-canvas');
  const th = S.plWalk ? readFinite('s-plth', 0.3, 0.05, 1) : 0;
  const m = readFinite('s-plm', 0.1, 0, 0.5);
  const qe = readFinite('s-plqe', 0.02, 0.002, 0.08);
  const checkStop = () => {
    if (S.plStop || S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
  };

  if (p === 'sch') {
    const c = u.lazy_walk_c_eff(m, th);
    const mult = th > 0 ? 1 : 2;
    const qs = [0.005, 0.01, 0.02, 0.04, qe].sort((a, b) => a - b);
    const meas = [];
    const pred = [];
    for (const x of qs) {
      checkStop();
      meas.push(u.pair_rate_schwinger(m, x, 4096, th));
      pred.push(mult * schPred(m, x, c));
      await nextFrame();
      checkStop();
    }
    const i = qs.indexOf(qe);
    st.textContent = `q·E = ${qe}: ${e3(meas[i])} pares por celda y paso frente a ${mult === 2 ? '2·' : ''}(qE/2π)·e^(−πm²/(c·qE)) = ${e3(pred[i])} (cociente ${fmt(meas[i] / pred[i], 4)}; c_ef = ${fmt(c, 4)}; ocupación máxima ${fmt(u.pair_max_occupation(), 3)} ≤ 1)`;
    drawPlot(cv, {
      xlabel: 'q·E',
      ylabel: 'log₁₀ tasa',
      series: [
        { x: qs, y: pred.map(Math.log10), label: mult === 2 ? '2 × continuo' : 'continuo (c_ef)', color: '#8b95a7', dash: true },
        { x: qs, y: meas.map(Math.log10), label: 'mar lleno', points: true },
      ],
    });
  } else if (p === 'col') {
    const thCol = readFinite('s-plth', 0.3, 0.05, 1);
    const c = u.lazy_walk_c_eff(m, thCol);
    const dirs = ['3', '8', 'r'];
    const out = [];
    for (const d of dirs) {
      checkStop();
      const n = colourDir(d === 'r' ? 'r' : d);
      const lam = Array.from(u.colour_channel_charges(n));
      const pr = lam.reduce((s, l) => s + (Math.abs(l) > 1e-9 ? schPred(m, Math.abs(l) * qe, c) : 0), 0);
      out.push({ d, lam, r: u.pair_rate_colour_schwinger(n, qe, m, thCol, 2048), pr });
      await nextFrame();
      checkStop();
    }
    st.textContent = out.map((o) => `${o.d === 'r' ? 'aleatoria' : 'T' + (o.d === '3' ? '³' : '⁸')}: λ = ${o.lam.map((x) => fmt(x, 3)).join(', ')}, Tr(n·T)³ = ${fmt(cubicInv(o.lam), 3)}, tasa ${e3(o.r)} frente a ${e3(o.pr)}`).join('; ');
    drawPlot(cv, {
      xlabel: 'dirección (T³, T⁸, aleatoria)',
      ylabel: 'tasa',
      series: [
        { x: [0, 1, 2], y: out.map((o) => o.pr), label: 'Σ por autovalores', color: '#8b95a7', points: true },
        { x: [0, 1, 2], y: out.map((o) => o.r), label: 'SU(3) completo', points: true },
      ],
    });
  } else if (p === 'hig' || p === 'w' || p === 'z') {
    checkStop();
    const node = readInt('pl-node', 0, 0, 63);
    const mf = readFinite('s-plmf', 0.05, 0, 0.09);
    const mb = readFinite('s-plmb', 0.2, 0.1, 0.4);
    const amp = 1e-4;
    const kind = p === 'hig' ? 0 : p === 'w' ? 1 : ($('pl-right').checked ? 3 : 2);
    const r = decayRate(u, kind, node, mf, mb, amp);
    const pr = decayPred(kind, mf, mb, amp);
    let txt = `nodo ${nodeLabel(node)} (cuasi-energía ${nodeOdd(node) ? 'π' : '0'}): ${e3(r)} pares por celda y paso = ${fmt(r / pr, 4)} × Γ·n (${e3(pr)}), en |q| ∈ [${resWindow(kind, mf, mb).map((x) => fmt(x, 3)).join('; ')}], 2000 pasos.`;
    if (p === 'z') {
      const s2 = readFinite('s-pls2', 0.2312, 0, 0.5);
      const b = Array.from(f64view(u.z_branching_ptr(s2), 4));
      txt += ` Fracciones del Z con s² = ${s2}: invisible ${fmt(100 * b[0], 1)} %, hadrones ${fmt(100 * b[1], 1)} %, leptones cargados ${fmt(100 * b[2], 1)} % (PDG: 20,0, 69,9 y 10,1 %).`;
    }
    st.textContent = txt;
    drawPlot(cv, {
      xlabel: 'Γ·n del continuo (gris) y el nodo (azul)',
      ylabel: 'pares por celda y paso',
      series: [
        { x: [0, 1], y: [pr, pr], color: '#8b95a7', dash: true, label: 'Γ·n' },
        { x: [0.5], y: [r], points: true, label: 'nodo' },
      ],
    });
  } else if (p === 'str') {
    const q = readFinite('pl-q', 0.4, 0.01, 2);
    const d = readInt('pl-d', 48, 2, 100);
    u.string_breaking_start(128, m, th, q, d);
    const info = u.string_breaking_info();
    const N = info[0];
    for (let k = 0; k < 300; k++) {
      checkStop();
      const o = Array.from(f64view(u.string_breaking_step(4), 5));
      if (k % 5 === 0) {
        const pr = Array.from(f64view(u.string_breaking_profiles_ptr(), 2 * N));
        const xs = pr.slice(0, N).map((_, i) => i);
        drawPlot(cv, {
          xlabel: 'x (anillo de 128 celdas)',
          ylabel: 'E(x) y 5·(n − 1)',
          series: [
            { x: xs, y: pr.slice(0, N), label: 'E(x)' },
            { x: xs, y: pr.slice(N).map((v) => 5 * v), label: '5·(n(x) − 1)', color: '#f0883e' },
          ],
        });
        st.textContent = `paso ${4 * (k + 1)}: E dentro = ${fmt(o[0], 4)} (E₀ = ${q}), carga junto a +q = ${fmt(o[1], 4)}, junto a −q = ${fmt(o[2], 4)}, Gauss ${e3(o[3])}, energía del campo ${fmt(o[4], 3)}`;
        await nextFrame();
        checkStop();
      }
    }
    const pe = u.string_breaking_pairs();
    st.textContent += `; pares (diagonalizando el operador de 256×256) = ${fmt(pe[0], 3)}`;
  } else if (p === 'unr') {
    const sets = [];
    for (const dt of [0, 0.25]) {
      checkStop();
      const lv = Array.from(await runInWorker('unruh_occupations', [100, dt]));
      checkStop();
      const pts = [];
      for (let k = 0; k < 10; k++) {
        pts.push({ x: lv[2 * k], n: lv[2 * k + 1], T: lv[2 * k] / Math.log((1 - lv[2 * k + 1]) / lv[2 * k + 1]) });
      }
      sets.push({ pts, label: dt ? 'mar de Floquet, dt = 0,25' : 'mar del hamiltoniano' });
    }
    st.textContent = `Wilson–Dirac 1D (r = 1, m = 0), intervalo de 100 sitios: temperatura de los 10 niveles más bajos del generador = ${sets[0].pts.map((q) => fmt(q.T, 4)).join(', ')} × 1/2π; con el mar de Floquet (dt = 0,25): ${sets[1].pts.map((q) => fmt(q.T, 3)).join(', ')} (error O(dt²)).`;
    unruhPlot(cv, sets);
  }
}

function shellPower(u) {
  const p = u.gauge_shell_power_ptr();
  const n = f64view(p, 1)[0];
  const d = f64view(p, 1 + 4 * n);
  const out = [];
  for (let i = 0; i < n; i++) out.push({ k2: d[1 + 4 * i], w: d[2 + 4 * i], z: d[3 + 4 * i], g: d[4 + 4 * i] });
  return out;
}

function resonantShells(u, shells) {
  let bw = { mu: -1 };
  let bz = { mu: -1 };
  for (const s of shells) {
    if (s.k2 < 1e-9 || s.k2 > 1.0) continue;
    const mw = u.floquet_exponent(s.k2, 0);
    const mz = u.floquet_exponent(s.k2, 1);
    if (mw > bw.mu) bw = { mu: mw, k2: s.k2 };
    if (mz > bz.mu) bz = { mu: mz, k2: s.k2 };
  }
  return { w: bw, z: bz };
}

function phase9Frame() {
  const d = S.diagSeries;
  if (!d || isBusy()) return;
  const t = S.u.time_step();
  if (d.t.length && t - d.t[d.t.length - 1] < 10) return;
  if (d.kind === 'hosc') {
    const sh = shellPower(S.u);
    const pick = (k2) => sh.find((s) => Math.abs(s.k2 - k2) < 1e-6) || { w: 0, z: 0, g: 0 };
    d.t.push(t);
    d.w.push(pick(d.res.w.k2).w);
    d.z.push(pick(d.res.z.k2).z);
    d.g.push(sh.reduce((s, x) => s + x.g, 0));
  } else if (d.kind === 'emb') {
    d.t.push(t);
    d.y.push(S.u.charged_w_energy());
  } else if (d.kind === 'cmb') {
    d.t.push(t);
    d.y.push(S.u.charged_gluon_energy());
  }
  if (d.t.length > 400) for (const k of ['t', 'w', 'z', 'g', 'y']) if (d[k]) d[k].shift();
}

function phase9Diag(x1, y0, w, h) {
  const d = S.diagSeries;
  if (!d || d.t.length < 2) return false;
  const dpr = window.devicePixelRatio || 1;
  drawAxes(dctx, x1, y0, w, h, d.title);
  const ser = d.kind === 'hosc'
    ? [['#6cb6ff', d.w, 'W±'], ['#f0883e', d.z, 'Z'], ['#f2cc60', d.g, 'fotón (todas las capas)']]
    : [['#6cb6ff', d.y, d.kind === 'emb' ? 'W cargados' : 'gluones cargados']];
  let lmin = Infinity;
  let lmax = -Infinity;
  for (const [, ys] of ser) {
    for (const v of ys) {
      if (v > 0) {
        const l = Math.log10(v);
        lmin = Math.min(lmin, l);
        lmax = Math.max(lmax, l);
      }
    }
  }
  if (!Number.isFinite(lmin)) return true;
  if (lmax - lmin < 1) lmax = lmin + 1;
  const t0 = d.t[0];
  const t1 = d.t[d.t.length - 1];
  const X = (t) => x1 + (t - t0) / Math.max(1, t1 - t0) * w;
  const Y = (l) => y0 + h - (l - lmin) / (lmax - lmin) * Math.max(1, h - 20 * dpr);
  ser.forEach(([col, ys, lab], j) => {
    dctx.strokeStyle = col;
    dctx.lineWidth = 1.5 * dpr;
    dctx.beginPath();
    let st = false;
    ys.forEach((v, i) => {
      if (!(v > 0)) return;
      const x = X(d.t[i]);
      const y = Y(Math.log10(v));
      if (st) dctx.lineTo(x, y);
      else { dctx.moveTo(x, y); st = true; }
    });
    dctx.stroke();
    dctx.fillStyle = col;
    dctx.fillText(lab, x1 + 6, y0 + 30 * dpr + 13 * dpr * j);
  });
  if (d.kind === 'hosc') {
    for (const [col, ys, mu] of [['#6cb6ff', d.w, d.res.w.mu], ['#f0883e', d.z, d.res.z.mu]]) {
      const i0 = Math.min(3, ys.length - 1);
      if (!(ys[i0] > 0)) continue;
      const l0 = Math.log10(ys[i0]);
      const ta = d.t[i0];
      dctx.strokeStyle = col;
      dctx.setLineDash([4 * dpr, 4 * dpr]);
      dctx.beginPath();
      dctx.moveTo(X(ta), Y(l0));
      dctx.lineTo(X(t1), Y(Math.min(lmax, l0 + 2 * mu * (t1 - ta) / Math.LN10)));
      dctx.stroke();
      dctx.setLineDash([]);
    }
  }
  dctx.fillStyle = '#8b95a7';
  dctx.fillText(`t = ${t0} … ${t1} (discontinuas: Floquet)`, x1 + w - 200 * dpr, y0 + h - 4 * dpr);
  return true;
}

function phase9HUD(lines) {
  const u = S.u;
  if (S.diagSeries && S.diagSeries.kind === 'hosc' && u.higgs_mode() === 2) {
    const e = u.gauge_energy_split();
    const tot = e[2] + e[3] + e[4];
    lines.push(`energía: Higgs ${fmt(e[1], 4)}   eléctrica de gauge: W± ${fmt(100 * e[2] / tot, 1)} %, Z ${fmt(100 * e[3] / tot, 1)} %, fotón ${fmt(100 * e[4] / tot, 1)} % (total ${e3(tot)})`);
  }
  if (S.diagSeries && S.diagSeries.kind === 'emb' && u.higgs_mode() === 2) {
    lines.push(`W cargados: energía ${e3(u.charged_w_energy())}   |Φ₁| máx (condensado) ${e3(u.charged_higgs_max())}`);
  }
  if (S.diagSeries && S.diagSeries.kind === 'cmb') {
    lines.push(`gluones cargados: energía ${e3(u.charged_gluon_energy())}`);
  }
}

// ---------------------------------------------------------------- Phase 10: Wilson-Dirac, Skyrmions, Anomalous Floquet
function twdConfigure() {
  const u = S.u;
  const q = readFinite('s-twq', 0, 0, 2);
  u.set_scenario_twd(readFinite('s-twm', 0.1, 0, 2), 1, readFinite('s-twdt', 0.3, 0.01, 0.8), q, $('twd-dyn').checked && q > 0);
  const msg = u.take_message();
  if (msg) { showToast(msg, 'w-warn'); return; }
  u.inject_twd_packet(S.W / 2, S.H / 2, S.D / 2, 2.5, 0.4, 0, 0, 1);
  markDirty();
}

function skyInit(b) {
  const h = readFinite('sky-h', 0.2, 0.1, 1.0);
  S.u.skyrme_init(b, h, b === 2 ? 5.5 : 5);
  if ($('sky-cen').checked) S.u.skyrme_set_centered(true);
  S.skyB = undefined;
  S.bandPop = undefined;
  markDirty();
}

function flqConfigure() {
  const lat = readInt('flq-lat', 0, 0, 1);
  S.u.floquet_anomalous_init(lat, lat === 0 ? 20 : 3, $('flq-dis').checked ? 1 : 0);
  S.u.floquet_inject(0, lat === 0 ? 11 : 13);
  markDirty();
}

function phase10Click(c) {
  if (S.scenario === 7) {
    S.u.inject_twd_packet(c.fx, c.fy, depthAt(c.x, c.y), 2.5, 0.4, 0, 0, 1);
    markDirty();
    return true;
  }
  if (S.scenario === 9) {
    const l = S.u.floquet_size();
    if (l === 0) return true;
    const x = Math.max(0, Math.min(l - 1, Math.floor(c.fx * l / S.W)));
    const y = Math.max(0, Math.min(l - 1, l - 1 - Math.floor(c.fy * l / S.H)));
    if (S.u.floquet_site(x, y)) {
      S.u.floquet_inject(x, y);
      markDirty();
    }
    return true;
  }
  return S.scenario === 8;
}

function phase10Analysis(stepChanged) {
  if (S.scenario < 7 || S.scenario > 9) return false;
  if (stepChanged) {
    S.hist.push({ t: S.u.time_step(), ipr: 0, n: 0 });
    if (S.hist.length > 600) S.hist.shift();
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
  }
  return true;
}

function phase10HUD(lines) {
  const u = S.u;
  const sc = S.scenario;
  if (sc === 7) {
    lines[1] = `Dirac 3D sin dobladores (Wilson–Dirac, r = 1): m = ${$('s-twm').value}, dt = ${$('s-twdt').value} (avanza dt celdas por paso), q = ${$('s-twq').value}   norma = ${fmt(u.twd_norm(), 9)}`;
    lines[2] = $('twd-dyn').checked && readFinite('s-twq', 0, 0, 2) > 0 ? `U(1) dinámico: residuo de Gauss ${e3(u.twd_gauss_residual())}` : 'sin campo (o fondo fijo)';
    lines[3] = 'un solo Dirac en K = 0; dobladores con la masa de Wilson m + 2r·(número de componentes π)';
  }
  if (sc === 8) {
    lines[1] = `Skyrme: iteración ${u.time_step()} de L-BFGS, malla ${u.skyrme_grid()}³   E/12π² por barión = ${fmt(u.skyrme_energy(), 5)} (cota de Faddeev–Bogomolny: 1)`;
    if (S.frame % 30 === 0 || S.skyB === undefined) S.skyB = u.skyrme_charge();
    lines[2] = `carga bariónica B = ${fmt(S.skyB, 4)}   ${$('sky-cen').checked ? 'derivada centrada: los dameros no cuestan energía' : 'media de las diferencias hacia delante y hacia atrás'}`;
    lines[3] = 'unidades de Manton: energía F_π/(4e), longitud 2/(eF_π)';
  }
  if (sc === 9) {
    const m = u.floquet_max_site();
    lines[1] = `Floquet anómalo: ${u.floquet_size()}×${u.floquet_size()}, período ${u.time_step()}   sitio más probable (${m[0]}, ${m[1]}) con ${fmt(m[2], 4)}   norma ${fmt(m[3], 6)}`;
    lines[2] = 'interior: cada partícula vuelve a su sitio tras cuatro pasos; borde: avanza 2 celdas por período en un solo sentido';
    lines[3] = '';
  }
}

function phase10Warnings(warn) {
  if (S.scenario === 7) warn.push(['w-info', 'No es una caminata de tipo luz: avanza dt celdas por paso. El término de Wilson mezcla L y R, así que no sirve para el acoplamiento quiral del W (§2.25).']);
  if (S.scenario === 8) warn.push(['w-info', 'Teoría efectiva de piones (Skyrme), no QCD: los quarks y los gluones no aparecen y el campo de piones se pone a mano (§2.26).']);
  if (S.scenario === 9) warn.push(['w-info', 'La quiralidad nace del forzamiento y vive en las fronteras; el compañero de quiralidad contraria está en la otra frontera (§2.27).']);
}

// ---------------------------------------------------------------- Phase 11: Analog gravity
const AN_GRID = ['2d-512', '2d-512', '2d-160', '3d-96', null];
const AN_SPF = [50, 1, 20, 1, 1];
const AN_HELP = [
  'Tira de 512 × 1 (el sector k_y = 0), m = 1,4: onda plana de la banda en k₀ = 2π·16/512 con ρ̄ = 0,5; g baja a g_sub/8 en una región de 10 celdas (supersónica, Mach 2,45) y V(x) deja la onda plana estacionaria. En el toro la región tiene un horizonte negro a la entrada y uno blanco a la salida: con la dispersión superlumínica de Bogoliubov es un láser de agujero negro (Corley y Jacobson, 1999). La vista es la cascada de δn/ρ̄ (tiempo hacia abajo, la región supersónica teñida). Con m = 0,5 la resonancia paramétrica de §2.7 sería 6 veces más rápida y lo taparía.',
  'Tira de 512 × 1, m = 1,35, región supersónica de 240 celdas formada con una rampa smoothstep de 6000 pasos (el horizonte aparece hacia el paso 3700). El vacío cuántico entra como medio cuanto por modo de Bogoliubov (Wigner truncado) y su covarianza se propaga exactamente con la jacobiana del paso, sin ruido. El mapa es ξ·G(x, x′)/ρ̄ (x′ horizontal, x vertical, ±0,05): el lóbulo negativo que sale del horizonte es el fonón de Hawking (aguas arriba) correlacionado con su compañero (aguas abajo). Con un salto brusco aparece el Hawking estimulado.',
  'Disco de muros de R = 76 = 9,5ξ (m = 1,4, ξ = 8) con un vórtice de carga 2 y una semilla cuadrupolar de 10⁻³. Dentro de r_e = 3,17ξ (círculo amarillo) la velocidad azimutal supera a la del sonido local: es la ergorregión. Con R/ξ en la ventana de ~8,6–10,5 el vórtice se divide en dos de carga 1: los modos de energía negativa atrapados en la ergorregión se reflejan en el borde y crecen (Giacomelli y Carusotto, 2020). Fuera de las ventanas es estable.',
  'Dos anillos de R = 20 en 96³ (m = 0,5, g = −0,03), separados 44 en z y 18 en y, con circulaciones que los acercan. Reconectan hacia el paso 675 de forma suave a la escala ξ (en el fluido de Euler sería una singularidad) y se separan más deprisa de lo que se acercan. Encima se dibujan las líneas localizadas con precisión de subcelda, una componente por color.',
  'El vacío de Dirac restringido a un intervalo es térmico respecto al generador de su flujo conforme, con T = 1/2π (Bisognano y Wichmann, 1975): cerca de cada borde el generador es el de Rindler, el efecto Unruh. Se calcula con el mar lleno de Wilson–Dirac 1D (r = 1, m = 0) en la cadena infinita (integral en k) y el generador de red con pesos x(ℓ − x)/ℓ; con dt > 0, el mar de Floquet del Trotter simétrico de §2.25.',
];

function analogUI() {
  const st = readInt('an-setup', 0, 0, 4);
  for (let k = 0; k < 5; k++) {
    document.querySelectorAll('.an-s' + k).forEach((e) => { e.hidden = k !== st; });
  }
}

function analogEnsureGrid() {
  const g = AN_GRID[readInt('an-setup', 0, 0, 4)];
  if (g && S.grid !== g) {
    createUniverse(g);
    $('grid').value = g;
  }
}

function analogConfigure() {
  clearAnalogTimer();
  const u = S.u;
  let st = readInt('an-setup', 0, 0, 4);
  if (st === 3 && S.dim !== 3) st = 0;
  if (st === 2 && S.dim !== 2) st = 3;
  $('an-setup').value = String(st);
  analogUI();
  u.set_analog_setup(st);
  const msg = u.take_message();
  if (msg) showToast(msg, 'w-warn');
  S.spf = AN_SPF[st];
  $('s-spf').value = String(Math.min(64, AN_SPF[st]));
  $('o-spf').textContent = String(AN_SPF[st]);
  const mm = st <= 1 ? u.strip_info()[12] : u.mass();
  const gg = st <= 1 ? NaN : u.g();
  $('s-m').value = String(mm);
  $('o-m').textContent = mm.toFixed(3);
  if (Number.isFinite(gg)) {
    $('s-g').value = String(gg);
    $('o-g').textContent = gg.toFixed(5);
  } else {
    $('o-g').textContent = 'perfil g(x)';
  }
  S.an = { setup: st, t: [], a: [], b: [], info: null, fluid: null, pts: null, linfo: null, re: null, lobe: null, unruh: null };
  if (st <= 1) S.an.info = Array.from(u.strip_info());
  if (st === 2 || st === 3) {
    S.an.fluid = Array.from(u.analog_fluid_info(0));
    if (!S.labRunning) {
      S.anTimer = setTimeout(() => {
        S.anTimer = null;
        if (S.labRunning || !S.an || S.an.setup !== st || S.u !== u) return;
        S.an.fluid = Array.from(u.analog_fluid_info(st === 2 ? 1024 : 96));
        if (st === 2) S.an.re = Array.from(f64view(u.vortex_radial_bdg(2, Math.min(76, S.W / 2 - 2) / S.an.fluid[4], 2), 2));
        markDirty();
      }, 80);
    }
  }
  $('an-help').textContent = AN_HELP[st];
  $('an-out').textContent = (st === 2 || st === 3) && !S.labRunning ? 'calculando la tasa paramétrica del fondo…' : '';
  resetHistory();
  markDirty();
}

function phase11Click() {
  return S.scenario === 10;
}

function phase11Analysis(stepChanged) {
  if (S.scenario !== 10 || !S.an) return false;
  const u = S.u;
  const a = S.an;
  const t = u.time_step();
  if (stepChanged) {
    if (a.setup === 0) { a.t.push(t); a.a.push(u.background_deviation()); }
    if (a.setup === 2) { a.t.push(t); a.a.push(u.vortex_multipole(2, 24)); a.b.push(u.vortex_multipole(1, 24)); refreshVortices(); }
    if (a.setup === 3 && (S.frame % 30 === 0 || !a.linfo)) {
      a.t.push(t);
      a.a.push(u.vortex_line_distance());
      a.linfo = Array.from(u.vortex_line_info());
      a.pts = u.vortex_line_points();
    }
    for (const k of ['t', 'a', 'b']) if (a[k].length > 2000) a[k].shift();
    S.hist.push({ t, ipr: 0, n: 0 });
    if (S.hist.length > 600) S.hist.shift();
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
  }
  if (a.fluid && Number.isFinite(a.fluid[7]) && $('an-out').textContent.startsWith('calculando la tasa')) {
    $('an-out').textContent = '';
  }
  return true;
}

function phase11HUD(lines) {
  if (S.scenario !== 10 || !S.an) return;
  const u = S.u;
  const a = S.an;
  if (a.setup <= 1 && a.info) {
    const i = a.info;
    lines[1] = `${a.setup === 0 ? 'Láser de agujero negro' : 'Hawking espontáneo (por lotes)'}: tira de ${i[0]} × 1, m = ${fmt(i[12], 3)} (m* = ${fmt(i[13], 3)}), k₀ = ${fmt(i[14], 4)}   v = ${fmt(i[1], 5)}   c_s = ${fmt(i[2], 5)} y ${fmt(i[3], 5)}   Mach ${fmt(i[4], 3)} (subsónica) y ${fmt(i[5], 3)} (supersónica)`;
    lines[2] = `ξ = ${fmt(i[6], 3)} y ${fmt(i[7], 3)}   horizontes: negro en x = ${fmt(i[8], 2)}, blanco en x = ${fmt(i[9], 2)}   tasa paramétrica del fondo: ${e3(i[15])} y ${e3(i[16])} por paso`;
    lines[3] = a.setup === 0
      ? `paso ${fmt(u.strip_time(), 0)}: desviación del fondo ‖ψ − e^{iφ}ψ₀‖ = ${e3(u.background_deviation())} (‖ψ₀‖ = ${fmt(Math.sqrt(i[11]), 2)}); crece a la tasa del BdG (≈ 2,85·10⁻⁴ por paso)`
      : `mapa ${u.hawking_map_size() ? `de ${u.hawking_map_size()}² filas en el paso ${a.mapT}${a.lobe ? `; lóbulo: v_d = ${fmt(a.lobe[0], 4)}, ξG/ρ̄ = ${e3(a.lobe[1])}` : ''}` : 'sin calcular: pulsa «Calcular el mapa»'}`;
  }
  if ((a.setup === 2 || a.setup === 3) && a.fluid) {
    const f = a.fluid;
    lines[1] = `superfluido: m = ${fmt(f[0], 3)} (m* = ${fmt(f[1], 3)})   g = ${fmt(f[2], 5)}   ρ̄ = ${fmt(f[3], 2)}   ξ = ${fmt(f[4], 3)}   c_s = ${fmt(f[5], 5)}   cuanto de circulación 2π/m* = ${fmt(f[6], 3)}   tasa paramétrica del fondo: ${Number.isFinite(f[7]) ? e3(f[7]) + ' por paso' : 'calculando…'}`;
    if (a.setup === 2) {
      const n = a.a.length;
      const q = n ? a.a[n - 1] : NaN;
      const dp = n ? a.b[n - 1] : NaN;
      lines[2] = `disco de R = ${fmt(Math.min(76, S.W / 2 - 2), 1)} = ${fmt(Math.min(76, S.W / 2 - 2) / f[4], 2)}ξ   ergorregión r_e = ${a.re ? fmt(a.re[0], 3) + 'ξ' : '…'}   BdG radial: Im ω = ${a.re ? fmt(a.re[1], 4) + '·ρ̄f′ = ' + e3(a.re[1] * f[3] * Math.abs(f[2]) / (1 + f[3]) ** 2) + ' por paso' : '…'}`;
      lines[3] = `cuadrupolo del núcleo ${e3(q)}   dipolo/cuadrupolo ${e3(dp / q)}   vórtices ${S.vort.length}`;
    } else {
      const l = a.linfo || [];
      lines[2] = `líneas de vórtice: ${l[0] ?? '…'} componentes, ${l[1] ?? '…'} puntos (subcelda), ${l[2] ?? '…'} fuera de las dos mayores   distancia mínima δ = ${l.length ? fmt(l[3], 3) : '…'} (0 = unidas)`;
      lines[3] = 'vista MIP de |ψ|²: las líneas se dibujan encima, un color por componente';
    }
  }
  if (a.setup === 4) {
    lines[1] = 'Unruh de fermiones con el mar lleno: no usa la malla (panel de gravedad análoga y laboratorio de pares)';
    lines[2] = 'Wilson–Dirac 1D (r = 1, m = 0), cadena infinita por una integral en k (8192 puntos); generador con pesos x(ℓ − x)/ℓ';
    lines[3] = 'T = 1/2π (Bisognano–Wichmann): cerca de cada borde, el generador es el de Rindler';
  }
}

function phase11Warnings(warn) {
  if (S.scenario !== 10) return;
  warn.push(['w-info', 'Gravedad análoga: la cinemática de campos en una métrica efectiva que fija el flujo, como en los experimentos con átomos fríos; no son las ecuaciones de Einstein y los horizontes no tienen entropía de Bekenstein–Hawking. Que la analogía funcione no prueba que el vacío sea un superfluido (§2.28).']);
}

function phase11Diag(x1, y0, w, h) {
  if (S.scenario !== 10 || !S.an) return false;
  const a = S.an;
  const dpr = window.devicePixelRatio || 1;
  if (a.setup === 4 && a.unruh && a.unruh.length > 0) {
    drawAxes(dctx, x1, y0, w, h, 'Unruh: ocupación de los modos del generador frente a Fermi–Dirac (T = 1/2π)');
    const X = (x) => x1 + (x + 8) / 16 * w;
    const Y = (n) => y0 + h - n * Math.max(1, h - 20 * dpr);
    dctx.strokeStyle = '#8b95a7';
    dctx.setLineDash([4 * dpr, 4 * dpr]);
    dctx.beginPath();
    for (let x = -8; x <= 8; x += 0.1) {
      const y = Y(1 / (Math.exp(x) + 1));
      if (x === -8) dctx.moveTo(X(x), y);
      else dctx.lineTo(X(x), y);
    }
    dctx.stroke();
    dctx.setLineDash([]);
    dctx.fillStyle = '#6cb6ff';
    for (const p of a.unruh) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.n)) continue;
      dctx.fillRect(X(p.x) - 3, Y(p.n) - 3, 6, 6);
    }
    return true;
  }
  if (a.setup === 1 && a.lobe && a.lobe.length >= 6) {
    drawAxes(dctx, x1, y0, w, h, 'Hawking: promedio por rayos de ξG/ρ̄ desde el horizonte frente a la velocidad aguas abajo');
    const v = [];
    const g = [];
    for (let k = 4; k + 1 < a.lobe.length; k += 2) {
      if (!Number.isFinite(a.lobe[k]) || !Number.isFinite(a.lobe[k + 1])) continue;
      v.push(a.lobe[k]);
      g.push(a.lobe[k + 1]);
    }
    if (v.length >= 2) {
      const gmin = Math.min(...g);
      const gmax = Math.max(0, ...g);
      const vSpan = v[v.length - 1] - v[0];
      const X = (x) => x1 + (Math.abs(vSpan) > 1e-12 ? (x - v[0]) / vSpan * w : 0);
      const Y = (y) => y0 + 20 * dpr + (gmax - y) / Math.max(1e-12, gmax - gmin) * Math.max(1, h - 30 * dpr);
      dctx.strokeStyle = '#6cb6ff';
      dctx.lineWidth = 1.5 * dpr;
      dctx.beginPath();
      v.forEach((x, i) => (i ? dctx.lineTo(X(x), Y(g[i])) : dctx.moveTo(X(x), Y(g[i]))));
      dctx.stroke();
      dctx.fillStyle = '#8b95a7';
      dctx.fillText(`v_d de ${v[0]} a ${v[v.length - 1]}; mínimo ${fmt(a.lobe[0], 4)} (${e3(a.lobe[1])})`, x1 + 6, y0 + h - 4 * dpr);
    }
    return true;
  }
  if (!a.t || a.t.length < 2) return false;
  const title = a.setup === 0
    ? 'láser: log₁₀ de la desviación del fondo (discontinua: BdG)'
    : a.setup === 2
      ? 'división: log₁₀ del cuadrupolo (azul) y del dipolo (naranja)'
      : 'reconexión: distancia mínima δ entre las líneas';
  drawAxes(dctx, x1, y0, w, h, title);
  const logy = a.setup !== 3;
  const ys = a.a.map((v) => (logy ? (v > 0 ? Math.log10(v) : NaN) : v));
  const ys2 = a.setup === 2 ? a.b.map((v) => (v > 0 ? Math.log10(v) : NaN)) : [];
  const all = ys.concat(ys2).filter(Number.isFinite);
  if (!all.length) return true;
  let lmin = Math.min(...all);
  let lmax = Math.max(...all);
  if (lmax - lmin < 1) lmax = lmin + 1;
  const t0 = a.t[0];
  const t1 = a.t[a.t.length - 1];
  const X = (t) => x1 + (t - t0) / Math.max(1, t1 - t0) * w;
  const Y = (l) => y0 + h - (l - lmin) / (lmax - lmin) * Math.max(1, h - 20 * dpr);
  for (const [arr, col] of [[ys, '#6cb6ff'], [ys2, '#f0883e']]) {
    dctx.strokeStyle = col;
    dctx.lineWidth = 1.5 * dpr;
    dctx.beginPath();
    let st = false;
    arr.forEach((l, i) => {
      if (!Number.isFinite(l)) return;
      if (st) dctx.lineTo(X(a.t[i]), Y(l));
      else { dctx.moveTo(X(a.t[i]), Y(l)); st = true; }
    });
    dctx.stroke();
  }
  if (a.setup === 0 && ys.length > 2) {
    const i0 = ys.findIndex(Number.isFinite);
    if (i0 >= 0) {
      const l0 = ys[i0];
      const r = 2.851e-4 / Math.LN10;
      dctx.strokeStyle = '#8b95a7';
      dctx.setLineDash([4 * dpr, 4 * dpr]);
      dctx.beginPath();
      dctx.moveTo(X(a.t[i0]), Y(l0));
      dctx.lineTo(X(t1), Y(Math.min(lmax, l0 + r * (t1 - a.t[i0]))));
      dctx.stroke();
      dctx.setLineDash([]);
    }
  }
  dctx.fillStyle = '#8b95a7';
  dctx.fillText(`t = ${t0} … ${t1}`, x1 + w - 120 * dpr, y0 + h - 4 * dpr);
  return true;
}

function phase11Overlay(sx, sy, dpr) {
  if (S.scenario !== 10 || !S.an) return;
  const a = S.an;
  if (a.setup === 0 && a.info) {
    octx.strokeStyle = '#f2cc60';
    octx.setLineDash([4 * dpr, 4 * dpr]);
    octx.lineWidth = 1 * dpr;
    for (const x of [a.info[8], a.info[9]]) {
      if (!Number.isFinite(x)) continue;
      const X = x / a.info[0] * S.W * sx;
      octx.beginPath();
      octx.moveTo(X, 0);
      octx.lineTo(X, S.H * sy);
      octx.stroke();
    }
    octx.setLineDash([]);
  }
  if (a.setup === 1 && a.info && S.u.hawking_map_size() > 0) {
    const W0 = a.info[0];
    const P = (x, xp) => [xp / W0 * S.W * sx, (S.H - x / W0 * S.H) * sy];
    const xh = a.info[8];
    const x2 = a.info[9];
    octx.lineWidth = 1 * dpr;
    octx.strokeStyle = '#f2cc60';
    octx.setLineDash([4 * dpr, 4 * dpr]);
    for (const [p, q] of [[P(xh, 0), P(xh, W0)], [P(0, xh), P(W0, xh)], [P(0, x2), P(W0, x2)]]) {
      octx.beginPath();
      octx.moveTo(...p);
      octx.lineTo(...q);
      octx.stroke();
    }
    const s = (a.mapT || 0) - (a.mapRamp ? 3687 : 0);
    const vu = 0.0061;
    for (const [vd, col] of [[a.info[1] - a.info[3], '#8b95a7'], [a.lobe ? a.lobe[0] : 0.003, '#ffffff']]) {
      octx.strokeStyle = col;
      octx.beginPath();
      octx.moveTo(...P(xh, xh));
      octx.lineTo(...P(xh - vu * s, xh + vd * s));
      octx.stroke();
    }
    octx.setLineDash([]);
  }
  if (a.setup === 2) {
    const R = Math.min(76, S.W / 2 - 2);
    const c = [S.W / 2 - 0.5, S.H / 2 - 0.5];
    octx.lineWidth = 1 * dpr;
    octx.strokeStyle = '#8b95a7';
    octx.beginPath();
    octx.ellipse((c[0] + 0.5) * sx, (c[1] + 0.5) * sy, R * sx, R * sy, 0, 0, 2 * Math.PI);
    octx.stroke();
    if (a.re && a.fluid) {
      octx.strokeStyle = '#f2cc60';
      octx.setLineDash([4 * dpr, 4 * dpr]);
      octx.beginPath();
      octx.ellipse((c[0] + 0.5) * sx, (c[1] + 0.5) * sy, a.re[0] * a.fluid[4] * sx, a.re[0] * a.fluid[4] * sy, 0, 0, 2 * Math.PI);
      octx.stroke();
      octx.setLineDash([]);
    }
    for (const [x, y, q] of S.vort) {
      octx.lineWidth = 2 * dpr;
      octx.strokeStyle = q > 0 ? '#ffffff' : '#000000';
      octx.beginPath();
      octx.arc(x * sx, y * sy, 5 * dpr, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
  if (a.setup === 3 && a.pts) {
    const cols = ['#6cb6ff', '#f0883e', '#ffffff'];
    for (let i = 0; i + 3 < a.pts.length; i += 4) {
      octx.fillStyle = cols[Math.min(2, a.pts[i + 3])];
      octx.fillRect(a.pts[i] * sx - dpr, a.pts[i + 1] * sy - dpr, 2 * dpr, 2 * dpr);
    }
  }
}

// ---------------------------------------------------------------- scenarios
function scenarioSeed(sc) {
  const u = S.u;
  if (sc === 2 && S.dim === 3) spinorInject(S.W / 2, S.H / 2, S.D / 2, 0.3, 0, 0);
  if (sc === 3) spinorInject(S.W / 2, S.H / 2, S.D / 2, 0.2, 0, 0);
  if (sc === 4) { u.set_light_index(0, 0, 0, 4); u.inject_light_packet(60, S.H / 2, 10, 20, readFinite('s-lq', 0.3, 0.05, 1.2)); }
  if (sc === 5) { applyKaplan(); u.inject_kaplan_packet(0, 4); }
  if (sc === 6) smConfigure();
  if (sc === 7) twdConfigure();
  if (sc === 8) skyInit(1);
  if (sc === 9) flqConfigure();
  if (sc === 10) analogConfigure();
  markDirty();
}

function applyScenario(sc, keepGrid = false) {
  if (!S.u) return false;
  if (sc === 4 && S.dim !== 2) { createUniverse('2d-700x400x1'); $('grid').value = '2d-700x400x1'; }
  if (sc === 6 && (S.dim !== 3 || S.W > 32)) { createUniverse('3d-24'); $('grid').value = '3d-24'; }
  if (sc === 7 && (S.dim !== 3 || S.W % 2 || S.H % 2 || S.D % 2)) { createUniverse('3d-24'); $('grid').value = '3d-24'; }
  if (sc === 10 && !keepGrid) analogEnsureGrid();
  S.u.set_scenario(sc);
  const msg = S.u.take_message();
  if (msg) {
    showToast(msg, 'w-warn');
    $('scenario').value = String(S.scenario);
    return false;
  }
  S.scenario = sc;
  $('scenario').value = String(sc);
  S.nc = S.u.channels();
  const d = SCEN_DEF[sc];
  sliderSet('s-m', d.m);
  sliderSet('s-g', d.g);
  sliderSet('s-alpha', d.alpha);
  sliderSet('s-cap', d.cap === null ? DEF[S.dim].cap : d.cap);
  $('color-mode').value = String(d.color);
  S.u.set_render_mode(d.color);
  $('dirac-colour').value = '1';
  $('gauge-group').value = '1';
  applyGroupUI();
  $('higgs-mode').value = '0';
  higgsUI(0);
  $('mass-mode').value = '0';
  S.wallX = null;
  emDefaults();
  S.vort = [];
  resetHistory();
  if (sc === 0) seedSoup();
  if (sc === 1) S.u.seed_uniform_background(0.5, 1e-3, (Math.random() * 2 ** 31) >>> 0);
  if (sc === 2 && S.dim === 2) S.u.inject_dirac_packet(S.W / 2, S.H / 2, 12, 0.3, 0, 1);
  scenarioPanels(sc);
  if (d.spf) sliderSet('s-spf', d.spf);
  else if (sc === 2 && S.dim === 3) sliderSet('s-spf', 1);
  scenarioSeed(sc);
  markDirty();
  return true;
}

function imprintNeutral(x, y, q) {
  S.u.imprint_vortex(x, y, q);
  S.u.imprint_vortex((x + S.W / 2) % S.W, (y + S.H / 2) % S.H, -q);
  markDirty();
}

function collision(phase) {
  if (!S.u || S.crashed || isBusy()) return;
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

// ---------------------------------------------------------------- pointer events
function cellOf(e) {
  const r = viewCanvas.getBoundingClientRect();
  if (!(r.width > 0 && r.height > 0)) return { x: 0, y: 0, fx: 0, fy: 0 };
  const fx = Math.min(S.W, Math.max(0, (e.clientX - r.left) / r.width * S.W));
  const fy = Math.min(S.H, Math.max(0, (e.clientY - r.top) / r.height * S.H));
  const x = Math.min(S.W - 1, Math.max(0, Math.floor(fx)));
  const y = Math.min(S.H - 1, Math.max(0, Math.floor(fy)));
  return { x, y, fx, fy };
}

function depthAt(x, y) {
  return S.dim === 3 ? (S.view === 1 ? S.slice : S.u.mip_depth(x, y)) : 0;
}

function resetPointerState() {
  S.pointer = null;
  S.rightDown = false;
  S.shiftDrag = null;
  markDirty();
}

function paintBarrier(c) {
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

function applyPointer() {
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
function refreshVortices() {
  const n = S.u.analyze_vortices();
  const count = Math.min(n, 4096);
  const d = f32view(S.u.vortex_data_ptr(), 3 * count);
  S.vort = [];
  for (let k = 0; k < count; k++) S.vort.push([d[3 * k], d[3 * k + 1], d[3 * k + 2]]);
  S.vortCharge = S.u.total_topological_charge();
  S.vortImprinted = S.u.imprinted_vortex_count();
}

function refreshAnalysis(force = false) {
  if (!S.u) return false;
  const t = S.u.time_step();
  const stepChanged = force || t !== S.lastAnalysedStep;
  if (!stepChanged) return false;
  S.lastAnalysedStep = t;

  if (phase8Analysis(stepChanged) || phase10Analysis(stepChanged) || phase11Analysis(stepChanged)) return true;
  if (S.u.higgs_mode() !== 0) {
    S.hvort = [];
    if (S.u.higgs_mode() === 1) {
      const n = Math.min(S.u.higgs_vortex_count(), 4096);
      const d = f32view(S.u.higgs_vortices_ptr(), 3 * n);
      for (let k = 0; k < n; k++) S.hvort.push([d[3 * k], d[3 * k + 1], d[3 * k + 2]]);
    }
    S.hist.push({ t, ipr: 0, n: S.hvort.length });
    if (S.hist.length > 600) S.hist.shift();
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
    return true;
  }
  if (phase7Analysis(stepChanged)) return true;
  if (S.scenario === 2 && S.wallX != null) {
    const yc = S.u.centroid_window(1, S.wallX, S.H / 2, 0, Math.max(S.W, S.H), 1);
    if (S.wallTrack && t > S.wallTrack.t) {
      S.wallTrack.v = minImage(yc - S.wallTrack.y, S.H) / (t - S.wallTrack.t);
    }
    S.wallTrack = { t, y: yc, v: S.wallTrack ? S.wallTrack.v : NaN };
  }
  if (S.scenario === 1) {
    refreshVortices();
    S.hist.push({ t, ipr: S.u.ipr(), n: S.vort.length });
    if (S.hist.length > 600) S.hist.shift();
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
    return true;
  }
  if (S.scenario === 2) {
    S.hist.push({ t, ipr: S.u.ipr(), n: 0 });
    if (S.hist.length > 600) S.hist.shift();
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
    return true;
  }
  const n = S.u.analyze_solitons();
  S.solCount = n;
  const st = f32view(S.u.soliton_stats_ptr(), n * 12);
  S.sol = [];
  for (let i = 0; i < n; i++) {
    const o = i * 12;
    const id = st[o];
    if (!S.firstSeen.has(id)) S.firstSeen.set(id, t);
    S.sol.push({
      id,
      N: st[o + 1],
      x: st[o + 2],
      y: st[o + 3],
      z: st[o + 4],
      vx: st[o + 5],
      vy: st[o + 6],
      vz: st[o + 7],
      rg: st[o + 8],
      peak: st[o + 9],
      omega: st[o + 10],
      type: st[o + 11],
      age: t - S.firstSeen.get(id),
    });
  }
  if (S.firstSeen.size > 4000) {
    const keep = new Set(S.sol.map((s) => s.id));
    for (const k of S.firstSeen.keys()) if (!keep.has(k)) S.firstSeen.delete(k);
  }
  S.hist.push({ t, ipr: S.u.ipr(), n });
  if (S.hist.length > 600) S.hist.shift();
  S.solVersion++;
  return true;
}

function updateHUD() {
  const u = S.u;
  if (!u) return;
  const curStep = u.time_step();
  const m = u.mass();
  const g = u.g();
  const emax = u.e_max();
  const cap = u.capacity();
  const ipr = S.hist.length ? S.hist[S.hist.length - 1].ipr : u.ipr();
  const iprInf = 1 + 1 / S.nc;
  const ratio = m > 0 ? g * emax / m : Infinity;
  const thalf = ratio > 0 && Number.isFinite(ratio) ? 1e3 * Math.pow(1 / ratio, 2.8) : Infinity;
  const lines = [
    `${S.dim}D  ${S.dim === 3 ? `${S.W}×${S.H}×${S.D}` : `${S.W}×${S.H}`}   ${S.fps.toFixed(0)} FPS   t = ${U.time(curStep)}   ${S.paused ? tr('paused_tag') : ''}`,
    `norma 𝒩 = ${U.norm(u.total_norm())}   E máx = ${fmt(u.max_density(), 3)}   E_cap = ${cap > 0 ? fmt(cap, 1) : tr('no_cap')}   tope activo en ${(100 * u.capacity_activity()).toFixed(1)} % de los pasos`,
    `solitones = ${S.solCount}   IPR = ${fmt(ipr, 2)} (ruido de temperatura infinita: ${iprInf.toFixed(2)})`,
    `m = ${U.energy(m)} (masa ${U.mass(m)})   m* = ${fmt(u.effective_mass(), 3)}   g·E_max/m = ${fmt(ratio, 3)}   vida media orientativa t½ ≈ ${Number.isFinite(thalf) ? U.time(Math.round(thalf)) : '—'} (estimación 2D, modelo base)`,
  ];
  if (S.scenario === 1) {
    const spont = Math.max(0, S.vort.length - S.vortImprinted);
    lines[2] = `vórtices = ${S.vort.length} (imprimidos ${S.vortImprinted}, espontáneos ${spont})   carga topológica total = ${S.vortCharge}`;
    lines.push(`superfluido: ξ = ${U.len(u.healing_length())}   c_s = ${U.vel(u.sound_speed())}   (el sonido hace de "luz" con velocidad c_s)`);
  }
  if (S.scenario === 2) {
    lines[2] = `Dirac 2D: norma = ${fmt(u.total_norm(), 6)}   ⟨x⟩ = ${fmt(u.center_of_mass(0), 2)}   ⟨y⟩ = ${fmt(u.center_of_mass(1), 2)}   ⟨σ⟩ = (${fmt(u.dirac_spin(0), 3)}, ${fmt(u.dirac_spin(1), 3)}, ${fmt(u.dirac_spin(2), 3)})`;
    lines[3] = `m = ${U.energy(m)} (masa ${U.mass(m)})   c = 1 celda/paso   ω(k = 0) = m`;
    lines[1] = 'paquetes de norma 1 (una partícula cada uno)';
  }
  const hm = S.scenario === 6 ? 0 : u.higgs_mode();
  if (hm !== 0) {
    const ms = u.higgs_masses();
    const ge = u.higgs_gauss_residuals();
    lines[1] = `Higgs ${['', 'abeliano U(1)', 'electrodébil SU(2)×U(1)', "adjunto SU(2) ('t Hooft–Polyakov)"][hm]}: la materia está en pausa   energía = ${fmt(u.higgs_energy(), 4)}   residuo de Gauss = ${ge[0].toExponential(2)}${hm === 2 ? ` (SU(2)), ${ge[1].toExponential(2)} (U(1))` : ''}`;
    if (hm === 1) {
      const r = ms[1] / ms[0];
      const reg = Math.abs(r - 1) < 0.02 ? 'punto de Bogomolny' : r < 1 ? 'tipo I' : 'tipo II';
      lines[2] = `m_γ = ${fmt(ms[0], 4)}   m_H = ${fmt(ms[1], 4)}   m_H/m_γ = ${fmt(r, 3)} (${reg})   λ_L = ${U.len(ms[2])}   ξ_H = ${U.len(ms[3])}   vórtices = ${(S.hvort || []).length}`;
    } else if (hm === 2) {
      lines[2] = `M_W = ${fmt(ms[0], 4)}   M_Z = ${fmt(ms[1], 4)}   cos θ_W = M_W/M_Z = ${fmt(ms[2], 4)}   m_H = ${fmt(ms[3], 4)}   el fotón no tiene masa`;
    } else {
      const c = S.W / 2 - 0.5;
      const R = Math.max(4, Math.floor(S.W / 2) - 5);
      const hg = readFinite('s-hg', 0.5, 0.05, 1);
      const mass = (u.higgs_energy_in_sphere(c, c, c, R) + 2 * Math.PI * u.em_kappa() / (hg * hg * R)) / ms[2];
      lines[2] = `m_W = ${fmt(ms[0], 4)}   m_H = ${fmt(ms[1], 4)}   masa (R = ${R}) = ${fmt(mass, 4)} × 4πκv/g   flujo magnético = ${fmt(u.monopole_flux(c, c, c, R), 4)} × 4π/g`;
    }
    lines[3] = `c = √κ = ${fmt(Math.sqrt(u.em_kappa()), 3)}   s = ${u.field_substeps()}   ${$('chk-compact').checked ? 'energía magnética compacta' : 'energía magnética no compacta'}${S.relaxLeft > 0 ? `   relajando (η = 0,02, quedan ${S.relaxLeft} pasos)` : ''}`;
  }
  if (S.scenario === 2 && S.wallX != null) {
    lines.push(`pared en x = ${fmt(S.wallX, 1)}: fracción de la norma a menos de 8 celdas = ${fmt(u.wall_fraction(Math.round(S.wallX), 8), 3)}   velocidad a lo largo de ella = ${fmt(S.wallTrack ? S.wallTrack.v : NaN, 3)} celdas/paso`);
  }
  if (u.em_mode() !== 0 && hm === 0 && S.scenario !== 6) {
    const res = u.gauss_residual();
    const rms = u.em_e_rms();
    let el = `U(1) ${u.em_mode() === 1 ? 'estático' : 'dinámico'}: q = ${fmt(u.em_q(), 4)}   c_γ = ${fmt(Math.sqrt(u.em_kappa()), 3)} c   s = ${u.field_substeps()}   residuo de Gauss = ${res.toExponential(2)}   energía del campo = ${e3(u.em_energy())}   E rms = ${e3(rms)}`;
    if (S.scenario === 2 && S.dim === 2 && u.gauge_group() === 1) {
      const bp = u.dirac_band_population();
      el += `   población de la banda +1 = ${bp < 0 ? '— (A no uniforme)' : fmt(bp, 4)}`;
    }
    if (u.gauge_group() > 1) {
      el = el.replace('U(1)', `SU(${u.gauge_group()})`) + `   energía por enlace = ${e3(u.em_energy() / (S.dim * S.W * S.H * S.D))}`;
    }
    lines.push(el);
    if (curStep !== S.lastEmRmsStep) {
      S.lastEmRmsStep = curStep;
      S.emRmsHist = S.emRmsHist || [];
      S.emRmsHist.push(rms);
      if (S.emRmsHist.length > 30) S.emRmsHist.shift();
    }
  }
  const gmode = u.gravity_mode();
  if (gmode !== 0) {
    const ge = u.gravity_gamma();
    const dphi = u.gravity_phi_range();
    let gl = `gravedad ${gmode === 1 ? 'estática' : `onda (c_g = ${fmt(u.gravity_speed(), 2)} c)`}   γ = ${ge.toExponential(2)}   γ·ΔΦ/m = ${fmt(ge * dphi / m, 4)}`;
    if (u.scale_factor() !== 1 || $('chk-exp').checked) {
      gl += `   a(τ) = ${fmt(u.scale_factor(), 3)}   γ_ef·(max Φ − min Φ) = ${fmt(ge * dphi, 4)} rad${u.expansion_stopped() ? ' (expansión detenida)' : ''}`;
    }
    lines.push(gl);
  }
  phase7HUD(lines);
  phase8HUD(lines);
  phase9HUD(lines);
  phase10HUD(lines);
  phase11HUD(lines);

  const hudText = lines.join('\n');
  if (hudText !== S.lastHudText) {
    S.lastHudText = hudText;
    $('hud').textContent = hudText;
  }

  const warn = [];
  if (gmode !== 0 && u.gravity_gamma() * u.gravity_phi_range() / m > 0.05) {
    warn.push(['w-warn', `γ·ΔΦ/m = ${fmt(u.gravity_gamma() * u.gravity_phi_range() / m, 3)} > 0,05: la fase gravitatoria por paso deja de ser pequeña frente a m y el sistema se calienta (§2.6).`]);
  }
  if (gmode !== 0 && u.expansion_stopped()) {
    warn.push(['w-warn', 'La expansión se ha detenido: a llegó a su máximo o γ_ef·(max Φ − min Φ) dejó de ser pequeña frente a m.']);
  }
  if (S.scenario === 0 && ratio > 0.4) {
    warn.push(['w-warn', `Zona de calentamiento: g·E_max/m = ${ratio.toFixed(2)} > 0,4. Los solitones se forman y se funden; con ≳ 0,9 todo vuelve al ruido (§3, punto 1).`]);
  }
  const capRatio = readFinite('s-cap', 20, 0, 60);
  if (capRatio > 0 && capRatio < 15) {
    warn.push(['w-warn', 'Tope demasiado bajo: destruye la emergencia (E_cap/E_max < 15, §2.5).']);
  }
  if (S.dim === 3 && ipr > 5 && S.solCount === 0) {
    warn.push(['w-warn', 'IPR alto sin solitones: en 3D la norma acaba en miles de picos de una celda ("breathers" de larga vida, §3.1). Cuenta solitones, no te fíes del IPR.']);
  }
  if (S.scenario === 0 && ipr > 0 && ipr < iprInf + 0.15 && curStep > 500) {
    warn.push(['w-info', 'El IPR está en el valor de temperatura infinita: el sistema se ha termalizado.']);
  }
  if (S.labRunning) {
    warn.push(['w-info', 'Experimento en curso: α = 0 y sin tope, como en §3.3.']);
  }
  if (S.scenario === 1 && S.vort.length > S.vortImprinted) {
    warn.push(['w-warn', 'Han aparecido vórtices espontáneos: el fondo empieza a "hervir" (resonancia paramétrica de Floquet, §2.7). Fuera de esta ventana el escenario deja de ser un superfluido limpio.']);
  }
  if (u.em_mode() === 2 && S.emRmsHist && S.emRmsHist.length >= 30) {
    const h = S.emRmsHist;
    const r = h[h.length - 1] / Math.max(1e-300, h[0]);
    if (r > 20 && h.every((v, i) => i === 0 || v >= h[i - 1] * 0.98)) {
      warn.push(['w-warn', 'El rms de E crece de forma exponencial: un medio cargado, denso y extenso es inestable a escala de red (resonancia con los fotones de la red, §3.16).']);
    }
  }
  if (u.em_mode() !== 0 && S.scenario === 0 && u.gauge_group() === 1 && hm === 0) {
    warn.push(['w-info', 'En el escenario materia el fotón viaja a c_γ = √κ (0,5·c por defecto), no a c (§1.1).']);
  }
  if (u.gauge_group() > 1 && S.bath && u.field_substeps() === 1) {
    warn.push(['w-warn', 'Baño de gluones con s = 1: el integrador se calienta (otro calentamiento de Floquet, §2.11). Usa s ≥ 2.']);
  }
  if (u.gauge_group() > 1 && S.scenario === 0) {
    warn.push(['w-info', 'Con SU(N) el tope está desactivado: ninguna corriente en los enlaces compensa el reparto (§2.5).']);
  }
  if (u.gauge_group() > 1 && readInt('color-mode', 0, 0, 6) === 5) {
    warn.push(['w-info', 'El color mostrado depende del gauge (se dibuja en el gauge temporal que parte de U = 1); solo |ρ| es invariante (§4.4).']);
  }
  if (hm !== 0) {
    warn.push(['w-info', 'El campo de Higgs se pone a mano (v, λ y los acoplamientos son parámetros, como en el modelo estándar) y la materia queda en pausa mientras está activo (§2.12).']);
  }
  phase8Warnings(warn);
  phase10Warnings(warn);
  phase11Warnings(warn);
  if (S.toast) {
    const level = S.toastLevel === 'w-warn' ? 'w-warn' : 'w-info';
    warn.push([level, S.toast]);
  }

  const warnKey = warn.map(([c, t]) => `${c}:${t}`).join('\0');
  if (warnKey !== S.lastWarnKey) {
    S.lastWarnKey = warnKey;
    const nodes = warn.map(([c, t]) => {
      const div = document.createElement('div');
      div.className = c;
      div.textContent = t;
      return div;
    });
    $('warnings').replaceChildren(...nodes);
  }
}

function resizeDiag() {
  if (!diag) return;
  const r = diag.getBoundingClientRect();
  if (!(r.width > 0 && r.height > 0)) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(300, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (diag.width !== w || diag.height !== h) {
    diag.width = w;
    diag.height = h;
  }
}

function resizeOverlay() {
  if (!overlay) return;
  const r = overlay.getBoundingClientRect();
  if (!(r.width > 0 && r.height > 0)) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(r.width * dpr));
  const h = Math.max(1, Math.round(r.height * dpr));
  if (overlay.width !== w || overlay.height !== h) {
    overlay.width = w;
    overlay.height = h;
  }
}

function drawDiag() {
  if (!S.u || !diag || !dctx) return;
  const r = diag.getBoundingClientRect();
  if (!(r.width > 0 && r.height > 0)) return;
  const W = diag.width;
  const H = diag.height;
  if (!(W > 0 && H > 0)) return;
  const dpr = window.devicePixelRatio || 1;
  dctx.clearRect(0, 0, W, H);
  dctx.font = `${11 * dpr}px system-ui`;
  const pad = 8 * dpr;
  const half = Math.max(10, (W - 3 * pad) / 2);
  const ph = Math.max(10, H - 2 * pad);
  const topBand = 34 * dpr;
  const plotH = Math.max(10, ph - topBand);

  drawAxes(dctx, pad, pad, half, ph, tr('diag_ipr_title'));
  if (S.hist.length > 1) {
    const ipr = S.hist.map((h) => h.ipr);
    const ns = S.hist.map((h) => h.n);
    const imax = Math.max(2, ...ipr) * 1.1;
    const nmax = Math.max(1, ...ns) * 1.1;
    const X = (i) => pad + i / (S.hist.length - 1) * half;
    dctx.strokeStyle = '#6cb6ff';
    dctx.lineWidth = 1.5 * dpr;
    dctx.beginPath();
    ipr.forEach((v, i) => {
      const y = pad + topBand + (1 - v / imax) * plotH;
      if (i) dctx.lineTo(X(i), y);
      else dctx.moveTo(X(i), y);
    });
    dctx.stroke();
    dctx.strokeStyle = '#f0883e';
    dctx.beginPath();
    ns.forEach((v, i) => {
      const y = pad + topBand + (1 - v / nmax) * plotH;
      if (i) dctx.lineTo(X(i), y);
      else dctx.moveTo(X(i), y);
    });
    dctx.stroke();
    const iy = pad + topBand + (1 - (1 + 1 / S.nc) / imax) * plotH;
    dctx.setLineDash([4 * dpr, 4 * dpr]);
    dctx.strokeStyle = '#555';
    dctx.beginPath();
    dctx.moveTo(pad, iy);
    dctx.lineTo(pad + half, iy);
    dctx.stroke();
    dctx.setLineDash([]);
    const iprLbl = tr('ipr_max') + imax.toFixed(1);
    const solLbl = tr('sol_max') + Math.round(nmax / 1.1);
    dctx.fillStyle = '#6cb6ff';
    dctx.fillText(iprLbl, pad + 6 * dpr, pad + 28 * dpr);
    dctx.fillStyle = '#f0883e';
    dctx.fillText(solLbl, pad + 18 * dpr + dctx.measureText(iprLbl).width, pad + 28 * dpr);
  }

  const x1 = 2 * pad + half;
  if (phase11Diag(x1, pad, half, ph)) return;
  if (phase9Diag(x1, pad, half, ph)) return;
  if (S.autoSpec) {
    drawAutoSpec(dctx, x1, pad, half, ph, S.autoSpec);
    return;
  }
  drawAxes(dctx, x1, pad, half, ph, tr('diag_pk_title'));
  const len = S.u.spectrum_len();
  if (len > 1) {
    const sp = f32view(S.u.spectrum_ptr(), len);
    const dk = S.u.spectrum_dk();
    const kmax = len * dk;
    let lmin = Infinity;
    let lmax = -Infinity;
    const logs = [];
    for (let b = 1; b < len; b++) {
      const v = sp[b] > 0 ? Math.log10(sp[b]) : NaN;
      logs.push(v);
      if (Number.isFinite(v)) {
        lmin = Math.min(lmin, v);
        lmax = Math.max(lmax, v);
      }
    }
    if (Number.isFinite(lmin) && kmax > 0) {
      if (lmax - lmin < 1) lmax = lmin + 1;
      dctx.strokeStyle = '#c3e88d';
      dctx.lineWidth = 1.5 * dpr;
      dctx.beginPath();
      let started = false;
      logs.forEach((v, i) => {
        if (!Number.isFinite(v)) return;
        const x = x1 + (i + 1) * dk / kmax * half;
        const y = pad + ph - (v - lmin) / (lmax - lmin) * Math.max(1, ph - 20 * dpr);
        if (started) dctx.lineTo(x, y);
        else { dctx.moveTo(x, y); started = true; }
      });
      dctx.stroke();
    }
    const rho = S.u.total_norm() / (S.W * S.H * S.D);
    const gVal = S.u.g();
    const emax = S.u.e_max();
    if (gVal > 0 && rho > 0 && kmax > 0) {
      const ks = Math.sqrt(2 * S.u.effective_mass() * rho * gVal) / (1 + rho / emax);
      const x = x1 + ks / kmax * half;
      dctx.strokeStyle = '#ff7b72';
      dctx.lineWidth = 1 * dpr;
      dctx.beginPath();
      dctx.moveTo(x, pad + 18 * dpr);
      dctx.lineTo(x, pad + ph);
      dctx.stroke();
      dctx.fillStyle = '#ff7b72';
      dctx.fillText(`k* = ${ks.toFixed(3)}`, x + 4, pad + 30 * dpr);
    }
    dctx.fillStyle = '#8b95a7';
    dctx.fillText(`k (0 … ${kmax.toFixed(2)})`, x1 + half - 90 * dpr, pad + ph - 4 * dpr);
  }
}

function drawOverlay() {
  if (!S.u || !overlay || !octx) return;
  const W = overlay.width;
  const H = overlay.height;
  if (!(W > 0 && H > 0)) return;
  const dpr = window.devicePixelRatio || 1;
  octx.clearRect(0, 0, W, H);
  const sx = W / S.W;
  const sy = H / S.H;
  if (S.inspectId !== null) {
    const s = S.sol.find((o) => o.id === S.inspectId);
    if (s) {
      const rad = Math.max(6, 2 * s.rg + 2);
      octx.strokeStyle = '#ffffff';
      octx.lineWidth = 2 * dpr;
      octx.beginPath();
      octx.ellipse((s.x + 0.5) * sx, (s.y + 0.5) * sy, rad * sx, rad * sy, 0, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
  if (S.u.em_mode() !== 0 && S.u.em_markers_len() > 0) {
    const nm = S.u.em_markers_len();
    const mk = f32view(S.u.em_markers_ptr(), 3 * nm);
    for (let k = 0; k < nm; k++) {
      const x = mk[3 * k];
      const y = mk[3 * k + 1];
      const t = mk[3 * k + 2];
      octx.lineWidth = 2 * dpr;
      octx.strokeStyle = Math.abs(t) === 2 ? (t > 0 ? '#ff7b72' : '#6cb6ff') : (t > 0 ? '#f2cc60' : '#8b95a7');
      octx.beginPath();
      octx.arc(x * sx, y * sy, 6 * dpr, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
  if (S.u.higgs_mode() === 1 && S.hvort) {
    for (const [x, y, q] of S.hvort) {
      octx.lineWidth = 2 * dpr;
      octx.strokeStyle = q > 0 ? '#ffffff' : '#000000';
      octx.beginPath();
      octx.arc(x * sx, y * sy, 5 * dpr, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
  if (S.scenario === 1) {
    for (const [x, y, q] of S.vort) {
      octx.lineWidth = 2 * dpr;
      octx.strokeStyle = q > 0 ? '#ffffff' : '#000000';
      octx.beginPath();
      octx.arc(x * sx, y * sy, 5 * dpr, 0, 2 * Math.PI);
      octx.stroke();
    }
  }
  phase7Overlay(sx, sy, dpr);
  phase11Overlay(sx, sy, dpr);
  if (S.shiftDrag) {
    const d = S.shiftDrag;
    octx.strokeStyle = '#f2cc60';
    octx.lineWidth = 2 * dpr;
    octx.beginPath();
    octx.moveTo(d.x0 * sx, d.y0 * sy);
    octx.lineTo(d.x1 * sx, d.y1 * sy);
    octx.stroke();
  }
}

// ---------------------------------------------------------------- particle inspector & population table
function updateInspector() {
  const el = $('insp-body');
  if (!el || S.inspectId === null || !S.u) return;
  const s = S.sol.find((o) => o.id === S.inspectId);
  if (!s) {
    const span = document.createElement('span');
    span.className = 'hint';
    span.textContent = tr('insp_missing', S.inspectId);
    el.replaceChildren(span);
    return;
  }
  const v = Math.hypot(s.vx, s.vy, s.vz);
  const cap = S.u.capacity();
  const types = tr('sol_types');
  const rows = [
    [tr('insp_id'), String(Math.round(s.id))],
    [tr('insp_mass'), U.norm(s.N)],
    [tr('insp_pos'), `(${s.x.toFixed(1)}, ${s.y.toFixed(1)}${S.dim === 3 ? ', ' + s.z.toFixed(1) : ''}) ${tr('units_cells')}`],
    [tr('insp_vel'), U.vel(v)],
    [tr('insp_rg'), U.len(s.rg)],
    [tr('insp_peak'), `${fmt(s.peak, 3)} ${cap > 0 ? `(E_cap = ${fmt(cap, 1)})` : `(${tr('no_cap')})`}`],
    [tr('insp_omega'), Number.isFinite(s.omega) ? U.energy(s.omega) + (S.units === 'lattice' ? ` = ħω ${fmt(s.omega, 4)} E_P = ${(s.omega * PL.EP_GeV).toExponential(3)} GeV` : '') : '—'],
    [tr('insp_type'), types[s.type] ?? '—'],
    [tr('insp_age'), U.time(s.age)],
  ];
  const kv = document.createElement('div');
  kv.className = 'kv';
  for (const [label, val] of rows) {
    const dk = document.createElement('div');
    dk.textContent = label;
    const dv = document.createElement('div');
    dv.textContent = val;
    kv.append(dk, dv);
  }
  el.replaceChildren(kv);
}

function updatePopulation(force = false) {
  const table = $('pop-table');
  if (!table) return;
  const lang = getLang();
  const cols = tr('pop_cols').filter((c) => S.dim === 3 || c[0] !== 'z');
  const headSig = `${S.dim}|${S.sortKey}|${S.sortDir}|${lang}`;
  if (force || headSig !== S.popHeadSig) {
    S.popHeadSig = headSig;
    const thead = table.querySelector('thead');
    const trEl = document.createElement('tr');
    for (const [k, label] of cols) {
      const th = document.createElement('th');
      const isSorted = S.sortKey === k;
      th.setAttribute('aria-sort', isSorted ? (S.sortDir > 0 ? 'ascending' : 'descending') : 'none');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sort-btn';
      btn.dataset.k = k;
      btn.textContent = `${label}${isSorted ? (S.sortDir > 0 ? ' ▲' : ' ▼') : ''}`;
      th.append(btn);
      trEl.append(th);
    }
    thead.replaceChildren(trEl);
  }

  const popSig = `${S.solVersion}|${S.dim}|${S.sortKey}|${S.sortDir}|${S.units}|${lang}`;
  if (!force && popSig === S.popSig) return;
  S.popSig = popSig;

  const types = tr('sol_types');
  const rows = S.sol.map((s) => ({ ...s, v: Math.hypot(s.vx, s.vy, s.vz) }));
  rows.sort((a, b) => S.sortDir * ((a[S.sortKey] ?? 0) - (b[S.sortKey] ?? 0)));
  const frag = document.createDocumentFragment();
  for (const s of rows.slice(0, 200)) {
    const trEl = document.createElement('tr');
    for (const [k] of cols) {
      const td = document.createElement('td');
      let v = s[k];
      if (k === 'type') v = types[v] ?? '—';
      else if (k === 'id' || k === 'age') v = String(Math.round(v));
      else v = fmt(v, k === 'N' ? 1 : 3);
      td.textContent = String(v);
      trEl.append(td);
    }
    frag.append(trEl);
  }
  table.querySelector('tbody').replaceChildren(frag);
  $('pop-count').textContent = `(${S.sol.length})`;
  drawHistogram($('hist'), S.sol);
}

// ---------------------------------------------------------------- main animation loop (H-3, H-4)
function frame(now) {
  S.rafId = null;
  if (S.crashed) return;
  try {
    if (!S.u) return;
    const dt = now - S.lastT;
    S.lastT = now;
    if (dt >= 0 && dt < 2000) {
      S.fpsAcc += dt;
      S.fpsFrames++;
      if (S.fpsAcc > 500) {
        S.fps = 1000 * S.fpsFrames / S.fpsAcc;
        S.fpsAcc = 0;
        S.fpsFrames = 0;
      }
    }

    let advanced = false;
    if (!isBusy()) {
      if (applyPointer()) markDirty();
      if (!S.paused) {
        S.u.step_n(S.spf);
        advanced = true;
        if (S.relaxLeft > 0) {
          S.relaxLeft -= S.spf;
          if (S.relaxLeft <= 0) {
            S.relaxLeft = 0;
            S.u.set_relaxation(0);
          }
        }
      }
      phase7Frame(advanced);
      phase9Frame();
    }

    if (advanced || S.dirty) {
      S.u.render_rgba();
      ensureViews();
      vctx.putImageData(S.imageData, 0, 0);
      drawOverlay();
      S.dirty = false;
    }

    S.frame++;
    const every = isBusy() ? 60 : 10;
    if (S.frame % every === 0) {
      const changed = refreshAnalysis();
      updateHUD();
      if (changed) updateInspector();
    }
    if (S.frame % (3 * every) === 0) {
      const step = S.u.time_step();
      if (step !== S.lastDiagStep || S.diagDirty) {
        S.u.compute_power_spectrum();
        drawDiag();
        S.lastDiagStep = step;
        S.diagDirty = false;
      }
      updatePopulation();
    }
  } catch (err) {
    S.crashed = true;
    S.paused = true;
    if (S.rafId !== null) {
      cancelAnimationFrame(S.rafId);
      S.rafId = null;
    }
    console.error('Simulation frame error:', err);
    showFatalBanner(err);
    return;
  }

  if (!S.crashed && !document.hidden) {
    S.rafId = requestAnimationFrame(frame);
  }
}

document.addEventListener('visibilitychange', () => {
  if (document.hidden) {
    if (S.rafId !== null) {
      cancelAnimationFrame(S.rafId);
      S.rafId = null;
    }
  } else if (!S.crashed && S.u && S.rafId === null) {
    S.lastT = performance.now();
    S.fpsAcc = 0;
    S.fpsFrames = 0;
    markDirty();
    S.rafId = requestAnimationFrame(frame);
  }
});

// ---------------------------------------------------------------- experiments registry & UI
const EXP = [];
let expFilter = 'all';
const EXP_GROUPS = {
  research: new Set([128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139]),
  lorentz: new Set([109, 117, 119, 121, 126, 127, 129, 131, 134, 137]),
  gravity: new Set([7, 8, 9, 10, 11, 12, 49, 50, 52, 62, 77, 101, 102, 103, 104, 105, 106, 107, 118, 124, 125, 130, 132, 135, 138]),
  qft: new Set([81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 110, 111, 112, 114, 115, 116, 122, 123, 128, 133, 136, 139, 140]),
};

function addExperiment(def) {
  EXP.push(def);
}

function applyExperimentFilter() {
  const q = ($('exp-search')?.value || '').trim().toLowerCase();
  let shown = 0;
  for (const e of EXP) {
    const card = $('exp-' + e.id);
    if (!card) continue;
    const inGroup = expFilter === 'all' || (EXP_GROUPS[expFilter] && EXP_GROUPS[expFilter].has(e.id));
    const en = EXP_EN[e.id];
    const hay = `${e.id} ${e.title} ${e.desc} ${en ? en.title + ' ' + en.desc : ''}`.toLowerCase();
    const inSearch = !q || hay.includes(q);
    const vis = inGroup && inSearch;
    card.hidden = !vis;
    if (vis) shown++;
  }
  const countEl = $('exp-count');
  if (countEl) countEl.textContent = tr('showing', shown, EXP.length);
}

function setExperimentFilter(name) {
  expFilter = name;
  setSegActive(document.querySelectorAll('#exp-toolbar .filter-btn'), (b) => b.dataset.filter === name);
  applyExperimentFilter();
}

function renderExperiments() {
  const container = $('exps');
  if (!container) return;
  const frag = document.createDocumentFragment();
  for (const e of EXP) {
    const card = document.createElement('div');
    card.className = 'exp';
    card.id = `exp-${e.id}`;

    const h4 = document.createElement('h4');
    h4.textContent = `${e.id}. ${e.title}`;

    const desc = document.createElement('div');
    desc.className = 'desc';
    setSafeRichText(desc, e.desc);

    const row = document.createElement('div');
    row.className = 'row';
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.dataset.exp = String(e.id);
    btn.className = 'primary';
    btn.textContent = tr('exp_run');
    btn.addEventListener('click', () => runExperiment(e.id));
    const st = document.createElement('span');
    st.className = 'hint';
    st.id = `exp-st-${e.id}`;
    row.append(btn, st);

    const pr = document.createElement('progress');
    pr.className = 'progress';
    pr.id = `exp-pr-${e.id}`;
    pr.value = 0;
    pr.max = 100;

    const res = document.createElement('div');
    res.className = 'res';
    res.id = `exp-res-${e.id}`;

    card.append(h4, desc, row, pr, res);
    frag.append(card);
  }
  container.replaceChildren(frag);
}

function renderResult(container, out) {
  const table = document.createElement('table');
  const thead = document.createElement('thead');
  const htr = document.createElement('tr');
  for (const hKey of ['th_qty', 'th_pred', 'th_meas', 'th_verdict']) {
    const th = document.createElement('th');
    th.textContent = tr(hKey);
    htr.append(th);
  }
  thead.append(htr);

  const tbody = document.createElement('tbody');
  for (const r of out.rows || []) {
    const trEl = document.createElement('tr');
    for (const val of [r.label, r.pred, r.meas]) {
      const td = document.createElement('td');
      td.textContent = String(val ?? '—');
      trEl.append(td);
    }
    const vtd = document.createElement('td');
    const span = document.createElement('span');
    if (r.ok === null || r.ok === undefined) {
      span.className = 'na';
      span.textContent = tr('verdict_na');
    } else if (r.ok) {
      span.className = 'ok';
      span.textContent = tr('verdict_ok');
    } else {
      span.className = 'ko';
      span.textContent = tr('verdict_ko');
    }
    vtd.append(span);
    trEl.append(vtd);
    tbody.append(trEl);
  }
  table.append(thead, tbody);

  const frag = document.createDocumentFragment();
  frag.append(table);

  if (out.plot) {
    const canvas = document.createElement('canvas');
    canvas.className = 'plot';
    canvas.id = `plot-${out.id}`;
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', tr('plot_aria', out.id));
    frag.append(canvas);
  }
  if (out.note) {
    const note = document.createElement('div');
    note.className = 'hint mt-4';
    setSafeRichText(note, out.note);
    frag.append(note);
  }
  container.replaceChildren(frag);
}

async function runExperiment(id) {
  if (!S.u || S.crashed || isBusy()) return;
  const e = EXP.find((x) => x.id === id);
  if (!e) return;
  S.labRunning = true;
  S.activeExpId = id;
  S.cancelRequested = false;
  setBusy(true, 'exp');

  const st = $('exp-st-' + id);
  const pr = $('exp-pr-' + id);
  const res = $('exp-res-' + id);
  res.replaceChildren();
  pr.value = 0;
  st.textContent = tr('exp_running');

  const ctx = {
    progress(f, text) {
      if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      pr.value = Math.min(100, Math.max(0, 100 * f));
      if (text) st.textContent = text;
    },
    universe(grid) {
      if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      createUniverse(grid);
      S.u.set_neighbor_coupling(0);
      S.u.set_capacity(0);
      sliderSet('s-alpha', 0);
      sliderSet('s-cap', 0);
      return S.u;
    },
    async run(n, per = 8, each) {
      let done = 0;
      let k = per;
      if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      while (done < n) {
        if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
        const t0 = performance.now();
        const kk = Math.min(k, n - done);
        for (let i = 0; i < kk; i++) {
          S.u.step();
          done++;
          if (each) each(done);
        }
        const dt = performance.now() - t0;
        if (dt > 0) k = Math.max(1, Math.min(4 * per + 64, Math.round(kk * 40 / dt)));
        await nextFrame();
        if (S.cancelRequested) throw new CancelledError(tr('cancelled_msg'));
      }
    },
  };

  try {
    const out = await e.run(ctx);
    S.lastExpResults.set(id, out);
    renderResult(res, out);
    st.textContent = tr('exp_done');
    pr.value = 100;
    if (out.plot) drawPlot($('plot-' + id), out.plot);
  } catch (err) {
    if (err instanceof CancelledError) {
      st.textContent = tr('exp_cancelled');
      pr.value = 0;
    } else {
      console.error(err);
      st.textContent = `${tr('exp_error')} ${err && err.message ? err.message : err}`;
    }
  } finally {
    S.labRunning = false;
    S.activeExpId = null;
    resetPlLabBuffers();
    setBusy(false);
  }
}

// ---------------------------------------------------------------- language switching (L-2, H-6)
function updatePauseLabel() {
  const b = $('btn-pause');
  if (!b) return;
  b.textContent = S.paused ? tr('resume') : tr('pause');
}

function applyLang(lang) {
  const cur = setLangState(lang);
  document.documentElement.lang = cur;
  setSegActive(document.querySelectorAll('#lang-seg button'), (b) => b.dataset.lang === cur);
  document.querySelectorAll('[data-i18n]').forEach((el) => {
    if (!el.dataset.es) el.dataset.es = el.textContent;
    const k = el.dataset.i18n;
    el.textContent = (cur === 'en' && I18N_EN[k]) ? I18N_EN[k] : el.dataset.es;
  });
  setSafeRichText($('header-subtitle'), HEADER_SUB_TEXT[cur]);
  updateSeedPlaceholder();
  if ($('exp-search')) $('exp-search').placeholder = tr('exp_search');
  updatePauseLabel();
  unitsHint();
  for (const e of EXP) {
    const card = $('exp-' + e.id);
    if (!card) continue;
    const en = EXP_EN[e.id];
    const h4 = card.querySelector('h4');
    const desc = card.querySelector('.desc');
    const btn = card.querySelector('button[data-exp]');
    if (h4) h4.textContent = `${e.id}. ${(cur === 'en' && en) ? en.title : e.title}`;
    if (desc) setSafeRichText(desc, (cur === 'en' && en) ? en.desc : e.desc);
    if (btn) btn.textContent = tr('exp_run');
    const prev = S.lastExpResults.get(e.id);
    const resEl = $('exp-res-' + e.id);
    if (prev && resEl) {
      renderResult(resEl, prev);
      if (prev.plot) drawPlot($('plot-' + e.id), prev.plot);
    }
  }
  if ($('en-legacy-note')) $('en-legacy-note').hidden = cur !== 'en';
  applyExperimentFilter();
  if (S.u) {
    S.lastHudText = '';
    updateHUD();
    updateInspector();
    updatePopulation(true);
    drawDiag();
  }
}

// ---------------------------------------------------------------- pre-boot UI bindings (safe before WASM init, H-6)
function bindPreBootUI() {
  initSliderDisplays();

  // Populate Pair Lab node selector
  const plNode = $('pl-node');
  if (plNode && plNode.options.length === 0) {
    const frag = document.createDocumentFragment();
    for (let n = 0; n < 64; n++) {
      const o = document.createElement('option');
      o.value = String(n);
      o.textContent = `${nodeLabel(n)} · cuasi-energía ${nodeOdd(n) ? 'π' : '0'}`;
      frag.append(o);
    }
    plNode.append(frag);
  }
  plUI();
  analogUI();

  document.querySelectorAll('#lang-seg button').forEach((b) => {
    b.addEventListener('click', () => applyLang(b.dataset.lang));
  });
  document.querySelectorAll('#exp-toolbar .filter-btn').forEach((b) => {
    b.addEventListener('click', () => setExperimentFilter(b.dataset.filter));
  });
  if ($('exp-search')) $('exp-search').addEventListener('input', applyExperimentFilter);
  if ($('btn-jump-research')) {
    $('btn-jump-research').addEventListener('click', () => {
      const labDet = document.querySelector('#lab > details');
      if (labDet) labDet.open = true;
      setExperimentFilter('research');
      const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
      $('exp-toolbar').scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth', block: 'start' });
    });
  }

  // Cancellation buttons (H-1)
  if ($('btn-exp-cancel')) $('btn-exp-cancel').addEventListener('click', cancelActiveWork);
  if ($('btn-pl-stop')) $('btn-pl-stop').addEventListener('click', cancelActiveWork);

  // Pair Lab & Analog Lab pure UI toggles
  $('pl-proc').addEventListener('change', plUI);
  $('an-setup').addEventListener('change', analogUI);
  $('fl-n').addEventListener('change', (e) => {
    const n = parseInt(e.target.value, 10);
    if (n === 2) { $('fl-m').value = '0.10, 0.16'; $('fl-a').value = '0.6'; }
    if (n === 3) { $('fl-m').value = '0.10, 0.13, 0.20'; $('fl-a').value = '0.58, 0.78, 0.40'; }
  });
  const plWalkBtns = $('pl-walk').querySelectorAll('button');
  for (const b of plWalkBtns) {
    b.addEventListener('click', () => {
      if (isBusy()) return;
      S.plWalk = parseInt(b.dataset.w, 10);
      setSegActive(plWalkBtns, (x) => x === b);
    });
  }

  // Delegated click handler on population table header (H-4, M-1)
  const popThead = $('pop-table')?.querySelector('thead');
  if (popThead) {
    popThead.addEventListener('click', (ev) => {
      const btn = ev.target.closest('button[data-k]');
      if (!btn) return;
      const k = btn.dataset.k;
      if (S.sortKey === k) S.sortDir *= -1;
      else { S.sortKey = k; S.sortDir = -1; }
      updatePopulation(true);
    });
  }

  // Register and render all 140 experiments immediately so filters/search/language work pre-boot
  registerExperiments({
    Universe,
    getWasm: () => wasm,
    S,
    addExperiment,
    sliderSet,
    scenarioUniverse,
    f32view,
    f64view,
    applyGroupUI,
    plLab,
    runInWorker,
    analogConfigure,
    setGravUI,
    SM_SPECIES,
    nodeLabel,
    nodeOdd,
    schPred,
    higgsPred,
    wPred,
    zPred,
    resWindow,
    decayRate,
    decayPred,
    colourDir,
    cubicInv,
    shellPower,
    resonantShells,
    yieldFrame,
  });
  renderExperiments();
  applyLang(getLang());
}

// ---------------------------------------------------------------- post-boot simulation controls (H-6)
function bindSimulationControls() {
  for (const [id, fn, digits, mutates] of SLIDER_SPECS) {
    bindSlider(id, fn, digits, mutates);
  }

  const gravSlider = $('s-gamma-g');
  const gravOut = $('o-gamma-g');
  gravSlider.addEventListener('input', (e) => {
    if (e.isTrusted && (isBusy() || S.crashed)) return;
    gravOut.textContent = gravGamma().toExponential(1);
    applyGravity();
  });

  // EM controls
  $('em-mode').addEventListener('change', () => { if (!S.u || S.crashed || isBusy()) return; applyEM(); });
  $('btn-tube').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { showToast('Activa primero el campo (estático o dinámico).', 'w-warn'); return; }
    S.place = 'tube';
    showToast('Haz clic en la plaqueta del tubo de flujo (el compensador −Φ se pone media malla más abajo).');
  });
  $('btn-charge').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { showToast('Activa primero el campo.', 'w-warn'); return; }
    S.place = 'charge';
    showToast('Haz clic donde quieras la carga externa fija.');
  });
  $('btn-bfield').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { $('em-mode').value = '1'; applyEM(); }
    S.u.set_uniform_magnetic_field(readInt('nflux', 16, -64, 64));
    markDirty();
  });
  $('btn-efield').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { $('em-mode').value = '1'; applyEM(); }
    const q = readFinite('s-q', 1, 0, 2) || 1;
    S.u.set_uniform_electric_field(readFinite('s-qe', 0.005, 0, 0.04) / q, 0, 0);
    markDirty();
  });
  $('btn-clear-em').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.clear_em();
    markDirty();
  });
  $('gauge-group').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    const n = readInt('gauge-group', 1, 1, 3);
    if (S.dim === 3 && n > 1 && S.W > 48) {
      createUniverse('3d-32');
      $('grid').value = '3d-32';
      $('gauge-group').value = String(n);
      showToast('Con SU(N) en 3D la malla baja a 32³ (memoria, §4.2).');
    }
    S.u.set_gauge_group(n);
    if (n === 1) { emDefaults(); applyCap(); }
    applyGroupUI();
    seedSoup();
  });
  $('dirac-colour').addEventListener('change', () => {
    if (!S.u || S.crashed || isBusy()) return;
    const n = readInt('dirac-colour', 1, 1, 3);
    if (S.dim === 3 && n > 1 && S.W > 32) {
      createUniverse('3d-32');
      $('grid').value = '3d-32';
      applyScenario(2);
      $('dirac-colour').value = String(n);
      showToast('Con SU(N) los quarks en 3D usan 32³ como máximo (§2.16).');
    }
    S.u.set_dirac_colour(n);
    if (n === 1) emDefaults();
    applyGroupUI();
    if (S.dim === 3) {
      colourOptions(n);
      spinorInject(S.W / 2, S.H / 2, S.D / 2, 0.3, 0, 0);
    } else if (n > 1) {
      S.u.inject_dirac_colour_packet(S.W / 2, S.H / 2, 12, 0.3, 0, 0);
    } else {
      S.u.inject_dirac_packet(S.W / 2, S.H / 2, 12, 0.3, 0, 1);
    }
    markDirty();
  });
  $('btn-quark').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { $('em-mode').value = '2'; applyEM(); }
    S.place = 'quark';
    showToast('Haz clic donde quieras el quark estático.');
  });
  $('btn-gpulse').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { $('em-mode').value = '2'; applyEM(); }
    const maxGen = S.ncol === 2 ? 3 : 8;
    S.u.inject_gluon_pulse(Math.round(S.W / 4), readInt('gcomp', 1, 1, maxGen) - 1, readFinite('gamp', 0.5, -10, 10), 8);
    markDirty();
  });
  $('btn-gbath').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { $('em-mode').value = '2'; applyEM(); }
    S.u.seed_gluon_bath(readFinite('bamp', 0.3, 0, 10), (Math.random() * 2 ** 31) >>> 0);
    S.bath = true;
    markDirty();
  });
  $('btn-ctube').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { $('em-mode').value = '1'; applyEM(); }
    S.place = 'ctube';
    showToast('Haz clic en la plaqueta del tubo de color.');
  });

  // Higgs controls
  $('higgs-mode').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    const m = parseInt(e.target.value, 10);
    higgsDefaults(m);
    applyHiggs(m);
  });
  $('chk-compact').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.set_compact_magnetic_energy(e.target.checked);
    markDirty();
  });
  $('btn-hflux').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (!$('chk-compact').checked) {
      $('chk-compact').checked = true;
      S.u.set_compact_magnetic_energy(true);
      showToast('Activada la energía compacta: el flujo neto en el toro la necesita.');
    }
    S.u.set_uniform_flux(readInt('hnflux', 1, -32, 32));
    markDirty();
  });
  $('btn-mpair').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if ($('chk-compact').checked) {
      $('chk-compact').checked = false;
      S.u.set_compact_magnetic_energy(false);
    }
    const maxD = Math.min(256, Math.max(2, S.D - 2));
    const d = readInt('mpd', 16, 2, maxD);
    S.u.add_monopole_pair(Math.floor(S.W / 2), Math.floor(S.H / 2), Math.floor(S.D / 2 - d / 2), d);
    markDirty();
    showToast('Dos monopolos externos ±2π/q unidos por una cuerda de Dirac (invisible para el Higgs). Relaja para ver el tubo.');
  });
  $('btn-hedgehog').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    const c = S.W / 2 - 0.5;
    S.u.seed_thooft_polyakov(c, c, c);
    markDirty();
    showToast('Erizo con una capa de borde congelada en los campos asintóticos. Relaja ~300 pasos.');
  });
  $('btn-relax').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    const steps = readInt('relaxn', 3000, 1, 1000000);
    $('relaxn').value = String(steps);
    S.u.set_relaxation(0.02);
    S.relaxLeft = steps;
    markDirty();
  });

  // Domain walls & Yukawa
  $('mass-mode').addEventListener('change', () => { if (!S.u || S.crashed || isBusy()) return; applyYukawa(); });
  $('btn-walls').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    $('mass-mode').value = '0';
    S.u.set_yukawa(0, 0, 1, 0.3);
    S.u.set_domain_walls(readFinite('s-wm', 0.3, 0.05, 0.8));
    S.wallX = S.W / 2;
    $('color-mode').value = '3';
    S.u.set_render_mode(3);
    markDirty();
  });
  $('btn-kinks').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if ($('mass-mode').value === '0') $('mass-mode').value = '2';
    applyYukawa();
    S.u.seed_higgs_kinks(Math.round(S.W / 4), Math.round(3 * S.W / 4), readFinite('s-kv', 0, 0, 0.6));
    S.wallX = Math.round(3 * S.W / 4);
    $('color-mode').value = '3';
    S.u.set_render_mode(3);
    markDirty();
  });
  $('btn-wpacket').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.clear();
    const x = S.wallX ?? S.W / 2;
    S.u.inject_wall_packet(Math.round(x), S.H / 2, 8, 0);
    S.wallTrack = null;
    resetHistory();
  });

  // Gravity controls
  $('grav-mode').addEventListener('change', () => { if (!S.u || S.crashed || isBusy()) return; applyGravity(); });
  $('chk-exp').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (e.target.checked) {
      if (readInt('grav-mode', 0, 0, 2) !== 1) {
        e.target.checked = false;
        showToast('La expansión necesita la gravedad estática.', 'w-warn');
        return;
      }
      S.u.set_expansion(true, readFinite('amax', 10, 1.5, 100));
    } else {
      S.u.set_expansion(false, 10);
    }
    markDirty();
  });

  // Main simulation controls
  $('grid').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    const sc = S.scenario;
    createUniverse(e.target.value);
    if (sc === 0) seedSoup();
    else if (!applyScenario(sc, true)) seedSoup();
  });
  $('scenario').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    applyScenario(parseInt(e.target.value, 10));
  });
  $('btn-vpair').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 1) return;
    const d = readFinite('s-vd', 40, 6, 96);
    S.u.seed_uniform_background(0.5, 1e-3, (Math.random() * 2 ** 31) >>> 0);
    S.u.imprint_vortex(S.W / 2 - d / 2, S.H / 2, 1);
    S.u.imprint_vortex(S.W / 2 + d / 2, S.H / 2, -1);
    resetHistory();
  });
  $('btn-vquad').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 1) return;
    const d = readFinite('s-vd', 40, 6, 96) / 2;
    const cx = S.W / 2;
    const cy = S.H / 2;
    S.u.seed_uniform_background(0.5, 1e-3, (Math.random() * 2 ** 31) >>> 0);
    S.u.imprint_vortex(cx - d, cy - d, 1);
    S.u.imprint_vortex(cx + d, cy - d, -1);
    S.u.imprint_vortex(cx + d, cy + d, 1);
    S.u.imprint_vortex(cx - d, cy + d, -1);
    resetHistory();
  });
  $('btn-vbg').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 1) return;
    S.u.seed_uniform_background(0.5, 1e-3, (Math.random() * 2 ** 31) >>> 0);
    resetHistory();
  });
  $('btn-soup').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; seedSoup(); });
  $('btn-pause').addEventListener('click', () => {
    if (!S.u || S.crashed) return;
    S.paused = !S.paused;
    updatePauseLabel();
    updateHUD();
    markDirty();
  });
  $('btn-step').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.paused = true;
    updatePauseLabel();
    S.u.step();
    markDirty();
  });
  $('btn-clear').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; S.u.clear(); resetHistory(); });
  $('btn-clear-bar').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; S.u.clear_barriers(); markDirty(); });
  $('btn-col-in').addEventListener('click', () => collision(0));
  $('btn-col-anti').addEventListener('click', () => collision(Math.PI));
  $('color-mode').addEventListener('change', (e) => {
    if (!S.u || S.crashed) return;
    S.u.set_render_mode(parseInt(e.target.value, 10));
    markDirty();
  });
  $('units').addEventListener('change', (e) => {
    S.units = e.target.value;
    unitsHint();
    if (S.u) {
      S.lastHudText = '';
      updateHUD();
      updateInspector();
      updatePopulation(true);
    }
  });
  const toolBtns = $('tool-seg').querySelectorAll('button');
  for (const b of toolBtns) {
    b.addEventListener('click', () => {
      S.tool = b.dataset.tool;
      setSegActive(toolBtns, (x) => x === b);
    });
  }
  const viewBtns = $('view-seg').querySelectorAll('button');
  for (const b of viewBtns) {
    b.addEventListener('click', () => {
      if (!S.u || S.crashed) return;
      S.view = parseInt(b.dataset.view, 10);
      setSegActive(viewBtns, (x) => x === b);
      S.u.set_view(S.view, S.slice);
      autoGamma();
      markDirty();
    });
  }
  $('s-slice').addEventListener('input', (e) => {
    if (!S.u || S.crashed) return;
    S.slice = parseInt(e.target.value, 10);
    $('o-slice').textContent = String(S.slice);
    S.u.set_view(S.view, S.slice);
    markDirty();
  });

  // Phase 7 controls
  const orderBtns = $('order-seg').querySelectorAll('button');
  for (const b of orderBtns) {
    b.addEventListener('click', () => {
      if (!S.u || S.crashed || isBusy()) return;
      setSegActive(orderBtns, (x) => x === b);
      S.u.set_dirac_order(b.dataset.order === '1');
      markDirty();
    });
  }
  $('btn-string').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.set_dirac_order(true);
    setSegActive(orderBtns, (x) => x.dataset.order === '1');
    S.u.set_higgs_string(readInt('str-n', 1, -2, 2), readFinite('s-sm0', 0.6, 0.1, 1), readFinite('s-sxi', 1.5, 0.5, 4));
    S.u.clear();
    S.stringOn = true;
    markDirty();
    showToast('Cuerda creada con el orden fijo (hace falta para que sea quiral). Inyecta un paquete en cada núcleo.');
  });
  $('btn-nostring').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.set_higgs_string(0, 0, 1);
    S.stringOn = false;
    markDirty();
  });
  $('btn-spk0').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; S.u.inject_string_packet(0, S.D / 2, 8, 2.5); markDirty(); });
  $('btn-spk1').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; S.u.inject_string_packet(1, S.D / 2, 8, 2.5); markDirty(); });
  $('weyl-var').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.set_weyl_variant(parseInt(e.target.value, 10));
    weylWarning();
    markDirty();
  });
  $('btn-wb').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    $('em-mode').value = '1';
    sliderSet('s-q', 1);
    applyEM();
    S.u.set_uniform_magnetic_field(2);
    markDirty();
    showToast('B uniforme de 2 cuantos de flujo (U(1) estático, q = 1).');
  });
  $('btn-wspec').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.start_autocorrelation((Math.random() * 2 ** 31) >>> 0);
    S.autoCollect = 4096;
    S.autoSpec = null;
    sliderSet('s-spf', 16);
    showToast('Acumulando c(t) = ⟨ψ₀|ψ(t)⟩ durante 4096 pasos con un estado aleatorio; el espectro aparece en el panel de diagnóstico.');
  });
  $('nord-kind').addEventListener('change', () => { if (!S.u || S.crashed || isBusy()) return; applyNordstrom(); });
  $('btn-lmass').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.set_light_index(readFinite('s-lgm', 2, 0, 4), 0.357 * S.W, 0.325 * S.H, 4);
    markDirty();
  });
  $('btn-lunif').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; S.u.set_light_index(0, 0, 0, 4); markDirty(); });
  $('btn-lpx').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.clear();
    S.u.inject_light_packet(40, S.H / 2, 10, 20, readFinite('s-lq', 0.4, 0.1, 0.5));
    S.lightTraj = [];
    markDirty();
  });
  $('btn-lpy').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.clear();
    S.u.inject_light_packet_y(S.W / 2, 40, 16, readFinite('s-lq', 0.4, 0.1, 0.5));
    S.lightTraj = [];
    markDirty();
  });
  $('btn-lexp').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.clear();
    S.u.inject_light_packet(S.W / 2, S.H / 2, 16, 16, 0.3);
    S.u.set_light_metric_t(1, 2, 200 / (2 ** 1.5 - 1));
    S.lightTraj = [];
    markDirty();
  });
  $('btn-lgw').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.set_light_metric_t(2, readFinite('lgw-h', 0.05, -0.5, 0.5), readFinite('lgw-p', 120, 4, 10000));
    markDirty();
  });
  $('btn-kap').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; applyKaplan(); S.u.inject_kaplan_packet(0, 4); markDirty(); });
  $('btn-kpa').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; applyKaplan(); S.u.inject_kaplan_packet(0, 4); markDirty(); });
  $('btn-kpb').addEventListener('click', () => { if (!S.u || S.crashed || isBusy()) return; applyKaplan(); S.u.inject_kaplan_packet(1, 4); markDirty(); });

  // Phase 8 controls
  $('btn-sm-apply').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 6) return;
    if (readInt('sm-gen', 1, 1, 3) === 3 && S.W > 24) {
      createUniverse('3d-24');
      $('grid').value = '3d-24';
      applyScenario(6);
      return;
    }
    smConfigure();
  });
  $('btn-sm-rand').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 6 || !S.smCfg || S.smCfg.ng !== 3) return;
    smRandomYukawa(false);
    showToast('Matrices de Yukawa aleatorias W·diag(y)·V† con los valores singulares de §3.20.');
  });
  $('btn-sm-real').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 6 || !S.smCfg || S.smCfg.ng !== 3) return;
    smRandomYukawa(true);
    showToast('Las mismas W y V, reales: sin fase compleja, J = 0.');
  });
  $('btn-sm-higgs').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 6) return;
    S.u.perturb_sm_higgs(0.05, (Math.random() * 2 ** 31) >>> 0);
    S.u.sm_store_gauss_reference();
    markDirty();
  });
  $('btn-sm-noise').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 6) return;
    S.u.seed_sm_random(0.03, (Math.random() * 2 ** 31) >>> 0);
    S.u.sm_store_gauss_reference();
    markDirty();
  });
  $('btn-fl').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.scenario !== 2 || S.dim !== 2) { showToast('La mezcla de sabores necesita el escenario Dirac en 2D.', 'w-warn'); return; }
    const nf = readInt('fl-n', 0, 0, 3);
    if (nf === 0) {
      S.u.set_flavour_mixing(new Float32Array(0), new Float32Array(0), 0);
      S.flavourOn = false;
      S.u.clear();
      markDirty();
      return;
    }
    const m = parseList($('fl-m').value);
    const a = parseList($('fl-a').value);
    const reqA = nf === 2 ? 1 : 3;
    if (m.length !== nf || a.length < reqA || !m.every(Number.isFinite) || !a.slice(0, reqA).every(Number.isFinite)) {
      showToast(`Hacen falta ${nf} masas numéricas y ${reqA} ángulos válidos.`, 'w-warn');
      return;
    }
    S.u.set_flavour_mixing(new Float32Array(m), new Float32Array(a), readFinite('fl-d', 0, -2 * Math.PI, 2 * Math.PI));
    S.flavourOn = true;
    flavourInject(S.W / 4, readFinite('fl-k', 0.5, -Math.PI, Math.PI));
    markDirty();
  });

  // Phase 9 controls (Pair Lab + boson production)
  $('btn-pl').addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.plBusy = true;
    S.plStop = false;
    S.cancelRequested = false;
    setBusy(true, 'pl');
    $('pl-status').textContent = tr('computing');
    try {
      await nextFrame();
      await plCompute();
    } catch (e) {
      if (e instanceof CancelledError) {
        $('pl-status').textContent = tr('exp_cancelled');
      } else {
        console.error(e);
        $('pl-status').textContent = `${tr('exp_error')} ${e && e.message ? e.message : e}`;
      }
    } finally {
      S.plBusy = false;
      S.plStop = false;
      resetPlLabBuffers();
      setBusy(false);
    }
  });
  $('btn-hosc').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.higgs_mode() !== 2) { showToast('Activa primero el Higgs electrodébil.', 'w-warn'); return; }
    const hb = readFinite('hbar', 1e-8, 0, 1);
    S.u.set_higgs_oscillation(readFinite('s-hd0', 0.2, 0.05, 0.5), hb, BigInt((Math.random() * 2 ** 31) >>> 0));
    const sh = shellPower(S.u);
    const res = resonantShells(S.u, sh);
    S.diagSeries = { kind: 'hosc', title: 'Higgs oscilante: energía eléctrica en las capas resonantes (log)', res, t: [], w: [], z: [], g: [] };
    const ms = S.u.higgs_masses();
    showToast(`Higgs oscilante: m_H = ${fmt(ms[3], 3)}, 2M_W = ${fmt(2 * ms[0], 3)}, 2M_Z = ${fmt(2 * ms[1], 3)}. Capas resonantes: W en k̂² = ${fmt(res.w.k2, 4)} (Floquet ${fmt(res.w.mu, 4)}), Z en ${fmt(res.z.k2, 4)} (${fmt(res.z.mu, 4)}).`);
    markDirty();
  });
  $('btn-emb').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.higgs_mode() !== 2) { showToast('Activa primero el Higgs electrodébil.', 'w-warn'); return; }
    if (readFinite('s-hgp', 0.2, 0, 2) <= 1e-6) { showToast('Se requiere g′ > 0 para crear un campo magnético electromagnético uniforme.', 'w-warn'); return; }
    $('chk-compact').checked = true;
    S.u.set_uniform_em_b(readInt('embq', 1, 1, 64), 1e-6);
    S.diagSeries = { kind: 'emb', title: 'W de Ambjørn–Olesen: energía de los W cargados (log)', t: [], y: [] };
    markDirty();
  });
  $('btn-cmb').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.dim !== 3) { showToast('El campo cromomagnético uniforme es 3D.', 'w-warn'); return; }
    S.u.set_uniform_colour_b(readInt('cmbq', 1, 1, 64), 1e-6);
    const msg = S.u.take_message();
    if (msg) { showToast(msg, 'w-warn'); return; }
    S.diagSeries = { kind: 'cmb', title: 'Nielsen–Olesen: energía de los gluones cargados (log)', t: [], y: [] };
    markDirty();
  });

  // Phase 10 controls
  $('btn-twd').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 7) return; twdConfigure(); });
  $('btn-sky1').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 8) return; skyInit(1); });
  $('btn-sky2').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 8) return; skyInit(2); });
  $('sky-cen').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 8) return;
    S.u.skyrme_set_centered(e.target.checked);
    markDirty();
  });
  $('btn-anw').addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy()) return;
    setBusy(true, 'anw');
    $('anw-out').textContent = 'calculando perfil radial…';
    try {
      const q = Array.from(await runInWorker('skyrme_radial_quantization', []));
      setSafeRichText(
        $('anw-out'),
        `Perfil radial (R = 30): E = ${fmt(q[0], 5)} × 12π² (referencia 1,232), cola C/r² con C = ${fmt(q[6], 4)}. Rotor rígido: M_N = M + 3/(8λ) y M_Δ = M + 15/(8λ), con M = ${fmt(q[0] * 12 * Math.PI ** 2 / 4, 2)}·F_π/e y λ = (2π/3)·Λ/(e³F_π), Λ = ${fmt(q[1], 2)}. Ajustando a 938,9 y 1232 MeV: e = ${fmt(q[2], 3)}, F_π = ${fmt(q[3], 1)} MeV (el físico es 186), masa clásica ${fmt(q[4], 1)} MeV y radio isoescalar ${fmt(q[5], 3)} fm (Adkins, Nappi y Witten: 5,45, 129, 865 y 0,59). <b>Con la masa física del pión y sin la aproximación de rotor rígido, ningún par (e, F_π) reproduce el nucleón y la Δ (Battye, Krusch y Sutcliffe, 2005)</b>: el acuerdo es en parte un artefacto de la aproximación.`,
      );
    } catch (err) {
      $('anw-out').textContent = err instanceof CancelledError ? tr('exp_cancelled') : `${tr('exp_error')} ${String(err?.message ?? err)}`;
    } finally {
      setBusy(false);
    }
  });
  $('btn-flq').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 9) return; flqConfigure(); });
  $('btn-chidx').addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy()) return;
    setBusy(true, 'chidx');
    $('chidx-out').textContent = tr('computing');
    try {
      const out = [];
      for (const [lat, name] of [[0, 'red cuadrada 27×27'], [1, 'alfombra 27×27']]) {
        for (const j of [0, 0.5]) {
          const c = await runInWorker('chiral_mode_counts', [lat, 3, j]);
          out.push(`${name}${j ? ', saltos aleatorios' : ''}: ${c[3]} modos casi nulos (${c[0]} de quiralidad +, ${c[1]} de −), suma ${fmt(c[2], 3)}`);
        }
      }
      $('chidx-out').textContent = out.join('; ') + '. Una sola especie daría 3.';
    } catch (err) {
      $('chidx-out').textContent = err instanceof CancelledError ? tr('exp_cancelled') : `${tr('exp_error')} ${String(err?.message ?? err)}`;
    } finally {
      setBusy(false);
    }
  });

  // Phase 11 controls (Analog gravity)
  $('btn-an-setup').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    const g = AN_GRID[readInt('an-setup', 0, 0, 4)];
    if (S.scenario !== 10 || (g && S.grid !== g)) applyScenario(10);
    else analogConfigure();
  });
  $('btn-an-noise').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 10 || !S.an || S.an.setup !== 0) return;
    S.u.set_analog_setup(0);
    S.u.strip_add_noise(readFinite('an-noise', 1e-7, 0, 0.5), (Math.random() * 2 ** 31) >>> 0);
    S.an.t = [];
    S.an.a = [];
    S.an.info = Array.from(S.u.strip_info());
    markDirty();
  });
  $('btn-an-bdg').addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 10 || !S.an || S.an.setup !== 0) return;
    setBusy(true, 'an-bdg');
    $('an-out').textContent = 'iteración de potencia del BdG del continuo (60 000 pasos)…';
    try {
      const r = await runInWorker('bdg_power_rate', [60000], {
        setup: [['acoustic_strip_init', [512, 16, -0.02, -0.0025, 10, 1.4]]],
      });
      const a = S.an;
      const i = a.a.map((v, k) => [a.t[k], v]).filter(([, v]) => v >= 1e-4 && v <= 1e-2);
      let slope = NaN;
      if (i.length > 5) slope = linFit(i.map((p) => p[0]), i.map((p) => Math.log(p[1]))).b;
      $('an-out').textContent = `BdG del continuo con la banda de la caminata: ${e3(r)} por paso (referencia 2,851·10⁻⁴; jacobiana de la caminata 2,844·10⁻⁴). Pendiente de ln(desviación) entre 10⁻⁴ y 10⁻²: ${Number.isFinite(slope) ? e3(slope) : 'aún sin datos'}.`;
    } catch (err) {
      $('an-out').textContent = err instanceof CancelledError ? tr('exp_cancelled') : `${tr('exp_error')} ${String(err?.message ?? err)}`;
    } finally {
      setBusy(false);
    }
  });
  $('btn-an-hawk').addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 10 || !S.an || S.an.setup !== 1 || S.an.busy) return;
    const u = S.u;
    const eng = readInt('an-eng', 0, 0, 1);
    const t = readInt('an-t', 16000, 100, 50000);
    const ramp = $('an-ramp').checked ? 6000 : 0;
    const stride = readInt('an-stride', 2, 1, 32);
    S.an.busy = true;
    setBusy(true, 'an-hawk');
    try {
      if (!u.hawking_begin(eng, ramp, t, stride)) {
        const msg = u.take_message() || 'Error al iniciar el mapa de Hawking.';
        showToast(msg, 'w-warn');
        $('an-out').textContent = msg;
        return;
      }
      const t0 = performance.now();
      let f = 0;
      while (f < 1) {
        if (S.u !== u || S.cancelRequested) {
          $('an-out').textContent = 'Cálculo del mapa Hawking cancelado.';
          return;
        }
        f = u.hawking_advance(stride === 1 ? 1 : 2);
        $('an-out').textContent = `propagando hacia atrás las filas de δn: ${(100 * f).toFixed(0)} % (${((performance.now() - t0) / 1000).toFixed(0)} s)`;
        markDirty();
        await nextFrame();
      }
      if (S.u !== u || S.cancelRequested) return;
      S.an.lobe = Array.from(u.hawking_lobe(0.0061, 0.0015, 0.005, 0.0001));
      S.an.mapT = t;
      S.an.mapRamp = ramp;
      const v = Array.from(u.hawking_vacuum_info());
      const lb = S.an.lobe;
      $('an-out').textContent = `${eng ? 'Continuo' : 'Caminata'}, paso ${t}, ${ramp ? 'rampa de 6000 pasos' : 'salto brusco'}: vacío con Tr Σ₀/2N = ${fmt(v[0], 4)} (≥ ½; ${v[1]} modos de norma positiva fuera de la banda plana). Promedio por rayos desde el horizonte (aguas arriba 0,0061): mínimo en v_d = ${fmt(lb[0], 4)} con ξG/ρ̄ = ${e3(lb[1])} (referencia en el paso 16 000: 0,0030 y −2,05·10⁻²). ${((performance.now() - t0) / 1000).toFixed(0)} s.`;
      markDirty();
    } catch (err) {
      $('an-out').textContent = err instanceof CancelledError ? tr('exp_cancelled') : `${tr('exp_error')} ${String(err?.message ?? err)}`;
    } finally {
      if (S.an) S.an.busy = false;
      setBusy(false);
    }
  });
  $('btn-an-bdgr').addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy()) return;
    setBusy(true, 'an-bdgr');
    $('an-out').textContent = 'BdG radial…';
    try {
      const rows = [];
      for (const r of [7.2, 8.8, 9.5, 10.3, 12.1, 19.3]) {
        const a = Array.from(await runInWorker('vortex_radial_bdg', [2, r, 2]));
        rows.push(`R/ξ = ${r}: ${fmt(a[1], 4)}`);
      }
      const e = [];
      for (const k of [1, 2, 3]) {
        const a = Array.from(await runInWorker('vortex_radial_bdg', [k, 24, 1]));
        e.push(fmt(a[0], 3));
      }
      $('an-out').textContent = `Ergorregión r_e/ξ = ${e.join(', ')} para κ = 1, 2 y 3 (referencia 1,60, 3,17 y 4,68). Tasa Im ω/(ρ̄f′) del modo ℓ = 2 de κ = 2: ${rows.join('; ')} (referencia 0, 0,028, 0,041, 0,027, 0 y 0,017).`;
    } catch (err) {
      $('an-out').textContent = err instanceof CancelledError ? tr('exp_cancelled') : `${tr('exp_error')} ${String(err?.message ?? err)}`;
    } finally {
      setBusy(false);
    }
  });
  $('btn-an-unruh').addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy()) return;
    setBusy(true, 'an-unruh');
    $('an-out').textContent = tr('computing');
    try {
      const ell = readInt('an-ell', 100, 10, 300);
      const dt = readFinite('an-dt', 0, 0, 2);
      const lv = Array.from(await runInWorker('unruh_occupations', [ell, dt]));
      const pts = [];
      for (let k = 0; k < 10; k++) {
        pts.push({ x: lv[2 * k], n: lv[2 * k + 1], T: lv[2 * k] / Math.log((1 - lv[2 * k + 1]) / lv[2 * k + 1]) });
      }
      S.an = S.an || { setup: 4 };
      S.an.unruh = pts;
      $('an-out').textContent = `ℓ = ${ell}, ${dt ? `mar de Floquet con dt = ${dt}` : 'mar del hamiltoniano'}: temperatura de cada nivel ω/ln((1 − n)/n) = ${pts.map((p) => fmt(p.T, 4)).join(', ')} × 1/2π (referencia 1,000; con dt = 0,1, 0,25 y 0,5: 0,999, 0,996 y 0,984).`;
      unruhPlot($('an-canvas'), [{ pts, label: dt ? `Floquet dt = ${dt}` : 'hamiltoniano' }]);
      markDirty();
    } catch (err) {
      $('an-out').textContent = err instanceof CancelledError ? tr('exp_cancelled') : `${tr('exp_error')} ${String(err?.message ?? err)}`;
    } finally {
      setBusy(false);
    }
  });

  // Canvas pointer events
  viewCanvas.addEventListener('contextmenu', (e) => e.preventDefault());
  viewCanvas.addEventListener('pointercancel', resetPointerState);
  viewCanvas.addEventListener('lostpointercapture', resetPointerState);
  viewCanvas.addEventListener('pointerdown', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    try { viewCanvas.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
    const c = cellOf(e);
    if (e.button === 2) { S.rightDown = true; paintBarrier(c); markDirty(); return; }
    if (e.button !== 0) return;
    if (S.place) {
      const z = depthAt(c.x, c.y);
      const maxGen = S.ncol === 2 ? 3 : 8;
      if (S.place === 'tube') S.u.add_flux_tube(c.x, c.y, readFinite('s-phi', Math.PI, 0, 2 * Math.PI));
      else if (S.place === 'quark') S.u.add_static_colour_charge(c.x, c.y, z, readFinite('qamt', 600, -1e6, 1e6), readInt('inj-colour', 0, 0, 2));
      else if (S.place === 'ctube') S.u.set_colour_flux_tube(c.x, c.y, readFinite('s-ctheta', 2 * Math.PI, 0, 4 * Math.PI), readInt('cgen', 3, 1, maxGen) - 1);
      else S.u.add_static_charge(c.x, c.y, z, readFinite('chg', 10, -1e6, 1e6), 2);
      S.place = null;
      markDirty();
      return;
    }
    if (S.scenario === 1) {
      imprintNeutral(c.fx, c.fy, e.shiftKey ? -1 : 1);
      showToast('Se ha añadido la carga opuesta en el punto antípoda: la carga total en el toro debe ser 0.');
      return;
    }
    if (e.shiftKey) { S.shiftDrag = { x0: c.fx, y0: c.fy, x1: c.fx, y1: c.fy }; markDirty(); return; }
    if (phase11Click(c)) { markDirty(); return; }
    if (phase10Click(c)) { markDirty(); return; }
    if (phase8Click(c)) { markDirty(); return; }
    if (phase7Click(c)) { markDirty(); return; }
    if (S.scenario === 2) {
      if (S.u.gauge_group() > 1) S.u.inject_dirac_colour_packet(c.fx, c.fy, readFinite('s-dsig', 12, 3, 60), 0, 0, readInt('inj-colour', 0, 0, 2));
      else S.u.inject_dirac_packet(c.fx, c.fy, readFinite('s-dsig', 12, 3, 60), 0, 0, readInt('dirac-band', 1, -1, 1));
      markDirty();
      return;
    }
    if (S.tool === 'inspect') {
      const z = depthAt(c.x, c.y);
      if (S.solCount === 0) refreshAnalysis(true);
      const idx = S.u.soliton_at(c.x, c.y, z);
      if (idx >= 0) {
        S.inspectId = S.sol[idx] ? S.sol[idx].id : null;
        updateInspector();
        markDirty();
      }
      return;
    }
    S.pointer = c;
    markDirty();
  });
  viewCanvas.addEventListener('pointermove', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    const c = cellOf(e);
    if (S.shiftDrag) { S.shiftDrag.x1 = c.fx; S.shiftDrag.y1 = c.fy; markDirty(); return; }
    if (S.rightDown) { paintBarrier(c); markDirty(); return; }
    if (S.pointer) { S.pointer = c; markDirty(); }
  });
  viewCanvas.addEventListener('pointerup', () => {
    if (!S.u || S.crashed || isBusy()) {
      S.pointer = null;
      S.rightDown = false;
      S.shiftDrag = null;
      return;
    }
    if (S.shiftDrag) {
      const d = S.shiftDrag;
      S.shiftDrag = null;
      let kx = (d.x1 - d.x0) * 0.02;
      let ky = (d.y1 - d.y0) * 0.02;
      const k = Math.hypot(kx, ky);
      if (k > 0.6) { kx *= 0.6 / k; ky *= 0.6 / k; }
      const x = Math.floor(d.x0);
      const y = Math.floor(d.y0);
      if (phase8Drag(d, kx, ky) || phase7Drag(d, kx, ky)) {
        S.pointer = null;
        S.rightDown = false;
        markDirty();
        return;
      }
      if (S.scenario === 2 && S.u.gauge_group() > 1) S.u.inject_dirac_colour_packet(d.x0, d.y0, readFinite('s-dsig', 12, 3, 60), kx, ky, readInt('inj-colour', 0, 0, 2));
      else if (S.scenario === 2) S.u.inject_dirac_packet(d.x0, d.y0, readFinite('s-dsig', 12, 3, 60), kx, ky, readInt('dirac-band', 1, -1, 1));
      else if (S.u.gauge_group() > 1) S.u.inject_colour_wavepacket(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200) * 10, kx, ky, 0, readInt('inj-colour', 0, 0, 2));
      else S.u.inject_wavepacket(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200) * 10, kx, ky, 0, 0);
      markDirty();
    }
    S.pointer = null;
    S.rightDown = false;
  });

  // ResizeObserver for canvas container and diagnostics canvas (M-6)
  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.target === $('canvas-wrap')) {
          resizeOverlay();
          markDirty();
        } else if (entry.target === diag) {
          resizeDiag();
          if (S.u) drawDiag();
        }
      }
    });
    if ($('canvas-wrap')) ro.observe($('canvas-wrap'));
    if (diag) ro.observe(diag);
  } else {
    window.addEventListener('resize', () => {
      resizeDiag();
      resizeOverlay();
      if (S.u) drawDiag();
      markDirty();
    });
  }
}

// ---------------------------------------------------------------- boot
bindPreBootUI();

async function boot() {
  if (location.protocol === 'file:') {
    renderBootError('file');
    return;
  }
  if (typeof WebAssembly === 'undefined' || !WebAssembly.validate(WASM_SIMD_PROBE)) {
    renderBootError('simd');
    return;
  }
  try {
    wasm = await init();
  } catch (err) {
    renderBootError('load', err);
    return;
  }
  try {
    unitsHint();
    resizeDiag();
    createUniverse('2d-256');
    bindSimulationControls();
    seedSoup();
    updateHUD();
    updatePopulation(true);
    if (!document.hidden) {
      S.lastT = performance.now();
      S.rafId = requestAnimationFrame(frame);
    }
  } catch (err) {
    console.error('Boot initialization failed:', err);
    showFatalBanner(err);
  }
}

boot();
