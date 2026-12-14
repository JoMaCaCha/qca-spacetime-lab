// Layer 7: Slider definitions, pre-boot UI handlers, and post-boot simulation/pointer event bindings.

import {
  $,
  setSafeRichText,
  readFinite,
  readInt,
  CancelledError,
  setSegActive,
  linFit,
  nextFrame,
  fmt,
  e3,
  unruhModeTemperature,
} from './utils.js';
import {
  bi,
  tr,
} from './i18n.js';
import {
  unruhPlot,
} from './plots.js';
import {
  S,
  viewCanvas,
  diag,
  markDirty,
  markRenderDirty,
  markOverlayDirty,
  isBusy,
  haltWithFatalError,
  resetPlLabBuffers,
  readHiggsVortices,
  showToast,
  runInWorker,
  cancelActiveWork,
  U,
  unitsHint,
  resetHistory,
  resizeDiag,
  resizeOverlay,
  cellOf,
  depthAt,
  resetPointerState,
  paintBarrier,
  applyPointer,
  requestRenderFrame,
} from './state.js';
import {
  sliderSet,
  autoGamma,
  applyAllSliders,
  applyCap,
  applyEM,
  emDefaults,
  colourOptions,
  applyGroupUI,
  higgsUI,
  applyHiggs,
  higgsDefaults,
  applyYukawa,
  gravGamma,
  applyGravity,
  weylWarning,
  setBusy,
  setPlacement,
  createUniverse,
  seedSoup,
  imprintNeutral,
  collision,
} from './universe.js';
import {
  nodeLabel,
  nodeOdd,
  plUI,
  plCompute,
  shellPower,
  resonantShells,
} from './pair-lab.js';
import {
  spinorInject,
  applyKaplan,
  applyNordstrom,
  phase7Click,
  phase7Drag,
  smConfigure,
  smYukawa,
  smRandomYukawa,
  parseList,
  flavourInject,
  phase8Click,
  phase8Drag,
  twdConfigure,
  skyInit,
  flqConfigure,
  phase10Click,
  AN_GRID,
  analogUI,
  analogConfigure,
  phase11Click,
  applyScenario,
} from './phases.js';
import {
  refreshAnalysis,
  updateHUD,
  updateInspector,
  updatePopulation,
} from './hud.js';
import {
  drawDiag,
} from './render.js';
import {
  redrawVisibleExperimentPlots,
  applyExperimentFilter,
  setExperimentFilter,
  updatePauseLabel,
  applyLang,
  initExperiments,
} from './lab-ui.js';

// ---------------------------------------------------------------- sliders
export const SLIDER_SPECS = [
  ['s-g', (v) => S.u && S.u.set_g(v), 3, true],
  ['s-emax', (v) => { if (!S.u) return; S.u.set_e_max(v); applyCap(); }, 3, true],
  ['s-m', (v) => S.u && S.u.set_mass(v), 3, true],
  ['s-alpha', (v) => S.u && S.u.set_neighbor_coupling(v), 2, true],
  ['s-cap', () => applyCap(), 0, true],
  ['s-spf', (v) => { S.spf = v; }, 0, true],
  ['s-br', () => {}, 0, false],
  ['s-ba', () => {}, 0, false],
  ['s-v', () => {}, 2, false],
  ['s-gamma', (v) => S.u && S.u.set_brightness_gamma(v), 2, false, 'render'],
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
  ['s-yy', () => { if (S.u && readInt('mass-mode', 0, 0, 2) !== 0) applyYukawa(); }, 2, true],
  ['s-yv', () => { if (S.u && readInt('mass-mode', 0, 0, 2) !== 0) applyYukawa(); }, 2, true],
  ['s-ymh', () => { if (S.u && readInt('mass-mode', 0, 0, 2) !== 0) applyYukawa(); }, 2, true],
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

export function initSliderDisplays() {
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

export function bindSlider(id, fn, digits = 3, mutates = true, dirtyKind = null) {
  const el = $(id);
  const out = $('o' + id.slice(1));
  if (!el || !out) return;
  const mode = dirtyKind ?? (mutates ? 'full' : 'none');
  const parseClamped = () => {
    let v = parseFloat(el.value);
    if (!Number.isFinite(v)) return NaN;
    const lo = parseFloat(el.min);
    const hi = parseFloat(el.max);
    if (Number.isFinite(lo) && v < lo) v = lo;
    if (Number.isFinite(hi) && v > hi) v = hi;
    return v;
  };
  const upd = (e) => {
    if (e && e.isTrusted && (S.crashed || (mutates && isBusy()))) return;
    const v = parseClamped();
    if (!Number.isFinite(v)) return;
    out.textContent = digits === 0 ? v.toFixed(0) : v.toFixed(digits);
    fn(v);
    if (mode === 'full') markDirty();
    else if (mode === 'render') markRenderDirty();
  };
  el.addEventListener('input', upd);
  const v0 = parseClamped();
  if (Number.isFinite(v0)) {
    out.textContent = digits === 0 ? v0.toFixed(0) : v0.toFixed(digits);
  }
}

// ---------------------------------------------------------------- pre-boot UI bindings (safe before WASM init, H-6)
export function bindPreBootUI() {
  initSliderDisplays();

  // Populate Pair Lab node selector
  const plNode = $('pl-node');
  if (plNode && plNode.options.length === 0) {
    const frag = document.createDocumentFragment();
    for (let n = 0; n < 64; n++) {
      const o = document.createElement('option');
      o.value = String(n);
      o.textContent = `${nodeLabel(n)} · ${bi('cuasi-energía', 'quasi-energy')} ${nodeOdd(n) ? 'π' : '0'}`;
      frag.append(o);
    }
    plNode.append(frag);
  }
  plUI();
  analogUI();

  document.querySelectorAll('#lang-seg button').forEach((b) => {
    b.addEventListener('click', () => {
      if (isBusy()) return;
      applyLang(b.dataset.lang);
    });
  });
  document.querySelectorAll('#exp-toolbar .filter-btn').forEach((b) => {
    b.addEventListener('click', () => setExperimentFilter(b.dataset.filter));
  });
  if ($('exp-search')) {
    let searchTimer = null;
    $('exp-search').addEventListener('input', () => {
      if (searchTimer !== null) clearTimeout(searchTimer);
      searchTimer = setTimeout(() => {
        searchTimer = null;
        applyExperimentFilter();
      }, 150);
    });
  }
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
  if ($('btn-aside-cancel')) $('btn-aside-cancel').addEventListener('click', cancelActiveWork);
  if ($('btn-pl-stop')) $('btn-pl-stop').addEventListener('click', cancelActiveWork);
  const labDetEl = document.querySelector('#lab > details');
  if (labDetEl) {
    labDetEl.addEventListener('toggle', () => {
      if (labDetEl.open) redrawVisibleExperimentPlots();
    });
  }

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

  initExperiments();
}

// ---------------------------------------------------------------- shared busy-button & simulation guards
function reportBusyError(statusEl, err) {
  if (err instanceof CancelledError) {
    if (statusEl) statusEl.textContent = tr('exp_cancelled');
    return;
  }
  console.error(err);
  if (statusEl) statusEl.textContent = `${tr('exp_error')} ${err && err.message ? err.message : err}`;
  if (typeof WebAssembly !== 'undefined' && err instanceof WebAssembly.RuntimeError) {
    haltWithFatalError(err);
  }
}

function bindBusyButton({ id, tag, statusId, busyText, guard, onBefore, fn, onFinally }) {
  $(id).addEventListener('click', async () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (guard && !guard()) return;
    const statusEl = statusId ? $(statusId) : null;
    const state = onBefore ? onBefore() : undefined;
    setBusy(true, tag);
    if (statusEl && busyText !== undefined) {
      statusEl.textContent = typeof busyText === 'function' ? busyText() : busyText;
    }
    try {
      await fn(statusEl, state);
    } catch (err) {
      reportBusyError(statusEl, err);
    } finally {
      if (onFinally) onFinally(state);
      setBusy(false);
    }
  });
}

function bindEmAndGaugeControls(setPlacement) {
  // EM controls
  $('em-mode').addEventListener('change', () => { if (!S.u || S.crashed || isBusy()) return; applyEM(); });
  $('btn-tube').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { showToast(bi('Activa primero el campo (estático o dinámico).', 'Enable the EM field first (static or dynamic).'), 'w-warn'); return; }
    if (S.place === 'tube') { setPlacement(null); return; }
    setPlacement('tube');
    showToast(bi(
      'Haz clic en la plaqueta del tubo de flujo (el compensador −Φ se pone media malla más abajo). Pulsa Esc para cancelar.',
      'Click on the plaquette for the flux tube (the −Φ compensator is placed half a grid below). Press Esc to cancel.',
    ));
  });
  $('btn-charge').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { showToast(bi('Activa primero el campo.', 'Enable the EM field first.'), 'w-warn'); return; }
    if (S.place === 'charge') { setPlacement(null); return; }
    setPlacement('charge');
    showToast(bi(
      'Haz clic donde quieras la carga externa fija. Pulsa Esc para cancelar.',
      'Click where you want to place the fixed external charge. Press Esc to cancel.',
    ));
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
  $('gauge-group').addEventListener('change', () => {
    if (!S.u || S.crashed || isBusy()) return;
    const n = readInt('gauge-group', 1, 1, 3);
    if (S.dim === 3 && n > 1 && S.W > 48) {
      createUniverse('3d-32');
      $('grid').value = '3d-32';
      $('gauge-group').value = String(n);
      showToast(bi('Con SU(N) en 3D la malla baja a 32³ (memoria, §4.2).', 'With SU(N) in 3D the grid drops to 32³ (memory, §4.2).'));
    }
    S.u.set_gauge_group(n);
    const msg = typeof S.u.take_message === 'function' ? S.u.take_message() : '';
    if (msg) showToast(msg, 'w-warn');
    const actual = S.u.gauge_group();
    $('gauge-group').value = String(actual);
    const hm = typeof S.u.higgs_mode === 'function' ? S.u.higgs_mode() : 0;
    if ($('higgs-mode')) $('higgs-mode').value = String(hm);
    higgsUI(hm);
    if (actual === 1) { emDefaults(); applyCap(); }
    applyGroupUI();
    if (actual === n) seedSoup();
    markDirty();
  });
  $('dirac-colour').addEventListener('change', () => {
    if (!S.u || S.crashed || isBusy()) return;
    const n = readInt('dirac-colour', 1, 1, 3);
    if (S.dim === 3 && n > 1 && S.W > 32) {
      createUniverse('3d-32');
      $('grid').value = '3d-32';
      applyScenario(2);
      $('dirac-colour').value = String(n);
      showToast(bi('Con SU(N) los quarks en 3D usan 32³ como máximo (§2.16).', 'With SU(N), 3D quarks use at most 32³ (§2.16).'));
    }
    S.u.set_dirac_colour(n);
    const msg = typeof S.u.take_message === 'function' ? S.u.take_message() : '';
    if (msg) showToast(msg, 'w-warn');
    const actual = S.u.gauge_group();
    $('dirac-colour').value = String(actual);
    S.flavourOn = false;
    if (actual === 1) emDefaults();
    applyGroupUI();
    if (S.dim === 3) {
      colourOptions(actual);
      spinorInject(S.W / 2, S.H / 2, S.D / 2, 0.3, 0, 0);
    } else if (actual > 1) {
      S.u.inject_dirac_colour_packet(S.W / 2, S.H / 2, 12, 0.3, 0, 0);
    } else {
      S.u.inject_dirac_packet(S.W / 2, S.H / 2, 12, 0.3, 0, 1);
    }
    markDirty();
  });
  $('btn-quark').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.em_mode() === 0) { $('em-mode').value = '2'; applyEM(); }
    if (S.place === 'quark') { setPlacement(null); return; }
    setPlacement('quark');
    showToast(bi('Haz clic donde quieras el quark estático. Pulsa Esc para cancelar.', 'Click where you want to place the static quark. Press Esc to cancel.'));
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
    if (S.place === 'ctube') { setPlacement(null); return; }
    setPlacement('ctube');
    showToast(bi('Haz clic en la plaqueta del tubo de color. Pulsa Esc para cancelar.', 'Click on the plaquette for the color flux tube. Press Esc to cancel.'));
  });

}

function bindHiggsAndWallsControls() {
  // Higgs controls
  $('higgs-mode').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    const m = parseInt(e.target.value, 10);
    if (m === 3 && S.dim !== 3) {
      showToast(bi("El monopolo de 't Hooft–Polyakov es 3D: elige una malla 3D.", "The 't Hooft–Polyakov monopole is 3D: select a 3D grid."), 'w-warn');
      $('higgs-mode').value = String(typeof S.u.higgs_mode === 'function' ? S.u.higgs_mode() : 0);
      return;
    }
    higgsDefaults(m);
    applyHiggs(m);
  });
  const applyActiveHiggs = () => {
    if (!S.u || S.crashed || isBusy()) return;
    const m = S.u.higgs_mode();
    if (m > 0) applyHiggs(m);
  };
  if ($('btn-higgs-apply')) {
    $('btn-higgs-apply').addEventListener('click', () => {
      if (!S.u || S.crashed || isBusy()) return;
      const m = readInt('higgs-mode', 0, 0, 3);
      if (m > 0) applyHiggs(m);
    });
  }
  for (const hid of ['s-hv', 's-hl', 's-hq', 's-hg', 's-hgp']) {
    const el = $(hid);
    if (el) el.addEventListener('change', applyActiveHiggs);
  }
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
      showToast(bi('Activada la energía compacta: el flujo neto en el toro la necesita.', 'Compact magnetic energy enabled: net flux on the torus requires it.'));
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
    showToast(bi(
      'Dos monopolos externos ±2π/q unidos por una cuerda de Dirac (invisible para el Higgs). Relaja para ver el tubo.',
      'Two external ±2π/q monopoles joined by a Dirac string (invisible to the Higgs). Relax to reveal the flux tube.',
    ));
  });
  $('btn-hedgehog').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    const c = S.W / 2 - 0.5;
    S.u.seed_thooft_polyakov(c, c, c);
    markDirty();
    showToast(bi(
      'Erizo con una capa de borde congelada en los campos asintóticos. Relaja ~300 pasos.',
      'Hedgehog with boundary layer frozen to asymptotic fields. Relax ~300 steps.',
    ));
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

}

function bindGravityAndSimControls() {
  // Gravity controls
  $('grav-mode').addEventListener('change', () => { if (!S.u || S.crashed || isBusy()) return; applyGravity(); });
  $('chk-exp').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (e.target.checked) {
      if (readInt('grav-mode', 0, 0, 2) !== 1) {
        e.target.checked = false;
        showToast(bi('La expansión necesita la gravedad estática.', 'Expansion requires static gravity.'), 'w-warn');
        return;
      }
      S.u.set_expansion(true, readFinite('amax', 10, 1.5, 100));
    } else {
      S.u.set_expansion(false, 10);
    }
    markDirty();
  });
  $('amax')?.addEventListener('change', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if ($('chk-exp')?.checked && readInt('grav-mode', 0, 0, 2) === 1) {
      S.u.set_expansion(true, readFinite('amax', 10, 1.5, 100));
      markDirty();
    }
  });
  $('lab')?.querySelector('details')?.addEventListener('toggle', (e) => {
    if (e.target.open && S.u && !S.crashed) updatePopulation(true);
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
    if (!S.u || S.crashed || isBusy()) return;
    S.paused = !S.paused;
    if (S.paused) {
      S.fps = 0;
      S.fpsAcc = 0;
      S.fpsFrames = 0;
    }
    updatePauseLabel();
    updateHUD();
    markOverlayDirty();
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
    markRenderDirty();
  });
  $('units').addEventListener('change', (e) => {
    S.units = e.target.value;
    unitsHint();
    if (S.u && !S.crashed && !isBusy()) {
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
      markRenderDirty();
    });
  }
  $('s-slice').addEventListener('input', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    S.slice = parseInt(e.target.value, 10);
    $('o-slice').textContent = String(S.slice);
    S.u.set_view(S.view, S.slice);
    if (S.u.higgs_mode() === 1) {
      S.hvort = readHiggsVortices();
      markOverlayDirty();
    }
    markRenderDirty();
  });
}

function bindPhase7Controls() {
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
    showToast(bi(
      'Cuerda creada con el orden fijo (hace falta para que sea quiral). Inyecta un paquete en cada núcleo.',
      'String created with fixed order (required for chirality). Inject a packet into each core.',
    ));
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
    showToast(bi(
      'B uniforme de 2 cuantos de flujo (U(1) estático, q = 1).',
      'Uniform B of 2 flux quanta (static U(1), q = 1).',
    ));
  });
  $('btn-wspec').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    S.u.start_autocorrelation((Math.random() * 2 ** 31) >>> 0);
    S.autoCollect = 4096;
    S.autoSpec = null;
    sliderSet('s-spf', 16);
    showToast(bi(
      'Acumulando c(t) = ⟨ψ₀|ψ(t)⟩ durante 4096 pasos con un estado aleatorio; el espectro aparece en el panel de diagnóstico.',
      'Accumulating c(t) = ⟨ψ₀|ψ(t)⟩ over 4096 steps from a random state; the spectrum appears in the diagnostics panel.',
    ));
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

}

function bindPhase8Controls() {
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
    showToast(bi(
      'Matrices de Yukawa aleatorias W·diag(y)·V† con los valores singulares de §3.20.',
      'Random Yukawa matrices W·diag(y)·V† with the singular values of §3.20.',
    ));
  });
  $('btn-sm-real').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 6 || !S.smCfg || S.smCfg.ng !== 3) return;
    smRandomYukawa(true);
    showToast(bi(
      'Las mismas W y V, reales: sin fase compleja, J = 0.',
      'Same W and V made real: no complex phase, J = 0.',
    ));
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
    if (S.scenario !== 2 || S.dim !== 2) { showToast(bi('La mezcla de sabores necesita el escenario Dirac en 2D.', 'Flavor mixing requires the 2D Dirac scenario.'), 'w-warn'); return; }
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
      showToast(bi(
        `Hacen falta ${nf} masas numéricas y ${reqA} ángulos válidos.`,
        `${nf} numeric masses and ${reqA} valid angles are required.`,
      ), 'w-warn');
      return;
    }
    S.u.set_flavour_mixing(new Float32Array(m), new Float32Array(a.slice(0, reqA)), readFinite('fl-d', 0, -2 * Math.PI, 2 * Math.PI));
    S.flavourOn = true;
    flavourInject(S.W / 4, readFinite('fl-k', 0.5, -Math.PI, Math.PI));
    markDirty();
  });

}

function bindPhase9To11Controls() {
  // Phase 9 controls (Pair Lab + boson production)
  bindBusyButton({
    id: 'btn-pl',
    tag: 'pl',
    statusId: 'pl-status',
    busyText: () => tr('computing'),
    onBefore: () => {
      S.plBusy = true;
      S.plStop = false;
      S.cancelRequested = false;
    },
    fn: async () => {
      await nextFrame();
      await plCompute();
    },
    onFinally: () => {
      S.plBusy = false;
      S.plStop = false;
      if (!S.crashed) resetPlLabBuffers();
      requestRenderFrame();
    },
  });
  $('btn-hosc').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.higgs_mode() !== 2) { showToast(bi('Activa primero el Higgs electrodébil.', 'Enable electroweak Higgs first.'), 'w-warn'); return; }
    const hb = readFinite('hbar', 1e-8, 0, 1);
    S.u.set_higgs_oscillation(readFinite('s-hd0', 0.2, 0.05, 0.5), hb, BigInt((Math.random() * 2 ** 31) >>> 0));
    const sh = shellPower(S.u);
    const res = resonantShells(S.u, sh);
    S.diagSeries = { kind: 'hosc', title: bi('Higgs oscilante: energía eléctrica en las capas resonantes (log)', 'Oscillating Higgs: electric energy in resonant shells (log)'), res, t: [], w: [], z: [], g: [] };
    const ms = S.u.higgs_masses();
    showToast(bi(
      `Higgs oscilante: m_H = ${fmt(ms[3], 3)}, 2M_W = ${fmt(2 * ms[0], 3)}, 2M_Z = ${fmt(2 * ms[1], 3)}. Capas resonantes: W en k̂² = ${fmt(res.w.k2, 4)} (Floquet ${fmt(res.w.mu, 4)}), Z en ${fmt(res.z.k2, 4)} (${fmt(res.z.mu, 4)}).`,
      `Oscillating Higgs: m_H = ${fmt(ms[3], 3)}, 2M_W = ${fmt(2 * ms[0], 3)}, 2M_Z = ${fmt(2 * ms[1], 3)}. Resonant shells: W at k̂² = ${fmt(res.w.k2, 4)} (Floquet ${fmt(res.w.mu, 4)}), Z at ${fmt(res.z.k2, 4)} (${fmt(res.z.mu, 4)}).`,
    ));
    markDirty();
  });
  $('btn-emb').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.u.higgs_mode() !== 2) { showToast(bi('Activa primero el Higgs electrodébil.', 'Enable electroweak Higgs first.'), 'w-warn'); return; }
    const gp = typeof S.u.higgs_gp === 'function' ? S.u.higgs_gp() : readFinite('s-hgp', 0.2, 0, 2);
    if (gp <= 1e-6) { showToast(bi('Se requiere g′ > 0 para crear un campo magnético electromagnético uniforme.', 'g′ > 0 is required to create a uniform electromagnetic magnetic field.'), 'w-warn'); return; }
    $('chk-compact').checked = true;
    S.u.set_uniform_em_b(readInt('embq', 1, 1, 64), 1e-6);
    S.diagSeries = { kind: 'emb', title: bi('W de Ambjørn–Olesen: energía de los W cargados (log)', 'Ambjørn–Olesen W instability: charged W energy (log)'), t: [], y: [] };
    markDirty();
  });
  $('btn-cmb').addEventListener('click', () => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.dim !== 3) { showToast(bi('El campo cromomagnético uniforme es 3D.', 'The uniform chromomagnetic field requires 3D.'), 'w-warn'); return; }
    S.u.set_uniform_colour_b(readInt('cmbq', 1, 1, 64), 1e-6);
    const msg = S.u.take_message();
    if (msg) { showToast(msg, 'w-warn'); return; }
    S.diagSeries = { kind: 'cmb', title: bi('Nielsen–Olesen: energía de los gluones cargados (log)', 'Nielsen–Olesen instability: charged gluon energy (log)'), t: [], y: [] };
    markDirty();
  });

  // Phase 10 controls
  $('btn-twd').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 7) return; twdConfigure(); });
  $('btn-sky1').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 8) return; skyInit(1); });
  $('btn-sky2').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 8) return; skyInit(2); });
  $('sky-cen').addEventListener('change', (e) => {
    if (!S.u || S.crashed || isBusy() || S.scenario !== 8) return;
    S.u.skyrme_set_centered(e.target.checked);
    S.skyCentered = e.target.checked;
    markDirty();
  });
  bindBusyButton({
    id: 'btn-anw',
    tag: 'anw',
    statusId: 'anw-out',
    busyText: () => bi('calculando perfil radial…', 'computing radial profile…'),
    fn: async (statusEl) => {
      const q = Array.from(await runInWorker('skyrme_radial_quantization', []));
      setSafeRichText(
        statusEl,
        bi(
          `Perfil radial (R = 30): E = ${fmt(q[0], 5)} × 12π² (referencia 1,232), cola C/r² con C = ${fmt(q[6], 4)}. Rotor rígido: M_N = M + 3/(8λ) y M_Δ = M + 15/(8λ), con M = ${fmt(q[0] * 12 * Math.PI ** 2 / 4, 2)}·F_π/e y λ = (2π/3)·Λ/(e³F_π), Λ = ${fmt(q[1], 2)}. Ajustando a 938,9 y 1232 MeV: e = ${fmt(q[2], 3)}, F_π = ${fmt(q[3], 1)} MeV (el físico es 186), masa clásica ${fmt(q[4], 1)} MeV y radio isoescalar ${fmt(q[5], 3)} fm (Adkins, Nappi y Witten: 5,45, 129, 865 y 0,59). <b>Con la masa física del pión y sin la aproximación de rotor rígido, ningún par (e, F_π) reproduce el nucleón y la Δ (Battye, Krusch y Sutcliffe, 2005)</b>: el acuerdo es en parte un artefacto de la aproximación.`,
          `Radial profile (R = 30): E = ${fmt(q[0], 5)} × 12π² (ref 1.232), C/r² tail with C = ${fmt(q[6], 4)}. Rigid rotor: M_N = M + 3/(8λ) and M_Δ = M + 15/(8λ), with M = ${fmt(q[0] * 12 * Math.PI ** 2 / 4, 2)}·F_π/e and λ = (2π/3)·Λ/(e³F_π), Λ = ${fmt(q[1], 2)}. Fit to 938.9 and 1232 MeV: e = ${fmt(q[2], 3)}, F_π = ${fmt(q[3], 1)} MeV (physical: 186), classical mass ${fmt(q[4], 1)} MeV, and isoscalar radius ${fmt(q[5], 3)} fm (Adkins, Nappi & Witten: 5.45, 129, 865, and 0.59). <b>With the physical pion mass and without the rigid-rotor approximation, no (e, F_π) pair fits both nucleon and Δ (Battye, Krusch & Sutcliffe, 2005)</b>: the agreement is partly an artifact of the approximation.`,
        ),
      );
    },
  });
  $('btn-flq').addEventListener('click', () => { if (!S.u || S.crashed || isBusy() || S.scenario !== 9) return; flqConfigure(); });
  bindBusyButton({
    id: 'btn-chidx',
    tag: 'chidx',
    statusId: 'chidx-out',
    busyText: () => tr('computing'),
    fn: async (statusEl) => {
      const out = [];
      for (const [lat, nameEs, nameEn] of [[0, 'red cuadrada 27×27', '27×27 square lattice'], [1, 'alfombra 27×27', '27×27 carpet']]) {
        for (const j of [0, 0.5]) {
          const c = await runInWorker('chiral_mode_counts', [lat, 3, j]);
          out.push(bi(
            `${nameEs}${j ? ', saltos aleatorios' : ''}: ${c[3]} modos casi nulos (${c[0]} de quiralidad +, ${c[1]} de −), suma ${fmt(c[2], 3)}`,
            `${nameEn}${j ? ', random hoppings' : ''}: ${c[3]} near-zero modes (${c[0]} chirality +, ${c[1]} −), sum ${fmt(c[2], 3)}`,
          ));
        }
      }
      statusEl.textContent = out.join('; ') + bi('. Una sola especie daría 3.', '. A single species would give 3.');
    },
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
  bindBusyButton({
    id: 'btn-an-bdg',
    tag: 'an-bdg',
    statusId: 'an-out',
    busyText: () => bi('iteración de potencia del BdG del continuo (60 000 pasos)…', 'continuum BdG power iteration (60,000 steps)…'),
    guard: () => S.scenario === 10 && Boolean(S.an) && S.an.setup === 0,
    fn: async (statusEl) => {
      const r = await runInWorker('bdg_power_rate', [60000], {
        setup: [['acoustic_strip_init', [512, 16, -0.02, -0.0025, 10, 1.4]]],
      });
      const a = S.an;
      const i = a.a.map((v, k) => [a.t[k], v]).filter(([, v]) => v >= 1e-4 && v <= 1e-2);
      let slope = NaN;
      if (i.length > 5) slope = linFit(i.map((p) => p[0]), i.map((p) => Math.log(p[1]))).b;
      statusEl.textContent = bi(
        `BdG del continuo con la banda de la caminata: ${e3(r)} por paso (referencia 2,851·10⁻⁴; jacobiana de la caminata 2,844·10⁻⁴). Pendiente de ln(desviación) entre 10⁻⁴ y 10⁻²: ${Number.isFinite(slope) ? e3(slope) : 'aún sin datos'}.`,
        `Continuum BdG with walk band: ${e3(r)} per step (ref 2.851e-4; walk Jacobian 2.844e-4). Slope of ln(deviation) in [10⁻⁴, 10⁻²]: ${Number.isFinite(slope) ? e3(slope) : 'no data yet'}.`,
      );
    },
  });
  bindBusyButton({
    id: 'btn-an-hawk',
    tag: 'an-hawk',
    statusId: 'an-out',
    guard: () => S.scenario === 10 && Boolean(S.an) && S.an.setup === 1 && !S.an.busy,
    onBefore: () => {
      S.an.busy = true;
      return {
        u: S.u,
        eng: readInt('an-eng', 0, 0, 1),
        t: readInt('an-t', 16000, 100, 50000),
        ramp: $('an-ramp').checked ? 6000 : 0,
        stride: readInt('an-stride', 2, 1, 32),
      };
    },
    fn: async (statusEl, { u, eng, t, ramp, stride }) => {
      if (!u.hawking_begin(eng, ramp, t, stride)) {
        const msg = u.take_message() || bi('Error al iniciar el mapa de Hawking.', 'Failed to start Hawking map computation.');
        showToast(msg, 'w-warn');
        statusEl.textContent = msg;
        return;
      }
      const t0 = performance.now();
      let f = 0;
      while (f < 1) {
        if (S.u !== u || S.cancelRequested) {
          statusEl.textContent = bi('Cálculo del mapa Hawking cancelado.', 'Hawking map computation cancelled.');
          return;
        }
        f = u.hawking_advance(stride === 1 ? 1 : 2);
        if (!Number.isFinite(f)) {
          const msg = bi('Error numérico en el cálculo del mapa de Hawking (NaN).', 'Numerical error in Hawking map computation (NaN).');
          showToast(msg, 'w-warn');
          statusEl.textContent = msg;
          return;
        }
        statusEl.textContent = bi(
          `propagando hacia atrás las filas de δn: ${(100 * f).toFixed(0)} % (${((performance.now() - t0) / 1000).toFixed(0)} s)`,
          `back-propagating δn rows: ${(100 * f).toFixed(0)}% (${((performance.now() - t0) / 1000).toFixed(0)} s)`,
        );
        markDirty();
        await nextFrame();
      }
      if (S.u !== u || S.cancelRequested || !S.an) return;
      S.an.lobe = Array.from(u.hawking_lobe(0.0061, 0.0015, 0.005, 0.0001));
      S.an.mapT = t;
      S.an.mapRamp = ramp;
      const v = Array.from(u.hawking_vacuum_info());
      const lb = S.an.lobe;
      statusEl.textContent = bi(
        `${eng ? 'Continuo' : 'Caminata'}, paso ${t}, ${ramp ? 'rampa de 6000 pasos' : 'salto brusco'}: vacío con Tr Σ₀/2N = ${fmt(v[0], 4)} (≥ ½; ${v[1]} modos de norma positiva fuera de la banda plana). Promedio por rayos desde el horizonte (aguas arriba 0,0061): mínimo en v_d = ${fmt(lb[0], 4)} con ξG/ρ̄ = ${e3(lb[1])} (referencia en el paso 16 000: 0,0030 y −2,05·10⁻²). ${((performance.now() - t0) / 1000).toFixed(0)} s.`,
        `${eng ? 'Continuum' : 'Walk'}, step ${t}, ${ramp ? '6000-step ramp' : 'sharp quench'}: vacuum Tr Σ₀/2N = ${fmt(v[0], 4)} (≥ ½; ${v[1]} positive-norm modes outside flat band). Ray average from horizon (upstream 0.0061): minimum at v_d = ${fmt(lb[0], 4)} with ξG/ρ̄ = ${e3(lb[1])} (ref at step 16,000: 0.0030 and −2.05e-2). ${((performance.now() - t0) / 1000).toFixed(0)} s.`,
      );
      markDirty();
    },
    onFinally: ({ u }) => {
      if (!S.crashed && S.u === u && u && typeof u.hawking_cancel === 'function') {
        try { u.hawking_cancel(); } catch (_) { /* ignore */ }
      }
      if (S.an) S.an.busy = false;
    },
  });
  bindBusyButton({
    id: 'btn-an-bdgr',
    tag: 'an-bdgr',
    statusId: 'an-out',
    busyText: () => bi('BdG radial…', 'Radial BdG…'),
    fn: async (statusEl) => {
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
      statusEl.textContent = bi(
        `Ergorregión r_e/ξ = ${e.join(', ')} para κ = 1, 2 y 3 (referencia 1,60, 3,17 y 4,68). Tasa Im ω/(ρ̄f′) del modo ℓ = 2 de κ = 2: ${rows.join('; ')} (referencia 0, 0,028, 0,041, 0,027, 0 y 0,017).`,
        `Ergoregion r_e/ξ = ${e.join(', ')} for κ = 1, 2, 3 (ref 1.60, 3.17, 4.68). Growth rate Im ω/(ρ̄f′) of ℓ = 2 mode for κ = 2: ${rows.join('; ')} (ref 0, 0.028, 0.041, 0.027, 0, 0.017).`,
      );
    },
  });
  bindBusyButton({
    id: 'btn-an-unruh',
    tag: 'an-unruh',
    statusId: 'an-out',
    busyText: () => tr('computing'),
    fn: async (statusEl) => {
      const ell = readInt('an-ell', 100, 10, 300);
      const dt = readFinite('an-dt', 0, 0, 2);
      const lv = Array.from(await runInWorker('unruh_occupations', [ell, dt]));
      const pts = [];
      for (let k = 0; k < 10; k++) {
        const occ = lv[2 * k + 1];
        pts.push({ x: lv[2 * k], n: occ, T: unruhModeTemperature(lv[2 * k], occ) });
      }
      S.an = S.an || { setup: 4 };
      S.an.unruh = pts;
      statusEl.textContent = bi(
        `ℓ = ${ell}, ${dt ? `mar de Floquet con dt = ${dt}` : 'mar del hamiltoniano'}: temperatura de cada nivel ω/ln((1 − n)/n) = ${pts.map((p) => fmt(p.T, 4)).join(', ')} × 1/2π (referencia 1,000; con dt = 0,1, 0,25 y 0,5: 0,999, 0,996 y 0,984).`,
        `ℓ = ${ell}, ${dt ? `Floquet sea with dt = ${dt}` : 'Hamiltonian sea'}: per-level temperature ω/ln((1 − n)/n) = ${pts.map((p) => fmt(p.T, 4)).join(', ')} × 1/2π (ref 1.000; at dt = 0.1, 0.25, 0.5: 0.999, 0.996, 0.984).`,
      );
      unruhPlot($('an-canvas'), [{ pts, label: dt ? `Floquet dt = ${dt}` : bi('hamiltoniano', 'Hamiltonian') }]);
      markDirty();
    },
  });
}

function bindPointerAndResizeControls(setPlacement) {
  // Canvas pointer events
  viewCanvas.addEventListener('contextmenu', (e) => e.preventDefault());
  viewCanvas.addEventListener('pointercancel', (e) => {
    if (S.pointerId !== null && e.pointerId !== S.pointerId) return;
    resetPointerState();
  });
  viewCanvas.addEventListener('lostpointercapture', (e) => {
    if (S.pointerId !== null && e.pointerId !== S.pointerId) return;
    resetPointerState();
  });
  const triggerPrimaryCanvasAction = (c, shiftKey, fromKeyboard = false) => {
    if (S.place) {
      const z = depthAt(c.x, c.y);
      const maxGen = S.ncol === 2 ? 3 : 8;
      if (S.place === 'tube') S.u.add_flux_tube(c.x, c.y, readFinite('s-phi', Math.PI, 0, 2 * Math.PI));
      else if (S.place === 'quark') S.u.add_static_colour_charge(c.x, c.y, z, readFinite('qamt', 600, -1e6, 1e6), readInt('inj-colour', 0, 0, 2));
      else if (S.place === 'ctube') S.u.set_colour_flux_tube(c.x, c.y, readFinite('s-ctheta', 2 * Math.PI, 0, 4 * Math.PI), readInt('cgen', 3, 1, maxGen) - 1);
      else S.u.add_static_charge(c.x, c.y, z, readFinite('chg', 10, -1e6, 1e6), 2);
      setPlacement(null);
      S.pointerId = null;
      markDirty();
      return;
    }
    if (S.scenario === 1) {
      imprintNeutral(c.fx, c.fy, shiftKey ? -1 : 1);
      showToast(bi(
        'Se ha añadido la carga opuesta en el punto antípoda: la carga total en el toro debe ser 0.',
        'Added the opposite charge at the antipodal point: total topological charge on the torus must be 0.',
      ));
      S.pointerId = null;
      return;
    }
    if (!fromKeyboard && shiftKey && S.scenario <= 6) {
      S.shiftDrag = { x0: c.fx, y0: c.fy, x1: c.fx, y1: c.fy };
      markOverlayDirty();
      return;
    }
    if (phase11Click(c)) { S.pointerId = null; markDirty(); return; }
    if (phase10Click(c)) { S.pointerId = null; markDirty(); return; }
    if (phase8Click(c)) { S.pointerId = null; markDirty(); return; }
    if (phase7Click(c)) { S.pointerId = null; markDirty(); return; }
    if (S.scenario === 2) {
      if (S.u.gauge_group() > 1) S.u.inject_dirac_colour_packet(c.fx, c.fy, readFinite('s-dsig', 12, 3, 60), 0, 0, readInt('inj-colour', 0, 0, 2));
      else S.u.inject_dirac_packet(c.fx, c.fy, readFinite('s-dsig', 12, 3, 60), 0, 0, readInt('dirac-band', 1, -1, 1));
      S.pointerId = null;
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
        markOverlayDirty();
      }
      S.pointerId = null;
      return;
    }
    if (fromKeyboard) {
      S.pointer = c;
      applyPointer();
      S.pointer = null;
      markDirty();
      return;
    }
    S.pointer = c;
    markDirty();
  };

  viewCanvas.addEventListener('pointerdown', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.pointerId !== null && S.pointerId !== e.pointerId) return;
    S.pointerId = e.pointerId;
    try { viewCanvas.setPointerCapture(e.pointerId); } catch (_) { /* ignore */ }
    const c = cellOf(e);
    if (e.button === 2) { S.rightDown = true; paintBarrier(c); markDirty(); return; }
    if (e.button !== 0) { S.pointerId = null; return; }
    triggerPrimaryCanvasAction(c, e.shiftKey, false);
  });

  // Keyboard accessibility on #view (Enter/Space act at center, ArrowUp/ArrowDown change 3D slice, P toggles pause)
  viewCanvas.addEventListener('keydown', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      const cx = Math.floor(S.W / 2);
      const cy = Math.floor(S.H / 2);
      triggerPrimaryCanvasAction({ x: cx, y: cy, fx: S.W / 2, fy: S.H / 2 }, e.shiftKey, true);
    } else if (S.dim === 3 && (e.key === 'ArrowUp' || e.key === 'ArrowDown')) {
      e.preventDefault();
      const delta = e.key === 'ArrowUp' ? 1 : -1;
      S.slice = Math.max(0, Math.min(S.D - 1, S.slice + delta));
      if ($('s-slice')) $('s-slice').value = String(S.slice);
      if ($('o-slice')) $('o-slice').textContent = String(S.slice);
      S.u.set_view(S.view, S.slice);
      if (S.u.higgs_mode() === 1) S.hvort = readHiggsVortices();
      markRenderDirty();
    } else if (e.key === 'p' || e.key === 'P') {
      e.preventDefault();
      S.paused = !S.paused;
      if (S.paused) {
        S.fps = 0;
        S.fpsAcc = 0;
        S.fpsFrames = 0;
      }
      updatePauseLabel();
      markDirty();
    }
  });
  viewCanvas.addEventListener('pointermove', (e) => {
    if (!S.u || S.crashed || isBusy()) return;
    if (S.pointerId !== null && e.pointerId !== S.pointerId) return;
    if (!S.shiftDrag && !S.rightDown && !S.pointer) return;
    const c = cellOf(e);
    if (S.shiftDrag) { S.shiftDrag.x1 = c.fx; S.shiftDrag.y1 = c.fy; markOverlayDirty(); return; }
    if (S.rightDown) { paintBarrier(c); markDirty(); return; }
    if (S.pointer) { S.pointer = c; markDirty(); }
  });
  viewCanvas.addEventListener('pointerup', (e) => {
    if (S.pointerId !== null && e.pointerId !== S.pointerId) return;
    if (!S.u || S.crashed || isBusy()) {
      S.pointer = null;
      S.pointerId = null;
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
        S.pointerId = null;
        S.rightDown = false;
        markDirty();
        return;
      }
      if (S.scenario === 2 && S.u.gauge_group() > 1) S.u.inject_dirac_colour_packet(d.x0, d.y0, readFinite('s-dsig', 12, 3, 60), kx, ky, readInt('inj-colour', 0, 0, 2));
      else if (S.scenario === 2) S.u.inject_dirac_packet(d.x0, d.y0, readFinite('s-dsig', 12, 3, 60), kx, ky, readInt('dirac-band', 1, -1, 1));
      else if (S.scenario === 0 && S.u.gauge_group() > 1) S.u.inject_colour_wavepacket(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200) * 10, kx, ky, 0, readInt('inj-colour', 0, 0, 2));
      else if (S.scenario === 0) S.u.inject_wavepacket(x, y, depthAt(x, y), readFinite('s-br', 6, 2, 20), readFinite('s-ba', 20, 1, 200) * 10, kx, ky, 0, 0);
      markDirty();
    }
    S.pointer = null;
    S.pointerId = null;
    S.rightDown = false;
  });

  // ResizeObserver for canvas container and diagnostics canvas coalesced into a single rAF (M-6)
  if (typeof ResizeObserver !== 'undefined') {
    let pendingWrap = false;
    let pendingDiag = false;
    let roRaf = null;
    const flushResize = () => {
      roRaf = null;
      if (pendingWrap) {
        pendingWrap = false;
        resizeOverlay();
        markOverlayDirty();
      }
      if (pendingDiag) {
        pendingDiag = false;
        resizeDiag();
        if (S.u && !S.crashed && !isBusy()) drawDiag();
        redrawVisibleExperimentPlots();
      }
    };
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        if (entry.target === $('canvas-wrap')) pendingWrap = true;
        else if (entry.target === diag) pendingDiag = true;
      }
      if (roRaf === null) {
        roRaf = typeof requestAnimationFrame === 'function'
          ? requestAnimationFrame(flushResize)
          : setTimeout(flushResize, 16);
      }
    });
    if ($('canvas-wrap')) ro.observe($('canvas-wrap'));
    if (diag) ro.observe(diag);
  } else {
    window.addEventListener('resize', () => {
      resizeDiag();
      redrawVisibleExperimentPlots();
      resizeOverlay();
      if (S.u && !S.crashed && !isBusy()) drawDiag();
      markOverlayDirty();
    });
  }
}

// ---------------------------------------------------------------- post-boot simulation controls (H-6)
export function bindSimulationControls() {
  for (const [id, fn, digits, mutates, dirtyKind] of SLIDER_SPECS) {
    bindSlider(id, fn, digits, mutates, dirtyKind);
  }
  if (S.u) {
    applyAllSliders();
    S.u.set_brightness_gamma(readFinite('s-gamma', 0.45, 0.1, 2));
  }

  const gravSlider = $('s-gamma-g');
  const gravOut = $('o-gamma-g');
  gravSlider.addEventListener('input', (e) => {
    if (e.isTrusted && (isBusy() || S.crashed)) return;
    gravOut.textContent = gravGamma().toExponential(1);
    applyGravity();
  });

  setPlacement(S.place);
  window.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && S.place) {
      setPlacement(null);
      showToast(bi('Modo de colocación cancelado.', 'Placement mode cancelled.'), 'w-info');
    }
  });

  bindEmAndGaugeControls(setPlacement);
  bindHiggsAndWallsControls();
  bindGravityAndSimControls();
  bindPhase7Controls();
  bindPhase8Controls();
  bindPhase9To11Controls();
  bindPointerAndResizeControls(setPlacement);
}
