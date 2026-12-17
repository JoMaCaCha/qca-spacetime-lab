// Layer 3: Scenario engines barrel for Phases 7, 8, 10, 11 + top-level scenario switching.

import {
  $,
} from './utils.js';
import {
  bi,
} from './i18n.js';
import {
  S,
  markDirty,
  consumeWasmMessage,
  resetHistory,
  showToast,
} from './state.js';
import {
  DEF,
  SCEN_DEF,
  sliderSet,
  emDefaults,
  applyGroupUI,
  higgsUI,
  clearPlacement,
  scenarioPanels,
  syncControlsFromUniverse,
  createUniverse,
  seedSoup,
} from './universe.js';

import {
  spinorInject,
  applyKaplan,
  readLightQ,
} from './phases/spinor-kaplan.js';
import {
  smConfigure,
} from './phases/sm-flavour.js';
import {
  twdConfigure,
  skyInit,
  flqConfigure,
} from './phases/twd-skyrme-floquet.js';
import {
  analogEnsureGrid,
  analogConfigure,
  cancelAnalogProbe,
} from './phases/analog.js';

export {
  SPIN_DIR,
  applyPacketSpin,
  spinorInject,
  applyKaplan,
  applyNordstrom,
  phase7Click,
  phase7Drag,
  phase7Analysis,
  phase7HUD,
  phase7Overlay,
  phase7Frame,
} from './phases/spinor-kaplan.js';

export {
  smConfigure,
  smYukawa,
  smRandomYukawa,
  smSeed,
  smInject,
  parseList,
  flavourInject,
  phase8Click,
  phase8Drag,
  phase8Analysis,
  phase8HUD,
  phase8Warnings,
} from './phases/sm-flavour.js';

export {
  twdConfigure,
  skyInit,
  flqConfigure,
  phase10Click,
  phase10Analysis,
  phase10HUD,
  phase10Warnings,
} from './phases/twd-skyrme-floquet.js';

export {
  AN_GRID,
  AN_SPF,
  AN_HELP,
  AN_HELP_EN,
  getAnalogHelp,
  analogUI,
  analogEnsureGrid,
  analogConfigure,
  cancelAnalogProbe,
  phase11Click,
  phase11Analysis,
  phase11HUD,
  phase11Warnings,
  phase11Diag,
  phase11Overlay,
} from './phases/analog.js';

// ---------------------------------------------------------------- scenarios
export function scenarioSeed(sc) {
  const u = S.u;
  if (sc === 2 && S.dim === 3) spinorInject(S.W / 2, S.H / 2, S.D / 2, 0.3, 0, 0);
  if (sc === 3) spinorInject(S.W / 2, S.H / 2, S.D / 2, 0.2, 0, 0);
  if (sc === 4) { u.set_light_index(0, 0, 0, 4); u.inject_light_packet(60, S.H / 2, 10, 20, readLightQ()); }
  if (sc === 5) { applyKaplan(); u.inject_kaplan_packet(0, 4); }
  if (sc === 6) smConfigure();
  if (sc === 7) twdConfigure();
  if (sc === 8) skyInit(1);
  if (sc === 9) flqConfigure();
  if (sc === 10) analogConfigure();
  markDirty();
}

export function applyScenario(sc, keepGrid = false) {
  if (!S.u) return false;
  if (sc === 4 && S.dim !== 2) {
    createUniverse('2d-700x400x1');
    $('grid').value = S.grid;
    showToast(bi('Escenario luz requiere malla 2D: ajustada a 700×400.', 'Light scenario requires a 2D grid: switched to 700×400.'), 'w-info');
  }
  if (sc === 6 && (S.dim !== 3 || S.W * S.H * S.D > 65536)) {
    createUniverse('3d-24');
    $('grid').value = S.grid;
    showToast(bi('Modelo estándar requiere malla 3D ≤ 65 536 celdas: ajustada a 24³.', 'Standard Model requires a 3D grid ≤ 65,536 cells: switched to 24³.'), 'w-info');
  }
  if (sc === 7 && (S.dim !== 3 || S.W % 2 || S.H % 2 || S.D % 2 || S.W * S.H * S.D > 262144)) {
    createUniverse('3d-24');
    $('grid').value = S.grid;
    showToast(bi('Motor sin dobladores requiere malla 3D par ≤ 64³: ajustada a 24³.', 'Doubler-free engine requires an even 3D grid ≤ 64³: switched to 24³.'), 'w-info');
  }
  if (sc === 10 && !keepGrid) analogEnsureGrid();
  if (sc >= 5 && sc <= 10 && typeof S.u.set_scenario_bare === 'function') {
    S.u.set_scenario_bare(sc);
  } else {
    S.u.set_scenario(sc);
  }
  const msg = consumeWasmMessage(S.u, 'w-warn');
  const actualSc = typeof S.u.scenario === 'function' ? S.u.scenario() : S.scenario;
  if (msg || actualSc !== sc) {
    S.scenario = actualSc;
    $('scenario').value = String(actualSc);
    if (typeof S.u.width === 'function') {
      syncControlsFromUniverse();
    }
    markDirty();
    return false;
  }
  if (sc !== 10) {
    cancelAnalogProbe();
    S.an = null;
  }
  clearPlacement();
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
  if ($('nord-kind')) $('nord-kind').value = '0';
  if ($('fl-n')) $('fl-n').value = '0';
  emDefaults();
  resetHistory();
  if (sc === 0) seedSoup();
  if (sc === 1) S.u.seed_uniform_background(0.5, 1e-3, (Math.random() * 2 ** 31) >>> 0);
  if (sc === 2 && S.dim === 2) S.u.inject_dirac_packet(S.W / 2, S.H / 2, 12, 0.3, 0, 1);
  scenarioPanels(sc);
  scenarioSeed(sc);
  syncControlsFromUniverse();
  if (sc !== 10) {
    if (d.spf) sliderSet('s-spf', d.spf);
    else if (sc === 2 && S.dim === 3) sliderSet('s-spf', 1);
  }
  markDirty();
  return true;
}
