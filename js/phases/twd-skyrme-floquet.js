// Phase 10: Wilson-Dirac 3D, Skyrmions, and Anomalous Floquet edge states.

import {
  $,
  readFinite,
  readInt,
  pushCapped,
  fmt,
  e3,
} from '../utils.js';
import {
  bi,
} from '../i18n.js';
import {
  S,
  markDirty,
  showToast,
  depthAt,
} from '../state.js';

export function twdConfigure() {
  const u = S.u;
  const m = readFinite('s-twm', 0.1, 0, 2);
  const dt = readFinite('s-twdt', 0.3, 0.01, 0.8);
  const q = readFinite('s-twq', 0, 0, 2);
  const dyn = $('twd-dyn').checked && q > 0;
  const ok = u.set_scenario_twd(m, 1, dt, q, dyn);
  const msg = u.take_message();
  if (msg) showToast(msg, 'w-warn');
  if (ok === false) return;
  S.twdCfg = { m, dt, q, dyn };
  u.inject_twd_packet(S.W / 2, S.H / 2, S.D / 2, 2.5, 0.4, 0, 0, 1);
  markDirty();
}

export function skyInit(b) {
  const h = readFinite('sky-h', 0.2, 0.1, 1.0);
  S.u.skyrme_init(b, h, b === 2 ? 5.5 : 5);
  const centered = Boolean($('sky-cen') && $('sky-cen').checked);
  if (centered) S.u.skyrme_set_centered(true);
  S.skyCentered = centered;
  S.skyB = undefined;
  S.bandPop = undefined;
  markDirty();
}

export function flqConfigure() {
  const lat = readInt('flq-lat', 0, 0, 1);
  S.u.floquet_anomalous_init(lat, lat === 0 ? 20 : 3, $('flq-dis').checked ? 1 : 0);
  S.u.floquet_inject(0, lat === 0 ? 11 : 13);
  markDirty();
}

export function phase10Click(c) {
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

export function phase10Analysis(stepChanged) {
  if (S.scenario < 7 || S.scenario > 9) return false;
  if (stepChanged) {
    pushCapped(S.hist, { t: S.u.time_step(), ipr: 0, n: 0 }, 600);
    if (S.sol.length !== 0 || S.solCount !== 0) {
      S.sol = [];
      S.solCount = 0;
      S.solVersion++;
    }
  }
  return true;
}

export function phase10HUD(lines) {
  const u = S.u;
  const sc = S.scenario;
  if (sc === 7) {
    const cfg = S.twdCfg || { m: 0.1, dt: 0.3, q: 0, dyn: false };
    const tNorm = fmt(u.twd_norm(), 9);
    lines[1] = bi(
      `Dirac 3D sin dobladores (Wilson–Dirac, r = 1): m = ${fmt(cfg.m, 2)}, dt = ${fmt(cfg.dt, 2)} (avanza dt celdas por paso), q = ${fmt(cfg.q, 2)}   norma = ${tNorm}`,
      `Doubler-free 3D Dirac (Wilson–Dirac, r = 1): m = ${fmt(cfg.m, 2)}, dt = ${fmt(cfg.dt, 2)} (advances dt cells per step), q = ${fmt(cfg.q, 2)}   norm = ${tNorm}`,
    );
    if (cfg.dyn && cfg.q > 0) {
      const tRes = e3(u.twd_gauss_residual());
      lines[2] = bi(`U(1) dinámico: residuo de Gauss ${tRes}`, `dynamic U(1): Gauss residual ${tRes}`);
    } else {
      lines[2] = bi('sin campo (o fondo fijo)', 'no field (or fixed background)');
    }
    lines[3] = bi(
      'un solo Dirac en K = 0; dobladores con la masa de Wilson m + 2r·(número de componentes π)',
      'single Dirac mode at K = 0; doublers lifted by Wilson mass m + 2r·(number of π components)',
    );
  }
  if (sc === 8) {
    const sStep = u.time_step();
    const sGrid = u.skyrme_grid();
    const sEn = fmt(u.skyrme_energy(), 5);
    lines[1] = bi(
      `Skyrme: iteración ${sStep} de L-BFGS, malla ${sGrid}³   E/12π² por barión = ${sEn} (cota de Faddeev–Bogomolny: 1)`,
      `Skyrme: L-BFGS iteration ${sStep}, ${sGrid}³ grid   E/12π² per baryon = ${sEn} (Faddeev–Bogomolny bound: 1)`,
    );
    if (S.frame % 30 === 0 || S.skyB === undefined) S.skyB = u.skyrme_charge();
    lines[2] = bi(
      `carga bariónica B = ${fmt(S.skyB, 4)}   ${S.skyCentered ? 'derivada centrada: los dameros no cuestan energía' : 'media de las diferencias hacia delante y hacia atrás'}`,
      `baryon charge B = ${fmt(S.skyB, 4)}   ${S.skyCentered ? 'centered derivative: checkerboards cost zero energy' : 'average of forward and backward differences'}`,
    );
    lines[3] = bi(
      'unidades de Manton: energía F_π/(4e), longitud 2/(eF_π)',
      'Manton units: energy F_π/(4e), length 2/(eF_π)',
    );
  }
  if (sc === 9) {
    const m = u.floquet_max_site();
    const fSize = u.floquet_size();
    const fStep = u.time_step();
    lines[1] = bi(
      `Floquet anómalo: ${fSize}×${fSize}, período ${fStep}   sitio más probable (${m[0]}, ${m[1]}) con ${fmt(m[2], 4)}   norma ${fmt(m[3], 6)}`,
      `Anomalous Floquet: ${fSize}×${fSize}, period ${fStep}   peak site (${m[0]}, ${m[1]}) at ${fmt(m[2], 4)}   norm ${fmt(m[3], 6)}`,
    );
    lines[2] = bi(
      'interior: cada partícula vuelve a su sitio tras cuatro pasos; borde: avanza 2 celdas por período en un solo sentido',
      'bulk: every particle returns to its site after 4 steps; edge: chiral transport of 2 cells per period',
    );
    lines[3] = '';
  }
}

export function phase10Warnings(warn) {
  if (S.scenario === 7) warn.push(['w-info', bi(
    'No es una caminata de tipo luz: avanza dt celdas por paso. El término de Wilson mezcla L y R, así que no sirve para el acoplamiento quiral del W (§2.25).',
    'Not a lightlike walk: advances dt cells per step. The Wilson term mixes L and R, so it cannot directly model chiral W couplings (§2.25).',
  )]);
  if (S.scenario === 8) warn.push(['w-info', bi(
    'Teoría efectiva de piones (Skyrme), no QCD: los quarks y los gluones no aparecen y el campo de piones se pone a mano (§2.26).',
    'Effective pion theory (Skyrme), not QCD: quarks and gluons do not appear and the pion field is put in by hand (§2.26).',
  )]);
  if (S.scenario === 9) warn.push(['w-info', bi(
    'La quiralidad nace del forzamiento y vive en las fronteras; el compañero de quiralidad contraria está en la otra frontera (§2.27).',
    'Chirality emerges from periodic driving and lives on boundaries; the opposite-chirality partner resides on the opposite edge (§2.27).',
  )]);
}
