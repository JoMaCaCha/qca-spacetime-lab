// Layer 3: Scenario engines for Phases 7, 8, 10, 11 (Dirac 3D/Weyl/Light/Kaplan, SM, Wilson-Dirac, Skyrmions, Floquet, Analog Gravity).

import {
  $,
  readFinite,
  readInt,
  quad3,
  fmt,
  e3,
} from './utils.js';
import {
  bi,
} from './i18n.js';
import {
  drawAxes,
} from './plots.js';
import {
  ALL,
  SM_SPECIES,
  S,
  octx,
  dctx,
  markDirty,
  isBusy,
  f32view,
  f64view,
  showToast,
  U,
  clearAnalogTimer,
  resetHistory,
  refreshVortices,
  depthAt,
} from './state.js';
import {
  DEF,
  SCEN_DEF,
  sliderSet,
  emDefaults,
  applyGroupUI,
  higgsUI,
  scenarioPanels,
  createUniverse,
  seedSoup,
} from './universe.js';

// ---------------------------------------------------------------- Phase 7: Dirac 3D, Weyl, light, Kaplan, Nordström
export const SPIN_DIR = { z: [0, 0, 1], '-z': [0, 0, -1], x: [1, 0, 0] };

export function applyPacketSpin(kx, ky, kz) {
  const v = $('pk-spin').value;
  if (v === 'hel' && Math.hypot(kx, ky, kz) > 1e-9) S.u.set_packet_spin(kx, ky, kz);
  else {
    const d = SPIN_DIR[v] || [0, 0, 1];
    S.u.set_packet_spin(d[0], d[1], d[2]);
  }
}

export function spinorInject(x, y, z, kx = 0, ky = 0, kz = 0) {
  applyPacketSpin(kx, ky, kz);
  const sig = Math.min(readFinite('s-dsig', 12, 3, 60), 12);
  const band = S.scenario === 3 ? 1 : (readInt('dirac-band', 1, -1, 1) < 0 ? -1 : 1);
  S.u.inject_dirac_packet_3d(x, y, z, sig, kx, ky, kz, band, readInt('inj-colour', 0, 0, 2));
}


export function applyKaplan() {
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

export function applyNordstrom() {
  if (!S.u || S.scenario !== 2 || S.dim !== 2) return;
  const k = readInt('nord-kind', 0, 0, 2);
  const a = readFinite('s-nord', -0.05, -0.1, 0.1);
  S.u.set_conformal_potential(k, a, S.W / 2, S.H / 2, S.W / 8);
  S.nordHist = [];
}

export function phase7Click(c) {
  const sc = S.scenario;
  if (sc === 2 && S.dim === 3) { spinorInject(c.fx, c.fy, depthAt(c.x, c.y)); return true; }
  if (sc === 3) { spinorInject(c.fx, c.fy, S.dim === 3 ? depthAt(c.x, c.y) : 0); return true; }
  if (sc === 4) { S.u.inject_light_packet(c.fx, c.fy, 10, 20, readFinite('s-lq', 0.4, 0.1, 0.5)); S.lightTraj = []; return true; }
  return sc === 5;
}

export function phase7Drag(d, kx, ky) {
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

export function phase7Analysis(stepChanged) {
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

export function phase7HUD(lines) {
  const u = S.u;
  const sc = S.scenario;
  if (sc === 2 && S.dim === 3) {
    const g = u.gauge_group();
    lines[1] = bi(
      `Dirac 3D (4 componentes${g > 1 ? ` × ${g} colores, SU(${g})` : ''}): orden ${u.dirac_order_fixed() ? 'fijo (x, y, z)' : 'alternado'}   norma = ${fmt(u.spinor_norm(), 6)}`,
      `Dirac 3D (4 components${g > 1 ? ` × ${g} colors, SU(${g})` : ''}): ${u.dirac_order_fixed() ? 'fixed (x, y, z)' : 'alternating'} order   norm = ${fmt(u.spinor_norm(), 6)}`,
    );
    lines[2] = bi(
      `⟨Σ⟩ = (${fmt(u.spinor_spin(0), 3)}, ${fmt(u.spinor_spin(1), 3)}, ${fmt(u.spinor_spin(2), 3)})   centroide = (${fmt(u.part_centroid(ALL, 0), 1)}, ${fmt(u.part_centroid(ALL, 1), 1)}, ${fmt(u.part_centroid(ALL, 2), 1)})`,
      `⟨Σ⟩ = (${fmt(u.spinor_spin(0), 3)}, ${fmt(u.spinor_spin(1), 3)}, ${fmt(u.spinor_spin(2), 3)})   centroid = (${fmt(u.part_centroid(ALL, 0), 1)}, ${fmt(u.part_centroid(ALL, 1), 1)}, ${fmt(u.part_centroid(ALL, 2), 1)})`,
    );
    lines[3] = bi(
      `m = ${U.energy(u.mass())}   c = 1 celda/paso   ω(k = 0) = m${S.bandPop !== undefined && g === 1 && !S.stringOn ? `   población de la banda +1 (FFT, con A = 0) = ${fmt(S.bandPop, 4)}` : ''}`,
      `m = ${U.energy(u.mass())}   c = 1 cell/step   ω(k = 0) = m${S.bandPop !== undefined && g === 1 && !S.stringOn ? `   +1 band population (FFT, A = 0) = ${fmt(S.bandPop, 4)}` : ''}`,
    );
  }
  if (sc === 3) {
    const wv = bi(
      ['orden fijo', 'orden alternado', 'bombeos de Higashikawa'][u.weyl_variant()],
      ['fixed order', 'alternating order', 'Higashikawa spin-pumps'][u.weyl_variant()],
    );
    lines[1] = bi(
      `Weyl (2 componentes, ${wv})${S.dim === 2 ? `   k_z = ${fmt(u.weyl_kz(), 3)}` : ''}   norma = ${fmt(u.spinor_norm(), 6)}`,
      `Weyl (2 components, ${wv})${S.dim === 2 ? `   k_z = ${fmt(u.weyl_kz(), 3)}` : ''}   norm = ${fmt(u.spinor_norm(), 6)}`,
    );
    lines[2] = bi(
      `⟨σ⟩ = (${fmt(u.spinor_spin(0), 3)}, ${fmt(u.spinor_spin(1), 3)}, ${fmt(u.spinor_spin(2), 3)})   centroide = (${fmt(u.part_centroid(ALL, 0), 1)}, ${fmt(u.part_centroid(ALL, 1), 1)}${S.dim === 3 ? ', ' + fmt(u.part_centroid(ALL, 2), 1) : ''})`,
      `⟨σ⟩ = (${fmt(u.spinor_spin(0), 3)}, ${fmt(u.spinor_spin(1), 3)}, ${fmt(u.spinor_spin(2), 3)})   centroid = (${fmt(u.part_centroid(ALL, 0), 1)}, ${fmt(u.part_centroid(ALL, 1), 1)}${S.dim === 3 ? ', ' + fmt(u.part_centroid(ALL, 2), 1) : ''})`,
    );
    lines[3] = bi(
      `sin masa: h = σ·k cerca de k = 0 (c = 1)${S.autoCollect > 0 ? `   autocorrelación: ${u.autocorrelation_length()} / 4096 pasos` : ''}`,
      `massless: h = σ·k near k = 0 (c = 1)${S.autoCollect > 0 ? `   autocorrelation: ${u.autocorrelation_length()} / 4096 steps` : ''}`,
    );
  }
  if (sc === 4) {
    lines[1] = bi(
      `Luz: ${u.light_rounds()} rondas (4 pasos de caminata cada una)   c₀ = cos θ₀/2 = ${fmt(Math.cos(0.3) / 2, 4)} celdas/paso`,
      `Light: ${u.light_rounds()} rounds (4 walk steps each)   c₀ = cos θ₀/2 = ${fmt(Math.cos(0.3) / 2, 4)} cells/step`,
    );
    const nAt = fmt(u.light_index_at(((Math.round(u.light_centroid(0)) % S.W) + S.W) % S.W, ((Math.round(u.light_centroid(1)) % S.H) + S.H) % S.H), 4);
    lines[2] = bi(
      `centroide (sin envolver) = (${fmt(u.light_centroid(0), 1)}, ${fmt(u.light_centroid(1), 1)})   n en el centroide = ${nAt}`,
      `centroid (unwrapped) = (${fmt(u.light_centroid(0), 1)}, ${fmt(u.light_centroid(1), 1)})   n at centroid = ${nAt}`,
    );
    lines[3] = bi(
      'fermión sin masa en la métrica óptica ds² = dt² − n(r)²·dx² (no es conformemente plana)',
      'massless fermion in optical metric ds² = dt² − n(r)²·dx² (not conformally flat)',
    );
  }
  if (sc === 5) {
    lines[1] = bi(
      `Kaplan 4+1D: tira de L_s = ${u.kaplan_length()} en la quinta dirección, k físico = (${$('kap-k1').value}, ${$('kap-k2').value}, ${$('kap-k3').value}), m₀ = ±${$('kap-m').value}`,
      `Kaplan 4+1D: 5th-dim strip L_s = ${u.kaplan_length()}, physical k = (${$('kap-k1').value}, ${$('kap-k2').value}, ${$('kap-k3').value}), m₀ = ±${$('kap-m').value}`,
    );
    lines[2] = bi(
      `⟨γ⁵⟩ en la pared A = ${fmt(u.kaplan_chirality(0), 3)} (norma ${fmt(u.kaplan_wall_fraction(0), 3)})   en la pared B = ${fmt(u.kaplan_chirality(1), 3)} (norma ${fmt(u.kaplan_wall_fraction(1), 3)})`,
      `⟨γ⁵⟩ on wall A = ${fmt(u.kaplan_chirality(0), 3)} (norm ${fmt(u.kaplan_wall_fraction(0), 3)})   on wall B = ${fmt(u.kaplan_chirality(1), 3)} (norm ${fmt(u.kaplan_wall_fraction(1), 3)})`,
    );
    lines[3] = bi(
      'cada pared atrapa un Weyl: levógiro en A, dextrógiro en B (velocidad cos m₀)',
      'each wall traps a Weyl mode: left-handed on A, right-handed on B (speed cos m₀)',
    );
  }
  if (sc === 2 && S.dim === 2 && readInt('nord-kind', 0, 0, 2) !== 0 && S.nordHist.length > 10) {
    const h = S.nordHist;
    const f = quad3(h.map((p) => p[0] - h[0][0]), h.map((p) => p[1]));
    const x = h[h.length - 1][1];
    const om = (x0) => u.conformal_omega_at(x0, S.H / 2);
    lines.push(bi(
      `Nordström: Φ en el paquete = ${fmt(om(x) - 1, 4)}   aceleración medida = ${fmt(2 * f.c2, 3)}   −∂Φ/∂x = ${fmt(-(om(x + 1) - om(x - 1)) / 2, 3)} celdas/paso²`,
      `Nordström: Φ at packet = ${fmt(om(x) - 1, 4)}   measured acceleration = ${fmt(2 * f.c2, 3)}   −∂Φ/∂x = ${fmt(-(om(x + 1) - om(x - 1)) / 2, 3)} cells/step²`,
    ));
  }
}

export function phase7Overlay(sx, sy, dpr) {
  if (S.scenario === 4 && S.lightTraj && S.lightTraj.length > 1) {
    octx.fillStyle = '#f2cc60';
    octx.beginPath();
    const d2 = 2 * dpr;
    for (let i = 0; i < S.lightTraj.length; i++) {
      const pt = S.lightTraj[i];
      const xx = ((pt[0] % S.W) + S.W) % S.W;
      const yy = ((pt[1] % S.H) + S.H) % S.H;
      octx.rect(xx * sx - dpr, yy * sy - dpr, d2, d2);
    }
    octx.fill();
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

export function phase7Frame(advanced) {
  const u = S.u;
  if (S.scenario === 4 && advanced && !S.paused) {
    S.lightTraj.push([u.light_centroid(0), u.light_centroid(1)]);
    if (S.lightTraj.length > 4400) S.lightTraj = S.lightTraj.slice(-4000);
  }
  if (S.autoCollect > 0 && u.autocorrelation_length() >= S.autoCollect) {
    const nb = u.autocorrelation_spectrum();
    S.autoSpec = Array.from(f32view(u.autocorrelation_spectrum_ptr(), 2 * nb));
    u.stop_autocorrelation();
    S.autoCollect = 0;
    markDirty();
  }
}

// ---------------------------------------------------------------- Phase 8: Classical Standard Model & flavour mixing
export function smConfigure() {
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

export function smYukawa() {
  if (S.u && S.scenario === 6 && S.smCfg && S.smCfg.ng === 1) {
    S.u.set_yukawa_sm(
      readFinite('s-sye', 0.4, 0, 1),
      readFinite('s-syd', 0.3, 0, 1),
      readFinite('s-syu', 0.5, 0, 1),
    );
  }
}

export function smRandomYukawa(real) {
  if (!real || S.smYseed === undefined) S.smYseed = (Math.random() * 2 ** 31) >>> 0;
  const m = S.u.random_yukawa_matrices(S.smYseed, real);
  S.u.set_yukawa_matrices_sm(m.slice(0, 18), m.slice(18, 36), m.slice(36, 54));
}

export function smSeed() {
  const u = S.u;
  u.clear();
  u.set_packet_norm(1);
  u.inject_sm_packet(1, 0.3 * S.W, 0.5 * S.H, 0.5 * S.D, 2.5, 0.4, 0, 0, 0);
  if (S.smCfg.quarks) u.inject_sm_packet(3, 0.7 * S.W, 0.5 * S.H, 0.5 * S.D, 2.5, -0.4, 0, 0, 0);
  u.sm_store_gauss_reference();
}

export function smInject(x, y, z, kx, ky, kz) {
  const sp = readInt('sm-species', 0, 0, 6);
  if (!S.smCfg || (!S.smCfg.quarks && sp >= 3)) {
    showToast('Sin quarks: solo ν_L, e_L y e_R.', 'w-warn');
    return;
  }
  S.u.set_packet_norm(1);
  S.u.inject_sm_packet(sp, x, y, z, 2.5, kx, ky, kz, readInt('sm-qcol', 0, 0, 2));
  S.u.sm_store_gauss_reference();
}

export const parseList = (s) => s.split(/[,;\s]+/).filter(Boolean).map(Number);

export function flavourInject(x, k0) {
  S.u.inject_flavour_packet(x, Math.max(6, S.W / 16), k0, readInt('fl-f', 0, 0, 2));
}

export function phase8Click(c) {
  if (S.scenario === 6) { smInject(c.fx, c.fy, depthAt(c.x, c.y), 0, 0, 0); return true; }
  if (S.scenario === 2 && S.dim === 2 && S.flavourOn) {
    flavourInject(c.fx, readFinite('fl-k', 0.5, -Math.PI, Math.PI));
    return true;
  }
  return false;
}

export function phase8Drag(d, kx, ky) {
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

export function phase8Analysis(stepChanged) {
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

export function phase8HUD(lines) {
  const u = S.u;
  if (S.scenario === 6 && S.smCfg) {
    const c = S.smCfg;
    const gr = u.sm_gauss_residuals();
    const s2 = c.gp * c.gp / (c.g * c.g + c.gp * c.gp);
    const spNorms = SM_SPECIES.map((s, i) => `${s} ${fmt(u.species_norm(i), 3)}`).join('  ');
    lines[1] = bi(
      `Modelo estándar clásico: ${c.ng} ${c.ng > 1 ? 'generaciones' : 'generación'}${c.quarks ? ' con quarks' : ', solo leptones'}   normas: ${spNorms}`,
      `Classical Standard Model: ${c.ng} ${c.ng > 1 ? 'generations' : 'generation'}${c.quarks ? ' with quarks' : ', leptons only'}   norms: ${spNorms}`,
    );
    const gs = (x, why) => (Number.isNaN(x) ? `— (${why})` : x.toExponential(2));
    const ms = Array.from(u.sm_masses()).map((x) => fmt(x, 3));
    lines[2] = Number.isNaN(gr[1])
      ? bi('residuos de Gauss: — (bosones fijos: campos externos)', 'Gauss residuals: — (fixed gauge bosons: external fields)')
      : bi(
        `residuos de Gauss: SU(3) ${gs(gr[0], 'color fijo')}   SU(2) ${gs(gr[1], '')}   U(1)_Y ${gs(gr[2], '')}`,
        `Gauss residuals: SU(3) ${gs(gr[0], 'fixed color')}   SU(2) ${gs(gr[1], '')}   U(1)_Y ${gs(gr[2], '')}`,
      );
    lines[3] = bi(
      `g = ${fmt(c.g, 2)}   g′ = ${fmt(c.gp, 2)} (sin²θ_W = ${fmt(s2, 4)})   g_s = ${fmt(c.gs, 2)}   v = 1   masas y·v: e ${ms.slice(0, c.ng).join(', ')}; d ${ms.slice(c.ng, 2 * c.ng).join(', ')}; u ${ms.slice(2 * c.ng).join(', ')}; ν sin masa`,
      `g = ${fmt(c.g, 2)}   g′ = ${fmt(c.gp, 2)} (sin²θ_W = ${fmt(s2, 4)})   g_s = ${fmt(c.gs, 2)}   v = 1   masses y·v: e ${ms.slice(0, c.ng).join(', ')}; d ${ms.slice(c.ng, 2 * c.ng).join(', ')}; u ${ms.slice(2 * c.ng).join(', ')}; ν massless`,
    );
    if (c.ng === 3) {
      const v = u.ckm();
      lines.push(`|V_CKM| = [${[0, 1, 2].map((i) => [0, 1, 2].map((j) => fmt(v[3 * i + j], 4)).join(' ')).join(' | ')}]   J = ${fmt(v[9], 6)}`);
    }
  }
  if (S.scenario === 2 && S.dim === 2 && S.flavourOn) {
    const n = u.flavour_norms();
    const nf = readInt('fl-n', 0, 0, 3);
    lines.push(bi(
      `sabores: e ${fmt(n[0], 4)}   μ ${fmt(n[1], 4)}${nf === 3 ? `   τ ${fmt(n[2], 4)}` : ''}${nf === 3 ? `   J = ${fmt(u.flavour_jarlskog(), 4)}` : ''}`,
      `flavors: e ${fmt(n[0], 4)}   μ ${fmt(n[1], 4)}${nf === 3 ? `   τ ${fmt(n[2], 4)}` : ''}${nf === 3 ? `   J = ${fmt(u.flavour_jarlskog(), 4)}` : ''}`,
    ));
  }
}

export function phase8Warnings(warn) {
  if (S.scenario === 6) {
    warn.push(['w-info', bi(
      'Teoría clásica de campos: un campo por especie, sin estadística de Fermi ni creación de pares. Los dobladores de la red también se acoplan a los W, así que la teoría gauge quiral no es exacta en la red, y la anomalía (cuántica) no se simula (§2.21).',
      'Classical field theory: one field per species, no Fermi statistics or pair creation. Lattice doublers also couple to W bosons, so chiral gauge symmetry is not exact on the lattice and quantum anomalies are not simulated (§2.21).',
    )]);
  }
}


// ---------------------------------------------------------------- Phase 10: Wilson-Dirac, Skyrmions, Anomalous Floquet
export function twdConfigure() {
  const u = S.u;
  const q = readFinite('s-twq', 0, 0, 2);
  u.set_scenario_twd(readFinite('s-twm', 0.1, 0, 2), 1, readFinite('s-twdt', 0.3, 0.01, 0.8), q, $('twd-dyn').checked && q > 0);
  const msg = u.take_message();
  if (msg) { showToast(msg, 'w-warn'); return; }
  u.inject_twd_packet(S.W / 2, S.H / 2, S.D / 2, 2.5, 0.4, 0, 0, 1);
  markDirty();
}

export function skyInit(b) {
  const h = readFinite('sky-h', 0.2, 0.1, 1.0);
  S.u.skyrme_init(b, h, b === 2 ? 5.5 : 5);
  if ($('sky-cen').checked) S.u.skyrme_set_centered(true);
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
    S.hist.push({ t: S.u.time_step(), ipr: 0, n: 0 });
    if (S.hist.length > 600) S.hist.shift();
    S.sol = [];
    S.solCount = 0;
    S.solVersion++;
  }
  return true;
}

export function phase10HUD(lines) {
  const u = S.u;
  const sc = S.scenario;
  if (sc === 7) {
    lines[1] = bi(
      `Dirac 3D sin dobladores (Wilson–Dirac, r = 1): m = ${$('s-twm').value}, dt = ${$('s-twdt').value} (avanza dt celdas por paso), q = ${$('s-twq').value}   norma = ${fmt(u.twd_norm(), 9)}`,
      `Doubler-free 3D Dirac (Wilson–Dirac, r = 1): m = ${$('s-twm').value}, dt = ${$('s-twdt').value} (advances dt cells per step), q = ${$('s-twq').value}   norm = ${fmt(u.twd_norm(), 9)}`,
    );
    lines[2] = $('twd-dyn').checked && readFinite('s-twq', 0, 0, 2) > 0
      ? bi(`U(1) dinámico: residuo de Gauss ${e3(u.twd_gauss_residual())}`, `dynamic U(1): Gauss residual ${e3(u.twd_gauss_residual())}`)
      : bi('sin campo (o fondo fijo)', 'no field (or fixed background)');
    lines[3] = bi(
      'un solo Dirac en K = 0; dobladores con la masa de Wilson m + 2r·(número de componentes π)',
      'single Dirac mode at K = 0; doublers lifted by Wilson mass m + 2r·(number of π components)',
    );
  }
  if (sc === 8) {
    lines[1] = bi(
      `Skyrme: iteración ${u.time_step()} de L-BFGS, malla ${u.skyrme_grid()}³   E/12π² por barión = ${fmt(u.skyrme_energy(), 5)} (cota de Faddeev–Bogomolny: 1)`,
      `Skyrme: L-BFGS iteration ${u.time_step()}, ${u.skyrme_grid()}³ grid   E/12π² per baryon = ${fmt(u.skyrme_energy(), 5)} (Faddeev–Bogomolny bound: 1)`,
    );
    if (S.frame % 30 === 0 || S.skyB === undefined) S.skyB = u.skyrme_charge();
    lines[2] = bi(
      `carga bariónica B = ${fmt(S.skyB, 4)}   ${$('sky-cen').checked ? 'derivada centrada: los dameros no cuestan energía' : 'media de las diferencias hacia delante y hacia atrás'}`,
      `baryon charge B = ${fmt(S.skyB, 4)}   ${$('sky-cen').checked ? 'centered derivative: checkerboards cost zero energy' : 'average of forward and backward differences'}`,
    );
    lines[3] = bi(
      'unidades de Manton: energía F_π/(4e), longitud 2/(eF_π)',
      'Manton units: energy F_π/(4e), length 2/(eF_π)',
    );
  }
  if (sc === 9) {
    const m = u.floquet_max_site();
    lines[1] = bi(
      `Floquet anómalo: ${u.floquet_size()}×${u.floquet_size()}, período ${u.time_step()}   sitio más probable (${m[0]}, ${m[1]}) con ${fmt(m[2], 4)}   norma ${fmt(m[3], 6)}`,
      `Anomalous Floquet: ${u.floquet_size()}×${u.floquet_size()}, period ${u.time_step()}   peak site (${m[0]}, ${m[1]}) at ${fmt(m[2], 4)}   norm ${fmt(m[3], 6)}`,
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

// ---------------------------------------------------------------- Phase 11: Analog gravity
export const AN_GRID = ['2d-512', '2d-512', '2d-160', '3d-96', null];
export const AN_SPF = [50, 1, 20, 1, 1];
export const AN_HELP = [
  'Tira de 512 × 1 (el sector k_y = 0), m = 1,4: onda plana de la banda en k₀ = 2π·16/512 con ρ̄ = 0,5; g baja a g_sub/8 en una región de 10 celdas (supersónica, Mach 2,45) y V(x) deja la onda plana estacionaria. En el toro la región tiene un horizonte negro a la entrada y uno blanco a la salida: con la dispersión superlumínica de Bogoliubov es un láser de agujero negro (Corley y Jacobson, 1999). La vista es la cascada de δn/ρ̄ (tiempo hacia abajo, la región supersónica teñida). Con m = 0,5 la resonancia paramétrica de §2.7 sería 6 veces más rápida y lo taparía.',
  'Tira de 512 × 1, m = 1,35, región supersónica de 240 celdas formada con una rampa smoothstep de 6000 pasos (el horizonte aparece hacia el paso 3700). El vacío cuántico entra como medio cuanto por modo de Bogoliubov (Wigner truncado) y su covarianza se propaga exactamente con la jacobiana del paso, sin ruido. El mapa es ξ·G(x, x′)/ρ̄ (x′ horizontal, x vertical, ±0,05): el lóbulo negativo que sale del horizonte es el fonón de Hawking (aguas arriba) correlacionado con su compañero (aguas abajo). Con un salto brusco aparece el Hawking estimulado.',
  'Disco de muros de R = 76 = 9,5ξ (m = 1,4, ξ = 8) con un vórtice de carga 2 y una semilla cuadrupolar de 10⁻³. Dentro de r_e = 3,17ξ (círculo amarillo) la velocidad azimutal supera a la del sonido local: es la ergorregión. Con R/ξ en la ventana de ~8,6–10,5 el vórtice se divide en dos de carga 1: los modos de energía negativa atrapados en la ergorregión se reflejan en el borde y crecen (Giacomelli y Carusotto, 2020). Fuera de las ventanas es estable.',
  'Dos anillos de R = 20 en 96³ (m = 0,5, g = −0,03), separados 44 en z y 18 en y, con circulaciones que los acercan. Reconectan hacia el paso 675 de forma suave a la escala ξ (en el fluido de Euler sería una singularidad) y se separan más deprisa de lo que se acercan. Encima se dibujan las líneas localizadas con precisión de subcelda, una componente por color.',
  'El vacío de Dirac restringido a un intervalo es térmico respecto al generador de su flujo conforme, con T = 1/2π (Bisognano y Wichmann, 1975): cerca de cada borde el generador es el de Rindler, el efecto Unruh. Se calcula con el mar lleno de Wilson–Dirac 1D (r = 1, m = 0) en la cadena infinita (integral en k) y el generador de red con pesos x(ℓ − x)/ℓ; con dt > 0, el mar de Floquet del Trotter simétrico de §2.25.',
];

export function analogUI() {
  const st = readInt('an-setup', 0, 0, 4);
  for (let k = 0; k < 5; k++) {
    document.querySelectorAll('.an-s' + k).forEach((e) => { e.hidden = k !== st; });
  }
}

export function analogEnsureGrid() {
  const g = AN_GRID[readInt('an-setup', 0, 0, 4)];
  if (g && S.grid !== g) {
    createUniverse(g);
    $('grid').value = g;
  }
}

export function analogConfigure() {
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
        if (S.crashed || isBusy() || S.scenario !== 10 || !S.an || S.an.setup !== st || S.u !== u) return;
        try {
          S.an.fluid = Array.from(u.analog_fluid_info(st === 2 ? 1024 : 96));
          if (st === 2 && Number.isFinite(S.an.fluid[4]) && S.an.fluid[4] > 0) {
            S.an.re = Array.from(f64view(u.vortex_radial_bdg(2, Math.min(76, S.W / 2 - 2) / S.an.fluid[4], 2), 2));
          }
          markDirty();
        } catch (err) {
          console.error('Analog background probe error:', err);
        }
      }, 80);
    }
  }
  $('an-help').textContent = AN_HELP[st];
  $('an-out').textContent = (st === 2 || st === 3) && !S.labRunning ? 'calculando la tasa paramétrica del fondo…' : '';
  resetHistory();
  markDirty();
}

export function phase11Click() {
  return S.scenario === 10;
}

export function phase11Analysis(stepChanged) {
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

export function phase11HUD(lines) {
  if (S.scenario !== 10 || !S.an) return;
  const u = S.u;
  const a = S.an;
  if (a.setup <= 1 && a.info) {
    const i = a.info;
    lines[1] = bi(
      `${a.setup === 0 ? 'Láser de agujero negro' : 'Hawking espontáneo (por lotes)'}: tira de ${i[0]} × 1, m = ${fmt(i[12], 3)} (m* = ${fmt(i[13], 3)}), k₀ = ${fmt(i[14], 4)}   v = ${fmt(i[1], 5)}   c_s = ${fmt(i[2], 5)} y ${fmt(i[3], 5)}   Mach ${fmt(i[4], 3)} (subsónica) y ${fmt(i[5], 3)} (supersónica)`,
      `${a.setup === 0 ? 'Black-hole laser' : 'Spontaneous Hawking (batch)'}: ${i[0]} × 1 strip, m = ${fmt(i[12], 3)} (m* = ${fmt(i[13], 3)}), k₀ = ${fmt(i[14], 4)}   v = ${fmt(i[1], 5)}   c_s = ${fmt(i[2], 5)} & ${fmt(i[3], 5)}   Mach ${fmt(i[4], 3)} (subsonic) & ${fmt(i[5], 3)} (supersonic)`,
    );
    lines[2] = bi(
      `ξ = ${fmt(i[6], 3)} y ${fmt(i[7], 3)}   horizontes: negro en x = ${fmt(i[8], 2)}, blanco en x = ${fmt(i[9], 2)}   tasa paramétrica del fondo: ${e3(i[15])} y ${e3(i[16])} por paso`,
      `ξ = ${fmt(i[6], 3)} & ${fmt(i[7], 3)}   horizons: black at x = ${fmt(i[8], 2)}, white at x = ${fmt(i[9], 2)}   background parametric rate: ${e3(i[15])} & ${e3(i[16])} per step`,
    );
    lines[3] = a.setup === 0
      ? bi(
        `paso ${fmt(u.strip_time(), 0)}: desviación del fondo ‖ψ − e^{iφ}ψ₀‖ = ${e3(u.background_deviation())} (‖ψ₀‖ = ${fmt(Math.sqrt(i[11]), 2)}); crece a la tasa del BdG (≈ 2,85·10⁻⁴ por paso)`,
        `step ${fmt(u.strip_time(), 0)}: background deviation ‖ψ − e^{iφ}ψ₀‖ = ${e3(u.background_deviation())} (‖ψ₀‖ = ${fmt(Math.sqrt(i[11]), 2)}); grows at BdG rate (≈ 2.85e-4 per step)`,
      )
      : bi(
        `mapa ${u.hawking_map_size() ? `de ${u.hawking_map_size()}² filas en el paso ${a.mapT}${a.lobe ? `; lóbulo: v_d = ${fmt(a.lobe[0], 4)}, ξG/ρ̄ = ${e3(a.lobe[1])}` : ''}` : 'sin calcular: pulsa «Calcular el mapa»'}`,
        `map ${u.hawking_map_size() ? `${u.hawking_map_size()}² rows at step ${a.mapT}${a.lobe ? `; lobe: v_d = ${fmt(a.lobe[0], 4)}, ξG/ρ̄ = ${e3(a.lobe[1])}` : ''}` : 'not computed yet: click "Compute map"'}`,
      );
  }
  if ((a.setup === 2 || a.setup === 3) && a.fluid) {
    const f = a.fluid;
    lines[1] = bi(
      `superfluido: m = ${fmt(f[0], 3)} (m* = ${fmt(f[1], 3)})   g = ${fmt(f[2], 5)}   ρ̄ = ${fmt(f[3], 2)}   ξ = ${fmt(f[4], 3)}   c_s = ${fmt(f[5], 5)}   cuanto de circulación 2π/m* = ${fmt(f[6], 3)}   tasa paramétrica del fondo: ${Number.isFinite(f[7]) ? e3(f[7]) + ' por paso' : 'calculando…'}`,
      `superfluid: m = ${fmt(f[0], 3)} (m* = ${fmt(f[1], 3)})   g = ${fmt(f[2], 5)}   ρ̄ = ${fmt(f[3], 2)}   ξ = ${fmt(f[4], 3)}   c_s = ${fmt(f[5], 5)}   circulation quantum 2π/m* = ${fmt(f[6], 3)}   background parametric rate: ${Number.isFinite(f[7]) ? e3(f[7]) + ' per step' : 'computing…'}`,
    );
    if (a.setup === 2) {
      const n = a.a.length;
      const q = n ? a.a[n - 1] : NaN;
      const dp = n ? a.b[n - 1] : NaN;
      lines[2] = bi(
        `disco de R = ${fmt(Math.min(76, S.W / 2 - 2), 1)} = ${fmt(Math.min(76, S.W / 2 - 2) / f[4], 2)}ξ   ergorregión r_e = ${a.re ? fmt(a.re[0], 3) + 'ξ' : '…'}   BdG radial: Im ω = ${a.re ? fmt(a.re[1], 4) + '·ρ̄f′ = ' + e3(a.re[1] * f[3] * Math.abs(f[2]) / (1 + f[3]) ** 2) + ' por paso' : '…'}`,
        `disk R = ${fmt(Math.min(76, S.W / 2 - 2), 1)} = ${fmt(Math.min(76, S.W / 2 - 2) / f[4], 2)}ξ   ergoregion r_e = ${a.re ? fmt(a.re[0], 3) + 'ξ' : '…'}   radial BdG: Im ω = ${a.re ? fmt(a.re[1], 4) + '·ρ̄f′ = ' + e3(a.re[1] * f[3] * Math.abs(f[2]) / (1 + f[3]) ** 2) + ' per step' : '…'}`,
      );
      lines[3] = bi(
        `cuadrupolo del núcleo ${e3(q)}   dipolo/cuadrupolo ${e3(dp / q)}   vórtices ${S.vort.length}`,
        `core quadrupole ${e3(q)}   dipole/quadrupole ${e3(dp / q)}   vortices ${S.vort.length}`,
      );
    } else {
      const l = a.linfo || [];
      lines[2] = bi(
        `líneas de vórtice: ${l[0] ?? '…'} componentes, ${l[1] ?? '…'} puntos (subcelda), ${l[2] ?? '…'} fuera de las dos mayores   distancia mínima δ = ${l.length ? fmt(l[3], 3) : '…'} (0 = unidas)`,
        `vortex lines: ${l[0] ?? '…'} components, ${l[1] ?? '…'} points (sub-cell), ${l[2] ?? '…'} outside the two largest   min distance δ = ${l.length ? fmt(l[3], 3) : '…'} (0 = joined)`,
      );
      lines[3] = bi(
        'vista MIP de |ψ|²: las líneas se dibujan encima, un color por componente',
        'MIP view of |ψ|²: vortex lines overlaid, one color per component',
      );
    }
  }
  if (a.setup === 4) {
    lines[1] = bi(
      'Unruh de fermiones con el mar lleno: no usa la malla (panel de gravedad análoga y laboratorio de pares)',
      'Fermion Unruh effect with filled Dirac sea: does not use the main grid (analog gravity panel & pair lab)',
    );
    lines[2] = bi(
      'Wilson–Dirac 1D (r = 1, m = 0), cadena infinita por una integral en k (8192 puntos); generador con pesos x(ℓ − x)/ℓ',
      '1D Wilson–Dirac (r = 1, m = 0), infinite chain via k-integral (8192 pts); entanglement generator with weights x(ℓ − x)/ℓ',
    );
    lines[3] = bi(
      'T = 1/2π (Bisognano–Wichmann): cerca de cada borde, el generador es el de Rindler',
      'T = 1/2π (Bisognano–Wichmann): near each boundary the generator approaches the Rindler boost',
    );
  }
}

export function phase11Warnings(warn) {
  if (S.scenario !== 10) return;
  warn.push(['w-info', bi(
    'Gravedad análoga: la cinemática de campos en una métrica efectiva que fija el flujo, como en los experimentos con átomos fríos; no son las ecuaciones de Einstein y los horizontes no tienen entropía de Bekenstein–Hawking. Que la analogía funcione no prueba que el vacío sea un superfluido (§2.28).',
    'Analog gravity: field kinematics in a flow-fixed effective metric, as in ultracold-atom experiments; not Einstein’s equations, and horizons carry no Bekenstein–Hawking entropy. The analogy working does not imply the vacuum is a superfluid (§2.28).',
  )]);
}

export function phase11Diag(x1, y0, w, h) {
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

export function phase11Overlay(sx, sy, dpr) {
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
export function scenarioSeed(sc) {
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

export function applyScenario(sc, keepGrid = false) {
  if (!S.u) return false;
  if (sc === 4 && S.dim !== 2) { createUniverse('2d-700x400x1'); $('grid').value = S.grid; }
  if (sc === 6 && (S.dim !== 3 || S.W > 32)) { createUniverse('3d-24'); $('grid').value = S.grid; }
  if (sc === 7 && (S.dim !== 3 || S.W % 2 || S.H % 2 || S.D % 2 || S.W * S.H * S.D > 262144)) { createUniverse('3d-24'); $('grid').value = S.grid; }
  if (sc === 10 && !keepGrid) analogEnsureGrid();
  S.u.set_scenario(sc);
  const msg = S.u.take_message();
  if (msg) {
    showToast(msg, 'w-warn');
    $('scenario').value = String(S.scenario);
    return false;
  }
  if (sc !== 10) {
    clearAnalogTimer();
    S.an = null;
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

