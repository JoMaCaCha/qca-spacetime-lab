// Phase 8: Classical Standard Model & flavour mixing.

import {
  $,
  readFinite,
  readInt,
  fmt,
  e3,
} from '../utils.js';
import {
  bi,
} from '../i18n.js';
import {
  SM_SPECIES,
  S,
  markDirty,
  showToast,
  depthAt,
} from '../state.js';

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
    if (cfg.ng === 3) {
      cfg.ng = 1;
      $('sm-gen').value = '1';
      u.set_scenario_sm(1, cfg.quarks, cfg.colour, cfg.g, cfg.gp, cfg.gs);
      const retryMsg = u.take_message();
      if (retryMsg) {
        showToast(retryMsg, 'w-warn');
        return;
      }
    } else {
      return;
    }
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
    showToast(bi('Sin quarks: solo ν_L, e_L y e_R.', 'No quarks: only ν_L, e_L, and e_R.'), 'w-warn');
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
    if (S.sol.length !== 0 || S.solCount !== 0) {
      S.sol = [];
      S.solCount = 0;
      S.solVersion++;
    }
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
    const gs = (x, why) => (!Number.isFinite(x) ? `— (${why})` : e3(x));
    const ms = Array.from(u.sm_masses()).map((x) => fmt(x, 3));
    lines[2] = !Number.isFinite(gr[1])
      ? bi('residuos de Gauss: — (bosones fijos: campos externos)', 'Gauss residuals: — (fixed gauge bosons: external fields)')
      : bi(
        `residuos de Gauss: SU(3) ${gs(gr[0], 'color fijo')}   SU(2) ${gs(gr[1], 'no finito')}   U(1)_Y ${gs(gr[2], 'no finito')}`,
        `Gauss residuals: SU(3) ${gs(gr[0], 'fixed color')}   SU(2) ${gs(gr[1], 'non-finite')}   U(1)_Y ${gs(gr[2], 'non-finite')}`,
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
    const nf = S.flavourN || (n.length >= 3 && n[2] > 0 ? 3 : 2);
    const flJ = nf === 3 ? fmt(u.flavour_jarlskog(), 4) : '';
    lines.push(bi(
      `sabores: e ${fmt(n[0], 4)}   μ ${fmt(n[1], 4)}${nf === 3 ? `   τ ${fmt(n[2], 4)}` : ''}${nf === 3 ? `   J = ${flJ}` : ''}`,
      `flavors: e ${fmt(n[0], 4)}   μ ${fmt(n[1], 4)}${nf === 3 ? `   τ ${fmt(n[2], 4)}` : ''}${nf === 3 ? `   J = ${flJ}` : ''}`,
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
