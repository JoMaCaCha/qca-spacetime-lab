// Phase 7: Dirac 3D, Weyl, optical light metric, Kaplan 4+1D domain wall, and Nordström conformal gravity.

import {
  $,
  hasOwn,
  readFinite,
  readInt,
  pushCapped,
  minImage,
  quad3,
  fmt,
} from '../utils.js';
import {
  bi,
} from '../i18n.js';
import {
  ALL,
  S,
  octx,
  markDirty,
  f32view,
  U,
  depthAt,
} from '../state.js';

export const SPIN_DIR = Object.freeze({ z: [0, 0, 1], '-z': [0, 0, -1], x: [1, 0, 0] });

export function applyPacketSpin(kx, ky, kz) {
  const v = $('pk-spin').value;
  if (v === 'hel' && Math.hypot(kx, ky, kz) > 1e-9) S.u.set_packet_spin(kx, ky, kz);
  else {
    const d = hasOwn(SPIN_DIR, v) ? SPIN_DIR[v] : [0, 0, 1];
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
  const l = readInt('kap-l', 64, 16, 256);
  const m0 = readFinite('kap-m', 0.3, 0, 1.5);
  const k1 = readFinite('kap-k1', 0.1, -Math.PI, Math.PI);
  const k2 = readFinite('kap-k2', 0, -Math.PI, Math.PI);
  const k3 = readFinite('kap-k3', 0, -Math.PI, Math.PI);
  const fixed = Boolean($('kap-fixed') && $('kap-fixed').checked);
  S.u.set_scenario_kaplan(l, m0, k1, k2, k3, fixed);
  S.kapCfg = { l: S.u.kaplan_length(), m0, k1, k2, k3, fixed };
}

export function applyNordstrom() {
  if (!S.u || S.scenario !== 2 || S.dim !== 2) return;
  const k = readInt('nord-kind', 0, 0, 2);
  const a = readFinite('s-nord', -0.05, -0.1, 0.1);
  S.u.set_conformal_potential(k, a, S.W / 2, S.H / 2, S.W / 8);
  S.nordKind = k;
  S.nordHist = [];
}

export function readLightQ() {
  return readFinite('s-lq', 0.4, 0.1, 0.5);
}

export function phase7Click(c) {
  const sc = S.scenario;
  if (sc === 2 && S.dim === 3) { spinorInject(c.fx, c.fy, depthAt(c.x, c.y)); return true; }
  if (sc === 3) { spinorInject(c.fx, c.fy, S.dim === 3 ? depthAt(c.x, c.y) : 0); return true; }
  if (sc === 4) { S.u.inject_light_packet(c.fx, c.fy, 10, 20, readLightQ()); S.lightTraj = []; return true; }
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
  if (sc === 2 && S.dim === 2 && S.nordKind !== 0) {
    if (stepChanged) {
      const rawX = u.center_of_mass(0);
      if (Number.isFinite(rawX)) {
        const prev = S.nordHist.length ? S.nordHist[S.nordHist.length - 1][1] : rawX;
        const unwrapped = S.nordHist.length && S.W > 0 ? prev + minImage(rawX - prev, S.W) : rawX;
        pushCapped(S.nordHist, [u.time_step(), unwrapped], 60);
      }
    }
  }
  if (sc >= 3 || (sc === 2 && S.dim === 3)) {
    if (stepChanged) {
      pushCapped(S.hist, { t: u.time_step(), ipr: sc === 2 || sc === 3 ? u.ipr() : 0, n: 0 }, 600);
      if (S.sol.length !== 0 || S.solCount !== 0) {
        S.sol = [];
        S.solCount = 0;
        S.solVersion++;
      }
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
    const fixedOrd = u.dirac_order_fixed();
    const sNorm = fmt(u.spinor_norm(), 6);
    const s0 = fmt(u.spinor_spin(0), 3);
    const s1 = fmt(u.spinor_spin(1), 3);
    const s2 = fmt(u.spinor_spin(2), 3);
    const c0 = fmt(u.part_centroid(ALL, 0), 1);
    const c1 = fmt(u.part_centroid(ALL, 1), 1);
    const c2 = fmt(u.part_centroid(ALL, 2), 1);
    const mStr = U.energy(u.mass());
    lines[1] = bi(
      `Dirac 3D (4 componentes${g > 1 ? ` × ${g} colores, SU(${g})` : ''}): orden ${fixedOrd ? 'fijo (x, y, z)' : 'alternado'}   norma = ${sNorm}`,
      `Dirac 3D (4 components${g > 1 ? ` × ${g} colors, SU(${g})` : ''}): ${fixedOrd ? 'fixed (x, y, z)' : 'alternating'} order   norm = ${sNorm}`,
    );
    lines[2] = bi(
      `⟨Σ⟩ = (${s0}, ${s1}, ${s2})   centroide = (${c0}, ${c1}, ${c2})`,
      `⟨Σ⟩ = (${s0}, ${s1}, ${s2})   centroid = (${c0}, ${c1}, ${c2})`,
    );
    lines[3] = bi(
      `m = ${mStr}   c = 1 celda/paso   ω(k = 0) = m${S.bandPop !== undefined && g === 1 && !S.stringOn ? `   población de la banda +1 (FFT, con A = 0) = ${fmt(S.bandPop, 4)}` : ''}`,
      `m = ${mStr}   c = 1 cell/step   ω(k = 0) = m${S.bandPop !== undefined && g === 1 && !S.stringOn ? `   +1 band population (FFT, A = 0) = ${fmt(S.bandPop, 4)}` : ''}`,
    );
  }
  if (sc === 3) {
    const wVar = u.weyl_variant();
    const wv = bi(
      ['orden fijo', 'orden alternado', 'bombeos de Higashikawa'][wVar],
      ['fixed order', 'alternating order', 'Higashikawa spin-pumps'][wVar],
    );
    const wKz = S.dim === 2 ? fmt(u.weyl_kz(), 3) : '';
    const sNorm = fmt(u.spinor_norm(), 6);
    const s0 = fmt(u.spinor_spin(0), 3);
    const s1 = fmt(u.spinor_spin(1), 3);
    const s2 = fmt(u.spinor_spin(2), 3);
    const c0 = fmt(u.part_centroid(ALL, 0), 1);
    const c1 = fmt(u.part_centroid(ALL, 1), 1);
    const c2 = S.dim === 3 ? fmt(u.part_centroid(ALL, 2), 1) : '';
    const acLen = S.autoCollect > 0 ? u.autocorrelation_length() : 0;
    lines[1] = bi(
      `Weyl (2 componentes, ${wv})${S.dim === 2 ? `   k_z = ${wKz}` : ''}   norma = ${sNorm}`,
      `Weyl (2 components, ${wv})${S.dim === 2 ? `   k_z = ${wKz}` : ''}   norm = ${sNorm}`,
    );
    lines[2] = bi(
      `⟨σ⟩ = (${s0}, ${s1}, ${s2})   centroide = (${c0}, ${c1}${S.dim === 3 ? ', ' + c2 : ''})`,
      `⟨σ⟩ = (${s0}, ${s1}, ${s2})   centroid = (${c0}, ${c1}${S.dim === 3 ? ', ' + c2 : ''})`,
    );
    lines[3] = bi(
      `sin masa: h = σ·k cerca de k = 0 (c = 1)${S.autoCollect > 0 ? `   autocorrelación: ${acLen} / 4096 pasos` : ''}`,
      `massless: h = σ·k near k = 0 (c = 1)${S.autoCollect > 0 ? `   autocorrelation: ${acLen} / 4096 steps` : ''}`,
    );
  }
  if (sc === 4) {
    const lRounds = u.light_rounds();
    const lc0 = u.light_centroid(0);
    const lc1 = u.light_centroid(1);
    const nAt = (Number.isFinite(lc0) && Number.isFinite(lc1) && S.W > 0 && S.H > 0)
      ? fmt(u.light_index_at(((Math.round(lc0) % S.W) + S.W) % S.W, ((Math.round(lc1) % S.H) + S.H) % S.H), 4)
      : '—';
    lines[1] = bi(
      `Luz: ${lRounds} rondas (4 pasos de caminata cada una)   c₀ = cos θ₀/2 = ${fmt(Math.cos(0.3) / 2, 4)} celdas/paso`,
      `Light: ${lRounds} rounds (4 walk steps each)   c₀ = cos θ₀/2 = ${fmt(Math.cos(0.3) / 2, 4)} cells/step`,
    );
    lines[2] = bi(
      `centroide (sin envolver) = (${fmt(lc0, 1)}, ${fmt(lc1, 1)})   n en el centroide = ${nAt}`,
      `centroid (unwrapped) = (${fmt(lc0, 1)}, ${fmt(lc1, 1)})   n at centroid = ${nAt}`,
    );
    lines[3] = bi(
      'fermión sin masa en la métrica óptica ds² = dt² − n(r)²·dx² (no es conformemente plana)',
      'massless fermion in optical metric ds² = dt² − n(r)²·dx² (not conformally flat)',
    );
  }
  if (sc === 5) {
    const kLen = u.kaplan_length();
    const kcfg = S.kapCfg || { m0: 0.3, k1: 0.1, k2: 0, k3: 0 };
    const kc0 = fmt(u.kaplan_chirality(0), 3);
    const kw0 = fmt(u.kaplan_wall_fraction(0), 3);
    const kc1 = fmt(u.kaplan_chirality(1), 3);
    const kw1 = fmt(u.kaplan_wall_fraction(1), 3);
    lines[1] = bi(
      `Kaplan 4+1D: tira de L_s = ${kLen} en la quinta dirección, k físico = (${fmt(kcfg.k1, 2)}, ${fmt(kcfg.k2, 2)}, ${fmt(kcfg.k3, 2)}), m₀ = ±${fmt(kcfg.m0, 2)}`,
      `Kaplan 4+1D: 5th-dim strip L_s = ${kLen}, physical k = (${fmt(kcfg.k1, 2)}, ${fmt(kcfg.k2, 2)}, ${fmt(kcfg.k3, 2)}), m₀ = ±${fmt(kcfg.m0, 2)}`,
    );
    lines[2] = bi(
      `⟨γ⁵⟩ en la pared A = ${kc0} (norma ${kw0})   en la pared B = ${kc1} (norma ${kw1})`,
      `⟨γ⁵⟩ on wall A = ${kc0} (norm ${kw0})   on wall B = ${kc1} (norm ${kw1})`,
    );
    lines[3] = bi(
      'cada pared atrapa un Weyl: levógiro en A, dextrógiro en B (velocidad cos m₀)',
      'each wall traps a Weyl mode: left-handed on A, right-handed on B (speed cos m₀)',
    );
  }
  if (sc === 2 && S.dim === 2 && S.nordKind !== 0 && S.nordHist.length > 10) {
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
    let nb = u.autocorrelation_spectrum();
    if (typeof u.autocorrelation_spectrum_len === 'function') {
      nb = Math.min(nb, Math.floor(u.autocorrelation_spectrum_len() / 2));
    }
    S.autoSpec = nb > 0 ? Array.from(f32view(u.autocorrelation_spectrum_ptr(), 2 * nb)) : [];
    u.stop_autocorrelation();
    S.autoCollect = 0;
    markDirty();
  }
}
