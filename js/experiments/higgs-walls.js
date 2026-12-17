// Abelian/electroweak/adjoint Higgs, monopoles, domain walls, and flavour (Exps 37–47, 51, 63–65, 73, 78).

import {
  $,
  withAux,
  linFit,
  quadFit,
  peakFreq,
  ampsAt,
  minImage,
  wrapAngle,
  fmt,
  besselK0,
  forgacsF,
  leapOmega,
  unpackVortices,
} from '../utils.js';

export function registerHiggsWalls(api, helpers) {
  const {
    S,
    addExperiment,
    sliderSet,
    scenarioUniverse,
    f32view,
    readHiggsVortices,
    runInWorker,
    yieldFrame: nextFrame,
  } = api;
  const { auxUniverse, MS2, emOn, autoSpectrum, specPeaks, unwrapPeriodic } = helpers;

/** Universo del laboratorio con el U(1) dinámico (q, κ = 0,25, s), listo para set_higgs. */
function gaugeUniverse(ctx, grid, q, s = 1) { const u = ctx.universe(grid); u.set_field_substeps(s); u.set_em(2, q, 0.25); return u; }
function higgsVortices(u) {
  if (typeof readHiggsVortices === 'function') return readHiggsVortices(u);
  let n = Math.min(u.higgs_vortex_count(), 4096);
  if (typeof u.higgs_vortices_len === 'function') n = Math.min(n, Math.floor(u.higgs_vortices_len() / 3));
  return n > 0 ? unpackVortices(f32view(u.higgs_vortices_ptr(), 3 * n), n) : [];
}
const BPS_UNIT = 2 * Math.PI * 0.25;
/** n cuantos de flujo uniforme relajados (q, energía compacta, η = 0,02). */
async function relaxedFlux(ctx, grid, q, lam, nflux, steps, p0, p1, label, noise = 0.01, free = 0) {
  const u = gaugeUniverse(ctx, grid, q); u.set_compact_magnetic_energy(true); u.set_higgs(1, 1, lam); u.set_uniform_flux(nflux); u.add_higgs_noise(noise, 59);
  $('color-mode').value = '6'; u.set_render_mode(6);
  if (free) await ctx.run(free, 50, d => ctx.progress(p0 + (p1 - p0) * d / steps, label));
  u.set_relaxation(0.02);
  try {
    await ctx.run(steps - free, 50, d => ctx.progress(p0 + (p1 - p0) * (free + d) / steps, label));
  } finally {
    u.set_relaxation(0);
  }
  return u;
}

addExperiment({
  id: 37, title: 'Por qué el condensado de la caminata no sirve', desc: 'El escenario de vórtices (m = 0,5, g = −0,03, ρ̄ = 0,5) con el U(1) dinámico. Una onda de densidad en 256×4 da la frecuencia de plasma (bien); en 64² con ruido de 10⁻³, el campo crece de forma exponencial con γ ≈ ½·ω_p (mal), frente al control con q = 0. Después, el (k, ω) del modo que crece sobre la dispersión del fotón de red y la condición de resonancia de §3.16.',
  async run(ctx) {
    const rows = [], rho = 0.5, ms = MS2;
    // 1) frecuencia de plasma con una onda de densidad (k = 2π/256)
    const plasma = async (q, steps, f0, f1) => {
      const u = scenarioUniverse('2d-256x4', 1); u.seed_density_mode(rho, 1e-3, 1, 0); u.set_em(q > 0 ? 2 : 0, q, 0.25);
      const ys = []; await ctx.run(steps, 50, d => { ys.push(u.density_mode_cos(1)); ctx.progress(f0 + (f1 - f0) * d / steps); });
      return { ys, cs: u.sound_speed() };
    };
    const k = 2 * Math.PI / 256, wp = 0.05 * Math.sqrt(rho / ms);
    const a = await plasma(0.05, 500, 0, 0.15);
    const w1 = peakFreq(a.ys, 0.3 * wp, 2 * wp);
    const pred1 = Math.sqrt(wp * wp + (a.cs * k) ** 2);
    rows.push({ label: 'con carga (q = 0,05): onda de densidad con k = 2π/256', pred: `√(ω_p² + c_s²k²) = ${fmt(pred1, 4)} ± 3 % (ω_p = q·√(ρ̄/m*) = ${fmt(wp, 4)}; ref. 0,0339)`, meas: fmt(w1, 4), ok: Math.abs(w1 / pred1 - 1) < 0.03 });
    const b = await plasma(0, 4000, 0.15, 0.4);
    const w0 = peakFreq(b.ys, 0.2 * b.cs * k, 3 * b.cs * k);
    rows.push({ label: 'sin carga: la misma onda', pred: `sonido, c_s·k = ${fmt(b.cs * k, 5)} ± 15 % (ref. 0,0015)`, meas: fmt(w0, 5), ok: Math.abs(w0 / (b.cs * k) - 1) < 0.15 });
    // 2) la inestabilidad
    const grow = async (q, kappa, steps, f0, f1, snap) => {
      const u = scenarioUniverse('2d-64', 1); u.seed_uniform_background(rho, 1e-3, 56); u.set_em(2, q, kappa);
      const ls = []; await ctx.run(steps, 20, d => { ls.push(Math.log(Math.max(1e-300, u.em_e_rms()))); if (snap && d > snap[0] && d <= snap[1]) u.capture_field_snapshot(); ctx.progress(f0 + (f1 - f0) * d / steps); });
      return { u, ls };
    };
    const window = (ls) => { const lo = Math.min(...ls.slice(0, 20)) + 2, hi = Math.max(...ls) - 2; const st = ls.findIndex(v => v > lo), en = ls.findIndex(v => v > hi); return { st, en, g: st >= 0 && en > st + 5 ? linFit(ls.slice(st, en).map((_, i) => st + i), ls.slice(st, en)).b : 0 }; };
    const g1 = await grow(0.05, 0.25, 2000, 0.4, 0.6);
    const w = window(g1.ls);
    rows.push({ label: 'tasa de crecimiento del rms de E, q = 0,05', pred: `0,4–0,6 × ω_p (ref. 0,51; γ ≈ ½·q·√ρ̄)`, meas: `${fmt(w.g, 5)} = ${fmt(w.g / wp, 3)} × ω_p`, ok: w.g / wp > 0.4 && w.g / wp < 0.6 });
    const g0 = await grow(0, 0.25, 2000, 0.6, 0.75);
    const grew0 = Math.max(...g0.ls) - g0.ls[0];
    rows.push({ label: 'control con q = 0', pred: 'no crece', meas: `ln(E máx/E₀) = ${fmt(grew0, 3)}`, ok: grew0 < 1 });
    // 3) el modo que crece con fotones lentos (κ = 0,05): resonancia con las bandas de Grover
    const pre = await grow(0.05, 0.05, 2500, 0.75, 0.85);
    const wl = window(pre.ls);
    const g2 = await grow(0.05, 0.05, wl.en, 0.85, 1, [wl.en - 128, wl.en]);
    const m = g2.u.analyze_growing_mode(0.5);
    rows.push({ label: 'κ = 0,05 (c_γ = 0,22): tasa', pred: '> 0,3 × ω_p: amortiguar o frenar los fotones no lo arregla (ref. 0,63)', meas: `${fmt(wl.g / wp, 3)} × ω_p`, ok: wl.g / wp > 0.3 });
    rows.push({ label: 'modo que crece: k, ω y polarización', pred: 'transversal (longitudinal < 10 %), ω = ω_fotón(k) ± 3 % (ref. 0,256 frente a 0,248)', meas: `k = (${fmt(m[0], 3)}, ${fmt(m[1], 3)}), ω = ${fmt(m[2], 4)}, fotón ${fmt(m[4], 4)}, longitudinal ${fmt(m[3], 3)}`, ok: m[3] < 0.1 && Math.abs(m[2] / m[4] - 1) < 0.03 });
    rows.push({ label: 'resonancia ε₀ − ε_b(±k) = ω (módulo 2π)', pred: 'desajuste < 0,02 (ref. 0,006)', meas: `${fmt(m[5], 4)} (banda ${m[6]})`, ok: m[5] < 0.02 });
    const ts = g1.ls.map((_, i) => i);
    return {
      id: 37, rows, note: 'El Goldstone queda absorbido: con carga, la onda de densidad oscila a la frecuencia de plasma (es la mitad de Anderson del mecanismo de Higgs). Pero el condensado cargado es inestable: decae en un fotón transversal de red y en materia de otra banda, con ε₀ − ε_b(−k) = ω_fotón(k) módulo 2π. En el continuo ese canal está cerrado; en la red se abre porque las dispersiones están acotadas y se cruzan. En Grover no tiene arreglo, porque dos bandas recorren casi todo el círculo de cuasi-energía. Por eso el Higgs es un campo escalar aparte (§2.12).',
      plot: { xlabel: 'paso', ylabel: 'ln(rms de E)', series: [{ x: ts, y: g1.ls, label: 'q = 0,05' }, { x: ts, y: g0.ls.map(v => Math.max(v, -40)), label: 'q = 0', color: '#8b95a7' }] }
    };
  }
});

addExperiment({
  id: 38, title: 'El fotón adquiere masa', desc: 'Higgs abeliano (v = 1, κ = c² = 0,25, q = 0,1, λ = 0,005) en 256×4: ondas estacionarias del fotón (A_y), del Higgs (|φ|) y de la fase, con k = 2π·{1, 4, 16}/256 y 3000 pasos; la fase también sin carga. Frecuencias frente a la dispersión del leapfrog con m_γ, m_H o 0.',
  async run(ctx) {
    const ks = [1, 4, 16], rows = [], series = { 0: [], 1: [], 2: [], 3: [] }; let j = 0;
    for (const ki of ks) {
      for (const [kind, q, lab] of [[0, 0.1, 'fotón'], [1, 0.1, 'Higgs'], [2, 0.1, 'fase (con carga)'], [2, 0, 'fase (q = 0)']]) {
        const u = gaugeUniverse(ctx, '2d-256x4', q); u.set_higgs(1, 1, 0.005); u.seed_higgs_wave(kind, ki, 1e-3);
        const ys = []; await ctx.run(3000, 300, d => { ys.push(kind === 0 ? u.link_a(0, 0, 0, 1) : kind === 1 ? u.higgs_phi_at(0, 0, 0, 0) - 1 : Math.atan2(u.higgs_phi_at(0, 0, 0, 1), u.higgs_phi_at(0, 0, 0, 0))); ctx.progress((j + d / 3000) / 12, `k = ${ki}: ${lab}`); });
        const mm = u.higgs_masses(), k = 2 * Math.PI * ki / 256, mass = kind === 1 ? mm[1] : q > 0 ? mm[0] : 0;
        const pred = leapOmega(0.25, k, mass), w = peakFreq(ys, 0.3 * pred, 2 * pred);
        rows.push({ label: `k = 2π·${ki}/256, ${lab}`, pred: `${fmt(pred, 5)} ± 0,5 % (m = ${mass ? fmt(mass, 4) : '0'})`, meas: fmt(w, 5), ok: Math.abs(w / pred - 1) < 0.005 });
        series[j % 4].push([k, w]); j++;
      }
    }
    const kk = Array.from({ length: 50 }, (_, i) => 0.4 * i / 49);
    return {
      id: 38, rows, note: 'Con carga, el fotón tiene masa m_γ² = 2c²q²v² y la onda de fase (el Goldstone) oscila a esa misma frecuencia: se ha convertido en la polarización longitudinal del fotón masivo. Sin carga, la fase es un Goldstone sin masa, ω = c·k. El modo radial es el bosón de Higgs, m_H² = 4λv². Es el mecanismo de Higgs clásico; el Higgs se pone a mano.',
      plot: {
        xlabel: 'k', ylabel: 'ω', series: [
          { x: series[0].map(p => p[0]), y: series[0].map(p => p[1]), points: true, label: 'fotón' }, { x: series[1].map(p => p[0]), y: series[1].map(p => p[1]), points: true, label: 'Higgs', color: '#f0883e' },
          { x: series[2].map(p => p[0]), y: series[2].map(p => p[1]), points: true, label: 'fase con carga', color: '#3fb950' }, { x: series[3].map(p => p[0]), y: series[3].map(p => p[1]), points: true, label: 'fase sin carga', color: '#d2a8ff' },
          { x: kk, y: kk.map(k => leapOmega(0.25, k, Math.sqrt(0.005))), label: 'm_γ', color: '#8b95a7', dash: true }, { x: kk, y: kk.map(k => leapOmega(0.25, k, 0)), label: 'sin masa', color: '#555', dash: true }]
      }
    };
  }
});

addExperiment({
  id: 39, title: 'Meissner y cuantización del flujo', desc: 'Un cuanto de flujo repartido uniformemente en 128² (q = 0,1, energía compacta, punto de Bogomolny) y relajación (η = 0,02, 6000 pasos). El condensado lo concentra en un vórtice con flujo 2π/q, y B decae fuera como K₀(r/λ_L) (el ajuste usa r > 2λ_L, fuera del núcleo). Después, 4 cuantos en tipo II.',
  async run(ctx) {
    const u = await relaxedFlux(ctx, '2d-128', 0.1, 0.00125, 1, 6000, 0, 0.5, '1 cuanto');
    const vs = higgsVortices(u); const [vx, vy] = vs.length ? vs[0] : [64, 64];
    let fl = 0;
    const sumR = new Float64Array(41), cntR = new Uint32Array(41);
    for (let y = 0; y < 128; y++) {
      const dy = minImage(y + 0.5 - vy, 128);
      for (let x = 0; x < 128; x++) {
        const dx = minImage(x + 0.5 - vx, 128);
        const rr = Math.hypot(dx, dy);
        if (rr < 63) {
          const b = u.higgs_plaquette_b(x, y, 0, 0, 1);
          fl += b;
          const bin = Math.round(rr);
          if (bin >= 1 && bin <= 40 && Math.abs(rr - bin) < 0.5) {
            sumR[bin] += b;
            cntR[bin]++;
          }
        }
      }
    }
    fl *= 0.1 / (2 * Math.PI);
    // perfil de B frente a r y ajuste de K₀(r/λ) en 15 <= r <= 40
    const prof = [];
    for (let r = 1; r <= 40; r++) prof.push([r, cntR[r] > 0 ? sumR[r] / cntR[r] : NaN]);
    const fit = prof.filter(p => p[0] >= 15 && p[0] <= 40 && Number.isFinite(p[1]));
    let best = [Infinity, 7, 0];
    for (let lam = 3; lam <= 15; lam += 0.01) {
      let num = 0, den = 0;
      const ks = new Float64Array(fit.length);
      for (let i = 0; i < fit.length; i++) {
        const k0 = besselK0(fit[i][0] / lam);
        ks[i] = k0;
        num += fit[i][1] * k0;
        den += k0 * k0;
      }
      const A = den > 0 ? num / den : 0;
      let res = 0;
      for (let i = 0; i < fit.length; i++) {
        const diff = fit[i][1] - A * ks[i];
        res += diff * diff;
      }
      if (res < best[0]) best = [res, lam, A];
    }
    const lamL = u.higgs_masses()[2];
    const u4 = await relaxedFlux(ctx, '2d-128', 0.1, 0.005, 4, 12000, 0.5, 1, '4 cuantos (tipo II)');
    const v4 = higgsVortices(u4);
    return {
      id: 39, rows: [
        { label: 'vórtices con 1 cuanto', pred: 'exactamente 1, de devanado 1', meas: vs.map(v => v[2]).join(', ') || 'ninguno', ok: vs.length === 1 && vs[0][2] === 1 },
        { label: 'flujo a menos de r = 63 del vórtice', pred: '1 ± 0,005 × 2π/q (ref. 0,9993)', meas: fmt(fl, 5), ok: Math.abs(fl - 1) < 0.005 },
        { label: 'longitud de decaimiento de B (ajuste de K₀ en 15 < r < 40)', pred: `≈ λ_L = c/m_γ = ${fmt(lamL, 2)} ± 15 % (ref. 7,35–7,78)`, meas: fmt(best[1], 2), ok: Math.abs(best[1] / lamL - 1) < 0.15 },
        { label: 'vórtices con 4 cuantos (tipo II)', pred: '4, de devanado 1 cada uno', meas: `${v4.length}: ${v4.map(v => v[2]).join(', ')}`, ok: v4.length === 4 && v4.every(v => v[2] === 1) },
      ], note: 'Efecto Meissner: el condensado expulsa el campo magnético y lo deja en tubos (vórtices de Abrikosov–Nielsen–Olesen), cada uno con un cuanto de flujo 2π/q. Fuera del núcleo, B decae como K₀(r/λ_L). Con energía no compacta el flujo total de cada plano sería exactamente cero, así que hace falta la compacta para meter flujo neto en el toro.',
      plot: { xlabel: 'r (celdas)', ylabel: 'B', series: [{ x: prof.map(p => p[0]), y: prof.map(p => p[1]), points: true, label: 'medido' }, { x: prof.map(p => p[0]), y: prof.map(p => best[2] * besselK0(p[0] / best[1])), label: `K₀(r/${fmt(best[1], 2)})`, color: '#f0883e', dash: true }] }
    };
  }
});

addExperiment({
  id: 40, title: 'Tipo I, Bogomolny y tipo II', desc: 'Energía de 1 y de 4 cuantos de flujo relajados (128², q = 0,1) con m_H/m_γ = 0,5, 1 y 2 (λ = 0,0003, 0,00125 y 0,005). Energía por cuanto frente a 2π·c²·v²: atracción (tipo I), ninguna fuerza (Bogomolny) o repulsión (tipo II).',
  async run(ctx) {
    const cases = [[0.0003, 'tipo I (m_H/m_γ ≈ 0,5)'], [0.00125, 'Bogomolny (1)'], [0.005, 'tipo II (2)']], rows = [], pts1 = [], pts4 = [];
    let k = 0;
    for (const [lam, lab] of cases) {
      const u1 = await relaxedFlux(ctx, '2d-128', 0.1, lam, 1, 6000, k / 6, (k + 1) / 6, `${lab}: 1 cuanto`); k++;
      const e1 = u1.higgs_energy() / BPS_UNIT;
      const u4 = await relaxedFlux(ctx, '2d-128', 0.1, lam, 4, 12000, k / 6, (k + 1) / 6, `${lab}: 4 cuantos`); k++;
      const e4 = u4.higgs_energy() / BPS_UNIT / 4;
      pts1.push(e1); pts4.push(e4);
      const ref = { 0.0003: ['0,751', '0,643'], 0.00125: ['0,9995', '0,9996'], 0.005: ['1,339', '1,340'] }[lam];
      rows.push({ label: `${lab}: un vórtice aislado`, pred: lam === 0.00125 ? `2πc²v² ± 1 % (cota de Bogomolny; ref. ${ref[0]})` : lam < 0.001 ? `< 0,85 (ref. ${ref[0]})` : `> 1,2 (ref. ${ref[0]})`, meas: fmt(e1, 4), ok: lam === 0.00125 ? Math.abs(e1 - 1) < 0.01 : lam < 0.001 ? e1 < 0.85 : e1 > 1.2 });
      rows.push({ label: `${lab}: por cuanto con 4 cuantos`, pred: lam === 0.00125 ? 'igual al aislado ± 0,2 % (sin fuerza)' : lam < 0.001 ? '< 0,95 × aislado (atracción)' : '≥ aislado − 0,1 % (repulsión)', meas: `${fmt(e4, 4)} (${fmt(e4 / e1, 4)} × aislado; ref. ${ref[1]})`, ok: lam === 0.00125 ? Math.abs(e4 / e1 - 1) < 0.002 : lam < 0.001 ? e4 < 0.95 * e1 : e4 >= e1 * 0.999 });
    }
    return {
      id: 40, rows, note: 'En el punto de Bogomolny (m_H = m_γ) la energía de n vórtices es exactamente n·2πc²v²: no se atraen ni se repelen. En tipo I (m_H < m_γ) se atraen y el flujo se agrupa; en tipo II (m_H > m_γ) se repelen y forman una red de Abrikosov. Es la clasificación de los superconductores.',
      plot: { xlabel: 'caso (0 = tipo I, 1 = Bogomolny, 2 = tipo II)', ylabel: 'E / (2πc²v²)', series: [{ x: [0, 1, 2], y: pts1, points: true, label: '1 cuanto' }, { x: [0, 1, 2], y: pts4, points: true, label: 'por cuanto, 4 cuantos', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 41, title: 'Monopolos confinados (3D)', desc: '48³, q = 0,2, punto de Bogomolny (λ_L = ξ_H = 3,5), s = 2: dos monopolos externos ±2π/q a d = 8, 16 y 24, relajados (η = 0,03, 3000 pasos), con el Higgs (v = 1) y sin él (v = 0). E(d) lineal frente a Coulomb y la pendiente frente a la tensión del vórtice 2D. Tarda varios minutos.',
  async run(ctx) {
    const ds = [8, 16, 24], eh = [], ec = []; let k = 0;
    // tensión del vórtice 2D con los mismos parámetros
    const v2 = gaugeUniverse(ctx, '2d-96', 0.2, 2); v2.set_compact_magnetic_energy(true); v2.set_higgs(1, 1, 0.005); v2.set_uniform_flux(1); v2.add_higgs_noise(0.01, 61); v2.set_relaxation(0.03);
    await ctx.run(3000, 100, d => ctx.progress(0.05 * d / 3000, 'tensión del vórtice 2D'));
    const T = v2.higgs_energy(); let flux = [];
    for (const d of ds) {
      for (const vv of [1, 0]) {
        const u = gaugeUniverse(ctx, '3d-48', 0.2, 2); u.set_higgs(1, vv, 0.005); u.add_monopole_pair(24, 24, 24 - d / 2, d); u.set_relaxation(0.03);
        $('color-mode').value = '6'; u.set_render_mode(6);
        await ctx.run(3000, 6, s => ctx.progress(0.05 + 0.95 * (k + s / 3000) / 6, `d = ${d}, ${vv ? 'con' : 'sin'} Higgs`)); k++;
        (vv ? eh : ec).push(u.higgs_energy()); flux.push(u.higgs_plane_flux(24));
      }
    }
    const res = (xs, ys) => { const f = linFit(xs, ys); return Math.sqrt(ys.reduce((a, y, i) => a + (y - f.a - f.b * xs[i]) ** 2, 0) / ys.length); };
    const inv = ds.map(d => 1 / d), slope = (eh[2] - eh[1]) / 8;
    return {
      id: 41, rows: [
        { label: 'con Higgs: E(d)', pred: 'lineal (ref. 70,88, 83,96 y 96,55)', meas: eh.map(e => fmt(e, 2)).join(', '), ok: res(ds, eh) < res(inv, eh) },
        { label: 'con Higgs: pendiente entre d = 16 y 24', pred: `tensión del vórtice 2D T = ${fmt(T, 4)} ± 5 % (ref. 1,578 frente a 1,568)`, meas: fmt(slope, 4), ok: Math.abs(slope / T - 1) < 0.05 },
        { label: 'sin Higgs (v = 0): E(d)', pred: 'satura como Coulomb, E(24) − E(16) < 0,6·(E(16) − E(8)) (ref. 59,94, 61,30 y 61,88)', meas: ec.map(e => fmt(e, 2)).join(', '), ok: ec[2] - ec[1] < 0.6 * (ec[1] - ec[0]) && res(inv, ec) < res(ds, ec) },
        { label: 'flujo por el plano medio', pred: '1 × 2π/q (± 10⁻⁶)', meas: flux.map(f => fmt(f, 6)).join(', '), ok: flux.every(f => Math.abs(f - 1) < 1e-6) },
      ], note: 'En la fase de Higgs, el flujo de los monopolos va por un tubo de anchura fija (un vórtice) y la energía crece ∝ d: confinamiento lineal clásico de cargas <b>magnéticas</b>. Sin Higgs, el campo se abre y la energía satura como Coulomb. La conjetura de \'t Hooft y Mandelstam es que el vacío de QCD es un superconductor dual que confina cargas de color eléctricas por el mismo mecanismo; eso es cuántico y aquí no se reproduce: las cargas de color de §2.11 no se confinan.',
      plot: { xlabel: 'd', ylabel: 'E', series: [{ x: ds, y: eh, points: true, label: 'con Higgs' }, { x: ds, y: ec, points: true, label: 'sin Higgs', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 42, title: 'Electrodébil: W, Z, fotón y Weinberg', desc: 'Doblete SU(2)×U(1) en el vacío Φ = (0, v) (256×4, g = 0,3, g′ = 0,18, λ = 0,0056, 4000 pasos): ondas de W¹, de B y de W³ con k = 2π/256 y 2π·4/256. M_W, M_Z, el fotón sin masa, M_W/M_Z = cos θ_W y las pulsaciones de la mezcla.',
  async run(ctx) {
    const rows = []; let j = 0;
    const series = async (kind, ki, probe) => {
      const u = gaugeUniverse(ctx, '2d-256x4', 0, 1); u.set_electroweak_couplings(0.3, 0.18); u.set_higgs(2, 1, 0.0056); u.seed_higgs_wave(kind, ki, 1e-3);
      const ys = []; await ctx.run(4000, 400, d => { ys.push(probe === 0 ? u.colour_link_e(0, 0, 0, 1, 0) : probe === 1 ? u.colour_link_e(0, 0, 0, 1, 2) : probe === 2 ? u.link_e(0, 0, 0, 1) : u.higgs_phi_at(0, 0, 0, 2) - 1); ctx.progress((j + d / 4000) / 8); });
      j++; return { ys, m: u.higgs_masses() };
    };
    let plotB = null;
    for (const ki of [1, 4]) {
      const k = 2 * Math.PI * ki / 256;
      const w = await series(0, ki, 0), h = await series(3, ki, 3), b = await series(2, ki, 2), w3 = await series(1, ki, 1);
      const m = w.m, pw = leapOmega(0.25, k, m[0]), ph = leapOmega(0.25, k, m[3]), pg = leapOmega(0.25, k, 0), pz = leapOmega(0.25, k, m[1]);
      const mw = peakFreq(w.ys, 0.5 * pw, 1.5 * pw), mh = peakFreq(h.ys, 0.5 * ph, 1.5 * ph), mg = peakFreq(b.ys, 0.5 * pg, 1.5 * pg), mz = peakFreq(b.ys, 0.8 * pz, 1.2 * pz);
      for (const [lab, a, p] of [['W', mw, pw], ['Higgs', mh, ph], ['fotón', mg, pg], ['Z', mz, pz]]) rows.push({ label: `k = 2π·${ki}/256: ${lab}`, pred: `${fmt(p, 5)} ± 0,5 %`, meas: fmt(a, 5), ok: Math.abs(a / p - 1) < 0.005 });
      const c2 = m[2] ** 2, s2 = 1 - c2, ab = ampsAt(b.ys, [mg, mz]), a3 = ampsAt(w3.ys, [mg, mz]);
      rows.push({ label: `k = 2π·${ki}/256: onda de B, E_γ/E_Z`, pred: `cot²θ_W·ω_γ/ω_Z = ${fmt(c2 / s2 * mg / mz, 4)} ± 5 %`, meas: fmt(ab[0] / ab[1], 4), ok: Math.abs(ab[0] / ab[1] / (c2 / s2 * mg / mz) - 1) < 0.05 });
      rows.push({ label: `k = 2π·${ki}/256: onda de W³, E_γ/E_Z`, pred: `tan²θ_W·ω_γ/ω_Z = ${fmt(s2 / c2 * mg / mz, 4)} ± 5 %`, meas: fmt(a3[0] / a3[1], 4), ok: Math.abs(a3[0] / a3[1] / (s2 / c2 * mg / mz) - 1) < 0.05 });
      if (ki === 1) plotB = b.ys;
      if (ki === 1) rows.push({ label: 'M_W/M_Z', pred: `cos θ_W = g/√(g² + g′²) = ${fmt(m[2], 4)}`, meas: fmt(Math.sqrt(mw * mw - (pw * pw - m[0] * m[0])) / Math.sqrt(mz * mz - (pz * pz - m[1] * m[1])), 4), ok: null });
    }
    return {
      id: 42, rows, note: 'Con Φ = (0, v), los W y el Z ganan masa (M_W² = c²g²v²/2, M_Z² = c²(g² + g′²)v²/2) y la combinación A = sin θ_W·W³ + cos θ_W·B queda sin masa: es el fotón. Una onda solo de B (o solo de W³) es una mezcla de fotón y Z, y pulsa con las dos frecuencias. No hay fermiones: es el sector bosónico electrodébil, clásico.',
      plot: { xlabel: 'paso', ylabel: 'E_B,y en x = 0 (onda de B)', series: [{ x: plotB.map((_, t) => t), y: plotB, label: 'pulsación fotón + Z' }] }
    };
  }
});

addExperiment({
  id: 43, title: 'Un modo quiral por pared', desc: 'Espectro exacto del paso en una tira de W = 96 con m = ±0,3 (paredes en x = 24 y 72), calculado aparte para cada k_y sin simulación; después, un paquete en cada pared de 128² (σ = 8). Rama ω = ∓cos(m)·k_y, perfil e^{−κ|x|} con κ = atanh(sin m), y dos paquetes en sentidos opuestos.',
  async run(ctx) {
    const kys = Array.from({ length: 41 }, (_, i) => -0.6 + 1.2 * i / 40), br = [[], []], bulk = [];
    for (const [idx, ky] of kys.entries()) {
      // solo los estados por debajo del borde del volumen a este k_y y localizados en una pared
      const edge = Math.acos(Math.sqrt((Math.cos(0.3) * Math.cos(ky)) ** 2 + (Math.sin(0.3) * Math.sin(ky)) ** 2));
      const st = await runInWorker('dirac_strip_modes', [96, 0.3, -0.3, 48, ky, 0.95 * edge, 8]);
      for (let s = 0; s < st.length; s += 4) { if (st[s + 3] < 0.5) continue; const w = Math.abs(minImage(st[s + 1] - 24, 96)) < 10 ? 0 : 1; br[w].push([ky, st[s]]); }
      const sp = await runInWorker('dirac_strip_spectrum', [96, 0.3, 0.3, 0, ky]);
      bulk.push(sp.reduce((a, w) => Math.min(a, Math.abs(w)), Infinity));
      ctx.progress(0.4 * (idx + 1) / kys.length, `espectro k_y = ${fmt(ky, 2)}`);
      await nextFrame();
    }
    const fitV = (pts) => linFit(pts.filter(p => Math.abs(p[0]) < 0.2).map(p => p[0]), pts.filter(p => Math.abs(p[0]) < 0.2).map(p => p[1])).b;
    const v0 = fitV(br[0]), v1 = fitV(br[1]);
    let one = true;
    for (const ky of [0, 0.2]) {
      const st = await runInWorker('dirac_strip_modes', [96, 0.3, -0.3, 48, ky, 0.27, 8]);
      if (st.length !== 8) one = false;
    }
    const st0 = await runInWorker('dirac_strip_modes', [96, 0.3, -0.3, 48, 0.05, 0.27, 8]);
    const decay = (st0[2] + st0[6]) / 2;
    const vs = [];
    for (const [j, x] of [[0, 64], [1, 0]]) {
      const u = scenarioUniverse('2d-128', 2); u.set_mass(0.3); sliderSet('s-m', 0.3); u.set_domain_walls(0.3); u.inject_wall_packet(x, 64, 8, 0);
      $('color-mode').value = '3'; u.set_render_mode(3);
      let y0 = u.centroid_window(1, x, 64, 0, 200, 1), acc = 0, last = y0; const ts = [], ys = [];
      await ctx.run(160, 4, d => { const y = u.centroid_window(1, x, 64, 0, 200, 1); acc += minImage(y - last, 128); last = y; if (d % 4 === 0) { ts.push(d); ys.push(acc); } ctx.progress(0.4 + 0.6 * (j + d / 160) / 2); });
      vs.push(linFit(ts, ys).b);
    }
    return {
      id: 43, rows: [
        { label: 'estados en el hueco por k_y', pred: 'exactamente 1 por pared (k_y = 0 y 0,2)', meas: one ? '1 + 1' : 'otro número', ok: one },
        { label: 'velocidad de la rama en cada pared', pred: `∓cos m = ∓${fmt(Math.cos(0.3), 4)} ± 1 % (ref. 0,955)`, meas: `${fmt(v0, 4)} y ${fmt(v1, 4)}`, ok: v0 * v1 < 0 && [v0, v1].every(v => Math.abs(Math.abs(v) / Math.cos(0.3) - 1) < 0.01) },
        { label: 'tasa de decaimiento lejos de la pared', pred: `atanh(sin m) = ${fmt(Math.atanh(Math.sin(0.3)), 4)} ± 3 % (ref. 0,304)`, meas: fmt(decay, 4), ok: Math.abs(decay / Math.atanh(Math.sin(0.3)) - 1) < 0.03 },
        { label: 'paquetes en las dos paredes (128²)', pred: 'sentidos opuestos, |v| = cos m', meas: vs.map(v => fmt(v, 4)).join(' y '), ok: vs[0] * vs[1] < 0 && vs.every(v => Math.abs(Math.abs(v) / Math.cos(0.3) - 1) < 0.01) },
      ], note: 'Donde la masa cambia de signo, una pared de dominio atrapa un único modo que solo se propaga en un sentido (Jackiw y Rebbi, 1976; Kaplan, 1992). No contradice el teorema de Nielsen–Ninomiya: la quiralidad opuesta vive en la otra pared, así que la red, en conjunto, tiene las dos. La rama tiene además una copia de la misma quiralidad en la cuasi-energía π (las dos subredes de la caminata).',
      plot: { xlabel: 'k_y', ylabel: 'ω', series: [{ x: br[0].map(p => p[0]), y: br[0].map(p => p[1]), points: true, label: 'pared en x = 24' }, { x: br[1].map(p => p[0]), y: br[1].map(p => p[1]), points: true, label: 'pared en x = 72', color: '#f0883e' }, { x: kys, y: bulk, label: 'borde del volumen', color: '#8b95a7', dash: true }, { x: kys, y: bulk.map(v => -v), color: '#8b95a7', dash: true }] }
    };
  }
});

addExperiment({
  id: 44, title: 'Sin retrodispersión', desc: 'Un obstáculo de potencial gaussiano (σ = 3) con V = 0,3 y 0,6 a 40 celdas por delante del paquete, en 128×256 durante 120 pasos: sobre la pared quiral (m = ±0,3) y sobre un canal no quiral (m = 0 en 10 celdas y 0,5 fuera, con k_y = 0,3). Fracciones reflejada y transmitida cerca de la línea.',
  async run(ctx) {
    const rows = []; let j = 0;
    const run = async (chiral, V) => {
      const mk = () => { const u = scenarioUniverse('2d-128x256', 2); u.set_mass(0.3); if (chiral) u.set_domain_walls(0.3); else u.set_dirac_mass_shape(3, 0.5, 10, 1); return u; };
      const ky = chiral ? 0 : 0.3;
      const dir = withAux(auxUniverse(128, 256, 1), (p) => {
        p.set_scenario(2); p.set_mass(0.3);
        if (chiral) p.set_domain_walls(0.3); else p.set_dirac_mass_shape(3, 0.5, 10, 1);
        p.inject_wall_packet(64, 128, 8, ky);
        const y0 = p.centroid_window(1, 64, 128, 0, 300, 1); p.step_n(20);
        return Math.sign(minImage(p.centroid_window(1, 64, 128, 0, 300, 1) - y0, 256));
      });
      const u = mk(); u.inject_wall_packet(64, 128, 8, ky); const yo = 128 + 40 * dir; u.add_gaussian_potential(64, yo, 0, 3, V);
      $('color-mode').value = '3'; u.set_render_mode(3);
      await ctx.run(120, 4, d => ctx.progress((j + d / 120) / 3)); j++;
      let r = 0, t = 0, tot = 0;
      for (let y = 0; y < 256; y++) for (let x = 0; x < 128; x++) { const e = u.density_at(x, y, 0); tot += e; if (Math.abs(x - 64) > 10) continue; if (minImage(y - yo, 256) * dir > 3) t += e; else if (minImage(y - 128, 256) * dir < -5) r += e; }
      return [r / tot, t / tot];
    };
    for (const V of [0.3, 0.6]) { const [r, t] = await run(true, V); rows.push({ label: `pared quiral, V = ${V}`, pred: 'reflejado < 10⁻³ y transmitido > 0,9 (ref. 0,000 y 0,95)', meas: `${fmt(r, 5)} y ${fmt(t, 4)}`, ok: r < 1e-3 && t > 0.9 }); }
    const [r, t] = await run(false, 0.6);
    rows.push({ label: 'canal no quiral, V = 0,6', pred: 'reflejado > 0,3 (ref. 0,745)', meas: `${fmt(r, 4)} (transmitido ${fmt(t, 4)})`, ok: r > 0.3 });
    return { id: 44, rows, note: 'En la pared no hay ningún modo que vaya hacia atrás, así que un obstáculo no puede reflejar el paquete: solo puede retrasarlo. Es la protección topológica de los bordes del efecto Hall cuántico y de los aislantes topológicos. El canal no quiral tiene modos en los dos sentidos y sí refleja.' };
  }
});

addExperiment({
  id: 45, title: 'Masa desde el Higgs (Yukawa)', desc: 'Higgs real con y = 0,3, v = 1, m_H = 0,3, c = 1 y s = 2 (128²): un kink y un antikink relajados (η = 0,05, 3000 pasos). La masa y·v del fermión en el vacío, la anchura del kink, la rama quiral atrapada en cada kink y, con el antikink a u = 0,2, el fermión arrastrado con la composición relativista de velocidades.',
  async run(ctx) {
    const u = scenarioUniverse('2d-128', 2); u.set_mass(0.3); sliderSet('s-m', 0.3); u.set_yukawa(2, 0.3, 1, 0.3); u.seed_higgs_kinks(32, 96, 0); u.set_relaxation(0.05);
    $('color-mode').value = '3'; u.set_render_mode(3);
    await ctx.run(3000, 100, d => ctx.progress(0.5 * d / 3000, 'relajando los kinks'));
    u.set_relaxation(0);
    const w1 = u.yukawa_kink_width(32), w2 = u.yukawa_kink_width(96);
    const stripSpec = await runInWorker('dirac_strip_spectrum', [96, 0.3, 0.3, 0, 0]);
    const gap = stripSpec.reduce((a, w) => Math.min(a, Math.abs(w)), Infinity);
    const branch = (x) => { const at = (ky) => { const st = u.dirac_row_modes(64, ky, 0.25, 8); let b = [Infinity, NaN]; for (let s = 0; s < st.length; s += 4) if (Math.abs(minImage(st[s + 1] - x, 128)) < 10 && Math.abs(st[s]) < b[0]) b = [Math.abs(st[s]), st[s]]; return b[1]; }; return (at(0.05) - at(-0.05)) / 0.1; };
    const v1 = branch(32), v2 = branch(96);
    // antikink en movimiento
    const m = scenarioUniverse('2d-128', 2); m.set_mass(0.3); m.set_yukawa(2, 0.3, 1, 0.3); m.seed_higgs_kinks(32, 96, 0.2); m.inject_wall_packet(96, 64, 8, 0);
    $('color-mode').value = '3'; m.set_render_mode(3);
    let xk = 96; const ts = [], xs = [], fx = [], fy = [];
    await ctx.run(150, 3, d => { if (d % 5 === 0) { xk = m.yukawa_kink_position(xk); ts.push(d); xs.push(xk); fx.push(m.centroid_window(0, xk, 64, 0, 10, 1)); fy.push(m.centroid_window(1, xk, 64, 0, 200, 1)); } ctx.progress(0.5 + 0.5 * d / 150, 'kink en movimiento'); });
    const uk = linFit(ts, unwrapPeriodic(xs, 128)).b, ux = linFit(ts, unwrapPeriodic(fx, 128)).b, uy = linFit(ts, unwrapPeriodic(fy, 128)).b, gam = 1 / Math.sqrt(1 - 0.04);
    return {
      id: 45, rows: [
        { label: 'masa del fermión en el vacío φ = v', pred: 'y·v = 0,3 ± 1 %', meas: fmt(gap, 5), ok: Math.abs(gap / 0.3 - 1) < 0.01 },
        { label: 'anchura del kink relajado', pred: '2c/m_H = 6,667 ± 2 % (ref. 6,655)', meas: `${fmt(w1, 3)} y ${fmt(w2, 3)}`, ok: [w1, w2].every(w => Math.abs(w / (2 / 0.3) - 1) < 0.02) },
        { label: 'rama quiral en cada kink', pred: '±(0,99 ± 0,02), en sentidos opuestos (ref. ±0,9908)', meas: `${fmt(v1, 4)} y ${fmt(v2, 4)}`, ok: v1 * v2 < 0 && [v1, v2].every(v => Math.abs(Math.abs(v) - 0.99) < 0.02) },
        { label: 'antikink con u = 0,2', pred: 'se mueve a 0,2 ± 2 % (ref. 0,1997)', meas: fmt(uk, 4), ok: Math.abs(uk / 0.2 - 1) < 0.02 },
        { label: 'fermión ligado: velocidad en x', pred: 'la del kink, 0,2 ± 10 % (ref. 0,189)', meas: fmt(ux, 4), ok: Math.abs(ux / 0.2 - 1) < 0.1 },
        { label: 'fermión ligado: velocidad en y', pred: `v′/γ = ${fmt(Math.abs(v2) / gam, 4)} ± 2 % (composición relativista; ref. 0,9723 frente a 0,9708)`, meas: fmt(Math.abs(uy), 4), ok: Math.abs(Math.abs(uy) / (Math.abs(v2) / gam) - 1) < 0.02 },
      ], note: 'La masa del fermión es m = y·φ: en el vacío vale y·v, y donde el Higgs cambia de signo (un kink) aparece una pared de dominio dinámica que atrapa un modo quiral. Si el kink se mueve, arrastra al fermión: en x va con el kink y en y va a v′/γ, la composición relativista de velocidades (la rapidez total sigue por debajo de c). La reacción del fermión sobre el Higgs es pequeña con un paquete de norma 1; muchos fermiones exigirían estadística de Fermi, que es cuántica.'
    };
  }
});

addExperiment({
  id: 46, title: 'Límite de la red: un campo a lo largo de la pared', desc: 'Paredes m = ±0,3 en 128², U(1) estático con q·E = 4·10⁻³ a lo largo de la pared, 1200 pasos. Fracción de la norma en la pared frente a q·E·t. Se muestra sin veredicto de física: es un efecto de la red.',
  async run(ctx) {
    const u = scenarioUniverse('2d-128', 2); u.set_mass(0.3); u.set_domain_walls(0.3); u.set_field_substeps(2); emOn(u, 1, 1, 1, 2); u.inject_wall_packet(64, 64, 8, 0); u.set_uniform_electric_field(0, 4e-3, 0);
    $('color-mode').value = '3'; u.set_render_mode(3);
    const ts = [], fr = [];
    await ctx.run(1200, 10, d => { if (d % 10 === 0) { ts.push(4e-3 * d); fr.push(u.wall_fraction(64, 8)); } ctx.progress(d / 1200); });
    const earlyPts = fr.filter((_, i) => ts[i] < 1.5);
    const early = earlyPts.length ? Math.min(...earlyPts) : NaN;
    const i3 = ts.findIndex(t => t >= 3);
    const i48 = ts.findIndex(t => t >= 4.7);
    const at3 = i3 >= 0 ? fr[i3] : NaN;
    const at48 = i48 >= 0 ? fr[i48] : NaN;
    return {
      id: 46, rows: [
        { label: 'en la pared mientras q·E·t < 1,5', pred: 'ligado (ref. 0,95–0,965 hasta 1,6)', meas: fmt(early, 3), ok: null },
        { label: 'con q·E·t ≈ 3', pred: 'casi todo en el volumen (ref. 0,12)', meas: fmt(at3, 3), ok: null },
        { label: 'con q·E·t ≈ 4,8 (una vuelta de la zona)', pred: 'vuelve a la pared (ref. 0,94)', meas: fmt(at48, 3), ok: null },
      ], note: 'El campo empuja k_y a lo largo de la rama quiral. La rama da la vuelta entera a la zona de cuasi-energía y toca estados de volumen cerca de k_y = ±π/2: el paquete sigue ligado mientras |k_y| ≲ π/2, pasa al volumen y vuelve al completar la vuelta. En el continuo la rama no tiene fin y esto no ocurre: es un efecto de la red.',
      plot: { xlabel: 'q·E·t (= desplazamiento de k_y)', ylabel: 'fracción en la pared', series: [{ x: ts, y: fr }] }
    };
  }
});

addExperiment({
  id: 47, title: 'Borde Hall', desc: 'Paredes m = ±0,3 en 128² con un B uniforme de 32 cuantos (U(1) estático, q = 1), 400 pasos: el paquete de la pared avanza, los del volumen giran sin desplazarse, y por autocorrelación el nivel n = 0 está en +m a un lado y en −m al otro.',
  async run(ctx) {
    const setup = () => { const u = scenarioUniverse('2d-128', 2); u.set_mass(0.3); sliderSet('s-m', 0.3); u.set_domain_walls(0.3); u.set_field_substeps(2); emOn(u, 1, 1, 1, 2); u.set_uniform_magnetic_field(32); $('color-mode').value = '3'; u.set_render_mode(3); return u; };
    const rows = [];
    let u = setup(); u.inject_wall_packet(64, 64, 8, 0);
    let y0 = u.centroid_window(1, 64, 64, 0, 200, 1), acc = 0, last = y0; const ts = [], ys = [];
    await ctx.run(400, 8, d => { const y = u.centroid_window(1, 64, 64, 0, 200, 1); acc += minImage(y - last, 128); last = y; if (d % 4 === 0) { ts.push(d); ys.push(acc); } ctx.progress(0.2 * d / 400, 'pared'); });
    const v = linFit(ts, ys).b, frac = u.wall_fraction(64, 8);
    rows.push({ label: 'paquete de la pared', pred: 'avanza a cos m ± 3 % con > 90 % en la pared (ref. 0,946)', meas: `${fmt(v, 4)}; ${fmt(frac, 3)} en la pared`, ok: Math.abs(Math.abs(v) / Math.cos(0.3) - 1) < 0.03 && frac > 0.9 });
    for (const [j, xb] of [[0, 32], [1, 96]]) {
      u = setup(); u.inject_dirac_packet(xb, 64, 6, 0, 0, 1); const x0 = u.center_of_mass(0), yb = u.center_of_mass(1);
      await ctx.run(400, 8, d => ctx.progress(0.2 + 0.2 * (j + d / 400) / 2, 'volumen'));
      const dr = Math.hypot(minImage(u.center_of_mass(0) - x0, 128), minImage(u.center_of_mass(1) - yb, 128)) / 400;
      rows.push({ label: `paquete del volumen en x = ${xb}`, pred: 'solo gira: deriva < 0,01 celdas/paso (ref. ≤ 0,0024)', meas: fmt(dr, 5), ok: dr < 0.01 });
    }
    const lv = [];
    for (const [j, xb] of [[0, 32], [1, 96]]) {
      u = setup(); u.start_autocorrelation(71); u.mask_outside(xb, 64, 0, 24); u.start_autocorrelation_from_current();
      await ctx.run(4095, 64, d => ctx.progress(0.6 + 0.2 * (j + d / 4095), 'espectro'));
      const sp = autoSpectrum(u);
      const pks = specPeaks(sp, 0.05);
      const best = pks.reduce((b, om) => (Math.abs(Math.abs(om) - 0.3) < b[0] ? [Math.abs(Math.abs(om) - 0.3), om] : b), [Infinity, NaN]);
      lv.push(best[1]);
    }
    rows.push({ label: 'nivel n = 0 a cada lado', pred: '+m en un lado y −m en el otro, ± 1 % (ref. ±0,2991)', meas: lv.map(v => fmt(v, 4)).join(' y '), ok: lv[0] * lv[1] < 0 && lv.every(v => Math.abs(Math.abs(v) / 0.3 - 1) < 0.01) });
    return { id: 47, rows, note: 'En un campo B, cada lado de la pared tiene sus niveles de Landau, y el nivel n = 0 está en +m de un lado y en −m del otro (cambia de signo con la masa, como en §3.7). En el volumen los paquetes solo giran en órbitas de ciclotrón; el de la pared avanza a lo largo de ella. Es la imagen clásica del borde de un estado Hall cuántico.' };
  }
});

addExperiment({
  id: 51, title: "Monopolo de 't Hooft–Polyakov", desc: "SU(2) con Higgs adjunto en 32³ (g = 0,5, v = 1, κ = c² = 0,25, λ = 0,05, m_H/m_W = 1,265): erizo con la capa de borde congelada y relajación (η = 0,05, 1500 pasos). Flujo magnético frente al semilado del cubo (→ 4π/g), masa frente a R (→ constante) y su cociente con 4πκv/g frente a f(m_H/m_W) de Forgács et al. Después, el límite BPS (λ = 0) en 40³ con la solución exacta de Prasad–Sommerfield como borde.",
  async run(ctx) {
    const u = gaugeUniverse(ctx, '3d-32', 0, 2); u.set_adjoint_higgs(0.5, 1, 0.05); const c = 15.5; u.seed_thooft_polyakov(c, c, c); u.set_relaxation(0.05);
    $('color-mode').value = '6'; u.set_render_mode(6);
    await ctx.run(1500, 4, d => ctx.progress(0.6 * d / 1500, 'relajando el erizo'));
    const unit = 4 * Math.PI * 0.25 / 0.5, Rs = [4, 6, 8, 10, 12, 14];
    const flux = Rs.map(R => Math.abs(u.monopole_flux(c, c, c, R)));
    const mass = Rs.map(R => (u.higgs_energy_in_sphere(c, c, c, R) + 2 * Math.PI * 0.25 / (0.25 * R)) / unit);
    const ratio = Math.sqrt(2 * 0.05) / 0.25, fpred = forgacsF(ratio);
    const b = gaugeUniverse(ctx, '3d-40', 0, 2); b.set_adjoint_higgs(0.25, 1, 0); const cb = 19.5; b.seed_thooft_polyakov(cb, cb, cb); b.set_relaxation(0.05);
    $('color-mode').value = '6'; b.set_render_mode(6);
    await ctx.run(400, 2, d => ctx.progress(0.6 + 0.4 * d / 400, 'límite BPS'));
    const ub = 4 * Math.PI * 0.25 / 0.25;
    const bps = [6, 8, 10, 16].map(R => { const xi = 0.25 * R, h = 1 / Math.tanh(xi) - 1 / xi, k = xi / Math.sinh(xi); return b.higgs_energy_in_sphere(cb, cb, cb, R) / (h * (1 - k * k)) / ub; });
    return {
      id: 51, rows: [
        { label: 'flujo de φ̂·B por el cubo (semilado 12)', pred: '4π/g ± 10⁻³ (ref. 0,9998–1,0000)', meas: fmt(flux[4], 5), ok: Math.abs(flux[4] - 1) < 1e-3 },
        { label: 'masa (energía en r < R + cola 2πκ/(g²R))', pred: 'constante en R: cambia < 0,5 % entre R = 8 y 12', meas: `${fmt(mass[2], 4)} y ${fmt(mass[4], 4)}`, ok: Math.abs(mass[4] / mass[2] - 1) < 0.005 },
        { label: 'masa / (4πκv/g)', pred: `f(${fmt(ratio, 3)}) = ${fmt(fpred, 4)} ± 3 % (Forgács et al.; ref. 1,261)`, meas: fmt(mass[4], 4), ok: Math.abs(mass[4] / fpred - 1) < 0.03 },
        { label: 'límite BPS (λ = 0), R = 6, 8, 10 y 16', pred: 'E(r < R)/[h·(1 − K²)] = 4πκv/g ± 1 % (cota de Bogomolny; ref. 1,0017–0,9994)', meas: bps.map(v => fmt(v, 4)).join(', '), ok: bps.every(v => Math.abs(v - 1) < 0.01) },
      ], note: 'El erizo φ = v·r̂ no se puede deshacer de forma continua: es un monopolo magnético dinámico de carga 4π/g (cuantizada por la topología). Su masa es M = (4πκv/g)·f(m_H/m_W), con f(0) = 1 (la cota de Bogomolny, alcanzada por la solución de Prasad–Sommerfield) y f creciente. Son los monopolos de las teorías de gran unificación; el modelo estándar no los tiene y nunca se han observado.',
      plot: { xlabel: 'semilado / radio (celdas)', ylabel: 'unidades de 4π/g y de 4πκv/g', series: [{ x: Rs, y: flux, points: true, label: 'flujo' }, { x: Rs, y: mass, points: true, label: 'masa', color: '#f0883e' }, { x: Rs, y: Rs.map(() => fpred), label: 'f de Forgács', color: '#8b95a7', dash: true }] }
    };
  }
});

addExperiment({
  id: 63, title: 'Red de Abrikosov', desc: '96², q = 0,15 (λ_L = 4,71), 24 cuantos de flujo con energía compacta: ruido 0,3, 2000 pasos libres y 18 000 de relajación (η = 0,02). Tipo II (m_H/m_γ = 2): 24 vórtices con 6 vecinos y |ψ₆| alto. Tipo I (0,5): sin red.',
  async run(ctx) {
    const psi6 = (vs) => {
      if (vs.length < 2) return [0, NaN, NaN];
      let acc = 0;
      const dd = [];
      vs.forEach((a, k) => {
        const nb = vs
          .filter((_, j) => j !== k)
          .map((b) => {
            const dx = minImage(b[0] - a[0], 96);
            const dy = minImage(b[1] - a[1], 96);
            return [Math.hypot(dx, dy), dx, dy];
          })
          .sort((p, q) => p[0] - q[0])
          .slice(0, 6);
        let re = 0;
        let im = 0;
        nb.forEach((n) => {
          re += Math.cos(6 * Math.atan2(n[2], n[1]));
          im += Math.sin(6 * Math.atan2(n[2], n[1]));
          dd.push(n[0]);
        });
        acc += nb.length > 0 ? Math.hypot(re, im) / nb.length : 0;
      });
      if (dd.length === 0) return [acc / vs.length, NaN, NaN];
      const m = dd.reduce((a, b) => a + b, 0) / dd.length;
      return [acc / vs.length, m, Math.sqrt(dd.reduce((a, b) => a + (b - m) ** 2, 0) / dd.length)];
    };
    const out = {};
    for (const [j, lam, lab] of [[0, 0.01125, 'tipo II'], [1, 0.0007, 'tipo I']]) {
      const u = await relaxedFlux(ctx, '2d-96', 0.15, lam, 24, 20000, j / 2, (j + 1) / 2, lab, 0.3, 2000);
      const vs = higgsVortices(u); out[lab] = { vs, p: psi6(vs.filter(v => v[2] > 0)) };
    }
    const t2 = out['tipo II'], t1 = out['tipo I'];
    return {
      id: 63, rows: [
        { label: 'tipo II: vórtices', pred: '24, todos de devanado +1', meas: `${t2.vs.length} (${t2.vs.filter(v => v[2] === 1).length} de +1)`, ok: t2.vs.length === 24 && t2.vs.every(v => v[2] === 1) },
        { label: 'tipo II: |ψ₆| local medio', pred: '> 0,9: red triangular (ref. 0,951)', meas: fmt(t2.p[0], 3), ok: t2.p[0] > 0.9 },
        { label: 'tipo II: distancia entre vecinos', pred: 'red triangular de 24 vórtices en 96²: a = √(2·96²/(√3·24)) = 21,06 (ref. 21,1 ± 1,1)', meas: `${fmt(t2.p[1], 2)} ± ${fmt(t2.p[2], 2)}`, ok: Math.abs(t2.p[1] / 21.06 - 1) < 0.05 },
        { label: 'tipo I: orden', pred: 'sin red: |ψ₆| bajo (ref. 0,32; el flujo se agrupa en dominios normales)', meas: `${t1.vs.length} plaquetas con devanado; |ψ₆| = ${fmt(t1.p[0], 3)}`, ok: t1.p[0] < 0.6 },
      ], note: 'En tipo II los vórtices se repelen y se ordenan en una red triangular (Abrikosov, 1957). En tipo I se atraen y el flujo se agrupa en dominios normales. Con poco ruido y amortiguamiento desde el principio, la red puede quedar en un estado metaestable con defectos; unos pasos libres al principio la llevan a la triangular.'
    };
  }
});

addExperiment({
  id: 64, title: 'Vórtices de Bogomolny sin fuerza', desc: 'Dos vórtices +1 (y dos −1 lejos) en 96², q = 0,3, con los 4 sitios de cada núcleo fijados a |φ| del perfil de un vórtice aislado, y relajados 3000 pasos (η = 0,05). E(d) − E(16) con d = 4, 6, 8 y 12 en tipo II (m_H/m_γ = 2), Bogomolny (1) y tipo I (0,7). En el punto crítico, los núcleos se sueltan al final: no se mueven y la energía no depende de d.',
  async run(ctx) {
    const lam = (r) => r * r * 0.045 / 4, ds = [4, 6, 8, 12, 16], cases = [[2, 'tipo II'], [1, 'Bogomolny'], [0.7, 'tipo I']];
    const total = cases.length * (ds.length + 1); let k = 0;
    const profileOf = async (L) => { const u = gaugeUniverse(ctx, '2d-96', 0.3); u.set_higgs(1, 1, L); u.imprint_higgs_vortex(24.5, 48.5, 1, 1.5); u.imprint_higgs_vortex(72.5, 48.5, -1, 1.5); u.set_relaxation(0.05); await ctx.run(3000, 200, d => ctx.progress((k + d / 3000) / total)); k++; const p = u.higgs_radial_profile(24.5, 48.5, 20); const out = []; for (let i = 0; i < p.length; i += 2) out.push([p[i], p[i + 1]]); return out; };
    const g = (prof, r) => { if (!prof.length) return 1; if (r <= prof[0][0]) return prof[0][1]; for (let i = 1; i < prof.length; i++) if (r <= prof[i][0]) { const t = (r - prof[i - 1][0]) / (prof[i][0] - prof[i - 1][0]); return prof[i - 1][1] * (1 - t) + prof[i][1] * t; } return 1; };
    const pair = async (L, d, prof, release) => {
      const u = gaugeUniverse(ctx, '2d-96', 0.3); u.set_higgs(1, 1, L); const cores = [[48.5 - d / 2, 24.5, 1], [48.5 + d / 2, 24.5, 1], [24.5, 72.5, -1], [72.5, 72.5, -1]];
      cores.forEach(([x, y, w]) => u.imprint_higgs_vortex(x, y, w, 1.5));
      cores.forEach(([x, y]) => { for (const [dx, dy] of [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]) { const cx = x + dx, cy = y + dy; const a = cores.reduce((p, [vx, vy]) => p * g(prof, Math.hypot(minImage(cx - vx, 96), minImage(cy - vy, 96))), 1); u.set_higgs_abs(cx, cy, 0, a); } u.pin_higgs_cells(x, y, 0, 0.75); });
      $('color-mode').value = '6'; u.set_render_mode(6); u.set_relaxation(0.05);
      await ctx.run(3000, 200, s => ctx.progress((k + s / 3000) / total)); k++;
      if (release) { u.clear_higgs_pins(); await ctx.run(200, 50); }
      return { e: u.higgs_energy() / BPS_UNIT, xs: higgsVortices(u).filter(v => v[2] > 0).map(v => v[0]) };
    };
    const res = {}, rows = [];
    for (const [r, lab] of cases) {
      const prof = await profileOf(lam(r)); const es = []; let moved = false;
      for (const d of ds) { const p = await pair(lam(r), d, prof, r === 1); es.push(p.e); if (r === 1 && (p.xs.length !== 2 || Math.abs(Math.abs(minImage(p.xs[1] - p.xs[0], 96)) - d) > 0.5)) moved = true; }
      res[lab] = es.map(e => e - es[es.length - 1]);
      if (r === 1) rows.push({ label: 'Bogomolny: E(d) − E(16), núcleos sueltos', pred: '≈ 0 a toda distancia: |E(4) − E(16)| < 0,005 (ref. −0,0021, −0,0014, −0,0006); no se mueven', meas: `${res[lab].slice(0, 4).map(v => fmt(v, 4)).join(', ')}${moved ? ' (¡se movieron!)' : ''}`, ok: Math.abs(res[lab][0]) < 0.005 && !moved });
      if (r === 2) rows.push({ label: 'tipo II: E(d) − E(16)', pred: 'decrece con d (repulsión), > 0,1 con d = 4 (ref. +0,200, +0,114, +0,054)', meas: res[lab].slice(0, 4).map(v => fmt(v, 4)).join(', '), ok: res[lab][0] > 0.1 });
      if (r === 0.7) rows.push({ label: 'tipo I: E(d) − E(16)', pred: 'crece con d (atracción), < −0,03 con d = 4 (ref. −0,065, −0,059, −0,049)', meas: res[lab].slice(0, 4).map(v => fmt(v, 4)).join(', '), ok: res[lab][0] < -0.03 });
    }
    return {
      id: 64, rows, note: 'En el punto crítico (m_H = m_γ) no hay fuerza entre vórtices a ninguna distancia, aunque sus núcleos se solapen: es la propiedad de Bogomolny. En tipo II se repelen y en tipo I se atraen. Fijar los núcleos cuesta un ~0,5 % de energía que depende algo de d; por eso, en el punto crítico (donde nada los empuja) se sueltan antes de medir.',
      plot: { xlabel: 'd', ylabel: 'E(d) − E(16) (2πc²v²)', series: cases.map(([, lab], i) => ({ x: ds, y: res[lab], points: true, label: lab, color: ['#f0883e', '#6cb6ff', '#3fb950'][i] })) }
    };
  }
});

addExperiment({
  id: 65, title: 'Pares de monopolos', desc: "48³, g = 0,5, v = 1, κ = 0,25, un monopolo y un antimonopolo de 't Hooft–Polyakov a d = 20 en z (ansatz de Nambu, 150 pasos de relajación con los núcleos fijados y después libres), con λ = 0 (BPS) y λ = 0,5. d(t) hasta la aniquilación, la aceleración inicial frente a la magnética (doblada por el Higgs sin masa en BPS) y la energía que sale de las esferas de radio 8–16: la radiación. Tarda varios minutos.",
  async run(ctx) {
    const res = {}; let j = 0;
    for (const lam of [0, 0.5]) {
      const u = gaugeUniverse(ctx, '3d-48', 0, 2); u.set_adjoint_higgs(0.5, 1, lam); const c = 23.5; u.seed_monopole_pair(c, c, c, 20); u.set_relaxation(0.1);
      $('color-mode').value = '6'; u.set_render_mode(6);
      await ctx.run(150, 2, d => ctx.progress((j + 0.2 * d / 150) / 2, `λ = ${lam}: relajando`));
      u.set_relaxation(0); u.clear_higgs_pins();
      let p1 = [c, c, c + 10], p2 = [c, c, c - 10], ann = null; const ts = [], ds = [], en = [];
      await ctx.run(220, 2, t => {
        if (ann === null && t % 2 === 0) { const a = u.higgs_min_abs_near(p1[0], p1[1], p1[2], 4), b = u.higgs_min_abs_near(p2[0], p2[1], p2[2], 4); p1 = [a[0], a[1], a[2]]; p2 = [b[0], b[1], b[2]]; const d = Math.abs(minImage(p1[2] - p2[2], 48)); ts.push(t); ds.push(d); if (d < 3) ann = t; }
        if (t % 10 === 0) { const tot = u.higgs_energy(); en.push([t, tot, ...[8, 12, 16].map(r => tot - u.higgs_energy_in_sphere(c, c, c, r))]); }
        ctx.progress((j + 0.2 + 0.8 * t / 220) / 2, `λ = ${lam}: libres`);
      });
      const early = ts.map((t, i) => [t, ds[i]]).filter(p => p[0] <= 40);
      const acc = 2 * quadFit(early.map(p => p[0]), early.map(p => p[1])).c;
      res[lam] = { ann, ts, ds, en, acc }; j++;
    }
    const pred = (lam) => -2 * 0.25 / (0.5 * 1 * forgacsF(lam === 0 ? 0 : Math.sqrt(2 * lam) / 0.25) * 400) * (lam === 0 ? 2 : 1);
    const rad = (r) => { const e0 = r.en[0][1]; const after = r.en.find(e => r.ann !== null && e[0] >= r.ann + 60); return { drift: Math.max(...r.en.map(e => Math.abs(e[1] / e0 - 1))), frac: after ? after[4] / after[1] : NaN }; };
    const r0 = rad(res[0]);
    return {
      id: 65, rows: [
        { label: 'λ = 0 (BPS): aniquilación', pred: 'antes del paso 90 (ref. 68)', meas: `paso ${res[0].ann ?? '—'}`, ok: res[0].ann !== null && res[0].ann < 90 },
        { label: 'λ = 0,5: aniquilación', pred: 'entre los pasos 90 y 140 (ref. 112)', meas: `paso ${res[0.5].ann ?? '—'}`, ok: res[0.5].ann !== null && res[0.5].ann > 90 && res[0.5].ann < 140 },
        { label: 'aceleración relativa inicial (40 pasos)', pred: `magnética −2κ/(g·v·f·d²): ${fmt(pred(0.5), 4)} con λ = 0,5; doblada por el Higgs sin masa en BPS: ${fmt(pred(0), 4)} (ref. −0,0018 y −0,0060)`, meas: `${fmt(res[0.5].acc, 4)} y ${fmt(res[0].acc, 4)}`, ok: res[0].acc < res[0.5].acc && res[0.5].acc < 0 },
        { label: 'λ = 0: energía total', pred: 'se conserva ± 2 % (ref. ± 0,5 %)', meas: `deriva ${fmt(100 * r0.drift, 2)} %`, ok: r0.drift < 0.02 },
        { label: 'λ = 0: energía fuera de r = 16, 60 pasos después', pred: '> 70 %: la aniquilación se va en radiación (ref. 83–88 %)', meas: fmt(r0.frac, 3), ok: r0.frac > 0.7 },
      ], note: 'Un monopolo y su antimonopolo se atraen y se aniquilan. En el límite BPS el Higgs no tiene masa y añade una atracción escalar igual a la magnética: se aniquilan antes. La energía de la aniquilación sale como radiación (fotón y, en BPS, el Higgs sin masa) a una velocidad cercana a c = 0,5.',
      plot: { xlabel: 'paso (libre)', ylabel: 'd', series: [{ x: res[0].ts, y: res[0].ds, label: 'λ = 0' }, { x: res[0.5].ts, y: res[0.5].ds, label: 'λ = 0,5', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 73, title: 'Paredes de cualquier forma', desc: 'Paredes cerradas en 128² con m₀ = 0,3: un disco de radio 30 (m = m₀·tanh((r − 30)/2)), un cuadrado de semilado 30 y una estrella r(φ) = 34·(1 + 0,2·cos 3φ + 0,1·sin 5φ). Espectro por autocorrelación de un estado aleatorio en la pared (4096 pasos): niveles en semienteros (fase de Berry π). Y un paquete que da la vuelta en un solo sentido.',
  async run(ctx) {
    const shapes = [[0, 30, 2, 'disco'], [1, 30, 1, 'cuadrado'], [2, 34, 1, 'estrella']], rows = []; let j = 0;
    const mk = (kind, size, w) => { const u = scenarioUniverse('2d-128', 2); u.set_mass(0.3); u.set_dirac_mass_shape(kind, 0.3, size, w); $('color-mode').value = '3'; u.set_render_mode(3); return u; };
    for (const [kind, size, w, lab] of shapes) {
      const u = mk(kind, size, w); u.start_autocorrelation(73 + kind); u.mask_near_dirac_wall(3); u.start_autocorrelation_from_current();
      await ctx.run(4095, 128, d => ctx.progress((j + 0.7 * d / 4095) / 3, `${lab}: espectro`));
      const pk = specPeaks(autoSpectrum(u), 0.005, 0.14, 0.2);
      pk.sort((a, b) => a - b);
      const diffs = pk.slice(1).map((v, i) => v - pk[i]).filter(d => d > 0.01).sort((a, b) => a - b), delta = diffs.length ? diffs[Math.floor(diffs.length / 2)] : NaN;
      const halfInt = pk.length ? Math.max(...pk.map(o => Math.abs((o / delta + 0.5) - Math.round(o / delta + 0.5)))) : NaN;
      // paquete que da la vuelta: en la pared derecha (fila central)
      const p = mk(kind, size, w); const xw = kind === 0 ? 64 + size : kind === 1 ? 64 + size : 64 + size * 1.2; p.inject_wall_packet(Math.round(xw), 64, 6, 0);
      const f0 = p.near_wall_fraction(4); let ang = 0, last = null; const turns = [];
      await ctx.run(320, 8, d => { const x = p.center_of_mass(0) - 64, y = p.center_of_mass(1) - 64; const a = Math.atan2(y, x); if (last !== null) ang += wrapAngle(a - last); last = a; if (d % 10 === 0) turns.push([d, ang / (2 * Math.PI)]); ctx.progress((j + 0.7 + 0.3 * d / 320) / 3, `${lab}: paquete`); });
      const f1 = p.near_wall_fraction(4), period = Math.abs(1 / linFit(turns.map(t => t[0]), turns.map(t => t[1])).b);
      rows.push({ label: `${lab}: niveles en el hueco`, pred: 'equiespaciados en semienteros, (j + ½)·Δ: desviación ≤ 0,1·Δ (ref. ≤ 0,05)', meas: `Δ = ${fmt(delta, 4)}; desviación ${fmt(halfInt, 3)}·Δ (${pk.length} picos)`, ok: halfInt < 0.1 });
      rows.push({ label: `${lab}: el paquete da la vuelta`, pred: 'en un solo sentido, sin perder norma en las esquinas', meas: `${fmt(period, 0)} pasos por vuelta; en la pared ${fmt(f0, 3)} → ${fmt(f1, 3)}`, ok: f1 > 0.9 * f0 });
      j++;
    }
    return { id: 73, rows, note: 'El modo quiral de una pared cerrada se cuantiza en niveles equiespaciados Δ ≈ 2π·cos m/P (P es el perímetro efectivo, que recorta las esquinas). Están en semienteros, (j + ½)·Δ: es la fase de Berry π que acumula el espín del modo al dar una vuelta, y no depende de la forma. El paquete rodea la pared en un solo sentido y no pierde norma al doblar las esquinas.' };
  }
});

addExperiment({
  id: 78, title: 'Vórtices a 90°', desc: 'Higgs abeliano en el punto crítico (192², q = 0,3): dos vórtices +1 a d = 24 (y dos −1 lejos), relajados con los núcleos fijados y lanzados uno contra otro (boost_higgs_region) con ±v. De frente y con parámetro de impacto b = 4, 8 y 12, a v = 0,1 y 0,2. Control de tipo II de frente.',
  async run(ctx) {
    const profiles = {};
    const runs = [[0.01125, 0, 0.1, 'de frente, v = 0,1'], [0.01125, 0, 0.2, 'de frente, v = 0,2'], [0.01125, 4, 0.1, 'b = 4'], [0.01125, 8, 0.1, 'b = 8, v = 0,1'], [0.01125, 8, 0.2, 'b = 8, v = 0,2'], [0.01125, 12, 0.1, 'b = 12'], [0.045, 0, 0.1, 'tipo II de frente']];
    const out = []; let j = 0; const trajs = [];
    for (const [lam, b, v, lab] of runs) {
      if (!profiles[lam]) { const p = gaugeUniverse(ctx, '2d-96', 0.3); p.set_higgs(1, 1, lam); p.imprint_higgs_vortex(24.5, 48.5, 1, 1.5); p.imprint_higgs_vortex(72.5, 48.5, -1, 1.5); p.set_relaxation(0.05); await ctx.run(3000, 300); const r = p.higgs_radial_profile(24.5, 48.5, 20); profiles[lam] = []; for (let i = 0; i < r.length; i += 2) profiles[lam].push([r[i], r[i + 1]]); }
      const prof = profiles[lam], g = (r) => { if (!prof.length) return 1; if (r <= prof[0][0]) return prof[0][1]; for (let i = 1; i < prof.length; i++) if (r <= prof[i][0]) { const t = (r - prof[i - 1][0]) / (prof[i][0] - prof[i - 1][0]); return prof[i - 1][1] * (1 - t) + prof[i][1] * t; } return 1; };
      const u = gaugeUniverse(ctx, '2d-192', 0.3); u.set_higgs(1, 1, lam);
      const cores = [[84.5, 96.5 - b / 2, 1], [108.5, 96.5 + b / 2, 1], [84.5, 0.5, -1], [108.5, 0.5, -1]];
      cores.forEach(([x, y, w]) => u.imprint_higgs_vortex(x, y, w, 1.5));
      cores.forEach(([x, y]) => { for (const [dx, dy] of [[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]]) { const cx = x + dx, cy = y + dy; u.set_higgs_abs(cx, cy, 0, cores.reduce((p, [vx, vy]) => p * g(Math.hypot(minImage(cx - vx, 192), minImage(cy - vy, 192))), 1)); } u.pin_higgs_cells(x, y, 0, 0.75); });
      $('color-mode').value = '6'; u.set_render_mode(6); u.set_relaxation(0.05);
      await ctx.run(1500, 100, d => ctx.progress((j + 0.4 * d / 1500) / runs.length, `${lab}: relajando`));
      u.set_relaxation(0); u.clear_higgs_pins(); u.boost_higgs_region(49, 57, 97, 137, v, 0); u.boost_higgs_region(97, 57, 145, 137, -v, 0);
      const steps = Math.round(48 / v) + 50, rel = []; let last = null;
      await ctx.run(steps, 4, t => { if (t % 2 === 0) { const p = higgsVortices(u).filter(q => q[2] > 0); if (p.length === 2) { let pair = [p[0], p[1]]; if (last) { if (Math.hypot(minImage(p[1][0] - last[0][0], 192), minImage(p[1][1] - last[0][1], 192)) < Math.hypot(minImage(p[0][0] - last[0][0], 192), minImage(p[0][1] - last[0][1], 192))) pair = [p[1], p[0]]; } else if (p[0][0] > p[1][0]) pair = [p[1], p[0]]; rel.push([t, minImage(pair[1][0] - pair[0][0], 192), minImage(pair[1][1] - pair[0][1], 192)]); last = pair; } } ctx.progress((j + 0.4 + 0.6 * t / steps) / runs.length, lab); });
      let angle = NaN;
      if (rel.length > 0) {
        const tc = rel.reduce((a, r) => Math.hypot(r[1], r[2]) < Math.hypot(a[1], a[2]) ? r : a, rel[0])[0];
        const vel = (s) => [linFit(s.map(r => r[0]), s.map(r => r[1])).b, linFit(s.map(r => r[0]), s.map(r => r[2])).b];
        const vi = vel(rel.filter(r => r[0] < tc - 20)), vo = vel(rel.filter(r => r[0] > tc + 40));
        const denom = Math.hypot(...vi) * Math.hypot(...vo);
        if (denom > 0 && Number.isFinite(denom)) {
          angle = Math.acos(Math.max(-1, Math.min(1, (vi[0] * vo[0] + vi[1] * vo[1]) / denom))) * 180 / Math.PI;
        }
      }
      out.push({ lab, angle, b, v, lam }); trajs.push({ lab, rel }); j++;
    }
    const A = (lab) => out.find(o => o.lab === lab).angle;
    return {
      id: 78, rows: [
        { label: 'de frente (v = 0,1 y 0,2)', pred: '90° ± 3° a las dos velocidades (Ruback, 1988; ref. 90,0°)', meas: `${fmt(A('de frente, v = 0,1'), 1)}° y ${fmt(A('de frente, v = 0,2'), 1)}°`, ok: [A('de frente, v = 0,1'), A('de frente, v = 0,2')].every(a => Math.abs(a - 90) < 3) },
        { label: 'b = 4, 8 y 12 (v = 0,1)', pred: 'decrece con b (ref. 53,1°, 20,6° y 5,9°)', meas: `${fmt(A('b = 4'), 1)}°, ${fmt(A('b = 8, v = 0,1'), 1)}° y ${fmt(A('b = 12'), 1)}°`, ok: A('b = 4') > A('b = 8, v = 0,1') && A('b = 8, v = 0,1') > A('b = 12') && A('b = 8, v = 0,1') > 15 && A('b = 8, v = 0,1') < 26 },
        { label: 'b = 8 a v = 0,2', pred: 'el mismo ángulo ± 3°: es una geodésica en el espacio de moduli (ref. 19,5°)', meas: `${fmt(A('b = 8, v = 0,2'), 1)}°`, ok: Math.abs(A('b = 8, v = 0,2') - A('b = 8, v = 0,1')) < 3 },
        { label: 'tipo II de frente (control)', pred: 'rebotan: > 170° (ref. 179,5°)', meas: `${fmt(A('tipo II de frente'), 1)}°`, ok: A('tipo II de frente') > 170 },
      ], note: 'Dos vórtices BPS que chocan de frente salen a 90°: no se pueden atravesar ni rebotar, porque el espacio de configuraciones de dos vórtices idénticos es un cono, y la única geodésica que pasa por el vértice gira 90° (Manton, 1982; Samols, 1992). El ángulo no depende de la velocidad, como corresponde a una geodésica. Los monopolos BPS hacen lo mismo (Atiyah y Hitchin, 1985). En tipo II se repelen y rebotan.',
      plot: { xlabel: 'Δx', ylabel: 'Δy (posición relativa)', series: trajs.filter(t => t.lab !== 'de frente, v = 0,2').map((t, i) => ({ x: t.rel.map(r => r[1]), y: t.rel.map(r => r[2]), points: true, label: t.lab, color: ['#6cb6ff', '#3fb950', '#f0883e', '#d2a8ff', '#f2cc60', '#ff7b72'][i % 6] })) }
    };
  }
});
}
