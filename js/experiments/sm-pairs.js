// Classical 3-generation Standard Model & Pair Laboratory (Exps 81–94).

import {
  withAuxAsync,
  linFit,
  quad3,
  peakFreq,
  minImage,
  fmt,
  e3,
} from '../utils.js';

export function registerSmPairs(api, helpers) {
  const {
    S,
    addExperiment,
    scenarioUniverse,
    f64view,
    plLab,
    runInWorker,
    SM_SPECIES,
    nodeLabel,
    nodeOdd,
    schPred,
    higgsPred,
    wPred,
    zPred,
    decayRate,
    colourDir,
    cubicInv,
    shellPower,
    resonantShells,
    yieldFrame: nextFrame,
  } = api;
  const { auxScenario } = helpers;

// ---------------------------------------------------------------- experimentos de la fase 8
/** Filas [ε, peso ν, e, u, d] de `sm_spectrum_weights`. */
function smRows(u, k) { const w = u.sm_spectrum_weights(k[0], k[1], k[2]), r = []; for (let i = 0; i < w.length; i += 5) r.push(Array.from(w.slice(i, i + 5))); return r; }
/** Estado de la prueba de Gauss: Higgs perturbado y paquetes de norma 2 de las siete especies. */
function smGaussState(u, seed) {
  u.perturb_sm_higgs(0.1, seed); u.set_packet_norm(2); const n = u.width();
  for (let sp = 0; sp < 7; sp++) { const a = sp * 0.9; u.inject_sm_packet(sp, 0.2 * n + 0.6 * n * (0.5 * Math.cos(a) + 0.5), 0.5 * n + 0.3 * n * Math.sin(a), (0.3 * n + 0.1 * n * sp) % (0.5 * n), 1.5, 0.4 * Math.cos(a), 0.3 * Math.sin(a), 0.2, sp % 3); }
  u.sm_store_gauss_reference();
}
addExperiment({
  id: 81, title: 'Una generación del modelo estándar', desc: 'Escenario 6 (§3.19: g = 0,6, g′ = 0,4, g_s = 0,8, y_e = 0,4, y_d = 0,3, y_u = 0,5, v = 1). Autoestados del operador de dos pasos en el vacío de Higgs (Φ = (0, v), enlaces triviales) en k = 0, en k = (π/4, 0, 0) y en dos nodos de la red. Después, 12³ con todo dinámico (Higgs perturbado y paquetes de las siete especies), 100 pasos: los tres residuos de Gauss y una copia con una transformación gauge aleatoria de SU(3)×SU(2)×U(1)_Y.',
  async run(ctx) {
    const rows = [], u = scenarioUniverse('3d-16', 6); S.smCfg = { ng: 1, quarks: true, colour: true, g: 0.6, gp: 0.4, gs: 0.8 };
    const r0 = smRows(u, [0, 0, 0]), pick = (rs, col) => rs.filter(r => r[col] > 0.5).map(r => r[0]);
    for (const [name, col, m, n] of [['electrón (e_L + e_R)', 2, 0.4, 4], ['quark d', 4, 0.3, 12], ['quark u', 3, 0.5, 12]]) {
      const e = pick(r0, col), err = Math.max(...e.map(x => Math.abs(Math.abs(x) - m)));
      rows.push({ label: `${name} en k = 0`, pred: `±${m} = ±y·v (${n} estados: espín${col > 2 ? ' × 3 colores' : ''})`, meas: `${e.length} estados, |ε| = ${fmt(Math.abs(e[0]), 6)}, error ${e3(err)}`, ok: e.length === n && err < 1e-6 });
    }
    const nu0 = pick(r0, 1);
    rows.push({ label: 'neutrino en k = 0', pred: 'sin masa: 0 (2 estados, una sola helicidad)', meas: `${nu0.length} estados, ε = ${nu0.map(x => fmt(Math.abs(x), 6)).join(', ')}`, ok: nu0.length === 2 && nu0.every(x => Math.abs(x) < 1e-9) });
    const k4 = Math.PI / 4, rk = smRows(u, [k4, 0, 0]).filter(r => r[1] > 0.99).map(r => r[0]);
    rows.push({ label: 'neutrino en k = (π/4, 0, 0)', pred: `±|k| = ±${fmt(k4, 4)}, solo 2 estados`, meas: `${rk.length} estados: ${rk.map(x => fmt(x, 5)).join(', ')}`, ok: rk.length === 2 && rk.every(x => Math.abs(Math.abs(x) - k4) < 1e-4) });
    const h = Math.PI / 2, en = pick(smRows(u, [0, h, h]), 2), ep = pick(smRows(u, [0, 0, h]), 2);
    rows.push({ label: 'dobladores: electrón en los nodos', pred: '(0, π/2, π/2), cuasi-energía 0: ±0,4; (0, 0, π/2), cuasi-energía π: sin masa (los 4 estados en ±π/2 del operador de dos pasos)', meas: `±${fmt(Math.abs(en[0]), 4)}; ${ep.map(x => fmt(x, 4)).join(', ')} (distancia a ±π/2: ${e3(Math.max(...ep.map(x => Math.abs(Math.abs(x) - h))))})`, ok: en.every(x => Math.abs(Math.abs(x) - 0.4) < 1e-6) && ep.every(x => Math.abs(Math.abs(x) - h) < 1e-6) });
    ctx.progress(0.1, 'evolución con todo dinámico'); await nextFrame();
    const w = scenarioUniverse('3d-12', 6); S.smCfg = { ng: 1, quarks: true, colour: true, g: 0.6, gp: 0.4, gs: 0.8 }; smGaussState(w, 3);
    const n0 = SM_SPECIES.map((_, i) => w.species_norm(i)).reduce((a, b) => a + b, 0);
    const worst = [0, 0, 0]; let dist = 0;
    await withAuxAsync(auxScenario(12, 12, 12, 6, 0), async (v) => {
      smGaussState(v, 3); v.sm_random_gauge(0.6, 11);
      await ctx.run(100, 4, d => { v.step(); const r = w.sm_gauss_residuals(); for (let c = 0; c < 3; c++) worst[c] = Math.max(worst[c], r[c]); if (d % 10 === 0) dist = Math.max(dist, w.sm_density_distance(v)); ctx.progress(0.1 + 0.9 * d / 100); });
    });
    const n1 = SM_SPECIES.map((_, i) => w.species_norm(i)).reduce((a, b) => a + b, 0);
    rows.push({ label: 'deriva de Gauss en 100 pasos', pred: '< 10⁻¹¹ en SU(3), SU(2) y U(1)_Y (ref. 6,7·10⁻¹⁴, 5,3·10⁻¹⁴ y 2,3·10⁻¹⁴)', meas: worst.map(e3).join(', '), ok: worst.every(x => x < 1e-11) });
    rows.push({ label: 'copia con una transformación gauge aleatoria', pred: 'las densidades de los multipletes coinciden a < 10⁻¹⁰ (ref. 6·10⁻¹⁴)', meas: e3(dist), ok: dist < 1e-10 });
    rows.push({ label: 'norma fermiónica', pred: 'se conserva', meas: `${fmt(n0, 10)} → ${fmt(n1, 10)}`, ok: Math.abs(n1 - n0) < 1e-9 * n0 });
    return { id: 81, rows, note: 'En la base de quiralidad los saltos no mezclan L y R; solo los mezcla el paso de Yukawa, que en el vacío Φ = (0, v) es una rotación de ángulo y·v entre e_L y e_R (y entre u_L o d_L y su singlete). El neutrino es la componente del doblete perpendicular a Φ: no tiene pareja dextrógira y no tiene masa. La ley de Gauss sigue exacta porque el paso de Yukawa empuja también a Π (fórmulas cerradas): sin ese empuje, el Yukawa cambiaría la carga de SU(2) de los fermiones sin compensarla. En los 32 nodos de cuasi-energía π el salto anticonmuta con el Yukawa y la masa se cancela entre los dos pasos: son pseudo-dobladores sin masa (§2.21).' };
  }
});

/** Aceleración transversal de las siete especies (sin masa, k₀ = 0,3, σ = 12) bajo un campo uniforme en y que crece como θ = 2·10⁻⁴·t. */
async function smTransverse(ctx, z, f0, f1) {
  const u = scenarioUniverse('3d-128x128x4', 6); u.set_scenario_sm(1, true, false, 0.6, 0.4, 0.8); S.smCfg = { ng: 1, quarks: true, colour: false, g: 0.6, gp: 0.4, gs: 0.8 };
  u.set_yukawa_sm(0, 0, 0); u.set_sm_bosons_dynamic(false);
  for (let s = 0; s < 7; s++) u.inject_sm_packet(s, 20, 64, 2, 12, 0.3, 0, 0, 0);
  const y0 = SM_SPECIES.map((_, s) => u.species_centroid(s, 1)), ts = [], ys = SM_SPECIES.map(() => []);
  const tan2 = (0.4 / 0.6) ** 2;
  const sample = (t) => { ts.push(t); for (let s = 0; s < 7; s++) ys[s].push(minImage(u.species_centroid(s, 1) - y0[s], 128)); };
  sample(0); u.set_sm_link_field(1, 3, 0, 0);
  await ctx.run(160, 2, d => { const th = 2e-4 * d; u.set_sm_link_field(1, 3, th, z ? tan2 * th / 0.4 : -th / 0.4); if (d % 20 === 0) sample(d); ctx.progress(f0 + (f1 - f0) * d / 160, z ? 'campo del Z' : 'campo del fotón'); });
  return { acc: ys.map(y => 2 * quad3(ts, y).c2), ts, ys };
}
addExperiment({
  id: 82, title: 'Cargas y paridad', desc: 'Escenario 6 en 128×128×4 con fermiones sin masa (y = 0) y bosones fijos: paquetes de las siete especies que avanzan en +x (k₀ = 0,3, σ = 12) bajo un campo uniforme a lo largo de y que crece como θ = 2·10⁻⁴·t. Fotón: enlace T³ con ángulo θ y A_Y = −θ/g′ (fase e^{−iθQ}). Z: ángulo θ en T³ y A_Y = +tan²θ_W·θ/g′ (fase ∝ T³ − sin²θ_W·Q). Aceleración transversal de cada especie relativa a la de e_L, hasta el paso 160 (después la difracción reparte el paquete por todo el toro transversal).',
  async run(ctx) {
    const rows = [], q = [0, -1, -1, 2 / 3, -1 / 3, 2 / 3, -1 / 3], t3 = [0.5, -0.5, 0, 0.5, -0.5, 0, 0], s2 = 0.16 / 0.52;
    const ph = await smTransverse(ctx, false, 0, 0.5), zz = await smTransverse(ctx, true, 0.5, 1);
    for (let s = 0; s < 7; s++) {
      const r = ph.acc[s] / ph.acc[1], p = q[s] / -1;
      rows.push({ label: `fotón: ${SM_SPECIES[s]}`, pred: `Q/(−1) = ${fmt(p, 3)} ± 0,02`, meas: fmt(r, 3), ok: s === 1 ? null : Math.abs(r - p) < 0.02 });
    }
    for (let s = 0; s < 7; s++) {
      const r = zz.acc[s] / zz.acc[1], p = (t3[s] - s2 * q[s]) / (-0.5 + s2);
      rows.push({ label: `Z: ${SM_SPECIES[s]}`, pred: `(T³ − sin²θ_W·Q)/(−½ + sin²θ_W) = ${fmt(p, 3)} ± 2 %`, meas: fmt(r, 3), ok: s === 1 ? null : Math.abs(r - p) < 0.02 * Math.max(1, Math.abs(p)) });
    }
    const cols = ['#3fb950', '#6cb6ff', '#39c5cf', '#ff7b72', '#f0883e', '#d2a8ff', '#f2cc60'];
    return {
      id: 82, rows, note: 'Las cargas eléctricas −1, 0, 2/3 y −1/3 salen de las hipercargas (Q = T³ + Y) sin ponerlas a mano. El fotón ve igual a L y a R y no ve al neutrino. El Z se acopla a T³ − sin²θ_W·Q: distinto para e_L y e_R (−1,6 frente a 1) y ve al neutrino. Es la violación de paridad de la corriente neutra, que aquí sale de que solo los levógiros son dobletes. sin²θ_W = g′²/(g² + g′²) = 0,3077 con los acoplamientos de §3.19.',
      plot: { xlabel: 'paso', ylabel: 'desplazamiento en y con el fotón (celdas)', series: SM_SPECIES.map((n, s) => ({ x: ph.ts, y: ph.ys[s], label: n, color: cols[s] })) }
    };
  }
});

addExperiment({
  id: 83, title: 'El W solo ve a los levógiros', desc: 'Escenario 6 en 512×4×4, fermiones sin masa y W¹ estático en los enlaces x (ángulo φ = 0,05 por celda): un ν_L, un u_L y un e_R que avanzan en +x (k₀ = 0,5, σ = 40), 120 pasos. Fracciones convertidas ν_L → e_L y u_L → d_L frente a sin²(φt/2), y lo que pierde e_R. Después, el mismo ν_L con la masa de Yukawa del electrón (y_e = 0,4): el e_L creado oscila con e_R.',
  async run(ctx) {
    const rows = [], phi = 0.05, mk = (ye) => { const u = auxScenario(512, 4, 4, 6, 0); try { u.set_scenario_sm(1, true, false, 0.6, 0.4, 0.8); u.set_yukawa_sm(ye, 0, 0); u.set_sm_bosons_dynamic(false); u.set_sm_link_field(0, 1, phi, 0); return u; } catch (err) { u.free(); throw err; } };
    const ts = [], fn = [], fu = [], er = [], th = [];
    await withAuxAsync(mk(0), async (u) => {
      for (const s of [0, 3, 2]) u.inject_sm_packet(s, 100, 1.5, 1.5, 40, 0.5, 0, 0, 0);
      const ref = SM_SPECIES.map((_, s) => u.species_norm(s));
      for (let t = 1; t <= 120; t++) {
        u.step();
        if (t % 5 === 0) { ts.push(t); fn.push(u.species_norm(1) / (u.species_norm(0) + u.species_norm(1))); fu.push(u.species_norm(4) / (u.species_norm(3) + u.species_norm(4))); er.push(Math.abs(u.species_norm(2) - ref[2])); th.push(Math.sin(phi * t / 2) ** 2); }
        if (t % 10 === 0) { ctx.progress(0.7 * t / 120); await nextFrame(); }
      }
    });
    for (const t of [30, 60, 90, 120]) {
      const i = ts.indexOf(t), ex = Math.sin(phi * t / 2) ** 2;
      rows.push({ label: `paso ${t}: ν_L → e_L y u_L → d_L`, pred: `sin²(φt/2) = ${fmt(ex, 4)} ± 10⁻³ (ref. 0,4646, 0,9950, 0,6054 y 0,0199)`, meas: `${fmt(fn[i], 4)} y ${fmt(fu[i], 4)}`, ok: Math.abs(fn[i] - ex) < 1e-3 && Math.abs(fu[i] - ex) < 1e-3 });
    }
    const erMax = Math.max(...er);
    rows.push({ label: 'e_R (singlete de SU(2))', pred: 'no se convierte: cambio de su norma < 10⁻¹⁰', meas: e3(erMax), ok: erMax < 1e-10 });
    const eR = [];
    await withAuxAsync(mk(0.4), async (m) => {
      m.inject_sm_packet(0, 100, 1.5, 1.5, 40, 0.5, 0, 0, 0);
      for (let t = 1; t <= 120; t++) { m.step(); if (t % 5 === 0) eR.push(m.species_norm(2)); if (t % 10 === 0) { ctx.progress(0.7 + 0.3 * t / 120); await nextFrame(); } }
    });
    rows.push({ label: 'con y_e = 0,4: e_R', pred: 'aparece e_R: el e_L creado por el W oscila con e_R, porque la masa (del Higgs) mezcla L y R', meas: `máximo de la norma de e_R: ${fmt(Math.max(...eR), 4)} (sin Yukawa: ${e3(erMax)})`, ok: Math.max(...eR) > 0.01 });
    return {
      id: 83, rows, note: 'La corriente cargada es V − A porque solo los levógiros están en dobletes: el W¹ gira (ν_L, e_L) y (u_L, d_L) con exp(−iφT¹) en cada celda que atraviesan, y no toca a e_R. Con la masa de Yukawa del vacío de Higgs, el e_L creado se mezcla con e_R a ritmo y·v: la masa viene del Higgs, no de la caminata. El acoplamiento es quiral para paquetes cerca de k = 0; los dobladores de la red también ven al W (§2.21).',
      plot: { xlabel: 'paso', ylabel: 'fracción convertida', series: [{ x: ts, y: th, label: 'sin²(φt/2)', color: '#8b95a7', dash: true }, { x: ts, y: fn, label: 'ν_L → e_L', color: '#3fb950', points: true }, { x: ts, y: fu, label: 'u_L → d_L', color: '#ff7b72', points: true }, { x: ts, y: eR, label: 'e_R con y_e = 0,4', color: '#39c5cf' }] }
    };
  }
});

addExperiment({
  id: 84, title: 'Oscilaciones de sabor y violación de T', desc: 'Escenario Dirac en una tira 1D de 4096 celdas con un índice de sabor (§3.20): paquetes de la banda positiva de cada estado de masa con k₀ = 0,5 y σ = 300. Dos sabores, θ = 0,6 y m = 0,10 y 0,16: P(ν_e → ν_μ)(t) frente a la suma exacta sobre k y a la fórmula del continuo. Tres sabores, ángulos 0,58, 0,78 y 0,40, m = 0,10, 0,13 y 0,20: P(e → μ) − P(μ → e) con δ = π/2 y con δ = 0.',
  async run(ctx) {
    const rows = [], mk = (m, a, d, f) => { const u = auxScenario(4096, 1, 1, 2, 0.1); try { u.set_flavour_mixing(new Float32Array(m), new Float32Array(a), d); u.inject_flavour_packet(1000, 300, 0.5, f); return u; } catch (err) { u.free(); throw err; } };
    const ts = [], pm = [], pe = [], pc = [];
    const s22 = Math.sin(1.2) ** 2, dm2 = 0.16 ** 2 - 0.10 ** 2, E = 0.5;
    await withAuxAsync(mk([0.10, 0.16], [0.6], 0, 0), async (u) => {
      for (let t = 1; t <= 600; t++) {
        u.step();
        if (t % 10 === 0) { ts.push(t); pm.push(u.flavour_norms()[1]); pe.push(u.flavour_transition_exact(0, 1, t, 300, 0.5)); pc.push(s22 * Math.sin(dm2 * t / (4 * E)) ** 2); }
        if (t % 50 === 0) { ctx.progress(0.4 * t / 600); await nextFrame(); }
      }
    });
    let worst = 0; const at = [];
    for (const t of [100, 200, 300, 400, 500, 600]) { const i = ts.indexOf(t); worst = Math.max(worst, Math.abs(pm[i] - pe[i])); at.push(`${fmt(pm[i], 4)}/${fmt(pe[i], 4)}`); }
    rows.push({ label: 'P(ν_e → ν_μ), pasos 100–600 (medida/exacta)', pred: 'la suma exacta sobre k ± 0,005 (ref. 0,3535, 0,8378, 0,6655, 0,1172, 0,0851 y 0,6211)', meas: at.join(', '), ok: worst < 0.005 });
    const om = (m, k) => Math.acos(Math.cos(m) * Math.cos(k)), per = 2 * Math.PI / (om(0.16, 0.5) - om(0.10, 0.5));
    rows.push({ label: 'período de la oscilación', pred: `continuo: 4πE/Δm² = ${fmt(4 * Math.PI * E / dm2, 1)} pasos`, meas: `bandas de la red: 2π/(ω₂ − ω₁) = ${fmt(per, 1)} pasos (ref. 454; la red reduce ω₂ − ω₁)`, ok: null });
    const asym = async (d, f0) => withAuxAsync(mk([0.10, 0.13, 0.20], [0.58, 0.78, 0.40], d, 0), async (a) =>
      withAuxAsync(mk([0.10, 0.13, 0.20], [0.58, 0.78, 0.40], d, 1), async (b) => {
        const out = {}, ex = {};
        for (let t = 1; t <= 1400; t++) {
          a.step(); b.step();
          if ([200, 400, 600, 800, 1400].includes(t)) { out[t] = a.flavour_norms()[1] - b.flavour_norms()[0]; ex[t] = a.flavour_transition_exact(0, 1, t, 300, 0.5) - a.flavour_transition_exact(1, 0, t, 300, 0.5); }
          if (t % 100 === 0) { ctx.progress(f0 + 0.3 * t / 1400); await nextFrame(); }
        }
        return { out, ex, j: a.flavour_jarlskog() };
      }));
    const A = await asym(Math.PI / 2, 0.4), Z = await asym(0, 0.7);
    const T = [200, 400, 600, 800, 1400];
    rows.push({ label: `δ = π/2 (J = ${fmt(A.j, 4)}): P(e → μ) − P(μ → e)`, pred: `suma exacta ${T.map(t => fmt(A.ex[t], 3)).join(', ')} ± 0,005 (ref. +0,310, +0,752, −0,285, −0,655 y +0,481)`, meas: T.map(t => fmt(A.out[t], 3)).join(', '), ok: T.every(t => Math.abs(A.out[t] - A.ex[t]) < 0.005) && Math.abs(A.out[400]) > 0.5 });
    const z0 = Math.max(...T.map(t => Math.abs(Z.out[t])));
    rows.push({ label: 'δ = 0: P(e → μ) − P(μ → e)', pred: '0 (sin fase compleja no hay violación de T) < 10⁻⁶', meas: e3(z0), ok: z0 < 1e-6 });
    return {
      id: 84, rows, note: 'Un paquete creado en un sabor es una superposición de estados de masa que avanzan con frecuencias distintas: su sabor oscila. Es la interferencia de una sola partícula, clásica. Con tres sabores y una fase δ, la probabilidad de ida y la de vuelta difieren (violación de T, y de CP por CPT); el tamaño lo fija el invariante de Jarlskog, J = Im(U_e1·U_μ2·U*_e2·U*_μ1), y con δ = 0 la asimetría es exactamente 0. Las masas de los neutrinos no están en el modelo estándar mínimo (harían falta ν_R o una masa de Majorana).',
      plot: { xlabel: 'paso', ylabel: 'P(ν_e → ν_μ)', series: [{ x: ts, y: pm, label: 'caminata' }, { x: ts, y: pe, label: 'suma exacta sobre k', color: '#8b95a7', dash: true }, { x: ts, y: pc, label: 'continuo sin²2θ·sin²(Δm²t/4E)', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 85, title: 'Tres generaciones', desc: 'Escenario 6 con tres generaciones en 4³ (<code>set_yukawa_matrices_sm</code>): matrices de Yukawa aleatorias Y = W·diag(y)·V† con W y V unitarias y los valores singulares de §3.20 (e: 0,05, 0,21, 0,43; d: 0,08, 0,17, 0,37; u: 0,11, 0,26, 0,52). Las masas del operador de dos pasos en k = 0, |V_CKM| de sus autovectores frente a |W_u†·W_d|, y J frente a det[Y_u·Y_u†, Y_d·Y_d†]/(2i·Π(Δm²_u)·Π(Δm²_d)). Después, las mismas W y V reales (fase nula).',
  async run(ctx) {
    const rows = [];
    const seed = (Math.random() * 2 ** 31) >>> 0, sv = [0.05, 0.08, 0.11, 0.17, 0.21, 0.26, 0.37, 0.43, 0.52];
    await withAuxAsync(auxScenario(4, 4, 4, 6, 0), async (u) => {
      u.set_scenario_sm(3, true, true, 0.6, 0.4, 0.8);
      const setY = (real) => { const m = u.random_yukawa_matrices(seed, real); u.set_yukawa_matrices_sm(m.slice(0, 18), m.slice(18, 36), m.slice(36, 54)); };
      setY(false); ctx.progress(0.2, 'diagonalizando (90 × 90)'); await nextFrame();
      const ev = Array.from(u.sm_spectrum(0, 0, 0)), pos = [];
      for (const e of ev) if (e > 1e-6 && !pos.some(p => Math.abs(p - e) < 1e-7)) pos.push(e);
      const nulls = ev.filter(e => Math.abs(e) < 1e-6).length, err = pos.length === 9 ? Math.max(...pos.map((p, i) => Math.abs(p - sv[i]))) : NaN;
      rows.push({ label: 'cuasi-energías positivas en k = 0', pred: `los valores singulares ${sv.join(', ')} (a < 10⁻⁶) y 6 modos nulos (3 neutrinos × 2)`, meas: `${pos.map(p => fmt(p, 5)).join(', ')}; nulos: ${nulls}; error ${e3(err)}`, ok: pos.length === 9 && err < 1e-6 && nulls === 6 });
      ctx.progress(0.5, 'CKM de los autovectores'); await nextFrame();
      const walk = Array.from(u.sm_walk_ckm()), ckm = Array.from(u.ckm()), dv = Math.max(...walk.map((x, i) => Math.abs(x - ckm[i])));
      const mat = (v) => [0, 1, 2].map(i => [0, 1, 2].map(j => fmt(v[3 * i + j], 4)).join(' ')).join(' | ');
      rows.push({ label: '|V_CKM|', pred: `|W_u†·W_d| = [${mat(ckm)}]`, meas: `autovectores de la caminata: [${mat(walk)}]; diferencia ${e3(dv)}`, ok: dv < 1e-4 });
      const jc = u.jarlskog_check();
      rows.push({ label: 'invariante de Jarlskog', pred: `J = Im(V_ud·V_cs·V*_us·V*_cd) = ${fmt(ckm[9], 6)}`, meas: `det[Y_u·Y_u†, Y_d·Y_d†]/(2i·Π·Π) = ${fmt(jc[3], 6)} (error relativo ${e3(Math.abs(jc[0] / jc[1] - 1))}; parte real del det ${e3(jc[2])})`, ok: Math.abs(jc[0] / jc[1] - 1) < 1e-9 });
      setY(true); const jr = u.ckm()[9], jr2 = u.jarlskog_check()[3];
      rows.push({ label: 'fase nula (W y V reales)', pred: 'J = 0', meas: `J = ${e3(jr)}; del conmutador ${e3(jr2)}`, ok: Math.abs(jr) < 1e-7 && Math.abs(jr2) < 1e-6 });
    });
    return { id: 85, rows, note: `Semilla ${seed}. Con tres generaciones las matrices de Yukawa no tienen por qué ser diagonales en la base en que actúan los W. El paso exacto rota cada sector a la base de valores singulares (Y = W·diag(y)·V†), aplica tres Yukawas escalares con su empuje sobre Π y deshace la rotación. Las masas son los valores singulares por v, y la matriz que conecta los estados de masa de tipo u con los de tipo d es la CKM, V = W_u†·W_d (Kobayashi y Maskawa, 1973). Su fase la mide J, que también sale del conmutador de las matrices de masa. Por qué hay tres generaciones no lo explica el modelo estándar, y tampoco esto.` };
  }
});

// ---------------------------------------------------------------- experimentos de la fase 9
addExperiment({
  id: 86, title: 'Pares de Schwinger con el mar lleno', desc: 'Laboratorio de pares, 1D, m = 0,1, 4096 modos, campo uniforme con q·E = 0,005, 0,01, 0,02 y 0,04. La tasa de pares es la pendiente del número de pares entre q·E·t = 1,5 y 3,0 (cada modo cruza cada hueco una vez como mucho). Caminata convencional y de Gupta y Short (θ = 0,3). Después, el mar de la caminata convencional en un anillo de 128 celdas con fases de enlace aleatorias que cambian cada paso (400 pasos).',
  async run(ctx) {
    const u = plLab(), rows = [], qs = [0.005, 0.01, 0.02, 0.04], c3 = u.lazy_walk_c_eff(0.1, 0.3), conv = [], gs = [];
    for (const [j, qe] of qs.entries()) {
      const s0 = await runInWorker('pair_rate_schwinger', [0.1, qe, 4096, 0]);
      const r = s0.rate, occ = s0.maxOcc, p = 2 * schPred(0.1, qe, 1); conv.push(r);
      rows.push({ label: `convencional, q·E = ${qe}`, pred: `2·(qE/2π)·e^(−πm²/qE) = ${e3(p)} ± 3 % (el 2: el hueco de Floquet en k = π)`, meas: `${e3(r)} (cociente ${fmt(r / p, 4)}); ocupación máxima ${fmt(occ, 3)}`, ok: Math.abs(r / p - 1) < 0.03 && occ <= 1 });
      const s3 = await runInWorker('pair_rate_schwinger', [0.1, qe, 4096, 0.3]);
      const g = s3.rate, pg = schPred(0.1, qe, c3); gs.push(g);
      rows.push({ label: `Gupta y Short (θ = 0,3), q·E = ${qe}`, pred: `una especie, (qE/2π)·e^(−πm²/(c_ef·qE)) = ${e3(pg)} ± 2 %`, meas: `${e3(g)} (cociente ${fmt(g / pg, 4)})`, ok: Math.abs(g / pg - 1) < 0.02 });
      ctx.progress((j + 1) / 5); await nextFrame();
    }
    rows.push({ label: 'c_ef de la banda (θ = 0,3)', pred: '0,9388 ± 0,001 (cos θ = 0,9553)', meas: fmt(c3, 5), ok: Math.abs(c3 - 0.9388) < 0.001 });
    const inert = await runInWorker('sea_inertness', [128, 400, 86n]);
    rows.push({ label: 'mar convencional con fases aleatorias', pred: 'max |n − 1| y |j| < 10⁻¹¹ (ref. 4·10⁻¹⁴): la densidad y la corriente no se mueven', meas: e3(inert), ok: inert < 1e-11 });
    return {
      id: 86, rows, note: 'Con el mar de Dirac lleno, un campo uniforme barre k a ritmo q·E y cada modo que cruza el hueco salta a la banda positiva con p = exp(−π·m²/(c·q·E)) (Landau–Zener): cada salto es un par, y el hueco que deja en el mar es la antipartícula. La ocupación de cada modo nunca pasa de 1: es la estadística de Fermi (Pauli), exacta para fermiones libres en un campo clásico. Con la caminata convencional sale el doble del continuo porque el hueco de Floquet en k = π es idéntico al de k = 0: un pseudo-doblador (Gupta y Short, 2026). La caminata de Gupta y Short no lo tiene y da una sola especie, con la velocidad c_ef de su banda. En 1D, el mar de la caminata convencional es inerte: la transformación escalonada lo lleva a su complemento, así que su densidad y su corriente son las de medio llenado con cualquier campo.',
      plot: { xlabel: 'q·E', ylabel: 'log₁₀ tasa (pares por celda y paso)', series: [{ x: qs, y: qs.map(q => Math.log10(2 * schPred(0.1, q, 1))), label: '2 × continuo', color: '#8b95a7', dash: true }, { x: qs, y: conv.map(Math.log10), label: 'convencional', points: true }, { x: qs, y: qs.map(q => Math.log10(schPred(0.1, q, c3))), label: 'una especie (c_ef)', color: '#f0883e', dash: true }, { x: qs, y: gs.map(Math.log10), label: 'Gupta y Short', color: '#f0883e', points: true }] }
    };
  }
});

addExperiment({
  id: 87, title: 'Desintegraciones de un Higgs y de un W clásicos', desc: 'Laboratorio de pares, 3D, campos homogéneos, 2000 pasos, |q| en una ventana de ±0,05 alrededor de la resonancia (24 direcciones, paso 0,0004). Higgs (m_f = 0,05, m_H = 0,2, δm = 10⁻⁴) sobre el Dirac de §2.16: nodos de cuasi-energía 0 y π. W¹ (M = 0,2, θ₀ = 10⁻⁴) sobre el doblete L sin masa. Tarda ~1 minuto.',
  async run(ctx) {
    const u = plLab(), rows = [], ph = higgsPred(0.05, 0.2, 1e-4), pw = wPred(0.2, 1e-4);
    const hn = [0, 32, 40, 42, 1, 21, 33], wn = [0, 32, 1, 21], hr = [], wr = [];
    for (const [j, n] of hn.entries()) { hr.push((await decayRate(u, 0, n, 0.05, 0.2, 1e-4)) / ph); ctx.progress((j + 1) / (hn.length + wn.length), `Higgs, nodo ${nodeLabel(n)}`); await nextFrame(); }
    for (const [j, n] of wn.entries()) { wr.push((await decayRate(u, 1, n, 0, 0.2, 1e-4)) / pw); ctx.progress((hn.length + j + 1) / (hn.length + wn.length), `W, nodo ${nodeLabel(n)}`); await nextFrame(); }
    hn.forEach((n, i) => rows.push({ label: `Higgs → f f̄, nodo ${nodeLabel(n)} (cuasi-energía ${nodeOdd(n) ? 'π' : '0'})`, pred: nodeOdd(n) ? 'sin masa: no se acopla al Higgs (< 0,01 × Γ·n; ref. 0,001)' : `Γ·n = m_H²δm²β³/(16π) = ${e3(ph)} (ref. 1,000–1,003 con la ventana estrecha)`, meas: `${fmt(hr[i], 4)} × Γ·n`, ok: nodeOdd(n) ? hr[i] < 0.01 : Math.abs(hr[i] - 1) < 0.03 }));
    wn.forEach((n, i) => rows.push({ label: `W¹ → ℓν, nodo ${nodeLabel(n)} (cuasi-energía ${nodeOdd(n) ? 'π' : '0'})`, pred: `M²θ₀²/(96π) = ${e3(pw)} en todos los nodos (ref. 1,011)`, meas: `${fmt(wr[i], 4)} × Γ·n`, ok: Math.abs(wr[i] - 1) < 0.03 }));
    const h0 = hr.filter((_, i) => !nodeOdd(hn[i])), mh = h0.reduce((a, b) => a + b, 0) / h0.length, mw = wr.reduce((a, b) => a + b, 0) / wr.length;
    rows.push({ label: 'tasa de la red: Higgs', pred: '32 nodos de cuasi-energía 0 × Γ; los 32 de π, sin masa, no cuentan', meas: `≈ ${fmt(32 * mh, 2)} Γ·n`, ok: Math.abs(32 * mh / 32 - 1) < 0.03 });
    rows.push({ label: 'tasa de la red: W', pred: '64 nodos × Γ (la mitad, de la quiralidad contraria)', meas: `≈ ${fmt(64 * mw, 2)} Γ·n`, ok: Math.abs(mw - 1) < 0.03 });
    return {
      id: 87, rows, note: 'El Higgs y el W son condensados clásicos homogéneos: un Higgs que oscila es un condensado de cuantos de densidad n = ½·m_H·h₀², y su "desintegración" es la producción de pares a primer orden (Γ = y²m_Hβ³/(8π), la anchura del modelo estándar con y = m_f/v). No es la desintegración de un bosón aislado. La red multiplica cada especie: cada nodo del operador de dos pasos da la tasa del continuo, así que el Higgs produce 32Γ (los 32 nodos de cuasi-energía π no tienen masa y no se acoplan) y el W, 64Γ, la mitad en nodos de la quiralidad contraria (Nielsen–Ninomiya en una desintegración). Los nodos de π son los pseudo-dobladores de Gupta y Short (2026) y los dobladores en π de Bakircioglu, Arnault y Arrighi (2025): aquí solo se cuentan y se miden sus consecuencias.',
      plot: { xlabel: 'nodo (Higgs: 7, luego W: 4)', ylabel: 'tasa / Γ·n', series: [{ x: hr.map((_, i) => i), y: hr, label: 'Higgs', points: true }, { x: wr.map((_, i) => hn.length + i), y: wr, label: 'W¹', color: '#f0883e', points: true }] }
    };
  }
});

addExperiment({
  id: 88, title: 'Rotura de la cuerda', desc: 'Laboratorio de pares, anillo de 128 celdas con el mar lleno, caminata de Gupta y Short (m = 0,3, θ = 0,5), cargas ±q (q = 0,4) a distancia d, reacción E ← E − q·j y A ← A − E, vacío libre al empezar. d = 48 durante 1000 pasos; d = 4; el control con la caminata convencional (θ = 0); y la fracción de campo que queda dentro de la cuerda (media entre los pasos 300 y 800) frente a d.',
  async run(ctx) {
    const rows = [];
    const ts = [], ein = [], qp = [];
    let gauss = 0, ef0 = NaN, fe = NaN, pe = null, last = null, dev = 0;
    const ds = [4, 6, 8, 10, 12, 16, 24, 32], frac = [];
    try {
      // Energía fermiónica inicial en t = 0 (string_breaking_pairs libera los búferes del Worker al terminar)
      await runInWorker('string_breaking_start', [128, 0.3, 0.5, 0.4, 48]);
      fe = (await runInWorker('string_breaking_pairs', []))[1];

      // Evolución principal d = 48 durante 1000 pasos en Web Worker (sin bloquear el hilo UI)
      await runInWorker('string_breaking_start', [128, 0.3, 0.5, 0.4, 48]);
      ef0 = (await runInWorker('string_breaking_step', [0])).out[4];
      for (let t = 5; t <= 1000; t += 5) {
        const { out: o } = await runInWorker('string_breaking_step', [5]);
        gauss = Math.max(gauss, o[3]);
        ts.push(t); ein.push(o[0]); qp.push(o[1]);
        if (t % 50 === 0) ctx.progress(0.4 * t / 1000, 'd = 48');
      }
      last = (await runInWorker('string_breaking_step', [0])).out;
      pe = await runInWorker('string_breaking_pairs', []);

      const i100 = ts.indexOf(100), win = ein.filter((_, i) => ts[i] >= 300 && ts[i] <= 600);
      rows.push({ label: 'd = 48: campo dentro de la cuerda (pasos 300–600)', pred: '< 0,15 (E₀ = 0,4; ref. 0,03–0,11)', meas: `${fmt(Math.min(...win), 3)} – ${fmt(Math.max(...win), 3)}; en el paso 100, ${fmt(ein[i100], 3)}`, ok: Math.max(...win) < 0.15 });
      rows.push({ label: 'd = 48: carga inducida a menos de 15 celdas de +q', pred: 'entre −0,35 y −0,15 (ref. −0,17 en el paso 100 y −0,22 a −0,30 después)', meas: [100, 300, 600, 1000].map(t => fmt(qp[ts.indexOf(t)], 3)).join(', ') + ' (pasos 100, 300, 600 y 1000)', ok: [300, 600, 1000].every(t => qp[ts.indexOf(t)] > -0.35 && qp[ts.indexOf(t)] < -0.15) });
      rows.push({ label: 'd = 48: pares y energía', pred: '~2 pares (ref. 1,9); la energía del campo pasa a los fermiones', meas: `${fmt(pe[0], 2)} pares; campo ${fmt(ef0, 2)} → ${fmt(last[4], 2)}; Σε de los fermiones ${fmt(fe, 2)} → ${fmt(pe[1], 2)}`, ok: pe[0] > 1 && pe[0] < 3 });
      rows.push({ label: 'ley de Gauss', pred: '< 10⁻¹¹', meas: e3(gauss), ok: gauss < 1e-11 });

      // Control convencional (θ = 0, mar inerte)
      await runInWorker('string_breaking_start', [128, 0.3, 0.0, 0.4, 48]);
      for (let t = 50; t <= 600; t += 50) {
        const { out: o } = await runInWorker('string_breaking_step', [50]);
        dev = Math.max(dev, Math.abs(o[0] - Math.fround(0.4)));
        ctx.progress(0.4 + 0.1 * t / 600, 'θ = 0');
      }
      rows.push({ label: 'control: caminata convencional (θ = 0)', pred: 'el campo no se mueve (mar inerte): |E − 0,4| < 10⁻⁹', meas: e3(dev), ok: dev < 1e-9 });

      // Barrido en distancia d = 4..32
      for (const [j, d] of ds.entries()) {
        await runInWorker('string_breaking_start', [128, 0.3, 0.5, 0.4, d]);
        let s = 0, c = 0;
        for (const chunk of [100, 100, 99]) { await runInWorker('string_breaking_step', [chunk]); }
        for (let t = 300; t <= 800; t += 5) {
          const { out: o } = await runInWorker('string_breaking_step', [t === 300 ? 1 : 5]);
          s += o[0]; c++;
        }
        frac.push(s / c / 0.4);
        ctx.progress(0.5 + 0.5 * (j + 1) / ds.length, `d = ${d}`);
      }
    } finally {
      try { await runInWorker('reset_lab_buffers', []); } catch (_) { /* ignore */ }
    }
    rows.push({ label: 'fracción de campo que queda frente a d', pred: 'gradual: 0,89 (d = 4, por debajo de 2m) … 0,35 (d = 32)', meas: ds.map((d, i) => `${d}: ${fmt(frac[i], 2)}`).join(', '), ok: frac[0] > 0.8 && frac[frac.length - 1] < 0.45 && frac[0] > frac[frac.length - 1] });
    return {
      id: 88, rows, note: 'Con la caminata sin dobladores de Gupta y Short y la reacción de los fermiones sobre el campo, la cuerda entre dos cargas se rompe: se crean pares en la cuerda, se separan y apantallan las cargas, y la energía pasa del campo a los fermiones. Es la rotura de la cuerda de Hebenstreit, Berges y Gelfand (2013) en campo medio (la aproximación clásico-estadística sin promediar condiciones iniciales) y solo en 1D: la rotura es gradual, sin umbral nítido, y por debajo de 2m solo hay polarización del vacío. Su versión cuántica completa se observa hoy en simuladores cuánticos (De et al., 2026). Con la caminata convencional el mar es inerte y el campo no se mueve.',
      plot: { xlabel: 'paso (d = 48)', ylabel: 'E dentro de la cuerda y carga junto a +q', series: [{ x: ts, y: ein, label: 'E dentro' }, { x: ts, y: qp, label: 'carga junto a +q', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 89, title: 'Z → f f̄ y sus fracciones de ramificación', desc: 'Laboratorio de pares, 3D: un Weyl sin masa, levógiro o dextrógiro, con una fase abeliana homogénea φ(t) = φ₀·cos(M·t) en los enlaces z (φ₀ = 10⁻⁴, M = 0,2, 2000 pasos), en cuatro nodos. Después, las fracciones de ramificación del Z a nivel árbol con s² = 0,2312 y con el s² de la red.',
  async run(ctx) {
    const u = plLab(), rows = [], p = zPred(0.2, 1e-4), nodes = [0, 32, 1, 21];
    for (const [j, n] of nodes.entries()) {
      const l = (await decayRate(u, 2, n, 0, 0.2, 1e-4)) / p;
      const r = (await decayRate(u, 3, n, 0, 0.2, 1e-4)) / p;
      rows.push({ label: `nodo ${nodeLabel(n)}`, pred: `M²φ₀²/(48π) = ${e3(p)} para L y para R (ref. 1,009)`, meas: `L ${fmt(l, 4)}, R ${fmt(r, 4)}`, ok: Math.abs(l - 1) < 0.03 && Math.abs(r - 1) < 0.03 });
      ctx.progress((j + 1) / nodes.length); await nextFrame();
    }
    const readZBranch = (s2w) => {
      const ptr = u.z_branching_ptr(s2w);
      const len = typeof u.z_branching_len === 'function' ? Math.min(4, u.z_branching_len()) : 4;
      return len > 0 ? Array.from(f64view(ptr, len)) : [];
    };
    const b = readZBranch(0.2312), bl = readZBranch(0.16 / 0.52);
    rows.push({ label: 'invisible (3 neutrinos), s² = 0,2312', pred: 'PDG 20,00 %', meas: `${fmt(100 * b[0], 2)} %`, ok: Math.abs(b[0] - 0.2054) < 1e-3 });
    rows.push({ label: 'hadrones (sin el top), s² = 0,2312', pred: 'PDG 69,91 %', meas: `${fmt(100 * b[1], 2)} %`, ok: Math.abs(b[1] - 0.6913) < 1e-3 });
    rows.push({ label: 'leptones cargados, s² = 0,2312', pred: 'PDG 3 × 3,366 % = 10,10 %', meas: `${fmt(100 * b[2], 2)} %; Γ(νν̄)/Γ(ℓ⁺ℓ⁻) = ${fmt(b[3], 3)} (ref. 1,99)`, ok: Math.abs(b[2] - 0.1033) < 1e-3 });
    rows.push({ label: 'con el s² de la red (0,3077)', pred: 'ref. 21,8 %, 66,7 % y 11,5 %', meas: `${fmt(100 * bl[0], 1)} %, ${fmt(100 * bl[1], 1)} % y ${fmt(100 * bl[2], 1)} %`, ok: null });
    return { id: 89, rows, note: 'El Z actúa sobre cada especie de Weyl como una fase abeliana de amplitud φ_f = θ₀·(T³ − s²Q)/c², y cada especie produce M²·φ_f²/(48π) pares por volumen y tiempo (Γ = c_f²·M/(24π) para un acoplamiento vectorial a un Weyl). Las fracciones salen de (T³ − s²Q)² sumado sobre L y R, ×3 en los quarks: el invisible cuenta los tres neutrinos, que el Z ve aunque no tengan carga. El árbol sin masas ni QCD acierta al ~1 %; faltan las masas de los fermiones (el b y el τ), las correcciones de QCD (≈ +4 % en los hadrones) y las electrodébiles. El slider de s² del laboratorio de pares muestra cómo cambian.' };
  }
});

addExperiment({
  id: 90, title: 'Quarks en un campo de color', desc: 'Laboratorio de pares, 1D: SU(3) completo con el enlace U = exp(−i·g·E·t·n·T), la caminata de Gupta y Short (m = 0,1, θ = 0,3), 2048 modos por color y el mar lleno de cada color, con g·E = 0,06 a lo largo de T³, de T⁸ y de una dirección aleatoria (el mismo |E|).',
  async run(ctx) {
    const u = plLab(), rows = [], c = u.lazy_walk_c_eff(0.1, 0.3), out = [];
    for (const [j, d] of ['3', '8', 'r'].entries()) {
      const n = colourDir(d), lam = Array.from(u.colour_channel_charges(n));
      const pr = lam.reduce((s, l) => s + (Math.abs(l) > 1e-9 ? schPred(0.1, Math.abs(l) * 0.06, c) : 0), 0);
      const r = await runInWorker('pair_rate_colour_schwinger', [n, 0.06, 0.1, 0.3, 2048]); out.push(r);
      rows.push({ label: `campo a lo largo de ${d === 'r' ? 'una dirección aleatoria' : 'T' + (d === '3' ? '³' : '⁸')}`, pred: `Σ_i (|λ_i|gE/2π)·e^(−πm²/(c|λ_i|gE)) = ${e3(pr)} ± 1 %, con λ = ${lam.map(x => fmt(x, 3)).join(', ')} (Tr(n·T)² = ½; Tr(n·T)³ = ${fmt(cubicInv(lam), 3)})`, meas: `${e3(r)} (cociente ${fmt(r / pr, 4)})`, ok: Math.abs(r / pr - 1) < 0.01 });
      ctx.progress((j + 1) / 3); await nextFrame();
    }
    rows.push({ label: 'T³ frente a T⁸ con el mismo |E|', pred: 'distintas (> 5 %): dependen del segundo invariante, no solo de E^a·E^a', meas: `${fmt(100 * (out[0] / out[1] - 1), 1)} % más con T³ (ref. 8 %)`, ok: out[0] > 1.05 * out[1] });
    return { id: 90, rows, note: 'Con un campo de color homogéneo a lo largo de n, cada autovalor λ_i de n·T es un canal abeliano de carga |λ_i|·g y la tasa es la suma de las de Schwinger de cada canal. Los autovalores dependen de los dos invariantes de Casimir del campo, E^a·E^a y (d_abc·E^a·E^b·E^c)², así que con el mismo |E| la producción cambia con la dirección de color (Nayak, 2005). A lo largo de T³ los autovalores son ±½ y 0: el tercer color no tiene carga en ese campo y no se produce. Es un campo de fondo clásico: no hay gluones cuantizados ni confinamiento.' };
  }
});

addExperiment({
  id: 91, title: 'Higgs → W y Z clásico', desc: 'Escenario electrodébil en 32³ (g = 0,6, g′ = 0,4, κ = 0,25, s = 2, v = 1), Higgs uniforme con m_H = 0,6 (λ = 0,09) y δ₀ = 0,2, semilla transversa de ħ_ef/2 por enlace (ħ_ef = 10⁻⁸), 900 pasos: la energía eléctrica de W±, Z y fotón en las capas resonantes frente a Floquet, y el reparto de energía. Después, el control con m_H = 0,35 < 2M_W en 24³. Tarda ~1–2 minutos.',
  async run(ctx) {
    const rows = [];
    const ewU = (grid, lam) => { const u = ctx.universe(grid); u.set_field_substeps(2); u.set_em(2, 0.2, 0.25); u.set_electroweak_couplings(0.6, 0.4); u.set_higgs(2, 1, lam); return u; };
    const u = ewU('3d-32', 0.09); u.set_higgs_oscillation(0.2, 1e-8, 91n);
    const res = resonantShells(u, shellPower(u)), ms = u.higgs_masses();
    const ts = [], pw = [], pz = [], pg = []; let split300 = null;
    const pick = (sh, k2) => sh.find(s => Math.abs(s.k2 - k2) < 1e-6) || { w: 0, z: 0, g: 0 };
    await ctx.run(900, 2, d => {
      if (d % 15 === 0) { const sh = shellPower(u); ts.push(d); pw.push(pick(sh, res.w.k2).w); pz.push(pick(sh, res.z.k2).z); pg.push(sh.reduce((s, x) => s + x.g, 0)); }
      if (d === 300) split300 = u.gauge_energy_split();
      ctx.progress(0.75 * d / 900, 'm_H = 0,6');
    });
    const fit = (ys, a, b) => { const xs = [], ls = []; ts.forEach((t, i) => { if (t >= a && t <= b && ys[i] > 0) { xs.push(t); ls.push(Math.log(ys[i])); } }); return 0.5 * linFit(xs, ls).b; };
    const gw = fit(pw, 60, 300), gz = fit(pz, 60, 300), gg = fit(pg, 60, 300);
    rows.push({ label: 'masas', pred: 'm_H > 2M_Z > 2M_W: la resonancia existe', meas: `m_H = ${fmt(ms[3], 3)}, M_W = ${fmt(ms[0], 4)}, M_Z = ${fmt(ms[1], 4)}`, ok: ms[3] > 2 * ms[1] });
    rows.push({ label: `Z en la capa k̂² = ${fmt(res.z.k2, 4)} (fase lineal, t = 60–300)`, pred: `Floquet ${fmt(res.z.mu, 4)} ± 15 % (el muestreo de una potencia que oscila da ±10 %)`, meas: fmt(gz, 4), ok: Math.abs(gz / res.z.mu - 1) < 0.15 });
    rows.push({ label: `W en la capa k̂² = ${fmt(res.w.k2, 4)}`, pred: `Floquet ${fmt(res.w.mu, 4)} ± 15 %`, meas: fmt(gw, 4), ok: Math.abs(gw / res.w.mu - 1) < 0.15 });
    rows.push({ label: 'fotón (todas las capas, fase lineal)', pred: 'no crece: no ve a φ', meas: `exponente ${fmt(gg, 4)}`, ok: gg < 0.25 * Math.min(res.w.mu, res.z.mu) });
    const end = u.gauge_energy_split(), frac = (e) => {
      if (!e || e.length < 5) return '—';
      const t = e[2] + e[3] + e[4];
      return `W± ${fmt(100 * e[2] / t, 1)} %, Z ${fmt(100 * e[3] / t, 1)} %, fotón ${fmt(100 * e[4] / t, 1)} %`;
    };
    const ok300 = Boolean(split300 && split300.length >= 5) && split300[4] / (split300[2] + split300[3] + split300[4]) < 0.1;
    rows.push({ label: 'energía eléctrica de gauge en t = 300', pred: 'casi toda del Z y el W (ref. 93,5 % Z, 5,9 % W, 0,6 % fotón)', meas: frac(split300), ok: ok300 });
    rows.push({ label: 'fase no lineal (t = 900)', pred: 'la redispersión reparte la energía, fotón incluido; el Higgs pierde energía (ref. 589 → 264)', meas: `${frac(end)}; Higgs ${fmt(split300 && split300.length >= 2 ? split300[1] : NaN, 1)} (t = 300) → ${fmt(end[1], 1)}; Gauss ${e3(u.higgs_gauss_residuals()[0])}`, ok: end[4] / (end[2] + end[3] + end[4]) > 0.02 });
    const c = ewU('3d-24', 0.030625); c.set_higgs_oscillation(0.2, 1e-8, 92n);
    const resc = resonantShells(c, shellPower(c)), e0 = c.gauge_energy_split(); let emax = 0;
    await ctx.run(600, 4, d => { if (d % 50 === 0) { const e = c.gauge_energy_split(); emax = Math.max(emax, e[2] + e[3]); } ctx.progress(0.75 + 0.25 * d / 600, 'control m_H = 0,35'); });
    rows.push({ label: 'control: m_H = 0,35 < 2M_W = 0,424', pred: 'Floquet 0 en todas las capas: nada crece', meas: `Floquet máximo ${fmt(Math.max(resc.w.mu, resc.z.mu), 5)}; energía de W y Z ${e3(e0[2] + e0[3])} → máx ${e3(emax)}`, ok: Math.max(resc.w.mu, resc.z.mu) < 1e-3 && emax < 10 * (e0[2] + e0[3]) });
    return {
      id: 91, rows, note: 'Un Higgs homogéneo que oscila modula la masa de los W y del Z, y cada modo transverso obedece Ẅ + (κk̂² + M²(t))W = 0: la resonancia paramétrica principal está en ω_k ≈ m_H/2, la versión clásica y estimulada de H → WW y H → ZZ, que solo existe si m_H > 2M (Rajantie, Saffin y Copeland, 2001). El fotón no ve a φ y no crece en la fase lineal (no hay H → γγ en el árbol); aparece después por redispersión. Es la aproximación clásico-estadística del recalentamiento, válida con ocupaciones grandes: la semilla es ħ_ef/2 por enlace (ħ_ef = 10⁻⁸) y los exponentes no dependen de ella. No es la desintegración de un Higgs aislado.',
      plot: { xlabel: 'paso', ylabel: 'log₁₀ energía eléctrica', series: [{ x: ts, y: pw.map(v => Math.log10(Math.max(v, 1e-300))), label: `W, k̂² = ${fmt(res.w.k2, 3)}` }, { x: ts, y: pz.map(v => Math.log10(Math.max(v, 1e-300))), label: `Z, k̂² = ${fmt(res.z.k2, 3)}`, color: '#f0883e' }, { x: ts, y: pg.map(v => Math.log10(Math.max(v, 1e-300))), label: 'fotón', color: '#f2cc60' }, ...(pz.length > 2 ? [{ x: [ts[2], 300], y: [Math.log10(Math.max(pz[2], 1e-300)), Math.log10(Math.max(pz[2], 1e-300)) + 2 * res.z.mu * (300 - ts[2]) / Math.LN10], label: 'Floquet (Z)', color: '#8b95a7', dash: true }] : [])] }
    };
  }
});

/** Tasa de crecimiento de la amplitud: la mitad de la pendiente de ln E entre 10³ veces el suelo y 10⁻³ veces el máximo. */
function growthRate(ts, es) {
  const floor = Math.min(...es.slice(1, 8)), max = Math.max(...es), xs = [], ls = [];
  es.forEach((e, i) => { if (e > 1e3 * floor && e < 1e-3 * max) { xs.push(ts[i]); ls.push(Math.log(e)); } });
  return xs.length > 2 ? 0.5 * linFit(xs, ls).b : NaN;
}
addExperiment({
  id: 92, title: 'Gluones y W desde un campo magnético', desc: 'SU(2) puro en 32×32×8 con un campo cromomagnético uniforme a lo largo de T³ (B·L² = 4πm, uno y dos cuantos) y semilla de 10⁻⁶ en los enlaces; y el escenario electrodébil (λ = 0,5) con un campo electromagnético uniforme de un cuanto, U(1)_Y compacta, con v = 0,15 (κB > M_W²) y v = 0,3 (κB < M_W²), y el fondo sin semilla con la U(1)_Y compacta y sin ella.',
  async run(ctx) {
    const rows = [], k = 0.25, series = [];
    for (const [j, m] of [1, 2].entries()) {
      const u = ctx.universe('3d-32x32x8'); u.set_gauge_group(2); u.set_uniform_colour_b(m, 1e-6);
      const ts = [0], es = [u.charged_gluon_energy()], b = 4 * Math.PI * m / 1024;
      await ctx.run(400, 8, d => { ts.push(d); es.push(u.charged_gluon_energy()); ctx.progress(0.25 * (j + d / 400), `Nielsen–Olesen, ${m} cuanto${m > 1 ? 's' : ''}`); });
      const r = growthRate(ts, es), p = Math.sqrt(k * b);
      rows.push({ label: `gluones cargados, ${m} cuanto${m > 1 ? 's' : ''} (B = ${fmt(b, 5)})`, pred: `√(κB) = ${fmt(p, 5)} ± 2 % (ref. 0,05540 y 0,07842)`, meas: `${fmt(r, 5)}; energía ${e3(es[3])} → ${fmt(Math.max(...es), 3)} (satura); Gauss ${e3(u.gauss_residual())}`, ok: Math.abs(r / p - 1) < 0.02 });
      series.push({ x: ts, y: es.map(e => Math.log10(Math.max(e, 1e-300))), label: `gluones, ${m} cuanto${m > 1 ? 's' : ''}`, color: j ? '#f0883e' : '#6cb6ff' });
    }
    const ew = (v) => { const u = ctx.universe('3d-32x32x8'); u.set_field_substeps(2); u.set_em(2, 0.2, 0.25); u.set_electroweak_couplings(0.6, 0.4); u.set_higgs(2, v, 0.5); return u; };
    const b = 4 * Math.PI / 1024;
    for (const [j, v] of [0.15, 0.3].entries()) {
      const u = ew(v); u.set_uniform_em_b(1, 1e-6); const ts = [0], es = [u.charged_w_energy()];
      await ctx.run(500, 8, d => { ts.push(d); es.push(u.charged_w_energy()); ctx.progress(0.5 + 0.2 * (j + d / 500), `Ambjørn–Olesen, v = ${v}`); });
      const mw2 = k * 0.36 * v * v / 2;
      if (k * b > mw2) {
        const r = growthRate(ts, es), p = Math.sqrt(k * b - mw2);
        rows.push({ label: `W con v = ${v} (M_W² = ${fmt(mw2, 5)} < κB = ${fmt(k * b, 5)})`, pred: `√(κB − M_W²) = ${fmt(p, 5)} ± 3 % (ref. 0,04536)`, meas: `${fmt(r, 5)}; |Φ₁| (el condensado) ${e3(u.charged_higgs_max())}`, ok: Math.abs(r / p - 1) < 0.03 });
      } else {
        const base = es.slice(10, 30).reduce((a, x) => a + x, 0) / 20, mx = Math.max(...es.slice(30));
        rows.push({ label: `W con v = ${v} (M_W² = ${fmt(mw2, 5)} > κB)`, pred: 'estable: cambia menos de 2 veces en 500 pasos (ref. 1,05)', meas: `${fmt(mx / base, 3)} veces`, ok: mx < 2 * base });
      }
      series.push({ x: ts, y: es.map(e => Math.log10(Math.max(e, 1e-300))), label: `W, v = ${v}`, color: j ? '#8b95a7' : '#3fb950' });
    }
    for (const [j, compact] of [true, false].entries()) {
      const u = ew(0.15); u.set_uniform_em_b(1, 0); if (!compact) u.set_compact_magnetic_energy(false); u.step();
      const f = u.field_max_abs();
      rows.push({ label: `fondo sin semilla, U(1)_Y ${compact ? 'compacta' : 'no compacta'}`, pred: compact ? 'estático: fuerza < 10⁻¹² (ref. 10⁻¹⁵)' : 'la costura deja una fuerza grande (ref. 7,9)', meas: `fuerza tras un paso ${e3(f)}`, ok: compact ? f < 1e-12 : f > 1e-3 });
      ctx.progress(0.9 + 0.05 * (j + 1));
    }
    return {
      id: 92, rows, note: 'Un gluon cargado (o un W) en un campo magnético uniforme tiene niveles de Landau con un término de espín de factor g = 2: ω² = κ(k_z² + (2n + 1)B − 2B), así que el nivel más bajo (n = 0, espín a lo largo de B) tiene ω² < 0 y crece con √(κB) (Nielsen y Olesen, 1978). Para el W, la masa estabiliza: ω² = M_W² − κB, inestable solo si κB > M_W² (Ambjørn y Olesen, 1988); al crecer, el W arrastra la componente cargada del Higgs (el condensado). En el toro el flujo está cuantizado (B·L² = 4πm) y un campo uniforme con flujo neto no cabe en una U(1)_Y no compacta: hace falta la energía compacta (1 − cos(c·B_Y))/c² con c = g′/2. Es producción clásica con ocupaciones grandes.',
      plot: { xlabel: 'paso', ylabel: 'log₁₀ energía de las componentes cargadas', series }
    };
  }
});

addExperiment({
  id: 93, title: 'La anomalía y el bosón de Schwinger', desc: 'Laboratorio de pares, 1D, mar lleno (4096 modos), campo homogéneo. Anomalía: fermiones sin masa, E constante (q·E = 0,002 y 0,005), 120 pasos, con la caminata de Gupta y Short (θ = 0,3 y 0,5) y la convencional. Bosón de Schwinger: m = 0, θ = 0,3, reacción E ← E − q·j, E₀ = 10⁻³, 1500 pasos, q = 0,05, 0,1 y 0,2. Polarización del vacío: θ = 0,3, m = 0,05, 0,1 y 0,2 con q = 0,1, E₀ = 10⁻⁴, 3000 pasos.',
  async run(ctx) {
    const u = plLab(), rows = [];
    const run = async (m, th, q, e0, back, steps) => {
      const v = Array.from(await runInWorker('homogeneous_sea_run', [m, th, q, e0, back, steps]));
      return { j: v.slice(0, steps), e: v.slice(steps) };
    };
    const ts = Array.from({ length: 100 }, (_, i) => 20 + i), plots = [];
    for (const th of [0.3, 0.5]) for (const qe of [0.002, 0.005]) {
      const r = await run(0, th, 1, qe, false, 120), s = linFit(ts, r.j.slice(20, 120)).b, p = Math.cos(th) * qe / Math.PI;
      rows.push({ label: `anomalía, θ = ${th}, q·E = ${qe}`, pred: `dj/dt = c·q·E/π = ${e3(p)} ± 1 % (c = cos θ)`, meas: `${e3(s)} (cociente ${fmt(s / p, 4)})`, ok: Math.abs(s / p - 1) < 0.01 });
      if (th === 0.3 && qe === 0.002) plots.push({ x: r.j.map((_, i) => i), y: r.j, label: 'j(t), Gupta y Short' });
      await nextFrame();
    }
    const r0 = await run(0, 0, 1, 0.002, false, 120), s0 = linFit(ts, r0.j.slice(20, 120)).b;
    rows.push({ label: 'anomalía con la caminata convencional', pred: 'dj/dt = 0: el pseudo-doblador de π aporta exactamente lo contrario', meas: e3(s0), ok: Math.abs(s0) < 1e-12 });
    plots.push({ x: r0.j.map((_, i) => i), y: r0.j, label: 'j(t), convencional', color: '#8b95a7' });
    ctx.progress(0.3); await nextFrame();
    for (const q of [0.05, 0.1, 0.2]) {
      const r = await run(0, 0.3, q, 1e-3, true, 1500), c = Math.cos(0.3), p = 2 * Math.asin(q * Math.sqrt(c / Math.PI) / 2);
      const w = peakFreq(r.e, 0.2 * p, 3 * p);
      rows.push({ label: `bosón de Schwinger, q = ${q}`, pred: `2·arcsen(q·√(c/π)/2) = ${fmt(p, 5)} ± 1 % (ref. cocientes 1,0004–1,0024)`, meas: `${fmt(w, 5)} (cociente ${fmt(w / p, 4)})`, ok: Math.abs(w / p - 1) < 0.01 });
      ctx.progress(0.3 + 0.1 * q / 0.05 * 0.5); await nextFrame();
    }
    const rb = await run(0.05, 0, 0.1, 1e-3, true, 1500), mv = Math.max(...rb.e) - Math.min(...rb.e);
    rows.push({ label: 'bosón con la caminata convencional (m = 0,05)', pred: 'E(t) no se mueve', meas: `variación de E: ${e3(mv)}`, ok: mv < 1e-12 });
    for (const m of [0.05, 0.1, 0.2]) {
      const r = await run(m, 0.3, 0.1, 1e-4, true, 3000), c = u.lazy_walk_c_eff(m, 0.3), mean = r.e.slice(500).reduce((a, x) => a + x, 0) / 2500 / 1e-4;
      const eps = 1 / mean - 1, p = 0.01 * c / (6 * Math.PI * m * m);
      rows.push({ label: `polarización del vacío, m = ${m}`, pred: `ε − 1 = q²·c_ef/(6π·m²) = ${fmt(p, 4)} (ref. 2–4 % con m ≤ 0,1 y 6–10 % con m = 0,2)`, meas: `${fmt(eps, 4)} (⟨E⟩/E₀ = ${fmt(mean, 4)})`, ok: Math.abs(eps / p - 1) < (m > 0.15 ? 0.12 : 0.05) });
      ctx.progress(0.6 + 0.13 * (m / 0.05)); await nextFrame();
    }
    return {
      id: 93, rows, note: 'Con fermiones sin masa y un E constante, el mar lleno desplazado por q·E·t crea carga quiral a ritmo q·E/π y la corriente crece como dj/dt = c·q·E/π: es la anomalía quiral de 1+1D, que exige el mar lleno. Con la caminata convencional, el pseudo-doblador de π aporta exactamente lo contrario y dj/dt = 0 (Nielsen–Ninomiya en el tiempo). Con la reacción, un campo homogéneo oscila a q·√(c/π): la masa e/√π del fotón de la QED sin masa de 1+1D (Schwinger, 1962), exacta en ese modelo; el bosón de Schwinger es una partícula compuesta que no está en la acción. Con masa, el vacío es un dieléctrico: los pares virtuales apantallan un E pequeño, E₀/ε con ε − 1 = q²c/(6πm²). Todo esto sale con la caminata sin dobladores de Gupta y Short y no con la convencional, y solo en 1+1D.',
      plot: { xlabel: 'paso', ylabel: 'j(t) con q·E = 0,002', series: plots }
    };
  }
});

addExperiment({
  id: 94, title: 'Higgs desde un condensado de W', desc: 'Escenario electrodébil en 64×2×2 (v = 1, m_H = 0,15 con λ = 0,0056 < M_W = 0,2121): un W¹ uniforme en los enlaces z con θ₀ = 0,15 y un modo radial del Higgs con k = 3·2π/64 (ω₀ ≈ M_W) sembrado a 10⁻⁷, 4000 pasos, frente a la integración lineal con la serie θ(t), φ(t) de la red. Controles: k = 5·2π/64 y m_H = 0,25 > M_W. Después, θ₀ = 0,6 (restauración de la simetría).',
  async run(ctx) {
    const rows = [];
    const ew = (lam) => { const u = ctx.universe('3d-64x2x2'); u.set_field_substeps(2); u.set_em(2, 0.2, 0.25); u.set_electroweak_couplings(0.6, 0.4); u.set_higgs(2, 1, lam); return u; };
    const series = (u) => { const s = u.w_condensate_series(), n = s[0]; return { lat: Array.from(s.slice(1, n + 2)), lin: Array.from(s.slice(n + 2, 2 * n + 3)), ch: Array.from(s.slice(2 * n + 3)) }; };
    let u = ew(0.15 * 0.15 / 4);
    let s;
    try {
      u.set_w_condensate(0.15, 3, 1e-7);
      await ctx.run(4000, 50, d => ctx.progress(0.45 * d / 4000, 'k = 3·2π/64'));
      const r = u.w_condensate_rates(200, 3800); s = series(u);
      rows.push({ label: 'modo resonante (k = 3·2π/64, ω₀ ≈ M_W)', pred: `la integración lineal con la serie de la red: ${fmt(r[1], 5)} ± 10 % (ref. 0,00105 frente a 0,00104 medido)`, meas: fmt(r[0], 5), ok: Math.abs(r[0] / r[1] - 1) < 0.1 });
      u.stop_w_condensate_record();
      u = null;
      u = ew(0.15 * 0.15 / 4); u.set_w_condensate(0.15, 5, 1e-7);
      await ctx.run(4000, 50, d => ctx.progress(0.45 + 0.2 * d / 4000, 'k = 5·2π/64'));
      const s5 = series(u), g5 = Math.max(...s5.lat) / s5.lat[0];
      rows.push({ label: 'control fuera de resonancia (k = 5·2π/64)', pred: 'no crece (crece menos de 2 veces)', meas: `${fmt(g5, 3)} veces`, ok: g5 < 2 });
      u.stop_w_condensate_record();
      u = null;
      u = ew(0.25 * 0.25 / 4); u.set_w_condensate(0.15, 3, 1e-7);
      await ctx.run(4000, 50, d => ctx.progress(0.65 + 0.2 * d / 4000, 'm_H = 0,25'));
      const sh = series(u), gh = Math.max(...sh.lat) / sh.lat[0];
      rows.push({ label: 'control con m_H = 0,25 > M_W', pred: 'sin resonancia: no crece', meas: `${fmt(gh, 3)} veces`, ok: gh < 2 });
      u.stop_w_condensate_record();
      u = null;
      u = ew(0.15 * 0.15 / 4); u.set_w_condensate(0.6, 3, 1e-7); let pmin = Infinity;
      await ctx.run(1500, 50, d => { pmin = Math.min(pmin, u.higgs_phi_at(0, 0, 0, 2)); ctx.progress(0.85 + 0.15 * d / 1500, 'θ₀ = 0,6'); });
      rows.push({ label: 'θ₀ = 0,6 (κθ₀²/4 = 0,0225 frente a 2λ = 0,011)', pred: 'la energía del condensado restaura la simetría: φ cruza 0', meas: `φ mínimo ${fmt(pmin, 3)}`, ok: pmin < 0 });
    } finally {
      if (u && S.u === u && typeof u.stop_w_condensate_record === 'function') {
        try { u.stop_w_condensate_record(); } catch (_) { /* ignore */ }
      }
    }
    const xs = s.lat.map((_, i) => i).filter(i => i % 10 === 0);
    return {
      id: 94, rows, note: 'Un W¹ uniforme que oscila a M_W modula el término de masa del modo radial del Higgs a 2M_W (por el gradiente covariante a lo largo de z), así que hay resonancia paramétrica en ω_k = M_W: la versión clásica y estimulada de WW → HH, que solo existe si M_W > m_H. Con esto, el modelo produce clásicamente todos los bosones: W y Z desde el Higgs, el fotón por redispersión, gluones y W desde campos magnéticos, y Higgs desde un condensado de W. Es producción clásica con ocupaciones grandes; si κθ₀²/4 se acerca a 2λ, el condensado restaura la simetría.',
      plot: { xlabel: 'paso', ylabel: 'log₁₀ amplitud del modo radial', series: [{ x: xs, y: xs.map(i => Math.log10(Math.max(s.lat[i], 1e-300))), label: 'red' }, { x: xs, y: xs.map(i => Math.log10(Math.max(s.lin[i], 1e-300))), label: 'integración lineal', color: '#8b95a7', dash: true }] }
    };
  }
});
}
