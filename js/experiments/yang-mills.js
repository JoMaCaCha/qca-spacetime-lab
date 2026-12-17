// Non-Abelian SU(2)/SU(3) Yang–Mills, quarks, and Wong ensemble (Exps 32–36, 48, 70).

import {
  $,
  withAux,
  withAuxAsync,
  linFit,
  quadFit,
  minImage,
  fmt,
  e3,
  pct,
  ewaldGreen3,
  gaussRng,
  circularCentroid,
} from '../utils.js';

export function registerYangMills(api, helpers) {
  const {
    addExperiment,
    sliderSet,
    scenarioUniverse,
    f64view,
    applyGroupUI,
    yieldFrame: nextFrame,
  } = api;
  const { tracker, auxUniverse, MS2, emOn } = helpers;

// ---------------------------------------------------------------- fase 5: Yang–Mills y quarks (§2.11, §2.14)
/** Universo principal del laboratorio con el grupo gauge SU(n) (escenario materia, sin tope). */
function colourUniverse(ctx, grid, n) {
  const u = ctx.universe(grid); u.set_gauge_group(n); $('gauge-group').value = String(n); applyGroupUI();
  $('color-mode').value = '4'; u.set_render_mode(4); return u;
}
function auxColour(w, h, d, n) { const a = auxUniverse(w, h, d); try { if (n > 1) a.set_gauge_group(n); return a; } catch (err) { a.free(); throw err; } }
/** Escenario Dirac con quarks de n colores y masa m. */
function quarkUniverse(grid, n, m) {
  const u = scenarioUniverse(grid, 2); u.set_mass(m); sliderSet('s-m', m);
  u.set_dirac_colour(n); $('dirac-colour').value = String(n); applyGroupUI(); return u;
}
const gaugeE = (u) => f64view(u.gauge_e_ptr(), u.gauge_e_len());
/** out[i] += Σ_a Σ_c (Ẽ^c_a)² de cada celda (U(1): Σ_a E_a²). */
function addCellE2(u, out) {
  const e = gaugeE(u), n = u.width() * u.height() * u.depth(), dim = u.dim(), g = u.gauge_group(), ng = g > 1 ? g * g - 1 : 1;
  for (let i = 0; i < n; i++) { let s = 0; for (let a = 0; a < dim; a++) for (let c = 0; c < ng; c++) { const v = e[(a * n + i) * ng + c]; s += v * v; } out[i] += s; }
}
/** Pesos de color w_c = ⟨v|T^c|v⟩ de los colores de la base. */
const COLOUR_W = {
  2: [[0, 0, 0.5], [0, 0, -0.5]],
  3: [[0, 0, 0.5, 0, 0, 0, 0, 0.5 / Math.sqrt(3)], [0, 0, -0.5, 0, 0, 0, 0, 0.5 / Math.sqrt(3)], [0, 0, 0, 0, 0, 0, 0, -1 / Math.sqrt(3)]],
};
/**
 * Conjunto clásico de Wong (§3.8), sin parámetros ajustados. Muestrea la función de Wigner del
 * paquete (|ψ| ∝ exp(−r²/2σ²): σ_x = σ/√2 y σ_k = 1/(σ√2) por eje), mueve cada partícula con la
 * velocidad de grupo de la banda +1 de la caminata (cos ω = cos m cos kx cos ky + sin m sin kx sin ky),
 * transporta su vector de Bloch de color con los enlaces (giro a·Δx alrededor de T¹ y b·Δy alrededor
 * de T²) y le aplica la fuerza de Lorentz de color dk = g·(v_y, −v_x), g = sign·Σ_c F^c·n_c/2, con
 * F^c el campo de color. Devuelve el centroide en y (como center_of_mass) en cada paso.
 */
async function wongEnsemble(o, yieldCb, onStep) {
  const N = o.N || 20000, rnd = gaussRng(o.seed || 12345);
  const cm = Math.cos(o.m), sm = Math.sin(o.m), sx = o.sigma / Math.SQRT2, sk = 1 / (o.sigma * Math.SQRT2);
  const X = new Float64Array(N), Y = new Float64Array(N), KX = new Float64Array(N), KY = new Float64Array(N);
  const N1 = new Float64Array(N), N2 = new Float64Array(N), N3 = new Float64Array(N).fill(o.colour);
  for (let p = 0; p < N; p++) { X[p] = o.x0 + sx * rnd(); Y[p] = o.y0 + sx * rnd(); KX[p] = o.k0 + sk * rnd(); KY[p] = sk * rnd(); }
  const out = [circularCentroid(Y, o.H)];
  const hSign = o.sign * 0.5;
  const f0 = o.flux[0], f1 = o.flux[1], f2 = o.flux[2];
  for (let t = 1; t <= o.steps; t++) {
    for (let p = 0; p < N; p++) {
      const cx = Math.cos(KX[p]), snx = Math.sin(KX[p]), cy = Math.cos(KY[p]), sny = Math.sin(KY[p]);
      const cw = cm * cx * cy + sm * snx * sny, sw = Math.sqrt(Math.max(1e-12, 1 - cw * cw));
      const vx = (cm * snx * cy - sm * cx * sny) / sw, vy = (cm * cx * sny - sm * snx * cy) / sw;
      // transporte paralelo del color: giro a·vx alrededor del eje 1 y b·vy alrededor del eje 2
      let n1 = N1[p], n2 = N2[p], n3 = N3[p];
      if (o.a) { const c = Math.cos(o.a * vx), s = Math.sin(o.a * vx); const a2 = c * n2 - s * n3, a3 = s * n2 + c * n3; n2 = a2; n3 = a3; }
      if (o.b) { const c = Math.cos(o.b * vy), s = Math.sin(o.b * vy); const b3 = c * n3 - s * n1, b1 = s * n3 + c * n1; n3 = b3; n1 = b1; }
      N1[p] = n1; N2[p] = n2; N3[p] = n3;
      const g = hSign * (f0 * n1 + f1 * n2 + f2 * n3);
      KX[p] += g * vy; KY[p] -= g * vx;
      X[p] += vx; Y[p] += vy;
    }
    out.push(circularCentroid(Y, o.H));
    if (yieldCb && (t % 4 === 0 || t === o.steps)) {
      if (onStep) onStep(t / o.steps);
      await yieldCb();
    }
  }
  return out;
}

addExperiment({
  id: 32, title: 'Los gluones tienen color', desc: 'Dos pulsos de gluones (σ = 6, en x = 40 y x = 88) que se cruzan en 128×4 (κ = 0,25, 160 pasos), con a = 0,001, 0,002 y 0,004. Se mide la desviación de la superposición, ‖Ẽ_AB − Ẽ_A − Ẽ_B‖/‖Ẽ_A + Ẽ_B‖, en su máximo: con colores que conmutan (T³ y T³; T³ y T⁸), con colores que no conmutan (T¹ y T²; T¹ y T⁴), y con U(1) como control.',
  async run(ctx) {
    const amps = [0.001, 0.002, 0.004];
    const cases = [
      { n: 1, ca: 0, cb: 0, label: 'U(1) (control)' },
      { n: 2, ca: 2, cb: 2, label: 'SU(2), T³ y T³ (conmutan)' },
      { n: 3, ca: 2, cb: 7, label: 'SU(3), T³ y T⁸ (conmutan)' },
      { n: 2, ca: 0, cb: 1, label: 'SU(2), T¹ y T² (no conmutan)' },
      { n: 3, ca: 0, cb: 3, label: 'SU(3), T¹ y T⁴ (no conmutan)' },
    ];
    const snapshots = (c, a, pa, pb, progBase) => withAuxAsync(auxColour(128, 4, 1, c.n), async (u) => {
      u.set_em(2, 1, 0.25);
      if (pa) u.inject_gluon_pulse(40, c.ca, a, 6); if (pb) u.inject_gluon_pulse(88, c.cb, a, 6);
      const out = [];
      for (let t = 0; t <= 160; t++) {
        if (t % 4 === 0) out.push(gaugeE(u).slice());
        u.step();
        if (t > 0 && t % 32 === 0) {
          ctx.progress(progBase, c.label);
          await nextFrame();
        }
      }
      return out;
    });
    const deviation = async (c, a, progBase, progSpan) => {
      const ea = await snapshots(c, a, true, false, progBase);
      const eb = await snapshots(c, a, false, true, progBase + progSpan / 3);
      const eab = await snapshots(c, a, true, true, progBase + (2 * progSpan) / 3);
      let worst = 0;
      for (let k = 0; k < ea.length; k++) { let num = 0, den = 0; for (let l = 0; l < ea[k].length; l++) { num += (eab[k][l] - ea[k][l] - eb[k][l]) ** 2; den += (ea[k][l] + eb[k][l]) ** 2; } if (den > 0) worst = Math.max(worst, Math.sqrt(num / den)); }
      return worst;
    };
    const totalRuns = cases.length * amps.length;
    let done = 0;
    for (const c of cases) {
      c.dev = [];
      for (const a of amps) {
        c.dev.push(await deviation(c, a, done / totalRuns, 1 / totalRuns));
        done++;
        ctx.progress(done / totalRuns, c.label);
        await nextFrame();
      }
    }
    const slope = (v) => linFit(amps.map(Math.log), v.map(v => Math.log(Math.max(v, 1e-300)))).b;
    const rows = [];
    rows.push({ label: cases[0].label, pred: '≈ 0: Maxwell es lineal (ref. 7·10⁻¹⁵)', meas: cases[0].dev.map(e3).join(', '), ok: Math.max(...cases[0].dev) < 1e-12 });
    for (const c of cases.slice(1, 3)) { const s = slope(c.dev); rows.push({ label: c.label, pred: '∝ a² (pendiente 2 ± 0,2) y < 10⁻⁶; solo por la compacidad (ref. 6–7·10⁻⁹ con a = 0,001)', meas: `${c.dev.map(e3).join(', ')}; pendiente ${fmt(s, 2)}`, ok: Math.abs(s - 2) < 0.2 && Math.max(...c.dev) < 1e-6 }); }
    for (const c of cases.slice(3)) { const s = slope(c.dev); rows.push({ label: c.label, pred: `∝ a (pendiente 1 ± 0,15) y > 10⁻³ con a = 0,004 (ref. ${c.n === 2 ? '1,8' : '0,9'}·10⁻³ con a = 0,001)`, meas: `${c.dev.map(e3).join(', ')}; pendiente ${fmt(s, 2)}`, ok: Math.abs(s - 1) < 0.15 && c.dev[2] > 1e-3 }); }
    const r = cases[4].dev[2] / cases[3].dev[2];
    rows.push({ label: 'razón SU(3)/SU(2), no conmutan', pred: 'f₁₄₇/f₁₂₃ = ½ ± 0,05 (ref. 0,500)', meas: fmt(r, 3), ok: Math.abs(r - 0.5) < 0.05 });
    const lx = amps.map(Math.log10), colors = ['#6cb6ff', '#3fb950', '#f0883e', '#d2a8ff'];
    return {
      id: 32, rows, note: 'En U(1) dos fotones se cruzan sin verse. Los gluones llevan carga de color: si sus colores no conmutan, el término [A, A] de F los acopla ya a primer orden en a, cinco órdenes de magnitud por encima del efecto de la compacidad (∝ a²) que queda cuando conmutan. La razón entre SU(3) y SU(2) es la de las constantes de estructura.',
      plot: { xlabel: 'log₁₀ a', ylabel: 'log₁₀ desviación', series: cases.slice(1).map((c, i) => ({ x: lx, y: c.dev.map(v => Math.log10(Math.max(v, 1e-300))), label: c.label, color: colors[i] })) }
    };
  }
});

addExperiment({
  id: 33, title: 'Factores de color', desc: 'Un quark estático rojo (600, σ = 2) en x = 49 y un solitón de prueba de norma 300 (relajado 300 pasos) a 30 celdas, rojo, verde o azul en SU(3) y ↑ o ↓ en SU(2), en 128² con q = 0,0035 durante 600 pasos. Se resta el control con q = 0 y se compara con w_prueba·Ẽ de la carga sola, dividido por m* = 2·tan m.',
  async run(ctx) {
    const q = 0.0035, runs = [[3, 0], [3, 1], [3, 2], [2, 0], [2, 1]], total = runs.length + 2; let k = 0;
    const accel = async (n, col, qq) => {
      const u = colourUniverse(ctx, '2d-128', n); u.inject_colour_wavepacket(79, 64, 0, 6, 300, 0, 0, 0, col);
      await ctx.run(300, 20, d => ctx.progress((k + 0.33 * d / 300) / total, `SU(${n}), color ${col}${qq ? '' : ' (control)'}`));
      emOn(u, 2, qq, 0.25, 2); u.add_static_colour_charge_sigma(49, 64, 0, 600, 0, 2);
      const t = tracker(u, 79, 64, 0, 12); t.update();
      let pred = 0;
      if (qq) {
        pred = withAux(auxColour(128, 128, 1, n), (s) => {
          s.set_field_substeps(2); s.set_em(2, qq, 0.25); s.add_static_colour_charge_sigma(49, 64, 0, 600, 0, 2);
          const x = Math.round(t.pos[0]), w = COLOUR_W[n][col];
          let accP = 0;
          for (let c = 0; c < w.length; c++) if (w[c]) accP += w[c] * 0.5 * (s.colour_link_e(x - 1, 64, 0, 0, c) + s.colour_link_e(x, 64, 0, 0, c));
          return accP / MS2;
        });
      }
      const ts = [0], xs = [t.un[0]];
      await ctx.run(600, 20, s => { t.update(); if (s % 4 === 0) { ts.push(s); xs.push(t.un[0]); } ctx.progress((k + 0.33 + 0.67 * s / 600) / total); });
      k++; return { a: 2 * quadFit(ts, xs).c, pred };
    };
    const ctrl = { 3: (await accel(3, 0, 0)).a, 2: (await accel(2, 0, 0)).a };
    const res = [];
    for (const [n, col] of runs) { const r = await accel(n, col, q); res.push({ n, col, a: r.a - ctrl[n], pred: r.pred }); }
    const [rr, gg, bb, up, dn] = res;
    const ratioRow = (lab, r, refTxt) => ({ label: lab, pred: refTxt, meas: `${e3(r.a)} (${fmt(r.a / r.pred, 3)} de ${e3(r.pred)})`, ok: r.a / r.pred > 0.85 && r.a / r.pred < 1.05 });
    const rows = [
      ratioRow('SU(3): prueba roja', rr, 'repulsión, 0,85–1,05 de la predicción (ref. 93 %)'),
      ratioRow('SU(3): prueba verde', gg, 'atracción, 0,85–1,05 de la predicción (ref. 96 %)'),
      { label: 'SU(3): azul/verde', pred: '1 ± 2 % (idénticos)', meas: fmt(bb.a / gg.a, 4), ok: Math.abs(bb.a / gg.a - 1) < 0.02 },
      { label: 'SU(3): verde/rojo', pred: 'w_r·w_v/(w_r·w_r) = −½ ± 0,08 (ref. −0,516)', meas: fmt(gg.a / rr.a, 3), ok: rr.a > 0 && gg.a < 0 && Math.abs(gg.a / rr.a + 0.5) < 0.08 },
      { label: 'SU(2): ↓/↑', pred: '−1 ± 0,1 (ref. −1,033)', meas: `${fmt(dn.a / up.a, 3)} (↑: ${e3(up.a)})`, ok: up.a > 0 && Math.abs(dn.a / up.a + 1) < 0.1 },
    ];
    return { id: 33, rows, note: 'Es la ley de Coulomb de color: la fuerza es proporcional al producto escalar de las cargas de color, w₁·w₂. Dos rojos se repelen; rojo y verde (o azul) se atraen con la mitad de fuerza. Estas cargas están en la subálgebra de Cartan (T³, T⁸), así que el color del solitón no cambia durante la medida.' };
  }
});

addExperiment({
  id: 34, title: 'Caos de Yang–Mills', desc: 'Un baño de gluones termalizado 300 pasos y una copia perturbada (10⁻⁹, respetando Gauss). λ es la pendiente de ln D(t), con D la distancia entre plaquetas, en la ventana 10⁻¹⁰ < D < 10⁻⁴. 2D: 32² SU(2) y SU(3) a varias energías por enlace ε, frente a λ ∝ √ε. 3D: 24³ SU(2), frente a λ ∝ ε. U(1) como control. Tarda unos minutos.',
  async run(ctx) {
    const plan = [[2, 0.2, 2], [2, 0.35, 2], [2, 0.6, 2], [3, 0.15, 2], [3, 0.45, 2], [2, 0.42, 3], [2, 0.95, 3]];
    let k = 0; const total = plan.length + 1;
    const lyap = async (n, amp, dim, seed = 7) => {
      const grid = dim === 2 ? '2d-32' : '3d-24', L = dim === 2 ? [32, 32, 1] : [24, 24, 24];
      const u = n > 1 ? colourUniverse(ctx, grid, n) : ctx.universe(grid); emOn(u, 2, 1, 0.25, n > 1 ? 2 : 1);
      u.seed_gluon_bath(amp, seed);
      await ctx.run(300, 20, d => ctx.progress((k + 0.3 * d / 300) / total, `SU(${n}) ${dim}D, a = ${amp}: termalizando`));
      const eps = u.em_energy() / (dim * L[0] * L[1] * L[2]);
      const steps = dim === 2 ? 600 : 800, ts = [], ls = []; let d0 = null, d1 = 0;
      await withAuxAsync(auxColour(L[0], L[1], L[2], n), async (v) => {
        v.set_field_substeps(n > 1 ? 2 : 1); v.set_em(2, 1, 0.25); v.copy_gauge_from(u); v.perturb_gauge_field(1e-9);
        await ctx.run(steps, 10, s => { v.step(); const D = u.plaquette_distance(v); if (s === 1) d0 = D; d1 = D; if (D > 1e-10 && D < 1e-4) { ts.push(s); ls.push(Math.log(D)); } ctx.progress((k + 0.3 + 0.7 * s / steps) / total); });
      });
      k++;
      return { eps, lam: ts.length > 5 ? linFit(ts, ls).b : 0, d0, d1 };
    };
    const R = []; for (const [n, amp, dim] of plan) R.push({ n, dim, ...(await lyap(n, amp, dim)) });
    const ctrl = await lyap(1, 0.6, 2);
    const expo = (sel) => linFit(sel.map(r => Math.log(r.eps)), sel.map(r => Math.log(r.lam))).b;
    const s2 = R.filter(r => r.n === 2 && r.dim === 2), s3 = R.filter(r => r.n === 3), d3 = R.filter(r => r.dim === 3);
    const rows = R.map(r => ({ label: `SU(${r.n}) ${r.dim}D, ε = ${fmt(r.eps, 4)} por enlace`, pred: 'λ > 0', meas: `λ = ${fmt(r.lam, 4)} por paso`, ok: r.lam > 0 }));
    const e2 = expo(s2), e3x = expo(s3), e3d = expo(d3);
    rows.push({ label: 'SU(2) 2D: exponente de λ ∝ ε^p', pred: 'p = ½ ± 0,12: λ ∝ √(g²T) en 2+1D (ref. 0,53; dos copias 0,54)', meas: fmt(e2, 3), ok: Math.abs(e2 - 0.5) < 0.12 });
    rows.push({ label: 'SU(3) 2D: exponente', pred: 'p = ½ ± 0,12 (ref. 0,51; dos copias 0,47)', meas: fmt(e3x, 3), ok: Math.abs(e3x - 0.5) < 0.12 });
    rows.push({ label: 'SU(2) 3D 24³: exponente', pred: 'p ≈ 1, ley lineal de Müller y Trayanov: 0,8–1,4 (ref. 0,95 entre ε = 0,012 y 0,088; 1,17 entre 0,088 y 0,55). En mallas menores sale 0,73–0,81', meas: fmt(e3d, 3), ok: e3d > 0.8 && e3d < 1.4 });
    rows.push({ label: 'U(1) 2D (control), a = 0,6', pred: 'D no crece (< 10× en 600 pasos)', meas: `${e3(ctrl.d0)} → ${e3(ctrl.d1)}`, ok: ctrl.d1 < 10 * ctrl.d0 });
    return {
      id: 34, rows, note: 'Yang–Mills clásico es caótico; Maxwell no. En 2+1D, g²T tiene dimensiones de masa², así que el análisis dimensional exige λ ∝ √ε. En 3+1D, λ ∝ g²T, lineal en la energía, en un intervalo intermedio (Nielsen, Rugh y Rugh, 1996): con energías mayores satura, porque el grupo es compacto.',
      plot: { xlabel: 'ln ε', ylabel: 'ln λ', series: [{ x: s2.map(r => Math.log(r.eps)), y: s2.map(r => Math.log(r.lam)), label: 'SU(2) 2D', points: true }, { x: s3.map(r => Math.log(r.eps)), y: s3.map(r => Math.log(r.lam)), label: 'SU(3) 2D', points: true, color: '#3fb950' }, { x: d3.map(r => Math.log(r.eps)), y: d3.map(r => Math.log(r.lam)), label: 'SU(2) 3D', points: true, color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 35, title: 'No hay cuerda', desc: 'Un par de quarks estáticos ±10 en T³ (SU(2), σ = 1) a d = 8, 16, 32 y 64 en 256², y a d = 8, 16 y 24 en 48³. Se miden la energía del campo frente a d y la anchura del perfil de |Ẽ|² en el plano medio.',
  async run(ctx) {
    const Q2 = 100, rows = [];
    const pair = (u, x1, x2, y, z) => { u.add_static_colour_charge_sigma(x1, y, z, 20, 0, 1); u.add_static_colour_charge_sigma(x2, y, z, 20, 1, 1); };
    const fwhm = (prof, c) => { let y = c; while (y < prof.length - 1 && prof[y] > 0.5 * prof[c]) y++; return 2 * (y - c); };
    // 2D
    const d2 = [8, 16, 32, 64], E2 = [], W2 = []; let still = 0;
    for (let j = 0; j < d2.length; j++) {
      const d = d2[j], u = colourUniverse(ctx, '2d-256', 2); emOn(u, 2, 1, 0.25, 2); pair(u, 128 - d / 2, 128 + d / 2, 128, 0);
      E2.push(u.em_energy());
      const prof = []; for (let y = 0; y < 256; y++) { let s = 0; for (let a = 0; a < 2; a++) for (let c = 0; c < 3; c++) s += u.colour_link_e(128, y, 0, a, c) ** 2; prof.push(s); }
      W2.push(fwhm(prof, 128));
      if (j === 1) { const e0 = gaugeE(u).slice(); await ctx.run(100, 10); const e1 = gaugeE(u); for (let l = 0; l < e0.length; l++) still = Math.max(still, Math.abs(e1[l] - e0[l])); }
      ctx.progress((j + 1) / 7, `2D, d = ${d}`); await nextFrame();
    }
    const A = 256 * 256;
    for (let j = 1; j < d2.length; j++) {
      const de = E2[j] - E2[j - 1], pr = Q2 * Math.log(2) / (2 * Math.PI) - Q2 * (d2[j] ** 2 - d2[j - 1] ** 2) / (4 * A);
      rows.push({ label: `2D: U(${d2[j]}) − U(${d2[j - 1]})`, pred: `Q²·ln 2/(2π) − Q²·Δ(d²)/(4·Área) = ${fmt(pr, 2)} ± 5 % (ref. 10,7, 10,7 y 9,8)`, meas: fmt(de, 2), ok: Math.abs(de / pr - 1) < 0.05 });
    }
    rows.push({ label: '2D: anchura a media altura en el plano medio', pred: '∝ d: 0,5–0,8·d (ref. 0,61–0,69·d)', meas: W2.map((w, j) => `${w} (${fmt(w / d2[j], 2)}·d)`).join(', '), ok: W2.every((w, j) => w >= 0.5 * d2[j] && w <= 0.8 * d2[j]) });
    rows.push({ label: '2D: el campo bajo la dinámica no abeliana completa (100 pasos)', pred: 'no cambia (< 10⁻¹⁰; ref. 2·10⁻¹⁵)', meas: e3(still), ok: still < 1e-10 });
    // 3D
    const d3 = [8, 16, 24], E3 = [], W3 = [];
    for (let j = 0; j < d3.length; j++) {
      const d = d3[j], u = colourUniverse(ctx, '3d-48', 2); emOn(u, 2, 1, 0.25, 2); pair(u, 24 - d / 2, 24 + d / 2, 24, 24);
      E3.push(u.em_energy());
      const prof = []; for (let y = 0; y < 48; y++) { let s = 0; for (let a = 0; a < 3; a++) for (let c = 0; c < 3; c++) s += u.colour_link_e(24, y, 24, a, c) ** 2; prof.push(s); }
      W3.push(fwhm(prof, 24));
      ctx.progress((5 + j) / 7, `3D, d = ${d}`); await nextFrame();
    }
    for (let j = 1; j < d3.length; j++) {
      const de = E3[j] - E3[j - 1], pr = Q2 * (ewaldGreen3(d3[j - 1], 48) - ewaldGreen3(d3[j], 48)), inf = Q2 / (4 * Math.PI) * (1 / d3[j - 1] - 1 / d3[j]);
      rows.push({ label: `3D: U(${d3[j]}) − U(${d3[j - 1]})`, pred: `Coulomb en el toro (Ewald) ${fmt(pr, 3)} ± 5 %; en el espacio infinito, Q²/(4π)·(1/d₁ − 1/d₂) = ${fmt(inf, 3)} (ref. en 96³: 0,496 y 0,159)`, meas: fmt(de, 3), ok: Math.abs(de / pr - 1) < 0.05 });
    }
    rows.push({ label: '3D: U(d)', pred: 'satura (cada incremento < ½ del anterior; ref. en 96³: 3,61, 4,10, 4,26 y 4,34)', meas: E3.map(e => fmt(e, 3)).join(', '), ok: (E3[2] - E3[1]) < 0.5 * (E3[1] - E3[0]) });
    rows.push({ label: '3D: anchura en el plano medio (d = 8 y 16)', pred: '∝ d: 0,3–0,6·d (ref. 0,38–0,47·d)', meas: W3.map((w, j) => `${w} (${fmt(w / d3[j], 2)}·d)`).join(', '), ok: W3.slice(0, 2).every((w, j) => w >= 0.3 * d3[j] && w <= 0.6 * d3[j]) });
    return {
      id: 35, rows, note: 'El campo de un par estático en Yang–Mills clásico es el de Coulomb: energía ∝ ln d en 2D, que satura en 3D, y una anchura que crece con d. En QCD el flujo de color se concentraría en un tubo de anchura fija y la energía crecería ∝ d (confinamiento). Eso es un efecto cuántico y aquí no aparece. Las cargas están en T³ (la subálgebra de Cartan), así que la solución es abeliana y estática. Las predicciones son las del toro: en 2D basta la corrección del fondo neutralizador, −Q²d²/(4·Área); en 3D, con d hasta la mitad de la caja, hace falta la suma de Ewald completa.',
      plot: { xlabel: 'ln d', ylabel: 'energía del campo (2D)', series: [{ x: d2.map(Math.log), y: E2, points: true, label: 'medida' }, { x: d2.map(Math.log), y: d2.map(d => E2[0] + Q2 / (2 * Math.PI) * Math.log(d / 8) - Q2 * (d * d - 64) / (4 * A)), label: 'Coulomb 2D en el toro', color: '#8b95a7', dash: true }] }
    };
  }
});

addExperiment({
  id: 36, title: 'Apantallamiento de color', desc: 'Cargas ±10 en T³ a 48 celdas (96², s = 2) en un baño de gluones (amplitud 0,37; ⟨|Ẽ|²⟩ ≈ 0,07 por enlace) durante 1000 pasos, promediando |Ẽ|² desde el paso 200. Se repite con la misma semilla sin las cargas y se compara el exceso con el Coulomb desnudo. SU(2) frente a U(1) con el mismo baño.',
  async run(ctx) {
    const N = 96 * 96; let k = 0;
    const charges = (u, n) => { if (n > 1) { u.add_static_colour_charge_sigma(24, 48, 0, 20, 0, 1); u.add_static_colour_charge_sigma(72, 48, 0, 20, 1, 1); } else { u.add_static_charge(24, 48, 0, 10, 1); u.add_static_charge(72, 48, 0, -10, 1); } };
    const avg = async (n, withQ) => {
      const u = n > 1 ? colourUniverse(ctx, '2d-96', n) : ctx.universe('2d-96'); emOn(u, 2, 1, 0.25, n > 1 ? 2 : 1);
      if (withQ) charges(u, n);
      u.seed_gluon_bath(0.37, 55);
      const acc = new Float64Array(N); let cnt = 0;
      await ctx.run(1000, 20, s => { if (s > 200) { addCellE2(u, acc); cnt++; } ctx.progress((k + s / 1000) / 4, `${n > 1 ? 'SU(2)' : 'U(1)'} ${withQ ? 'con' : 'sin'} cargas`); });
      k++; for (let i = 0; i < N; i++) acc[i] /= cnt; return acc;
    };
    const bare = (n) => withAux(auxColour(96, 96, 1, n), (u) => { if (n > 1) u.set_field_substeps(2); u.set_em(2, 1, 0.25); charges(u, n); const b = new Float64Array(N); addCellE2(u, b); return b; });
    const shell = (f, r0, r1) => { let s = 0, c = 0; for (let i = 0; i < N; i++) { const r = Math.hypot(minImage(i % 96 - 24, 96), Math.floor(i / 96) - 48); if (r >= r0 && r < r1) { s += f[i]; c++; } } return s / c; };
    const res = {};
    for (const n of [2, 1]) {
      const w = await avg(n, true), wo = await avg(n, false), b = bare(n);
      const ex = w.map((v, i) => v - wo[i]);
      const far = shell(ex, 18, 24), rs = [], prof = [];
      for (let r = 1; r < 24; r += 2) { rs.push(r + 1); prof.push((shell(ex, r, r + 2) - (n > 1 ? far : 0)) / shell(b, r, r + 2)); }
      res[n] = { near: (shell(ex, 2, 6) - far) / shell(b, 2, 6), shells: [[2, 6], [6, 12], [12, 18]].map(([a, c]) => shell(ex, a, c) / shell(b, a, c)), rs, prof, eps: wo.reduce((a, v) => a + v, 0) / N / 2 };
    }
    return {
      id: 36, rows: [
        { label: 'SU(2): exceso cerca de la carga (r < 6, menos el nivel lejano) / Coulomb', pred: '≪ 1: apantallado, < 5 % (ref. 0,6–1,6 %)', meas: pct(res[2].near), ok: res[2].near < 0.05 },
        { label: 'U(1): exceso / Coulomb en r ∈ [2,6), [6,12) y [12,18)', pred: '1 ± 1 %: los fotones no tienen carga (ref. 1,000)', meas: res[1].shells.map(v => fmt(v, 4)).join(', '), ok: res[1].shells.every(v => Math.abs(v - 1) < 0.01) },
        { label: '⟨|Ẽ|²⟩ del baño por enlace', pred: '≈ 0,07', meas: fmt(res[2].eps, 4), ok: null },
      ], note: 'Los gluones del baño tienen carga de color y apantallan la carga externa (apantallamiento de Debye): la energía de su campo se reparte como calor uniforme. Los fotones no tienen carga y no apantallan nada. La longitud de apantallamiento es menor que la resolución de la medida (~3 celdas), así que no se ha comprobado su dependencia con la temperatura (m_D² ∝ g²T), que en una teoría clásica depende además de la red.',
      plot: { xlabel: 'r (celdas)', ylabel: 'exceso / Coulomb', series: [{ x: res[2].rs, y: res[2].prof, label: 'SU(2)' }, { x: res[1].rs, y: res[1].prof, label: 'U(1)', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 48, title: 'Aharonov–Bohm no abeliano', desc: 'Un haz de quarks SU(2) (m = 0,1, k = 0,3, σ = 25) contra un bloque absorbente de 8×8 que tapa un tubo de color con holonomía h = 1, iσ₃ o −1, con quarks ↑, ↓ y (↑+↓)/√2 (256², 400 pasos). Se acumula la intensidad en una pantalla en x = 200 y se compara la razón centro/lados.',
  async run(ctx) {
    const ky = Math.atan(Math.tan(0.1) * Math.tan(0.3)), s = Math.SQRT1_2;
    const cols = [[1, 0, 0, 0, '↑'], [0, 0, 1, 0, '↓'], [s, 0, s, 0, '(↑+↓)/√2']];
    const hs = [[0, 'h = 1'], [Math.PI, 'h = iσ₃'], [2 * Math.PI, 'h = −1']];
    const R = [], P = [], inc = []; let k = 0;
    for (const [th, hl] of hs) {
      const row = [];
      for (const c of cols) {
        const u = quarkUniverse('2d-256', 2, 0.1);
        u.add_wall(120, 124, 0, 8, 8, 1); u.add_wall(120, 252, 0, 8, 8, 1); emOn(u, 1, 1, 1, 2);
        if (th) u.set_colour_flux_tube(123, 127, th, 2);
        u.inject_dirac_colour_vector_packet(40, 128, 25, 0.3, ky, c[0], c[1], c[2], c[3], 0, 0);
        const acc = new Float64Array(256);
        await ctx.run(400, 10, d => { for (let y = 0; y < 256; y++) acc[y] += u.density_at(200, y, 0); ctx.progress((k + d / 400) / 9, `${hl}, ${c[4]}`); });
        const mean = (a, b) => { let t = 0; for (let y = a; y < b; y++) t += acc[y]; return t / (b - a); };
        row.push(mean(124, 132) / (0.5 * (mean(96, 104) + mean(152, 160))));
        if (c[4] === '↑') P.push(Array.from(acc));
        if (th === Math.PI && c[4] !== '(↑+↓)/√2') inc.push(acc);
        k++;
      }
      R.push(row);
    }
    const [r1, ri, rm] = R, fmt3 = (r) => r.map(v => fmt(v, 3)).join(' / ');
    const sumMean = (a, b) => { let t = 0; for (let y = a; y < b; y++) t += inc[0][y] + inc[1][y]; return t / (b - a); };
    const Sinc = sumMean(124, 132) / (0.5 * (sumMean(96, 104) + sumMean(152, 160)));
    const blind = (r) => Math.abs(r[1] / r[0] - 1) < 0.02 && Math.abs(r[2] / r[0] - 1) < 0.02;
    const ys = Array.from({ length: 256 }, (_, y) => y);
    return {
      id: 48, rows: [
        { label: 'h = 1: ↑ / ↓ / (↑+↓)/√2', pred: 'línea base de la geometría, igual para los tres (ref. 0,736, con otra alineación del haz)', meas: fmt3(r1), ok: blind(r1) },
        { label: 'h = −1 (centro de SU(2))', pred: '< 0,4 × la de h = 1 e igual ± 2 % para los tres colores (ref. 0,184)', meas: fmt3(rm), ok: rm.every((v, i) => v < 0.4 * r1[i]) && blind(rm) },
        { label: 'h = iσ₃', pred: '↑ y ↓ entre h = −1 y h = 1 (ref. 0,336 / 0,281 / 0,320)', meas: fmt3(ri), ok: [0, 1].every(i => ri[i] > rm[i] && ri[i] < r1[i]) },
        { label: 'h = iσ₃: (↑+↓)/√2 frente a la suma incoherente de ↑ y ↓', pred: 'igual ± 1 %: con h diagonal, ↑ y ↓ evolucionan por separado y la densidad no tiene términos cruzados', meas: `${fmt(ri[2], 4)} frente a ${fmt(Sinc, 4)}`, ok: Math.abs(ri[2] / Sinc - 1) < 0.01 },
      ], note: 'h = −1 es el centro de SU(2): actúa como la misma fase π sobre todos los colores, así que la interferencia destructiva es ciega al color. h = iσ₃ = diag(i, −i) da a cada color una fase distinta (±π/2), y la superposición (↑+↓)/√2 queda cerca de la suma incoherente (0,309 en la referencia). La asimetría entre ↑ y ↓ viene de que la caminata 2D no es simétrica ante y → −y (§2.8). El haz sale con k_y = atan(tan m·tan k_x), que anula la deriva transversal.',
      plot: { xlabel: 'y en la pantalla (quark ↑)', ylabel: 'intensidad acumulada', series: [{ x: ys, y: P[0], label: 'h = 1' }, { x: ys, y: P[1], label: 'h = iσ₃', color: '#3fb950' }, { x: ys, y: P[2], label: 'h = −1', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 70, title: 'Wong cuantitativo', desc: 'Un quark SU(2) ↑ y otro ↓ (m = 0,2, k = 0,3, σ = 12) con enlaces uniformes U_x = exp(−i·0,05·T¹) y U_y = exp(−i·b·T²), b = 0,02 y 0,04 (256×512, 300 pasos). Se compara (y↑ − y↓)/2 con un conjunto de 20 000 partículas clásicas de Wong sin parámetros ajustados. El signo de la fuerza se calibra antes con un campo T³ abeliano.',
  async run(ctx) {
    const H = 512, base = { m: 0.2, k0: 0.3, sigma: 12, x0: 64, y0: 256, H, N: 20000, seed: 70 };
    const sim = async (setup, col, steps, f0, f1, lab) => {
      const u = quarkUniverse('2d-256x512', 2, 0.2); emOn(u, 1, 1, 1, 2); setup(u);
      u.inject_dirac_colour_packet(64, 256, 12, 0.3, 0, col);
      const ys = [u.center_of_mass(1)];
      await ctx.run(steps, 6, d => { ys.push(u.center_of_mass(1)); ctx.progress(f0 + (f1 - f0) * d / steps, lab); });
      return ys;
    };
    const half = (up, dn) => up.map((v, t) => 0.5 * minImage(v - dn[t], H));
    // 1) calibración del signo: campo T³ uniforme en el gauge de Landau, U_x(y) = exp(−i·B·(y − 256)·T³),
    //    con B·H = 4π (exp(−i·4π·T³) = 1, así que la costura del toro no lleva flujo)
    const B = 4 * Math.PI / H; let fluxCal = 0;
    const landau = (u) => { for (let y = 0; y < H; y++) for (let x = 0; x < 256; x++) u.set_colour_link(x, y, 0, 0, 2, B * (y - 256)); fluxCal = [0, 0, u.colour_plaquette_flux(10, 256, 0, 2)]; };
    const tc = 25, cu = await sim(landau, 0, tc, 0, 0.06, 'calibración ↑'), cd = await sim(landau, 1, tc, 0.06, 0.12, 'calibración ↓');
    const calSim = half(cu, cd)[tc];
    const calUp = await wongEnsemble({ ...base, steps: tc, colour: 1, a: 0, b: 0, flux: fluxCal, sign: 1 }, nextFrame, () => ctx.progress(0.12, 'calibración: Wong'));
    const calDn = await wongEnsemble({ ...base, steps: tc, colour: -1, a: 0, b: 0, flux: fluxCal, sign: 1 }, nextFrame, () => ctx.progress(0.12, 'calibración: Wong'));
    const calModel = 0.5 * minImage(calUp[tc] - calDn[tc], H);
    const sign = Math.sign(calSim / calModel) || 1;
    // 2) los enlaces de Wong
    const rows = [{ label: 'calibración con T³ abeliano (25 pasos)', pred: 'el signo de la fuerza de Lorentz de color', meas: `(y↑ − y↓)/2 = ${fmt(calSim, 3)}; modelo con signo +: ${fmt(calModel, 3)} → signo ${sign > 0 ? '+' : '−'}`, ok: null }];
    const series = [], refMin = { 0.02: 'ref. −1,25 y −1,17 en sus mínimos; modelo −1,29 y −1,15', 0.04: 'ref. −2,38 en el paso 75; modelo −2,48' };
    let j = 0;
    for (const b of [0.02, 0.04]) {
      // el modelo usa solo F³: en el continuo F_xy = −i[A_x, A_y] = a·b·T³ exactamente. Las componentes
      // T¹ y T² de la plaqueta (O(a²b)) son un artefacto de medirla en el sistema de una esquina
      let flux = null, f12 = null; const links = (u) => { u.set_uniform_colour_links(0.05, 0, b, 1); const f = [0, 1, 2].map(c => u.colour_plaquette_flux(10, 256, 0, c)); flux = [0, 0, f[2]]; f12 = f; };
      const f0 = 0.12 + 0.44 * j, up = await sim(links, 0, 300, f0, f0 + 0.2, `b = ${b}, ↑`), dn = await sim(links, 1, 300, f0 + 0.2, f0 + 0.4, `b = ${b}, ↓`);
      ctx.progress(f0 + 0.40, `b = ${b}: conjunto de Wong`); await nextFrame();
      const mu = await wongEnsemble({ ...base, steps: 300, colour: 1, a: 0.05, b, flux, sign }, nextFrame, f => ctx.progress(f0 + 0.40 + 0.02 * f, `b = ${b}: Wong ↑`));
      const md = await wongEnsemble({ ...base, steps: 300, colour: -1, a: 0.05, b, flux, sign }, nextFrame, f => ctx.progress(f0 + 0.42 + 0.02 * f, `b = ${b}: Wong ↓`));
      const hs = half(up, dn), hm = half(mu, md);
      let num = 0, den = 0; for (let t = 1; t <= 300; t++) { num += (hs[t] - hm[t]) ** 2; den += hm[t] ** 2; }
      const resid = Math.sqrt(num / den);
      const common = (a, c) => 0.5 * (minImage(a[300] - 256, H) + minImage(c[300] - 256, H));
      const cs = common(up, dn), cmod = common(mu, md);
      const minIn = (h, a, c) => Math.min(...h.slice(a, c));
      rows.push({ label: `b = ${b}: flujo de T³ por plaqueta`, pred: `|a·b| = ${fmt(0.05 * b, 4)} (T¹ y T²: O(a²b), artefacto de la esquina)`, meas: `${fmt(Math.abs(flux[2]), 5)} (T¹ ${e3(f12[0])}, T² ${e3(f12[1])})`, ok: Math.abs(Math.abs(flux[2]) / (0.05 * b) - 1) < 0.01 });
      rows.push({ label: `b = ${b}: deriva común (y↑ + y↓)/2 − y₀ en el paso 300`, pred: `modelo ${fmt(cmod, 1)} ± 5 % (ref. −57,2 frente a −57,4, con otro paquete)`, meas: fmt(cs, 1), ok: Math.abs(cs / cmod - 1) < 0.05 });
      rows.push({ label: `b = ${b}: (y↑ − y↓)/2, mínimos (pasos 40–120 y 180–280)`, pred: `modelo ${fmt(minIn(hm, 40, 120), 2)} y ${fmt(minIn(hm, 180, 280), 2)} (${refMin[b]})`, meas: `${fmt(minIn(hs, 40, 120), 2)} y ${fmt(minIn(hs, 180, 280), 2)}`, ok: null });
      rows.push({ label: `b = ${b}: residuo rms frente al modelo`, pred: `< 25 % (ref. ${b === 0.02 ? '12' : '18'} %)`, meas: pct(resid), ok: resid < 0.25 });
      const ts = hs.map((_, t) => t);
      series.push({ x: ts, y: hs, label: `simulación, b = ${b}`, color: j ? '#f0883e' : '#6cb6ff' }, { x: ts, y: hm, label: `Wong, b = ${b}`, color: j ? '#f0883e' : '#6cb6ff', dash: true });
      j++;
    }
    return {
      id: 70, rows, note: 'El color precesa con el transporte paralelo de los enlaces (la ecuación de Wong) y la fuerza de Lorentz de color actúa sobre la carga T³ del momento: la desviación transversal cambia de signo con el color, oscila con la precesión y se duplica con b. La deriva común es la de §2.8. Ambas se miden con media circular, también en el modelo: con un paquete que ocupa un cuarto del anillo, la media circular no es la media del paquete.',
      plot: { xlabel: 'paso', ylabel: '(y↑ − y↓)/2', series }
    };
  }
});
}
