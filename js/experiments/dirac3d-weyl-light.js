// 3D Dirac, Weyl nodes, chiral anomaly, Kaplan 4+1D, and 2D light (Exps 49, 50, 52–59, 62, 66, 67, 74, 75, 77).

import {
  $,
  withAux,
  withAuxAsync,
  linFit,
  quad3,
  sinFit,
  minImage,
  wrapAngle,
  fmt,
} from '../utils.js';

export function registerDirac3dWeylLight(api, helpers) {
  const {
    S,
    addExperiment,
    sliderSet,
    scenarioUniverse,
    f32view,
    runInWorker,
    yieldFrame: nextFrame,
  } = api;
  const { auxScenario, autoSpectrum, specPeaks, stepChunked } = helpers;

// ---------------------------------------------------------------- experimentos de la fase 7
const nearest = (pk, t) => pk.reduce((b, p) => Math.abs(p - t) < Math.abs(b - t) ? p : b, Infinity);
/** Espectro de potencia con ventana de Hann y rotación de fase reanclada (evita trig por muestra). */
async function windowedPowerPeaks(ys, ws, demean, onYield) {
  const n = ys.length;
  let mu = 0;
  if (demean && n > 0) {
    for (let t = 0; t < n; t++) mu += ys[t];
    mu /= n;
  }
  const wy = new Float64Array(n);
  const inv = n > 1 ? (2 * Math.PI) / (n - 1) : 0;
  for (let t = 0; t < n; t++) {
    wy[t] = (0.5 - 0.5 * Math.cos(inv * t)) * (ys[t] - mu);
  }
  const ps = new Float64Array(ws.length);
  let mx = 0;
  for (let i = 0; i < ws.length; i++) {
    const w = ws[i];
    const cw = Math.cos(w), sw = Math.sin(w);
    let cr = 1, ci = 0, re = 0, im = 0;
    for (let t = 0; t < n; t++) {
      if ((t & 63) === 0) {
        cr = Math.cos(w * t);
        ci = Math.sin(w * t);
      } else {
        const nr = cr * cw - ci * sw;
        ci = cr * sw + ci * cw;
        cr = nr;
      }
      const v = wy[t];
      re += v * cr;
      im -= v * ci;
    }
    const p = re * re + im * im;
    ps[i] = p;
    if (p > mx) mx = p;
    if (onYield && i > 0 && i % 300 === 0) await onYield();
  }
  const peaks = [];
  for (let i = 1; i < ws.length - 1; i++) {
    if (ps[i] > 0.05 * mx && ps[i] >= ps[i - 1] && ps[i] > ps[i + 1]) peaks.push(ws[i]);
  }
  return peaks;
}
/** Desplazamiento integrado con el flujo exacto (todo el estado o una parte) y su aceleración. */
async function fluxAccel(ctx, u, steps, part, norm, prog) {
  const xs = [0]; let x = 0;
  await ctx.run(steps, 4, d => { x += (part === null ? u.spinor_axis_flux(0) : u.part_axis_flux(part, 0)) / norm; xs.push(x); if (prog) prog(d / steps); });
  return 2 * quad3(xs.map((_, i) => i), xs).c2;
}

addExperiment({
  id: 49, title: 'Caída libre y corrimiento al rojo (Nordström)', desc: 'Tira de 1024×4 con Φ = −0,05·cos(2πx/1024) y masa m₀·(1 + Φ) (§2.15): paquetes de la banda +1 en reposo (σ = 60) en x = 256, con m₀ = 0,1, 0,2 y 0,3, durante 300 pasos; y relojes de m₀ = 0,2 (σ = 6) en Φ = −0,05 (x = 0), 0 (sin potencial) y +0,05 (x = 512), con la fase en su centro entre los pasos 100 y 600.',
  async run(ctx) {
    const grad = 0.05 * (2 * Math.PI / 1024) * Math.sin(2 * Math.PI * 256 / 1024), accs = [];
    for (const [j, m0] of [0.1, 0.2, 0.3].entries()) {
      const u = scenarioUniverse('2d-1024x4x1', 2); sliderSet('s-m', m0); u.set_conformal_potential(1, -0.05, 0, 0, 1); u.inject_dirac_packet(256, 2, 60, 0, 0, 1);
      const ts = [], xs = [];
      await ctx.run(300, 50, d => { ts.push(d); xs.push(u.center_of_mass(0)); ctx.progress((j + d / 300) / 6, `m₀ = ${m0}: cae`); });
      accs.push(2 * quad3(ts, xs).c2);
    }
    const om = [];
    for (const [j, [kind, x]] of [[1, 0], [0, 256], [1, 512]].entries()) {
      const u = scenarioUniverse('2d-1024x4x1', 2); sliderSet('s-m', 0.2); u.set_conformal_potential(kind, -0.05, 0, 0, 1); u.inject_dirac_packet(x, 2, 6, 0, 0, 1);
      let acc = 0, last = null; const ts = [], ph = [];
      await ctx.run(600, 50, d => { const a = u.phase_at(x, 2, 0); if (last !== null) acc += wrapAngle(a - last); last = a; if (d >= 100) { ts.push(d); ph.push(acc); } ctx.progress((3 + j + d / 600) / 6, 'relojes'); });
      om.push(-linFit(ts, ph).b);
    }
    const mean = accs.reduce((a, b) => a + b, 0) / 3, d1 = om[1] - om[0], d2 = om[2] - om[1];
    return {
      id: 49, rows: [
        { label: 'aceleración con m₀ = 0,1, 0,2 y 0,3', pred: 'la misma ± 3 % (principio de equivalencia)', meas: accs.map(a => a.toExponential(3)).join(', '), ok: accs.every(a => Math.abs(a / mean - 1) < 0.03) },
        { label: 'aceleración frente a −∇Φ', pred: `${(-grad).toExponential(3)} ± 10 % (ref. el 94 %)`, meas: `${fmt(mean / -grad, 3)} de −∇Φ`, ok: Math.abs(mean / -grad - 1) < 0.1 },
        { label: 'frecuencias de los relojes (Φ = −0,05, 0, +0,05)', pred: 'm₀·(1 + Φ) más la energía cinética del paquete, la misma en los tres', meas: om.map(o => fmt(o, 5)).join(', '), ok: null },
        { label: 'diferencias de frecuencia', pred: 'm₀·ΔΦ = 0,0100 ± 3 % (ref. 0,00994 y 0,00987)', meas: `${fmt(d1, 5)} y ${fmt(d2, 5)}`, ok: [d1, d2].every(d => Math.abs(d / 0.01 - 1) < 0.03) },
      ], note: 'Con g = Ω²·η, la ecuación de Dirac sin masa es invariante conforme: Dirac en esa métrica es Dirac plano con masa m₀·Ω (Arrighi, Facchini y Forets, 2016). Con Ω = 1 + Φ es la gravedad escalar de Nordström (1913): todos los paquetes caen igual y los relojes van más lentos en el pozo. Es una teoría relativista y coherente, pero la descartó la observación: no desvía la luz (experimento 62).'
    };
  }
});

addExperiment({
  id: 50, title: 'Nordström frente a Einstein', desc: 'Tira de 1024×64, m₀ = 0,2, el mismo Φ: ondas planas en y con k_y = 2π·{0, 2, 4}/64 y envolvente gaussiana en x (σ = 60), en x = 256 (el gradiente máximo). Aceleración transversal (en x) durante 300 pasos frente a (m/E)².',
  async run(ctx) {
    const res = [];
    for (const [j, n] of [0, 2, 4].entries()) {
      const ky = 2 * Math.PI * n / 64;
      const u = scenarioUniverse('2d-1024x64x1', 2); sliderSet('s-m', 0.2); u.set_conformal_potential(1, -0.05, 0, 0, 1); u.inject_dirac_plane_wave_y(256, 60, ky, 1);
      const ts = [], xs = [];
      await ctx.run(300, 20, d => { ts.push(d); xs.push(u.center_of_mass(0)); ctx.progress((j + d / 300) / 3, `k_y = ${fmt(ky, 3)}`); });
      const e = u.dirac_dispersion(0, ky); res.push({ ky, a: 2 * quad3(ts, xs).c2, f: (0.2 / e) ** 2 });
    }
    const r = res[1].a / res[0].a, r2 = res[2].a / res[0].a;
    return {
      id: 50, rows: [
        { label: 'aceleración transversal', pred: 'disminuye con k_y (en la relatividad general crecería)', meas: res.map(o => o.a.toExponential(3)).join(', '), ok: Math.abs(res[0].a) > Math.abs(res[1].a) && Math.abs(res[1].a) > Math.abs(res[2].a) },
        { label: 'razón con k_y = 0,196', pred: `(m/E)² = ${fmt(res[1].f, 3)} ± 15 % (ref. 0,474 frente a 0,509)`, meas: fmt(r, 3), ok: Math.abs(r / res[1].f - 1) < 0.15 },
        { label: 'razón con k_y = 0,393', pred: `(m/E)² = ${fmt(res[2].f, 3)} (la red la reduce más; ref. 0,152 frente a 0,21)`, meas: fmt(r2, 3), ok: null },
      ], note: 'En Nordström la masa de la caminata es m₀·(1 + Φ), así que la fuerza es −(m/E)²·∇Φ: una partícula rápida "pesa" menos y la luz (m₀ = 0) no siente nada. En la relatividad general es al revés: la aceleración transversal es (1 + v²)·∇Φ, la luz se desvía el doble que una partícula lenta, y eso es lo que midió el eclipse de 1919. Por eso esta teoría está descartada.'
    };
  }
});

addExperiment({
  id: 52, title: 'Schwarzschild en 1+1D', desc: 'Tira de 4096×4 con la parte radial de Schwarzschild en coordenada tortuga x* = r + 2M·ln(r/2M − 1) (M = 40, horizonte en r = 80; x* = 0 en la celda 1500) y masa m₀·√(1 − 2M/r), m₀ = 0,3. Relojes (σ = 40) en r/2M = 1,25, 2, 4 y 10 (frecuencia de c(t) en 40 pasos), y paquetes soltados en reposo en r₀ = 240 y 400 durante 1500 pasos frente a la geodésica.',
  async run(ctx) {
    const M = 40, x0 = 1500, rows = [], clocks = [];
    for (const [j, rr] of [1.25, 2, 4, 10].entries()) {
      const r = rr * 2 * M, u = scenarioUniverse('2d-4096x4x1', 2); sliderSet('s-m', 0.3); u.set_conformal_potential(3, M, x0, 0, 1);
      const xs = u.tortoise_coordinate(r, M); u.inject_dirac_packet(x0 + xs, 2, 40, 0, 0, 1); u.start_autocorrelation_from_current();
      await ctx.run(40, 40, () => ctx.progress((j + 1) / 8, 'relojes'));
      const om = u.autocorrelation_rate(), pred = 0.3 * Math.sqrt(1 - 2 * M / r); clocks.push([rr, om, pred]);
    }
    rows.push({ label: 'frecuencia de los relojes en r/2M = 1,25, 2, 4 y 10', pred: `m₀·√(1 − 2M/r) = ${clocks.map(c => fmt(c[2], 5)).join(', ')} ± 0,5 % (± 1,5 % junto al horizonte; ref. 0,1–0,2 % y 1 %)`, meas: clocks.map(c => fmt(c[1], 5)).join(', '), ok: clocks.every(c => Math.abs(c[1] / c[2] - 1) < (c[0] < 1.5 ? 0.015 : 0.005)) });
    const plots = [];
    for (const [j, r0] of [240, 400].entries()) {
      const u = scenarioUniverse('2d-4096x4x1', 2); sliderSet('s-m', 0.3); u.set_conformal_potential(3, M, x0, 0, 1);
      const xs0 = u.tortoise_coordinate(r0, M); u.inject_dirac_packet(x0 + xs0, 2, 40, 0, 0, 1);
      const geo = u.schwarzschild_geodesic(xs0, M, 1500), traj = [u.center_of_mass(0) - x0];
      await ctx.run(1500, 50, d => { traj.push(u.center_of_mass(0) - x0); ctx.progress((4 + 2 * j + 2 * d / 1500) / 8, `r₀ = ${r0}`); });
      let e1 = 0, e2 = 0; for (let t = 0; t <= 1500; t++) { const e = Math.abs(traj[t] - geo[t]); if (u.tortoise_radius(geo[t], M) > 160) e1 = Math.max(e1, e); else e2 = Math.max(e2, e / Math.abs(xs0 - geo[t])); }
      const v = (traj[1500] - traj[1450]) / 50, rf = u.tortoise_radius(traj[1500], M);
      rows.push({ label: `caída desde r₀ = ${r0}`, pred: 'geodésica: error < 2 celdas mientras r > 160 y < 5 % del recorrido después (ref. < 1 celda y 2–4 %)', meas: `${fmt(e1, 2)} celdas y ${fmt(100 * e2, 2)} %`, ok: e1 < 2 && e2 < 0.05 });
      if (r0 === 240) rows.push({ label: `r₀ = ${r0}: al final`, pred: 'dx*/dt → −1 sin cruzar r = 2M (ref. −1,0007 y r → 80,01)', meas: `dx*/dt = ${fmt(v, 4)}, r = ${fmt(rf, 2)}`, ok: Math.abs(v + 1) < 0.02 && rf > 2 * M });
      else rows.push({ label: `r₀ = ${r0}: al final`, pred: 'todavía cae (más lejos del horizonte) y r > 2M', meas: `dx*/dt = ${fmt(v, 4)}, r = ${fmt(rf, 2)}`, ok: rf > 2 * M && v < 0 });
      plots.push({ traj, geo });
    }
    const ts = plots[0].traj.map((_, i) => i);
    return {
      id: 52, rows, note: 'En 1+1D toda métrica es localmente conformemente plana, así que esta caminata de Dirac con masa m₀·Ω(x*) es la ecuación de Dirac en la parte radial de Schwarzschild: relojes que marchan a m₀·√(1 − 2M/r) y una caída que se acerca al horizonte a la velocidad de la luz en x* sin cruzarlo nunca en tiempo coordenado (la "estrella congelada"). Falta la parte angular, y en 1+1D las ecuaciones de Einstein no tienen dinámica. La radiación de Hawking es cuántica: aquí no está (la de fonones en un horizonte acústico está en §2.28).',
      plot: { xlabel: 'paso', ylabel: 'x* (celdas)', series: [{ x: ts, y: plots[0].traj, label: 'r₀ = 240' }, { x: ts, y: plots[0].geo, dash: true, label: 'geodésica', color: '#8b95a7' }, { x: ts, y: plots[1].traj, label: 'r₀ = 400', color: '#f0883e' }, { x: ts, y: plots[1].geo, dash: true, color: '#8b95a7' }] }
    };
  }
});

addExperiment({
  id: 53, title: 'Dirac en 3D', desc: 'Sin simulación: la cuasi-energía del operador de dos pasos (m = 0,1) en el eje y en la diagonal, con el orden alternado y con el fijo, y la velocidad de grupo máxima en 4000 puntos de la zona. Después, niveles de Landau por autocorrelación (32×32×4, 8 cuantos, k_z = 0, 4096 pasos) y un paquete de helicidad +1 (k = 0,3, σ = 8) que da una vuelta de ciclotrón en 96×96×8 con 24 cuantos.',
  async run(ctx) {
    const u0 = scenarioUniverse('3d-24', 2); sliderSet('s-m', 0.1);
    const s3 = 1 / Math.sqrt(3); let degMax = 0, errMax = 0; const tab = [];
    for (const k of [0.1, 0.2, 0.3]) for (const [lab, d] of [['eje', [1, 0, 0]], ['diagonal', [s3, s3, s3]]]) {
      const lv = u0.spinor_band_levels(k * d[0], k * d[1], k * d[2]); degMax = Math.max(degMax, Math.abs(lv[0] - lv[1]));
      const om = (lv[0] + lv[1]) / 2; errMax = Math.max(errMax, Math.abs(om / Math.hypot(0.1, k) - 1)); tab.push(`${lab} ${k}: ${fmt(om, 4)}`);
    }
    let vmax = 0; const h = 1e-5, om = (k) => u0.spinor_dispersion(k[0], k[1], k[2]);
    for (let i = 0; i < 4000; i++) { const k = [0, 1, 2].map(() => Math.PI * (2 * Math.random() - 1)); const g = [0, 1, 2].map(a => { const kp = k.slice(), km = k.slice(); kp[a] += h; km[a] -= h; return (om(kp) - om(km)) / (2 * h); }); vmax = Math.max(vmax, Math.hypot(...g)); if (i % 500 === 0) { ctx.progress(0.05 * i / 4000); await nextFrame(); } }
    u0.set_dirac_order(true); const lf = u0.spinor_band_levels(0.1 * s3, 0.1 * s3, 0.1 * s3), split = (lf[1] - lf[0]) / ((lf[0] + lf[1]) / 2);
    // con el orden fijo los dos niveles de espín son distintos: velocidad de cada uno
    let vfix = 0; const lvl = (k) => u0.spinor_band_levels(k[0], k[1], k[2]);
    for (let i = 0; i < 2000; i++) { const k = [0, 1, 2].map(() => Math.PI * (2 * Math.random() - 1)); const base = lvl(k); if (base.length !== 2 || Math.abs(base[0] - base[1]) < 1e-3) continue; const g = [[0, 0, 0], [0, 0, 0]]; let ok = true; for (let a = 0; a < 3; a++) { const kp = k.slice(), km = k.slice(); kp[a] += h; km[a] -= h; const p = lvl(kp), m = lvl(km); if (p.length !== 2 || m.length !== 2) { ok = false; break; } for (let b = 0; b < 2; b++) g[b][a] = (p[b] - m[b]) / (2 * h); } if (ok) vfix = Math.max(vfix, Math.hypot(...g[0]), Math.hypot(...g[1])); }
    // niveles de Landau
    const u = scenarioUniverse('3d-32x32x4', 2); sliderSet('s-m', 0.1); u.set_em(1, 1, 0.3); u.set_uniform_magnetic_field(8);
    const qb = u.uniform_field_b(8); u.start_spinor_autocorrelation(53, 0, 0, 0, 0, true);
    await ctx.run(4095, 64, d => ctx.progress(0.05 + 0.6 * d / 4095, 'niveles de Landau'));
    const pk = specPeaks(autoSpectrum(u), 0.003, 0.7), lv = [0, 1, 2, 3].map(n => Math.sqrt(0.01 + 2 * n * qb));
    const dev = lv.map((e, n) => Math.max(Math.abs(nearest(pk, e) - e), Math.abs(nearest(pk, -e) + e)) / e);
    // helicidad
    const v = scenarioUniverse('3d-96x96x8', 2); sliderSet('s-m', 0.1); v.set_em(1, 1, 0.3); v.set_uniform_magnetic_field(24); v.set_packet_spin(1, 0, 0); v.set_flux_tracking(true);
    v.inject_dirac_packet_3d(48, 48, 4, 8, 0.3, 0, 0, 1, 0);
    const ts = [], av = [], as = []; let uv = 0, us = 0, lvv = null, lss = null, cmin = 1;
    await ctx.run(140, 2, d => {
      const vx = v.spinor_axis_flux(0), vy = v.spinor_axis_flux(1), s = [v.spinor_spin(0), v.spinor_spin(1), v.spinor_spin(2)];
      const pv = Math.atan2(vy, vx), ps = Math.atan2(s[1], s[0]); if (lvv !== null) { uv += wrapAngle(pv - lvv); us += wrapAngle(ps - lss); } lvv = pv; lss = ps;
      ts.push(d); av.push(uv); as.push(us); cmin = Math.min(cmin, (vx * s[0] + vy * s[1]) / (Math.hypot(vx, vy) * Math.hypot(...s)));
      ctx.progress(0.65 + 0.35 * d / 140, 'helicidad');
    });
    const wv = linFit(ts, av).b, ws = linFit(ts, as).b;
    return {
      id: 53, rows: [
        { label: 'orden alternado: cada nivel doble', pred: 'degeneración de espín exacta (< 10⁻⁹)', meas: degMax.toExponential(1), ok: degMax < 1e-9 },
        { label: 'ω en el eje y en la diagonal (|k| = 0,1–0,3)', pred: '√(m² + k²) ± 3 % (ref. 0,1413/0,1412, 0,2233/0,2217, 0,3158/0,3100)', meas: tab.join('; '), ok: errMax < 0.03 },
        { label: 'velocidad de grupo máxima', pred: 'alternado ≤ 1 (ref. 0,995); fijo > 1 (ref. 1,22)', meas: `${fmt(vmax, 4)} y ${fmt(vfix, 4)}`, ok: vmax <= 1 + 1e-6 && vfix > 1 },
        { label: 'orden fijo: diagonal |k| = 0,1', pred: 'los dos niveles de espín se separan > 3 % (ref. 0,1369/0,1455)', meas: `${fmt(lf[0], 4)} / ${fmt(lf[1], 4)} (${fmt(100 * split, 1)} %)`, ok: split > 0.03 },
        { label: 'Landau 3D: n = 0', pred: 'en +m y en −m ± 1 % (ref. ±0,1001)', meas: `${fmt(nearest(pk, 0.1), 4)} y ${fmt(nearest(pk, -0.1), 4)}`, ok: dev[0] < 0.01 },
        { label: 'Landau 3D: n = 1, 2, 3', pred: `±√(m² + 2n·q·B) = ${lv.slice(1).map(e => fmt(e, 3)).join(', ')} ± 5 % (ref. del 1 % al 4 % por debajo)`, meas: [1, 2, 3].map(n => fmt(nearest(pk, lv[n]), 3)).join(', '), ok: dev.slice(1).every(d => d < 0.05) },
        { label: 'g = 2: giro del espín / giro de la velocidad', pred: '1 ± 0,03 (ref. 0,987)', meas: `${fmt(ws, 5)} / ${fmt(wv, 5)} = ${fmt(ws / wv, 4)}`, ok: Math.abs(ws / wv - 1) < 0.03 },
        { label: 'coseno entre espín y velocidad', pred: '> 0,9 toda la órbita (ref. ≥ 0,93)', meas: fmt(cmin, 3), ok: cmin > 0.9 },
      ], note: 'Es el espín ½ en la dimensión física: ψ con 4 componentes, β = τ_z⊗1 y α_a = τ_x⊗σ_a. Con el orden alternado la descomposición es simétrica y la degeneración de espín vuelve a ser exacta. En 3D el nivel de Landau n = 0 aparece en +m y en −m (la asimetría de 2D, la "anomalía de paridad", es propia de 2+1D). Con g = 2 el espín precesa a la misma frecuencia que gira la velocidad, así que la helicidad se conserva. La velocidad es la exacta: el flujo de norma de cada subpaso.'
    };
  }
});

addExperiment({
  id: 54, title: 'Coulomb en 3D', desc: '80³, m = 0,8, κ = 1, s = 2, Maxwell dinámico: una carga externa Q = 5 (gaussiana de σ = 2) y un paquete proyectado en reposo (σ = 4, q = 1) a d = 16, 24 y 32, 40 pasos; control con q = 0 y el mismo paquete sin proyectar en d = 24. Después, dos paquetes dinámicos de normas 0,7 y 0,3 (q = 2, d = 28), cada uno como parte propia. Tarda unos minutos.',
  async run(ctx) {
    const rows = [], ad2 = [], runs = [[16, 1, true], [24, 1, true], [32, 1, true], [24, 0, true], [24, 1, false]]; let j = 0; const res = {};
    for (const [d, q, proj] of runs) {
      const u = scenarioUniverse('3d-80', 2); sliderSet('s-m', 0.8); u.set_flux_tracking(true);
      const xp = 40 + d / 2, xq = 40 - d / 2;
      if (proj) u.inject_dirac_packet_3d(xp, 40, 40, 4, 0, 0, 0, 1, 0); else u.inject_dirac_packet_3d_unprojected(xp, 40, 40, 4, 0, 0, 0, 1, 0);
      const e = u.static_charge_field_mean(xq, 40, 40, 5, 2, 0), curv = u.spinor_mean_curvature(0);
      u.set_field_substeps(2); u.set_em(2, q, 1); u.add_static_charge(xq, 40, 40, 5, 2);
      const a = await fluxAccel(ctx, u, 40, null, 1, f => ctx.progress((j + f) / 6, `d = ${d}${q ? '' : ' (control)'}${proj ? '' : ' (sin proyectar)'}`));
      res[`${d}-${q}-${proj}`] = { a, pred: q * e * curv, e }; if (q && proj) ad2.push([d, a * d * d]); j++;
    }
    for (const d of [16, 24, 32]) { const r = res[`${d}-1-true`], tol = d === 16 ? 0.1 : 0.06; rows.push({ label: `d = ${d}: aceleración`, pred: `q·⟨E⟩·⟨∂²ω/∂k_x²⟩ = ${r.pred.toExponential(3)} (Poisson en el toro) ± ${d === 16 ? '10 % (la carga y el paquete se solapan más)' : '6 %'} (ref. 0,927, 0,972 y 0,977)`, meas: `${r.a.toExponential(3)} (${fmt(r.a / r.pred, 3)})`, ok: Math.abs(r.a / r.pred - 1) < tol }); }
    rows.push({ label: 'a·d² en d = 16, 24 y 32', pred: 'casi constante (1/d²; el toro la baja en d = 32; ref. 0,292, 0,272 y 0,189)', meas: ad2.map(p => fmt(p[1], 3)).join(', '), ok: null });
    rows.push({ label: 'control con q = 0', pred: '|a| < 10⁻⁶', meas: res['24-0-true'].a.toExponential(2), ok: Math.abs(res['24-0-true'].a) < 1e-6 });
    const un = res['24-1-false'], pr = res['24-1-true'];
    rows.push({ label: 'sin proyectar (d = 24)', pred: 'responde menos: la parte de banda −1 acelera al revés (ref. 0,920 frente a 0,987 con E uniforme)', meas: `${fmt(un.a / pr.a, 3)} del proyectado`, ok: un.a < pr.a });
    // tercera ley
    const u = scenarioUniverse('3d-80', 2); sliderSet('s-m', 0.8); u.set_packet_parts(true); u.set_flux_tracking(true);
    u.set_packet_norm(0.7); u.inject_dirac_packet_3d(26, 40, 40, 4, 0, 0, 0, 1, 0); u.set_packet_norm(0.3); u.inject_dirac_packet_3d(54, 40, 40, 4, 0, 0, 0, 1, 0); u.set_packet_norm(1);
    const p1 = 4 * 0.3 * u.part_field_mean(1, 0, 0) * u.part_mean_curvature(0, 0), p2 = 4 * 0.7 * u.part_field_mean(0, 1, 0) * u.part_mean_curvature(1, 0);
    u.set_field_substeps(2); u.set_em(2, 2, 1);
    const xa = [0], xb = [0]; let a0 = 0, b0 = 0;
    await ctx.run(40, 4, d => { a0 += u.part_axis_flux(0, 0) / 0.7; b0 += u.part_axis_flux(1, 0) / 0.3; xa.push(a0); xb.push(b0); ctx.progress((5 + d / 40) / 6, 'tercera ley'); });
    const a1 = 2 * quad3(xa.map((_, i) => i), xa).c2, a2 = 2 * quad3(xb.map((_, i) => i), xb).c2, third = Math.abs(0.7 * a1 + 0.3 * a2) / Math.abs(0.7 * a1);
    rows.push({ label: 'dos paquetes (0,7 y 0,3): aceleraciones', pred: `∓q²·n_otro·G·⟨∂²ω/∂k²⟩ = ${p1.toExponential(3)} y ${p2.toExponential(3)} ± 10 % (ref. 0,930 y 0,966)`, meas: `${a1.toExponential(3)} y ${a2.toExponential(3)} (${fmt(a1 / p1, 3)} y ${fmt(a2 / p2, 3)})`, ok: Math.abs(a1 / p1 - 1) < 0.1 && Math.abs(a2 / p2 - 1) < 0.1 });
    rows.push({ label: 'tercera ley: |0,7·a₁ + 0,3·a₂|/|0,7·a₁|', pred: '< 0,1 (ref. 0,038)', meas: fmt(third, 3), ok: third < 0.1 });
    return { id: 54, rows, note: 'La inercia de un paquete no es m: acelera con a = q·E·⟨∂²ω/∂k_x²⟩, promediada sobre su espectro (con m = 0,8 y σ = 4, 0,820 en vez de 1/m* = 0,971). Un espinor constante deja una parte en la banda −1, que acelera al revés; proyectar sobre la banda lo arregla. Cada paquete del par evoluciona como parte propia con el mismo campo (las corrientes salen de la suma), así que tiene su propio centroide, y la tercera ley se cumple con las masas de prueba. Las aceleraciones salen del flujo exacto de cada subpaso.' };
  }
});

addExperiment({
  id: 55, title: 'Quarks en 3D', desc: '16³, q = 0,7, m = 0,2, κ = 1, s = 2: quarks SU(2) (↑, ↓) y SU(3) (rojo, verde, azul) proyectados con k ≈ 0,4, 400 pasos; residuo de Gauss, copia con una transformación gauge aleatoria (amplitud 3) y el intercambio de energía entre materia (−arg⟨ψ|F|ψ⟩) y campo (energía/q²). Después, en 48³ (q = 2, m = 0,8), dos quarks en reposo a d = 16, rojo-rojo y rojo-verde, cada uno como parte propia, 40 pasos. Tarda unos minutos.',
  async run(ctx) {
    const rows = [], plots = []; let j = 0;
    for (const nc of [2, 3]) {
      const build = (u) => { u.set_mass(0.2); u.set_dirac_colour(nc); const ks = [[0.4, 0, 0], [-0.4, 0, 0], [0, 0.4, 0]]; for (let c = 0; c < nc; c++) { u.set_packet_spin(0, 0, 1); u.inject_dirac_packet_3d(4 + 4 * c, 8, 8, 2.5, ks[c][0], ks[c][1], ks[c][2], 1, c); } u.set_field_substeps(2); u.set_em(2, 0.7, 1); return u; };
      const a0 = scenarioUniverse('3d-16', 2); sliderSet('s-m', 0.2); const a = build(a0); $('color-mode').value = '5'; a.set_render_mode(5);
      const n0 = a.spinor_norm(); let gmax = 0; const ts = [], em = [], ef = [];
      await withAuxAsync(auxScenario(16, 16, 16, 2, 0.2), async (b) => {
        build(b); b.apply_random_gauge_transform(3, 55);
        await ctx.run(400, 8, d => { b.step(); if (d <= 200) gmax = Math.max(gmax, a.gauss_residual()); if (d % 10 === 0) { ts.push(d); em.push(a.spinor_matter_energy()); ef.push(a.em_energy() / 0.49); } if (d === 200) { rows.push({ label: `SU(${nc}): copia con transformación gauge (200 pasos)`, pred: 'misma densidad y mismas plaquetas (ref. 5·10⁻¹⁶ y 2·10⁻¹³)', meas: `densidad ${a.spinor_density_distance(b).toExponential(1)}, ⟨|Tr P − Tr P′|⟩ ${a.plaquette_distance(b).toExponential(1)}`, ok: a.spinor_density_distance(b) < 1e-10 && a.plaquette_distance(b) < 1e-10 }); } ctx.progress((j + d / 400) / 4, `SU(${nc})`); });
      });
      const tot = em.map((x, i) => x + ef[i]), dev = Math.max(...tot.map(t => Math.abs(t / tot[0] - 1))), fmax = Math.max(...ef.map((f, i) => f / tot[i]));
      rows.push({ label: `SU(${nc}): ley de Gauss no abeliana`, pred: 'deriva < 10⁻¹² (ref. ≤ 2,5·10⁻¹⁵)', meas: gmax.toExponential(1), ok: gmax < 1e-12 });
      rows.push({ label: `SU(${nc}): norma`, pred: 'se conserva a < 10⁻¹⁰', meas: Math.abs(a.spinor_norm() - n0).toExponential(1), ok: Math.abs(a.spinor_norm() - n0) < 1e-10 });
      rows.push({ label: `SU(${nc}): materia + campo`, pred: 'se conserva (ref. al 2–5 % con −Im⟨ψ|F|ψ⟩)', meas: `± ${fmt(100 * dev, 2)} %; el campo llega al ${fmt(100 * fmax, 0)} % (ref. 16 y 21 %)`, ok: dev < 0.05 });
      plots.push({ ts, em, ef, tot, nc }); j++;
    }
    const rel = [];
    for (const c2 of [0, 1]) {
      const u = scenarioUniverse('3d-48', 2); sliderSet('s-m', 0.8); u.set_dirac_colour(3); u.set_packet_parts(true); u.set_flux_tracking(true); u.set_packet_norm(0.5); u.set_packet_spin(0, 0, 1);
      u.inject_dirac_packet_3d(16, 24, 24, 3, 0, 0, 0, 1, 0); u.inject_dirac_packet_3d(32, 24, 24, 3, 0, 0, 0, 1, c2); u.set_packet_norm(1);
      u.set_field_substeps(2); u.set_em(2, 2, 1); $('color-mode').value = '5'; u.set_render_mode(5);
      const xa = [0], xb = [0]; let a0 = 0, b0 = 0;
      await ctx.run(40, 2, d => { a0 += u.part_axis_flux(0, 0) / 0.5; b0 += u.part_axis_flux(1, 0) / 0.5; xa.push(a0); xb.push(b0); ctx.progress((2 + c2 + d / 40) / 4, c2 ? 'rojo-verde' : 'rojo-rojo'); });
      rel.push(2 * quad3(xb.map((_, i) => i), xb).c2 - 2 * quad3(xa.map((_, i) => i), xa).c2);
    }
    rows.push({ label: 'rojo-rojo y rojo-verde (aceleración relativa)', pred: 'se repelen y se atraen (ref. +2,08·10⁻⁴ y −1,04·10⁻⁴)', meas: `${rel[0].toExponential(3)} y ${rel[1].toExponential(3)}`, ok: rel[0] > 0 && rel[1] < 0 });
    rows.push({ label: 'razón rojo-verde / rojo-rojo', pred: 'factores de color clásicos t₁·t₂: −½ ± 0,03 (ref. −0,501)', meas: fmt(rel[1] / rel[0], 4), ok: Math.abs(rel[1] / rel[0] + 0.5) < 0.03 });
    const p = plots[0];
    return {
      id: 55, rows, note: 'Un quark clásico con espín ½ y color en 3D: la ley de Gauss no abeliana y la invariancia gauge son exactas, y la energía pasa de la materia al campo y vuelve (en la caja periódica, la materia acaba llenándolo todo y oscila con el campo). Con dos colores la dinámica es casi abeliana. No hay estadística de Fermi, ni pares del mar, ni confinamiento: es una sola onda clásica, y el confinamiento del color es cuántico.',
      plot: { xlabel: 'paso (SU(2))', ylabel: 'energía', series: [{ x: p.ts, y: p.em, label: 'materia' }, { x: p.ts, y: p.ef, label: 'campo', color: '#f0883e' }, { x: p.ts, y: p.tot, label: 'suma', color: '#3fb950' }] }
    };
  }
});

addExperiment({
  id: 56, title: '¿Un neutrino en la red?', desc: 'El escenario Weyl. Sin simulación: los nodos de F(k) con su quiralidad (Newton desde 600 semillas) y W₃ (malla de 32³) con el orden fijo, el alternado y los bombeos de Higashikawa. En 2D con k_z fijo (16×16, 2 cuantos): la rama quiral por autocorrelación junto a k_z = 0 y π/2 (o 0 y π con los bombeos). En 3D (24×24×128, 4 cuantos): un paquete filtrado sobre la rama quiral de k = 0 y otro de su doblador, y gaussianos sin filtrar con espín arriba y abajo. Tarda unos minutos.',
  async run(ctx) {
    const rows = [];
    const tab = async (v) => {
      const n = await runInWorker('weyl_nodes_for', [v, 600, 56]);
      const out = { 0: [0, 0], 1: [0, 0] };
      for (let i = 0; i < n.length; i += 5) { const s = n[i + 3] > 1 ? 1 : 0; out[s][n[i + 4] > 0 ? 0 : 1]++; }
      return out;
    };
    const t0 = await tab(0); ctx.progress(0.03, 'nodos (orden fijo)'); await nextFrame();
    const w0 = await runInWorker('weyl_winding_for', [0, 32, false]); ctx.progress(0.06, 'W₃ (orden fijo)'); await nextFrame();
    const w1 = await runInWorker('weyl_winding_for', [1, 32, false]); ctx.progress(0.09, 'W₃ (alternado)'); await nextFrame();
    const t2 = await tab(2);
    const w2h = await runInWorker('weyl_winding_for', [2, 32, true]); ctx.progress(0.12, 'W₃ (bombeos)'); await nextFrame();
    const w2 = await runInWorker('weyl_winding_for', [2, 32, false]);
    rows.push({ label: 'orden fijo: nodos en la zona cúbica', pred: 'cuasi-energía 0: 4 (+1) y 4 (−1); en π lo mismo (neta 0 y 0)', meas: `0: ${t0[0][0]} (+1) y ${t0[0][1]} (−1); π: ${t0[1][0]} (+1) y ${t0[1][1]} (−1)`, ok: t0[0][0] === 4 && t0[0][1] === 4 && t0[1][0] === 4 && t0[1][1] === 4 });
    rows.push({ label: 'W₃ en la zona completa', pred: '0 con las tres variantes (Nielsen–Ninomiya en Floquet, Sun et al.)', meas: `${fmt(w0, 4)}, ${fmt(w1, 4)} y ${fmt(w2, 4)}`, ok: [w0, w1, w2].every(w => Math.abs(w) < 0.01) });
    rows.push({ label: 'bombeos: nodos en cuasi-energía 0', pred: 'k = 0 (+1) y (0, 0, π) (−1)', meas: `${t2[0][0]} (+1) y ${t2[0][1]} (−1)`, ok: t2[0][0] === 1 && t2[0][1] === 1 });
    rows.push({ label: 'bombeos: W₃ en media zona |k_z| < π/2', pred: '1: un Weyl sin pareja, pero solo en ese subespacio (ref. 1,0000)', meas: fmt(w2h, 4), ok: Math.abs(w2h - 1) < 0.01 });
    // rama quiral en 2D (Worker)
    const branch = async (variant, kzs, f0) => {
      const out = [];
      for (const [i, kz] of kzs.entries()) {
        const sp = await runInWorker('weyl_branch_autocorr_2d', [16, 16, variant, 2, kz, 4095, 56 + i]);
        const pk = specPeaks(sp, 0.002, 1);
        out.push([kz, pk.reduce((b, p) => Math.abs(p) < Math.abs(b) ? p : b, Infinity)]);
        ctx.progress(f0 + 0.02 * (i + 1), `rama 2D k_z = ${fmt(kz, 2)}`); await nextFrame();
      }
      return out;
    };
    const h = Math.PI / 2;
    const bf = await branch(0, [-0.2, -0.1, 0.1, 0.2, h - 0.2, h - 0.1, h + 0.1, h + 0.2], 0.14);
    const bp = await branch(2, [-0.1, -0.05, 0.05, 0.1, Math.PI - 0.1, Math.PI - 0.05, Math.PI + 0.05, Math.PI + 0.1], 0.3);
    const slope = (pts) => linFit(pts.map(p => p[0]), pts.map(p => p[1])).b;
    const s1 = slope(bf.slice(0, 4)), s2 = slope(bf.slice(4)), s3 = slope(bp.slice(0, 4)), s4 = slope(bp.slice(4));
    rows.push({ label: 'orden fijo: rama quiral junto a k = 0 y junto a π/2', pred: 'pendientes +0,99 y −0,99 (ref. 0,988; picos ±0,0989 con k_z = ±0,1)', meas: `${fmt(s1, 3)} y ${fmt(s2, 3)} (pico ${fmt(bf[2][1], 4)} con k_z = 0,1)`, ok: Math.abs(s1 - 0.99) < 0.03 && Math.abs(s2 + 0.99) < 0.03 });
    rows.push({ label: 'bombeos: junto a k = 0 y junto a π', pred: 'pendientes de signo opuesto (≈ ±2: medio paso en z; ref. +0,112 y −0,087 con k_z = ±0,05)', meas: `${fmt(s3, 2)} y ${fmt(s4, 2)}`, ok: s3 > 1 && s4 < -1 });
    // 3D
    const mk = () => { const u = scenarioUniverse('3d-24x24x128', 3); u.set_em(1, 1, 0.3); u.set_uniform_magnetic_field(4); u.set_flux_tracking(true); return u; };
    const vz = [];
    for (const [i, [k, chi]] of [[[0, 0, 0], 1], [[h, h, h], -1]].entries()) {
      const u = mk(); ctx.progress(0.46 + 0.15 * i, i ? 'paquete del doblador (filtrando)' : 'paquete de la rama quiral (filtrando)'); await nextFrame();
      u.inject_weyl_chiral_packet(12, 12, 64, 10, k[0], k[1], k[2], chi, 0.08, 300);
      const n0 = u.spinor_norm(), w0z = u.spinor_width(2); let v = 0;
      await ctx.run(60, 4, d => { v += u.spinor_axis_flux(2) / n0; ctx.progress(0.46 + 0.15 * i + 0.1 * d / 60); });
      vz.push([v / 60, w0z, u.spinor_width(2)]);
    }
    rows.push({ label: 'paquete filtrado: nodo k = 0 y doblador', pred: 'v_z = +0,989 y −0,989 ± 0,005 sin ensancharse (< 2 %)', meas: `${fmt(vz[0][0], 4)} y ${fmt(vz[1][0], 4)}; anchura ${fmt(vz[0][1], 2)} → ${fmt(vz[0][2], 2)}`, ok: Math.abs(vz[0][0] - 0.989) < 0.005 && Math.abs(vz[1][0] + 0.989) < 0.005 && Math.abs(vz[0][2] / vz[0][1] - 1) < 0.02 });
    const drift = [];
    for (const [i, sz] of [1, -1].entries()) {
      const u = mk(); u.set_packet_gauge_compensation(false);
      try {
        u.set_packet_spin(0, 0, sz);
        const f = u.weyl_chiral_fraction(12, 12, 64, 10, 0, 0, 0, 1, 0.08, 300); u.inject_dirac_packet_3d_unprojected(12, 12, 64, 10, 0, 0, 0, 1, 0);
        let v = 0; await ctx.run(300, 10, d => { v += u.spinor_axis_flux(2); ctx.progress(0.78 + 0.11 * (i + d / 300)); });
        drift.push([v / 300, f]);
      } finally {
        u.set_packet_gauge_compensation(true);
      }
    }
    rows.push({ label: 'gaussiano sin filtrar: deriva en z', pred: 'espín arriba: la fracción de la rama × 0,989 (ref. 0,1109 frente a 0,114 × 0,9889); espín abajo: |v| < 0,04', meas: `arriba ${fmt(drift[0][0], 4)} (fracción ${fmt(drift[0][1], 3)}); abajo ${fmt(drift[1][0], 4)}`, ok: Math.abs(drift[0][0] / (drift[0][1] * vz[0][0]) - 1) < 0.1 && Math.abs(drift[1][0]) < 0.04 });
    return {
      id: 56, rows, note: 'Un Weyl tiene una quiralidad, y el teorema de Nielsen y Ninomiya prohíbe uno solo en una red estática. En una caminata, las cuasi-energías viven en un círculo y cabía la duda de si la quiralidad podía repartirse entre 0 y π: no escapa. Con el orden fijo, cada sector tiene su doblador; la quiralidad neta en 0 y en π es W₃, el grado de F: T³ → SU(2), que vale 0. En un campo B, las ramas quirales de un nodo y de su doblador tienen pendientes opuestas: el gaussiano con espín arriba avanza a lo largo de B y el de espín abajo casi no (el efecto magnético quiral de una partícula). El Weyl sin pareja de Higashikawa et al. vive en media zona, que no es local. La anomalía quiral es cuántica: aquí solo está su contenido de una partícula (el flujo espectral). La fracción del gaussiano depende del gauge (aquí, el de Landau sin compensar la fase), así que se compara la relación deriva = fracción × velocidad.',
      plot: { xlabel: 'k_z', ylabel: 'ε del pico más cercano a 0', series: [{ x: bf.map(p => p[0]), y: bf.map(p => p[1]), points: true, label: 'orden fijo' }, { x: bp.map(p => p[0]), y: bp.map(p => p[1]), points: true, label: 'bombeos', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 57, title: 'Plasma de Dirac', desc: 'Dirac 3D en una caja de 64×4×4 (m = 0,8, κ = 1, s = 2, q = 1): un estado uniforme de la banda +1 en reposo, modulado un 5 % en cos(2πx/64), con ω_p = 0,05, 0,1 y 0,2 y una semilla de ruido de 10⁻⁷. La oscilación de la densidad (6 períodos) frente a la predicción de Bogoliubov con Coulomb en la red; después, el crecimiento del campo (la inestabilidad de §2.12), con su tasa frente a ω_p.',
  async run(ctx) {
    const rows = [], k = 2 * Math.PI / 64, series = []; let j = 0;
    for (const wp of [0.05, 0.1, 0.2]) {
      const u = scenarioUniverse('3d-64x4x4', 2); sliderSet('s-m', 0.8);
      const mstar = 1 / u.dirac_band_curvature(0), rho = wp * wp * mstar;
      u.seed_dirac_condensate(rho, 0.05, 1, 1e-7, 57); u.set_field_substeps(2); u.set_em(2, 1, 1);
      const eps = u.spinor_dispersion(k, 0, 0) - u.spinor_dispersion(0, 0, 0), pred = Math.sqrt(eps * eps + 2 * eps * rho / (2 - 2 * Math.cos(k)));
      const n = Math.ceil(6 * 2 * Math.PI / pred), ys = [], ts = [];
      await ctx.run(n, 16, d => { ys.push(u.density_mode_x(1)); ts.push(d); ctx.progress((j + 0.5 * d / n) / 3, `ω_p = ${wp}: Langmuir`); });
      const om = sinFit(ts, ys, 0.5 * pred, 1.5 * pred).w;
      // crecimiento: una corrida aparte sin modulación, sembrada con ruido de 10⁻⁷ (la referencia es la energía tras el primer paso)
      const g = scenarioUniverse('3d-64x4x4', 2); sliderSet('s-m', 0.8); g.seed_dirac_condensate(rho, 0, 0, 1e-7, 57); g.set_field_substeps(2); g.set_em(2, 1, 1); g.step();
      const e0 = g.em_energy(), lt = [], le = []; let grew = false;
      await ctx.run(3000, 32, d => { const e = g.em_energy(); if (d % 5 === 0) { lt.push(d); le.push(Math.log(Math.max(e, 1e-300))); } if (e > 1e6 * e0) grew = true; ctx.progress((j + 0.5 + 0.5 * d / 3000) / 3, `ω_p = ${wp}: crecimiento`); });
      const win = lt.map((t, i) => [t, le[i]]).filter(p => p[1] > Math.log(1e2 * e0) && p[1] < Math.log(1e5 * e0));
      const rate = win.length > 4 ? 0.5 * linFit(win.map(p => p[0]), win.map(p => p[1])).b : NaN;
      rows.push({ label: `ω_p = ${wp}: oscilación de plasma`, pred: wp > 0.15 ? `√(ε_k² + 2ε_k·ρ̄q²/K²) = ${fmt(pred, 5)}: la inestabilidad ya actúa durante la medida (ref. 0,955)` : `√(ε_k² + 2ε_k·ρ̄q²/K²) = ${fmt(pred, 5)} ± 2 % (ref. 0,998)`, meas: `${fmt(om, 5)} (${fmt(om / pred, 4)})`, ok: wp > 0.15 ? Math.abs(om / pred - 1) < 0.06 : Math.abs(om / pred - 1) < 0.02 });
      rows.push({ label: `ω_p = ${wp}: crecimiento del campo`, pred: wp < 0.07 ? 'en esta caja (n_x = 64) también crece; con n_x = 32 la referencia lo ve estable a los 3000 pasos' : 'tasa de la amplitud ~0,2–0,6·ω_p (ref. 0,21–0,55·ω_p)', meas: Number.isFinite(rate) ? `${fmt(rate, 4)} = ${fmt(rate / wp, 2)}·ω_p` : (grew ? 'crece' : 'no crece ×10⁵'), ok: wp < 0.07 ? null : Number.isFinite(rate) && rate / wp > 0.15 && rate / wp < 0.7 });
      series.push({ x: lt, y: le.map(l => (l - Math.log(e0)) / Math.LN10), label: `ω_p = ${wp}`, color: ['#6cb6ff', '#f0883e', '#ff7b72'][j] }); j++;
    }
    return {
      id: 57, rows, note: 'Un condensado de Dirac cargado sobre un fondo neutralizante oscila a la frecuencia de plasma, como un plasma de electrones (oscilación de Langmuir). Pero con fotones tan rápidos como la materia (c_γ = c) se desestabiliza: el fotón de red resuena con la banda negativa de la caminata, ε₀ − ε_b(−k) = ω_fotón(k), y el campo crece de forma exponencial (§3.16). El experimento 59 cierra la resonancia con fotones lentos.',
      plot: { xlabel: 'paso', ylabel: 'log₁₀(energía del campo / inicial)', series }
    };
  }
});

addExperiment({
  id: 58, title: 'Fermiones en una cuerda de Higgs', desc: 'Dirac 3D con masa compleja m₀·f(r)·(cos θ·β + sin θ·B₂), un par vórtice-antivórtice con devanado 1 o 2 a lo largo de z (m₀ = 0,6, ξ = 1,5). Calculado aparte en un corte de 24×24 con k_z fijo: el espectro por autocorrelación de un estado aleatorio en cada núcleo (4096 pasos), con el orden fijo y con el alternado. En 3D (24×24×96, orden fijo): un paquete sencillo en cada núcleo.',
  async run(ctx) {
    const rows = [], slice = async (n, kz, core, fixed, f0, f1) => withAuxAsync(auxScenario(24, 24, 1, 2, 0.6), async (u) => {
      u.set_dirac_slice(true); u.set_dirac_order(fixed); u.set_weyl_kz(kz); u.set_higgs_string(n, 0.6, 1.5);
      const p = u.higgs_string_core(core);
      u.start_spinor_autocorrelation(58 + core, p[0], p[1], 0, 4, false);
      await stepChunked(u, 4095, 256, frac => ctx.progress(f0 + (f1 - f0) * frac));
      return specPeaks(autoSpectrum(u), 0.1, 0.4);
    });
    const a = await slice(1, 0.1, 0, true, 0.00, 0.08), b = await slice(1, 0.1, 1, true, 0.08, 0.16), c = await slice(1, -0.1, 0, true, 0.16, 0.24), d = await slice(1, -0.1, 1, true, 0.24, 0.32);
    rows.push({ label: 'devanado 1, orden fijo, k_z = +0,1', pred: 'un pico: +0,085 ± 0,003 en el vórtice y −0,085 en el antivórtice (ref. ±0,0851)', meas: `[${a.map(x => fmt(x, 4)).join(', ')}] y [${b.map(x => fmt(x, 4)).join(', ')}]`, ok: a.length === 1 && b.length === 1 && Math.abs(a[0] - 0.085) < 0.003 && Math.abs(b[0] + 0.085) < 0.003 });
    rows.push({ label: 'k_z = −0,1', pred: 'los signos se invierten', meas: `[${c.map(x => fmt(x, 4)).join(', ')}] y [${d.map(x => fmt(x, 4)).join(', ')}]`, ok: c.length === 1 && d.length === 1 && c[0] < 0 && d[0] > 0 });
    // devanado 2: las dos ramas del vórtice salen casi degeneradas (un solo pico); se cuentan por
    // su peso espectral frente al de devanado 1 (fracción de la norma con 0,06 < ε < 0,11)
    const weight = async (n, f0, f1) => {
      let w = 0;
      for (let sd = 0; sd < 4; sd++) {
        w += await withAuxAsync(auxScenario(24, 24, 1, 2, 0.6), async (u) => {
          u.set_dirac_slice(true); u.set_dirac_order(true); u.set_weyl_kz(0.1); u.set_higgs_string(n, 0.6, 1.5);
          const p = u.higgs_string_core(0);
          u.start_spinor_autocorrelation(60 + sd, p[0], p[1], 0, 5, false);
          await stepChunked(u, 4095, 256, frac => ctx.progress(f0 + (f1 - f0) * (sd + frac) / 4));
          return u.autocorrelation_weight(0.06, 0.11) / 4;
        });
      }
      return w;
    };
    const w1 = await weight(1, 0.32, 0.36), w2 = await weight(2, 0.36, 0.40), e = await slice(2, 0.1, 0, true, 0.40, 0.44);
    rows.push({ label: 'devanado 2 (índice de Jackiw–Rossi)', pred: 'dos ramas por núcleo: más peso que con devanado 1 (ref. dos picos, +0,0804 y +0,0871)', meas: `pico${e.length > 1 ? 's' : ''} ${e.map(x => fmt(x, 4)).join(', ')}; peso ${fmt(w2 / w1, 2)} veces el de devanado 1`, ok: w2 / w1 > 1.5 && e.some(x => x > 0.06 && x < 0.11) });
    const f = await slice(1, 0, 0, false, 0.44, 0.48);
    rows.push({ label: 'orden alternado, k_z = 0', pred: 'estados de los dos signos dentro del hueco: la quiralidad desaparece (ref. ±0,021 y ±0,032)', meas: `[${f.map(x => fmt(x, 4)).join(', ')}]`, ok: f.some(x => x > 0) && f.some(x => x < 0) });
    const vs = [];
    for (const core of [0, 1]) {
      const u = scenarioUniverse('3d-24x24x96', 2); sliderSet('s-m', 0.6); u.set_dirac_order(true); u.set_higgs_string(1, 0.6, 1.5); S.stringOn = true;
      u.inject_string_packet(core, 48, 8, 2.5); const p = u.higgs_string_core(core);
      let last = 48, un = 48, frac = 0; const ts = [], zs = [];
      await ctx.run(50, 2, t => { const s = u.spinor_tube_stats(p[0], p[1], 5, 2); un += minImage(s[1] - last, 96); last = s[1]; if (t >= 20) { ts.push(t); zs.push(un); } frac = s[0] / u.spinor_norm(); ctx.progress(0.5 + 0.25 * (core + t / 50)); });
      vs.push([linFit(ts, zs).b, frac]);
    }
    rows.push({ label: '3D: la parte que se queda en el núcleo', pred: 'viaja a +0,83 en el vórtice y −0,83 en el antivórtice (± 0,03; ref. ±0,833)', meas: `${fmt(vs[0][0], 3)} y ${fmt(vs[1][0], 3)} (se queda el ${fmt(100 * vs[0][1], 0)} %; ref. 45–48 %)`, ok: Math.abs(vs[0][0] - 0.83) < 0.03 && Math.abs(vs[1][0] + 0.83) < 0.03 });
    return { id: 58, rows, note: 'Con un Higgs complejo, la masa de Yukawa tiene fase; en un vórtice (una cuerda en 3D) el fermión queda atrapado: |n| modos de energía cero por corte (Jackiw y Rossi, 1981) que se mueven a lo largo de la cuerda en un solo sentido (Callan y Harvey, 1985). Con el orden alternado, cada núcleo tiene ramas de las dos pendientes y se hibridan con un hueco: la cuerda deja de ser quiral, como el orden alternado del escenario Weyl. φ es un fondo fijo y el fermión no siente campo gauge (la cuerda "global"); la corriente de la cuerda superconductora de Witten y el flujo de anomalía son cuánticos. El paquete sencillo usa el espinor de α_z = ±1 sin calcular el modo, y el resto radia al volumen.' };
  }
});

addExperiment({
  id: 59, title: 'Cerrar la resonancia', desc: 'Un condensado de Dirac 3D cargado (m = 0,8, ω_p = 0,2, q = 1, s = 2). La dispersión del fotón de red frente a m + E(k), con κ = 1 y con κ = 0,1 (calculada aparte); en 12³, la explosión del campo con κ = 1 y la estabilidad con κ = 0,1 (3000 pasos, semilla de 10⁻⁷); y en 64×4×4 con κ = 0,1, una onda transversal E_y ∝ cos(2πx/64) de 10⁻⁴ sobre el condensado frente a la misma sin carga (2048 pasos).',
  async run(ctx) {
    const rows = [], mk = (grid, kappa, q, noise) => { const u = scenarioUniverse(grid, 2); sliderSet('s-m', 0.8); const ms = 1 / u.dirac_band_curvature(0); u.seed_dirac_condensate(0.04 * ms, 0, 0, noise, 59); u.set_field_substeps(2); u.set_em(2, q, kappa); return u; };
    const ks = Array.from({ length: 60 }, (_, i) => Math.PI * (i + 1) / 60), curves = [];
    let root1 = NaN, root01 = NaN;
    for (const kappa of [1, 0.1]) { const u = mk('3d-8x4x4', kappa, 1, 0); curves.push(ks.map(k => u.lattice_photon_omega(k, 0, 0))); if (kappa === 1) { root1 = u.dirac_photon_resonance_x(); curves.push(ks.map(k => 0.8 + u.spinor_dispersion(k, 0, 0))); } else root01 = u.dirac_photon_resonance_x(); }
    const wmax = (kappa) => 4 * Math.asin(Math.min(1, Math.sqrt(kappa) * Math.sqrt(3) / 2));
    rows.push({ label: 'el fotón de red llega a la banda negativa', pred: `κ = 1: se cruzan (fotón máximo ${fmt(wmax(1), 2)} > 2m = 1,6); κ = 0,1: no (${fmt(wmax(0.1), 2)} < 1,6)`, meas: `raíz de m + E(k) = ω_fotón(k) en x: ${fmt(root1, 3)} con κ = 1; ${Number.isNaN(root01) ? 'ninguna' : fmt(root01, 3)} con κ = 0,1`, ok: Number.isFinite(root1) && Number.isNaN(root01) });
    const u1 = mk('3d-12', 1, 1, 1e-7); u1.step(); const e1 = u1.em_energy(); let tx = 0;
    await ctx.run(300, 8, d => { if (!tx && u1.em_energy() > 1e4 * e1) tx = d; ctx.progress(0.1 * d / 300, 'κ = 1'); });
    const u2 = mk('3d-12', 0.1, 1, 1e-7); u2.step(); const e2 = u2.em_energy(); let emx = e2;
    await ctx.run(3000, 64, d => { emx = Math.max(emx, u2.em_energy()); ctx.progress(0.1 + 0.4 * d / 3000, 'κ = 0,1'); });
    rows.push({ label: 'κ = 1 (12³): el campo explota', pred: '×10⁴ antes del paso 200 (ref. 107 en 12³ con ω_p = 0,1; 59 en 16³)', meas: tx ? `paso ${tx}` : 'no', ok: tx > 0 && tx < 200 });
    rows.push({ label: 'κ = 0,1 (12³): estable', pred: 'la energía del campo no crece más de 10 veces en 3000 pasos (ref. 3,4·10⁻¹³ → 2,7·10⁻¹³)', meas: `${e2.toExponential(2)} → máx. ${emx.toExponential(2)}`, ok: emx < 10 * e2 });
    const peaksOf = async (q, f0) => {
      const u = mk('3d-64x4x4', 0.1, q, 0); u.add_transverse_wave(1, 1, 1e-4);
      const ys = []; await ctx.run(2048, 64, d => { ys.push(u.field_mode_x(1, 1)); ctx.progress(f0 + 0.25 * d / 2048, q ? 'onda sobre el condensado' : 'onda sin carga'); });
      const ws = Array.from({ length: 1500 }, (_, i) => 0.005 + 0.5 * i / 1500);
      return windowedPowerPeaks(ys, ws, false, async () => { ctx.progress(f0 + 0.25); await nextFrame(); });
    };
    const pc = await peaksOf(1, 0.5), p0 = await peaksOf(0, 0.75);
    const uref = mk('3d-8x4x4', 0.1, 1, 0), wph = uref.lattice_photon_omega(2 * Math.PI / 64, 0, 0);
    rows.push({ label: 'onda transversal sin carga (k = 0,098)', pred: `el fotón de red: ${fmt(wph, 4)} (ref. 0,031)`, meas: p0.map(w => fmt(w, 4)).join(', '), ok: p0.length >= 1 && Math.abs(p0[0] / wph - 1) < 0.05 });
    rows.push({ label: 'la misma sobre el condensado', pred: 'el fotón adquiere masa: ~√(ω_p² + ω_fotón²) ≈ 0,2, partido en dos ramas por el efecto Hall (ref. 0,187 y 0,224)', meas: pc.map(w => fmt(w, 4)).join(', '), ok: pc.length >= 1 && pc.every(w => w > 0.15 && w < 0.26) });
    return {
      id: 59, rows, note: 'La resonancia ε₀ − ε_b(−k) = ω_fotón(k) solo desaparece si ningún fotón de la red alcanza la banda negativa. Con fotones lentos (κ = 0,1, c_γ ≈ 0,32·c) el condensado de Dirac es estable y el fotón transversal adquiere masa (el mecanismo de Anderson–Higgs de un plasma, no el bosón de Higgs, que es un campo aparte en §2.12). El precio es c_γ < c. Con la caminata de Grover no hay arreglo: su banda negativa llega a todas las cuasi-energías, así que siempre hay resonancia (experimento 37). El desdoblamiento en dos ramas es el efecto Hall anómalo del condensado polarizado en espín (experimento 67).',
      plot: { xlabel: 'k_x', ylabel: 'ω', series: [{ x: ks, y: curves[0], label: 'fotón, κ = 1' }, { x: ks, y: curves[1], label: 'm + E(k)', color: '#3fb950' }, { x: ks, y: curves[2], label: 'fotón, κ = 0,1', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 62, title: 'Desviación de la luz', desc: 'Escenario luz en 700×400 (θ₀ = 0,3): una masa con n = 1 + 2GM/√(r² + 16) en (250, 130), GM = 2, y paquetes proyectados (σ_x = 10, σ_y = 20, q = 0,4) que pasan a b = 50, 70 y 100; GM = 1 a b = 70; y el control en el medio uniforme, 230 rondas. La desviación menos el control frente a la integral eikonal de ∂_y ln n sobre el tramo recorrido.',
  async run(ctx) {
    const rows = [], runs = [[2, 50], [2, 70], [2, 100], [1, 70]], trajs = [];
    const trace = async (gm, b, f0) => { const u = scenarioUniverse('2d-700x400x1', 4); u.set_light_index(gm, 250, 130, 4); u.inject_light_packet(40, 130 + b, 10, 20, 0.4); const tr = [[u.light_centroid(0), u.light_centroid(1)]]; await ctx.run(230, 4, d => { tr.push([u.light_centroid(0), u.light_centroid(1)]); S.lightTraj = tr; ctx.progress(f0 + d / 230 / 9); }); return tr; };
    const head = (tr, a, b) => Math.atan2(tr[b][1] - tr[a][1], tr[b][0] - tr[a][0]);
    const ctls = {};
    for (const b of [50, 70, 100]) ctls[b] = null;
    let j = 0; const out = [];
    for (const [gm, b] of runs) {
      if (!ctls[b]) { ctls[b] = await trace(0, b, j / 9); j++; }
      const tr = await trace(gm, b, j / 9); j++; const ctl = ctls[b];
      const defl = (head(tr, 220, 230) - head(tr, 0, 10)) - (head(ctl, 220, 230) - head(ctl, 0, 10));
      let eik = 0; const path = tr.map((p, i) => [p[0], p[1] - (ctl[i][1] - ctl[0][1])]);
      for (let r = 0; r < 230; r++) { const x = (path[r][0] + path[r + 1][0]) / 2, y = (path[r][1] + path[r + 1][1]) / 2, ds = Math.hypot(path[r + 1][0] - path[r][0], path[r + 1][1] - path[r][1]); const dx = x - 250, dy = y - 130, rho = Math.sqrt(dx * dx + dy * dy + 16); eik += (-2 * gm * dy / rho ** 3) / (1 + 2 * gm / rho) * ds; }
      out.push({ gm, b, defl, eik, full: -4 * gm * b / (b * b + 16) }); trajs.push(tr);
    }
    for (const o of out) {
      const close = o.b < 60;
      rows.push({ label: `GM = ${o.gm}, b = ${o.b}`, pred: close ? `hacia la masa (con b = 50 el paquete, de σ_y = 20 y con la deriva del cono hacia la masa, cruza la zona del núcleo: un solo rayo no lo describe; integral eikonal ${fmt(o.eik, 3)}; ref. 0,97)` : `hacia la masa; integral eikonal ${fmt(o.eik, 3)} (± 30 %); ángulo completo de campo débil ${fmt(o.full, 3)}`, meas: `${fmt(o.defl, 4)} rad (${fmt(o.defl / o.eik, 2)} de la integral)`, ok: close ? (o.defl < 0 ? null : false) : o.defl < 0 && o.defl / o.eik > 0.7 && o.defl / o.eik < 1.3 });
    }
    rows.push({ label: 'proporcional a GM (b = 70)', pred: '×2 al duplicar GM (ref. ×2,3)', meas: `×${fmt(out[1].defl / out[3].defl, 2)}`, ok: out[1].defl / out[3].defl > 1.5 && out[1].defl / out[3].defl < 2.7 });
    return {
      id: 62, rows, note: 'Con la parte espacial de la métrica de Schwarzschild (en coordenadas isótropas, n ≈ 1 + 2GM/r), la luz se desvía hacia la masa en la cantidad de la óptica geométrica: el ángulo completo 4GM/b es el doble del newtoniano. Con la métrica conforme de Nordström (experimentos 49 y 50) no se desvía nada. Esa diferencia es la que midió el eclipse de 1919 y descartó a Nordström. Una caja finita no ve el ángulo completo, así que se compara con la integral eikonal sobre el tramo recorrido (sin la deriva transversal propia del cono, que es un artefacto de la red); el ±25 % viene de que el paquete es ancho y sigue ensanchándose. Es la propagación de la luz en una métrica dada: no se resuelven las ecuaciones de Einstein.',
      plot: { xlabel: 'x', ylabel: 'y (trayectorias)', series: trajs.map((t, i) => ({ x: t.map(p => p[0]), y: t.map(p => p[1]), label: `GM = ${runs[i][0]}, b = ${runs[i][1]}`, color: ['#6cb6ff', '#f0883e', '#3fb950', '#d2a8ff'][i] })).concat(Object.values(ctls).map(t => ({ x: t.map(p => p[0]), y: t.map(p => p[1]), color: '#8b95a7', dash: true }))) }
    };
  }
});

addExperiment({
  id: 66, title: 'Quarks en un monopolo', desc: "Un quark isoespinor (Dirac 3D con SU(2), orden fijo) en el fondo estático de un par monopolo-antimonopolo de 't Hooft–Polyakov a d = 12 (24³, núcleo de 2 celdas): los enlaces giran φ̂(r) en φ̂(r + â) y la masa de Yukawa es G·φ^a·(β ⊗ τ^a) con G·v = 0,6. Espectro por autocorrelación (4096 pasos) de un estado aleatorio en el núcleo de cada polo (r < 2) y en el vacío lejano. Tarda un par de minutos.",
  async run(ctx) {
    const rows = [], specs = []; let j = 0;
    for (const [lab, p] of [['polo en z = 18', [12, 12, 18]], ['polo en z = 6', [12, 12, 6]], ['vacío lejano', [0, 0, 12]]]) {
      const u = scenarioUniverse('3d-24', 2); u.set_dirac_colour(2); u.set_dirac_order(true); u.set_monopole_background(12, 0.6, 2);
      u.start_spinor_autocorrelation(66 + j, p[0], p[1], p[2], 2, false);
      await ctx.run(4095, 32, d => ctx.progress((j + d / 4095) / 3, lab));
      const w = u.autocorrelation_spectrum_fraction(-0.1, 0.1), w24 = u.autocorrelation_spectrum_fraction(-0.24, 0.24), sp = autoSpectrum(u), pk = specPeaks(sp, 0.02, 0.3);
      specs.push({ lab, w, w24, pk, sp }); j++;
    }
    for (const s of specs.slice(0, 2)) rows.push({ label: `${s.lab}: peso espectral con |ε| < 0,1`, pred: '> 1 % (ref. 3–4 %), con picos en ±0,02–0,03 y estados ligados en ±0,10 y ±0,18', meas: `${fmt(100 * s.w, 2)} %; picos ${s.pk.filter(x => Math.abs(x) < 0.21).map(x => fmt(x, 3)).join(', ')}`, ok: s.w > 0.01 });
    const v = specs[2];
    rows.push({ label: 'vacío lejano', pred: 'nada por debajo de 0,24: peso < 0,5 % (ref. 0,1 %)', meas: `${fmt(100 * v.w24, 3)} % con |ε| < 0,24`, ok: v.w24 < 0.005 });
    const sel = (sp) => { const x = [], y = []; for (let i = 0; i < sp.length; i += 2) if (Math.abs(sp[i]) < 0.4) { x.push(sp[i]); y.push(Math.log10(Math.max(sp[i + 1], 1e-30))); } return { x, y }; };
    const a = sel(specs[0].sp), b = sel(specs[2].sp);
    return {
      id: 66, rows, note: 'Un fermión con una masa de Yukawa en el campo de un monopolo tiene un modo de energía cero en su núcleo: el modo de Jackiw y Rebbi (1976), aquí desdoblado por el efecto túnel entre los dos polos. Su carga ½ y la catálisis de procesos que violan el número bariónico (Rubakov, Callan) necesitan cuantizar el campo: aquí no están. El peso espectral es la fracción de ∫S(ω) del espectro por autocorrelación de §2.10.',
      plot: { xlabel: 'ω', ylabel: 'log₁₀ S(ω)', series: [{ x: a.x, y: a.y, label: 'núcleo de un polo' }, { x: b.x, y: b.y, label: 'vacío lejano', color: '#8b95a7' }] }
    };
  }
});

addExperiment({
  id: 67, title: 'El condensado de Dirac estable', desc: 'Condensado de Dirac 3D con fotones lentos (κ = 0,1, s = 2, m = 0,8). Meissner: 64×4×4, ω_p = 0,1 (λ_L = 3,16), dos láminas de corriente ±10⁻⁴ en x = 16 y 48 encendidas en 1200 pasos, B_z promediado entre los pasos 1800 y 2400, frente a la ecuación de London en la red (y sin acoplamiento, q = 0). Efecto Hall anómalo: 16×4×4, ω_p = 0,2, un E_y uniforme de 10⁻⁴ y 2048 pasos, con el espín a lo largo de z y de y.',
  async run(ctx) {
    const rows = [], prof = {};
    for (const [j, q] of [1, 0].entries()) {
      const u = scenarioUniverse('3d-64x4x4', 2); sliderSet('s-m', 0.8); const ms = 1 / u.dirac_band_curvature(0); u.seed_dirac_condensate(0.01 * ms, 0, 0, 0, 0); u.set_field_substeps(2); u.set_em(2, q, 0.1);
      for (let y = 0; y < 4; y++) for (let z = 0; z < 4; z++) { u.add_static_current(16, y, z, 1, 1e-4); u.add_static_current(48, y, z, 1, -1e-4); }
      u.set_current_ramp(1200); const acc = new Array(64).fill(0); let n = 0;
      await ctx.run(2400, 64, d => { if (d > 1800) { for (let x = 0; x < 64; x++) acc[x] += u.plaquette_field(x, 1, 1, 0, 1); n++; } ctx.progress((j + d / 2400) / 4, q ? 'Meissner' : 'sin acoplamiento'); });
      prof[q] = acc.map(v => v / n);
    }
    // ecuación de London en la red: (κ·(2 − 2cos k) + ω_p²)·A_y(k) = J_y(k), B_z = A_y(x + 1) − A_y(x)
    const london = (w2) => { const ay = new Array(64).fill(0); for (let x = 0; x < 64; x++) { let s = 0; for (let j = 1; j < 64; j++) { const k = 2 * Math.PI * j / 64; const jr = 1e-4 * (Math.cos(k * 16) - Math.cos(k * 48)), ji = -1e-4 * (Math.sin(k * 16) - Math.sin(k * 48)); s += (jr * Math.cos(k * x) - ji * Math.sin(k * x)) / (0.1 * (2 - 2 * Math.cos(k)) + w2); } ay[x] = s / 64; } return ay.map((a, x) => ay[(x + 1) % 64] - a); };
    const L = london(0.01), dists = [1, 3, 6, 16], m = dists.map(d => prof[1][16 + d]), p = dists.map(d => L[16 + d]);
    rows.push({ label: 'B_z a 1, 3, 6 y 16 celdas de la lámina (×10⁻⁵)', pred: `London en la red: ${p.map(v => fmt(v * 1e5, 1)).join(', ')} (al 10–25 %; ref. medida −35,4, −19,3, −5,8 y −0,81)`, meas: m.map(v => fmt(v * 1e5, 1)).join(', '), ok: m.every((v, i) => v / p[i] > 0.7 && v / p[i] < 1.35) });
    rows.push({ label: 'sin acoplamiento (q = 0)', pred: 'B uniforme entre las láminas: −50·10⁻⁵', meas: `${fmt(prof[0][32] * 1e5, 2)}·10⁻⁵`, ok: Math.abs(prof[0][32] / -5e-4 - 1) < 0.02 });
    const hall = [];
    for (const [j, sp] of [[0, 0, 1], [0, 1, 0]].entries()) {
      const u = scenarioUniverse('3d-16x4x4', 2); sliderSet('s-m', 0.8); u.set_packet_spin(sp[0], sp[1], sp[2]); const ms = 1 / u.dirac_band_curvature(0); u.seed_dirac_condensate(0.04 * ms, 0, 0, 0, 0); u.set_field_substeps(2); u.set_em(2, 1, 0.1); u.set_uniform_electric_field(0, 1e-4, 0);
      const ys = []; await ctx.run(2048, 64, d => { ys.push(u.field_mean(1)); ctx.progress((2 + j + d / 2048) / 4, 'efecto Hall'); });
      const ws = Array.from({ length: 1200 }, (_, i) => 0.1 + 0.25 * i / 1200);
      hall.push(await windowedPowerPeaks(ys, ws, true, async () => { ctx.progress((3 + j) / 4, 'efecto Hall'); await nextFrame(); }));
    }
    rows.push({ label: 'espín a lo largo de z (perpendicular a E)', pred: 'dos picos separados σ_H ≈ 0,042 ± 0,005 (ref. 0,1837 y 0,2255)', meas: hall[0].map(w => fmt(w, 4)).join(', '), ok: hall[0].length === 2 && Math.abs(hall[0][1] - hall[0][0] - 0.042) < 0.005 });
    rows.push({ label: 'espín a lo largo de y (paralelo a E)', pred: 'un solo pico en 0,2025 ± 0,003', meas: hall[1].map(w => fmt(w, 4)).join(', '), ok: hall[1].length === 1 && Math.abs(hall[1][0] - 0.2025) < 0.003 });
    return {
      id: 67, rows, note: 'Con fotones lentos el condensado cargado es estable y se comporta como un superconductor clásico: expulsa el campo magnético con la longitud de London λ_L = c_γ/ω_p (Meissner). Un vórtice con flujo cuantizado necesitaría la rigidez de la amplitud que da un Higgs, que la caminata lineal no tiene (§3.16). El modo uniforme del campo se parte en dos con el espín perpendicular a E: es la respuesta girotrópica de un medio polarizado con curvatura de Berry, una conductividad Hall anómala σ_H = ω_p²·m*·Ω.',
      plot: { xlabel: 'x', ylabel: 'B_z', series: [{ x: prof[1].map((_, i) => i), y: prof[1], label: 'condensado (q = 1)' }, { x: L.map((_, i) => i), y: L, label: 'London en la red', color: '#3fb950', dash: true }, { x: prof[0].map((_, i) => i), y: prof[0], label: 'sin acoplamiento', color: '#8b95a7' }] }
    };
  }
});

addExperiment({
  id: 74, title: 'Bombeo E ∥ B', desc: 'Escenario Weyl en 2D con k_z fijo (orden fijo), celda de 12×12 con 2 cuantos de flujo: la rama adiabática exacta (diagonalizando el operador del corte de k_z = 0,05 a π/2 y siguiendo el autovector por máximo solapamiento) y el estado de la rama quiral en k_z = 0,05 empujado con k_z(t) = k₀ + q·E·t, a 5·10⁻⁴ y a 10⁻⁴ por paso. Velocidad y cuasi-energía frente a la rama. La rama exacta tarda medio minuto.',
  async run(ctx) {
    const u = scenarioUniverse('2d-12x12x1', 3); u.set_weyl_variant(0); u.set_em(1, 1, 0.5); u.set_uniform_magnetic_field(2); const qb = u.uniform_field_b(2);
    ctx.progress(0.02, 'diagonalizando el operador del corte en cada k_z…'); await nextFrame();
    const br = await runInWorker('weyl_adiabatic_branch_2d', [12, 12, 0, 2, 0.05, Math.PI / 2, 0.05, 0.05]);
    const bk = [], be = []; for (let i = 0; i < br.length; i += 3) { bk.push(br[i]); be.push(br[i + 1]); }
    ctx.progress(0.6, 'bombeo rápido'); await nextFrame();
    const fast = await runInWorker('weyl_pump_run_2d', [12, 12, 0, 2, 0.05, 5e-4, 3000, 50]);
    ctx.progress(0.75, 'bombeo lento'); await nextFrame();
    const slow = await runInWorker('weyl_pump_run_2d', [12, 12, 0, 2, 0.05, 1e-4, 15200, 200]);
    const tri = (r) => { const k = [], e = [], s = []; for (let i = 0; i < r.length; i += 3) { k.push(r[i]); e.push(r[i + 1]); s.push(r[i + 2]); } return { k, e, s }; };
    const F = tri(fast), Sl = tri(slow);
    let top = 0, ktop = 0; be.forEach((e, i) => { if (e > top) { top = e; ktop = bk[i]; } });
    const end = be[be.length - 1], sEnd = Sl.e[Sl.e.length - 1], fEnd = F.e[F.e.length - 1];
    const flipIdx = Sl.s.findIndex((x, i) => i > 2 && x < 0);
    const flip = flipIdx >= 0 ? Sl.k[flipIdx] : NaN;
    return {
      id: 74, rows: [
        { label: 'rama adiabática exacta: la cima', pred: 'sube con pendiente ~1 hasta el máximo de la banda del nivel cero (ref. ε = 0,751 en k_z ≈ 0,8)', meas: `ε = ${fmt(top, 3)} en k_z = ${fmt(ktop, 3)}`, ok: top > 0.6 && ktop > 0.6 && ktop < 1.0 },
        { label: 'rama adiabática exacta en k_z = π/2', pred: `acaba en el nivel n = 1 del doblador, √(2q·B) = ${fmt(Math.sqrt(2 * qb), 3)}, no en su rama quiral (ε = 0)`, meas: fmt(end, 4), ok: Math.abs(end / Math.sqrt(2 * qb) - 1) < 0.05 },
        { label: 'barrido lento (10⁻⁴ por paso)', pred: 'sigue la rama: velocidad +0,98 que cambia de signo en la cima, y ε final cerca de la rama', meas: `cambio de signo en k_z = ${fmt(flip, 3)}; ε final ${fmt(sEnd, 3)} (rama ${fmt(end, 3)})`, ok: Math.abs(sEnd - end) < 0.05 && flip > 0.7 && flip < 0.95 },
        { label: 'barrido rápido (5·10⁻⁴ por paso)', pred: 'pasada la cima se queda atrás (ref. ε estancada en ~0,6)', meas: `ε final ${fmt(fEnd, 3)}`, ok: fEnd > end + 0.02 },
      ], note: 'Con E ∥ B, el momento k_z crece a ritmo q·E y el estado de la rama quiral avanza por ella: es el contenido de una partícula de la anomalía quiral (el flujo espectral). En esta caminata la rama no lleva al doblador: pasada la cima se cruza con otro nivel sin mezclarse y baja hasta el nivel n = 1 del doblador. Cómo se conectan las ramas por encima de la cima depende de la red. La anomalía (pares creados del mar) es cuántica. La celda es de 12×12 en lugar de 16×16 para que la rama exacta (una diagonalización por punto) quepa en el navegador.',
      plot: { xlabel: 'k_z', ylabel: 'ε', series: [{ x: bk, y: be, label: 'rama adiabática exacta', color: '#8b95a7' }, { x: Sl.k, y: Sl.e, label: 'barrido lento', color: '#3fb950' }, { x: F.k, y: F.e, label: 'barrido rápido', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 75, title: 'Kaplan en 4+1D', desc: 'Escenario 5: tira de L_s = 64 en la quinta dirección con m₀ = 0,3 y paredes en 16 y 48 (orden fijo). Para k a lo largo de x, y y z (|k| = 0,1) y de la diagonal (0,06·(1, 1, 1)): el espectro por autocorrelación (2048 pasos) y los autoestados de la tira con su ⟨γ⁵⟩ y su helicidad. Después, un paquete en cada pared (σ = 4, 200 pasos).',
  async run(ctx) {
    const rows = [], u = scenarioUniverse('2d-128', 5), pk = [];
    for (const [j, k] of [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1], [0.06, 0.06, 0.06]].entries()) {
      u.set_scenario_kaplan(64, 0.3, k[0], k[1], k[2], true); const kn = Math.hypot(...k), want = Math.cos(0.3) * kn;
      u.kaplan_start_autocorrelation(75 + j);
      await stepChunked(u, 2047, 256, frac => ctx.progress((j + frac) / 6));
      const sp = Array.from(u.kaplan_autocorrelation_spectrum()); const pks = specPeaks(sp, 0.01, 0.3);
      const modes = u.kaplan_spectrum(0.2), m = []; for (let i = 0; i < modes.length; i += 5) m.push(modes.slice(i, i + 5));
      const A = m.filter(x => x[1] === 0), B = m.filter(x => x[1] === 1), pa = A.find(x => x[0] > 0), pb = B.find(x => x[0] > 0);
      const lab = j === 3 ? 'diagonal' : ['x', 'y', 'z'][j];
      rows.push({ label: `k a lo largo de ${lab}: ramas`, pred: `±cos m₀·|k| = ±${fmt(want, 4)}${j === 3 ? ' (anisotropía de §2.16: ref. 0,975 y 0,935 de pendiente)' : ' ± 0,002'}`, meas: `picos ${pks.filter(x => Math.abs(x) < 0.2).map(x => fmt(x, 4)).join(', ')}; autoestados ${A.concat(B).map(x => fmt(x[0], 4)).join(', ')}`, ok: j === 3 ? null : A.concat(B).every(x => Math.abs(Math.abs(x[0]) - want) < 0.002) && A.length === 2 && B.length === 2 });
      if (j < 3) {
        const hasP = pa && pb && pa.length >= 4 && pb.length >= 4;
        rows.push({
          label: `k a lo largo de ${lab}: quiralidad`,
          pred: 'pared A: ⟨γ⁵⟩ = −0,955 y helicidad −1 (levógiro); pared B: +0,955 y +1 (dextrógiro)',
          meas: hasP ? `A: ${fmt(pa[2], 3)} y ${fmt(pa[3], 3)}; B: ${fmt(pb[2], 3)} y ${fmt(pb[3], 3)}` : 'sin modo positivo encontrado',
          ok: Boolean(hasP && Math.abs(pa[2] + 0.955) < 0.01 && Math.abs(pb[2] - 0.955) < 0.01 && Math.abs(pa[3] + 1) < 0.01 && Math.abs(pb[3] - 1) < 0.01),
        });
      }
      ctx.progress((j + 1) / 6); await nextFrame();
    }
    const pw = [];
    for (const wall of [0, 1]) {
      u.set_scenario_kaplan(64, 0.3, 0.1, 0, 0, true); u.inject_kaplan_packet(wall, 4);
      await ctx.run(200, 10, d => ctx.progress((4 + wall + d / 200) / 6, `paquete en la pared ${wall ? 'B' : 'A'}`));
      pw.push([u.kaplan_chirality(wall), u.kaplan_wall_fraction(wall)]);
    }
    rows.push({ label: 'paquete en cada pared (200 pasos)', pred: 'se queda en su pared con su quiralidad: ⟨γ⁵⟩ ≈ −0,96 en A y +0,96 en B', meas: `A: ${fmt(pw[0][0], 3)} (norma ${fmt(pw[0][1], 3)}); B: ${fmt(pw[1][0], 3)} (norma ${fmt(pw[1][1], 3)})`, ok: pw[0][0] < -0.9 && pw[1][0] > 0.9 && pw[0][1] > 0.8 && pw[1][1] > 0.8 });
    return { id: 75, rows, note: 'Kaplan (1992): un fermión de Dirac en 4+1D con una pared de dominio en la quinta dirección atrapa un fermión quiral de 3+1D, como la pared de §2.13 con una dimensión más. Cada pared tiene un Weyl de quiralidad opuesta, así que Nielsen–Ninomiya se cumple: el doblador está en la otra pared. ⟨γ⁵⟩ = ±cos m₀ y no ±1 porque el modo de la red no es un autoestado exacto de γ⁵; la helicidad sí es ±1. No es una simulación 4D: solo hay un k físico (§2.20), y la anomalía y el flujo de carga desde el volumen hacia la pared (Callan y Harvey) son cuánticos.' };
  }
});

addExperiment({
  id: 77, title: 'Corrimiento al rojo y onda gravitacional', desc: 'Escenario luz con métricas uniformes que dependen del tiempo. Expansión: 512², cos θ(t) = c₀/a(t), a(t) = (1 + t/t₁)^(2/3) de 1 a 2 en 200 rondas; la frecuencia de la componente de Fourier central (proyectada sobre el autovector instantáneo) frente a la energía de banda y a 1/a. Onda gravitacional: h(t) = 0,05·sin(2πt/120); dos paquetes (q = 0,3), uno a lo largo de x y otro de y, con sus controles sin onda, 120 rondas.',
  async run(ctx) {
    const rows = [], u = scenarioUniverse('2d-512', 4); u.inject_light_packet(256, 256, 16, 16, 0.3); u.set_light_metric_t(1, 2, 200 / (2 ** 1.5 - 1));
    const dk = 2 * Math.PI / 512, kx = Math.PI / 2 + Math.round(0.3 / dk) * dk, ky = Math.PI / 2;
    let last = u.light_mode_phase(kx, ky); const ts = [], om = [], band = [], aw = [];
    await ctx.run(200, 4, d => { const p = u.light_mode_phase(kx, ky), w = -wrapAngle(p - last); last = p; const t = d - 0.5, a = Math.min(2, (1 + t / (200 / (2 ** 1.5 - 1))) ** (2 / 3)); ts.push(d); om.push(w); band.push(u.light_band_energy(kx, ky, t)); aw.push(a * w); ctx.progress(0.5 * d / 200, 'expansión'); });
    const n = om.length - 1, up = u.light_upper_weight();
    rows.push({ label: 'frecuencia con a = 2', pred: `la energía de banda instantánea ${fmt(band[n], 5)} ± 1 % (ref. 0,27882 frente a 0,27822)`, meas: fmt(om[n], 5), ok: Math.abs(om[n] / band[n] - 1) < 0.01 });
    rows.push({ label: 'a·ω mientras a se duplica', pred: 'constante (1 + z = a_ahora/a_emisión) a ± 1 % (ref. 0,8 %, la dispersión de la red con q = 0,3)', meas: `${fmt(aw[0], 5)} → ${fmt(aw[n], 5)} (${fmt(100 * (aw[n] / aw[0] - 1), 2)} %)`, ok: Math.abs(aw[n] / aw[0] - 1) < 0.01 });
    rows.push({ label: 'evolución adiabática', pred: 'peso en la banda superior > 0,999 (ref. 0,99999)', meas: fmt(up, 6), ok: up > 0.999 });
    const run = async (alongY, h0, f0) => { const v = scenarioUniverse('2d-256', 4); if (alongY) v.inject_light_packet_y(128, 128, 16, 0.3); else v.inject_light_packet(128, 128, 16, 16, 0.3); v.set_light_metric_t(2, h0, 120); const a = alongY ? 1 : 0, p0 = v.light_centroid(a), tr = [0]; await ctx.run(120, 4, d => { tr.push(v.light_centroid(a) - p0); ctx.progress(f0 + 0.125 * d / 120, 'onda gravitacional'); }); return tr; };
    const X = await run(false, 0.05, 0.5), X0 = await run(false, 0, 0.625), Y = await run(true, 0.05, 0.75), Y0 = await run(true, 0, 0.875);
    const D = X.map((x, i) => (x - X0[i]) - (Y[i] - Y0[i]));
    // predicción: integral de la diferencia de velocidades de grupo de la banda (por ronda) menos la del control
    const gv = (thx, thy, k, ax) => { const h = 1e-5, kp = k.slice(), km = k.slice(); kp[ax] += h; km[ax] -= h; return (S.u.light_band_energy_th(thx, thy, kp[0], kp[1]) - S.u.light_band_energy_th(thx, thy, km[0], km[1])) / (2 * h); };
    const c0 = Math.cos(0.3), kxv = [Math.PI / 2 + 0.3, Math.PI / 2], kyv = [Math.PI / 2, Math.PI / 2 + 0.3], vx0 = gv(0.3, 0.3, kxv, 0), vy0 = gv(0.3, 0.3, kyv, 1);
    const pred = [0]; let acc = 0;
    for (let r = 0; r < 120; r++) { const h = 0.05 * Math.sin(2 * Math.PI * (r + 0.5) / 120), tx = Math.acos(c0 / Math.sqrt(1 + h)), ty = Math.acos(c0 / Math.sqrt(1 - h)); acc += (gv(tx, ty, kxv, 0) - vx0) - (gv(tx, ty, kyv, 1) - vy0); pred.push(acc); }
    rows.push({ label: 'diferencia de recorridos (rondas 30, 60, 90, 120)', pred: `integral de las velocidades de banda: ${[30, 60, 90, 120].map(t => fmt(pred[t], 2)).join(', ')} ± 10 % (ref. −2,06, −4,12, −2,06 y 0,01)`, meas: [30, 60, 90, 120].map(t => fmt(D[t], 2)).join(', '), ok: Math.abs(D[60] / pred[60] - 1) < 0.1 && Math.abs(D[120]) < 0.3 });
    rows.push({ label: 'primer orden del continuo en la ronda 60', pred: `−2c₀·∫h dt = ${fmt(-2 * c0 * 0.05 * 120 / Math.PI, 2)} (la red añade ~13 %)`, meas: fmt(D[60], 2), ok: null });
    return {
      id: 77, rows, note: 'Con θ uniforme y variable en el tiempo, la construcción es exacta en cada ronda. En un universo en expansión, ds² = dt² − a(t)²·dx², el momento comóvil se conserva y la frecuencia de la luz cae como 1/a: el corrimiento al rojo cosmológico. Una onda gravitacional de fondo en el gauge TT, (1 + h)·dx² + (1 − h)·dy², alarga un brazo y acorta el otro: la diferencia entre lo que recorren dos paquetes perpendiculares oscila como −c·∫h dt, el principio de LIGO. Son métricas dadas: no se resuelven las ecuaciones de Einstein.',
      plot: { xlabel: 'ronda', ylabel: 'diferencia de recorridos (celdas)', series: [{ x: D.map((_, i) => i), y: D, label: 'medida' }, { x: pred.map((_, i) => i), y: pred, label: 'velocidades de banda', color: '#8b95a7', dash: true }] }
    };
  }
});
}
