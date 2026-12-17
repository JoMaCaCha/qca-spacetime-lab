// Solitons, conservation laws, collisions, and gravity (Exps 1–12, 71, 72, 76, 79, 80).

import {
  withAux,
  withAuxAsync,
  linFit,
  quadFit,
  sinFit,
  minImage,
  wrapAngle,
  fmt,
  e3,
  pct,
} from '../utils.js';

export function registerSolitonsGravity(api, helpers) {
  const {
    S,
    addExperiment,
    sliderSet,
    f64view,
    setGravUI,
    yieldFrame: nextFrame,
  } = api;
  const { tracker, auxUniverse, MS2, MS3 } = helpers;

addExperiment({
  id: 1, title: 'Umbral de existencia', desc: 'Dos paquetes en reposo (σ = 3), de norma 50 y 300, en 128². Se espera que el primero se disperse y el segundo forme un solitón (§3.3).',
  async run(ctx) {
    const u = ctx.universe('2d-128');
    u.inject_energy_blob(36, 64, 0, 6, 50); u.inject_energy_blob(92, 64, 0, 6, 300);
    await ctx.run(1000, 10, (d) => ctx.progress(d / 1000));
    const p50 = u.max_density_in_sphere(36, 64, 0, 20), p300 = u.max_density_in_sphere(92, 64, 0, 20);
    const n = u.analyze_solitons();
    return {
      id: 1, rows: [
        { label: 'pico, norma 50', pred: '< 0,1 (se dispersa; ref. 0,04)', meas: fmt(p50, 3), ok: p50 < 0.1 },
        { label: 'pico, norma 300', pred: '> 1,5 (solitón; ref. 2,9)', meas: fmt(p300, 3), ok: p300 > 1.5 },
        { label: 'solitones detectados', pred: '≥ 1', meas: n, ok: n >= 1 },
      ], note: 'La "masa mínima": por debajo de una norma umbral la dispersión gana a la auto-atracción.'
    };
  }
});

addExperiment({
  id: 2, title: 'Momento → velocidad', desc: 'Paquetes de norma 300 con k = 0,1, 0,2 y 0,3 (256², filas separadas 80 celdas). Se mide v entre los pasos 200 y 800 y se compara con k/m*.',
  async run(ctx) {
    const u = ctx.universe('2d-256'); const ks = [0.1, 0.2, 0.3], ys = [48, 128, 208];
    ks.forEach((k, i) => u.inject_wavepacket(40, ys[i], 0, 6, 300, k, 0, 0, 0));
    const tr = ys.map(y => tracker(u, 40, y, 0, 12)); const data = ks.map(() => ({ t: [], x: [] }));
    await ctx.run(800, 8, (d) => { tr.forEach((t, i) => { t.update(); if (d >= 200 && d % 10 === 0) { data[i].t.push(d); data[i].x.push(t.un[0]); } }); ctx.progress(d / 800); });
    const ms = u.effective_mass();
    const rows = ks.map((k, i) => { const v = linFit(data[i].t, data[i].x).b, r = v * ms / k; return { label: `k = ${k}: v·m*/k`, pred: '0,85–1,05 (ref. 0,94)', meas: `${fmt(r, 3)} (v = ${fmt(v, 4)})`, ok: r > 0.85 && r < 1.05 }; });
    return {
      id: 2, rows, note: `m* = ${fmt(ms, 3)} = 2·tan m. El solitón se mueve como una partícula de masa efectiva ≈ m*/0,94 por unidad de norma.`,
      plot: { xlabel: 'paso', ylabel: 'x (sin envolver)', series: data.map((d, i) => ({ x: d.t, y: d.x, color: ['#6cb6ff', '#c3e88d', '#f0883e'][i], label: `k = ${ks[i]}` })) }
    };
  }
});

addExperiment({
  id: 3, title: 'Inercia en una trampa armónica', desc: 'Solitón de norma 300 en V = ½κr² (κ = 10⁻⁴), relajado 300 pasos y desplazado 10 celdas. Se mide Ω frente a √(κ/m*) y la masa inercial κ/Ω².',
  async run(ctx) {
    const u = ctx.universe('2d-128'); const kappa = 1e-4;
    u.set_harmonic_potential(kappa, 64, 64, 0); u.inject_energy_blob(64, 64, 0, 6, 300);
    let ts, xs, ms, wp, f, err;
    try {
      await ctx.run(300, 20, d => ctx.progress(0.1 * d / 300, 'relajando'));
      u.set_harmonic_potential(kappa, 74, 64, 0);
      const t = tracker(u, 64, 64, 0, 12); t.update(); ts = []; xs = [];
      await ctx.run(3000, 20, d => { t.update(); if (d % 5 === 0) { ts.push(d); xs.push(t.un[0]); } ctx.progress(0.1 + 0.9 * d / 3000, 'oscilando'); });
      ms = u.effective_mass(); wp = Math.sqrt(kappa / ms);
      f = sinFit(ts, xs, 0.5 * wp, 1.5 * wp); err = f.w / wp - 1;
    } finally {
      u.set_harmonic_potential(0, 0, 0, 0);
    }
    return {
      id: 3, rows: [
        { label: 'Ω', pred: `√(κ/m*) = ${fmt(wp, 5)} ± 6 %`, meas: `${fmt(f.w, 5)} (${(100 * err).toFixed(1)} %)`, ok: Math.abs(err) < 0.06 },
        { label: 'masa inercial κ/Ω² por unidad de norma', pred: `m* = ${fmt(ms, 3)}`, meas: fmt(kappa / f.w ** 2, 3), ok: null },
        { label: 'amplitud', pred: '≈ 10 celdas', meas: fmt(f.amp, 2), ok: null },
      ], note: 'La masa inercial apenas depende de la norma: es el análogo del principio de equivalencia de Galileo (ref. +1,5 % con norma 150 y −2,6 % con 300).',
      plot: { xlabel: 'paso', ylabel: 'x', series: [{ x: ts, y: xs, label: 'x(t)' }] }
    };
  }
});

addExperiment({
  id: 4, title: 'Conservación del momento', desc: 'Un solitón con k = 0,2 contra otro en reposo (128², norma 300). Se muestra P(t) = Σ k|ψ̂(k)|²/N con la FFT.',
  async run(ctx) {
    const u = ctx.universe('2d-128');
    u.inject_wavepacket(34, 64, 0, 6, 300, 0.2, 0, 0, 0); u.inject_wavepacket(94, 64, 0, 6, 300, 0, 0, 0, 0);
    const ts = [0], ps = [u.total_momentum(0)]; let p300 = null;
    await ctx.run(600, 10, d => { if (d % 10 === 0) { const p = u.total_momentum(0); ts.push(d); ps.push(p); if (d === 300) p300 = p; } ctx.progress(d / 600); });
    const p0 = ps[0], r300 = p300 !== null ? (p300 - p0) / p0 : NaN, r600 = (ps[ps.length - 1] - p0) / p0;
    return {
      id: 4, rows: [
        { label: 'P(0)', pred: '60 (= 300·0,2)', meas: fmt(p0, 3), ok: Math.abs(p0 - 60) < 0.6 },
        { label: '|ΔP/P| a los 300 pasos', pred: '< 1 % (ref. 0,03 %)', meas: pct(Math.abs(r300)), ok: Math.abs(r300) < 0.01 },
        { label: 'ΔP/P a los 600 pasos', pred: 'aproximado (ref. −0,07 % a −1,3 %)', meas: pct(r600), ok: null },
      ], note: 'En la red el momento solo se conserva de forma aproximada (procesos de Umklapp).',
      plot: { xlabel: 'paso', ylabel: 'P', series: [{ x: ts, y: ps, label: 'P(t)' }] }
    };
  }
});

addExperiment({
  id: 5, title: 'Colisión en fase y en contrafase', desc: 'Dos solitones de norma 300 con k = ±0,15 a 30 celdas (128²), con Δφ = π y con Δφ = 0. Se cuentan los solitones cada 20 pasos durante 1200.',
  async run(ctx) {
    const res = {};
    for (const [name, ph, off] of [['contrafase', Math.PI, 0], ['fase', 0, 0.5]]) {
      const u = ctx.universe('2d-128');
      u.inject_wavepacket(49, 64, 0, 6, 300, 0.15, 0, 0, 0); u.inject_wavepacket(79, 64, 0, 6, 300, -0.15, 0, 0, ph);
      const x0 = u.center_of_mass(0); let nmin = 99, nmaxv = 0; const ts = [], ns = [];
      await ctx.run(1200, 10, d => { if (d % 20 === 0) { const n = u.analyze_solitons(); nmin = Math.min(nmin, n); nmaxv = Math.max(nmaxv, n); ts.push(d); ns.push(n); } ctx.progress(off + 0.5 * d / 1200, name); });
      res[name] = { nmin, nmaxv, ts, ns, dx: minImage(u.center_of_mass(0) - x0, 128) };
    }
    return {
      id: 5, rows: [
        { label: 'contrafase: mínimo de solitones', pred: '≥ 2 (nunca se fusionan)', meas: res.contrafase.nmin, ok: res.contrafase.nmin >= 2 },
        { label: 'fase: mínimo de solitones', pred: '1 (fusión inelástica)', meas: `${res.fase.nmin} (máx. ${res.fase.nmaxv})`, ok: res.fase.nmin <= 1 },
        { label: 'desplazamiento del centro de masas (fase)', pred: '≤ 1,7 celdas', meas: fmt(Math.abs(res.fase.dx), 2), ok: Math.abs(res.fase.dx) <= 1.7 },
      ], note: 'En contrafase siempre queda un nodo entre ellos y rebotan. En fase, la colisión es fuertemente inelástica: fusión transitoria, fragmentos y radiación. No hay aniquilación en sentido estricto: la norma se conserva.',
      plot: { xlabel: 'paso', ylabel: 'solitones', series: [{ x: res.contrafase.ts, y: res.contrafase.ns, label: 'contrafase', color: '#6cb6ff' }, { x: res.fase.ts, y: res.fase.ns, label: 'fase', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 6, title: 'Masa y ligadura', desc: 'Solitones de norma 150–900 relajados 1500 pasos (128²); su frecuencia interna ω, medida 512 pasos en el pico. El análogo del defecto de masa: los más pesados están más ligados.',
  async run(ctx) {
    const norms = [150, 300, 450, 600, 900], refs = [0.4870, 0.4667, 0.4580, 0.4517, 0.4437]; const out = [];
    for (let j = 0; j < norms.length; j++) {
      const u = ctx.universe('2d-128'); u.inject_energy_blob(64, 64, 0, 6, norms[j]);
      await ctx.run(1500, 25, d => ctx.progress((j + 0.75 * d / 1500) / norms.length, `norma ${norms[j]}: relajando`));
      const ts = [], ph = []; let acc = 0, last = null;
      await ctx.run(512, 16, d => {
        const p = u.peak_cell(), x = p % S.W, y = Math.floor(p / S.W) % S.H; const a = u.phase_at(x, y, 0);
        if (last !== null) acc += wrapAngle(a - last); last = a; ts.push(d); ph.push(acc);
        ctx.progress((j + 0.75 + 0.25 * d / 512) / norms.length, `norma ${norms[j]}: midiendo ω`);
      });
      out.push(-linFit(ts, ph).b);
    }
    const m = 0.5; let mono = true; for (let j = 1; j < out.length; j++) if (m - out[j] <= m - out[j - 1]) mono = false;
    const rows = norms.map((N, j) => ({ label: `N = ${N}: ω (m − ω)`, pred: `< m = 0,5 (ref. ${refs[j]})`, meas: `${fmt(out[j], 4)} (${fmt(m - out[j], 4)})`, ok: out[j] < m }));
    rows.push({ label: 'm − ω crece con N', pred: 'sí', meas: mono ? 'sí' : 'no', ok: mono });
    return {
      id: 6, rows, note: 'ω por debajo del fondo de la banda (m) es la energía de ligadura por unidad de norma. ħω en unidades de Planck: ~0,45–0,49 E_P.',
      plot: { xlabel: 'N', ylabel: 'm − ω', series: [{ x: norms, y: out.map(o => m - o), points: true, label: 'medida' }, { x: norms, y: refs.map(r => m - r), dash: true, color: '#8b95a7', label: 'referencia' }] }
    };
  }
});

/** Φ estático de la fuente sola: el paquete inyectado con toda su norma (como en la referencia). */
function sourceGradient(xs, norm, xt, gamma = 1e-6, phiXs = []) {
  return withAux(auxUniverse(256, 256, 1), (a) => {
    a.inject_energy_blob(Math.round(xs), 128, 0, 6, norm);
    a.set_gravity(1, gamma);
    const x = Math.round(xt);
    const g = Math.abs(0.5 * (a.gravity_potential_at(x + 1, 128, 0) - a.gravity_potential_at(x - 1, 128, 0)));
    const phis = phiXs.map((xx) => a.gravity_potential_at(Math.round(xx), 128, 0));
    return { g, phis };
  });
}
/** Protocolo de §5 (tests 19–25): relajar 300 pasos sin gravedad, medir 800 con ella. */
async function pairRun(ctx, o) {
  const u = ctx.universe('2d-256');
  u.inject_wavepacket(o.xl, 128, 0, 6, o.nl, 0, 0, 0, 0); u.inject_wavepacket(o.xr, 128, 0, 6, o.nr, 0, 0, 0, o.phase || 0);
  const [p0, p1] = o.prog;
  await ctx.run(300, 25, d => ctx.progress(p0 + (p1 - p0) * 0.27 * d / 300, `${o.label}: relajando`));
  const tl = tracker(u, o.xl, 128, 0, 12), tr = tracker(u, o.xr, 128, 0, 12); tl.update(); tr.update();
  let grad = null;
  if (o.pred) { grad = sourceGradient(o.xl, o.nl, o.xr).g; }
  if (o.gamma) { u.set_gravity(o.mode || 1, o.gamma); setGravUI(o.mode || 1, o.gamma); }
  const ts = [], ls = [], rs = [];
  await ctx.run(o.steps || 800, 16, d => { tl.update(); tr.update(); if (d % 4 === 0) { ts.push(d); ls.push(tl.un[0]); rs.push(tr.un[0]); } ctx.progress(p0 + (p1 - p0) * (0.27 + 0.73 * d / (o.steps || 800)), o.label); });
  return { al: 2 * quadFit(ts, ls).c, ar: 2 * quadFit(ts, rs).c, grad, ts, ls, rs };
}
addExperiment({
  id: 7, title: 'Gravedad: universalidad', desc: 'Parejas 300 + 300 a 40 celdas (256², γ = 10⁻⁶), en fase y en contrafase, cada una con su control sin gravedad. La gravedad atrae con cualquier fase.',
  async run(ctx) {
    const a = {};
    const conf = [['fase', 0, 1e-6, [0, 0.25]], ['fase_c', 0, 0, [0.25, 0.5]], ['contra', Math.PI, 1e-6, [0.5, 0.75]], ['contra_c', Math.PI, 0, [0.75, 1]]];
    let pred = null;
    for (const [k, ph, g, pr] of conf) {
      const r = await pairRun(ctx, { xl: 108, nl: 300, xr: 148, nr: 300, phase: ph, gamma: g, pred: k === 'fase', prog: pr, label: k });
      a[k] = 0.5 * (r.al - r.ar); if (r.grad !== null) pred = 1e-6 * r.grad / MS2;
    }
    return {
      id: 7, rows: [
        { label: 'en fase, a', pred: `${e3(pred)} ± 25 % (ref. 1,31e-5)`, meas: e3(a.fase), ok: Math.abs(a.fase / pred - 1) < 0.25 },
        { label: 'contrafase, a', pred: '> 0, atrae (ref. 6,3e-6)', meas: e3(a.contra), ok: a.contra > 0 },
        { label: 'control en fase (sin γ)', pred: 'contacto según la fase', meas: e3(a.fase_c), ok: null },
        { label: 'control en contrafase (sin γ)', pred: 'contacto según la fase', meas: e3(a.contra_c), ok: null },
        { label: 'parte gravitatoria (fase / contrafase)', pred: 'atracción en las dos', meas: `${e3(a.fase - a.fase_c)} / ${e3(a.contra - a.contra_c)}`, ok: a.fase - a.fase_c > 0 && a.contra - a.contra_c > 0 },
      ], note: 'a es la aceleración de cada solitón hacia el otro (ajuste parabólico). La predicción es γ·|∂Φ_fuente/∂x|/m*, con el Φ de red de la fuente sola. En contrafase atrae menos porque se suma la repulsión de contacto, que depende de la fase.'
    };
  }
});

addExperiment({
  id: 8, title: 'Gravedad: principio de equivalencia', desc: 'Partículas de prueba de norma 150 y 300 a 40 celdas de una fuente de 600 (256², γ = 10⁻⁶). Deben caer con la misma aceleración.',
  async run(ctx) {
    const res = [];
    for (const [j, nt] of [[0, 150], [1, 300]]) {
      const r = await pairRun(ctx, { xl: 108, nl: 600, xr: 148, nr: nt, gamma: 1e-6, pred: true, prog: [j * 0.5, j * 0.5 + 0.5], label: `prueba ${nt}` });
      res.push({ a: -r.ar, pred: 1e-6 * r.grad / MS2 });
    }
    const diff = Math.abs(res[0].a - res[1].a) / (0.5 * (res[0].a + res[1].a));
    return {
      id: 8, rows: [
        { label: 'a (norma 150)', pred: `0,65–1,1 × ${e3(res[0].pred)} (ref. 2,25e-5)`, meas: `${e3(res[0].a)} (${fmt(res[0].a / res[0].pred, 3)})`, ok: res[0].a / res[0].pred > 0.65 && res[0].a / res[0].pred < 1.1 },
        { label: 'a (norma 300)', pred: `0,65–1,1 × ${e3(res[1].pred)} (ref. 2,06e-5)`, meas: `${e3(res[1].a)} (${fmt(res[1].a / res[1].pred, 3)})`, ok: res[1].a / res[1].pred > 0.65 && res[1].a / res[1].pred < 1.1 },
        { label: 'diferencia entre las dos', pred: '< 20 % (ref. 9 %)', meas: pct(diff), ok: diff < 0.2 },
      ], note: 'La aceleración no depende de la masa de la partícula de prueba: solitones compuestos y no lineales responden como masas puntuales.'
    };
  }
});

addExperiment({
  id: 9, title: 'Gravedad: ley de distancias (2D y 3D)', desc: '2D: pareja 600 + 300 a 30, 45 y 60 celdas, a·d constante. 3D (64³): solitón de prueba de norma 3000 frente a una fuente congelada (gaussiana σ = 1,5, M = 6000) a d = 12–24, con control.',
  async run(ctx) {
    const rows = []; const ad = [];
    for (const [j, d] of [[0, 30], [1, 45], [2, 60]]) {
      const xs = Math.round(128 - d / 2);
      const r = await pairRun(ctx, { xl: xs, nl: 600, xr: xs + d, nr: 300, gamma: 1e-6, prog: [j * 0.15, j * 0.15 + 0.15], label: `2D d = ${d}` });
      ad.push(-r.ar * d);
    }
    const mean = ad.reduce((s, v) => s + v, 0) / 3, spread = Math.max(...ad.map(v => Math.abs(v / mean - 1)));
    rows.push({ label: '2D: a·d con d = 30, 45, 60', pred: 'constante ± 20 % (ref. ±9 %)', meas: ad.map(v => e3(v)).join(', '), ok: spread < 0.2 });
    // 3D con fuente congelada
    const u = ctx.universe('3d-64'); u.inject_energy_blob(32, 32, 32, 6, 3000);
    await ctx.run(200, 4, d => ctx.progress(0.45 + 0.05 * d / 200, '3D: relajando'));
    const ratios = []; const ds = [12, 16, 20, 24];
    try {
      await withAuxAsync(auxUniverse(64, 64, 64), async (base) => {
        base.copy_field_from(u);
        for (let j = 0; j < ds.length; j++) {
          const acc = [];
          for (const grav of [true, false]) {
            u.copy_field_from(base); u.clear_external_gravity(); u.set_gravity(0, 3e-6);
            if (grav) u.add_frozen_source(32 - ds[j], 32, 32, 6000, 1.5);
            const t = tracker(u, 32, 32, 32, 10); t.update();
            const gradient = u.mean_gravity_gradient(0, t.pos[0], t.pos[1], t.pos[2], 10);
            const ts = [0], xs = [t.un[0]];
            await ctx.run(300, 6, d => { t.update(); if (d % 3 === 0) { ts.push(d); xs.push(t.un[0]); } ctx.progress(0.5 + 0.5 * (j + (grav ? 0 : 0.5) + 0.5 * d / 300) / ds.length, `3D d = ${ds[j]}`); });
            acc.push({ a: 2 * quadFit(ts, xs).c, gradient });
          }
          const ag = acc[0].a - acc[1].a; const predM = 3e-6 * acc[0].gradient / MS3;
          ratios.push(ag / predM);
        }
      });
    } finally {
      u.clear_external_gravity();
    }
    const late = ratios.slice(1), lm = late.reduce((s, v) => s + v, 0) / late.length, lsp = Math.max(...late.map(v => Math.abs(v / lm - 1)));
    rows.push({ label: '3D: a/(γ⟨∇Φ⟩/m*) con d = 12, 16, 20, 24', pred: 'constante desde d = 16 (ref. 1,44, 1,30, 1,25, 1,24)', meas: ratios.map(v => fmt(v, 3)).join(', '), ok: lsp < 0.1 });
    rows.push({ label: '3D: con la masa 1,32 de la especificación', pred: 'a/(γ⟨∇Φ⟩/1,32) ≈ 1 ± 15 %', meas: fmt(lm * 1.32 / MS3, 3), ok: Math.abs(lm * 1.32 / MS3 - 1) < 0.15 });
    return { id: 9, rows, note: 'En 2D el potencial es logarítmico (fuerza ∝ 1/d). En 3D la forma 1/d² con las imágenes del toro se cumple desde d = 16. El solitón cae algo más deprisa que lo que da la masa de banda (la referencia da el factor 1,24; esta implementación, ≈ 1,15); la especificación lo atribuye a una masa menor ante fuerzas lentas, pero el experimento 71 muestra que esa masa sale de una normalización por la norma total. El origen del exceso queda abierto (ANALISIS.md).' };
  }
});

addExperiment({
  id: 10, title: 'Gravedad: causalidad', desc: 'Una masa de norma 600 aparece en t = 10 en un universo vacío (256²). Se mide cuándo cambia Φ a 40 celdas (más de un 5 % del cambio final), con la variante onda (c_g = 0,5) y con la estática.',
  async run(ctx) {
    const out = {};
    for (const [j, mode] of [[0, 2], [1, 1]]) {
      const u = ctx.universe('2d-256'); u.set_gravity_speed(0.5, 0.02); u.set_gravity(mode, 1e-6); setGravUI(mode, 1e-6);
      const probe = () => u.gravity_potential_at(168, 128, 0);
      await ctx.run(10, 10);
      const g0 = probe(); u.inject_energy_blob(128, 128, 0, 6, 600);
      const ts = [], gs = [];
      await ctx.run(300, 6, d => { ts.push(10 + d); gs.push(probe()); ctx.progress(0.5 * j + 0.5 * d / 300, mode === 2 ? 'onda' : 'estática'); });
      const fin = gs[gs.length - 1];
      const diff = fin - g0;
      const tot = Math.abs(diff);
      const idx = tot > 0 ? gs.findIndex(g => Math.abs(g - g0) > 0.05 * tot) : -1;
      out[mode] = {
        t: idx >= 0 ? ts[idx] : NaN,
        ts,
        gs: gs.map(g => (tot > 0 ? (g - g0) / diff : NaN)),
      };
    }
    return {
      id: 10, rows: [
        { label: 'onda: llegada de la señal a 40 celdas', pred: '≥ 74 (frente en 10 + 40/c_g = 90, menos el tamaño de la masa; ref. 84)', meas: Number.isFinite(out[2].t) ? fmt(out[2].t, 0) : 'no llega', ok: Number.isFinite(out[2].t) && out[2].t >= 74 },
        { label: 'estática: llegada', pred: 'inmediata (t ≈ 10–11)', meas: Number.isFinite(out[1].t) ? fmt(out[1].t, 0) : 'no llega', ok: Number.isFinite(out[1].t) && out[1].t <= 12 },
      ], note: 'La variante onda es una regla local y causal; la estática es acción instantánea a distancia y solo sirve para comparar.',
      plot: { xlabel: 'paso', ylabel: 'cambio relativo de Φ a 40 celdas', series: [{ x: out[2].ts, y: out[2].gs, label: 'onda', color: '#6cb6ff' }, { x: out[1].ts, y: out[1].gs, label: 'estática', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 11, title: 'Gravedad: corrimiento al rojo', desc: 'Fuente de 600 en el centro y relojes de norma 300 a 40 y a 100 celdas, en lados opuestos (256², γ = 10⁻⁶). La frecuencia de cada reloj frente a −γ·ΔΦ, restando el control sin gravedad.',
  async run(ctx) {
    const clockPhase = (u, cx, cy) => { let best = [0, 0, 0]; for (let dy = -8; dy <= 8; dy++) for (let dx = -8; dx <= 8; dx++) { const x = Math.round(cx) + dx, y = Math.round(cy) + dy, e = u.density_at(x, y, 0); if (e > best[0]) best = [e, x, y]; } return u.phase_at(best[1], best[2], 0); };
    const res = {}; let dphi = null;
    for (const [j, g] of [[0, 1e-6], [1, 0]]) {
      const u = ctx.universe('2d-256');
      u.inject_energy_blob(128, 128, 0, 6, 600); u.inject_energy_blob(88, 128, 0, 6, 300); u.inject_energy_blob(228, 128, 0, 6, 300);
      await ctx.run(300, 25, d => ctx.progress(0.5 * j + 0.2 * d / 300, 'relajando'));
      if (g) { const s = sourceGradient(128, 600, 88, 1e-6, [88, 228]); dphi = s.phis[0] - s.phis[1]; u.set_gravity(1, g); setGravUI(1, g); }
      const tn = tracker(u, 88, 128, 0, 10), tf = tracker(u, 228, 128, 0, 10); tn.update(); tf.update();
      let ln = clockPhase(u, tn.pos[0], tn.pos[1]), lf = clockPhase(u, tf.pos[0], tf.pos[1]), an = 0, af = 0; const ts = [], pn = [], pf = [];
      await ctx.run(200, 8, d => { tn.update(); tf.update(); const a = clockPhase(u, tn.pos[0], tn.pos[1]), b = clockPhase(u, tf.pos[0], tf.pos[1]); an += wrapAngle(a - ln); af += wrapAngle(b - lf); ln = a; lf = b; ts.push(d); pn.push(an); pf.push(af); ctx.progress(0.5 * j + 0.2 + 0.3 * d / 200, 'midiendo'); });
      res[j] = (-linFit(ts, pn).b) - (-linFit(ts, pf).b);
    }
    const meas = res[0] - res[1], pred = -1e-6 * dphi;
    return {
      id: 11, rows: [
        { label: 'ω_cerca − ω_lejos (gravedad − control)', pred: `${e3(pred)} ± 30 % (ref. −8,4e-4 predicho, −7,0e-4 medido)`, meas: e3(meas), ok: meas < 0 && Math.abs(meas / pred - 1) < 0.3 },
        { label: 'control sin gravedad', pred: 'pequeño (ref. −0,9e-4)', meas: e3(res[1]), ok: null },
      ], note: 'El reloj cercano a la masa va más lento: corrimiento al rojo gravitacional. Hace falta restar el control, porque el contacto entre solitones también desplaza la frecuencia.'
    };
  }
});

addExperiment({
  id: 12, title: 'Gravedad: órbita ligada', desc: 'Dos solitones de norma 435 a d = 48 (256², γ = 3·10⁻⁶) con las velocidades tangenciales de la órbita circular, v = √(γM/m*), durante una vuelta. Sin gravedad no hay órbita.',
  async run(ctx) {
    const out = {};
    for (const [j, grav] of [[0, true], [1, false]]) {
      const u = ctx.universe('2d-256'); const g = 3e-6, M = 435, d0 = 48;
      u.inject_energy_blob(104, 128, 0, 6, M); u.inject_energy_blob(152, 128, 0, 6, M);
      await ctx.run(300, 25, d => ctx.progress(0.5 * j + 0.05 * d / 300, 'relajando'));
      const v = Math.sqrt(g * M / MS2), k = MS2 * v / 0.969; // un empujón da v = 0,969·k/m* (§3.3)
      u.boost_region(104, 128, 0, 14, 0, -k, 0); u.boost_region(152, 128, 0, 14, 0, k, 0);
      if (grav) { u.set_gravity(1, g); setGravUI(1, g); }
      const steps = grav ? Math.round(Math.PI * d0 / v * 1.05) : 3000;
      const ta = tracker(u, 104, 128, 0, 12), tb = tracker(u, 152, 128, 0, 12); ta.update(); tb.update();
      const ts = [], seps = [], angs = []; let lastAng = null, accAng = 0;
      await ctx.run(steps, 16, s => { ta.update(); tb.update(); if (s % 10 === 0) { const dx = tb.un[0] - ta.un[0], dy = tb.un[1] - ta.un[1]; const ang = Math.atan2(dy, dx); if (lastAng !== null) accAng += wrapAngle(ang - lastAng); lastAng = ang; ts.push(s); seps.push(Math.hypot(dx, dy)); angs.push(accAng); } ctx.progress(0.5 * j + 0.05 + 0.45 * s / steps, grav ? 'órbita' : 'control sin gravedad'); });
      out[j] = { ts, seps, angs, rate: linFit(ts, angs).b, smin: Math.min(...seps), smax: Math.max(...seps), pred: 2 * v / d0 };
    }
    const o = out[0];
    return {
      id: 12, rows: [
        { label: 'separación durante una vuelta', pred: '0,8·d – 1,2·d = 38,4–57,6 (ref. 45,5–54)', meas: `${fmt(o.smin, 1)}–${fmt(o.smax, 1)}`, ok: o.smin > 38.4 && o.smax < 57.6 },
        { label: 'velocidad angular', pred: `2v/d = ${e3(o.pred)} ± 25 % (ref. 85 %)`, meas: `${e3(Math.abs(o.rate))} (${fmt(Math.abs(o.rate) / o.pred, 3)})`, ok: Math.abs(Math.abs(o.rate) / o.pred - 1) < 0.25 },
        { label: 'sin gravedad', pred: 'no hay órbita (§3.3)', meas: `separación ${fmt(out[1].smin, 1)}–${fmt(out[1].smax, 1)}, giro ${fmt(out[1].angs[out[1].angs.length - 1], 2)} rad`, ok: null },
      ], note: 'En 2D la órbita circular de un potencial logarítmico tiene la misma velocidad a cualquier radio, v = √(γM/m*).',
      plot: { xlabel: 'paso', ylabel: 'separación', series: [{ x: o.ts, y: o.seps, label: 'con gravedad', color: '#6cb6ff' }, { x: out[1].ts, y: out[1].seps, label: 'sin gravedad', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 71, title: 'Inercia del solitón 3D: empujón frente a fuerza lenta', desc: 'Solitón de norma 3000 en 64³ (relajado 200 pasos). Empujón ψ·e^{ikx} con k = 0,01: M = k/v. Fuerza lenta: Φ_ext = A·sin(2πx/64), A = 75, γ = 3·10⁻⁶, 100 pasos: F/a.',
  async run(ctx) {
    const u = ctx.universe('3d-64'); u.inject_energy_blob(32, 32, 32, 6, 3000);
    await ctx.run(200, 4, d => ctx.progress(0.2 * d / 200, 'relajando'));
    let mKick;
    await withAuxAsync(auxUniverse(64, 64, 64), async (base) => {
      base.copy_field_from(u);
      u.boost_field(0.01, 0, 0);
      const t = tracker(u, 32, 32, 32, 10); t.update(); const ts = [], xs = [];
      await ctx.run(300, 6, d => { t.update(); if (d >= 20 && d % 2 === 0) { ts.push(d); xs.push(t.un[0]); } ctx.progress(0.2 + 0.5 * d / 300, 'empujón'); });
      mKick = 0.01 / linFit(ts, xs).b;
      u.copy_field_from(base);
    });
    let frac, mSlow, mRef;
    u.set_gravity(0, 3e-6); u.set_gravity_sine(75);
    try {
      const t = tracker(u, 32, 32, 32, 10); t.update();
      const F = 3e-6 * u.mean_gravity_gradient(0, t.pos[0], t.pos[1], t.pos[2], 10);
      frac = u.norm_in_sphere(t.pos[0], t.pos[1], t.pos[2], 10) / u.total_norm();
      const P0 = u.total_momentum(0), N = u.total_norm();
      const ts = [0], xs = [t.un[0]];
      await ctx.run(100, 4, d => { t.update(); ts.push(d); xs.push(t.un[0]); ctx.progress(0.7 + 0.3 * d / 100, 'fuerza lenta'); });
      const a = 2 * quadFit(ts, xs).c; mSlow = F / a; mRef = (u.total_momentum(0) - P0) / N / (a * 100);
    } finally {
      u.clear_external_gravity();
    }
    return {
      id: 71, rows: [
        { label: 'M = k/v (empujón)', pred: '1,65 ± 0,08 (masa de banda m* = 1,64)', meas: fmt(mKick, 3), ok: Math.abs(mKick - 1.65) < 0.08 },
        { label: 'fuerza lenta, normalizada como en la referencia (ΔP/N_total/v)', pred: '1,32 ± 0,1', meas: fmt(mRef, 3), ok: Math.abs(mRef - 1.32) < 0.1 },
        { label: 'fuerza lenta por unidad de norma del solitón (F/a)', pred: 'masa de banda ± 10 % (corrección, ver nota)', meas: fmt(mSlow, 3), ok: Math.abs(mSlow / MS3 - 1) < 0.1 },
        { label: 'fracción de la norma en el solitón', pred: '—', meas: fmt(frac, 3), ok: null },
      ], note: '<b>Desviación documentada.</b> La especificación atribuye el 1,32 a una inercia menor ante fuerzas lentas, pero se reproduce exactamente al dividir el impulso por la norma total de la caja, que incluye la radiación (~20 %) que no viaja con el solitón. Por unidad de norma del propio solitón, la fuerza lenta da la masa de banda, igual que el empujón. Ver ANALISIS.md (apartado t).'
    };
  }
});

addExperiment({
  id: 72, title: 'Núcleo de Schive (Schrödinger–Poisson)', desc: '64³, g = 0, γ = 6·10⁻⁴, norma 400: estado fundamental en tiempo imaginario, perfil frente a ρ₀/[1 + 0,091(r/r_c)²]⁸, y el mismo núcleo tras 1000 pasos de la caminata con la gravedad estática.',
  async run(ctx) {
    const u = ctx.universe('3d-64'); u.set_g(0); sliderSet('s-g', 0);
    u.inject_energy_blob(32, 32, 32, 16, 400); u.set_gravity(1, 6e-4); setGravUI(1, 6e-4);
    for (let i = 0; i < 30; i++) { u.relax_imaginary_time(20, 6); ctx.progress(0.4 * (i + 1) / 30, 'tiempo imaginario'); await nextFrame(); }
    const fitAt = () => { const p = u.peak_cell(), x = p % 64, y = Math.floor(p / 64) % 64, z = Math.floor(p / 4096); let nb = u.compute_radial_profile(x, y, z); if (typeof u.radial_profile_len === 'function') nb = Math.min(nb, Math.floor(u.radial_profile_len() / 2)); const pr = nb > 0 ? f64view(u.radial_profile_ptr(), 2 * nb) : new Float64Array(0); const prof = []; for (let b = 0; b < nb; b++) prof.push([b, pr[2 * b]]); return fitSchive(prof); };
    const f0 = fitAt(); const hist = [[0, f0.rc, f0.rho0]];
    for (let k = 1; k <= 4; k++) { await ctx.run(250, 3, d => ctx.progress(0.4 + 0.15 * (k - 1 + d / 250), 'caminata')); const f = fitAt(); hist.push([250 * k, f.rc, f.rho0]); }
    const fl = hist[hist.length - 1];
    return {
      id: 72, rows: [
        { label: 'r_c del estado fundamental', pred: 'perfil de Schive (ref. r_c = 7,40, error 0,4 % para r < 3r_c)', meas: `${fmt(f0.rc, 2)} (error rms ${pct(f0.err)})`, ok: f0.err < 0.03 },
        { label: 'r_c a los 250/500/750/1000 pasos', pred: 'estable, pequeño reajuste (ref. 7,59, 7,62, 7,79, 7,76)', meas: hist.slice(1).map(h => fmt(h[1], 2)).join(', '), ok: Math.abs(fl[1] / f0.rc - 1) < 0.15 },
        { label: 'ρ₀ final / inicial', pred: '≈ 0,86 (ref. −14 %)', meas: fmt(fl[2] / f0.rho0, 3), ok: null },
      ], note: 'Es la analogía con la materia oscura ondulatoria (Schive, Chiueh y Broadhurst, 2014): el núcleo solitónico de Schrödinger–Poisson. No es cosmología: es una caja periódica con un γ elegido para no salir del régimen pre-térmico.'
    };
  }
});
function fitSchive(prof) {
  let best = { err: Infinity };
  for (let rc = 0.8; rc < 20; rc += 0.02) {
    const pts = prof.filter(p => p[0] < 3 * rc); if (pts.length < 3) continue;
    let s11 = 0, s12 = 0, s22 = 0, b1 = 0, b2 = 0;
    for (const [r, v] of pts) { const f = 1 / Math.pow(1 + 0.091 * (r / rc) ** 2, 8); s11 += f * f; s12 += f; s22 += 1; b1 += f * v; b2 += v; }
    const det = s11 * s22 - s12 * s12; if (Math.abs(det) < 1e-30) continue;
    const r0 = (b1 * s22 - b2 * s12) / det, bg = (s11 * b2 - s12 * b1) / det;
    let e = 0, n2 = 0; for (const [r, v] of pts) { const f = 1 / Math.pow(1 + 0.091 * (r / rc) ** 2, 8); e += (v - r0 * f - bg) ** 2; n2 += v * v; }
    const rel = Math.sqrt(e / n2); if (rel < best.err) best = { err: rel, rho0: r0, rc, bg };
  }
  return best;
}

addExperiment({
  id: 76, title: 'Universo en expansión', desc: 'Caja de 64×8×8, g = 0, ⟨E⟩ = 0,5, γ₀ = 10⁻⁴ (τ_∞ = 125 pasos): un modo cos(2πx/64) con δ₀ = 10⁻³ y la velocidad del modo creciente. Con expansión, δ ∝ a; sin ella, el crecimiento exponencial de Jeans.',
  async run(ctx) {
    const v = ctx.universe('3d-64x8x8'); v.set_g(0); sliderSet('s-g', 0);
    const ms = v.effective_mass(), k = 2 * Math.PI / 64, g0 = 1e-4, rho = 0.5;
    const C = Math.sqrt(8 * Math.PI * g0 * rho / (3 * ms));
    v.seed_density_mode(rho, 1e-3, 1, ms / (k * k) * C); v.set_gravity(1, g0); v.set_expansion(true, 100);
    const la = [], ld = [];
    await ctx.run(80, 2, () => { la.push(Math.log(v.scale_factor())); ld.push(Math.log(v.density_mode_amplitude(1))); ctx.progress(0.5 * la.length / 80, 'con expansión'); });
    const sel = la.map((x, i) => [x, ld[i]]).filter(p => Math.exp(p[0]) > 1.5);
    const slope = linFit(sel.map(p => p[0]), sel.map(p => p[1])).b; const aFin = Math.exp(la[la.length - 1]);
    const sJ = Math.sqrt(4 * Math.PI * g0 * rho / ms - (k * k / (2 * ms)) ** 2);
    v.set_expansion(false, 10); v.seed_density_mode(rho, 1e-4, 1, ms / (k * k) * sJ); v.set_gravity(1, g0);
    const ts = [], ls = [];
    await ctx.run(200, 4, d => { if (d >= 40) { ts.push(d); ls.push(Math.log(v.density_mode_amplitude(1))); } ctx.progress(0.5 + 0.5 * d / 200, 'sin expansión'); });
    const rate = linFit(ts, ls).b;
    return {
      id: 76, rows: [
        { label: 'd ln δ / d ln a (a > 1,5)', pred: '1 ± 0,05 (Einstein–de Sitter; ref. 0,994)', meas: `${fmt(slope, 3)} (a final ${fmt(aFin, 2)})`, ok: Math.abs(slope - 1) < 0.05 },
        { label: 'tasa sin expansión', pred: `Jeans ${fmt(sJ, 5)} ± 3 % (ref. 0,01939)`, meas: fmt(rate, 5), ok: Math.abs(rate / sJ - 1) < 0.03 },
      ], note: 'En tiempo superconforme (dτ = dt/a²) la expansión es solo un γ que crece como a: γ_ef = γ₀·a(τ). El modo crece como a, no exponencialmente. No se resuelven las ecuaciones de Einstein: es el sistema de Schrödinger–Poisson comóvil.',
      plot: { xlabel: 'ln a', ylabel: 'ln δ', series: [{ x: la, y: ld, label: 'con expansión' }] }
    };
  }
});

addExperiment({
  id: 79, title: 'Gravedad entre dos solitones 3D (96³, por lotes)', desc: 'Normas 3000 a d = 40, γ = 3·10⁻⁶, cuatro fases relativas, con y sin gravedad, 300 pasos. El contacto cambia de signo con la fase; la parte gravitatoria no. Tarda varios minutos.',
  async run(ctx) {
    const n = 96, g = 3e-6;
    const parts = [], ctrls = []; let run = 0; let pred = 0;
    // Liberar el universo interactivo previo antes de asignar `base` y reutilizar una sola instancia `3d-96`.
    const u = ctx.universe('3d-96');
    await withAuxAsync(auxUniverse(n, n, n), async (base) => {
      base.inject_energy_blob(48, 48, 48, 6, 3000);
      for (let i = 0; i < 20; i++) { base.step_n(10); ctx.progress(0.1 * (i + 1) / 20, 'relajando el solitón'); await nextFrame(); }
      base.mask_outside(48, 48, 48, 14);
      {
        u.clear(); u.set_gravity(0, 0);
        u.add_field_from(base, -20, 0, 0, 0); u.set_gravity(1, g); u.add_field_from(base, 20, 0, 0, 0);
        pred = 2 * g * Math.abs(u.mean_gravity_gradient(0, 68, 48, 48, 12)) / 1.32;
      }
      for (let q = 0; q < 4; q++) {
        const acc = [];
        for (const grav of [true, false]) {
          u.clear(); u.set_gravity(0, 0); setGravUI(0, 0);
          u.add_field_from(base, -20, 0, 0, 0); u.add_field_from(base, 20, 0, 0, q * Math.PI / 2);
          if (grav) { u.set_gravity(1, g); setGravUI(1, g); }
          const tl = tracker(u, 28, 48, 48, 10), tr = tracker(u, 68, 48, 48, 10); tl.update(); tr.update();
          const ts = [0], ds = [tr.un[0] - tl.un[0]];
          await ctx.run(300, 3, d => { tl.update(); tr.update(); if (d % 3 === 0) { ts.push(d); ds.push(tr.un[0] - tl.un[0]); } ctx.progress(0.1 + 0.9 * (run + d / 300) / 8, `fase ${q}·π/2, ${grav ? 'con' : 'sin'} gravedad`); });
          acc.push(2 * quadFit(ts, ds).c); run++;
        }
        parts.push(acc[0] - acc[1]); ctrls.push(acc[1]);
      }
    });
    const mean = parts.reduce((s, v) => s + v, 0) / 4, sd = Math.sqrt(parts.reduce((s, v) => s + (v - mean) ** 2, 0) / 4);
    return {
      id: 79, rows: [
        { label: 'contacto (sin gravedad) para φ = 0, π/2, π, 3π/2', pred: 'cambia de signo con la fase (ref. +4,9e-6, −0,5e-6, −5,9e-6, −0,5e-6)', meas: ctrls.map(e3).join(', '), ok: null },
        { label: 'parte gravitatoria por fase', pred: 'casi igual en las cuatro', meas: parts.map(e3).join(', '), ok: sd < 0.3 * Math.abs(mean) },
        { label: 'promedio / (2γ⟨∇Φ⟩/1,32)', pred: 'atractivo, 0,5–1,1 (ref. 0,73)', meas: `${e3(mean)} / ${e3(-pred)} = ${fmt(-mean / pred, 3)}`, ok: mean < 0 && -mean / pred > 0.5 && -mean / pred < 1.1 },
      ], note: 'La interacción de contacto va como cos φ y se cancela al promediar sobre la fase relativa; la gravedad no depende de la fase, así que el promedio la separa.'
    };
  }
});

addExperiment({
  id: 80, title: 'Estrella de Bose a partir de ruido (48³, por lotes)', desc: 'Gas con velocidades gaussianas (L̃ = 20, la mitad del límite de Jeans de un gas: γ = 7,2·10⁻⁵, ⟨ρ⟩ = 0,5, g = 0), 8400 pasos con y sin gravedad. Predicción de Levkov et al.: τ_gr ≈ 2800 pasos. Tarda varios minutos.',
  async run(ctx) {
    const n = 48, ms = MS3, v = 20 / (ms * n), k0 = ms * v, g = 7.2e-5; const out = {};
    for (const [j, grav] of [[0, true], [1, false]]) {
      const u = ctx.universe('3d-48'); u.set_g(0); sliderSet('s-g', 0); u.seed_gaussian_gas(k0, 0.5, 2024);
      if (grav) { u.set_gravity(1, g); setGravUI(1, g); }
      const ts = [], ps = [];
      await ctx.run(8400, 12, d => { if (d % 100 === 0) { ts.push(d); ps.push(u.max_density() / (u.total_norm() / (n * n * n))); } ctx.progress(0.5 * j + 0.5 * d / 8400, grav ? 'con gravedad' : 'control'); });
      out[j] = { ts, ps };
      if (grav) { const p = u.peak_cell(), x = p % n, y = Math.floor(p / n) % n, z = Math.floor(p / (n * n)); let nb = u.compute_radial_profile(x, y, z); if (typeof u.radial_profile_len === 'function') nb = Math.min(nb, Math.floor(u.radial_profile_len() / 2)); const pr = nb > 0 ? f64view(u.radial_profile_ptr(), 2 * nb) : new Float64Array(0); const prof = []; for (let b = 0; b < nb; b++) prof.push([b, pr[2 * b]]); out.fit = fitSchive(prof); }
    }
    const pmax = Math.max(...out[0].ps), cmax = Math.max(...out[1].ps);
    const tNuc = out[0].ts[out[0].ps.findIndex(p => p > 30)];
    const rcPred = Math.pow(0.385 / (out.fit.rho0 * g * ms * ms), 0.25);
    return {
      id: 80, rows: [
        { label: 'máximo de ρ/⟨ρ⟩ con gravedad', pred: '> 60 (ref. 86 en el paso 8250)', meas: fmt(pmax, 1), ok: pmax > 60 },
        { label: 'control sin gravedad', pred: '< 15 (ref. 7–9)', meas: fmt(cmax, 1), ok: cmax < 15 },
        { label: 'nucleación (ρ/⟨ρ⟩ > 30)', pred: 'τ_gr ≈ 2800 (ref. ~1,5–1,8 veces más tarde)', meas: tNuc ?? '—', ok: null },
        { label: 'r_c del perfil final', pred: `ρ₀·r_c⁴·γ·m*² = 0,385 → ${fmt(rcPred, 2)} ± 15 %`, meas: `${fmt(out.fit.rc, 2)} (ρ₀ = ${fmt(out.fit.rho0, 2)})`, ok: Math.abs(out.fit.rc / rcPred - 1) < 0.15 },
      ], note: 'El criterio de Jeans correcto aquí es el de un gas con velocidades, k_J² = 8πγn/(m*v²), no el de un condensado frío. El objeto final es el solitón de Schrödinger–Poisson.',
      plot: { xlabel: 'paso', ylabel: 'max ρ/⟨ρ⟩', series: [{ x: out[0].ts, y: out[0].ps, label: 'con gravedad', color: '#6cb6ff' }, { x: out[1].ts, y: out[1].ps, label: 'sin gravedad', color: '#f0883e' }] }
    };
  }
});
}
