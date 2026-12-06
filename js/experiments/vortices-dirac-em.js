// Vortices, 2D Dirac, U(1) electromagnetism, and Maxwell waves (Exps 13–31, 60, 61, 68, 69).

import {
  $,
  withAux,
  withAuxAsync,
  linFit,
  quadFit,
  sinFit,
  sinFitDrift,
  minImage,
  wrapAngle,
  fmt,
  e3,
  pct,
} from '../utils.js';

export function registerVorticesDiracEm(api, helpers) {
  const {
    S,
    addExperiment,
    sliderSet,
    scenarioUniverse,
    f32view,
  } = api;
  const { tracker, auxUniverse, MS2, MS3, setEMUI, emOn } = helpers;

// ---------------------------------------------------------------- experimentos "hacia el modelo estándar" (§3.5)
function readVortices(u) { const n = u.analyze_vortices(); const d = f32view(u.vortex_data_ptr(), 3 * n); const out = []; for (let k = 0; k < n; k++) out.push([d[3 * k], d[3 * k + 1], d[3 * k + 2]]); return out; }
function vortexPair(d, grid = '2d-256') {
  const u = scenarioUniverse(grid, 1); u.seed_uniform_background(0.5, 1e-3, 11);
  u.imprint_vortex(S.W / 2 - d / 2, S.H / 2, 1); u.imprint_vortex(S.W / 2 + d / 2, S.H / 2, -1); return u;
}

addExperiment({
  id: 13, title: 'Vórtices: carga cuantizada', desc: 'Un par vórtice-antivórtice a 40 celdas (256², g = −0,03, fase periódica). Se muestran los windings de las plaquetas (enteros) y la carga total cada 20 pasos durante 1500.',
  async run(ctx) {
    const u = vortexPair(40); let nmin = 99, nmax = 0, qbad = 0, werr = 0; const ts = [], ns = [], qs = [];
    await ctx.run(1500, 10, d => { if (d % 20 === 0) { const v = readVortices(u); nmin = Math.min(nmin, v.length); nmax = Math.max(nmax, v.length); const q = u.total_topological_charge(); if (q !== 0) qbad++; werr = Math.max(werr, u.vortex_winding_error()); ts.push(d); ns.push(v.length); qs.push(q); } ctx.progress(d / 1500); });
    return {
      id: 13, rows: [
        { label: 'número de vórtices', pred: 'siempre 2', meas: `${nmin}–${nmax}`, ok: nmin === 2 && nmax === 2 },
        { label: 'carga topológica total', pred: '0 en todos los análisis', meas: qbad === 0 ? '0 siempre' : `≠ 0 en ${qbad} análisis`, ok: qbad === 0 },
        { label: 'máx |w − round(w)|', pred: '< 10⁻³ (winding entero)', meas: e3(werr), ok: werr < 1e-3 },
      ], note: 'El winding de cada plaqueta es la suma de las diferencias de fase, envueltas a (−π, π], dividida por 2π: un entero exacto. La fase imprimida suma las imágenes periódicas; sin ellas, la costura crearía cargas espurias.',
      plot: { xlabel: 'paso', ylabel: 'vórtices / carga', series: [{ x: ts, y: ns, label: 'vórtices' }, { x: ts, y: qs, label: 'carga total', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 14, title: 'Vórtices: ley de deriva', desc: 'Pares a 32, 40 y 48 celdas: el par se traslada perpendicular a su separación a v = 1/(m*·d), como una deriva E×B. Se mide v entre los pasos 200 y 1500.',
  async run(ctx) {
    const rows = []; const ms = MS2;
    for (const [j, d] of [[0, 32], [1, 40], [2, 48]]) {
      const u = vortexPair(d); const ts = [], ys = [], seps = []; let yun = 128, last = 128;
      await ctx.run(1500, 10, s => { if (s % 10 === 0) { const v = readVortices(u); if (v.length === 2) { const my = v[0][1] + 0.5 * minImage(v[1][1] - v[0][1], 256); yun += minImage(my - last, 256); last = my; if (s >= 200) { ts.push(s); ys.push(yun); seps.push(Math.hypot(minImage(v[1][0] - v[0][0], 256), minImage(v[1][1] - v[0][1], 256))); } } } ctx.progress((j + s / 1500) / 3, `d = ${d}`); });
      const v = Math.abs(linFit(ts, ys).b), db = seps.reduce((a, b) => a + b, 0) / Math.max(1, seps.length), r = v * ms * db;
      rows.push({ label: `d = ${d}: v·m*·d̄`, pred: '0,9–1,25 (ref. 1,08–1,10)', meas: `${fmt(r, 3)} (v = ${fmt(v, 4)})`, ok: r > 0.9 && r < 1.25 });
    }
    return { id: 14, rows, note: 'En la teoría dual hay un "campo magnético" de fondo intenso: las cargas no se atraen como en Coulomb, derivan perpendicularmente a su separación. Por eso el par se traslada en vez de caer uno sobre otro.' };
  }
});

addExperiment({
  id: 15, title: 'Vórtices: aniquilación', desc: 'Pares a 6, 10 y 16 celdas (d/ξ = 0,7, 1,2 y 1,9): se mide en qué paso desaparecen y la amplitud del sonido que emiten.',
  async run(ctx) {
    const rows = []; const refs = { 6: 15, 10: 45, 16: 150 };
    for (const [j, d] of [[0, 6], [1, 10], [2, 16]]) {
      const u = vortexPair(d); let tGone = null;
      await ctx.run(400, 2, s => { if (tGone === null && s % 2 === 0 && u.analyze_vortices() === 0) tGone = s; ctx.progress((j + s / 400) / 3, `d = ${d}`); });
      // sonido emitido: rms relativo de la densidad tras la aniquilación
      let s2 = 0; const n = S.W * S.H, mean = u.total_norm() / n;
      for (let y = 0; y < S.H; y += 2) for (let x = 0; x < S.W; x += 2) { const e = u.density_at(x, y, 0) / mean - 1; s2 += e * e; }
      const rms = Math.sqrt(s2 / (n / 4));
      rows.push({ label: `d = ${d}`, pred: `desaparece (ref. paso ${refs[d]})${d === 6 ? ', antes del 100' : ''}`, meas: tGone === null ? 'no desaparece en 400' : `paso ${tGone}; sonido δρ/ρ̄ rms = ${fmt(rms, 4)}`, ok: d === 6 ? tGone !== null && tGone < 100 : tGone !== null });
    }
    return { id: 15, rows, note: 'La "aniquilación partícula-antipartícula" de cargas cuantizadas: la carga topológica se cancela y la energía del par sale como ondas de sonido. Con d ≥ 32 el par es estable al menos 1500 pasos (experimento 13).' };
  }
});

addExperiment({
  id: 16, title: 'Vórtices: el "fotón" (sonido de Bogoliubov)', desc: 'Ondas estacionarias de densidad (amplitud relativa 0,005) en 256×4 con k = 2π·{2, 4, 6, 10}/256. La frecuencia medida frente a √(ε_k(ε_k + 2μ)), con el paso de fonón (c_s·k) a partícula (k²/2m*).',
  async run(ctx) {
    const modes = [2, 4, 6, 10], ks = [], ws = [], pr = []; const rho = 0.5, mu = rho * 0.03 / 2.25, ms = MS2;
    for (let j = 0; j < modes.length; j++) {
      const u = scenarioUniverse('2d-256x4', 1); u.seed_density_mode(rho, 0.005, modes[j], 0);
      const k = 2 * Math.PI * modes[j] / 256; const ts = [], cs = [];
      await ctx.run(3000, 60, s => { if (s % 4 === 0) { let c = 0, tot = 0; for (let x = 0; x < 256; x++) { let e = 0; for (let y = 0; y < 4; y++) e += u.density_at(x, y, 0); c += e * Math.cos(k * x); tot += e; } ts.push(s); cs.push(2 * c / tot); } ctx.progress((j + s / 3000) / modes.length, `k = ${k.toFixed(3)}`); });
      const ek = k * k / (2 * ms), pred = Math.sqrt(ek * (ek + 2 * mu));
      const f = sinFit(ts, cs, 0.5 * pred, 1.5 * pred); ks.push(k); ws.push(f.w); pr.push(pred);
    }
    const rows = ks.map((k, j) => ({ label: `k = ${fmt(k, 4)}`, pred: `${e3(pr[j])} ± 5 % (ref. ≤ 2,3 %)`, meas: `${e3(ws[j])} (${(100 * (ws[j] / pr[j] - 1)).toFixed(1)} %)`, ok: Math.abs(ws[j] / pr[j] - 1) < 0.05 }));
    const cs_ = Math.sqrt(mu / ms); const kk = [], bog = [], ph = [], pa = [];
    for (let k = 0.005; k < 0.3; k += 0.005) { const ek = k * k / (2 * ms); kk.push(k); bog.push(Math.sqrt(ek * (ek + 2 * mu))); ph.push(cs_ * k); pa.push(ek); }
    return {
      id: 16, rows, note: `c_s = √(μ/m*) = ${fmt(cs_, 4)}: para k ≪ 1/ξ el sonido es lineal (un "fotón" con velocidad c_s); para k ≳ 1/ξ es cuadrático (una partícula de masa m*). Es la idea del vacío superfluido (Volovik, 2003): una simetría "relativista" con c_s que se rompe a la escala del núcleo.`,
      plot: { xlabel: 'k', ylabel: 'ω', series: [{ x: kk, y: bog, label: 'Bogoliubov', color: '#6cb6ff' }, { x: kk, y: ph, label: 'c_s·k', color: '#8b95a7', dash: true }, { x: kk, y: pa, label: 'k²/2m*', color: '#f0883e', dash: true }, { x: ks, y: ws, points: true, label: 'medida', color: '#c3e88d' }] }
    };
  }
});

addExperiment({
  id: 17, title: 'Dirac: relación energía-momento y fase de Berry', desc: 'Sin simulación: la cuasi-energía de la matriz 2×2 del paso frente a √(m² + k²) (eje y diagonal), y la fase de Berry de la banda +1 en un círculo |k| = 0,2.',
  async run(ctx) {
    const u = scenarioUniverse('2d-128', 2); u.set_mass(0.1); sliderSet('s-m', 0.1);
    const ks = [], wa = [], wd = [], wc = []; let maxErr = 0;
    for (let k = 0; k <= 0.6001; k += 0.02) { const a = u.dirac_dispersion(k, 0), dg = u.dirac_dispersion(k / Math.SQRT2, k / Math.SQRT2), c = Math.hypot(0.1, k); ks.push(k); wa.push(a); wd.push(dg); wc.push(c); if (k <= 0.3) maxErr = Math.max(maxErr, Math.abs(a / c - 1)); }
    const b1 = u.dirac_berry_phase(0.2, 400); u.set_mass(0); const b0 = u.dirac_berry_phase(0.2, 400); u.set_mass(0.1);
    const bp = Math.PI * (1 - 0.1 / Math.hypot(0.1, 0.2)); const aniso = Math.abs(wd[15] / wa[15] - 1);
    ctx.progress(1);
    return {
      id: 17, rows: [
        { label: 'ω(k) en el eje, k ≤ 0,3', pred: '√(m² + k²) ± 0,5 % (ref. ≤ 0,15 %)', meas: `error máx. ${pct(maxErr)}`, ok: maxErr < 0.005 },
        { label: 'eje frente a diagonal, |k| = 0,3', pred: 'efecto de red de ~2,6–5 %', meas: pct(aniso), ok: null },
        { label: 'fase de Berry, m = 0', pred: 'π ± 0,01', meas: fmt(b0, 4), ok: Math.abs(b0 - Math.PI) < 0.01 },
        { label: 'fase de Berry, m = 0,1', pred: `π(1 − m/E) = ${fmt(bp, 4)} ± 3 %`, meas: fmt(b1, 4), ok: Math.abs(b1 / bp - 1) < 0.03 },
      ], note: 'La fase de Berry π del cono sin masa es la huella del espín ½. Dispersión exacta del paso: cos ω = cos m·cos k_x·cos k_y + sin m·sin k_x·sin k_y; el segundo término hace que la velocidad de grupo no sea paralela a k.',
      plot: { xlabel: 'k', ylabel: 'ω', series: [{ x: ks, y: wc, label: '√(m² + k²)', color: '#8b95a7', dash: true }, { x: ks, y: wa, label: 'eje', color: '#6cb6ff' }, { x: ks, y: wd, label: 'diagonal', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 18, title: 'Dirac: Zitterbewegung', desc: 'Un paquete ↑ de σ = 40 en reposo (tira 1D de 2048 celdas, m = 0,1) mezcla las dos bandas: x(t) tiembla sin deriva con frecuencia ≈ 2m y amplitud ≈ 1/(2m).',
  async run(ctx) {
    const u = scenarioUniverse('2d-2048x4', 2); u.set_mass(0.1); sliderSet('s-m', 0.1);
    u.inject_dirac_packet(1024, 2, 40, 0, 0, 0); const x0 = u.center_of_mass(0); const ts = [], xs = [];
    await ctx.run(160, 2, s => { ts.push(s); xs.push(u.center_of_mass(0) - x0); ctx.progress(s / 160); });
    const f = sinFitDrift(ts, xs, 0.1, 0.35); const dpred = 1 / (2 * 40 * 40 * 0.01);
    return {
      id: 18, rows: [
        { label: 'frecuencia', pred: '2m = 0,2 ± 10 % (ref. 0,209: el paquete tiene k ≠ 0)', meas: fmt(f.w, 4), ok: Math.abs(f.w / 0.2 - 1) < 0.1 },
        { label: 'amplitud', pred: '1/(2m) = 5 ± 15 % (ref. 4,77)', meas: fmt(f.amp, 3), ok: Math.abs(f.amp / 5 - 1) < 0.15 },
        { label: 'deriva del centro', pred: `⟨k²/E²⟩ ≈ 1/(2σ²m²) = ${fmt(dpred, 4)} ± 25 %`, meas: fmt(f.drift, 4), ok: Math.abs(f.drift / dpred - 1) < 0.25 },
      ], note: 'El temblor de Zitterbewegung es la interferencia entre las componentes de energía positiva y negativa del mismo paquete (ya mostrado en 1D por Kurzyński, 2008). Un paquete ↑ finito también deriva: su parte de energía positiva tiene más peso en k > 0 y la negativa en k < 0, y las dos avanzan hacia +x, a ⟨k²/E²⟩ ≈ 1/(2σ²m²). Con σ = 40 la deriva es pequeña; con σ = 12 tapa el temblor.',
      plot: { xlabel: 'paso', ylabel: 'x − x₀', series: [{ x: ts, y: xs, label: 'x(t)' }] }
    };
  }
});

addExperiment({
  id: 19, title: 'Dirac: velocidad relativista', desc: 'Paquetes de la banda +1 con k = 0,1, 0,3 y 0,6 (tira 1D, m = 0,1, σ = 40). Se compara v con k/√(k² + m²): nunca supera c.',
  async run(ctx) {
    const rows = []; let vmax = 0;
    for (const [j, k] of [[0, 0.1], [1, 0.3], [2, 0.6]]) {
      const u = scenarioUniverse('2d-2048x4', 2); u.set_mass(0.1); sliderSet('s-m', 0.1);
      u.inject_dirac_packet(600, 2, 40, k, 0, 1); let un = 600, last = u.center_of_mass(0); const ts = [], xs = [];
      await ctx.run(300, 6, s => { const c = u.center_of_mass(0); un += minImage(c - last, 2048); last = c; if (s >= 50) { ts.push(s); xs.push(un); } ctx.progress((j + s / 300) / 3, `k = ${k}`); });
      const v = linFit(ts, xs).b, pred = k / Math.hypot(k, 0.1); vmax = Math.max(vmax, v);
      const om = Math.acos(Math.cos(0.1) * Math.cos(k)), lat = Math.cos(0.1) * Math.sin(k) / Math.sin(om);
      rows.push({ label: `k = ${k}`, pred: `k/√(k² + m²) = ${fmt(pred, 4)} ± 3 % (red: ${fmt(lat, 4)})`, meas: fmt(v, 4), ok: Math.abs(v / pred - 1) < 0.03 });
    }
    rows.push({ label: 'velocidad máxima', pred: '≤ 1 = c', meas: fmt(vmax, 4), ok: vmax <= 1.0001 });
    return { id: 19, rows, note: 'La velocidad satura en c = 1 celda/paso: la caminata de Dirac tiene un cono de luz exacto.' };
  }
});

// ---------------------------------------------------------------- experimentos de electromagnetismo (§3.6, §3.7)
function rotationTracker(u, x, y, win) {
  const t = tracker(u, x, y, 0, win); t.update(); let prev = t.un.slice(), last = null, acc = 0; const ts = [], as = [];
  return { step(s) { t.update(); if (s % 10 === 0) { const vx = t.un[0] - prev[0], vy = t.un[1] - prev[1]; prev = t.un.slice(); const a = Math.atan2(vy, vx); if (last !== null) acc += wrapAngle(a - last); last = a; ts.push(s); as.push(acc); } }, rate() { return linFit(ts, as).b; }, pos: () => t.un };
}
function stripCentroid(u, x0, x1) { let s = 0, w = 0; for (let x = x0 + 1; x < x1; x++) { let e = 0; for (let y = 0; y < u.height(); y++) e += u.density_at(x, y, 0); s += e * x; w += e; } return s / w; }

addExperiment({
  id: 20, title: 'Aharonov–Bohm', desc: 'Un haz (k = 0,3, σ = 30) contra un muro de 8×8 que encierra un tubo de flujo, con Φ = 0, π/2 y π (256², q = 1, U(1) estático). Se acumula la intensidad en una pantalla en x = 200 durante 900 pasos.',
  async run(ctx) {
    const out = [];
    for (const [j, phi] of [[0, 0], [1, Math.PI / 2], [2, Math.PI]]) {
      const u = ctx.universe('2d-256'); u.set_g(0); sliderSet('s-g', 0);
      u.add_wall(120, 124, 0, 8, 8, 1); u.add_wall(120, 252, 0, 8, 8, 1); emOn(u, 1, 1, 0.25);
      if (phi) u.add_flux_tube(123, 127, phi);
      u.inject_wavepacket(40, 128, 0, 60, 1, 0.3, 0, 0, 0); const acc = new Float64Array(256);
      await ctx.run(900, 15, d => { for (let y = 0; y < 256; y++) acc[y] += u.density_at(200, y, 0); ctx.progress((j + d / 900) / 3, `Φ = ${phi.toFixed(2)}`); });
      const mean = (a, b) => { let s = 0; for (let y = a; y < b; y++) s += acc[y]; return s / (b - a); };
      out.push({ phi, r: mean(124, 132) / (0.5 * (mean(96, 104) + mean(152, 160))), prof: Array.from(acc) });
    }
    const ys = Array.from({ length: 256 }, (_, i) => i);
    return {
      id: 20, rows: [
        { label: 'centro/lados, Φ = 0', pred: '> 1, brillante (ref. 1,19)', meas: fmt(out[0].r, 3), ok: out[0].r > 1 },
        { label: 'centro/lados, Φ = π/2', pred: 'intermedia (ref. 0,51)', meas: fmt(out[1].r, 3), ok: out[1].r < out[0].r && out[1].r > out[2].r },
        { label: 'centro/lados, Φ = π', pred: '< 0,2, oscura (ref. 0,09)', meas: fmt(out[2].r, 3), ok: out[2].r < 0.2 },
      ], note: 'La onda nunca toca el campo magnético: el flujo está dentro del muro. Aun así, el potencial vector desplaza la interferencia (Aharonov y Bohm, 1959). Lo físico es el flujo encerrado, no la "cuerda de Dirac", que es un artefacto gauge invisible.',
      plot: { xlabel: 'y en la pantalla', ylabel: 'intensidad acumulada', series: out.map((o, i) => ({ x: ys, y: o.prof, label: `Φ = ${o.phi.toFixed(2)}`, color: ['#6cb6ff', '#c3e88d', '#f0883e'][i] })) }
    };
  }
});

addExperiment({
  id: 21, title: 'Ciclotrón', desc: 'Un paquete (σ = 6, k = 0,2) en un B uniforme con 16 cuantos de flujo (128², q = 1, estático). Se mide la velocidad de giro de su velocidad frente a q·B/m*.',
  async run(ctx) {
    const u = ctx.universe('2d-128'); u.set_g(0); sliderSet('s-g', 0); emOn(u, 1, 1, 0.25); u.set_uniform_magnetic_field(16);
    const b = u.uniform_field_b(16); u.inject_wavepacket(64, 64, 0, 12, 1, 0.2, 0, 0, 0);
    const rt = rotationTracker(u, 64, 64, 14); const xs = [], ys = [];
    await ctx.run(2400, 12, d => { rt.step(d); if (d % 10 === 0) { xs.push(rt.pos()[0]); ys.push(rt.pos()[1]); } ctx.progress(d / 2400); });
    const w = Math.abs(rt.rate()), pred = b / MS2;
    return {
      id: 21, rows: [{ label: 'ω_c', pred: `q·B/m* = ${e3(pred)} ± 5 % (ref. 98 %)`, meas: `${e3(w)} (${pct(w / pred)})`, ok: Math.abs(w / pred - 1) < 0.05 }],
      note: 'El paquete gira en un círculo: la fuerza de Lorentz aparece sola, de las fases de Peierls. El momento inicial lleva la fase gauge local e^{iq·A(r₀)·(r − r₀)}.',
      plot: { xlabel: 'x', ylabel: 'y', series: [{ x: xs, y: ys, label: 'órbita' }] }
    };
  }
});

addExperiment({
  id: 22, title: 'Coulomb en 2D', desc: 'Solitones de norma 600 y 300 con la misma carga (q = 4·10⁻³, κ = 0,25, dinámico), a 30, 45 y 60 celdas, menos el control con q = 0. Se repelen y a·d es constante (la ley 1/d de 2D).',
  async run(ctx) {
    const rows = [], ad = [];
    for (let j = 0; j < 3; j++) {
      const d = [30, 45, 60][j]; const xs = Math.round(128 - d / 2), xt = xs + d; const acc = [];
      for (const q of [0.004, 0]) {
        const u = ctx.universe('2d-256'); u.inject_energy_blob(xs, 128, 0, 6, 600); u.inject_energy_blob(xt, 128, 0, 6, 300);
        await ctx.run(300, 30, s => ctx.progress((j + (q ? 0 : 0.5) + 0.15 * s / 300) / 3, 'relajando'));
        emOn(u, 2, q, 0.25); const t = tracker(u, xt, 128, 0, 12); t.update(); const ts = [], xx = [];
        await ctx.run(800, 16, s => { t.update(); if (s % 4 === 0) { ts.push(s); xx.push(t.un[0]); } ctx.progress((j + (q ? 0 : 0.5) + 0.15 + 0.35 * s / 800) / 3, `d = ${d}`); });
        acc.push(2 * quadFit(ts, xx).c);
      }
      const ef = withAux(auxUniverse(256, 256, 1), (src) => {
        src.inject_energy_blob(xs, 128, 0, 6, 600); src.set_em(2, 0.004, 0.25);
        return 0.5 * (src.link_e(xt - 1, 128, 0, 0) + src.link_e(xt, 128, 0, 0));
      });
      const a = acc[0] - acc[1], pred = 0.004 * ef / MS2; ad.push(a * d);
      rows.push({ label: `d = ${d}`, pred: `repulsión, 0,5–1,1 × ${e3(pred)} (ref. 0,64–0,77)`, meas: `${e3(a)} (${fmt(a / pred, 3)})`, ok: a > 0 && a / pred > 0.5 && a / pred < 1.1 });
    }
    const m = ad.reduce((s, v) => s + v, 0) / 3; const sp = Math.max(...ad.map(v => Math.abs(v / m - 1)));
    rows.push({ label: 'a·d', pred: 'constante ± 20 % (ref. ±5 %)', meas: ad.map(e3).join(', '), ok: sp < 0.2 });
    return { id: 22, rows, note: 'En 2D la ley de Coulomb es logarítmica: la fuerza cae como 1/d. La predicción usa el campo de Gauss de la fuente sola en la red del toro.' };
  }
});

addExperiment({
  id: 23, title: 'Fotón', desc: 'Un pulso gaussiano de A_y (σ = 8) en 256² con q = 0 y κ = 0,25: se parte en dos que viajan a ±√κ.',
  async run(ctx) {
    const u = ctx.universe('2d-256'); emOn(u, 2, 0, 0.25); u.add_photon_pulse(64, 8, 0.01, 1); $('color-mode').value = '4'; u.set_render_mode(4);
    const ts = [], xs = [];
    const peak = () => { let b = [-Infinity, 64]; for (let x = 64; x < 192; x++) { const v = u.link_a(x, 10, 0, 1); if (v > b[0]) b = [v, x]; } const a = u.link_a(b[1] - 1, 10, 0, 1), c = u.link_a(b[1] + 1, 10, 0, 1); const den = a - 2 * b[0] + c; return b[1] + (Math.abs(den) > 1e-300 ? 0.5 * (a - c) / den : 0); };
    await ctx.run(200, 4, d => { if (d >= 40) { ts.push(d); xs.push(peak()); } ctx.progress(d / 200); });
    const v = linFit(ts, xs).b;
    return {
      id: 23, rows: [{ label: 'velocidad', pred: '√κ = 0,5 ± 3 % (ref. 0,5000)', meas: fmt(v, 4), ok: Math.abs(v / 0.5 - 1) < 0.03 }],
      note: 'En 2D el fotón tiene una sola polarización. Su velocidad c_γ = √κ es un parámetro: en el escenario materia, 0,5·c.'
    };
  }
});

addExperiment({
  id: 24, title: 'Invariancia gauge (demostración)', desc: 'Dos solitones cargados en movimiento (128², q = 0,05, dinámico). A mitad de la simulación, una copia recibe una transformación gauge aleatoria (χ de amplitud 3). La imagen no cambia.',
  async run(ctx) {
    const u = ctx.universe('2d-128'); u.inject_wavepacket(40, 64, 0, 6, 300, 0.2, 0, 0, 0); u.inject_wavepacket(88, 64, 0, 6, 300, -0.2, 0.05, 0, 1); emOn(u, 2, 0.05, 0.25);
    await ctx.run(500, 20, d => ctx.progress(0.5 * d / 500));
    // copia exacta (materia y enlaces) y transformación gauge aleatoria sobre la copia
    const { dmax, r1, r2 } = await withAuxAsync(auxUniverse(128, 128, 1), async (v) => {
      v.set_g(0.1); v.copy_field_from(u); v.copy_em_from(u); v.apply_random_gauge_transform(3, 24);
      await ctx.run(500, 20, d => { v.step(); ctx.progress(0.5 + 0.5 * d / 500); });
      let dm = 0; for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) dm = Math.max(dm, Math.abs(u.density_at(x, y, 0) - v.density_at(x, y, 0)));
      return { dmax: dm, r1: u.gauss_residual(), r2: v.gauss_residual() };
    });
    return {
      id: 24, rows: [
        { label: 'diferencia máxima de densidad', pred: '~10⁻¹⁵ en f64 (aquí la materia es f32: ~10⁻⁷)', meas: e3(dmax), ok: dmax < 1e-4 },
        { label: 'residuo de Gauss (original / transformada)', pred: 'pequeño', meas: `${e3(r1)} / ${e3(r2)}`, ok: r1 < 1e-4 && r2 < 1e-4 },
      ], note: 'ψ → e^{iqχ}ψ y A → A + ∇χ: la física no cambia. Las densidades, |E|, B y el residuo de Gauss son invariantes gauge.'
    };
  }
});

addExperiment({
  id: 25, title: 'Espín ½: fuerza constante', desc: 'Un paquete de la banda +1 en reposo (σ = 60, tira de 2048×4, m = 0,1) con un E uniforme de q·E = 10⁻³. x(t) frente a la hipérbola relativista y a la parábola de Newton.',
  async run(ctx) {
    const u = scenarioUniverse('2d-2048x4', 2); u.set_mass(0.1); sliderSet('s-m', 0.1);
    u.inject_dirac_packet(300, 2, 60, 0, 0, 1); emOn(u, 1, 1, 1, 2); u.set_uniform_electric_field(1e-3, 0, 0);
    const x0 = stripCentroid(u, 100, 1300); const ts = [0], xs = [0], hyp = [0], newt = [0]; let vmax = 0, last = x0, worst = 0;
    await ctx.run(500, 10, t => {
      const c = stripCentroid(u, 100, 1300); if (t % 10 === 0) { vmax = Math.max(vmax, (c - last) / 10); last = c; }
      const h = (Math.sqrt(0.01 + (1e-3 * t) ** 2) - 0.1) / 1e-3; ts.push(t); xs.push(c - x0); hyp.push(h); newt.push(0.5 * 1e-3 * t * t / 0.1);
      if (t >= 125) worst = Math.max(worst, Math.abs((c - x0) / h - 1)); ctx.progress(t / 500);
    });
    return {
      id: 25, rows: [
        { label: 'x(t) frente a la hipérbola (t ≥ 125)', pred: '± 6 % (ref. ≤ 2,8 %)', meas: `error máx. ${pct(worst)}`, ok: worst < 0.06 },
        { label: 'velocidad máxima del centroide', pred: '< 1 = c (ref. 0,978)', meas: fmt(vmax, 4), ok: vmax < 1 },
        { label: 'Newton en t = 500', pred: 'saldría ~3 veces más lejos', meas: `${fmt(newt[newt.length - 1], 0)} frente a ${fmt(xs[xs.length - 1], 0)} celdas`, ok: null },
      ], note: 'Movimiento hiperbólico: la velocidad se acerca a c sin superarla. El E uniforme es un campo externo (A crece como −E·t), sin reacción.',
      plot: { xlabel: 'paso', ylabel: 'x − x₀', series: [{ x: ts, y: xs, label: 'medida' }, { x: ts, y: hyp, label: 'relativista', color: '#8b95a7', dash: true }, { x: ts, y: newt, label: 'Newton', color: '#f0883e', dash: true }] }
    };
  }
});

addExperiment({
  id: 26, title: 'Pares de Schwinger (Landau–Zener)', desc: 'Un paquete de la banda −1 (el "mar de Dirac") con k₀ = −0,6, empujado a través de k = 0 con q·E = 0,005–0,04 (1024×4, σ = 80). Población final de la banda +1 frente a exp(−π·m²/(q·E)).',
  async run(ctx) {
    const rows = [], qe = [0.005, 0.01, 0.02, 0.04], ps = [], pr = [];
    for (let j = 0; j < qe.length; j++) {
      const u = scenarioUniverse('2d-1024x4', 2); u.set_mass(0.1); sliderSet('s-m', 0.1);
      u.inject_dirac_packet(512, 2, 80, -0.6, 0, -1); emOn(u, 1, 1, 1, 2); u.set_uniform_electric_field(qe[j], 0, 0);
      const T = Math.round(1.2 / qe[j]); await ctx.run(T, 4, d => ctx.progress((j + d / T) / qe.length, `q·E = ${qe[j]}`));
      const p = u.dirac_band_population(), pred = Math.exp(-Math.PI * 0.01 / qe[j]); ps.push(p); pr.push(pred);
      rows.push({ label: `q·E = ${qe[j]}`, pred: `${fmt(pred, 4)} ± 5 %`, meas: fmt(p, 4), ok: Math.abs(p / pred - 1) < 0.05 });
    }
    return {
      id: 26, rows, note: 'Esta probabilidad es el exponente de Schwinger por modo. Pero aquí no se crea ningún par: es una sola partícula que cambia de banda; un par partícula-antipartícula solo aparece al cuantizar el campo (el laboratorio de pares, §2.23).',
      plot: { xlabel: 'q·E', ylabel: 'P(+1)', series: [{ x: qe, y: ps, points: true, label: 'medida' }, { x: qe, y: pr, label: 'exp(−πm²/qE)', color: '#8b95a7', dash: true }] }
    };
  }
});

addExperiment({
  id: 27, title: 'Niveles de Landau: espín ½ frente a escalar', desc: 'Espectro por autocorrelación en un B uniforme (48², 12 cuantos, 4096 pasos). Dirac: ±√(m² + 2n·q·B), con n = 0 solo en +m. Caminata escalar: m + (n + ½)·q·B/m*.',
  async run(ctx) {
    const u = scenarioUniverse('2d-48', 2); u.set_mass(0.1); sliderSet('s-m', 0.1); emOn(u, 1, 1, 1, 2); u.set_uniform_magnetic_field(12);
    const qb = u.uniform_field_b(12); u.start_autocorrelation(42);
    await ctx.run(4095, 64, d => ctx.progress(0.5 * d / 4095, 'Dirac'));
    const peaks = (uu, frac) => { const nb = uu.autocorrelation_spectrum(); const sp = f32view(uu.autocorrelation_spectrum_ptr(), 2 * nb); let mx = 0; for (let j = 0; j < nb; j++) mx = Math.max(mx, sp[2 * j + 1]); const out = []; for (let j = 1; j < nb - 1; j++) { const s = sp[2 * j + 1]; if (s > frac * mx && s >= sp[2 * j - 1] && s > sp[2 * j + 3]) out.push(sp[2 * j]); } return { out, sp, nb }; };
    const pd = peaks(u, 0.02); const near = (e) => pd.out.reduce((b, p) => Math.abs(p - e) < Math.abs(b - e) ? p : b, Infinity);
    const rows = [];
    for (let n = 1; n <= 3; n++) { const e = Math.sqrt(0.01 + 2 * n * qb); const a = near(e), b = near(-e); rows.push({ label: `Dirac n = ${n}`, pred: `±${fmt(e, 4)} ± 1,5 %`, meas: `${fmt(a, 4)} / ${fmt(b, 4)}`, ok: Math.abs(a / e - 1) < 0.015 && Math.abs(b / -e - 1) < 0.015 }); }
    const z = near(0.1), zn = pd.out.some(p => Math.abs(p + 0.1) < 0.01);
    rows.push({ label: 'Dirac n = 0', pred: 'solo en +m = 0,1 (g = 2)', meas: `${fmt(z, 4)}; en −m: ${zn ? 'sí' : 'no'}`, ok: Math.abs(z / 0.1 - 1) < 0.015 && !zn });
    const v = ctx.universe('2d-48'); v.set_g(0); sliderSet('s-g', 0); emOn(v, 1, 1, 0.25); v.set_uniform_magnetic_field(12); v.start_autocorrelation(43);
    await ctx.run(4095, 64, d => ctx.progress(0.5 + 0.5 * d / 4095, 'escalar'));
    const ps = peaks(v, 0.02).out.filter(p => p > 0.5).sort((a, b) => a - b);
    for (let n = 0; n < 3; n++) { const e = 0.5 + (n + 0.5) * qb / MS2; rows.push({ label: `escalar n = ${n}`, pred: `${fmt(e, 4)} ± 1 %`, meas: fmt(ps[n], 4), ok: Math.abs(ps[n] / e - 1) < 0.01 }); }
    const r = (ps[0] - 0.5) / (ps[1] - ps[0]);
    rows.push({ label: 'escalar: (E₀ − m)/(E₁ − E₀)', pred: '0,5 ± 0,1 (el ½ del punto cero)', meas: fmt(r, 3), ok: Math.abs(r - 0.5) < 0.1 });
    return { id: 27, rows, note: 'En Dirac el punto cero se cancela con la energía de Zeeman: el nivel n = 0 en +m sin compañero en −m es la huella de g = 2 (como en el grafeno, Novoselov et al., 2005). La partícula sin espín tiene niveles equiespaciados con el ½ del punto cero. Cada nivel de Dirac aparece dos veces (dos subredes).' };
  }
});

addExperiment({
  id: 28, title: 'Ciclotrón relativista', desc: 'Paquetes de la banda +1 (σ = 20) con k = 0,15, 0,2 y 0,3 en un B uniforme (256², 32 cuantos). ω_c frente a q·B/E (relativista) y q·B/m.',
  async run(ctx) {
    const rows = [];
    for (let j = 0; j < 3; j++) {
      const k = [0.15, 0.2, 0.3][j]; const u = scenarioUniverse('2d-256', 2); u.set_mass(0.1); sliderSet('s-m', 0.1); emOn(u, 1, 1, 1, 2); u.set_uniform_magnetic_field(32);
      const qb = u.uniform_field_b(32), E = Math.hypot(0.1, k); u.inject_dirac_packet(128, 128, 20, k, 0, 1);
      const steps = Math.round(1.5 * 2 * Math.PI * E / qb); const rt = rotationTracker(u, 128, 128, 40);
      await ctx.run(steps, 8, d => { rt.step(d); ctx.progress((j + d / steps) / 3, `k = ${k}`); });
      const w = Math.abs(rt.rate()), r = w * E / qb;
      rows.push({ label: `k = ${k}: ω_c·E/(qB)`, pred: `0,9–1,05 (ref. 0,94–0,96); q·B/m sería ${fmt(E / 0.1, 2)}× mayor`, meas: fmt(r, 3), ok: r > 0.9 && r < 1.05 });
    }
    return { id: 28, rows, note: 'La frecuencia de ciclotrón relativista es q·B/E: la masa que gira es la energía, no la masa en reposo.' };
  }
});

addExperiment({
  id: 29, title: 'Gauss e invariancia gauge con espinores', desc: 'Dos paquetes de Dirac cargados (q = 1, κ = 1, s = 2, dinámico, 128²) y una copia con una transformación gauge aleatoria al inicio, 1000 pasos.',
  async run(ctx) {
    const build = (u, g) => { u.inject_dirac_packet(40, 64, 6, 0.3, 0, 1); u.inject_dirac_packet(88, 70, 6, -0.2, 0.1, 1); u.set_field_substeps(2); u.set_em(2, 1, 1); if (g) u.apply_random_gauge_transform(3, 5); };
    const u = scenarioUniverse('2d-128', 2); u.set_mass(0.1); build(u, false); setEMUI(2, 1, 1, 2);
    let worst = 0; let dmax = 0, rmax = 0;
    await withAuxAsync(auxUniverse(128, 128, 1), async (v) => {
      v.set_scenario(2); v.set_mass(0.1); build(v, true);
      await ctx.run(1000, 10, d => { v.step(); if (d % 50 === 0) worst = Math.max(worst, u.gauss_residual()); ctx.progress(d / 1000); });
      for (let y = 0; y < 128; y++) for (let x = 0; x < 128; x++) { const a = u.density_at(x, y, 0); rmax = Math.max(rmax, a); dmax = Math.max(dmax, Math.abs(a - v.density_at(x, y, 0))); }
    });
    return {
      id: 29, rows: [
        { label: 'residuo de Gauss', pred: '< 10⁻³·max ρ en f32 (ref. 4,6e-16 en f64)', meas: e3(worst), ok: worst < 1e-3 * rmax },
        { label: 'diferencia de densidades con la copia', pred: '< 10⁻³·max ρ en f32', meas: e3(dmax), ok: dmax < 1e-3 * rmax },
      ], note: 'M y H conservan la densidad de cada celda y las corrientes se toman antes de cada salto, así que la continuidad y la ley de Gauss son exactas (salvo el redondeo de la materia en f32).'
    };
  }
});

addExperiment({
  id: 30, title: 'Fotones en 3D: dos polarizaciones', desc: 'Pulsos de A_y y de A_z que viajan en x (256×8×8, κ = 0,25) y un A_x longitudinal. Los transversales avanzan a √κ; el longitudinal es gauge puro y no se mueve.',
  async run(ctx) {
    const rows = [];
    for (const [j, ax] of [[0, 1], [1, 2]]) {
      const u = ctx.universe('3d-256x8x8'); emOn(u, 2, 0, 0.25); u.add_photon_pulse(64, 8, 0.01, ax); const ts = [], xs = [];
      const peak = () => { let b = [-Infinity, 64]; for (let x = 64; x < 192; x++) { const v = u.link_a(x, 3, 3, ax); if (v > b[0]) b = [v, x]; } const a = u.link_a(b[1] - 1, 3, 3, ax), c = u.link_a(b[1] + 1, 3, 3, ax); const den = a - 2 * b[0] + c; return b[1] + (Math.abs(den) > 1e-300 ? 0.5 * (a - c) / den : 0); };
      await ctx.run(200, 4, d => { if (d >= 40) { ts.push(d); xs.push(peak()); } ctx.progress((j + d / 200) / 3); });
      const v = linFit(ts, xs).b; rows.push({ label: `polarización ${ax === 1 ? 'y' : 'z'}`, pred: '√κ = 0,5 ± 2 %', meas: fmt(v, 4), ok: Math.abs(v / 0.5 - 1) < 0.02 });
    }
    const u = ctx.universe('3d-256x8x8'); emOn(u, 2, 0, 0.25); u.add_photon_pulse(128, 8, 0.01, 0); const a0 = u.link_a(128, 3, 3, 0);
    await ctx.run(200, 4, d => ctx.progress((2 + d / 200) / 3, 'longitudinal'));
    let emax = 0; for (let x = 0; x < 256; x++) emax = Math.max(emax, Math.abs(u.link_e(x, 3, 3, 0)));
    rows.push({ label: 'A_x longitudinal tras 200 pasos', pred: 'E = 0 y A sin cambios', meas: `E máx ${e3(emax)}, ΔA ${e3(Math.abs(u.link_a(128, 3, 3, 0) - a0))}`, ok: emax === 0 && u.link_a(128, 3, 3, 0) === a0 });
    return { id: 30, rows, note: 'En 3D el fotón tiene dos polarizaciones transversales; el modo longitudinal es gauge puro (B = 0) y no se propaga. La estabilidad exige κ ≤ s²/dim (⅓ en 3D con s = 1).' };
  }
});

addExperiment({
  id: 31, title: 'Coulomb en 3D (1/d²)', desc: 'Un solitón de prueba de norma 3000 (64³, relajado 200 pasos) frente a una carga externa de 13 (σ = 2) a 12, 16 y 20 celdas, con q = 0,01 y el control q = 0. Tarda unos minutos.',
  async run(ctx) {
    const u0 = ctx.universe('3d-64'); u0.inject_energy_blob(32, 32, 32, 6, 3000);
    await ctx.run(200, 4, d => ctx.progress(0.1 * d / 200, 'relajando'));
    const rows = [], ad2 = []; const ds = [12, 16, 20];
    await withAuxAsync(auxUniverse(64, 64, 64), async (base) => {
      base.copy_field_from(u0);
      for (let j = 0; j < ds.length; j++) {
        const d = ds[j]; const acc = []; let field = 0;
        for (const q of [0.01, 0]) {
          const u = S.u; u.copy_field_from(base); u.clear_em(); emOn(u, 2, q, 0.25); u.add_static_charge(32 - d, 32, 32, 13, 2);
          const t = tracker(u, 32, 32, 32, 10); t.update();
          if (q) {
            field = withAux(auxUniverse(64, 64, 64), (s) => {
              s.set_em(2, q, 0.25); s.add_static_charge(32 - d, 32, 32, 13, 2);
              const x = Math.round(t.pos[0]);
              return 0.5 * (s.link_e(x - 1, 32, 32, 0) + s.link_e(x, 32, 32, 0));
            });
          }
          const ts = [0], xs = [t.un[0]];
          await ctx.run(400, 4, s => { t.update(); if (s % 4 === 0) { ts.push(s); xs.push(t.un[0]); } ctx.progress(0.1 + 0.9 * (j + (q ? 0 : 0.5) + 0.5 * s / 400) / ds.length, `d = ${d}`); });
          acc.push(2 * quadFit(ts, xs).c);
        }
        const a = acc[0] - acc[1], pred = 0.01 * field / MS3; ad2.push(a * d * d);
        rows.push({ label: `d = ${d}`, pred: `repulsión, 0,75–1,05 × ${e3(pred)} (ref. 83–93 %)`, meas: `${e3(a)} (${fmt(a / pred, 3)})`, ok: a > 0 && a / pred > 0.75 && a / pred < 1.05 });
      }
    });
    S.u.clear_em();
    const m = ad2.reduce((s, v) => s + v, 0) / ad2.length, sp = Math.max(...ad2.map(v => Math.abs(v / m - 1)));
    rows.push({ label: 'a·d²', pred: 'constante ± 10 % (ref. ±4 %)', meas: ad2.map(e3).join(', '), ok: sp < 0.1 });
    return { id: 31, rows, note: 'La carga externa es fija (un núcleo infinitamente pesado), así que no hay fuerzas de contacto entre solitones 3D. La predicción usa el campo de red en el toro y la masa de banda m* = 1,64.' };
  }
});

addExperiment({
  id: 60, title: 'Paradoja de Klein', desc: 'Tira 1D de 3000 celdas, m = 0,1, paquete de la banda +1 con k = 0,25 (σ = 60) contra un escalón V₀ = 0,1, 0,25, 0,5 y 0,8. Transmisión frente a la fórmula del escalón de Dirac.',
  async run(ctx) {
    const rows = [], refs = [0.979, 0, 0.838, 0.920], vs = [0.1, 0.25, 0.5, 0.8];
    for (let j = 0; j < 4; j++) {
      const u = scenarioUniverse('2d-3000x1', 2); u.set_mass(0.1); sliderSet('s-m', 0.1);
      u.add_barrier(1500, 0, 0, 1400, 1, 1, vs[j]); u.inject_dirac_packet(1100, 0, 60, 0.25, 0, 1);
      await ctx.run(800, 40, d => ctx.progress((j + d / 800) / 4, `V₀ = ${vs[j]}`));
      let t = 0; for (let x = 1500; x < 2900; x++) t += u.density_at(x, 0, 0); t /= u.total_norm();
      rows.push({ label: `V₀ = ${vs[j]}`, pred: `${refs[j]}${j === 1 ? ' (zona prohibida)' : j >= 2 ? ' (V₀ > E + m)' : ''}`, meas: fmt(t, 4), ok: j === 1 ? t < 0.01 : Math.abs(t - refs[j]) < 0.03 });
    }
    return { id: 60, rows, note: 'Con V₀ > E + m el paquete atraviesa el escalón hacia estados de energía negativa (Klein, 1929). La lectura cuántica (creación de pares en el escalón) aquí no ocurre: es una sola partícula.' };
  }
});

addExperiment({
  id: 61, title: 'Dilatación temporal', desc: 'Paquetes de la banda +1 (m = 0,2, σ = 50) con k = 0, 0,1, 0,2 y 0,4: la frecuencia del "reloj" (la fase en el centroide que se mueve) frente a ω − k·v de la red y a m/γ del continuo.',
  async run(ctx) {
    const rows = [], ks = [0, 0.1, 0.2, 0.4];
    for (let j = 0; j < ks.length; j++) {
      const k = ks[j]; const u = scenarioUniverse('2d-2048x4', 2); u.set_mass(0.2); sliderSet('s-m', 0.2);
      u.inject_dirac_packet(600, 2, 50, k, 0, 1); let last = null, acc = 0; const ts = [], ph = [];
      await ctx.run(400, 10, s => { const xc = stripCentroid(u, 0, 2047); const a = u.local_phase(xc, 2, 0, 50, k, 0, 0); if (last !== null) acc += wrapAngle(a - last); last = a; if (s >= 100) { ts.push(s); ph.push(acc); } ctx.progress((j + s / 400) / ks.length, `k = ${k}`); });
      const clock = -linFit(ts, ph).b;
      const om = Math.acos(Math.cos(0.2) * Math.cos(k)), v = k === 0 ? 0 : Math.cos(0.2) * Math.sin(k) / Math.sin(om);
      const lat = om - k * v, vc = k / Math.hypot(k, 0.2), cont = 0.2 * Math.sqrt(1 - vc * vc);
      rows.push({ label: `k = ${k}`, pred: `ω − k·v = ${fmt(lat, 5)} ± 0,5 % (ref. +0,2–0,4 %); m/γ = ${fmt(cont, 5)}`, meas: `${fmt(clock, 5)} (${(100 * (clock / lat - 1)).toFixed(2)} %)`, ok: Math.abs(clock / lat - 1) < 0.005 });
    }
    return { id: 61, rows, note: 'El reloj que viaja con el paquete marca m/γ: la dilatación temporal de la relatividad especial, con la corrección de red ω − k·v. Un paquete finito (σ = 50) tiene una dispersión en k que sube su frecuencia media en ⟨δk²⟩·ω″/2 ≈ +0,25 %: de ahí el pequeño exceso, como en la referencia.' };
  }
});

addExperiment({
  id: 68, title: 'Magnetostática y antena (3D)', desc: 'κ = 1, s = 2. Dos corrientes antiparalelas de 10⁻³ (96×96×4) con el campo relajado (amortiguamiento dentro de los subpasos): B frente a la magnetostática de red. Después, un elemento de corriente que oscila (ω = 0,3) en 96³ con capa absorbente: |E| en el ecuador frente al dipolo de Hertz.',
  async run(ctx) {
    const u = ctx.universe('3d-96x96x4'); u.set_field_substeps(2); emOn(u, 2, 0, 1, 2); u.set_relaxation(0.02);
    for (let z = 0; z < 4; z++) { u.add_static_current(36, 48, z, 2, 1e-3); u.add_static_current(60, 48, z, 2, -1e-3); }
    $('color-mode').value = '4'; u.set_render_mode(4);
    await ctx.run(3000, 60, d => ctx.progress(0.4 * d / 3000, 'relajando'));
    // Biot–Savart del continuo periódico es la referencia lejana; aquí, la de una línea: B ≈ I/(2πκr)
    const rows = [];
    // Biot–Savart del continuo periódico con media nula: suma sobre las imágenes de las dos líneas
    // menos su promedio en la celda (la suma de imágenes de un dipolo deja un campo uniforme)
    const L = 96, M = 12;
    const byImg = (px, py) => { let by = 0; for (let i = -M; i <= M; i++) for (let j = -M; j <= M; j++) for (const [wx, I] of [[36, 1e-3], [60, -1e-3]]) { const dx = px - (wx + i * L), dy = py - (48 + j * L); by += I / (2 * Math.PI) * dx / (dx * dx + dy * dy); } return by; };
    let byMean = 0; for (let y = 0; y < L; y += 2) for (let x = 0; x < L; x += 2) byMean += byImg(x + 0.25, y + 0.25); byMean /= (L / 2) * (L / 2);
    const bsPeriodic = (px, py) => Math.abs(byImg(px, py) - byMean);
    for (const x of [31, 27, 19]) {
      // la plaqueta B_zx(x) está centrada en x + ½
      const r1 = 36 - (x + 0.5); const b = Math.abs(u.plaquette_field(x, 48, 1, 2, 0)); const pred = bsPeriodic(x + 0.5, 48);
      rows.push({ label: `|B| a r = ${r1}`, pred: `Biot–Savart periódico ${e3(pred)} (ref. razón 1,04, 1,014, 1,004) ± 10 %`, meas: `${e3(b)} (${fmt(b / pred, 3)})`, ok: Math.abs(b / pred - 1) < 0.1 });
    }
    // antena dipolar
    const a = ctx.universe('3d-96'); a.set_field_substeps(2); emOn(a, 2, 0, 1, 2); a.set_absorbing_layer(24, 0.08);
    a.add_static_current(48, 48, 48, 2, 1e-3); a.set_current_oscillation(0.3);
    const rs = [6, 9, 12, 15], hi = rs.map(() => -Infinity), lo = rs.map(() => Infinity);
    // amplitud = (máx − mín)/2: el arranque con sin(ωt) deja un dipolo estático de fondo
    await ctx.run(160, 2, d => { if (d > 90) rs.forEach((r, i) => { const e = a.link_e(48 + r, 48, 48, 2); hi[i] = Math.max(hi[i], e); lo[i] = Math.min(lo[i], e); }); ctx.progress(0.4 + 0.6 * d / 160, 'antena'); });
    const amp = rs.map((_, i) => 0.5 * (hi[i] - lo[i]));
    const kk = 0.3009, p0 = 1e-3 / 0.3;
    rs.forEach((r, i) => {
      const re = kk * kk / r - 1 / (r ** 3), im = kk / (r * r); const pred = p0 / (4 * Math.PI) * Math.hypot(re, im);
      rows.push({ label: `|E| ecuatorial a r = ${r}`, pred: `dipolo de Hertz ${e3(pred)} ± 20 % (ref. 1,14–0,99)`, meas: `${e3(amp[i])} (${fmt(amp[i] / pred, 3)})`, ok: Math.abs(amp[i] / pred - 1) < 0.2 });
    });
    return { id: 68, rows, note: 'La magnetostática exacta de la red (κ·rot B = J) tiende a Biot–Savart lejos de los hilos. El amortiguamiento tiene que ir dentro de cada subpaso del leapfrog. La antena comprueba la radiación de una corriente dada: como Maxwell es lineal en J y la corriente de la caminata cumple la continuidad, eso cubre también la radiación de la materia.' };
  }
});

addExperiment({
  id: 69, title: 'Cherenkov', desc: 'Una carga de Dirac de norma 1 (σ = 6) con k = 0,3 (v = 0,95) y el campo dinámico, con c_γ = 0,5 (más lenta que la carga) y con c_γ = 1 (control), en 1024×512 durante 360 pasos. Energía del campo por ángulo alrededor de la carga (60 < r < 200) en sectores de ±60° detrás y delante, y ángulo del máximo frente al de Mach.',
  async run(ctx) {
    const res = {};
    for (const [j, cg] of [[0, 0.5], [1, 1]]) {
      const u = scenarioUniverse('2d-1024x512', 2); u.set_mass(0.1); sliderSet('s-m', 0.1);
      u.inject_dirac_packet(200, 256, 6, 0.3, 0, 1); emOn(u, 2, 1, cg * cg, 2);
      $('color-mode').value = '4'; u.set_render_mode(4);
      await ctx.run(360, 6, d => ctx.progress((j + d / 360) / 2, `c_γ = ${cg}`));
      u.compute_field_energy_density();
      // la carga: centroide de la densidad en una ventana alrededor de su posición prevista (v_x, v_y de §2.8)
      let px = 200 + 0.95 * 360, py = 256 - 0.0946 * 360;
      for (let it = 0; it < 3; it++) { const nx = u.centroid_window(0, px, py, 0, 40, 2), ny = u.centroid_window(1, px, py, 0, 40, 2); px = nx; py = ny; }
      const W = u.width(), H = u.height();
      const ed = f32view(u.field_energy_density_ptr(), W * H);
      const bins = new Float64Array(72); let back = 0, front = 0;
      for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { const dx = minImage(x - px, W), dy = minImage(y - py, H), r = Math.hypot(dx, dy); if (r < 60 || r > 200) continue; const e = ed[y * W + x]; const ang = Math.atan2(dy, dx); bins[Math.floor((ang + Math.PI) / (2 * Math.PI) * 72) % 72] += e; const deg = Math.abs(ang) * 180 / Math.PI; if (deg > 120) back += e; else if (deg < 60) front += e; }
      let best = [0, 0]; for (let b = 0; b < 72; b++) { const ang = -180 + (b + 0.5) * 5; if (ang > 0 && bins[b] > best[0]) best = [bins[b], ang]; }
      res[cg] = { back, front, ang: best[1], bins: Array.from(bins) };
    }
    const mach = 180 - Math.asin(0.5 / 0.95) * 180 / Math.PI, a = res[0.5], c = res[1];
    return {
      id: 69, rows: [
        { label: 'energía detrás/delante, c_γ = 0,5', pred: '≫ 1: el cono va detrás (ref. 4,7)', meas: fmt(a.back / a.front, 1), ok: a.back / a.front > 2 },
        { label: 'ángulo del máximo (lado y > 0), c_γ = 0,5', pred: `Mach: 180° − arcsin(c_γ/v) = ${fmt(mach, 1)}° ± 10° (ref. 146–150°)`, meas: `${fmt(a.ang, 1)}°`, ok: Math.abs(a.ang - mach) < 10 },
        { label: 'energía detrás, c_γ = 0,5 frente al control', pred: '≫ 1: la estela de Cherenkov', meas: fmt(a.back / c.back, 1), ok: a.back / c.back > 3 },
        { label: 'energía delante, c_γ = 0,5 frente al control', pred: '≈ 1 (± 30 %): delante de la carga no llega nada en ningún caso', meas: fmt(a.front / c.front, 3), ok: Math.abs(a.front / c.front - 1) < 0.3 },
        { label: 'ángulo del máximo (lado y > 0), control c_γ = 1', pred: '≈ 90° ± 20°: el campo contraído de Lorentz, sin máximo en el ángulo de Mach', meas: `${fmt(c.ang, 1)}°`, ok: Math.abs(c.ang - 90) < 20 },
        { label: 'energía detrás/delante, control c_γ = 1', pred: 'ref. 0,90 (ver la nota)', meas: fmt(c.back / c.front, 2), ok: null },
      ], note: 'Una carga más rápida que sus propios fotones deja detrás un cono de Cherenkov: con c_γ = 0,5, la energía del sector de detrás es muchas veces la del control, y la de delante es la misma. Por eso, en el escenario Dirac, la luz y la materia tienen que compartir el cono de luz (c_γ = c, κ = 1, s = 2). La razón detrás/delante del control no es la de la referencia (0,90): la carga arranca de golpe y su campo solo existe dentro del círculo de luz del punto de partida. Para llegar a 60 celdas por delante de una carga con v = 0,95 hacen falta 60/(c − v) = 1200 pasos, así que delante queda el campo estático del punto de partida. La caminata 2D no es simétrica ante y → −y (§2.8), así que en el otro lado domina otra estructura.',
      plot: { xlabel: 'ángulo (°)', ylabel: 'energía del campo', series: [{ x: a.bins.map((_, b) => -180 + (b + 0.5) * 5), y: a.bins, label: 'c_γ = 0,5' }, { x: c.bins.map((_, b) => -180 + (b + 0.5) * 5), y: c.bins, label: 'c_γ = 1', color: '#f0883e' }, { x: [mach, mach], y: [0, Math.max(...a.bins)], label: 'Mach', color: '#8b95a7', dash: true }] }
    };
  }
});
}
