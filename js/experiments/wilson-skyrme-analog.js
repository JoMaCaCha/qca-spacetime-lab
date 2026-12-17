// Wilson–Dirac 3D, Skyrmions, Anomalous Floquet, and Analog Gravity (Exps 95–107).

import {
  $,
  linFit,
  fmt,
  e3,
  unruhModeTemperature,
} from '../utils.js';

export function registerWilsonSkyrmeAnalog(api) {
  const {
    S,
    addExperiment,
    scenarioUniverse,
    f32view,
    f64view,
    plLab,
    runInWorker,
    analogConfigure,
    higgsPred,
    yieldFrame: nextFrame,
  } = api;

// ---------------------------------------------------------------- experimentos de la fase 10
addExperiment({
  id: 95, title: 'Un Dirac 3D sin dobladores', desc: 'Escenario 7 (r = 1): el espectro del paso en la celda de 2×2×2 (32 componentes) en K = 0 y en una rejilla de 16³ momentos de celda con dt = 0,3 y 0,6; el orden simple frente al de Strang en k = (q, 0, q); y un paquete con el U(1) dinámico (16³, q = 0,5, A aleatorio, 60 pasos).',
  async run(ctx) {
    const rows = [], u = scenarioUniverse('3d-16', 7);
    for (const dt of [0.3, 0.6]) {
      u.set_scenario_twd(0.1, 1, dt, 0, false);
      const e0 = Array.from(u.twd_cell_spectrum(0, 0, 0, false)), light = e0.filter(e => Math.abs(e) < 1.5 * dt * 0.1 + 1e-9);
      let far = Infinity;
      for (let i = 0; i < 16; i++) { for (let j = 0; j < 16; j++) for (let k = 0; k < 16; k++) for (const e of u.twd_cell_spectrum(2 * Math.PI * i / 16, 2 * Math.PI * j / 16, 2 * Math.PI * k / 16, false)) far = Math.min(far, Math.PI - Math.abs(e)); if (i % 4 === 3) await nextFrame(); }
      const dbl = e0.filter(e => e > 1e-9).sort((a, b) => a - b).find(e => e > 2 * dt * 0.1);
      rows.push({ label: `dt = ${dt}: K = 0 y distancia a ±π`, pred: `cuatro estados en ±dt·m = ±${fmt(dt * 0.1, 3)} (un Dirac), dobladores en ±2,1·dt = ±${fmt(2.1 * dt, 3)}; ${dt < 0.5 ? 'sin pseudo-dobladores (ref. 1,31 de ±π)' : 'con dt = 0,6 los niveles casi tocan ±π (ref. 0,015): hace falta dt ≲ 0,5'}`, meas: `${light.length} estados en ±${fmt(Math.abs(light[0]), 4)}; primer doblador ${fmt(dbl, 4)}; distancia mínima a ±π ${fmt(far, 3)}`, ok: light.length === 4 && Math.abs(Math.abs(light[0]) - dt * 0.1) < 1e-6 && (dt < 0.5 ? far > 1 : far < 0.2) });
      ctx.progress(dt === 0.3 ? 0.3 : 0.5); await nextFrame();
    }
    for (const [dt, simple] of [[0.3, true], [0.1, false]]) {
      u.set_scenario_twd(0.1, 1, dt, 0, false);
      for (const q of [0.1, 0.3]) {
        const ev = Array.from(u.twd_cell_spectrum(2 * q, 0, 2 * q, simple)).filter(e => e > 1e-9).sort((a, b) => a - b).slice(0, 2).map(e => e / dt), wd = u.twd_wilson_dirac_energy(q, 0, q);
        rows.push({ label: `${simple ? 'orden simple' : 'Strang'}, dt = ${dt}, k = (${q}, 0, ${q})`, pred: `Wilson–Dirac ${fmt(wd, 4)}${simple ? ' (ref. el cono se parte: 0,1143 y 0,2226 frente a 0,1790 con q = 0,1)' : ' (ref. 0,1771 y 0,4523 frente a 0,1790 y 0,4588)'}`, meas: `ramas ${ev.map(e => fmt(e, 4)).join(' y ')}`, ok: simple ? Math.abs(ev[1] - ev[0]) > 0.05 * wd : Math.abs(ev[0] / wd - 1) < 0.03 && Math.abs(ev[1] - ev[0]) < 1e-6 });
      }
    }
    ctx.progress(0.6, 'paquete con U(1) dinámico'); await nextFrame();
    u.set_scenario_twd(0.1, 1, 0.3, 0.5, true);
    S.twdCfg = { m: 0.1, dt: 0.3, q: 0.5, dyn: true };
    u.inject_twd_packet(6, 8, 8, 2, 0.4, 0, 0, 1); u.inject_twd_packet(10, 8, 8, 2, -0.4, 0, 0, 1); u.twd_random_field(1, 95);
    const n0 = u.twd_norm(); let g = 0;
    await ctx.run(60, 6, d => { g = Math.max(g, u.twd_gauss_residual()); ctx.progress(0.6 + 0.4 * d / 60); });
    rows.push({ label: 'paquetes con el U(1) dinámico (60 pasos)', pred: 'norma conservada y ley de Gauss exacta (< 10⁻¹²; ref. 4,4·10⁻¹⁵)', meas: `norma ${fmt(n0, 9)} → ${fmt(u.twd_norm(), 9)}; Gauss ${e3(g)}`, ok: Math.abs(u.twd_norm() - n0) < 1e-10 && g < 1e-12 });
    return { id: 95, rows, note: 'El motor es el Trotter simétrico del hamiltoniano de Wilson–Dirac en compuertas de dos sitios: los dobladores de las esquinas de la zona reciben la masa de Wilson m + 2r·(componentes π) y quedan lejos, y con dt·E_máx < π las cuasi-energías no llegan a ±π, así que tampoco hay pseudo-dobladores. El orden simple (sin simetrizar) parte el cono en dos ramas; el de Strang da uno solo, con un error O(dt²). El precio es la velocidad: dt celdas por paso, no una. Es la forma estándar de la simulación digital de fermiones de Wilson, no física nueva; el término de Wilson mezcla L y R y no permite el acoplamiento quiral del W.' };
  }
});

addExperiment({
  id: 96, title: 'Una especie en 3D', desc: 'Motor sin dobladores con el mar lleno: Higgs → f f̄ (m_f = 0,1, m_H = 0,4, δm = 10⁻³, t = 500, capa de 12 direcciones × 60 radios alrededor de K = 0) con dt = 0,2 y 0,1, frente a la regla de oro del continuo y de la red; y la probabilidad de par por espín de un modo (m = 0,1, q·E = 0,01, k_z de −1,2 a +1,2) frente a dt. Tarda ~1,5 minutos.',
  async run(ctx) {
    const rows = [], pred = higgsPred(0.1, 0.4, 1e-3);
    for (const [j, dt] of [0.2, 0.1].entries()) {
      ctx.progress(0.05 + 0.4 * j, `Higgs, dt = ${dt}`);
      const r = (await runInWorker('twd_pair_rate_higgs', [0.1, 0.4, 1e-3, dt, 500])) / pred;
      rows.push({ label: `Higgs → f f̄, dt = ${dt}`, pred: `una especie: ~0,78 × m_H²δm²β³/(16π) (regla de oro con el Wilson–Dirac de la red: 0,781; ref. ${dt === 0.2 ? '0,902' : '0,793'}); la caminata alterna daba 32 veces más`, meas: `${fmt(r, 4)} × continuo`, ok: dt === 0.1 ? Math.abs(r / 0.79 - 1) < 0.05 : Math.abs(r / 0.902 - 1) < 0.06 });
    }
    for (const dt of [0.1, 0.05, 0.025]) {
      const p = await runInWorker('twd_landau_zener', [0.1, 0.01, 0, dt]);
      rows.push({ label: `Schwinger por modo, k⊥ = 0, dt = ${dt}`, pred: `Wilson–Dirac continuo 0,05034; Dykhne–Davis–Pechukas 0,05006; continuo sin Wilson 0,04321 (ref. ${dt === 0.1 ? '0,04495' : dt === 0.05 ? '0,04962' : '0,05021'})`, meas: fmt(p, 5), ok: Math.abs(p / 0.0503 - 1) < (dt === 0.1 ? 0.12 : 0.03) });
    }
    const pk = await runInWorker('twd_landau_zener', [0.1, 0.01, 0.1, 0.025]);
    rows.push({ label: 'Schwinger por modo, k⊥ = 0,1, dt = 0,025', pred: 'Wilson–Dirac 0,00190 (fórmula 0,00189)', meas: fmt(pk, 5), ok: Math.abs(pk / 0.0019 - 1) < 0.1 });
    return { id: 96, rows, note: 'Con el motor sin dobladores el mar lleno da en 3D la tasa de una sola especie: cerca de K = 0 hay un solo Dirac, y los dobladores, con la masa de Wilson, no se acoplan a la resonancia. El 22 % de menos respecto al continuo es la masa r·k²/2 del término de Wilson (la regla de oro con la dispersión de la red da 0,781), y el error de Trotter con dt = 0,2 (un 10–12 %) desaparece como dt². En la probabilidad de un modo, el término de Wilson también separa la red (0,0503) del continuo (0,0432).' };
  }
});

addExperiment({
  id: 97, title: 'Reacción y anomalía en 3D', desc: 'Motor sin dobladores con el mar lleno. Reacción: E homogéneo a lo largo de z con E ← E − q·j_z (m = 0,3, q = 0,3, dt = 0,2): E₀ = 0,01 en 6³ celdas durante t = 200 y E₀ = 0,3 en 4³ celdas durante t = 100, con la energía total (campo más energía de Floquet de los fermiones). Anomalía: E ∥ B en un plano transversal de 6×6 con un cuanto de flujo, Bloch en z con 16 valores, q·E = 0,02, t = 30, con m = 0 y con m = −r·qB/2. Tarda ~2 minutos.',
  async run(ctx) {
    const rows = [];
    const run = async (e0, cells, tp) => {
      const v = Array.from(await runInWorker('twd_homogeneous_run', [0.3, 0.3, e0, cells, tp, 0.2]));
      const n = Math.floor(v[0]);
      return { es: v.slice(1, n + 1), en: v.slice(n + 1).filter(Number.isFinite) };
    };
    ctx.progress(0.05, 'E débil');
    const w = await run(0.01, 6, 200), lo = Math.min(...w.es) / 0.01, hi = Math.max(...w.es) / 0.01, dw = Math.max(...w.en.map(e => Math.abs(e - w.en[0])));
    rows.push({ label: 'E₀ = 0,01 (6³ celdas, t = 200)', pred: 'oscila y no crece: E/E₀ entre ~0,94 y 1 (la polarización del vacío; ref. 0,944–1,000), energía conservada (ref. 3·10⁻⁸)', meas: `E/E₀ entre ${fmt(lo, 4)} y ${fmt(hi, 4)}; deriva de la energía ${e3(dw)}`, ok: lo > 0.93 && hi < 1.001 && dw < 1e-6 });
    ctx.progress(0.35, 'E fuerte');
    const st = await run(0.3, 4, 100), ds = Math.max(...st.en.map(e => Math.abs(e - st.en[0])));
    rows.push({ label: 'E₀ = 0,3, q·E = 0,09 (4³ celdas, t = 100)', pred: 'el campo decae por los pares (ref. E/E₀ = 0,9926 en t = 262) y la energía se conserva (ref. 2·10⁻⁵)', meas: `E/E₀ final ${fmt(st.es[st.es.length - 1] / 0.3, 4)}; deriva ${e3(ds)}`, ok: st.es[st.es.length - 1] < 0.3 && ds < 1e-3 });
    ctx.progress(0.45, 'anomalía, m = −r·qB/2');
    const a1 = Math.abs(await runInWorker('twd_anomaly_run', [6, 1, 0.02, -0.0873, 0.2, 16, 30]));
    ctx.progress(0.75, 'anomalía, m = 0');
    const a0 = Math.abs(await runInWorker('twd_anomaly_run', [6, 1, 0.02, 0, 0.2, 16, 30]));
    const lz = Math.exp(-Math.PI * 0.0873 ** 2 / 0.02);
    rows.push({ label: 'anomalía con m = −r·qB/2 (la masa de Wilson del nivel más bajo, cancelada)', pred: '(qB/2π)(qE/π) × la eficiencia de dt = 0,2 (ref. 0,882)', meas: `${fmt(a1, 4)} × (qB/2π)(qE/π)`, ok: a1 > 0.8 && a1 < 0.95 });
    rows.push({ label: 'anomalía con m = 0', pred: `suprimida por la masa de Wilson r·qB/2 del nivel de Landau más bajo: Landau–Zener e^(−π(r·qB/2)²/(qE)) = ${fmt(lz, 3)} de la anterior (ref. 0,255)`, meas: `${fmt(a0, 4)} (cociente ${fmt(a0 / a1, 3)})`, ok: a0 > 0.2 && a0 < 0.35 });
    return { id: 97, rows, note: 'Con el mar lleno del motor sin dobladores, un E homogéneo débil oscila y no crece (la polarización del vacío) y uno fuerte decae por los pares, con la energía total conservada; la caminata alterna, en las mismas condiciones, hacía crecer el campo (§3.21). Las condiciones son antiperiódicas en el espacio: con las periódicas, el mar de un toro finito tiene una curvatura negativa de su energía frente a un A uniforme y el campo crece (un artefacto de tamaño finito que decae con el tamaño). Con E ∥ B, el nivel de Landau más bajo bombea carga quiral: la anomalía de 3+1D, (qB/2π)(qE/π). El término de Wilson le da al nivel más bajo una masa r·qB/2 que la suprime; con una masa física que la cancela, vuelve. La caminata alterna da 0.' };
  }
});

addExperiment({
  id: 98, title: 'El barión de Skyrme', desc: 'Escenario 8: el erizo (B = 1) en una malla de ±5 con h = 0,2 desde un perfil tosco, 400 iteraciones de L-BFGS con la energía de diferencias hacia delante y hacia atrás; el mismo con la derivada centrada (se desenrolla); y el perfil radial con la cuantización de Adkins, Nappi y Witten.',
  async run(ctx) {
    const rows = [], u = scenarioUniverse(S.dim === 3 ? S.grid : '3d-24', 8);
    u.skyrme_init(1, 0.2, 5); S.skyCentered = false; const es = [], its = [];
    for (let k = 0; k < 40; k++) { es.push(u.skyrme_relax(10)); its.push(10 * (k + 1)); ctx.progress(0.6 * (k + 1) / 40, 'L-BFGS'); await nextFrame(); }
    const b = u.skyrme_charge(), mo = u.skyrme_moments();
    rows.push({ label: 'el barión en la red (h = 0,2)', pred: 'E/12π² = 1,2068 con h = 0,2 (1,2218 con 0,15 y 1,2318 con 0,1; continuo 1,2315), |B| ≈ 1 (ref. 0,996)', meas: `E/12π² = ${fmt(es[es.length - 1], 5)}, B = ${fmt(b, 4)}`, ok: Math.abs(es[es.length - 1] - 1.2068) < 0.003 && Math.abs(Math.abs(b) - 1) < 0.01 });
    rows.push({ label: 'forma', pred: 'esférica: ⟨x²⟩ = ⟨y²⟩ = ⟨z²⟩', meas: mo.slice(0, 3).map(x => fmt(x, 3)).join(', '), ok: Math.abs(mo[0] / mo[2] - 1) < 0.02 && Math.abs(mo[1] / mo[2] - 1) < 0.02 });
    u.skyrme_init(1, 0.2, 5); u.skyrme_set_centered(true); S.skyCentered = true; const ec = [];
    for (let k = 0; k < 30; k++) { ec.push(u.skyrme_relax(10)); ctx.progress(0.6 + 0.3 * (k + 1) / 30, 'derivada centrada'); await nextFrame(); }
    const bc = u.skyrme_charge();
    rows.push({ label: 'con la derivada centrada', pred: 'los dameros no cuestan energía: el solitón se desenrolla (E y B caen hacia 0)', meas: `E/12π² ${fmt(ec[0], 3)} → ${fmt(ec[ec.length - 1], 3)}, B = ${fmt(bc, 3)}`, ok: ec[ec.length - 1] < 0.8 * es[es.length - 1] || Math.abs(bc) < 0.8 });
    const q = Array.from(await runInWorker('skyrme_radial_quantization', []));
    rows.push({ label: 'perfil radial (R = 30)', pred: 'E = 1,232 × 12π² (Houghton, Manton y Sutcliffe), C = 2,16', meas: `${fmt(q[0], 5)}, C = ${fmt(q[6], 4)}`, ok: Math.abs(q[0] - 1.2315) < 0.001 });
    rows.push({ label: 'cuantización de Adkins, Nappi y Witten', pred: 'Λ = 50,9, e = 5,45, F_π = 129 MeV, masa clásica 865 MeV, radio isoescalar 0,59 fm', meas: `Λ = ${fmt(q[1], 2)}, e = ${fmt(q[2], 3)}, F_π = ${fmt(q[3], 1)} MeV, ${fmt(q[4], 1)} MeV, ${fmt(q[5], 3)} fm`, ok: Math.abs(q[1] - 50.9) < 0.3 && Math.abs(q[2] - 5.45) < 0.03 });
    ctx.progress(1);
    return {
      id: 98, rows, note: 'El barión es un solitón topológico del campo de piones: su número bariónico es la carga topológica B y su energía está por encima de la cota de Faddeev–Bogomolny 12π²·|B|. En la red, la energía tiene que tomarse como la media de las diferencias hacia delante y hacia atrás: la derivada centrada no ve los dameros (vale 0 en k = π) y el solitón se desenrolla por ellos. Girar el erizo como un rotor rígido da M_N = M + 3/(8λ) y M_Δ = M + 15/(8λ); ajustando a las dos masas salen e y F_π (Adkins, Nappi y Witten, 1983). <b>Con la masa física del pión y sin el rotor rígido, ningún par de parámetros reproduce el nucleón y la Δ (Battye, Krusch y Sutcliffe, 2005)</b>. Que el solitón cuantizado sea un fermión es la regla de Finkelstein y Rubinstein, una condición de la cuantización. Es una teoría efectiva de piones, no QCD.',
      plot: { xlabel: 'iteración de L-BFGS', ylabel: 'E/12π²', series: [{ x: its, y: es, label: 'media delante/atrás' }, { x: ec.map((_, i) => 10 * (i + 1)), y: ec, label: 'centrada', color: '#f0883e' }] }
    };
  }
});

addExperiment({
  id: 99, title: 'Dos bariones se ligan', desc: 'Escenario 8: dos erizos a ±1,4 en x con una isorrotación relativa de π (el canal atractivo) en una malla de ±5,5 con h = 0,2, 800 iteraciones de L-BFGS, frente al barión solo en la misma malla (400 iteraciones). Tarda ~1 minuto.',
  async run(ctx) {
    const rows = [], u = scenarioUniverse(S.dim === 3 ? S.grid : '3d-24', 8);
    u.skyrme_init(1, 0.2, 5.5); S.skyCentered = false;
    for (let k = 0; k < 40; k++) { u.skyrme_relax(10); ctx.progress(0.3 * (k + 1) / 40, 'el barión solo'); await nextFrame(); }
    const e1 = u.skyrme_energy();
    u.skyrme_init(2, 0.2, 5.5); S.skyCentered = false; const es = [];
    for (let k = 0; k < 80; k++) { es.push(u.skyrme_relax(10)); ctx.progress(0.3 + 0.7 * (k + 1) / 80, 'dos bariones'); await nextFrame(); }
    const e2 = es[es.length - 1], b = u.skyrme_charge(), mo = u.skyrme_moments();
    rows.push({ label: 'energía por barión (B = 2)', pred: `menor que la del barión solo con la misma malla (${fmt(e1, 5)}): razón ≈ 0,957 (ref.; 1,171/1,232 = 0,950 en el continuo)`, meas: `${fmt(e2, 5)} (razón ${fmt(e2 / e1, 4)})`, ok: e2 < 0.965 * e1 });
    rows.push({ label: 'carga', pred: '|B| = 2', meas: fmt(b, 4), ok: Math.abs(Math.abs(b) - 2) < 0.02 });
    rows.push({ label: 'forma: un toro', pred: 'simetría axial alrededor del eje de la isorrotación (z) y un hueco en el centro (ref. densidad 3,5 frente a 26,6)', meas: `⟨x²⟩ = ${fmt(mo[0], 3)}, ⟨y²⟩ = ${fmt(mo[1], 3)}, ⟨z²⟩ = ${fmt(mo[2], 3)}; densidad en el centro ${fmt(mo[3], 2)} frente a un máximo de ${fmt(mo[4], 2)}`, ok: Math.abs(mo[0] / mo[1] - 1) < 0.02 && mo[2] < 0.8 * mo[0] && mo[3] < 0.3 * mo[4] });
    return {
      id: 99, rows, note: 'Dos erizos en el canal atractivo (isorrotación relativa de π) se funden en un toro con menos energía por barión que el barión solo: la ligadura nuclear, de un ~4 % de la masa, sale sola del campo clásico. La vista MIP muestra el toro con su hueco. Es una teoría efectiva de piones, no QCD.',
      plot: { xlabel: 'iteración de L-BFGS', ylabel: 'E/12π² por barión', series: [{ x: es.map((_, i) => 10 * (i + 1)), y: es, label: 'B = 2' }, { x: [10, 800], y: [e1, e1], label: 'barión solo', color: '#8b95a7', dash: true }] }
    };
  }
});

addExperiment({
  id: 100, title: 'Quiralidad por resonancia', desc: 'Escenario 9: una partícula en el borde de la red cuadrada 20×20 (en (0, 11)) y de la alfombra de Sierpinski de nivel 3 (en (0, 13) y junto al agujero central), con y sin desorden, cada 3 períodos; una en el interior (10, 10). Después, el índice del fermión ingenuo con 3 cuantos de flujo en la red cuadrada 27×27 y en la alfombra, con y sin saltos aleatorios (±50 %).',
  async run(ctx) {
    const rows = [], u = scenarioUniverse(S.grid, 9);
    const path = (lat, size, dis, x, y, n = 4) => { u.floquet_anomalous_init(lat, size, dis); u.floquet_inject(x, y); const p = [`(${x}, ${y})`]; let last; for (let k = 0; k < n; k++) { u.floquet_periods(3); last = u.floquet_max_site(); p.push(`(${last[0]}, ${last[1]})`); } return { p, last }; };
    for (const dis of [0, 1]) {
      const r = path(0, 20, dis, 0, 11);
      rows.push({ label: `red cuadrada, borde${dis ? ', con desorden' : ''}`, pred: 'antihorario, 2 celdas por período: (0, 11) → (0, 5) → (0, 0) → (6, 0) → (12, 0) (ref.), probabilidad máxima 1', meas: `${r.p.join(' → ')}; P = ${fmt(r.last[2], 6)}`, ok: r.last[0] === 12 && r.last[1] === 0 && r.last[2] > 0.999 });
    }
    u.floquet_anomalous_init(0, 20, 0); u.floquet_inject(10, 10); u.floquet_periods(7); const c = u.floquet_max_site();
    rows.push({ label: 'red cuadrada, interior', pred: 'vuelve a su sitio en cada período', meas: `(${c[0]}, ${c[1]}) con P = ${fmt(c[2], 6)}`, ok: c[0] === 10 && c[1] === 10 && c[2] > 0.999 });
    const outer = path(1, 3, 0, 0, 13), hole = path(1, 3, 0, 8, 12);
    const xy = (str) => str.slice(1, -1).split(', ').map(Number), o = outer.p.map(xy), hp = hole.p.map(xy);
    rows.push({ label: 'alfombra de nivel 3: borde exterior', pred: 'antihorario a lo largo del borde, sin dispersarse (la referencia da (0, 13) → (0, 5) → (2, 0) → (10, 0) → (18, 0), unas 2,7 celdas por período)', meas: `${outer.p.join(' → ')}; P = ${fmt(outer.last[2], 6)}`, ok: outer.last[2] > 0.999 && o[1][1] < o[0][1] && o[4][1] === 0 && o[4][0] > o[3][0] });
    rows.push({ label: 'alfombra: alrededor del agujero central', pred: 'en sentido horario, el contrario al del borde exterior (ref. (8, 12) → (10, 18) → (18, 17) → (18, 9) → (11, 8))', meas: `${hole.p.join(' → ')}; P = ${fmt(hole.last[2], 6)}`, ok: hole.last[2] > 0.999 && hp[1][1] > hp[0][1] && hp[3][0] >= 17 });
    ctx.progress(0.4, 'índice'); await nextFrame();
    for (const [lat, name] of [[0, 'red cuadrada 27×27'], [1, 'alfombra 27×27']]) for (const j of [0, 0.5]) {
      const cnt = await runInWorker('chiral_mode_counts', [lat, 3, j]);
      rows.push({ label: `${name}${j ? ', saltos aleatorios ±50 %' : ''}, 3 cuantos`, pred: 'suma de quiralidades de los modos casi nulos (|E| < 0,05) = 0 (ref. 6 y 6 modos en la red, 40 y 36 en la alfombra); una sola especie daría 3', meas: `${cnt[3]} modos (${cnt[0]} +, ${cnt[1]} −), suma ${fmt(cnt[2], 3)}`, ok: Math.abs(cnt[2]) < 1e-9 });
      await nextFrame();
    }
    ctx.progress(1);
    return { id: 100, rows, note: 'En el Floquet anómalo, cuatro pasos de transferencia completa devuelven cada partícula del interior a su sitio, pero en un borde falta un enlace y la partícula avanza en un solo sentido: un modo de borde quiral con el interior trivial (Rudner, Lindner, Berg y Levin, 2013). Es la versión temporal de las paredes de Kaplan: la quiralidad aparece en las fronteras y el compañero de quiralidad contraria está en la otra frontera; en la alfombra, alrededor de cada agujero (Li et al., 2023). El desorden no frena el modo de borde. En cambio, la geometría sola no quita los dobladores: con simetría quiral el hamiltoniano es [[0, D], [D†, 0]] con D cuadrada en cualquier red, y su índice, dim ker D − dim ker D†, es 0. Una sola especie en N_φ cuantos necesitaría índice N_φ. Las redes aleatorias (Christ, Friedberg y Lee, 1982) no pueden darla; lo que sí funciona es romper la simetría quiral (Wilson) o separar las especies en fronteras (Kaplan, Floquet anómalo).' };
  }
});

// ---------------------------------------------------------------- experimentos de la fase 11
/** Mapa de Hawking (filas cada `stride`) como matriz plana, con sus filas x. */
async function hawkingMap(u, eng, ramp, t, stride, ctx, p0, p1) {
  if (!u.hawking_begin(eng, ramp, t, stride)) {
    throw new Error(u.take_message() || 'hawking_begin failed');
  }
  try {
    let f = 0;
    while (f < 1) {
      f = u.hawking_advance(2);
      if (!Number.isFinite(f)) {
        throw new Error('hawking_advance returned non-finite progress');
      }
      ctx.progress(p0 + (p1 - p0) * f);
      await nextFrame();
    }
    const n = u.hawking_map_size();
    const mapLen = typeof u.hawking_map_len === 'function' ? Math.min(n * n, u.hawking_map_len()) : n * n;
    return { n, rows: Array.from(u.hawking_rows()), g: mapLen > 0 ? Float64Array.from(f64view(u.hawking_map_ptr(), mapLen)) : new Float64Array(0), vac: Array.from(u.hawking_vacuum_info()), lobe: Array.from(u.hawking_lobe(0.0061, 0.0015, 0.005, 0.0001)) };
  } finally {
    if (typeof u.hawking_cancel === 'function') {
      try { u.hawking_cancel(); } catch (_) { /* ignore */ }
    }
  }
}
addExperiment({
  id: 101, title: 'Resonancia paramétrica del fondo', desc: 'Espectro de Floquet–Bogoliubov del fondo uniforme (ρ̄ = 0,5, E_max = 1) por bloques en q: la tasa máxima frente a m de 0,2 a 1,5 con g = −0,01 en la tira (16 384 valores de q), en 2D (1024²) y en 3D (96³), en unidades de c_s/ξ = √2·ρ̄f′; y la tira de 4096 celdas (m = 0,5, g = −0,03) con ruido de 10⁻⁹, cuyo modo de Fourier dominante debe crecer en q ≈ 1,17 a la tasa de los bloques. Tarda ~1 minuto.',
  async run(ctx) {
    const rows = [], u = plLab(), ms = [0.2, 0.5, 0.8, 1.0, 1.2, 1.35, 1.4, 1.5], tab = { 1: [], 2: [], 3: [] }, nqs = { 1: 16384, 2: 1024, 3: 96 };
    for (const [i, m] of ms.entries()) for (const d of [1, 2, 3]) { tab[d].push(Array.from(await runInWorker('parametric_resonance', [m, -0.01, 0.5, d, nqs[d], 0]))); ctx.progress(0.75 * (3 * i + d) / (3 * ms.length), `m = ${m}, ${d === 1 ? 'tira' : d + 'D'}`); await nextFrame(); }
    const cs = (d, m) => tab[d][ms.indexOf(m)][4], none = (d, m) => tab[d][ms.indexOf(m)][0] < 1e-10;
    const low = [0.2, 0.5, 0.8].map(m => cs(1, m));
    rows.push({ label: 'tira, m = 0,2–0,8', pred: 'entre 0,277 y 0,302·c_s/ξ (universal)', meas: low.map(v => fmt(v, 3)).join(', '), ok: low.every(v => v > 0.27 && v < 0.31) });
    rows.push({ label: 'tira, m = 1,0 y 1,2', pred: '0,17 y 0,03–0,04·c_s/ξ', meas: `${fmt(cs(1, 1.0), 3)} y ${fmt(cs(1, 1.2), 3)}`, ok: Math.abs(cs(1, 1.0) - 0.17) < 0.02 && cs(1, 1.2) > 0.025 && cs(1, 1.2) < 0.045 });
    rows.push({ label: 'tira, m = 1,35, 1,4 y 1,5', pred: 'ninguna (< 10⁻¹⁰ por paso)', meas: [1.35, 1.4, 1.5].map(m => e3(tab[1][ms.indexOf(m)][0])).join(', '), ok: [1.35, 1.4, 1.5].every(m => none(1, m)) });
    rows.push({ label: '2D (1024²), m = 0,5 y 1,4', pred: '0,301 (9,45·10⁻⁴ por paso) y 0,012 (3,9·10⁻⁵)', meas: `${fmt(cs(2, 0.5), 3)} (${e3(tab[2][1][0])}) y ${fmt(cs(2, 1.4), 3)} (${e3(tab[2][6][0])})`, ok: Math.abs(cs(2, 0.5) - 0.301) < 0.01 && Math.abs(cs(2, 1.4) - 0.012) < 0.003 });
    const r3 = [0.5, 1.0, 1.2, 1.35, 1.4].map(m => cs(3, m)), ref3 = [0.279, 0.254, 0.156, 0.061, 0.041];
    rows.push({ label: '3D (96³), m = 0,5, 1,0, 1,2, 1,35, 1,4 y 1,5', pred: '0,279, 0,254, 0,156, 0,061, 0,041 y ninguna', meas: r3.map(v => fmt(v, 3)).join(', ') + `, ${none(3, 1.5) ? 'ninguna' : fmt(cs(3, 1.5), 3)}`, ok: r3.every((v, i) => Math.abs(v - ref3[i]) < 0.01) && none(3, 1.5) });
    const rg = Array.from(await runInWorker('parametric_resonance', [0.5, -0.03, 0.5, 1, 4096, 0]));
    rows.push({ label: 'tira, m = 0,5, g = −0,03 (4096 valores de q)', pred: '2,84·10⁻³ por paso en q = 1,167 (0,30·c_s/ξ)', meas: `${e3(rg[0])} en q = ${fmt(Math.min(rg[1], 2 * Math.PI - rg[1]), 4)} (${fmt(rg[4], 3)}·c_s/ξ)`, ok: Math.abs(rg[0] / 2.84e-3 - 1) < 0.03 });
    ctx.progress(0.8, 'tira de 4096 celdas con ruido de 10⁻⁹'); await nextFrame();
    u.acoustic_strip_init(4096, 0, -0.03, -0.03, 0, 0.5); u.strip_add_noise(1e-9, 7);
    const ts = [], ls = [], qs = [];
    for (let t = 50; t <= 4000; t += 50) { u.strip_step(50); if (t >= 1500) { const d = u.strip_dominant_mode(); ts.push(t); ls.push(Math.log(d[1])); qs.push(d[0]); } if (t % 250 === 0) { ctx.progress(0.8 + 0.2 * t / 4000); await nextFrame(); } }
    const end = Math.max(3, ls.findIndex(l => l > Math.log(1e-2)) < 0 ? ls.length : ls.findIndex(l => l > Math.log(1e-2)));
    const fit = linFit(ts.slice(0, end), ls.slice(0, end));
    rows.push({ label: 'simulación de la tira (ruido de 10⁻⁹)', pred: 'crece justo q ≈ 1,167 a 2,84·10⁻³ por paso ± 8 % (referencia 2,72·10⁻³)', meas: `q = ${fmt(qs[end - 1], 4)}, tasa ${e3(fit.b)}`, ok: Math.abs(qs[end - 1] - 1.167) < 0.01 && Math.abs(fit.b / 2.84e-3 - 1) < 0.08 });
    return {
      id: 101, rows, note: 'Es una resonancia de creación de pares de Floquet: dos cuantos del condensado (cuasi-energía Ω) pasan a dos excitaciones cuando ω_a(k₀ + q) + ω_b(k₀ − q) ≡ 2Ω (mod 2π), lo que solo puede pasar en un sistema con tiempo discreto. Es muy estrecha en q (una rejilla de 96 valores en 2D no la ve) y su tasa es universal, ≈ 0,30·c_s/ξ = 0,42·ρ̄f′, para m ≤ 0,8; baja con la masa de la moneda porque las bandas que la cumplen se alejan, y con m ≥ 1,35 (tira) o 1,5 (3D) no queda ninguna. Es la inestabilidad de Price et al. (2023) en redes de dos lazos y la de resonancia del paso de los métodos de paso partido (Faou, Gauckler y Lubich, 2014). La rejilla es q = 2π(j + ½)/nq. Con m = 1,4 y g = −0,03 hay una resonancia de 9,3·10⁻⁵ por paso y anchura ±1,5·10⁻⁴ en q = 0,4786 que cae entre sus puntos; no es un artefacto: en una tira de 4096 celdas, donde q = 2π·312/4096 es un modo, la caminata crece justo ahí a 9,33·10⁻⁵ por paso (la especificación dice que con m = 1,4 no hay ninguna).',
      plot: { xlabel: 'm', ylabel: 'tasa/(c_s/ξ)', series: [{ x: ms, y: ms.map(m => cs(1, m)), label: 'tira', points: true }, { x: ms, y: ms.map(m => cs(2, m)), label: '2D', points: true, color: '#f0883e' }, { x: ms, y: ms.map(m => cs(3, m)), label: '3D', points: true, color: '#c3e88d' }, { x: [0.2, 1.5], y: [0.3, 0.3], label: '0,30', color: '#8b95a7', dash: true }] }
    };
  }
});

addExperiment({
  id: 102, title: 'Láser de agujero negro', desc: 'Tira de 512 × 1 (acoustic_strip_init(512, 16, −0,02, −0,0025, 10, 1,4)): primero sin ruido (el fondo debe ser estacionario); después con ruido de 10⁻⁷ hasta el paso 60 000: la pendiente de ln(desviación) entre 10⁻⁴ y 10⁻² frente a la tasa del BdG del continuo con la banda de la caminata, y el perfil de densidad al final, ya modulado.',
  async run(ctx) {
    const rows = [], u = plLab();
    u.acoustic_strip_init(512, 16, -0.02, -0.0025, 10, 1.4);
    const info = Array.from(u.strip_info());
    rows.push({ label: 'fondo', pred: 'v = 0,01699, c_s = 0,01958 y 0,00692 (Mach 0,87 y 2,45), ξ_sub = 3,11; sin resonancia paramétrica (< 10⁻¹¹)', meas: `v = ${fmt(info[1], 5)}, c_s = ${fmt(info[2], 5)} y ${fmt(info[3], 5)} (Mach ${fmt(info[4], 3)} y ${fmt(info[5], 3)}), ξ = ${fmt(info[6], 3)}; tasas ${e3(info[15])} y ${e3(info[16])}`, ok: Math.abs(info[1] - 0.01699) < 2e-4 && info[15] < 1e-11 && info[16] < 1e-11 });
    for (let k = 0; k < 4; k++) { u.strip_step(250); await nextFrame(); }
    const d0 = u.background_deviation();
    rows.push({ label: 'sin ruido, 1000 pasos', pred: '‖ψ − e^{iφ}ψ₀‖ < 10⁻⁴·‖ψ₀‖ (la onda plana es una solución exacta; referencia 10⁻¹⁵ en f64)', meas: `${e3(d0)} (‖ψ₀‖ = ${fmt(Math.sqrt(info[11]), 2)})`, ok: d0 < 1e-4 * Math.sqrt(info[11]) });
    ctx.progress(0.05, 'BdG del continuo (60 000 pasos)'); await nextFrame();
    const bdg = await runInWorker('bdg_power_rate', [60000], {
      setup: [['acoustic_strip_init', [512, 16, -0.02, -0.0025, 10, 1.4]]],
    });
    rows.push({ label: 'BdG del continuo con la banda de la caminata (iteración de potencia)', pred: '2,851·10⁻⁴ ± 2 % (jacobiana de la caminata: 2,844·10⁻⁴)', meas: e3(bdg), ok: Math.abs(bdg / 2.85e-4 - 1) < 0.02 });
    u.acoustic_strip_init(512, 16, -0.02, -0.0025, 10, 1.4); u.strip_add_noise(1e-7, 3);
    const ts = [], ds = [];
    for (let t = 100; t <= 60000; t += 100) { u.strip_step(100); ts.push(t); ds.push(u.background_deviation()); if (t % 1000 === 0) { ctx.progress(0.15 + 0.85 * t / 60000); await nextFrame(); } }
    const sel = ts.map((t, i) => [t, ds[i]]).filter(([, d]) => d >= 1e-4 && d <= 1e-2);
    const fit = sel.length >= 2 ? linFit(sel.map(p => p[0]), sel.map(p => Math.log(p[1]))) : { a: NaN, b: NaN };
    rows.push({ label: 'con ruido de 10⁻⁷: pendiente de ln(desviación) entre 10⁻⁴ y 10⁻²', pred: `la del BdG ± 5 % (referencia 2,861·10⁻⁴)`, meas: `${e3(fit.b)} (${sel.length} puntos)`, ok: sel.length >= 2 && Math.abs(fit.b / bdg - 1) < 0.05 });
    const dens = Array.from(u.strip_density()), mn = Math.min(...dens), mx = Math.max(...dens), n1 = u.strip_info()[11];
    rows.push({ label: 'paso 60 000', pred: 'densidad modulada entre ~0,25 y 0,81 con la norma conservada (referencia 2·10⁻⁹)', meas: `entre ${fmt(mn, 3)} y ${fmt(mx, 3)}; norma ${fmt(n1, 9)} (inicial ${fmt(info[11], 9)})`, ok: mx - mn > 0.3 && Math.abs(n1 / info[11] - 1) < 1e-6 });
    const plotSeries = [{ x: ts, y: ds.map(v => Math.log10(Math.max(v, 1e-300))), label: 'caminata' }];
    if (sel.length >= 2) {
      plotSeries.push({ x: [sel[0][0], sel[sel.length - 1][0]], y: [Math.log10(sel[0][1]), Math.log10(sel[0][1]) + bdg * (sel[sel.length - 1][0] - sel[0][0]) / Math.LN10], label: 'BdG', color: '#8b95a7', dash: true });
    }
    return {
      id: 102, rows, note: 'La región supersónica (c_s < v) es una cavidad entre un horizonte negro a la entrada y uno blanco a la salida; en el toro no se puede tener uno sin el otro, porque el flujo vuelve a entrar. Con la dispersión de Bogoliubov, superlumínica, los modos de energía negativa rebotan entre los dos horizontes y crecen: es el láser de agujero negro (Corley y Jacobson, 1999; Finazzi y Parentani, 2010), una inestabilidad clásica que no necesita ruido cuántico, observada por Steinhauer (2014). El crecimiento sigue al BdG del continuo con la banda de la caminata. Con m = 0,5 el láser llegaría a 5·10⁻⁴ por paso, pero la resonancia paramétrica del fondo (§2.7) sería 6 veces más rápida y lo taparía: por eso el escenario usa m = 1,4.',
      plot: { xlabel: 'paso', ylabel: 'log₁₀ desviación', series: plotSeries }
    };
  }
});

addExperiment({
  id: 103, title: 'Hawking espontáneo', desc: 'Tira de 512 × 1 (m = 1,35, g_sub = −0,01, g_super = g_sub/16, k₀ = 2π·7/512, región supersónica de 240 celdas, rampa de 6000 pasos): el mapa ξ·G/ρ̄ de la caminata y del continuo en el paso 16 000 (una fila de cada dos), el promedio por rayos desde el horizonte, y el mismo cálculo en el paso 8000 con la rampa y con un salto brusco. El mapa de la caminata queda en la vista. Tarda ~2 minutos.',
  async run(ctx) {
    const rows = [], u = scenarioUniverse('2d-512', 10); $('an-setup').value = '1'; analogConfigure();
    const info = Array.from(u.strip_info()), xh = info[8], x2 = info[9];
    const quad = (m, dmin) => { const out = []; for (let i = 0; i < m.n; i++) for (let j = 0; j < m.n; j++) { const x = m.rows[i], xp = m.rows[j]; if (x < xh && xp > xh && xp < x2 && xp - x >= dmin) out.push(i * m.n + j); } return out; };
    const sudden = await hawkingMap(u, 0, 0, 8000, 2, ctx, 0, 0.17), ramp8 = await hawkingMap(u, 0, 6000, 8000, 2, ctx, 0.17, 0.34);
    const cont = await hawkingMap(u, 1, 6000, 16000, 2, ctx, 0.34, 0.67), walk = await hawkingMap(u, 0, 6000, 16000, 2, ctx, 0.67, 1);
    S.an.lobe = walk.lobe; S.an.mapT = 16000; S.an.mapRamp = 6000;
    rows.push({ label: 'vacío inicial (por bloques en q)', pred: 'Tr Σ₀/2N = 0,513 ≥ ½; todos los modos de norma positiva salvo el de Goldstone', meas: `${fmt(walk.vac[0], 4)}; ${walk.vac[1]} modos fuera de la banda plana (3·512 − 1 = 1535)`, ok: Math.abs(walk.vac[0] - 0.513) < 0.002 && walk.vac[1] === 1535 });
    const q = quad(walk, 0); let num = 0, den = 0; for (const k of q) { num += (walk.g[k] - cont.g[k]) ** 2; den += cont.g[k] ** 2; }
    let no = 0, do_ = 0; for (let k = 0; k < walk.g.length; k++) { if (Math.floor(k / walk.n) === k % walk.n) continue; no += (walk.g[k] - cont.g[k]) ** 2; do_ += cont.g[k] ** 2; }
    rows.push({ label: 'caminata frente a continuo (paso 16 000)', pred: '< 8 % en el cuadrante x < x_h < x′ (referencia 3–6 %; fuera de la diagonal 1,4–2,4 %)', meas: `${fmt(100 * Math.sqrt(num / den), 2)} % en el cuadrante, ${fmt(100 * Math.sqrt(no / do_), 2)} % fuera de la diagonal`, ok: Math.sqrt(num / den) < 0.08 });
    rows.push({ label: 'el lóbulo (paso 16 000), promedio por rayos', pred: 'mínimo en v_d = 0,0030 ± 0,0005 con ξG/ρ̄ = −2,05·10⁻² ± 10 % (no en v − c_super = 0,0057: el compañero es dispersivo)', meas: `caminata: v_d = ${fmt(walk.lobe[0], 4)}, ${e3(walk.lobe[1])}; continuo: v_d = ${fmt(cont.lobe[0], 4)}, ${e3(cont.lobe[1])}`, ok: Math.abs(walk.lobe[0] - 0.003) <= 0.0005 + 1e-9 && Math.abs(walk.lobe[1] / -2.05e-2 - 1) < 0.1 });
    const rms = (m) => { const idx = quad(m, 30).filter(k => m.rows[k % m.n] > xh + 40); return Math.sqrt(idx.reduce((s, k) => s + m.g[k] ** 2, 0) / idx.length); };
    const rs = rms(sudden), rr = rms(ramp8);
    rows.push({ label: 'paso 8000: salto brusco frente a rampa', pred: 'con el salto, el cuadrante horizonte × región supersónica se llena de franjas (Hawking estimulado); con la rampa queda limpio', meas: `rms de ξG/ρ̄ lejos del lóbulo: ${e3(rs)} con el salto y ${e3(rr)} con la rampa (${fmt(rs / rr, 1)} veces)`, ok: rs > 5 * rr });
    const v = [], gw = [], gc = []; for (let k = 4; k + 1 < walk.lobe.length; k += 2) { v.push(walk.lobe[k]); gw.push(walk.lobe[k + 1]); gc.push(cont.lobe[k + 1]); }
    return {
      id: 103, rows, note: 'La caminata es un campo clásico: el vacío cuántico entra como en el método de Wigner truncado, medio cuanto por modo de Bogoliubov, y como la evolución de fluctuaciones pequeñas es lineal, su covarianza evoluciona exactamente con la jacobiana del paso (el promedio de infinitas realizaciones, sin ruido; con ruido harían falta ~3·10⁴). Un salto brusco puebla los modos entrantes de k alto, que remontan el flujo y se convierten en Hawking al llegar al horizonte: es Hawking estimulado; la rampa lenta lo evita. El lóbulo negativo es la correlación entre el fonón de Hawking, que remonta la región subsónica a |v − c_sub| = 0,0061, y su compañero de norma negativa, que va con el flujo; este es dispersivo (k·ξ_super ≈ 1,8) y su velocidad de grupo cerca del corte ω_max baja de 0,0057 a ~0,003. Es lo que calcularon Carusotto et al. (2008) y el análogo de las medidas de Steinhauer (2016). El promedio por rayos va desde la formación del horizonte (paso ~3690) y sin las celdas a menos de 6ξ de la diagonal.',
      plot: { xlabel: 'v_d (velocidad aguas abajo)', ylabel: 'ξG/ρ̄ promediado por rayos', series: [{ x: v, y: gw, label: 'caminata' }, { x: v, y: gc, label: 'continuo', color: '#f0883e', dash: true }] }
    };
  }
});

addExperiment({
  id: 104, title: 'Ergorregión y división', desc: 'Disco de muros de R = 76 = 9,5ξ (160², m = 1,4, ξ = 8, g = −0,00303) con un vórtice de carga 2 y una semilla cuadrupolar de 10⁻³ durante 200 000 pasos: vortex_multipole(2, 24) frente a la tasa del BdG radial y el dipolo, que debe quedarse en 0; y la tabla de ventanas de R/ξ del BdG radial. Tarda ~5 minutos.',
  async run(ctx) {
    const rows = [], u = scenarioUniverse('2d-160', 10); $('an-setup').value = '2'; analogConfigure();
    const fl = Array.from(u.analog_fluid_info(0)), rf = fl[3] * Math.abs(fl[2]) / (1 + fl[3]) ** 2;
    const a = Array.from(await runInWorker('vortex_radial_bdg', [2, 9.5, 2])), pred = a[1] * rf;
    rows.push({ label: 'BdG radial, κ = 2, R = 9,5ξ', pred: 'r_e = 3,17ξ ± 0,03 e Im ω = 0,0413·ρ̄f′ (2,79·10⁻⁵ por paso)', meas: `r_e = ${fmt(a[0], 3)}ξ, Im ω = ${fmt(a[1], 4)}·ρ̄f′ = ${e3(pred)} por paso (ξ = ${fmt(fl[4], 3)})`, ok: Math.abs(a[0] - 3.17) < 0.03 && Math.abs(a[1] - 0.0413) < 0.002 });
    const ts = [], q2 = [], q1 = [];
    await ctx.run(200000, 200, d => { if (d % 2000 === 0) { ts.push(d); q2.push(u.vortex_multipole(2, 24)); q1.push(u.vortex_multipole(1, 24)); ctx.progress(0.85 * d / 200000, `paso ${d}`); } });
    const from = ts.findIndex(t => t >= 140000);
    const fit = from >= 0 ? linFit(ts.slice(from), q2.slice(from).map(v => Math.log(Math.max(v, 1e-300)))) : { b: NaN };
    const dip = from >= 0 ? q1.slice(from).reduce((m, v, i) => {
      const denom = q2[from + i];
      if (!(denom > 0)) return NaN;
      const ratio = v / denom;
      return Number.isFinite(m) && Number.isFinite(ratio) ? Math.max(m, ratio) : NaN;
    }, 0) : NaN;
    rows.push({ label: 'caminata: pendiente de ln(cuadrupolo) en el último 30 %', pred: '2,79·10⁻⁵ ± 6 % (referencia 2,67·10⁻⁵; cuadrupolo de 0,011 a 1,63)', meas: `${e3(fit.b)}; cuadrupolo ${e3(q2[0])} (paso 2000) → ${fmt(q2[q2.length - 1], 3)}`, ok: Number.isFinite(fit.b) && Math.abs(fit.b / 2.79e-5 - 1) < 0.06 });
    rows.push({ label: 'dipolo', pred: '< 10⁻³ del cuadrupolo (división simétrica)', meas: `máximo ${e3(dip)}`, ok: Number.isFinite(dip) && dip < 1e-3 });
    const win = [[7.2, 0], [8.4, 0], [8.8, 0.028], [9.2, 0.039], [9.5, 0.041], [9.9, 0.038], [10.3, 0.027], [10.6, 0], [14.5, 0], [19.3, 0.017], [24.1, 0]], got = [];
    for (const [r] of win) { got.push((await runInWorker('vortex_radial_bdg', [2, r, 2]))[1]); ctx.progress(0.85 + 0.15 * got.length / win.length, `ventanas, R/ξ = ${r}`); await nextFrame(); }
    rows.push({ label: 'ventanas, κ = 2 (ℓ = 2): Im ω/(ρ̄f′) frente a R/ξ', pred: win.map(([r, v]) => `${r}: ${v}`).join('; '), meas: got.map(v => fmt(v, 3)).join('; '), ok: got.every((v, i) => Math.abs(v - win[i][1]) < 0.005) });
    const k3 = [];
    for (const [r, l, ref] of [[9.7, 3, 0.022], [14.5, 2, 0.030], [7.2, 3, 0], [12.1, 2, 0]]) {
      k3.push({ r, l, ref, v: (await runInWorker('vortex_radial_bdg', [3, r, l]))[1] });
    }
    rows.push({ label: 'κ = 3', pred: 'inestable con R/ξ = 9,7 (ℓ = 3, 0,022) y 14,5 (ℓ = 2, 0,030); estable con 7,2 y 12,1', meas: k3.map(o => `${o.r} (ℓ = ${o.l}): ${fmt(o.v, 3)}`).join('; '), ok: k3.every(o => Math.abs(o.v - o.ref) < 0.004) });
    return {
      id: 104, rows, note: 'Alrededor de un vórtice la velocidad azimutal κ/(m*r) supera a la del sonido local dentro de r_e: es la ergorregión, como la de un agujero negro en rotación (Švančara et al., 2024, con un vórtice gigante en helio-4); la estimación κ/(m*c_s) se queda un 10–13 % corta porque el núcleo deprime la densidad. En la ergorregión hay modos de energía negativa; si el borde los refleja, crecen y el vórtice de carga 2 se divide en dos de carga 1 (Giacomelli y Carusotto, 2020; Patrick et al., 2022). Por eso la división solo aparece en ventanas del tamaño del sistema: sin borde sería superradiancia. El paso conserva exactamente la simetría de inversión de la red (sumas por pares en f32), así que el dipolo no crece.',
      plot: { xlabel: 'paso', ylabel: 'log₁₀ multipolo', series: [{ x: ts, y: q2.map(v => Math.log10(Math.max(v, 1e-300))), label: 'cuadrupolo' }, { x: ts, y: q1.map(v => Math.log10(Math.max(v, 1e-12))), label: 'dipolo', color: '#f0883e' }, ...(from >= 0 ? [{ x: [ts[from], ts[ts.length - 1]], y: [Math.log10(Math.max(q2[from], 1e-300)), Math.log10(Math.max(q2[from], 1e-300)) + pred * (ts[ts.length - 1] - ts[from]) / Math.LN10], label: 'BdG radial', color: '#8b95a7', dash: true }] : [])] }
    };
  }
});

addExperiment({
  id: 105, title: 'Reconexión de anillos', desc: 'Dos anillos de vórtice de R = 20 en 96³ (m = 0,5, g = −0,03: ξ = 6,76, κ = 2π/m* = 3,83), separados 44 en z y 18 en y, con circulaciones que los acercan, durante 760 pasos: la distancia mínima entre las líneas (subcelda) frente a |t − t_r| en escala log-log, con las rectas de pendiente ½ y los prefactores A₋ y A₊. Tarda ~2 minutos.',
  async run(ctx) {
    const rows = [], u = scenarioUniverse('3d-96', 10); $('an-setup').value = '3'; analogConfigure();
    const kappa = 2 * Math.PI / u.analog_fluid_info(0)[1], rec = [], zero = []; let extra = 0;
    await ctx.run(760, 4, d => {
      if (d % 20 !== 0 && d < 540) return;
      const dd = u.vortex_line_distance(), li = u.vortex_line_info();
      if (dd === 0) zero.push(d); else if (!zero.length) extra = Math.max(extra, li[2]);
      rec.push([d, dd]); ctx.progress(d / 760, `paso ${d}: δ = ${fmt(dd, 2)}`);
      S.an.pts = typeof u.vortex_line_points_ptr === 'function'
        ? f32view(u.vortex_line_points_ptr(), u.vortex_line_points_len()).slice()
        : u.vortex_line_points();
      S.an.linfo = Array.from(li);
    });
    const tr = zero.length ? (zero[0] + zero[zero.length - 1]) / 2 : NaN;
    rows.push({ label: 'reconexión', pred: 'δ = 0 entre los pasos 660 y 690 (referencia 675–676), sin vórtices fuera de las dos líneas antes', meas: zero.length ? `pasos ${zero.join(', ')}; puntos fuera antes: ${extra}` : 'no reconectan', ok: zero.length > 0 && zero[0] >= 660 && zero[0] <= 690 && extra === 0 });
    const at640 = rec.find(r => r[0] === 640);
    rows.push({ label: 'acercamiento', pred: 'de δ = 44 a 10,1 en el paso 640', meas: at640 ? `δ = ${fmt(at640[1], 2)} en el paso 640` : '—', ok: at640 ? Math.abs(at640[1] - 10.1) < 1.5 : false });
    const pre = rec.filter(([t, d]) => t < tr && d >= 2.5 && d <= 10), post = rec.filter(([t, d]) => t > tr && d >= 2.5 && d <= 10);
    const A = (pts) => Math.sqrt(pts.reduce((s, [t, d]) => s + d * d * Math.abs(t - tr), 0) / (kappa * pts.reduce((s, [t]) => s + (t - tr) ** 2, 0)));
    const am = A(pre), ap = A(post), al = pre.length > 2 ? linFit(pre.map(([t]) => Math.log(tr - t)), pre.map(([, d]) => Math.log(d))).b : NaN;
    rows.push({ label: 'ley de la distancia, δ = A·√(κ|t − t_r|) con δ entre 2,5 y 10', pred: 'A₊ > 1,3·A₋ (referencia 0,92 antes y 1,6 después); α libre antes 0,39 ± 0,01 (no se llega al ½ asintótico)', meas: `A₋ = ${fmt(am, 3)} (${pre.length} puntos), A₊ = ${fmt(ap, 3)} (${post.length} puntos); α libre = ${fmt(al, 3)}`, ok: ap > 1.3 * am });
    const lg = (pts) => ({ x: pts.map(([t]) => Math.log10(Math.abs(t - tr))), y: pts.map(([, d]) => Math.log10(d)) });
    const xs = [0, 2.3];
    return {
      id: 105, rows, note: 'En 3D los vórtices son líneas. En el fluido de Euler, la reconexión de dos tubos de vorticidad es un candidato a singularidad; en un superfluido ocurre de forma suave a la escala ξ (Koplik y Levine, 1993), porque el núcleo deja de ser una línea matemática. La distancia sigue δ ∝ |t − t_r|^½ con prefactores que dependen de la configuración (Villois, Proment y Krstulovic, 2017), y las líneas se separan más deprisa de lo que se acercan (2020). Lo que la red no da es el exponente ½ limpio: con δ del orden de ξ y un error de localización de ~0,3 celdas no se llega al régimen asintótico. Las líneas se localizan en cada plaqueta con winding por el cero de la interpolación bilineal de Σψ, y dos cubos vecinos con línea son la misma componente.',
      plot: { xlabel: 'log₁₀ |t − t_r|', ylabel: 'log₁₀ δ', series: [{ ...lg(pre), label: 'antes', points: true }, { ...lg(post), label: 'después', points: true, color: '#f0883e' }, { x: xs, y: xs.map(x => Math.log10(am * Math.sqrt(kappa)) + x / 2), label: 'A₋√(κ|Δt|)', color: '#6cb6ff', dash: true }, { x: xs, y: xs.map(x => Math.log10(ap * Math.sqrt(kappa)) + x / 2), label: 'A₊√(κ|Δt|)', color: '#f0883e', dash: true }] }
    };
  }
});

addExperiment({
  id: 106, title: 'Unruh de fermiones', desc: 'El mar lleno de Wilson–Dirac 1D (r = 1, m = 0) en la cadena infinita, restringido a ℓ = 100 sitios: la ocupación de los 10 modos más bajos del generador de Casini–Huerta frente a Fermi–Dirac con T = 1/2π, con el mar del hamiltoniano y con el de Floquet del Trotter simétrico (dt = 0,1, 0,25 y 0,5), y el espectro de entrelazamiento frente a 2π·ω.',
  async run(ctx) {
    const rows = [], sets = [];
    const lev = async (dt) => {
      const lv = Array.from(await runInWorker('unruh_occupations', [100, dt])), out = [];
      for (let k = 0; k < 10; k++) out.push({ x: lv[2 * k], n: lv[2 * k + 1], T: unruhModeTemperature(lv[2 * k], lv[2 * k + 1]) });
      return out;
    };
    const h = await lev(0); sets.push({ pts: h, label: 'hamiltoniano' });
    rows.push({ label: 'mar del hamiltoniano: T de cada nivel (10 más bajos)', pred: '1,000 ± 0,005 veces 1/2π (Bisognano–Wichmann)', meas: h.map(p => fmt(p.T, 4)).join(', '), ok: h.every(p => Math.abs(p.T - 1) < 0.005) });
    for (const [dt, ref] of [[0.1, 0.999], [0.25, 0.996], [0.5, 0.984]]) {
      ctx.progress(0.2 + dt, `Floquet dt = ${dt}`); await nextFrame();
      const f = await lev(dt), m8 = f.slice(0, 8).reduce((s, p) => s + p.T, 0) / 8; if (dt === 0.5) sets.push({ pts: f, label: 'Floquet dt = 0,5' });
      rows.push({ label: `mar de Floquet, dt = ${dt}: 8 niveles centrales`, pred: `${ref}·T (error O(dt²))`, meas: `${fmt(m8, 4)} (de ${fmt(Math.min(...f.slice(0, 8).map(p => p.T)), 4)} a ${fmt(Math.max(...f.slice(0, 8).map(p => p.T)), 4)})`, ok: f.slice(0, 8).every(p => Math.abs(p.T - ref) < 0.01) });
    }
    const es = Array.from(await runInWorker('unruh_entanglement_spectrum', [100, 8])).map(Math.abs), om = h.slice(0, 8).map(p => Math.abs(p.x));
    rows.push({ label: 'espectro de entrelazamiento ε = ln((1 − ν)/ν) frente a 2π·ω', pred: '0,6225, 1,9131, 3,3078 y 4,8125 frente a 0,6225, 1,9130, 3,3077 y 4,8122 (la identidad de las dos cadenas de Ising críticas)', meas: [0, 2, 4, 6].map(k => `${fmt(es[k], 4)} y ${fmt(om[k], 4)}`).join(', '), ok: [0, 2, 4, 6].every(k => Math.abs(es[k] - om[k]) < 2e-3) });
    if (S.scenario === 10 && S.an && S.an.setup === 4) {
      S.an.unruh = h;
    }
    const xs = []; for (let x = -8; x <= 8; x += 0.1) xs.push(x);
    return {
      id: 106, rows, note: 'El vacío de Dirac restringido a un intervalo es térmico respecto al generador de su flujo conforme, con T = 1/2π (Bisognano y Wichmann, 1975; Casini y Huerta, 2009); cerca de cada borde ese generador es el de Rindler, con una velocidad local que crece linealmente desde el borde: es el efecto Unruh, la parte de la radiación de Hawking que vive junto al horizonte. En la red es física conocida (Eisler y Peschel, 2017; Dalmonte, Vermersch y Zoller, 2018); con r = 1 y m = 0 la cadena de Wilson–Dirac son dos cadenas de Ising críticas, para las que este generador ya se estudió (Zhang, Calabrese, Dalmonte y Rajabpour, 2020). Una cadena finita con bordes abiertos estropea los niveles más bajos: por eso se usa la integral en k.',
      plot: { xlabel: 'ω/T', ylabel: 'n', series: [{ x: xs, y: xs.map(x => 1 / (Math.exp(x) + 1)), label: 'Fermi–Dirac', color: '#8b95a7', dash: true }, ...sets.map((s, j) => ({ x: s.pts.map(p => p.x), y: s.pts.map(p => p.n), points: true, label: s.label, color: j ? '#f0883e' : '#6cb6ff' }))] }
    };
  }
});

addExperiment({
  id: 107, title: 'Núcleo de Thomas–Fermi', desc: 'Materia oscura autointeractuante (§2.6; m = 1,5, m* = 42,3, g = −0,0074, γ = 6,5·10⁻⁶): el perfil de Lane–Emden con saturación frente al estado fundamental de Gross–Pitaevskii–Poisson radial con la misma N (espacio infinito) para ρ₀ = 0,15, 0,3 y 0,6, y R½ frente a N comparado con un núcleo de Schive (R ∝ 1/N).',
  async run(ctx) {
    const rows = [], ref = { 0.15: [4087, 1.019], 0.3: [6732, 1.037], 0.6: [9727, 1.083] }, res = {}, series = [], cols = ['#6cb6ff', '#f0883e', '#c3e88d'];
    for (const [j, r0] of [0.15, 0.3, 0.6].entries()) {
      ctx.progress(j / 3, `ρ₀ = ${r0}`); await nextFrame();
      const r = Array.from(await runInWorker('thomas_fermi_radial', [-0.0074, 6.5e-6, 42.3043, r0])); res[r0] = r;
      rows.push({ label: `ρ₀ = ${r0}`, pred: `N = ${ref[r0][0]} ± 1 % y R½(GP)/R½(TF) = ${ref[r0][1]} ± 0,01`, meas: `N = ${fmt(r[0], 1)}, borde ${fmt(r[1], 2)}, R½ = ${fmt(r[2], 3)} (TF) y ${fmt(r[3], 3)} (GP): ${fmt(r[3] / r[2], 4)}; ρ₀(GP) = ${fmt(r[4], 4)}`, ok: Math.abs(r[0] / ref[r0][0] - 1) < 0.01 && Math.abs(r[3] / r[2] - ref[r0][1]) < 0.01 });
      const p = Array.from(await runInWorker('thomas_fermi_profiles', [-0.0074, 6.5e-6, 42.3043, r0])), nt = p[0], ng = p[1 + 2 * nt];
      series.push({ x: p.slice(1, 1 + nt), y: p.slice(1 + nt, 1 + 2 * nt), label: `TF ρ₀ = ${r0}`, color: cols[j], dash: true });
      const gr = p.slice(2 + 2 * nt, 2 + 2 * nt + ng), gy = p.slice(2 + 2 * nt + ng, 2 + 2 * nt + 2 * ng), keep = gr.map((_, i) => i).filter(i => gr[i] < 40);
      series.push({ x: keep.map(i => gr[i]), y: keep.map(i => gy[i]), label: `GP ρ₀ = ${r0}`, color: cols[j] });
    }
    const n1 = res[0.15][0], n3 = res[0.6][0], r1 = res[0.15][1], r3 = res[0.6][1];
    rows.push({ label: 'relación masa-radio', pred: 'al multiplicar N por 2,4 el borde baja un ~9 % (saturación); un núcleo de Schive (g = 0) bajaría un factor 2,4', meas: `N × ${fmt(n3 / n1, 2)}: borde × ${fmt(r3 / r1, 3)} (Schive: × ${fmt(n1 / n3, 3)})`, ok: r3 / r1 > 0.85 && r3 / r1 < 0.95 });
    return {
      id: 107, rows, note: 'Cuando la repulsión domina a la presión cuántica, dentro del núcleo |g|·f(ρ) − γΦ = μ: con f lineal el perfil es ρ₀·sen(kr)/(kr) y el radio π·√(|g|/4πγ) no depende de la masa (Böhmer y Harko, 2007); con la saturación hay que resolver Lane–Emden y el radio baja algo al crecer N. Junto con el núcleo de Schive (radio ∝ 1/N) y la rama densa de las estrellas de axiones completa la relación masa-radio de Chavanis (2011). R½ es el radio en que la densidad baja a la mitad de la central; GP se separa de Thomas–Fermi un 1,5, 3 y 8 % (referencia 1,9, 3,7 y 8,3 %): la presión cuántica. Hace falta R/ξ ≳ 7–10: en 64³ no se forma el núcleo y en 128³ sí, pero no cabe en el navegador; la comprobación en la caminata 3D (R½ = 15,4 y ρ₀ = 0,25, estables a < 1 % en 500 pasos) es un test nativo (§5, test 161).',
      plot: { xlabel: 'r (celdas)', ylabel: 'ρ(r)', series }
    };
  }
});
}
