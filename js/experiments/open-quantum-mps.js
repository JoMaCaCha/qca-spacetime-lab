// Effective EFT, Open Quantum Systems, MPS/Schwinger, Lorentz & Causal Sets (Exps 108–121).

import {
  withAux,
  withAuxAsync,
  fmt,
  e3,
  gaussRng,
} from '../utils.js';

export function registerOpenQuantumMps(api, helpers) {
  const {
    Universe,
    addExperiment,
    runInWorker,
    yieldFrame: nextFrame,
  } = api;
  const { auxScenario, auxUniverse } = helpers;

  // ---------------------------------------------------------------- experimento de la fase 12: la ecuación efectiva
  const ENV_TERMS = [
    'φ', '−i∂φ', '∂²φ', 'i∂³φ', '∂⁴φ', 'ρφ', 'ρ²φ', 'ρ³φ', '(∂²ρ)φ', 'iρφ', 'i∂²φ',
  ];

  addExperiment({
    id: 108,
    title: 'La ecuación efectiva, aprendida de los datos',
    desc:
      'Regresión dispersa (SINDy/PDE-FIND con STRidge) de la envolvente de la banda ' +
      'focalizante en una tira de 2048 celdas: campo de la banda con ρ̄ = 0,02 y ' +
      'k_c = 0,2, pasos 40–99, biblioteca de 11 términos. Con m = 0,3, 0,5, 0,8 y 1,2 ' +
      '(g = 0,1), con g = −0,05 y con α = 0,5: m* frente a dim·tan m, g, E_max, los ' +
      'términos descartados y la no linealidad con derivadas frente a −g/(8 sen²m).',
    async run(ctx) {
      const rows = [];
      const ms = [0.3, 0.5, 0.8, 1.2];
      const res = [];
      const get = async (m, g, a, s) =>
        Array.from(await runInWorker('discover_envelope_equation', [m, g, a, s]));

      for (const [i, m] of ms.entries()) {
        res.push(await get(m, 0.1, 0, 1));
        ctx.progress((i + 1) / 7, `m = ${m}`);
        await nextFrame();
      }

      const mst = res.map((r) => r[12]);
      const pm = ms.map((m) => 2 * Math.tan(m));
      rows.push({
        label: 'm* = −1/(2·c_∂²) con m = 0,3, 0,5, 0,8 y 1,2',
        pred:
          `dim·tan m = ${pm.map((v) => fmt(v, 4)).join(', ')} ` +
          '(±1 %; referencia −0,66, −0,23, −0,06 y 0,00 %)',
        meas: mst.map((v, i) => `${fmt(v, 4)} (${fmt(100 * (v / pm[i] - 1), 2)} %)`).join(', '),
        ok: mst.every((v, i) => Math.abs(v / pm[i] - 1) < 0.01),
      });

      const gs = res.map((r) => -r[5]);
      rows.push({
        label: 'g = −c_ρφ',
        pred: '0,1 ± 2 %',
        meas: gs.map((v) => fmt(v, 4)).join(', '),
        ok: gs.every((v) => Math.abs(v / 0.1 - 1) < 0.02),
      });

      const em = res.map((r) => r[13]);
      rows.push({
        label: 'E_max = −c_ρφ/c_ρ²φ (la serie ρ − ρ²/E_max + …)',
        pred: '1 (entre 0,8 y 1,2; referencia 0,92–0,99)',
        meas: em.map((v) => fmt(v, 3)).join(', '),
        ok: em.every((v) => v > 0.8 && v < 1.2),
      });

      const drop = res.every((r) => r[1] === 0 && r[3] === 0 && r[10] === 0);
      const irho = Math.max(...res.map((r) => Math.abs(r[9]) / 0.1));
      rows.push({
        label: 'términos descartados',
        pred:
          'sin deriva (−i∂φ, i∂³φ) ni disipación (i∂²φ): la norma se conserva y ' +
          'x → −x es una simetría',
        meas:
          `${drop ? 'los tres en 0' : 'alguno sobrevive'}; ` +
          `|c_iρφ|/g ≤ ${fmt(100 * irho, 2)} %`,
        ok: drop && irho < 0.01,
      });

      const pc = ms.map((m) => -0.1 / (8 * Math.sin(m) ** 2));
      const rat = res.map((r, i) => r[8] / pc[i]);
      rows.push({
        label: 'no linealidad con derivadas (∂²ρ)φ',
        pred:
          `−g/(8 sen²m) = ${pc.map((v) => fmt(v, 4)).join(', ')}: el espinor de la banda ` +
          'cambia con k (|∂_ku|² = 1/(8 sen²m)); con esta biblioteca, 0,70–0,83 de la predicción',
        meas: res.map((r, i) => `${fmt(r[8], 4)} (${fmt(rat[i], 2)})`).join(', '),
        ok: rat.every((v) => v > 0.6 && v < 1.0),
      });

      ctx.progress(5 / 7, 'α = 0,5');
      await nextFrame();
      const ra = await get(0.5, 0.1, 0.5, 1);
      const d = (ra[8] - res[1][8]) / 0.1;
      rows.push({
        label: 'acoplamiento con los vecinos α = 0,5 (§2.2)',
        pred: 'añade −α/4·g = −0,125·g a (∂²ρ)φ (referencia −0,095·g, el mismo 0,76)',
        meas: `Δc/g = ${fmt(d, 3)}`,
        ok: d < -0.07 && d > -0.13,
      });

      ctx.progress(6 / 7, 'g = −0,05');
      await nextFrame();
      const rr = await get(0.5, -0.05, 0, 1);
      const pr = Array.from(await runInWorker('parametric_resonance', [0.5, -0.05, 0.5, 1, 4096, 0]));
      rows.push({
        label: 'g = −0,05: el signo y el límite',
        pred:
          'c_ρφ = +0,05 ± 2 %: una NLS repulsiva, con espectro de Bogoliubov real y ' +
          'estable; la caminata con ese signo hierve a ≈ 0,30·c_s/ξ por la resonancia de Floquet (§2.7)',
        meas:
          `c_ρφ = ${fmt(rr[5], 5)}; la caminata: ${e3(pr[0])} por paso en ` +
          `q = ${fmt(Math.min(pr[1], 2 * Math.PI - pr[1]), 3)} ` +
          `(${fmt(pr[4], 3)}·c_s/ξ); la ecuación aprendida: 0`,
        ok: Math.abs(rr[5] / 0.05 - 1) < 0.02 && pr[0] > 1e-4,
      });

      const r5 = res[1];
      const coefList = ENV_TERMS
        .map((n, i) => `${n} ${r5[i] === 0 ? '0' : fmt(r5[i], 5)}`)
        .join(', ');
      const mPlot = [0.25, 0.4, 0.6, 0.8, 1.0, 1.2];
      return {
        id: 108,
        rows,
        note:
          `Coeficientes con m = 0,5 y g = 0,1 (0 = descartado): ${coefList}; ` +
          `residuo relativo ${e3(r5[11])}. La regresión dispersa escribe i∂_tφ como ` +
          'combinación lineal de una biblioteca de términos y se queda con los pocos ' +
          'que hacen falta (Brunton, Proctor y Kutz, 2016; Rudy et al., 2017; para ' +
          'redes fotónicas no lineales, Smolina et al., 2025). Recupera la NLS ' +
          'saturable con la masa de la banda y el g de la caminata, y además una no ' +
          'linealidad con derivadas que ninguna NLS estándar tiene: la densidad que ' +
          've la fase es Σ|ψ_c|² = ρ + ½|∂_ku|²·∂²ρ, porque el espinor de la banda ' +
          'cambia con k. Hay que trabajar con ρ ≪ E_max (si no, la serie de la ' +
          'saturación no converge) y con longitudes de onda largas (si no, la ' +
          'dispersión más allá de k⁴ contamina). Una red neuronal informada por la ' +
          'física no aportaría nada aquí: como solucionador es una aproximación de ' +
          'un paso que ya es exacto, y para descubrir la ecuación necesita estos ' +
          'mismos términos con un optimizador no convexo y estocástico (con modos de ' +
          'fallo conocidos en dinámica oscilatoria larga). Y ningún modelo de continuo ' +
          'de la envolvente, aprendido como sea, contiene la resonancia de Floquet: ' +
          'acopla bandas distintas módulo 2π y solo existe porque el tiempo es discreto.',
        plot: {
          xlabel: 'm',
          ylabel: 'm*',
          series: [
            {
              x: mPlot,
              y: mPlot.map((m) => 2 * Math.tan(m)),
              label: 'dim·tan m',
              color: '#8b95a7',
              dash: true,
            },
            { x: ms, y: mst, label: 'aprendida', points: true },
          ],
        },
      };
    },
  });

  // ---------------------------------------------------------------- experimento de la fase 13: contraste con la física real
  addExperiment({
    id: 109,
    title: 'Contraste con la física real',
    desc:
      'La cinemática de todas las caminatas a escala de Planck (Δx = ℓ_P, c = 1 celda/paso): ' +
      'el orden y los coeficientes de su violación de Lorentz (|v_g| − 1 = A₁·kΔx + A₂·(kΔx)², ' +
      '2000 direcciones), la simetría ω(k) = ω(−k), las cotas sobre Δx del estallido GRB 221009A ' +
      '(LHAASO), la velocidad de la caminata de Grover con k ≫ m frente a la isotropía de los ' +
      'electrones relativistas, la dependencia de la cota de tiempo de vuelo de la orientación ' +
      'de la red y la birrefringencia obligatoria del fotón autoconjugado de las reglas con ' +
      'ω(k) ≠ ω(−k), con las cotas de polarización de Kislat y Krawczynski (72 fuentes, los 16 ' +
      'coeficientes de dimensión 5 de la SME).',
    async run(ctx) {
      const rows = [];
      const rng = gaussRng(109);
      const names = [
        'Weyl de orden fijo (variante 0)',
        'Weyl y Dirac alternados (y los fermiones del modelo estándar)',
        'bombeos de Higashikawa',
        'fotón de red (Maxwell, κ = 1, s = 2)',
        'Wilson–Dirac (dt → 0)',
        'fotón de Mlodinow y Brun (control)',
      ];
      const ref = [
        { n: 1, mx: 0.385, rms: 0.195 },
        { n: 2 },
        { n: 2 },
        { n: 2, mn: -0.094, mx: -0.010 },
        { n: 2 },
        { n: 1, mx: 0.192, rms: 0.0976 },
      ];

      const c = [];
      for (let w = 0; w < 6; w++) {
        c.push(Array.from(await runInWorker('lorentz_violation_coefficients', [w])));
        ctx.progress((w + 1) / 10, names[w]);
        await nextFrame();
      }

      for (let w = 0; w < 6; w++) {
        const x = c[w];
        const r = ref[w];
        const pred = r.n === 1
          ? `n = 1 (ω(k) ≠ ω(−k)); A₁ máx ${r.mx}, rms ${r.rms}`
          : `n = 2 (ω par)${r.mn ? `; A₂ entre ${r.mn} y ${r.mx}, subluminal` : ''}`;
        const ok = x[0] === r.n && (
          r.n === 1
            ? Math.abs(x[2] / r.mx - 1) < 0.01 && Math.abs(x[3] / r.rms - 1) < 0.02
            : Math.abs(x[4]) < 1e-12 && (
              !r.mn || (Math.abs(x[1] / r.mn - 1) < 0.05 && Math.abs(x[2] / r.mx - 1) < 0.05)
            )
        );
        const rmsStr = x[5] < 100 ? fmt(x[5], 3) : e3(x[5]);
        const worstStr = x[6] < 100 ? fmt(x[6], 3) : e3(x[6]);
        rows.push({
          label: names[w],
          pred,
          meas:
            `n = ${x[0]}; A entre ${fmt(x[1], 4)} y ${fmt(x[2], 4)}, rms ${fmt(x[3], 4)}; ` +
            `ω(k) − ω(−k) = ${e3(x[4])}; Δx < ${rmsStr}·ℓ_P (rms) y ${worstStr}·ℓ_P (peor dirección)`,
          ok,
        });
      }

      rows.push({
        label: 'la cota de Mlodinow y Brun',
        pred:
          '√⟨(n_x·n_y·n_z)²⟩ = 1/√105 = 0,0976; ellos usan √(4π/105) = 0,346 y dan Δx < 0,36·ℓ_P',
        meas: `rms ${fmt(c[5][3], 4)}: Δx < ${fmt(c[5][5], 3)}·ℓ_P`,
        ok: Math.abs(c[5][5] - 1.25) < 0.05,
      });

      // orientaciones al azar de la red respecto a la fuente (semilla determinista): fracción excluida
      ctx.progress(0.65, 'orientaciones');
      await nextFrame();
      const EP = 1.22089e19;
      const frac = [0, 0];
      const N = 200000;
      const e1 = (v) => (v > 0 ? 1.0e20 : 1.1e20);
      for (let i = 0; i < N; i++) {
        if (i > 0 && i % 20000 === 0) await nextFrame();
        let a = rng();
        let b = rng();
        let d = rng();
        const nn = Math.hypot(a, b, d);
        a /= nn;
        b /= nn;
        d /= nn;
        const s = a * b * d;
        if (EP / (Math.abs(s) * e1(s)) < 1) frac[0]++;
        if (EP / (Math.abs(2 * s) * e1(2 * s)) < 1) frac[1]++;
      }
      rows.push({
        label: 'orientación de la red (tiempo de vuelo, una sola fuente)',
        pred:
          'una red de ℓ_P excluida en el 29 % (fotón de Mlodinow y Brun) y en el 57 % ' +
          '(orden fijo como fotón) de las orientaciones; con ≤ 3 fuentes hay siempre una ' +
          'orientación sin cota (la birrefringencia, abajo, cierra esta escapatoria)',
        meas: `${fmt(100 * frac[0] / N, 1)} % y ${fmt(100 * frac[1] / N, 1)} %`,
        ok: Math.abs(frac[0] / N - 0.29) < 0.01 && Math.abs(frac[1] / N - 0.57) < 0.01,
      });

      // birrefringencia del fotón autoconjugado: campo real F = E + iB del fotón de Mlodinow y Brun
      ctx.progress(0.7, 'birrefringencia');
      await nextFrame();
      const rr = Array.from(await runInWorker('photon_polarization_rotation', [0.21, 0.13, 0.07, 4000]));
      rows.push({
        label: 'fotón de Mlodinow y Brun como campo real (F = E + iB), k = (0,21; 0,13; 0,07)',
        pred:
          'el espectro en −k debe ser el de k cambiado de signo: las dos helicidades van ' +
          `con ω(k) y ω(−k) y la polarización lineal rota (ω(k) − ω(−k))/2 = ${e3(rr[1])} ` +
          'rad/paso (ellos afirman que las helicidades están degeneradas y no hay ' +
          'birrefringencia, pero su propia matriz de 6×6, ecs. 16–17, es diag(R(k), R(−k)))',
        meas:
          `rotación ${e3(rr[0])} rad/paso; helicidades de los modos ` +
          `${fmt(rr[2], 4)} y ${fmt(rr[3], 4)}`,
        ok: Math.abs(rr[0] / rr[1] - 1) < 1e-3 && rr[2] > 0.99 && rr[3] < -0.99,
      });

      rows.push({
        label: 'cota por birrefringencia (Kislat y Krawczynski, 2017)',
        pred:
          'SME: Σ Y_jm·k_(V)jm^(5) = A₁(n̂)·Δx/2 (la separación de helicidades es ' +
          'A₁·k²·Δx = 2k²·Σ Y·k); con las 16 cotas de polarización óptica (72 fuentes) y ' +
          'la red en cualquier orientación, Δx < 1,4·10⁻⁶·ℓ_P (mediana) y < 2,45·10⁻⁶·ℓ_P ' +
          '(supremo) para Mlodinow y Brun; la mitad con el orden fijo como fotón',
        meas:
          `Mlodinow y Brun: ${e3(c[5][7])}·ℓ_P (mediana) y ${e3(c[5][8])}·ℓ_P ` +
          `(peor de 800 orientaciones); orden fijo: ${e3(c[0][7])} y ${e3(c[0][8])}; ` +
          `norma de k_(V)^(5): ${fmt(c[5][9], 4)}·Δx y ${fmt(c[0][9], 4)}·Δx ` +
          '(√(4π/105)/2 = 0,1730)',
        ok:
          Math.abs(c[5][7] / 1.38e-6 - 1) < 0.1 &&
          c[5][8] > 2.0e-6 &&
          c[5][8] < 2.45e-6 &&
          Math.abs(c[0][8] / c[5][8] - 0.5) < 0.01 &&
          [1, 2, 3, 4].every((w) => Number.isNaN(c[w][7])),
      });

      // cotas de línea de visión por polarización de GRB (Data Tables 2026, tabla D21; deducidas por razones teóricas)
      const grbRaw = [
        [27, 6, 2e-34],
        [112, 279, 7e-35],
        [61, 229, 2e-34],
        [129, 333, 1e-34],
        [37, 0, 1.2e-34],
      ];
      const grb = grbRaw.map(([t, f, L]) => {
        const th = t * Math.PI / 180;
        const ph = f * Math.PI / 180;
        return [Math.sin(th) * Math.cos(ph), Math.sin(th) * Math.sin(ph), Math.cos(th), L];
      });

      const gb = new Float64Array(100000);
      for (let i = 0; i < 100000; i++) {
        if (i > 0 && i % 10000 === 0) await nextFrame();
        // orientación uniforme: cuaternión normalizado (semilla determinista, sin arrays temporales)
        let a = rng();
        let b = rng();
        let cq = rng();
        let d = rng();
        const invQ = 1 / Math.hypot(a, b, cq, d);
        a *= invQ;
        b *= invQ;
        cq *= invQ;
        d *= invQ;
        const aa = a * a;
        const bb = b * b;
        const cc = cq * cq;
        const dd = d * d;
        const r00 = aa + bb - cc - dd;
        const r01 = 2 * (b * cq - a * d);
        const r02 = 2 * (b * d + a * cq);
        const r10 = 2 * (b * cq + a * d);
        const r11 = aa - bb + cc - dd;
        const r12 = 2 * (cq * d - a * b);
        const r20 = 2 * (b * d - a * cq);
        const r21 = 2 * (cq * d + a * b);
        const r22 = aa - bb - cc + dd;
        let best = Infinity;
        for (let gi = 0; gi < grb.length; gi++) {
          const g = grb[gi];
          const g0 = g[0];
          const g1 = g[1];
          const g2 = g[2];
          const m0 = r00 * g0 + r10 * g1 + r20 * g2;
          const m1 = r01 * g0 + r11 * g1 + r21 * g2;
          const m2 = r02 * g0 + r12 * g1 + r22 * g2;
          const val = 2 * g[3] / Math.max(Math.abs(m0 * m1 * m2), 1e-300);
          if (val < best) best = val;
        }
        gb[i] = best * EP;
      }
      gb.sort();
      rows.push({
        label: 'cota por polarización de GRB (línea de visión, 5 direcciones)',
        pred:
          '|Σ Y_jm(θ, φ)·k_(V)jm^(5)| < 0,7–2·10⁻³⁴ GeV⁻¹ (Kostelecký y Mewes, 2013; ' +
          'Stecker, 2011; deducidas por razones teóricas): c·Δx < 1,64·10⁻¹⁴·ℓ_P (mediana) ' +
          'y < 3,44·10⁻¹³·ℓ_P (supremo)',
        meas:
          `mediana ${e3(gb[gb.length >> 1])}·ℓ_P; ` +
          `la peor de 10⁵ orientaciones, ${e3(gb[gb.length - 1])}·ℓ_P`,
        ok:
          Math.abs(gb[gb.length >> 1] / 1.64e-14 - 1) < 0.1 &&
          gb[gb.length - 1] < 3.45e-13,
      });

      // la caminata de Grover con k ≫ m
      const dirs = [[1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 1, 0], [3, 2, 1]];
      const vs = [];
      for (const dd of dirs) {
        vs.push(await runInWorker('grover_relativistic_speed', [3, 0.001, 100, dd[0], dd[1], dd[2]]));
        await nextFrame();
      }
      const inf = dirs.map((dd) => Math.max(...dd.map(Math.abs)) / Math.hypot(...dd));
      rows.push({
        label: 'caminata de Grover 3D con k = 100·m',
        pred:
          `v → ‖n̂‖∞ = ${inf.map((v) => fmt(v, 4)).join(', ')}: ` +
          'anisotropía de orden 1 que depende de k/m, no de kΔx',
        meas: vs.map((v) => fmt(v, 4)).join(', '),
        ok: vs.every((v, i) => Math.abs(v - inf[i]) < 0.001),
      });
      rows.push({
        label: 'frente a los electrones relativistas',
        pred:
          'anisotropía de la velocidad máxima < 7·10⁻¹⁵–2·10⁻¹⁷ ' +
          '(nebulosa del Cangrejo, γ ≈ 3·10⁹; Altschul, 2006)',
        meas:
          `la caminata de Grover predice ${fmt(1 - Math.min(...vs), 3)} entre ejes y ` +
          'diagonales: refutada por ≥ 13 órdenes de magnitud, a cualquier escala de red',
        ok: true,
      });

      const th = [];
      const vt = [];
      for (let k = 0; k <= 9; k++) {
        const t = k * Math.PI / 36;
        th.push(t * 180 / Math.PI);
        vt.push(await runInWorker(
          'grover_relativistic_speed',
          [2, 0.001, 100, Math.cos(t), Math.sin(t), 0],
        ));
        ctx.progress(0.75 + 0.025 * k);
        await nextFrame();
      }
      return {
        id: 109,
        rows,
        note:
          'Veredicto. Refutado: la materia de la caminata de Grover como materia relativista, ' +
          'a cualquier escala de red (con k ≫ m cada canal viaja por su eje); una red de Planck ' +
          'con un paso de orden fijo, porque un fotón que es su propia antipartícula y tiene ' +
          'ω(k) ≠ ω(−k) es birrefringente (la propia matriz de Mlodinow y Brun no es degenerada) ' +
          'y la polarización óptica de 72 fuentes deja Δx < 2,4·10⁻⁶·ℓ_P en cualquier orientación ' +
          'de la red, o < 3,4·10⁻¹³·ℓ_P con la de GRB; que la gravedad emerja del modelo base ' +
          '(§3.4) y que el modelo estándar emerja de la sopa (§3.5). Compatible e inobservable ' +
          'hoy, pero solo para campos libres: una red de hasta ~10⁷·ℓ_P con caminatas de tipo ' +
          'Dirac de orden palindrómico, cuya primera corrección es cuadrática y no birrefringente ' +
          'porque U(−k) = U(k)†. La prueba decisiva pendiente es la interacción: con un regulador ' +
          'de red, las correcciones de un lazo generan violación de Lorentz de dimensión 4 sin ' +
          'suprimir por E/E_P (Collins et al., 2004), y la app no tiene un autómata de muchos ' +
          'cuerpos con interacción. La afirmación de que el modelo es el espacio-tiempo real no se ' +
          'puede confirmar: un resultado nulo solo empuja Δx hacia abajo. La corrección del factor ' +
          '√(4π) y el argumento de las orientaciones siguen siendo correctos para el tiempo de ' +
          'vuelo, pero la birrefringencia los hace irrelevantes. El principio (dimensión impar ⇒ ' +
          'birrefringencia) es conocido en la teoría efectiva (Myers y Pospelov, 2003; SME); lo ' +
          'propio es su versión de red y su aplicación a los autómatas publicados.',
        plot: {
          xlabel: 'ángulo con el eje x (°), 2D, k = 100·m',
          ylabel: 'velocidad',
          series: [
            {
              x: th,
              y: th.map((t) => Math.max(Math.cos(t * Math.PI / 180), Math.sin(t * Math.PI / 180))),
              label: '‖n̂‖∞',
              color: '#8b95a7',
              dash: true,
            },
            { x: th, y: vt, label: 'caminata de Grover', points: true },
            { x: th, y: th.map(() => 1), label: 'relatividad (isótropa)', color: '#c3e88d', dash: true },
          ],
        },
      };
    },
  });

  // ---------------------------------------------------------------- experimentos de la fase 14: sistemas cuánticos abiertos, complejidad y extensiones BSM
  addExperiment({
    id: 110,
    title: 'Falso vacío y bloqueo cuántico (Cosmic Lockdown)',
    desc:
      'Módulo cuántico abierto de un modo en pozo doble asimétrico V(φ) = λ(φ² − v²)² − ε·φ ' +
      '(Christie, Joo, Kaplanek, Vennin y Wands, JCAP 09, 2026): partícula clásica atrapada ' +
      'frente a túnel unitario (γ = 0) y supresión por efecto Zenón cuántico bajo decoherencia ' +
      'de Lindblad fría (γ = 1 y γ = 8). Además, dinámica clásica espacial de burbujas en el ' +
      'Higgs abeliano (q = 0, ε = 0,03): colapso subcrítico (R < R_c) frente a expansión ' +
      'supercrítica (R > R_c).',
    async run(ctx) {
      const rows = [];
      const runFV = async (gamma, kind) => {
        const raw = Array.from(await runInWorker(
          'false_vacuum_lockdown',
          [0.5, 1.45, 0.025, 1.0, gamma, kind, 14.0, 350],
        ));
        const npts = Math.round(raw[9]);
        const ts = [];
        const ps = [];
        const purs = [];
        for (let i = 0; i < npts; i++) {
          ts.push(raw[10 + 3 * i]);
          ps.push(raw[11 + 3 * i]);
          purs.push(raw[12 + 3 * i]);
        }
        return { raw, ts, ps, purs };
      };

      ctx.progress(0.15, 'túnel unitario (γ = 0)');
      await nextFrame();
      const c0 = await runFV(0.0, 1);
      ctx.progress(0.35, 'decoherencia γ = 1');
      await nextFrame();
      const c1 = await runFV(1.0, 1);
      ctx.progress(0.55, 'bloqueo cuántico γ = 8');
      await nextFrame();
      const c8 = await runFV(8.0, 1);

      rows.push({
        label: 'control clásico (E₀ < V_barrera)',
        pred: 'E₀ < V_B y cruce clásico = 0',
        meas: `E₀ = ${fmt(c0.raw[5], 3)} < V_B = ${fmt(c0.raw[6], 3)}; cruce = ${c0.raw[7]}`,
        ok: c0.raw[5] < c0.raw[6] && c0.raw[7] === 0,
      });
      rows.push({
        label: 'túnel cuántico unitario (γ = 0)',
        pred: 'P_verdadero máx > 0,50 y pureza = 1,000',
        meas:
          `P_máx = ${fmt(c0.raw[1], 4)}, pureza = ${fmt(c0.raw[3], 6)}, ` +
          `err traza = ${e3(c0.raw[4])}`,
        ok: c0.raw[1] > 0.50 && Math.abs(c0.raw[3] - 1) < 1e-8 && c0.raw[4] < 1e-10,
      });
      rows.push({
        label: 'bloqueo cuántico (γ = 1 y γ = 8)',
        pred: 'supresión monótona del túnel (Zenón cuántico: P_máx(γ = 8) < 0,25·P_máx(0))',
        meas:
          `γ = 1: ${fmt(c1.raw[1], 4)}; γ = 8: ${fmt(c8.raw[1], 4)} ` +
          `(pureza ${fmt(c8.raw[3], 3)})`,
        ok: c1.raw[1] < c0.raw[1] && c8.raw[1] < 0.25 * c0.raw[1],
      });

      ctx.progress(0.75, 'burbujas en el Higgs 2D');
      await nextFrame();
      const uh = ctx.universe('2d-64');
      uh.set_field_substeps(4);
      uh.set_em(2, 0.0, 0.25);
      uh.set_relaxation(0.0);
      uh.set_higgs(1, 1.0, 0.04);
      uh.set_higgs_bias(0.03);
      uh.seed_vacuum_bubble(32, 32, 0, 2.5, 1.5);
      const f0sub = uh.higgs_true_vacuum_fraction();
      const e0 = uh.higgs_energy();
      await ctx.run(40, 10);
      const f1sub = uh.higgs_true_vacuum_fraction();
      const e1 = uh.higgs_energy();
      uh.seed_vacuum_bubble(32, 32, 0, 9.0, 1.8);
      const f0sup = uh.higgs_true_vacuum_fraction();
      await ctx.run(30, 10);
      const f1sup = uh.higgs_true_vacuum_fraction();
      const relDE = Math.abs(e1 - e0) / Math.max(1, Math.abs(e0));
      rows.push({
        label: 'burbuja 2D subcrítica (R = 2,5 < R_c ≈ 4,44)',
        pred: 'colapsa al falso vacío (f → 0) con energía conservada',
        meas: `f: ${fmt(f0sub, 4)} → ${fmt(f1sub, 4)}; ΔE/E = ${e3(relDE)}`,
        ok: f1sub < 0.001 && relDE < 5e-3,
      });
      rows.push({
        label: 'burbuja 2D supercrítica (R = 9,0 > R_c)',
        pred: 'se expande y convierte el falso vacío (f_fin > 2·f_0)',
        meas:
          `f: ${fmt(f0sup, 4)} → ${fmt(f1sup, 4)} ` +
          `(×${fmt(f1sup / Math.max(1e-6, f0sup), 2)})`,
        ok: f1sup > 2.0 * f0sup,
      });

      return {
        id: 110,
        rows,
        note:
          'Un entorno cuántico frío que monitoriza el campo por debajo de la barrera suprime ' +
          'las coherencias entre pozos y frena el decaimiento del falso vacío (efecto Zenón / ' +
          'Cosmic Lockdown; Christie et al., JCAP 09, 2026). Conviene separar dos físicos: la ' +
          'nucleación por túnel es puramente cuántica (módulo Lindblad), mientras que la ' +
          'expansión o colapso de una burbuja ya nucleada en el Higgs abeliano es dinámica ' +
          'clásica de pared.',
        plot: {
          xlabel: 't',
          ylabel: 'P(vacío verdadero)',
          series: [
            { x: c0.ts, y: c0.ps, label: 'unitario (γ = 0)', color: '#6cb6ff' },
            { x: c1.ts, y: c1.ps, label: 'Lindblad γ = 1', color: '#f0883e' },
            { x: c8.ts, y: c8.ps, label: 'bloqueo γ = 8', color: '#c3e88d' },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 111,
    title: 'Función de Wigner, no gaussianidad y límite de TWA',
    desc:
      'Evolución exacta de Lindblad en base de Fock (N_F = 24; Ireland y Vennin, JCAP 07, 2026): ' +
      '(1) compresión gaussiana pura (teorema de Hudson: N_W = 0, TWA válida); (2) no ' +
      'gaussianidad cúbica/cuártica (N_W > 0, donde TWA falla); (3) supresión por decoherencia ' +
      'ambiental; (4) control térmico sobre un estado gato de Schrödinger (por qué la coherencia ' +
      'macroscópica no sobrevive en baños cálidos).',
    async run(ctx) {
      const rows = [];
      const runW = async (om, xi, g3, g4, gphi, gth, nth, init, a0, tm) =>
        runInWorker('wigner_open_oscillator', [om, xi, g3, g4, gphi, gth, nth, init, a0, tm, 200, 48, 4.5]);

      ctx.progress(0.2, 'compresión gaussiana');
      await nextFrame();
      const g = Array.from((await runW(0.0, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 1.4)).stats);
      ctx.progress(0.45, 'no gaussianidad');
      await nextFrame();
      const ngRes = await runW(0.15, 0.45, 0.14, 0.08, 0.0, 0.0, 0.0, 0, 0.0, 2.2);
      const ng = Array.from(ngRes.stats);
      const ngrid = ngRes.ngrid;
      const wdata = Array.from(ngRes.grid);
      ctx.progress(0.7, 'decoherencia');
      await nextFrame();
      const dec = Array.from((await runW(0.15, 0.45, 0.14, 0.08, 0.45, 0.25, 0.5, 0, 0.0, 2.2)).stats);
      ctx.progress(0.9, 'gato en baño térmico');
      await nextFrame();
      const cat0 = Array.from((await runW(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2, 1.8, 0.0)).stats);
      const catW = Array.from((await runW(0.0, 0.0, 0.0, 0.0, 0.0, 0.35, 3.0, 2, 1.8, 1.0)).stats);

      rows.push({
        label: 'compresión gaussiana pura (teorema de Hudson)',
        pred: 'estado comprimido puro con N_W < 10⁻³ (TWA exacta)',
        meas:
          `N_W = ${e3(g[0])}, pureza = ${fmt(g[2], 4)}, ` +
          `Δq²/Δp² = ${fmt(g[3] / Math.max(1e-9, g[4]), 2)}`,
        ok: g[0] < 1e-3 && g[2] > 0.999,
      });
      rows.push({
        label: 'interacción no gaussiana (g₃ = 0,14, g₄ = 0,08)',
        pred: 'N_W > 0,10 y W_mín < −0,02 (regiones azules: TWA falla)',
        meas: `N_W = ${fmt(ng[0], 4)}, W_mín = ${fmt(ng[1], 4)}, ∫W = ${fmt(ng[5], 4)}`,
        ok: ng[0] > 0.10 && ng[1] < -0.02,
      });
      rows.push({
        label: 'decoherencia ambiental sobre el estado no gaussiano',
        pred: 'suprime la negatividad (< 25 % del caso unitario)',
        meas:
          `N_W = ${fmt(dec[0], 4)} (${fmt(100 * dec[0] / Math.max(1e-9, ng[0]), 1)} %), ` +
          `pureza = ${fmt(dec[2], 3)}`,
        ok: dec[0] < 0.25 * ng[0],
      });
      rows.push({
        label: 'gato de Schrödinger (α = 1,8) en baño térmico (n_th = 3)',
        pred: 'puro: N_W > 0,25 → cálido: N_W < 0,02 y estado mezcla (no colapso)',
        meas:
          `puro: N_W = ${fmt(cat0[0], 3)} (S_vN = ${e3(cat0[9])}) → cálido: ` +
          `N_W = ${fmt(catW[0], 4)}, pureza = ${fmt(catW[2], 3)}, S_vN = ${fmt(catW[9], 3)}`,
        ok: cat0[0] > 0.25 && catW[0] < 0.02 && catW[2] < 0.4,
      });

      return {
        id: 111,
        rows,
        note:
          'El mapa muestra W(q, p) del estado no gaussiano (naranja: W > 0; azul: W < 0). ' +
          'Mientras el sistema es gaussiano (como la aproximación de Wigner truncada del ' +
          'experimento 103), W ≥ 0 siempre. Con autointeracciones cúbicas/cuárticas la ' +
          'negatividad de Wigner crece con el tiempo (Ireland y Vennin, JCAP 07, 2026), ' +
          'señalando dónde una evolución clásica por trayectorias deja de bastar. El baño ' +
          'térmico borra rápidamente las franjas de interferencia (incluso a n_th = 3), ' +
          'dejando una mezcla clásica impropia: explica la desaparición de la interferencia ' +
          'pero no resuelve el problema de la medida.',
        plot: {
          xlabel: 'q',
          ylabel: 'p',
          heatmap: {
            n: ngrid,
            data: wdata,
            lim: 4.5,
            wmin: ng[1],
            caption: `N_W = ${fmt(ng[0], 3)}`,
          },
        },
      };
    },
  });

  addExperiment({
    id: 112,
    title: 'Des-compresión (de-squeezing) y pureza frente a entrelazamiento',
    desc:
      'Matriz de covarianza gaussiana 4×4 de dos modos (k, −k) con compresión paramétrica y ' +
      'canales de Lindblad (Micheli, Oshima y Takahashi, PRD 2026): muestra la caída simultánea ' +
      'de pureza y compresión efectiva (r_eff < r_libre) y construye dos estados con la MISMA ' +
      'pureza γ (ajustada a < 10⁻⁸), uno entrelazado (ν̃_− < 0,5, E_N > 0) y otro separable ' +
      '(ν̃_− ≥ 0,5, E_N = 0).',
    async run(ctx) {
      const rows = [];
      const runG = async (g_damp, n_th) => {
        const full = Array.from(await runInWorker(
          'gaussian_desqueezing_run',
          [0.0, 0.5, g_damp, n_th, 0.0, 2.0, 400],
        ));
        const hdr = full.slice(0, 7);
        const npts = Math.round(hdr[6]);
        const t = [];
        const pur = [];
        const reff = [];
        const en = [];
        for (let i = 0; i < npts; i++) {
          t.push(full[7 + 4 * i]);
          pur.push(full[8 + 4 * i]);
          reff.push(full[9 + 4 * i]);
          en.push(full[10 + 4 * i]);
        }
        return { hdr, t, pur, reff, en };
      };

      ctx.progress(0.25, 'evolución libre vs abierta');
      await nextFrame();
      const fr = await runG(0.0, 0.0);
      const op = await runG(0.8, 0.3);
      ctx.progress(0.6, 'comparación a igual pureza');
      await nextFrame();
      const cmp = Array.from(await runInWorker('gaussian_same_purity_comparison', [0.75, 0.10, 0.35, 0.2, 2.0]));
      const hw0 = Array.from(await runInWorker('analog_bogoliubov_entanglement', [0.8, 1.0, 0.0]));
      const hw1 = Array.from(await runInWorker('analog_bogoliubov_entanglement', [0.8, 0.35, 1.0]));

      rows.push({
        label: 'evolución unitaria libre (λ = 0,5, t = 2)',
        pred: `pureza = 1, r = 1,000, E_N = 2/ln 2 = ${fmt(2 / Math.LN2, 3)}`,
        meas: `γ = ${fmt(fr.hdr[0], 5)}, r = ${fmt(fr.hdr[1], 4)}, E_N = ${fmt(fr.hdr[5], 4)}`,
        ok: Math.abs(fr.hdr[0] - 1) < 1e-8 && Math.abs(fr.hdr[1] - 1) < 1e-6,
      });
      rows.push({
        label: 'canal abierto (γ_damp = 0,8, n_th = 0,3): des-compresión',
        pred: 'pureza < 0,6 y r_eff < 0,75·r_libre (con ν_− ≥ 0,5)',
        meas:
          `γ = ${fmt(op.hdr[0], 4)}, r_eff = ${fmt(op.hdr[1], 4)} frente a ` +
          `${fmt(fr.hdr[1], 3)}; ν_− = ${fmt(op.hdr[3], 4)}`,
        ok: op.hdr[0] < 0.6 && op.hdr[1] < 0.75 * fr.hdr[1] && op.hdr[3] >= 0.4999,
      });
      rows.push({
        label: 'misma pureza γ_A = γ_B (estado A entrelazado)',
        pred: 'γ_A = γ_B ± 10⁻⁶, ν̃_−A < 0,5 y E_NA > 0,2',
        meas:
          `γ_A = ${fmt(cmp[0], 6)}, r_A = ${fmt(cmp[1], 3)}, ` +
          `ν̃_−A = ${fmt(cmp[2], 4)}, E_NA = ${fmt(cmp[3], 4)}`,
        ok: Math.abs(cmp[0] - cmp[4]) < 1e-6 && cmp[2] < 0.48 && cmp[3] > 0.2,
      });
      rows.push({
        label: 'misma pureza γ_B = γ_A (estado B separable)',
        pred: 'ν̃_−B ≥ 0,5 y E_NB = 0 (des-comprimido)',
        meas:
          `γ_B = ${fmt(cmp[4], 6)}, r_B = ${fmt(cmp[5], 3)}, ` +
          `ν̃_−B = ${fmt(cmp[6], 4)}, E_NB = ${fmt(cmp[7], 4)}`,
        ok: cmp[6] >= 0.5 && cmp[7] === 0,
      });
      rows.push({
        label: 'pareja de Bogoliubov de Hawking (r = 0,8): puro vs ruido',
        pred: 'η = 1: E_N > 2 → η = 0,35, n_th = 1: separable (E_N = 0)',
        meas:
          `puro E_N = ${fmt(hw0[4], 3)} → ruido E_N = ${fmt(hw1[4], 3)} ` +
          `(ν̃_− = ${fmt(hw1[3], 3)})`,
        ok: hw0[4] > 2.0 && hw1[4] === 0,
      });

      return {
        id: 112,
        rows,
        note:
          'La pureza γ por sí sola NO distingue si un estado gaussiano comprimido conserva ' +
          'entrelazamiento cuántico: los estados A y B tienen la misma pureza hasta la séptima ' +
          'cifra, pero A sigue entrelazado (criterio de Simon–Peres–Horodecki ν̃_− < 0,5) y B ' +
          'es completamente separable por des-compresión (Micheli, Oshima y Takahashi, PRD 2026).',
        plot: {
          xlabel: 't',
          ylabel: 'compresión r_eff / E_N',
          series: [
            { x: fr.t, y: fr.reff, label: 'r libre', color: '#8b95a7', dash: true },
            { x: op.t, y: op.reff, label: 'r_eff abierto (des-compresión)', color: '#6cb6ff' },
            { x: op.t, y: op.en, label: 'E_N abierto', color: '#f0883e' },
            { x: op.t, y: op.pur, label: 'pureza γ abierta', color: '#c3e88d' },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 113,
    title: 'Complejidad efectiva (EFT) e índice de ensamblaje de la sopa',
    desc:
      'Contrasta dos métricas cuantitativas de complejidad: (1) compresión EFT de ' +
      '<code>envelope.rs</code> (residuo, BIC y bits por parámetro de la NLS aprendida) en ' +
      'régimen diluido/suave frente a alto-k/denso y frente a la inestabilidad de Floquet; ' +
      '(2) proxy heurístico de ensamblaje y multiplicidad de copias (inspirado en Sharma et al., ' +
      'Nature 2023 y Rutter et al., PNAS 2026) que separa ruido, picos de 1 celda (alto IPR pero ' +
      'A = 0) y sopa de solitones multicelda.',
    async run(ctx) {
      const rows = [];
      const getEft = async (g, rho, kc) =>
        Array.from(await runInWorker('envelope_eft_complexity', [0.5, g, 0.0, rho, kc, 1]));

      ctx.progress(0.2, 'compresión EFT (suave vs denso)');
      await nextFrame();
      const sm = await getEft(0.1, 0.02, 0.20);
      const rg = await getEft(0.1, 0.25, 0.70);
      const fl = await getEft(-0.05, 0.50, 0.20);

      rows.push({
        label: 'EFT en régimen suave (ρ̄ = 0,02, k_c = 0,20)',
        pred: 'residuo < 1 %, compresión > 0,30',
        meas: `k_ef = ${sm[0]}, res = ${e3(sm[1])}, comp = ${fmt(sm[3], 3)}, BIC = ${e3(sm[2])}`,
        ok: sm[1] < 0.01 && sm[3] > 0.30,
      });
      rows.push({
        label: 'EFT en régimen denso/alto-k (ρ̄ = 0,25, k_c = 0,70)',
        pred: 'residuo > 3,5× mayor y compresión cae (< 0,7×)',
        meas:
          `k_ef = ${rg[0]}, res = ${e3(rg[1])} (×${fmt(rg[1] / sm[1], 1)}), ` +
          `comp = ${fmt(rg[3], 3)}`,
        ok: rg[1] > 3.5 * sm[1] && rg[3] < 0.7 * sm[3],
      });
      rows.push({
        label: 'régimen repulsivo (g = −0,05, ρ̄ = 0,50)',
        pred: 'tasa paramétrica de Floquet > 10⁻⁴ (ciega para la EFT continua)',
        meas: `tasa Floquet = ${e3(fl[6])}/paso`,
        ok: fl[6] > 1e-4,
      });

      ctx.progress(0.5, 'ruido y picos de 1 celda');
      await nextFrame();
      const un = ctx.universe('2d-64');
      un.seed_random_soup(0.15, 7);
      const cn = Array.from(un.analyze_soup_complexity());

      const us = ctx.universe('2d-64');
      us.seed_uniform_background(0.02, 0.0, 1);
      for (let k = 0; k < 12; k++) {
        us.inject_energy_blob(5 + (k % 4) * 14, 8 + Math.floor(k / 4) * 18, 0, 0.4, 25.0);
      }
      const cs = Array.from(us.analyze_soup_complexity());

      ctx.progress(0.75, 'sopa de solitones multicelda');
      await nextFrame();
      const up = ctx.universe('2d-64');
      for (let ix = 0; ix < 3; ix++) {
        for (let iy = 0; iy < 3; iy++) {
          up.inject_energy_blob(12 + ix * 20, 12 + iy * 20, 0, 4.0, 160.0);
        }
      }
      await ctx.run(120, 20);
      const cp = Array.from(up.analyze_soup_complexity());

      rows.push({
        label: 'sopa aleatoria inicial (t = 0)',
        pred: 'IPR bajo (< 3) y A_proxy < 0,5',
        meas: `IPR = ${fmt(cn[6], 2)}, A_proxy = ${fmt(cn[0], 3)}, multicelda = ${cn[2]}`,
        ok: cn[6] < 3 && cn[0] < 0.5,
      });
      rows.push({
        label: 'control: 12 picos artificiales de 1 celda',
        pred: 'IPR alto (> 20) pero A_proxy = 0 (el IPR se confunde; el proxy no)',
        meas: `IPR = ${fmt(cs[6], 1)}, picos 1-celda = ${cs[3]}, A_proxy = ${fmt(cs[0], 3)}`,
        ok: cs[6] > 20 && cs[3] >= 10 && cs[0] === 0,
      });
      rows.push({
        label: 'sopa condensada de solitones multicelda',
        pred: 'multicelda ≥ 6, copias repetidas ≥ 3 y A_proxy > 3',
        meas:
          `multicelda = ${cp[2]}, máx copias = ${cp[5]}, a_medio = ${fmt(cp[1], 2)}, ` +
          `A_proxy = ${fmt(cp[0], 2)} (IPR = ${fmt(cp[6], 1)})`,
        ok: cp[2] >= 6 && cp[5] >= 3 && cp[0] > 3,
      });

      return {
        id: 113,
        rows,
        note:
          'Nota honesta: A_proxy es un clasificador morfológico/compresión LZ76 + multiplicidad ' +
          'de copias sobre la malla (análogo conceptual del índice de ensamblaje molecular de ' +
          'Sharma et al., 2023 y Rutter et al., PNAS 2026), no química prebiótica ni selección ' +
          'evolutiva. Su utilidad concreta en el simulador es distinguir solitones reales repetidos ' +
          'de artefactos de 1 celda que disparan el IPR.',
        plot: {
          xlabel: 'régimen (0: ruido, 1: picos 1-celda, 2: solitones)',
          ylabel: 'A_proxy (azul) / IPR/10 (naranja)',
          series: [
            { x: [0, 1, 2], y: [cn[0], cs[0], cp[0]], label: 'A_proxy (ensamblaje)', color: '#6cb6ff', points: true },
            { x: [0, 1, 2], y: [cn[6] / 10, cs[6] / 10, cp[6] / 10], label: 'IPR / 10', color: '#f0883e', points: true },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 114,
    title: 'Polarización del vacío (Kramers–Kronig) y fotón oscuro U(1)_D',
    desc:
      'Conecta el debate dispersivo frente a red de g−2 del muón (Boccaletti et al., Nature 2026; ' +
      'Davier et al., EPJC 2024; Beltran et al., JHEP 2026; Darmé et al., PRD 2023): (1) espectro ' +
      'Π(ω) = χ′(ω) + iχ″(ω) del mar de Dirac 1D por debajo y por encima del umbral 2m; (2) suma ' +
      'de Kramers–Kronig y desplazamiento bajo un sesgo sistemático del +4 % en la ventana de ' +
      'umbral; (3) fotón oscuro U(1)_D con mezcla cinética ε y masa m_A′ en Maxwell 2D (ley de ' +
      'Gauss exacta, oscilaciones γ ↔ A′ y resonancia en ω = m_A′/√(1−ε²)).',
    async run(ctx) {
      const rows = [];
      const m = 0.25;
      const th = 0.4;
      const q = 0.3;
      const omegas = [0.16, 0.26, 0.38, 0.56, 0.72, 0.92, 1.15];
      const reArr = [];
      const imArr = [];

      for (let i = 0; i < omegas.length; i++) {
        ctx.progress(0.08 + 0.45 * i / omegas.length, `Π(ω = ${omegas[i]})`);
        await nextFrame();
        const s = Array.from(await runInWorker(
          'vacuum_polarization_spectrum',
          [m, th, q, omegas[i], 2e-3, 192, 260],
        ));
        reArr.push(s[0]);
        imArr.push(s[1]);
      }

      const below = Array.from(await runInWorker('vacuum_polarization_spectrum', [m, th, q, 0.22, 2e-3, 256, 320]));
      const above = Array.from(await runInWorker('vacuum_polarization_spectrum', [m, th, q, 0.72, 2e-3, 256, 320]));
      const kk05 = Array.from(await runInWorker('kramers_kronig_vp_check', [0.05, 0.3, 0.2]));
      const optR = above[3] / Math.max(1e-12, above[1]);

      rows.push({
        label: 'bajo el umbral (ω = 0,22 < 2m = 0,50)',
        pred: 'apantallamiento χ′ > 0 y absorción |χ″| < 5 % de χ′',
        meas: `χ′ = ${fmt(below[0], 4)}, χ″ = ${e3(below[1])}`,
        ok: below[0] > 0.02 && Math.abs(below[1]) < 0.05 * below[0],
      });
      rows.push({
        label: 'sobre el umbral (ω = 0,72 > 2m) y teorema óptico',
        pred: 'χ″ > 0,01 y (2Γ_par/E₀²)/χ″ ≈ 1',
        meas: `χ″ = ${fmt(above[1], 4)}, Γ_par = ${e3(above[2])}, cociente = ${fmt(optR, 3)}`,
        ok: above[1] > 0.01 && optR > 0.7 && optR < 1.35,
      });
      rows.push({
        label: 'regla de suma de Kramers–Kronig (m = 0,05)',
        pred: 'χ′_KK(0) = q²·c_ef/(6πm²) ± 3 %; umbral [2m, 4m] domina (> 75 %)',
        meas:
          `χ′_KK = ${fmt(kk05[0], 4)} vs cont = ${fmt(kk05[1], 4)} ` +
          `(${fmt(100 * (kk05[0] / kk05[1] - 1), 2)} %); umbral ${fmt(100 * kk05[2], 1)} % ` +
          `→ sesgo +4 % da +${fmt(100 * kk05[3], 2)} %`,
        ok: Math.abs(kk05[0] / kk05[1] - 1) < 0.03 && kk05[2] > 0.75,
      });

      ctx.progress(0.7, 'fotón oscuro U(1)_D');
      await nextFrame();
      const ue = ctx.universe('2d-32');
      ue.set_field_substeps(4);
      ue.set_em(2, 0.05, 0.25);
      ue.set_relaxation(0.0);
      ue.set_dark_photon(true, 0.25, 0.20);
      for (let x = 0; x < 32; x++) {
        const val = 0.2 * Math.sin(2 * Math.PI * x / 32);
        for (let y = 0; y < 32; y++) ue.set_link_a(x, y, 0, 1, val);
      }
      const e0 = Array.from(ue.dark_photon_energy());
      let maxD = 0;
      await ctx.run(80, 16, () => {
        const en = ue.dark_photon_energy();
        if (en[2] > maxD) maxD = en[2];
      });
      const e1 = Array.from(ue.dark_photon_energy());
      const gr = ue.gauss_residual();

      const probe = (w) => withAux(auxUniverse(16, 16, 1, 0.5, 0.0), (ur) => {
        ur.set_field_substeps(4);
        ur.set_em(2, 0.05, 0.25);
        ur.set_relaxation(0.0);
        ur.set_dark_photon(true, 0.20, 0.25);
        for (let i = 0; i < 16; i++) {
          for (let j = 0; j < 16; j++) ur.add_static_current(i, j, 0, 1, 1e-3);
        }
        ur.set_current_oscillation(w);
        ur.step_n(120);
        return ur.dark_photon_energy()[2];
      });

      ctx.progress(0.9, 'resonancia A′');
      await nextFrame();
      const wap = 0.25 / Math.sqrt(1 - 0.04);
      const eOn = probe(wap);
      const eOff = probe(0.65);
      const relDE = Math.abs(e1[0] - e0[0]) / e0[0];
      rows.push({
        label: 'fotón oscuro (ε = 0,25, m_A′ = 0,20): Gauss y energía',
        pred: 'Gauss < 10⁻¹², |ΔE/E| < 0,5 %, transferencia γ → A′ > 1 %',
        meas:
          `Gauss = ${e3(gr)}, ΔE/E = ${e3(relDE)}, ` +
          `E_osc máx = ${fmt(100 * maxD / e0[0], 2)} %`,
        ok: gr < 1e-12 && relDE < 5e-3 && maxD > 0.01 * e0[0],
      });
      rows.push({
        label: 'resonancia de antena visible en ω_A′ = m_A′/√(1−ε²)',
        pred: 'E_osc(en resonancia) > 5× fuera de resonancia',
        meas: `on = ${e3(eOn)} vs off = ${e3(eOff)} (×${fmt(eOn / Math.max(1e-30, eOff), 1)})`,
        ok: eOn > 5 * eOff,
      });

      return {
        id: 114,
        rows,
        note:
          'La relación de Kramers–Kronig ilustra el corazón del problema de g−2: más del 96 % ' +
          'de la polarización del vacío estática procede de la región de umbral [2m, 4m], de ' +
          'modo que un desacuerdo experimental del 4 % cerca del umbral (como KLOE frente a ' +
          'CMD-3 en e⁺e⁻ → π⁺π⁻) desplaza la integral dispersiva casi en la misma proporción. ' +
          'El campo U(1)_D añadido a Maxwell modela la cinemática exacta de mezcla cinética ' +
          '(Darmé et al., PRD 2023), conservando intacta la ley de Gauss visible.',
        plot: {
          xlabel: 'ω (umbral 2m = 0,50)',
          ylabel: 'Π(ω)',
          series: [
            { x: omegas, y: reArr, label: 'Re Π(ω) = χ′ (apantallamiento)', color: '#6cb6ff' },
            { x: omegas, y: imArr, label: 'Im Π(ω) = χ″ (pares reales)', color: '#f0883e' },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 115,
    title: 'Mecanismo GIM y corriente neutra con cambio de sabor (Z′ en b → s)',
    desc:
      'Modelo estándar clásico de 3 generaciones con Yukawas complejos (CKM y fase de CP no ' +
      'triviales; motivado por las anomalías b → s μ⁺μ⁻ de LHCb y CMS 2026): comprueba que la ' +
      'corriente neutra Z⁰ es estrictamente diagonal en sabor (GIM, < 10⁻¹³), evoluciona b_L ' +
      'en 3D bajo Z⁰ (fuga a s_L = 0) frente a un bosón BSM Z′ (conversión sin²(θ_bs·t) ' +
      'exacta), y verifica la razón de tasas Γ(Z′ → bs̄ + sb̄)/Γ(Z′ → μ⁺μ⁻) = 6·g_bs²/g_μ² en ' +
      'el laboratorio de pares.',
    async run(ctx) {
      const rows = [];
      const tbs = 0.04;
      const ts = [0];
      const ps = [0];
      const pb = [1];

      await withAuxAsync(auxScenario(8, 8, 8, 6, 0), async (u) => {
        u.set_scenario_sm(3, true, false, 0.6, 0.4, 0.8);
        const ym = Array.from(u.random_yukawa_matrices(7, false));
        u.set_yukawa_matrices_sm(ym.slice(0, 18), ym.slice(18, 36), ym.slice(36, 54));

        ctx.progress(0.2, 'verificación GIM en 90×90');
        await nextFrame();
        const gim = Array.from(u.sm_gim_check());
        rows.push({
          label: 'corriente neutra Z⁰ en base de masas (GIM)',
          pred: 'máx |⟨d_i|J_Z|d_j⟩| y |⟨u_i|J_Z|u_j⟩| < 10⁻¹³',
          meas: `d: ${e3(gim[0])}, u: ${e3(gim[1])}, dispersión g_Z = ${e3(gim[6])}`,
          ok: gim[0] < 1e-13 && gim[1] < 1e-13 && gim[6] < 1e-13,
        });
        rows.push({
          label: 'corriente cargada W¹ (CKM no trivial)',
          pred: 'máx |V_ij| (i ≠ j) > 0,10 y unitariedad < 10⁻¹²',
          meas:
            `máx off-diag = ${fmt(gim[2], 4)} ` +
            `(|V_ts| = ${fmt(gim[3], 3)}, |V_cb| = ${fmt(gim[4], 3)}), err = ${e3(gim[5])}`,
          ok: gim[2] > 0.10 && gim[5] < 1e-12,
        });

        ctx.progress(0.45, 'evolución 3D de b_L bajo Z⁰ del SM');
        await nextFrame();
        u.set_sm_bosons_dynamic(false);
        const ymt = ym.map((x) => x * 1e-6);
        u.set_yukawa_matrices_sm(ymt.slice(0, 18), ymt.slice(18, 36), ymt.slice(36, 54));
        u.clear();
        u.set_sm_link_field(2, 3, 0.25, -0.15);
        u.set_sm_zprime_field(2, 0, 0);
        u.inject_sm_mass_state(4, 2, 4, 4, 4, 100, 0, 0, 0, 0);
        for (let t = 0; t < 20; t++) u.step();
        const nsm = Array.from(u.sm_down_mass_norms());
        rows.push({
          label: 'evolución 3D de b_L bajo Z⁰ del SM (20 pasos)',
          pred: 'fuga a s_L < 10⁻²⁰ (sin FCNC a nivel árbol)',
          meas: `|s_L|² = ${e3(nsm[1])}, |b_L|² = ${fmt(nsm[2], 6)}`,
          ok: nsm[1] < 1e-20 && Math.abs(nsm[2] - 1) < 1e-6,
        });

        ctx.progress(0.7, 'evolución 3D de b_L bajo BSM Z′');
        await nextFrame();
        u.clear();
        u.set_sm_link_field(2, 3, 0, 0);
        u.set_sm_zprime_field(2, tbs, 0.02);
        u.inject_sm_mass_state(4, 2, 4, 4, 4, 100, 0, 0, 0, 0);
        for (let t = 1; t <= 20; t++) {
          u.step();
          const nn = u.sm_down_mass_norms();
          ts.push(t);
          ps.push(nn[1]);
          pb.push(nn[2]);
          if (t % 5 === 0) await nextFrame();
        }
        const predS = Math.sin(tbs * 20) ** 2;
        rows.push({
          label: 'evolución 3D de b_L bajo Z′ (θ_bs = 0,04, t = 20)',
          pred: `|s_L|² = sin²(0,8) = ${fmt(predS, 5)} ± 10⁻⁵`,
          meas:
            `|s_L|² = ${fmt(ps[ps.length - 1], 5)}, ` +
            `|b_L|² = ${fmt(pb[pb.length - 1], 5)}`,
          ok: Math.abs(ps[ps.length - 1] - predS) < 1e-5,
        });
      });

      ctx.progress(0.9, 'tasas Z′ en laboratorio de pares');
      await nextFrame();
      const zr = Array.from(await runInWorker('pair_rate_zprime', [0, 0.2, 1.5e-4, 2.5e-4, 600]));
      rows.push({
        label: 'razón Γ(Z′ → b_Ls̄_L + s_Lb̄_L) / Γ(Z′ → μ_L⁺μ_L⁻)',
        pred: `6·g_bs²/g_μ² = ${fmt(zr[3], 4)} ± 2 % (N_c = 3 × 2 canales)`,
        meas: `${fmt(zr[2], 4)} (Γ_bs = ${e3(zr[0])}, Γ_μ = ${e3(zr[1])})`,
        ok: Math.abs(zr[2] / zr[3] - 1) < 0.02,
      });

      return {
        id: 115,
        rows,
        note:
          'En el modelo estándar (a nivel árbol), la universalidad de T³ y Q entre generaciones ' +
          'garantiza W_d†·g_Z·W_d = g_Z·I₃: no existen corrientes neutras con cambio de sabor ' +
          '(mecanismo GIM). Por eso las anomalías en b → s μ⁺μ⁻ (LHCb y CMS 2026) solo admiten ' +
          'dos salidas: o efectos hadrónicos no perturbativos a un lazo del SM (lazos de encanto, ' +
          'que un autómata clásico a nivel árbol no puede calcular) o nueva física a nivel árbol ' +
          'como un Z′ con acoplamiento g_bs ≠ 0.',
        plot: {
          xlabel: 'paso t',
          ylabel: 'probabilidad en base de masas',
          series: [
            { x: ts, y: ps, label: 'b_L → s_L (con Z′)', color: '#f0883e' },
            { x: ts, y: ts.map((t) => Math.sin(tbs * t) ** 2), label: 'sin²(θ_bs·t)', color: '#8b95a7', dash: true },
            { x: ts, y: pb, label: 'b_L restante', color: '#6cb6ff' },
          ],
        },
      };
    },
  });

  // ---------------------------------------------------------------- experimentos de la fase 15: QFT muchos cuerpos (MPS), espacio-tiempo covariante y frontera
  addExperiment({
    id: 116,
    title: 'Schwinger cuántico en MPS: confinamiento y rotura de cuerda',
    desc:
      'Teoría cuántica de campos de muchos cuerpos en 1+1D con Matrix Product States (TEBD + MPO ' +
      'exacto de flujo eléctrico D = 5, ley de Gauss exacta): (1) potencial estático quark-antiquark ' +
      'V(d) = E₀(d) − E₀(0) para d = 2, 4, 6 en L = 12 (confinamiento lineal cuántico); (2) rotura ' +
      'cuántica de la cuerda en tiempo real (d = 6, m = 0,15, J = 0,9) con apantallamiento del ' +
      'campo eléctrico central E_centro(t), crecimiento de la entropía de entrelazamiento S_vN(t) ' +
      'y conservación de energía.',
    async run(ctx) {
      const rows = [];
      ctx.progress(0.25, 'confinamiento estático en MPS');
      await nextFrame();
      const conf = Array.from(await runInWorker('mps_schwinger_confinement', [12, 0.5, 0.6, 0.5, 16]));
      rows.push({
        label: 'potencial estático V(d) = E₀(d) − E₀(0) (d = 2, 4, 6)',
        pred: 'crecimiento lineal confinante V(6) > V(4) > V(2) > 0 (tensión σ ≈ 0,46)',
        meas:
          `V(2) = ${fmt(conf[1], 4)}, V(4) = ${fmt(conf[2], 4)}, ` +
          `V(6) = ${fmt(conf[3], 4)} (E₀ = ${fmt(conf[0], 3)})`,
        ok: conf[1] > 0.3 && conf[2] > conf[1] + 0.3 && conf[3] > conf[2] + 0.2,
      });
      rows.push({
        label: 'flujo eléctrico y entrelazamiento en d = 4',
        pred: 'E_centro > 0,5 y S_vN(d = 4) > S_vN(vacío)',
        meas:
          `E_centro = ${fmt(conf[6], 4)}, ` +
          `S_vN(0) = ${fmt(conf[4], 4)} → S_vN(4) = ${fmt(conf[5], 4)}`,
        ok: conf[6] > 0.5 && conf[5] > conf[4],
      });

      ctx.progress(0.65, 'rotura cuántica de la cuerda en tiempo real');
      await nextFrame();
      const raw = Array.from(await runInWorker(
        'mps_schwinger_string_breaking',
        [12, 0.8, 0.15, 0.9, 6, 16, 0.08, 45],
      ));
      const npts = Math.round(raw[7]);
      const ts = [];
      const ec = [];
      const svn = [];
      for (let i = 0; i < npts; i++) {
        ts.push(raw[8 + 4 * i]);
        ec.push(raw[9 + 4 * i]);
        svn.push(raw[10 + 4 * i]);
      }
      const deRel = Math.abs(raw[6] - raw[5]) / Math.max(1, Math.abs(raw[5]));
      rows.push({
        label: 'apantallamiento del campo eléctrico central E_centro(t)',
        pred: 'cae desde +1,000 hasta < 0,35 al crearse pares e⁺e⁻ del vacío cuántico',
        meas: `${fmt(raw[0], 3)} → mín ${fmt(raw[1], 3)} → fin ${fmt(raw[2], 3)}`,
        ok: Math.abs(raw[0] - 1) < 1e-5 && raw[1] < 0.35,
      });
      rows.push({
        label: 'entropía de entrelazamiento de von Neumann S_vN(t)',
        pred: 'crece desde 0 hasta > 0,35 en el corte central (entrelazamiento genuino de muchos cuerpos)',
        meas: `0,000 → máx ${fmt(raw[3], 4)} (fin ${fmt(raw[4], 4)})`,
        ok: raw[3] > 0.35,
      });
      rows.push({
        label: 'conservación de energía en TEBD + MPO (45 pasos)',
        pred: '|ΔE/E| < 5 %',
        meas: `E₀ = ${fmt(raw[5], 4)} → E_fin = ${fmt(raw[6], 4)} (${fmt(100 * deRel, 2)} %)`,
        ok: deRel < 0.05,
      });

      return {
        id: 116,
        rows,
        note:
          'A diferencia del laboratorio de pares clásico/semiclásico de la Fase 9 (fermiones ' +
          'libres sobre un campo eléctrico clásico), aquí el estado vive en el espacio de Hilbert ' +
          'cuántico de muchos cuerpos ℂ^{2^L} comprimido en un MPS (χ = 16) con campo eléctrico ' +
          'cuantizado y ley de Gauss exacta por MPO (Pichler et al., PRX 2016; Bañuls et al., 2020). ' +
          'Reproduce confinamiento lineal y creación de entrelazamiento real; su límite es la ' +
          'dimensionalidad (en 3+1D el crecimiento del entrelazamiento supera cualquier MPS clásico).',
        plot: {
          xlabel: 't',
          ylabel: 'E_centro (azul) / S_vN (naranja)',
          series: [
            { x: ts, y: ec, label: 'campo eléctrico E_centro(t)', color: '#6cb6ff' },
            { x: ts, y: svn, label: 'entrelazamiento S_vN(t)', color: '#f0883e' },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 117,
    title: 'Violación de Lorentz a un lazo (Collins et al., 2004) y MPS XXZ',
    desc:
      'Ataca el problema pendiente más serio de la Fase 13 (§8.11): (1) autoenergía exacta a un ' +
      'lazo en teoría Yukawa 1+1D comparando regulador continuo (control nulo covariante: δc² → 0) ' +
      'frente a red discreta de Wilson–Dirac (los modos UV generan δc² = O(g_Y²) ≠ 0 de dimensión ' +
      '4, sin supresión por E/E_P y dependiente de la especie); (2) renormalización de la ' +
      'velocidad del cono de luz por interacciones en una cadena cuántica XXZ en MPS (Δ = 0 libre ' +
      'frente a Δ = 0,22 repulsivo).',
    async run(ctx) {
      const rows = [];
      ctx.progress(0.2, 'un lazo Yukawa (continuo vs red)');
      await nextFrame();
      const lv = Array.from(await runInWorker('collins_one_loop_lv', [0.25, 1.2, 0.5, 1.0]));
      const lv2 = Array.from(await runInWorker('collins_one_loop_lv', [0.25, 1.2, 1.0, 1.0]));
      const ratioG = lv2[2] / lv[2];

      rows.push({
        label: 'control nulo continuo (Λ = 20 → Λ = 120)',
        pred: '|δc²_cont| decrece con Λ y queda < 5·10⁻⁴ en Λ = 120',
        meas: `Λ = 20: ${e3(lv[1])} → Λ = 120: ${e3(lv[0])}`,
        ok: Math.abs(lv[0]) < 5e-4 && Math.abs(lv[0]) < Math.abs(lv[1]),
      });
      rows.push({
        label: 'regulador de red discreta (r = 1 y r = 0, g_Y = 0,5)',
        pred: '|δc²_red| > 5·10⁻³ (> 20× el control continuo; dimensión 4 sin supresión E/E_P)',
        meas: `r = 1: ${e3(lv[2])}, r = 0: ${e3(lv[3])} (Δc entre especies = ${e3(lv[4])})`,
        ok: Math.abs(lv[2]) > 5e-3 && Math.abs(lv[2]) > 20 * Math.abs(lv[0]),
      });
      rows.push({
        label: 'escalado cuadrático en el acoplamiento (g_Y = 1,0 / 0,5)',
        pred: 'δc²(1,0) / δc²(0,5) = 4,000 exacto (efecto de 1 lazo O(g_Y²))',
        meas: `${fmt(ratioG, 5)}`,
        ok: Math.abs(ratioG - 4.0) < 1e-4,
      });

      ctx.progress(0.55, 'cono de luz interactuante en MPS XXZ');
      await nextFrame();
      const v0 = Array.from(await runInWorker('mps_interacting_velocity', [16, 0.5, 0.0, 16, 0.08, 30]));
      ctx.progress(0.85, 'MPS XXZ Δ = 0,22');
      await nextFrame();
      const v1 = Array.from(await runInWorker('mps_interacting_velocity', [16, 0.5, 0.22, 16, 0.08, 30]));
      rows.push({
        label: 'cadena MPS XXZ: velocidad balística √2·r_rms (Δ = 0 vs 0,22)',
        pred: 'interacción repulsiva acelera el frente (> +15 %; Bethe: 1,000 → 1,507)',
        meas:
          `Δ = 0: ${fmt(v0[0], 3)} (Bethe ${fmt(v0[1], 3)}) → Δ = 0,22: ${fmt(v1[0], 3)} ` +
          `(Bethe ${fmt(v1[1], 3)}, +${fmt(100 * (v1[0] / v0[0] - 1), 1)} %)`,
        ok: v1[0] > 1.15 * v0[0] && Math.abs(v0[1] - 1) < 1e-3 && v1[1] > 1.45,
      });

      const gs = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
      const latC = [];
      const contC = [];
      for (const g of gs) {
        const r = await runInWorker('collins_one_loop_lv', [0.25, 1.2, g, 1.0]);
        latC.push(Math.abs(r[2]));
        contC.push(Math.abs(r[0]));
      }
      return {
        id: 117,
        rows,
        note:
          'Conclusión crítica de Collins et al. (PRL 93, 191301, 2004): aunque una regla ' +
          'palindrómica cancele la violación de Lorentz lineal a nivel árbol (Fase 13), los modos ' +
          'UV de la zona de Brillouin en bucles interactuantes generan un desplazamiento δc² ∝ g² ' +
          'de dimensión 4 sin supresión por E/E_P. Sin una simetría que proteja c, cada especie ' +
          'con acoplamientos distintos adquiere una velocidad límite distinta, exigiendo ajuste ' +
          'fino (fine-tuning) frente a cotas experimentales de |Δc/c| < 10⁻²⁰.',
        plot: {
          xlabel: 'acoplamiento de Yukawa g_Y',
          ylabel: '|δc²| a un lazo',
          series: [
            { x: gs, y: latC, label: 'red discreta (δc² ∝ g_Y²)', color: '#f0883e' },
            { x: gs, y: contC, label: 'continuo covariante (≈ 0)', color: '#6cb6ff', dash: true },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 118,
    title: 'Espacio-tiempo covariante: conjuntos causales y grafo dinámico',
    desc:
      'Explora dos alternativas a la red cúbica fija: (1) conjunto causal 1+1D (espolvoreado ' +
      'de Poisson en un diamante de Minkowski, Bombelli–Henson–Sorkin 2009): invariancia exacta ' +
      'del grafo bajo un boost de Lorentz η = 0,8 (donde una red cúbica se distorsiona 4,95×), ' +
      'dimensión fractal de Myrheim–Meyer d_MM ≈ 2, grado de enlaces no locales (~ ln N) y ' +
      'd\'Alembertiano discreto covariante de Benincasa–Dowker B^(2)_ε sobre φ = ½(t² − x²) ' +
      '(valor exacto = 2); (2) caminata cuántica unitaria sobre un grafo dinámico donde la ' +
      'materia curva localmente c(x) = cos θ(x) (retraso de Shapiro escalar).',
    async run(ctx) {
      const rows = [];
      ctx.progress(0.3, 'conjunto causal 1+1D + boost η = 0,8');
      await nextFrame();
      const cs = Array.from(await runInWorker('causal_set_lorentz_test', [200, 0.8, 20, 7]));
      rows.push({
        label: 'invariancia del grafo causal bajo boost η = 0,8',
        pred: '0 enlaces distintos (frente a distorsión e^{2η} = 4,95× en red cúbica)',
        meas: `Δenlaces = ${cs[1]}, distorsión cúbica = ${fmt(cs[5], 2)}×`,
        ok: cs[1] === 0 && cs[5] > 4.5,
      });
      rows.push({
        label: 'dimensión fractal de Myrheim–Meyer d_MM',
        pred: 'd = 2,00 ± 0,10 (emerge solo del orden parcial, sin coordenadas)',
        meas: `d_MM = ${fmt(cs[0], 4)} (grado medio de enlaces = ${fmt(cs[2], 2)})`,
        ok: Math.abs(cs[0] - 2.0) < 0.10 && cs[2] > 3.5,
      });
      rows.push({
        label: 'd\'Alembertiano discreto B^(2)_ε sobre φ = ½(t² − x²)',
        pred: 'idéntico en reposo y tras boost (exacto = 2,0 en el límite continuo)',
        meas:
          `reposo = ${fmt(cs[3], 4)}, boost = ${fmt(cs[4], 4)} ` +
          `(diff = ${e3(Math.abs(cs[3] - cs[4]))})`,
        ok: Math.abs(cs[3] - cs[4]) < 1e-10 && Math.abs(cs[3] - 2.0) < 0.65,
      });

      ctx.progress(0.75, 'caminata sobre grafo dinámico');
      await nextFrame();
      const dg = Array.from(await runInWorker('dynamic_graph_walk_test', [96, 0.25, 0.85, 0.35, 1.0, 55]));
      const L = Math.round(dg[6]);
      const xs = [];
      const cprof = [];
      for (let i = 0; i < L; i++) {
        xs.push(i);
        cprof.push(dg[7 + i]);
      }
      rows.push({
        label: 'grafo dinámico: unitariedad exacta de la caminata',
        pred: '|Δnorma| < 10⁻¹² pese a que la geometría θ(x, t) evoluciona',
        meas: `${e3(dg[5])}`,
        ok: dg[5] < 1e-12,
      });
      rows.push({
        label: 'retroacción materia-geometría y retraso de Shapiro',
        pred: 'la masa central frena c(x) local y retrasa el paquete (> 2 celdas)',
        meas:
          `c_plano = ${fmt(dg[3], 3)} → c_centro = ${fmt(dg[4], 3)}; ` +
          `x: ${fmt(dg[0], 2)} → ${fmt(dg[1], 2)} (retraso = ${fmt(dg[2], 2)} celdas)`,
        ok: dg[4] < dg[3] - 0.15 && dg[2] > 2.0,
      });

      return {
        id: 118,
        rows,
        note:
          'Un conjunto causal resuelve la rotura de Lorentz de una red fija (0 diferencias bajo ' +
          'boosts arbitrarios), pero a un precio físico medible: cada evento tiene enlaces ' +
          'causales con vecinos arbitrariamente lejanos a lo largo del cono de luz (grado ~ ln N, ' +
          'no localidad intrínseca). El grafo dinámico muestra cómo una caminata puede conservar ' +
          'unitariedad exacta mientras la materia deforma la velocidad local de la luz c(x) ' +
          '—modelo de juguete escalar, no gravedad tensorial de espín 2 de Einstein.',
        plot: {
          xlabel: 'sitio x del grafo dinámico',
          ylabel: 'velocidad local de la luz c(x) = cos θ(x)',
          series: [
            { x: xs, y: cprof, label: 'c(x) deformada por masa central', color: '#6cb6ff' },
            { x: xs, y: xs.map(() => dg[3]), label: 'c₀ plana (sin retroacción)', color: '#8b95a7', dash: true },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 119,
    title: 'Obstrucción de dobladores en caminatas 3D de tipo luz (§8.6)',
    desc:
      'Escanea toda la zona de Brillouin 3D [−π, π)³ con refinamiento local en 4 niveles para ' +
      'caminatas locales de tipo luz (2 componentes con pasos divididos de Gupta–Short en los 3 ' +
      'ejes): compara Weyl estándar (θ = 0), Gupta–Short simétrico (θ = 0,4) y un barrido ' +
      'sistemático de 124 combinaciones (θ_x, θ_y, θ_z) frente al hueco limpio del motor ' +
      'Wilson–Dirac (Fase 10, ≈ 1,31).',
    async run(ctx) {
      const rows = [];
      ctx.progress(0.15, 'Weyl 3D estándar');
      await nextFrame();
      const w0 = Array.from(await runInWorker('scan_3d_lightlike_walk', [0.0, 0.0, 0.0, false, 24]));
      ctx.progress(0.35, 'Gupta–Short 3D simétrico');
      await nextFrame();
      const gs = Array.from(await runInWorker('scan_3d_lightlike_walk', [0.4, 0.4, 0.4, false, 24]));
      ctx.progress(0.65, 'barrido sistemático en (θ_x, θ_y, θ_z)');
      await nextFrame();
      const sr = Array.from(await runInWorker('search_3d_lightlike_doublers', [16]));

      rows.push({
        label: 'Weyl 3D estándar (θ = 0)',
        pred: 'dobladores exactos fuera del cono |k| < 0,35 (ε_mín ≈ 0, c = 1,00)',
        meas:
          `ε_mín = ${fmt(w0[0], 4)} en (${fmt(w0[1], 2)}, ${fmt(w0[2], 2)}, ` +
          `${fmt(w0[3], 2)}), c = ${fmt(w0[4], 3)}`,
        ok: w0[0] < 1e-3 && Math.abs(w0[4] - 1) < 0.02,
      });
      rows.push({
        label: 'Gupta–Short 3D simétrico (θ = 0,4)',
        pred: 'el refinamiento local revela un cero/modo espurio casi exacto (ε_mín < 0,02)',
        meas:
          `ε_mín = ${fmt(gs[0], 4)} en (${fmt(gs[1], 2)}, ${fmt(gs[2], 2)}, ` +
          `${fmt(gs[3], 2)}), c = ${fmt(gs[4], 3)}`,
        ok: gs[0] < 0.02,
      });
      rows.push({
        label: 'barrido de 124 ángulos (θ_x, θ_y, θ_z) con c > 0,25',
        pred: 'ninguna combinación abre un hueco comparable a Wilson–Dirac (≈ 1,31)',
        meas:
          `mejor ε_mín = ${fmt(sr[0], 4)} en θ = (${fmt(sr[1], 2)}, ${fmt(sr[2], 2)}, ` +
          `${fmt(sr[3], 2)}), c = ${fmt(sr[4], 3)}`,
        ok: sr[0] < 0.25 && sr[4] > 0.25,
      });

      const ths = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2];
      const gaps = [];
      const cs = [];
      for (let i = 0; i < ths.length; i++) {
        ctx.progress(0.75 + 0.22 * i / ths.length, `perfil θ = ${ths[i]}`);
        await nextFrame();
        const r = Array.from(await runInWorker(
          'scan_3d_lightlike_walk',
          [ths[i], ths[i], ths[i], false, 18],
        ));
        gaps.push(r[0]);
        cs.push(r[4]);
      }

      return {
        id: 119,
        rows,
        note:
          'En 1D, la caminata perezosa de Gupta y Short elimina los dobladores manteniendo ' +
          'velocidad límite estricta. Al llevar esa misma receta a 3D con 2 componentes (SU(2)), ' +
          'el teorema de Nielsen–Ninomiya de Floquet (W₃ = 0 para todo producto de pasos por eje) ' +
          'impone nodos/modos espurios casi nulos en toda la familia de parámetros: ninguna ' +
          'caminata local 3D de tipo luz de 2 componentes abre el hueco de Wilson–Dirac (~1,31 ' +
          'en la Fase 10).',
        plot: {
          xlabel: 'ángulo simétrico θ = θ_x = θ_y = θ_z',
          ylabel: 'hueco mínimo ε_mín / velocidad c',
          series: [
            { x: ths, y: gaps, label: 'hueco mínimo ε_mín fuera de |k| < 0,35', color: '#f0883e' },
            { x: ths, y: cs, label: 'velocidad del cono físico c', color: '#6cb6ff' },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 120,
    title: 'Aprendizaje del mapa discreto de Floquet frente a la EDP (§8.10)',
    desc:
      'Cierra la limitación señalada en la Fase 12 (§8.10): en lugar de ajustar una EDP ' +
      'continua de 1 componente (que da tasa 0 con g < 0), aprende directamente de ' +
      'trayectorias el mapa discreto multicomponente de un paso (matriz 4×4 en 3 sitios ' +
      'vecinos + fase no lineal θ(E)) y aplica Floquet–Bogoliubov al modelo aprendido.',
    async run(ctx) {
      const rows = [];
      ctx.progress(0.25, 'aprendizaje del mapa 4-componentes');
      await nextFrame();
      const fm = Array.from(await runInWorker('discover_discrete_floquet_map', [0.5, -0.05, 0.5, 1]));
      const ratio = fm[0] / Math.max(1e-30, fm[1]);

      rows.push({
        label: 'recuperación lineal de la matriz de moneda 4×4',
        pred: 'error máximo < 10⁻⁴',
        meas: `${e3(fm[4])}`,
        ok: fm[4] < 1e-4,
      });
      rows.push({
        label: 'recuperación no lineal de θ′(ρ̄ = 0,5)',
        pred: 'error relativo < 2 %',
        meas: `${fmt(100 * fm[5], 3)} %`,
        ok: fm[5] < 0.02,
      });
      rows.push({
        label: 'predicción de la inestabilidad de Floquet (g = −0,05)',
        pred: 'el mapa aprendido acierta tasa (±5 %) y q_* (±0,05); la EDP continua da 0',
        meas:
          `aprendido ${e3(fm[0])} vs exacto ${e3(fm[1])} (razón ${fmt(ratio, 4)}); ` +
          `q = ${fmt(fm[2], 3)}/${fmt(fm[3], 3)}; EDP = ${fm[6]}`,
        ok: Math.abs(ratio - 1) < 0.05 && Math.abs(fm[2] - fm[3]) < 0.05,
      });

      const gs = [-0.02, -0.04, -0.06, -0.08, -0.10];
      const rLearn = [];
      const rExact = [];
      for (let i = 0; i < gs.length; i++) {
        ctx.progress(0.45 + 0.5 * i / gs.length, `g = ${gs[i]}`);
        await nextFrame();
        const r = Array.from(await runInWorker('discover_discrete_floquet_map', [0.5, gs[i], 0.5, 1 + i]));
        rLearn.push(r[0]);
        rExact.push(r[1]);
      }

      return {
        id: 120,
        rows,
        note:
          'La Fase 12 demostró que ninguna EDP continua de la envolvente puede predecir la ' +
          'resonancia paramétrica de Floquet con g < 0 porque mezcla bandas distintas módulo 2π ' +
          'en tiempo discreto. Al cambiar la hipótesis de aprendizaje de "EDP continua" a "mapa ' +
          'discreto multicomponente de un paso", la regresión recupera la microdinámica a 10⁻⁸ y ' +
          'predice las tasas de Floquet al 99 %.',
        plot: {
          xlabel: '|g| (régimen repulsivo g < 0)',
          ylabel: 'tasa máxima de Floquet (por paso)',
          series: [
            { x: gs.map((x) => -x), y: rExact, label: 'caminata exacta', color: '#8b95a7', dash: true },
            { x: gs.map((x) => -x), y: rLearn, label: 'mapa discreto aprendido', color: '#6cb6ff', points: true },
            { x: gs.map((x) => -x), y: gs.map(() => 0), label: 'EDP continua aprendida (Fase 12)', color: '#f0883e', dash: true },
          ],
        },
      };
    },
  });

  addExperiment({
    id: 121,
    title: 'Fermiones CPT-impares y umbral de Cohen–Glashow (§8.11)',
    desc:
      'Extiende el contraste fenomenológico de la Fase 13 de fotones a neutrinos de ultra-alta ' +
      'energía: una caminata de Weyl de orden fijo genera violación de Lorentz CPT-impar de ' +
      'dimensión 5 (A₁_rms = 2/√105), haciendo superlumínica la rama de partícula o antipartícula ' +
      'y abriendo la emisión Cherenkov en el vacío ν → ν e⁺ e⁻ (Cohen y Glashow, PRL 107, 181803, ' +
      '2011). Contrasta con IceCube (6 PeV), KM3NeT (KM3-230213A, 220 PeV) y la inmunidad de las ' +
      'reglas palindrómicas.',
    async run(ctx) {
      const rows = [];
      ctx.progress(0.5, 'calculando umbrales y cotas');
      await nextFrame();
      const flv = Array.from(await runInWorker('fermion_cpt_lorentz_bounds', []));

      rows.push({
        label: 'coeficiente CPT-impar de Weyl de orden fijo',
        pred: 'A₁_rms = 2/√105 = 0,19518 (el doble que el fotón de Mlodinow–Brun)',
        meas: `${fmt(flv[0], 5)}`,
        ok: Math.abs(flv[0] - 2 / Math.sqrt(105)) < 1e-10,
      });
      rows.push({
        label: 'umbral de emisión de pares ν → ν e⁺e⁻ a escala de Planck (Δx = ℓ_P)',
        pred: 'E_th = (4 m_e² E_P / A₁)^{1/3} ≈ 40,3 TeV (muy por debajo de PeV)',
        meas: `${e3(flv[1])} GeV (${fmt(flv[1] / 1e3, 2)} TeV)`,
        ok: flv[1] > 3e4 && flv[1] < 5e4,
      });
      rows.push({
        label: 'cota por neutrinos de IceCube (6 PeV)',
        pred: 'excluye Δx = ℓ_P por > 6 órdenes de magnitud',
        meas: `Δx/ℓ_P < ${e3(flv[2])}`,
        ok: flv[2] < 1e-6,
      });
      rows.push({
        label: 'cota por neutrino KM3-230213A de KM3NeT (220 PeV)',
        pred: 'excluye Δx = ℓ_P por > 11 órdenes de magnitud',
        meas: `Δx/ℓ_P < ${e3(flv[3])}`,
        ok: flv[3] < 1e-11,
      });
      rows.push({
        label: 'control: caminata de Weyl palindrómica (x,y,z · z,y,x)',
        pred: 'asimetría CPT |ω(k) − ω(−k)| = 0 (inmune a orden 5 a nivel árbol)',
        meas: `${e3(flv[4])}`,
        ok: flv[4] < 1e-14,
      });

      const es = [1e4, 5e4, 2e5, 1e6, 6e6, 5e7, 2.2e8];
      const logE = es.map((e) => Math.log10(e));
      const me = 0.51099895e-3;
      const ep = 1.22089e19;
      const logBound = es.map((e) => Math.log10(4 * me * me * ep / (flv[0] * e * e * e)));

      return {
        id: 121,
        rows,
        note:
          'Incluso si alguien intentara construir una regla de orden fijo solo para fermiones ' +
          '(evitando la birrefringencia fotónica de la Fase 13), los neutrinos astrofísicos de ' +
          'IceCube (6 PeV) y KM3NeT (220 PeV) la descartan en > 11 órdenes de magnitud por debajo ' +
          'de la escala de Planck mediante el canal de Cohen–Glashow ν → ν e⁺ e⁻. Las reglas ' +
          'palindrómicas anulan A₁ exactamente a nivel árbol, dejando como prueba decisiva las ' +
          'correcciones radiativas a un lazo del experimento 117.',
        plot: {
          xlabel: 'log₁₀(E_ν / GeV)  [6,78 = IceCube 6 PeV; 8,34 = KM3NeT 220 PeV]',
          ylabel: 'log₁₀(cota máxima Δx / ℓ_P)',
          series: [
            { x: logE, y: logBound, label: 'Weyl orden fijo (Cohen–Glashow)', color: '#f0883e' },
            { x: logE, y: logE.map(() => 0), label: 'escala de Planck (Δx = ℓ_P)', color: '#8b95a7', dash: true },
          ],
        },
      };
    },
  });
}
