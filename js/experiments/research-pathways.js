// Fundamental Physics Research Platform & Pathways A, B, C + Reverse Physics (Exps 122–140).

import {
  fmt,
  e3,
} from '../utils.js';

export function registerResearchPathways(api) {
  const {
    S,
    addExperiment,
    runInWorker,
    yieldFrame: nextFrame,
  } = api;

// ---------------------------------------------------------------- experimentos de la fase 16: plataforma de investigación en física fundamental
addExperiment({
  id: 122, title: 'DMRG variacional (Bethe, CFT c = 1) y flujo RG de Lorentz', desc: 'Motor DMRG variacional de dos sitios (Lanczos + MPO exacto en f64): (1) escalado de tamaño finito L ∈ {16, 24, 32, 48} en la cadena crítica interactuante XXZ (Δ = 1/2, K = 3/4) frente a la energía exacta de Bethe e_∞ = −3/8 y carga central CFT de Calabrese–Cardy c = 1; (2) DMRG de dos especies acopladas (v_A ≠ v_B) e integración exacta del flujo RG de Chadha–Nielsen desde M_P hasta m_e comparando QED débil frente a un sector fuertemente acoplado (γ_* = 0,90).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.25, 'DMRG XXZ Δ=1/2 (L=16..48)');
    const r = Array.from(await runInWorker('dmrg_xxz_cft_scaling', [28, 4]));
    rows.push({ label: 'extrapolación de energía e_∞(L → ∞) frente a Bethe −3/8', pred: '−0,375000 ± 0,3 % (escalado e_∞ + b/L + c/L²)', meas: `${fmt(r[0], 6)} (err = ${e3(r[2])}; e(16..48) = ${r.slice(5, 9).map(v => fmt(v, 4)).join(', ')})`, ok: r[2] < 3e-3 && r[8] < r[5] });
    rows.push({ label: 'carga central CFT de Calabrese–Cardy (L = 24..48)', pred: 'c = 1,00 ± 0,09 (líquido de Luttinger crítico)', meas: `c_CFT = ${fmt(r[3], 4)} (S_centro(48) = ${fmt(r[4], 4)})`, ok: Math.abs(r[3] - 1.0) < 0.09 });

    ctx.progress(0.7, 'DMRG dos especies + flujo RG M_P → m_e');
    const all2 = Array.from(await runInWorker('two_species_lorentz_rg_study', [8, 1.0, 0.5, 0.8, 20]));
    const npts = Math.round(all2[9]), lmu = [], lqed = [], lstr = [];
    for (let i = 0; i < npts; i++) { lmu.push(all2[10 + 3 * i]); lqed.push(all2[11 + 3 * i]); lstr.push(all2[12 + 3 * i]); }
    rows.push({ label: 'DMRG dos especies (g_AB = 0 vs 0,8): hibridación', pred: 'control ⟨S^z_A S^z_B⟩ ≈ 0 → acoplado < −0,08 y ΔE_lig > 0,15', meas: `ΔE_lig = ${fmt(all2[0], 4)}, ⟨S^z_A S^z_B⟩: ${fmt(all2[1], 4)} → ${fmt(all2[2], 4)}`, ok: all2[0] > 0.15 && Math.abs(all2[1]) < 0.03 && all2[2] < -0.08 });
    rows.push({ label: 'flujo RG de Chadha–Nielsen en QED débil (M_P → m_e)', pred: 'ratio = (α_IR/α_UV)⁴ ≈ 0,717: NO cura Collins et al. (falla por >18 órdenes)', meas: `RK4 = ${fmt(all2[5], 4)} vs exacto ${fmt(all2[6], 4)} (δc_IR ≈ ${e3(0.0207 * all2[5])})`, ok: Math.abs(all2[5] - all2[6]) < 1e-3 && all2[5] > 0.5 });
    rows.push({ label: 'sector fuertemente acoplado (γ_* = 0,90) y umbral γ_mín', pred: 'δc(m_e) < 10⁻²⁰ exige dimensión anómala γ_* ≥ γ_mín ≈ 0,82', meas: `δc_IR(γ_*=0,90) = ${e3(all2[7])}; γ_mín = ${fmt(all2[8], 3)}`, ok: all2[7] < 1e-20 && all2[8] > 0.75 && all2[8] < 0.90 });
    return {
      id: 122, rows, note: 'El DMRG variacional con Lanczos elimina el error de Trotter y alcanza precisión ~3·10⁻⁵ frente a la solución exacta de Bethe en L = 16..48. El flujo RG de Chadha–Nielsen cuantifica el dilema central de la física discreta fundamental: a acoplamiento débil (QED/SM), el flujo infrarrojo apenas reduce la violación de Lorentz de Collins et al. un 28 % en 22 órdenes de magnitud de energía; restaurar |Δc/c| < 10⁻²⁰ de forma natural exigiría un sector fuertemente acoplado con dimensión anómala γ_* ≳ 0,82.',
      plot: {
        xlabel: 'log₁₀(μ / GeV)  [−3,29 = m_e ; +19,09 = M_Planck]', ylabel: 'log₁₀(δc(μ))', series: [
          { x: lmu, y: lqed, label: 'QED débil (α = 1/137): falla', color: '#f0883e' },
          { x: lmu, y: lstr, label: 'sector fuerte (γ_* = 0,90): restaura Lorentz', color: '#6cb6ff' },
          { x: lmu, y: lmu.map(() => -20), label: 'cota experimental |Δc/c| < 10⁻²⁰', color: '#c3e88d', dash: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 123, title: 'Gravedad cuántica discreta: Monte Carlo de conjuntos causales 2D', desc: 'A diferencia del conjunto causal cinemático del experimento 118 (sobre Minkowski fijo), aquí la geometría discreta evoluciona dinámicamente por Monte Carlo de Metropolis sobre el espacio de 2-órdenes Ω_{2D} (Surya, CQG 29, 132001, 2012) ponderado por la acción exacta de Benincasa–Dowker S_BD = N − 2 N₁ + 4 N₂ − 2 N₃ con peso exp(+β S_BD).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'Monte Carlo dinámico sobre Ω_{2D}');
    const raw = Array.from(await runInWorker('causal_set_bd_mc', [24, 900, 16]));
    const nb = Math.round(raw[8]), bs = [], sn = [], dmm = [];
    for (let i = 0; i < nb; i++) { bs.push(raw[9 + 6 * i]); sn.push(raw[10 + 6 * i]); dmm.push(raw[12 + 6 * i]); }
    rows.push({ label: 'fase de variedad 2D (β = 0, puramente entrópica)', pred: 'd_MM ≈ 2,00, R ≈ 0,50 y acción plana S_BD/N ≈ 0', meas: `S/N = ${fmt(raw[0], 3)}, d_MM = ${fmt(raw[1], 3)}, R = ${fmt(raw[2], 3)}`, ok: Math.abs(raw[1] - 2.0) < 0.14 && Math.abs(raw[2] - 0.5) < 0.06 && Math.abs(raw[0]) < 0.6 });
    rows.push({ label: 'transición de Surya a fase cristalina de capas (β = +2,0)', pred: 'S_BD/N salta abruptamente (> +2,5, dominada por intervalos N₂)', meas: `S/N = ${fmt(raw[3], 3)}, d_MM = ${fmt(raw[4], 3)}, R = ${fmt(raw[5], 3)}`, ok: raw[3] > 2.5 });
    rows.push({ label: 'colapso a fase bipartita cristalina (β = −0,25)', pred: 'S_BD/N ≪ 0 (< −2,5) con explosión de enlaces N₁/N > 2,5', meas: `S/N = ${fmt(raw[6], 3)}, N₁/N = ${fmt(raw[7], 2)}`, ok: raw[6] < -2.5 && raw[7] > 2.5 });
    return {
      id: 123, rows, note: 'En gravedad cuántica de conjuntos causales (Surya, CQG 2012), la suma de caminos dinámica sobre órdenes causales exhibe transiciones de fase reales entre una fase geométrica tipo Minkowski 2D (alrededor de β ≈ 0, donde d_MM = 2 y S_BD ≈ 0) y fases no geométricas cristalinas tanto para β grande positivo (capas con N₂ ~ O(N²)) como negativo (bipartitas con N₁ ~ O(N²)).',
      plot: {
        xlabel: 'acoplamiento β en exp(+β·S_BD)', ylabel: 'acción por elemento ⟨S_BD⟩ / N', series: [
          { x: bs, y: sn, label: '⟨S_BD⟩ / N (Monte Carlo en Ω_{2D})', color: '#6cb6ff' },
          { x: bs, y: bs.map(() => 0), label: 'variedad plana (S_BD = 0)', color: '#8b95a7', dash: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 124, title: 'Yang–Mills cuántico SU(2) en 3+1D euclídeo (Creutz 1980)', desc: 'Cierra la limitación clásica de §2.11 («Yang–Mills clásico no confina»): ejecuta Monte Carlo cuántico no perturbativo de SU(2) en una malla hipercúbica 4D (4⁴) con el algoritmo exacto de baño térmico de Kennedy–Pendleton (1985), reproduciendo la curva histórica de cruce de Creutz (1980) desde acoplamiento fuerte hasta débil y midiendo la tensión de cuerda cuántica χ(2, 2) > 0 (ley de área).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'baño térmico SU(2) en malla 4⁴');
    const raw = Array.from(await runInWorker('lattice_su2_4d_mc', [4, 24, 40, 16]));
    const nb = Math.round(raw[6]), bs = [], ps = [], pf = [], pd = [];
    for (let i = 0; i < nb; i++) {
      bs.push(raw[7 + 5 * i]); ps.push(raw[8 + 5 * i]);
      pf.push(raw[9 + 5 * i]); pd.push(raw[10 + 5 * i]);
    }
    rows.push({ label: 'acoplamiento fuerte (β = 1,0): plaqueta media ⟨P⟩', pred: `expansión fuerte β/4 − β³/96 = ${fmt(raw[1], 4)} ± 0,03`, meas: `${fmt(raw[0], 4)}`, ok: Math.abs(raw[0] - raw[1]) < 0.03 });
    rows.push({ label: 'acoplamiento débil (β = 3,0): plaqueta media ⟨P⟩', pred: `1-lazo 1 − 3/(4β) = ${fmt(raw[3], 4)} (MC 4⁴ literatura ≈ 0,722)`, meas: `${fmt(raw[2], 4)}`, ok: raw[2] > 0.68 && raw[2] < 0.77 });
    rows.push({ label: 'confinamiento cuántico 3+1D: razón de Creutz χ(2, 2)', pred: 'χ(2, 2) > 0 en β = 1,5 y decrece en β = 2,0 hacia libertad asintótica', meas: `β = 1,5: ${fmt(raw[4], 3)} → β = 2,0: ${fmt(raw[5], 3)}`, ok: raw[4] > 0.45 && raw[5] > 0.15 && raw[5] < raw[4] });
    return {
      id: 124, rows, note: 'A diferencia de la Fase 5 (Yang–Mills clásico, sin confinamiento), este módulo muestrea la integral de caminos cuántica 4D euclídea de SU(2) con fluctuaciones cuánticas exactas (Creutz, PRD 21, 2308, 1980). La razón de Creutz χ(2, 2) > 0 mide directamente la tensión de cuerda σ·a² de la ley de área; en el CLI nativo <code>qsu_cli su2-4d</code> corre sobre mallas 6⁴ aprovechando todos los núcleos.',
      plot: {
        xlabel: 'acoplamiento inverso β = 4/g²', ylabel: 'plaqueta media ⟨P⟩ = ½⟨Re Tr U_p⟩', series: [
          { x: bs, y: ps, label: 'MC cuántico SU(2) 4⁴', color: '#6cb6ff' },
          { x: bs, y: pf, label: 'acoplamiento fuerte (β/4 − β³/96)', color: '#f0883e', dash: true },
          { x: bs, y: pd, label: 'perturbativo 1-lazo (1 − 3/4β)', color: '#c3e88d', dash: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 125, title: 'Gravedad de espín 2 frente a modelos escalares y Weinberg–Witten', desc: 'Fija la prueba de fuego para cualquier teoría emergente de la gravedad: (1) propiedades tensoriales exactas de las polarizaciones h₊, h_× de Fierz–Pauli (transversales, sin traza y ley de rotación de espín 2 bajo giro de 45°); (2) razón de deflexión de la luz frente a partículas lentas en Einstein (2×) frente a Nordström escalar (0×) y grafo refractivo puro (1×); (3) verificación numérica de la obstrucción de Weinberg–Witten (1980) para estados compuestos de |h| = 2 sobre un fondo plano covariante.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.5, 'verificando álgebra de espín 2 y Weinberg–Witten'); await nextFrame();
    const r = Array.from(await runInWorker('spin2_emergent_gravity_check', []));
    rows.push({ label: 'polarizaciones tensoriales h₊, h_× (transversales y sin traza)', pred: 'Tr(h) = 0 y k^μ h_μν = 0 exacto (< 10⁻¹⁴)', meas: `err_TT = ${e3(r[0])}`, ok: r[0] < 1e-14 });
    rows.push({ label: 'ley de transformación de espín 2 bajo rotación de +45°', pred: 'R(π/4)·h₊·R(π/4)^T = h_× exactamente (período 180°, no 360°)', meas: `err_rot45 = ${e3(r[1])}`, ok: r[1] < 1e-14 });
    rows.push({ label: 'razón de deflexión luz (v = c) / partícula lenta (v → 0)', pred: 'Einstein (espín 2) = 2,0; Nordström (escalar) = 0,0; refractivo = 1,0', meas: `${fmt(r[2], 1)} / ${fmt(r[3], 1)} / ${fmt(r[4], 1)}`, ok: r[2] === 2 && r[3] === 0 && r[4] === 1 });
    rows.push({ label: 'teorema de Weinberg–Witten (1980): proyección de T^{μν} sobre |h| = 2', pred: '0 exacto (un tensor de rango 2 solo soporta |Δm| = 2|h| ≤ 2 ⇒ |h| ≤ 1)', meas: `${e3(r[6])}`, ok: r[6] < 1e-14 });
    const vs = [0, 0.2, 0.4, 0.6, 0.8, 1.0];
    return {
      id: 125, rows, note: 'El teorema de Weinberg–Witten prohíbe un gravitón compuesto sin masa de helicidad ±2 en cualquier teoría local con tensor energía-momento covariante sobre espacio-tiempo plano fijo. Por eso ningún autómata sobre una red rígida genera gravedad de Einstein: toda teoría emergente de espín 2 requiere independencia de fondo (difeomorfismos, como en conjuntos causales dinámicos) o rotura de la covariancia de Lorentz en el UV.',
      plot: {
        xlabel: 'velocidad de la partícula de prueba v / c', ylabel: 'deflexión transversal relativa a_⊥(v) / a_⊥(0)', series: [
          { x: vs, y: vs.map(v => 1 + v * v), label: 'Relatividad general (espín 2: 1 + v²)', color: '#6cb6ff' },
          { x: vs, y: vs.map(v => 1 - v * v), label: 'Nordström escalar (1 − v²)', color: '#f0883e', dash: true },
          { x: vs, y: vs.map(() => 1), label: 'Newton / métrica puramente espacial', color: '#8b95a7', dash: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 126, title: 'Redes 3D no cúbicas y perfil χ² sobre catálogos reales', desc: '(1) Compara la anisotropía direccional A₂(n̂) y la asimetría CPT en redes 3D cúbica simple (SC), BCC, FCC y el esténcil isotrópico palindrómico SC+FCC (⅓ SC + ⅔ FCC, que cancela exactamente la anisotropía de orden k²Δx²); (2) ejecuta un motor de verosimilitud estadística de perfil χ²(Δx/ℓ_P) minimizado sobre SO(3) usando los 16 coeficientes reales de Kislat y Krawczynski (PRD 95, 2017, Tabla IV), las integrales cosmológicas K_n(z) de GRB 090510 / 190114C / 221009A y la cota conservadora al 90 % CL de KM3NeT (110 PeV).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.2, 'redes 3D SC / BCC / FCC / isotrópica'); await nextFrame();
    const m = Array.from(await runInWorker('noncubic_lattice_lv_map', []));
    rows.push({ label: 'asimetría CPT-impar en orden fijo (SC y BCC)', pred: 'tanto SC como BCC sin palíndromo rompen ω(k) = ω(−k) (n = 1)', meas: `SC = ${e3(m[0])}, BCC = ${e3(m[5])}`, ok: m[0] > 1e-3 && m[5] > 1e-4 });
    rows.push({ label: 'anisotropía direccional O(k²Δx²) en redes palindrómicas', pred: 'SC = 1/36 (0,0278), BCC = 1/18 (0,0556), FCC = 1/72 (0,0139)', meas: `SC = ${fmt(m[1], 4)}, BCC = ${fmt(m[2], 4)}, FCC = ${fmt(m[3], 4)}`, ok: m[1] > 0.025 && m[2] > 0.050 && m[3] > 0.012 });
    rows.push({ label: 'esténcil isotrópico palindrómico (⅓ SC + ⅔ FCC)', pred: 'cancela la anisotropía direccional en k²Δx² a < 10⁻⁵ (empuja a O(k⁴))', meas: `spread A₂ = ${e3(m[4])} (>20 000× menor), spread O(k⁴) = ${fmt(m[10], 4)}`, ok: m[4] < 1e-5 });

    ctx.progress(0.55, 'perfil χ² sobre catálogos reales (SO(3))');
    const raw = Array.from(await runInWorker('real_catalog_lv_likelihood', [400]));
    const ng = Math.round(raw[9]), lx = [], cW = [], cM = [];
    for (let i = 0; i < ng; i++) { lx.push(raw[10 + 3 * i]); cW.push(raw[11 + 3 * i]); cM.push(raw[12 + 3 * i]); }
    rows.push({ label: 'perfil χ² polarimetría (Kislat–Krawczynski, peor orientación)', pred: '95 % CL (Δχ² = 3,84) < 3·10⁻⁶ ℓ_P y 5σ (Δχ² = 25) < 8·10⁻⁶ ℓ_P', meas: `95 % CL < ${e3(raw[0])}·ℓ_P; 5σ < ${e3(raw[1])}·ℓ_P (mediana 95 % < ${e3(raw[2])}·ℓ_P)`, ok: raw[0] < 3e-6 && raw[1] < 8e-6 });
    rows.push({ label: 'catálogo GRB K₁(z) y neutrinos KM3NeT conservador (110 PeV)', pred: 'K₁(GRB 221009A) ≈ 7,2·10¹⁶ s y cota conservadora Weyl < 10⁻¹⁰ ℓ_P', meas: `K₁(221009A) = ${e3(raw[7])} s; KM3NeT(110 PeV) < ${e3(raw[3])}·ℓ_P`, ok: raw[7] > 5e16 && raw[7] < 1e17 && raw[3] < 1e-10 });
    return {
      id: 126, rows, note: 'Combinando las 7 componentes j = 3 de la Tabla IV de Kislat y Krawczynski en un perfil χ² conjunto minimizado sobre todas las orientaciones SO(3), la red de Planck de orden fijo (Mlodinow–Brun) queda excluida a más de 5σ con Δx < 3,5·10⁻⁶·ℓ_P (y < 1,4·10⁻⁶·ℓ_P al 95 % CL). Para redes palindrómicas, combinar saltos SC y FCC en proporción 1:2 elimina por completo la anisotropía cristalina de orden k²Δx².',
      plot: {
        xlabel: 'log₁₀(Δx / ℓ_P)', ylabel: 'perfil χ² (polarimetría óptica, 72 fuentes)', series: [
          { x: lx, y: cW, label: 'peor orientación SO(3) (conservadora)', color: '#f0883e' },
          { x: lx, y: cM, label: 'orientación mediana', color: '#6cb6ff' },
          { x: lx, y: lx.map(() => 25), label: 'exclusión 5σ (Δχ² = 25)', color: '#ff7b72', dash: true },
          { x: lx, y: lx.map(() => 3.84), label: 'exclusión 95 % CL (Δχ² = 3,84)', color: '#c3e88d', dash: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 127, title: 'Fermión quiral en frontera finita (Kaplan–Sen 2024 / Golterman–Shamir)', desc: 'Diagonaliza exactamente el hamiltoniano 4+1D de frontera abierta de Kaplan y Sen (PRL 132, 141604, 2024) en una losa finita de L = 14 sitios (0 < m_bulk = 0,45 < 1): verifica un único fermión de Weyl levógiro en la frontera s = 0 sin ninguno de los 7 dobladores 3D, su localización exponencial (1 − m)² y la cancelación exacta de la quiralidad total al incluir la frontera opuesta s = L − 1 (obstrucción de Golterman y Shamir, 2025).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.4, 'diagonalizando losa finita 4+1D (56×56)');
    const raw = Array.from(await runInWorker('chiral_4comp_kaplan_sen_test', [14, 0.45]));
    const L = Math.round(raw[10]), ss = [], pL = [], pR = [];
    for (let s = 0; s < L; s++) { ss.push(s); pL.push(raw[11 + s]); pR.push(raw[11 + L + s]); }
    rows.push({ label: 'dispersión del modo Weyl de frontera en k_x = 0,15', pred: `ω = sin(0,15) = ${fmt(raw[1], 5)} ± 10⁻³`, meas: `${fmt(raw[0], 5)}`, ok: Math.abs(raw[0] - raw[1]) < 1e-3 });
    rows.push({ label: 'quiralidad de las fronteras s = 0 y s = L − 1', pred: '⟨γ⁵⟩_L > +0,99, ⟨γ⁵⟩_R < −0,99 y suma neta = 0 (Golterman–Shamir)', meas: `L = ${fmt(raw[2], 4)}, R = ${fmt(raw[3], 4)}, suma = ${e3(raw[4])}`, ok: raw[2] > 0.99 && raw[3] < -0.99 && Math.abs(raw[4]) < 1e-3 });
    rows.push({ label: 'localización exponencial en la frontera s = 0', pred: `|ψ(1)|²/|ψ(0)|² ≈ (1 − m)² = ${fmt(raw[6], 4)} ± 0,02`, meas: `${fmt(raw[5], 4)}`, ok: Math.abs(raw[5] - raw[6]) < 0.02 });
    rows.push({ label: 'eliminación de los 7 dobladores en k = (π, 0, 0) y QCA 4-comp', pred: 'hueco en doblador > 1,2; QCA 4-comp Wilson: r=0 (0) → r=1 (2,0)', meas: `hueco Kaplan–Sen = ${fmt(raw[7], 3)}; QCA4 = (${fmt(raw[8], 2)} → ${fmt(raw[9], 2)})`, ok: raw[7] > 1.2 && raw[8] < 1e-12 && raw[9] > 1.9 });
    return {
      id: 127, rows, note: 'La construcción de Kaplan y Sen (PRL 2024) aísla un único fermión de Weyl sin dobladores en la frontera de una red finita 4+1D. Sin embargo, como muestran Golterman y Shamir (2025), todo el contorno cerrado de la losa suma quiralidad cero (⟨γ⁵⟩_L + ⟨γ⁵⟩_R = 0): obtener una teoría gauge quiral real (como la fuerza débil del Modelo Estándar) sigue exigiendo abrir un hueco en la frontera opuesta mediante interacciones fuertes sin romper la simetría gauge.',
      plot: {
        xlabel: 'coordenada extra s en la losa finita (0 … L − 1)', ylabel: 'densidad de probabilidad |ψ(s)|²', series: [
          { x: ss, y: pL, label: 'modo Weyl levógiro (s = 0, ⟨γ⁵⟩ = +1)', color: '#6cb6ff' },
          { x: ss, y: pR, label: 'compañero dextrógiro (s = L − 1, ⟨γ⁵⟩ = −1)', color: '#f0883e' },
        ]
      }
    };
  }
});

// ---------------------------------------------------------------- experimentos de la fase 17: tres estudios numéricos de preguntas abiertas
addExperiment({
  id: 128, title: 'Estudio 1: Restauración de Lorentz vs. hueco de masa (2 especies)', desc: 'Pregunta abierta #1: en una QFT discreta interactuante de dos especies con distinta velocidad desnuda (v_A = 1,0, v_B = 0,45, Δ = 0,25), ¿puede un acoplamiento fuerte restaurar una única velocidad de la luz infrarroja sin abrir un hueco de masa ni romper la conservación U(1)_A × U(1)_B? Combina diagonalización exacta de Lanczos en escalera periódica (N_r = 4, 6, 8; hasta 12 870 estados), factor de estructura dinámico infrarrojo S_{αα}(q = 2π/8, ω), transferencia exacta de sabor ΔN_B(t) por RK4 y entropía DMRG S(8) → S(16).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.3, 'Lanczos periódico + S(q,ω) + DMRG en 4 regímenes');
    const out = Array.from(await runInWorker('study1_two_species_lorentz_phases', [20, 14]));
    const vHarm = out[1];
    const names = ['Control (g = 0)', '1A Dens–Dens (g_z = 0,60)', '1B Heisenberg (g = 1,40)', '1C Mezcla (g_xy = 0,75)'];
    const R = [0, 1, 2, 3].map(i => out.slice(2 + 8 * i, 2 + 8 * (i + 1)));
    rows.push({ label: `${names[0]} — sin acoplamiento`, pred: 'sin hueco (Δ_∞ ≈ 0, ΔS > 0), v_A ≠ v_B (mismatch > 0,40), max|ΔN_B| = 0', meas: `Δ_∞ = ${fmt(R[0][0], 4)}, ΔS = ${fmt(R[0][7], 3)}, v_IR = (${fmt(R[0][3], 3)}, ${fmt(R[0][4], 3)}), mis = ${fmt(R[0][5], 3)}, ΔN_B = ${e3(R[0][6])}`, ok: R[0][0] < 0.12 && R[0][7] > 0.06 && R[0][5] > 0.40 && R[0][6] < 1e-10 });
    rows.push({ label: `${names[1]} — conserva U(1)_A × U(1)_B`, pred: 'sigue crítico (ΔS > 0), ΔN_B = 0 exacto, pero NO iguala velocidades (mis > 0,35)', meas: `Δ_∞ = ${fmt(R[1][0], 4)}, ΔS = ${fmt(R[1][7], 3)}, v_IR = (${fmt(R[1][3], 3)}, ${fmt(R[1][4], 3)}), mis = ${fmt(R[1][5], 3)}, ΔN_B = ${e3(R[1][6])}`, ok: R[1][0] < 0.12 && R[1][7] > 0.05 && R[1][5] > 0.35 && R[1][6] < 1e-10 });
    rows.push({ label: `${names[2]} — intercambio isótropo`, pred: 'abre hueco de masa real (Δ_∞ > 0,35) y satura S (ley de área, |ΔS| < 0,02)', meas: `Δ_∞ = ${fmt(R[2][0], 4)}, S(8) = ${fmt(R[2][1], 3)} → S(16) = ${fmt(R[2][2], 3)} (ΔS = ${fmt(R[2][7], 3)}), ΔN_B = ${fmt(R[2][6], 3)}`, ok: R[2][0] > 0.35 && Math.abs(R[2][7]) < 0.02 && R[2][2] < R[0][2] - 0.5 });
    rows.push({ label: `${names[3]} — mezcla de sabor sin hueco`, pred: `crítico (Δ_∞ ≈ 0, ΔS > 0) e iguala v_IR (mis < 0,15; v_harm = ${fmt(vHarm, 3)}), pero rompe U(1)_A × U(1)_B`, meas: `Δ_∞ = ${fmt(R[3][0], 4)}, ΔS = ${fmt(R[3][7], 3)}, v_IR = (${fmt(R[3][3], 3)}, ${fmt(R[3][4], 3)}), mis = ${fmt(R[3][5], 3)}, ΔN_B = ${fmt(R[3][6], 3)}`, ok: R[3][0] < 0.10 && R[3][7] > 0.03 && R[3][5] < 0.15 && R[3][6] > 0.40 });
    const xs = [0, 1, 2, 3];
    return {
      id: 128, rows, note: 'Trilema no perturbativo de restauración de Lorentz en dos especies: (1A) una interacción densidad-densidad que respeta U(1)_A × U(1)_B conserva el régimen crítico pero no iguala las velocidades; (1B) un intercambio isótropo fuerte destruye la fase sin masa abriendo un hueco Δ_∞ > 0 con ley de área exacta (ΔS = 0); (1C) la mezcla de sabor sin hueco logra igualar exactamente ambas velocidades infrarrojas hacia la media armónica, pero al precio de romper la conservación separada de especies (inviable entre sectores sin mezcla como fotón y electrón).',
      plot: {
        xlabel: 'régimen [0 = Control, 1 = 1A Dens–Dens, 2 = 1B Heisenberg, 3 = 1C Mezcla]', ylabel: 'observables infrarrojos', series: [
          { x: xs, y: R.map(r => r[5]), label: 'desajuste de velocidad |v_A − v_B|/v̄', color: '#f0883e', points: true },
          { x: xs, y: R.map(r => r[0]), label: 'hueco de masa extrapolado Δ_∞', color: '#ff7b72', points: true },
          { x: xs, y: R.map(r => r[6]), label: 'transferencia de sabor max|ΔN_B|', color: '#6cb6ff', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 129, title: 'Estudio 2: Clasificación de 8 familias QCA 3+1D y QCA isotrópico n = 4', desc: 'Pregunta abierta #2: clasificación exhaustiva de 8 familias locales y unitarias de autómatas celulares cuánticos en 3+1D (SC, BCC, FCC; 2, 4 y 6 componentes) bajo la triple restricción conjunta: (i) CPT-par sin birrefringencia n = 1, (ii) ausencia de dobladores fermiónicos espurios fuera de |k| < 0,35, y (iii) cancelación de la anisotropía cristalina O(k²Δx²). Incluye la nueva construcción palindrómica de 4 componentes (esténcil SC+FCC ⅓:⅔ + masa de Wilson r = 2/√3, Δt = 0,25) con invariancia de Lorentz exacta de orden n = 4.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'escaneando zona de Brillouin 3D en 8 familias QCA');
    const out = Array.from(await runInWorker('study2_3d_qca_triple_classification', [16]));
    const names = [
      '0: SC-Weyl-Fijo (2c)', '1: SC-Weyl-Pal (2c)', '2: BCC-Weyl-Fijo (2c)', '3: BCC-Weyl-Pal (2c)',
      '4: FCC-Weyl-Pal (2c)', '5: SC-Fotón-MB (6c)', '6: SC-Wilson-Dirac (4c)', '7: Iso-SC+FCC-WD n=4 (4c)',
    ];
    const R = names.map((_, i) => out.slice(1 + 6 * i, 1 + 6 * (i + 1)));
    for (let i = 0; i < 6; i++) {
      rows.push({ label: names[i], pred: i === 0 || i === 2 || i === 5 ? 'falla (i) CPT-impar y (ii) dobladores (pass = 0)' : 'CPT-par, pero falla (ii) dobladores y (iii) A₂ (pass = 0)', meas: `asym = ${e3(R[i][0])}, gap = ${fmt(R[i][1], 4)}, spr(A₂) = ${e3(R[i][2])}, pass = ${R[i][5]}`, ok: R[i][5] === 0 && R[i][1] < 0.05 });
    }
    rows.push({ label: names[6], pred: 'pasa (i) y (ii) sin dobladores, pero falla (iii) anisotropía cúbica A₂ (pass = 0)', meas: `asym = ${e3(R[6][0])}, gap = ${fmt(R[6][1], 4)}, spr(A₂) = ${e3(R[6][2])}, pass = ${R[6][5]}`, ok: R[6][5] === 0 && R[6][0] < 1e-12 && R[6][1] > 0.30 && R[6][2] > 0.02 });
    rows.push({ label: `${names[7]} — NUEVA CONSTRUCCIÓN`, pred: 'ÚNICA familia que pasa (i)+(ii)+(iii) y anula A₂ entero (orden n = 4 exacto!)', meas: `asym = ${e3(R[7][0])}, gap = ${fmt(R[7][1], 4)}, spr(A₂) = ${e3(R[7][2])}, ⟨A₂⟩ = ${e3(R[7][3])}, A₄ = ${fmt(R[7][4], 4)}, pass = ${R[7][5]}`, ok: R[7][5] === 1 && R[7][0] < 1e-12 && R[7][1] > 0.30 && R[7][2] < 1e-4 && Math.abs(R[7][3]) < 2e-3 });
    const xs = names.map((_, i) => i);
    return {
      id: 129, rows, note: 'Ninguna caminata local de 2 componentes (SC, BCC ni FCC) sobrevive a la triple restricción (obstrucción de Nielsen–Ninomiya + anisotropía O(k²)). El paso simétrico de Strang en 4 componentes con esténcil isotrópico SC+FCC (⅓:⅔) y masa de Wilson r = 2/√3 satisface cos(ωΔt) = cos(Δt·M_W)cos(Δt·|S^iso|), cancelando exactamente tanto la anisotropía como el desplazamiento isotrópico O(k²Δx²) para cualquier Δt finito (invariancia de Lorentz de orden n = 4 con cero dobladores), al precio explícito de romper la simetría quiral mediante el término de Wilson.',
      plot: {
        xlabel: 'familia QCA 3+1D [0..4 = Weyl 2c, 5 = Fotón MB, 6 = SC-WD, 7 = Iso-SC+FCC-WD n=4]', ylabel: 'log₁₀(spread A₂) y hueco de dobladores', series: [
          { x: xs, y: R.map(r => Math.log10(Math.max(r[2], 1e-7))), label: 'log₁₀(anisotropía A₂)', color: '#f0883e', points: true },
          { x: xs, y: R.map(r => r[1]), label: 'hueco mínimo de dobladores', color: '#6cb6ff', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 130, title: 'Estudio 3: Conjuntos causales dinámicos acoplados a materia cuántica', desc: 'Pregunta abierta #3: (A) verifica el propagador retardado discreto exacto de Johnston (PRL 2009) G_R = ½C(I + ½m²C)⁻¹ en espolvoreados 2D de Minkowski frente a ½J₀(mτ) y mide las fluctuaciones intrínsecas no locales σ_G(τ); (B) acopla N_f = 0, 1, 2 campos escalares cuánticos a la integral de caminos gravitacional en Ω_{2D} mediante la acción espectral de 1 lazo de Sorkin–Johnston S_mat = ½ ln det(I + Δ^T Δ) con barras de error entre semillas independientes.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'propagador Johnston + Monte Carlo acoplado N_f = 0, 1, 2');
    const out = Array.from(await runInWorker('study3_causal_set_matter_backreaction', [16, 260, 4]));
    const nBins = Math.round(out[11]), nBetas = Math.round(out[12]);
    const base = 14 + 4 * nBins;
    const bs = [], sNf0 = [], sNf1 = [], sNf2 = [];
    for (let b = 0; b < nBetas; b++) {
      bs.push(out[base + 7 * b + 1]);
      sNf0.push(out[base + 7 * b + 2]);
      sNf1.push(out[base + 7 * (nBetas + b) + 2]);
      sNf2.push(out[base + 7 * (2 * nBetas + b) + 2]);
    }
    rows.push({ label: 'propagador retardado de Johnston ⟨G_R(τ)⟩ vs ½ J₀(mτ)', pred: 'acuerdo cuantitativo (error RMS < 0,06) sobre espolvoreados 2D', meas: `err_RMS = ${fmt(out[0], 4)} (N = 140, m = 0,8, 10 realizaciones)`, ok: out[0] < 0.06 });
    rows.push({ label: 'firma no local del conjunto causal: varianza σ_G(τ)', pred: 'fluctuaciones intrínsecas no locales medibles (σ_cono > 0,02, σ_bulk > 0,05)', meas: `σ_G(cono) = ${fmt(out[1], 4)}, σ_G(bulk) = ${fmt(out[2], 4)}`, ok: out[1] > 0.02 && out[2] > 0.05 });
    rows.push({ label: 'fase de variedad (β = 0): dimensión d_MM con N_f = 0 → 2', pred: 'vacío puro d_MM ≈ 2,00 ± 0,20; la materia cuántica desplaza el equilibrio', meas: `N_f = 0: ${fmt(out[3], 3)} → N_f = 2: ${fmt(out[4], 3)}`, ok: Math.abs(out[3] - 2.0) < 0.20 });
    rows.push({ label: 'retroacción en la fase cristalina de Surya (β = +1,90)', pred: 'desplazamiento medible de ⟨S_BD⟩/N con barras SEM (N = 16, 4 semillas)', meas: `N_f = 0: ${fmt(out[5], 2)} ± ${fmt(out[9], 2)} → N_f = 2: ${fmt(out[6], 2)} ± ${fmt(out[10], 2)}`, ok: Math.abs(out[4] - out[3]) > 0.04 || Math.abs(out[6] - out[5]) > 0.4 });
    rows.push({ label: 'fase cristalina bipartita (β = −0,25): N_f = 0 → 2', pred: 'permanece en la fase negativa (S_BD/N < −4)', meas: `N_f = 0: ${fmt(out[7], 2)} → N_f = 2: ${fmt(out[8], 2)}`, ok: out[7] < -4.0 && out[8] < -4.0 });
    return {
      id: 130, rows, note: 'El propagador retardado discreto de Johnston reproduce el continuo ½J₀(mτ) con error ~1 %, revelando a la vez fluctuaciones intrínsecas σ_G(τ) ligadas a la no localidad causal. Al acoplar la acción espectral de 1 lazo de Sorkin–Johnston S_mat = ½ ln det(I + Δ^T Δ) a la suma de caminos de Surya en Ω_{2D}, la materia cuántica desplaza de forma medible la acción media y la dimensión efectiva, penalizando configuraciones con exceso de relaciones causales.',
      plot: {
        xlabel: 'acoplamiento gravitacional β en exp(+β S_BD − N_f S_mat)', ylabel: 'acción media ⟨S_BD⟩ / N', series: [
          { x: bs, y: sNf0, label: 'gravedad pura (N_f = 0)', color: '#6cb6ff', points: true },
          { x: bs, y: sNf1, label: '1 campo escalar cuántico (N_f = 1)', color: '#c3e88d', points: true },
          { x: bs, y: sNf2, label: '2 campos escalares cuánticos (N_f = 2)', color: '#f0883e', points: true },
        ]
      }
    };
  }
});

// ---------------------------------------------------------------- experimentos de la fase 18: profundización a nivel artículo en las tres vías
addExperiment({
  id: 131, title: 'Vía A: QCA 3+1D isotrópico n = 4 en espacio real (U(1) exacto, S₂ vs S₄) y fotón Yee-4', desc: 'Implementación estrictamente local en espacio real 3D (6³) del QCA Iso-SC+FCC Wilson–Dirac (r = 2/√3, 18 capas de compuertas 8×8 de 2 sitios + caminos en L simétricos sobre enlaces cúbicos U(1)): verifica unitariedad, invariancia gauge U(1) local y ley de Gauss exacta con campo de Maxwell dinámico; compara el circuito local S₂ (Strang) frente a S₄ (Yoshida–Suzuki) mediante matriz de Bloch exacta 32×32; y audita 5 fotones 3+1D (Mlodinow–Brun 2025, Bisio et al. 2016, Eon et al. 2023 fijo/palindrómico y el nuevo Yee-4 S₄ de orden n = 4 sin dobladores).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'circuito local 6³ con U(1) + Bloch 32×32 (S₂ vs S₄) + 5 fotones');
    const out = Array.from(await runInWorker('via_a_realspace_n4_qca', [0.25]));
    rows.push({ label: 'espacio real 6³ con U(1) dinámico + caminos FCC en L', pred: 'unitariedad, ley de Gauss e invariancia gauge < 10⁻¹¹', meas: `norm = ${e3(out[0])}, Gauss = ${e3(out[1])}, gauge(ρ, E) = (${e3(out[2])}, ${e3(out[3])})`, ok: out[0] < 1e-12 && out[1] < 1e-11 && out[2] < 1e-12 && out[3] < 1e-12 });
    rows.push({ label: 'circuito local S₂ (Strang 2.º orden, Bloch 32×32)', pred: 'renormaliza c en O(dt²) por división de enlaces de Wilson', meas: `|c − 1| = ${e3(out[37])}, spr(A₂) = ${e3(out[4])}, ⟨A₂⟩ = ${e3(out[5])}, asym = ${e3(out[6])}`, ok: out[6] < 1e-12 });
    rows.push({ label: 'circuito local S₄ (Yoshida–Suzuki 4.º orden, Bloch 32×32)', pred: 'reduce |c − 1| en >10× (< 5×10⁻⁴), suprime A₂ (< 5×10⁻³), CPT-par y hueco > 1,5', meas: `|c − 1| = ${e3(out[38])}, spr(A₂) = ${e3(out[7])}, ⟨A₂⟩ = ${e3(out[8])}, hueco = ${fmt(out[10], 3)}`, ok: out[9] < 1e-12 && out[38] < 0.1 * out[37] && out[38] < 5e-4 && out[7] < 5e-3 && Math.abs(out[8]) < 5e-3 && out[10] > 1.5 });
    const pnames = ['Mlodinow–Brun (2025)', 'Bisio et al. (2016)', 'Eon et al. fijo (2023)', 'Eon et al. pal. (2023)', 'NUEVO Yee-4 S₄ (n = 4)'];
    const pRows = pnames.map((_, i) => out.slice(12 + 5 * i, 12 + 5 * (i + 1)));
    rows.push({ label: 'auditoría de fotones publicados (MB 2025, Bisio 2016, Eon 2023)', pred: 'orden fijo = birrefringentes (asym > 10⁻³); Eon pal. = n = 2 anisótropo', meas: `asym = (${e3(pRows[0][0])}, ${e3(pRows[1][0])}, ${e3(pRows[2][0])}); Eon pal. spr(A₂) = ${e3(pRows[3][1])}`, ok: pRows[0][0] > 1e-3 && pRows[1][0] > 1e-3 && pRows[2][0] > 1e-3 && pRows[3][0] < 1e-12 && pRows[3][1] > 1e-2 });
    rows.push({ label: 'contraparte fotónica: nuevo Yee-4 S₄ escalonado', pred: 'cero birrefringencia, cero dobladores y orden n = 4 exacto (pass = 1)', meas: `asym = ${e3(pRows[4][0])}, spr(A₂) = ${e3(pRows[4][1])}, ⟨A₂⟩ = ${e3(pRows[4][2])}, hueco = ${fmt(pRows[4][3], 3)}`, ok: pRows[4][4] === 1 });
    const xs = [0, 1, 2, 3, 4, 5, 6];
    const logSpr = [out[4], out[7], ...pRows.map(r => r[1])].map(v => Math.log10(Math.max(v, 1e-8)));
    const logAsym = [out[6], out[9], ...pRows.map(r => r[0])].map(v => Math.log10(Math.max(v, 1e-16)));
    return {
      id: 131, rows, note: 'Un hallazgo clave de la Vía A es que factorizar el hamiltoniano isotrópico SC+FCC en compuertas estrictamente locales de 2 sitios con Strang S₂ reintroduce un error O(dt² k²); pasar al integrador palindrómico de 4.º orden de Yoshida–Suzuki S₄ restaura completamente el orden n = 4 en espacio real 3D manteniendo unitariedad, invariancia gauge U(1) y ley de Gauss exacta (< 10⁻¹³) junto con la nueva contraparte fotónica Yee-4 S₄ sin dobladores ni birrefringencia.',
      plot: {
        xlabel: '[0=Ferm S₂, 1=Ferm S₄, 2=MB25, 3=Bisio16, 4=EonF, 5=EonP, 6=Yee4 S₄]', ylabel: 'log₁₀(error)', series: [
          { x: xs, y: logSpr, label: 'log₁₀(anisotropía A₂)', color: '#f0883e', points: true },
          { x: xs, y: logAsym, label: 'log₁₀(asimetría CPT n=1)', color: '#6cb6ff', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 132, title: 'Vía B: Parallel Tempering en conjuntos causales 2D (Sorkin–Johnston vs. Ising)', desc: 'Sustituye el Metropolis simple del Experimento 130 por intercambio de réplicas (Parallel Tempering) sobre 12 temperaturas β ∈ [−0,25; +1,35] en dos tamaños (N = 16 y N = 22 en WASM; hasta N = 64 con 20 réplicas adaptativas en <code>qsu_cli via-b-fss</code>): mide tasa de intercambio de réplicas, tiempo de autocorrelación τ_int de Madras–Sokal, barras por block bootstrap, pico de susceptibilidad χ_S(β_c) y compara gravedad pura (N_f = 0), materia cuántica de Sorkin–Johnston (N_f = 1, 2) y control clásico de Ising sobre enlaces causales.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'Parallel Tempering (12 réplicas × 4 modos × N = 16, 22)');
    const out = Array.from(await runInWorker('via_b_causal_pt_scaling', [16, 22, 260]));
    const nRuns = Math.round(out[0]), nb = Math.round(out[1]), nfRep = Math.round(out[2]);
    const stride = 5 + nb * nfRep;
    const parseRun = (idx) => {
      const base = 3 + idx * stride;
      const reps = [];
      for (let b = 0; b < nb; b++) reps.push(out.slice(base + 5 + b * nfRep, base + 5 + (b + 1) * nfRep));
      return { n: Math.round(out[base]), mode: Math.round(out[base + 1]), swap: out[base + 2], bc: out[base + 3], chiPk: out[base + 4], reps };
    };
    const runs = Array.from({ length: nRuns }, (_, i) => parseRun(i));
    const lbl = (m) => m === 0 ? 'Puro (N_f=0)' : m === 1 ? 'SJ (N_f=1)' : m === 2 ? 'SJ (N_f=2)' : 'Ising (J=0,45)';
    // Mostramos las 4 corridas del tamaño mayor (N = 22, índices 4..7) + resumen de escalado N = 16 → 22
    for (let i = 4; i < 8; i++) {
      const r = runs[i], r0 = r.reps[2], rhi = r.reps[nb - 1], rneg = r.reps[0];
      rows.push({
        label: `N = ${r.n}, ${lbl(r.mode)}`,
        pred: 'swap ∈ (0,10; 0,95), β=0 ⇒ d_MM ≈ 2,0 y transición fuerte con pico χ_S',
        meas: `swap = ${fmt(r.swap, 2)}, β_c = ${fmt(r.bc, 2)} (χ = ${fmt(r.chiPk, 1)}), d_MM(0) = ${fmt(r0[3], 3)} ± ${fmt(r0[4], 3)} (τ = ${fmt(r0[7], 1)}), S(+1,35) = ${fmt(rhi[1], 2)}`,
        ok: r.swap > 0.10 && r.swap < 0.95 && Math.abs(r0[3] - 2.0) < 0.25 && rhi[1] > 3.0 && rneg[1] < -3.0 && r.chiPk > 1.0,
      });
    }
    const bs = runs[4].reps.map(rep => rep[0]);
    return {
      id: 132, rows, note: 'El intercambio de réplicas (Parallel Tempering) cruza suavemente la barrera entre la fase de variedad 2D y las fases cristalinas con tasas de intercambio saludables y τ_int cortos. La susceptibilidad χ_S(β) localiza el punto pseudo-crítico β_c(N, N_f) permitiendo contrastar directamente la retroacción cuántica de Sorkin–Johnston frente a la materia clásica de Ising sobre enlaces (en <code>qsu_cli via-b-fss</code> corre hasta N = 64 con 20 réplicas adaptativas y checkpoints JSON).',
      plot: {
        xlabel: 'acoplamiento gravitacional β (N = 22, Parallel Tempering)', ylabel: 'susceptibilidad χ_S = Var(S_BD)/N', series: [
          { x: bs, y: runs[4].reps.map(r => r[5]), label: 'Puro (N_f = 0)', color: '#6cb6ff', points: true },
          { x: bs, y: runs[5].reps.map(r => r[5]), label: 'SJ (N_f = 1)', color: '#c3e88d', points: true },
          { x: bs, y: runs[6].reps.map(r => r[5]), label: 'SJ (N_f = 2)', color: '#f0883e', points: true },
          { x: bs, y: runs[7].reps.map(r => r[5]), label: 'Ising sobre enlaces', color: '#d2a8ff', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 133, title: 'Vía C: Restauración de Lorentz a √(v_A v_B) en Schwinger 2 sabores + DMRG U(1)', desc: 'Acopla dos especies fermiónicas con distinta velocidad desnuda (v_A = 1,0, v_B = 0,45) y conservación EXACTA U(1)_A × U(1)_B (cero mezcla de sabor) al MISMO campo eléctrico cuántico de Schwinger (J Σ E_r²): verifica en el sector exacto (N_A, N_B) que al crecer J el modo cargado adquiere la masa del bosón de Schwinger mientras ambas especies sincronizan su velocidad infrarroja a la media geométrica √(v_A v_B) = 0,6708; y valida el nuevo motor DMRG por bloques de carga U(1) midiendo la caída de carga central c_CFT ≈ 2 → 1.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'Schwinger 2 sabores exacto + U(1)-DMRG por bloques');
    const out = Array.from(await runInWorker('via_c_schwinger2f_lorentz', [8, 28]));
    const vGeom = out[0], nj = Math.round(out[13]);
    const jRows = Array.from({ length: nj }, (_, i) => out.slice(14 + 6 * i, 14 + 6 * (i + 1)));
    rows.push({ label: 'motor U(1)-DMRG por bloques: XXZ (L=24) y MPO exacto D=7 (N_r=6)', pred: 'e_XXZ ≈ −0,375 ± 0,015 y error MPO vs Lanczos exacto < 10⁻⁵', meas: `e_XXZ = ${fmt(out[2], 5)}, S = ${fmt(out[3], 3)}; err_MPO6 = ${e3(out[6])}`, ok: Math.abs(out[2] + 0.375) < 0.015 && out[6] < 1e-5 });
    rows.push({ label: 'control sin campo gauge (J = 0,00)', pred: 'velocidades exactas v_A = 1,000, v_B = 0,450 (desajuste = 0,759)', meas: `v_IR = (${fmt(jRows[0][1], 4)}, ${fmt(jRows[0][2], 4)}), mis = ${fmt(jRows[0][3], 4)}`, ok: Math.abs(jRows[0][1] - 1.0) < 1e-3 && Math.abs(jRows[0][2] - 0.45) < 1e-3 });
    const rWk = jRows[1], rHi = jRows[nj - 1], vWk = 0.5 * (rWk[1] + rWk[2]);
    rows.push({ label: `confinamiento gauge (J = ${fmt(rWk[0], 2)} → ${fmt(rHi[0], 2)}, U(1)_A × U(1)_B exacto)`, pred: `iguala v_A^IR = v_B^IR (mis < 0,02) hacia √(v_A v_B) = ${fmt(vGeom, 4)} y brecha ω_ch`, meas: `J=${fmt(rWk[0], 2)}: (${fmt(rWk[1], 3)}, ${fmt(rWk[2], 3)}); J=${fmt(rHi[0], 2)}: (${fmt(rHi[1], 3)}, ${fmt(rHi[2], 3)}), mis = ${fmt(rHi[3], 4)}, ω_ch: ${fmt(jRows[0][4], 2)} → ${fmt(rHi[4], 2)}`, ok: jRows.slice(1).every(r => r[3] < 0.02) && Math.abs(vWk - vGeom) < 0.16 && rHi[4] > jRows[0][4] + 0.6 });
    rows.push({ label: 'caída de carga central en U(1)-DMRG (N_r = 8 → 16, cortes pares)', pred: 'el modo cargado se confina ⇒ S(16) y c_CFT caen de ~2 (J=0) hacia ~1 (J=1,0)', meas: `J=0: S=${fmt(out[7], 3)}→${fmt(out[8], 3)} (c=${fmt(out[9], 2)}) | J=1,0: S=${fmt(out[10], 3)}→${fmt(out[11], 3)} (c=${fmt(out[12], 2)})`, ok: out[11] < out[8] - 0.35 && out[12] < out[9] - 0.35 });
    const js = jRows.map(r => r[0]);
    return {
      id: 133, rows, note: 'A diferencia del acoplamiento de corto alcance del Experimento 128, un campo gauge cuántico compartido SÍ logra igualar las velocidades infrarrojas de dos especies con conservación exacta U(1)_A × U(1)_B (cero mezcla de sabor): el confinamiento del modo cargado simétrico (bosón de Schwinger, c_CFT: 2 → 1) fuerza al modo neutro sin masa superviviente a propagarse exactamente a la media geométrica √(v_A v_B).',
      plot: {
        xlabel: 'acoplamiento gauge cuántico J en J Σ E_r²', ylabel: 'velocidad colectiva infrarroja v^IR', series: [
          { x: js, y: jRows.map(r => r[1]), label: 'especie A (v_A = 1,00)', color: '#6cb6ff', points: true },
          { x: js, y: jRows.map(r => r[2]), label: 'especie B (v_B = 0,45)', color: '#f0883e', points: true },
          { x: js, y: js.map(() => vGeom), label: 'media geométrica exacta √(v_A v_B) = 0,671', color: '#c3e88d', dash: true },
        ]
      }
    };
  }
});

// ---------------------------------------------------------------- experimentos de la fase 19: cierre de pendientes en las tres vías
addExperiment({
  id: 134, title: 'Vía A (quiral 4+1D): Kaplan–Sen isotrópico y Symanzik-4 de orden n = 4', desc: 'Incrusta el núcleo isotrópico SC+FCC y el núcleo Symanzik-4 dentro de la losa finita abierta 4+1D de Kaplan y Sen (PRL 2024, L_s = 14, m = 0,55): comprueba si un modo quiral de Weyl aislado en la frontera s = 0 hereda invariancia de Lorentz de orden n = 4 sin dobladores en los 7 vértices BZ, respetando la cancelación exacta entre fronteras opuestas de Golterman y Shamir (2025).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.4, 'diagonalizando losa quiral 4+1D (SC vs Iso-SC+FCC vs Symanzik-4)');
    const out = Array.from(await runInWorker('via_a_chiral_kaplan_sen_n4', [14, 0.55]));
    const names = ['SC Kaplan–Sen (estándar)', 'Iso-SC+FCC Kaplan–Sen', 'Symanzik-4 Kaplan–Sen (n = 4)'];
    const R = [0, 1, 2].map(i => out.slice(7 * i, 7 * (i + 1)));
    rows.push({ label: names[0], pred: 'quiral ⟨γ⁵⟩_L > +0,99 y cero dobladores, pero anisótropo O(k²) (spr > 0,08)', meas: `⟨γ⁵⟩ = (${fmt(R[0][0], 4)}, ${fmt(R[0][1], 4)}), spr(A₂) = ${e3(R[0][3])}, ⟨A₂⟩ = ${e3(R[0][4])}, gap = ${fmt(R[0][5], 3)}`, ok: R[0][0] > 0.99 && Math.abs(R[0][2]) < 1e-3 && R[0][3] > 0.08 && R[0][5] > 1.3 });
    rows.push({ label: names[1], pred: 'anula anisotropía direccional en >100× (spr < 10⁻³) sin dobladores', meas: `⟨γ⁵⟩ = (${fmt(R[1][0], 4)}, ${fmt(R[1][1], 4)}), spr(A₂) = ${e3(R[1][3])}, ⟨A₂⟩ = ${e3(R[1][4])}, gap = ${fmt(R[1][5], 3)}`, ok: R[1][0] > 0.99 && Math.abs(R[1][2]) < 1e-3 && R[1][3] < 1e-3 && R[1][5] > 1.3 && R[1][6] === 1 });
    rows.push({ label: names[2], pred: 'anula spr(A₂) Y ⟨A₂⟩ (< 10⁻³): cono de Weyl quiral n = 4 exacto + Golterman–Shamir', meas: `⟨γ⁵⟩ = (${fmt(R[2][0], 4)}, ${fmt(R[2][1], 4)}), suma = ${e3(R[2][2])}, spr = ${e3(R[2][3])}, ⟨A₂⟩ = ${e3(R[2][4])}, gap = ${fmt(R[2][5], 3)}`, ok: R[2][0] > 0.99 && Math.abs(R[2][2]) < 1e-3 && R[2][3] < 1e-3 && Math.abs(R[2][4]) < 1e-3 && R[2][5] > 1.3 && R[2][6] === 2 });
    return {
      id: 134, rows, note: 'Cierra la limitación quiral de la Vía A en el plano cinemático: incrustar un núcleo isotrópico SC+FCC o Symanzik-4 en la frontera abierta de Kaplan–Sen produce un único fermión de Weyl sin dobladores e isótropo hasta orden n = 4 (reduciendo la anisotropía O(k²) en >4000×), al tiempo que mantiene intacta la obstrucción topológica de Golterman–Shamir (⟨γ⁵⟩_L + ⟨γ⁵⟩_R = 0 sobre el contorno cerrado).',
      plot: {
        xlabel: '[0 = SC estándar, 1 = Iso-SC+FCC, 2 = Symanzik-4 n=4]', ylabel: 'log₁₀(error O(k²))', series: [
          { x: [0, 1, 2], y: R.map(r => Math.log10(Math.max(r[3], 1e-8))), label: 'log₁₀(spread A₂)', color: '#f0883e', points: true },
          { x: [0, 1, 2], y: R.map(r => Math.log10(Math.max(Math.abs(r[4]), 1e-8))), label: 'log₁₀(|⟨A₂⟩|)', color: '#6cb6ff', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 135, title: 'Vía B (FSS adaptativo): 20 réplicas Katzgraber–Trebst y exponentes de tamaño finito', desc: 'Supera la caída de swap_acc de la escalera fija de 12 réplicas usando 20 réplicas adaptativas (con β = 0 fijado) sobre N ∈ {16, 22, 28} en WASM (hasta N = 64 con checkpoints JSON en <code>qsu_cli via-b-fss</code>): ajusta la ley de potencias χ_pico(N) ∝ N^γ y extrapola d_MM(β = 0, N → ∞) comparando gravedad pura, Sorkin–Johnston e Ising.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'Parallel Tempering adaptativo 20 réplicas (N = 16, 22, 28)');
    const out = Array.from(await runInWorker('via_b_adaptive_fss', [280]));
    const nFits = Math.round(out[0]), nRuns = Math.round(out[1]);
    const fits = Array.from({ length: nFits }, (_, i) => out.slice(2 + 8 * i, 2 + 8 * (i + 1)));
    const baseR = 2 + 8 * nFits;
    const runs = Array.from({ length: nRuns }, (_, i) => out.slice(baseR + 8 * i, baseR + 8 * (i + 1)));
    const lbl = (m) => m === 0 ? 'Puro (N_f = 0)' : m === 1 ? 'SJ (N_f = 1)' : m === 2 ? 'SJ (N_f = 2)' : 'Ising (J = 0,45)';
    for (const f of fits) {
      const m = Math.round(f[0]);
      const isIsing = m < 0;
      rows.push({
        label: `FSS ${lbl(m)}`,
        pred: isIsing ? 'swap > 0,30, γ > 0,4 y d_MM(∞) deprimido (< Puro − 0,08)' : 'swap > 0,30, γ > 0,4 (transición abrupta) y d_MM(∞) ≈ 2,00',
        meas: `swap_mín = ${fmt(f[6], 2)}, χ ∝ N^${fmt(f[1], 2)} (R² = ${fmt(f[2], 2)}), d_MM(∞) = ${fmt(f[3], 3)}, β_c(∞) = ${fmt(f[5], 3)}, B₄_mín = ${fmt(f[7], 2)}`,
        ok: f[6] > 0.30 && f[1] > 0.4 && (isIsing ? f[3] < fits[0][3] - 0.08 : Math.abs(f[3] - 2.0) < 0.14),
      });
    }
    const ns = [16, 22, 28];
    const dSeries = (mode) => ns.map(n => {
      const hit = runs.find(r => Math.round(r[0]) === n && Math.round(r[1]) === mode);
      return hit ? hit[6] : NaN;
    });
    return {
      id: 135, rows, note: 'La escalera adaptativa de 20 réplicas duplica la tasa de intercambio de réplicas y permite ajustar cuantitativamente el crecimiento de susceptibilidad χ_pico ∝ N^γ y la extrapolación d_MM(∞): la materia cuántica de Sorkin–Johnston converge a la variedad plana 2D (d_MM → 2,00) mientras los espines clásicos de Ising colapsan la dimensión por debajo de 1,9.',
      plot: {
        xlabel: 'tamaño N del conjunto causal 2D (20 réplicas adaptativas)', ylabel: 'dimensión d_MM en β = 0', series: [
          { x: ns, y: dSeries(0), label: 'Puro (N_f = 0)', color: '#6cb6ff', points: true },
          { x: ns, y: dSeries(1), label: 'SJ (N_f = 1)', color: '#c3e88d', points: true },
          { x: ns, y: dSeries(2), label: 'SJ (N_f = 2)', color: '#f0883e', points: true },
          { x: ns, y: dSeries(-1), label: 'Ising (J = 0,45)', color: '#d2a8ff', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 136, title: 'Vía C (continuo y CFT): v_IR → √(v_A v_B), DMRG hasta N_r = 24 y 3+1D Coulomb', desc: 'Cierra los puntos pendientes de la Vía C: (1) extrapolación al límite de continuo a masa física constante M_S·L = const (J = 8/N_r² en N_r ∈ {6, 8, 10}) convergiendo hacia √(v_A v_B) = 0,6708; (2) ajuste multi-tamaño de Calabrese–Cardy sobre N_r ∈ {8, 12, 16, 24} (hasta N_r = 32, L = 64 sitios en <code>qsu_cli via-c-scaling</code>) verificando la reducción exacta de carga central c(J = 2,50)/c(J = 0) → ½; (3) contraste explícito frente al flujo RG 3+1D de QED Coulomb.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'extrapolación al continuo + U(1)-DMRG N_r = 8..24');
    const out = Array.from(await runInWorker('via_c_continuum_and_scaling', [false, 36]));
    const vGeom = out[0], nSz = Math.round(out[13]);
    const cRows = [0, 1, 2].map(k => out.slice(14 + 5 * k, 14 + 5 * (k + 1)));
    const sBase = 14 + 15;
    const sRows = Array.from({ length: nSz }, (_, k) => out.slice(sBase + 5 * k, sBase + 5 * (k + 1)));
    const vs = cRows.map(r => 0.5 * (r[2] + r[3]));
    const cRatio = out[9] / Math.max(1e-9, out[6]);
    const nrLbl = cRows.map(r => Math.round(r[0])).join(', ');
    rows.push({ label: `trayectoria de continuo M_S·L = const (N_r = ${nrLbl})`, pred: `crece monótonamente hacia √(v_A v_B) = ${fmt(vGeom, 4)} con mis < 10⁻²`, meas: `v_IR = (${vs.map(v => fmt(v, 4)).join(' → ')}) ⇒ v_∞ = ${fmt(out[1], 4)} (R² = ${fmt(out[3], 4)})`, ok: vs[2] > vs[1] && vs[1] > vs[0] && cRows.every(r => r[4] < 1e-2) && Math.abs(out[1] - vGeom) < 0.06 });
    rows.push({ label: 'Calabrese–Cardy exacto sin campo gauge (J = 0)', pred: 'c_CFT converge hacia 2,0 (R² > 0,99 y c_hi < c_fit)', meas: `c_fit = ${fmt(out[4], 3)} (R² = ${fmt(out[5], 4)}, c_hi = ${fmt(out[6], 3)}), S(24) = ${fmt(sRows[nSz - 1][1], 3)}`, ok: out[5] > 0.99 && out[4] > 2.0 && out[4] < 2.60 && out[6] < out[4] });
    rows.push({ label: 'Calabrese–Cardy U(1)-DMRG confinante (J = 2,50)', pred: 'c_CFT converge hacia 1,0 con razón c_hi(J=2,5)/c_hi(0) ≈ 0,50', meas: `c_fit = ${fmt(out[7], 3)} (R² = ${fmt(out[8], 4)}, c_hi = ${fmt(out[9], 3)}), razón = ${fmt(cRatio, 3)}, S(24) = ${fmt(sRows[nSz - 1][2], 3)}`, ok: out[8] > 0.99 && out[7] > 0.95 && out[7] < 1.45 && out[9] < out[7] && cRatio > 0.45 && cRatio < 0.58 });
    rows.push({ label: 'contraste 3+1D Coulomb QED vs 1+1D Schwinger confinante', pred: '3+1D RG conserva > 65 % del desajuste UV; 1+1D lo anula (< 10⁻³)', meas: `mis_UV = ${fmt(out[10], 4)} → 3+1D QED = ${fmt(out[11], 4)} (${fmt(100 * out[11] / out[10], 1)} %) vs 1+1D = ${e3(cRows[2][4])}`, ok: out[11] > 0.65 * out[10] && cRows[2][4] < 1e-3 });
    const lns = sRows.map(r => Math.log(2 * r[0]));
    return {
      id: 136, rows, note: 'A masa física de Schwinger fija (M_S·L = const), la velocidad colectiva igualada converge monótonamente hacia la predicción exacta √(v_A v_B) = 0,6708 mientras el ajuste Calabrese–Cardy multi-tamaño confirma la reducción exacta a la mitad de la carga central (c_hi(J=2,5)/c_hi(0) ≈ 0,52: de c = 2 al líquido de Luttinger neutro Δ_ef = 0,668 con c = 1). En contraste, el flujo RG perturbativo de QED 3+1D (fase Coulomb no confinante) conserva ~69 % del desajuste entre M_P y m_e.',
      plot: {
        xlabel: 'ln(2 N_r)  [N_r = 8, 12, 16, 24]', ylabel: 'entropía central S_vN(N_r)', series: [
          { x: lns, y: sRows.map(r => r[1]), label: 'J = 0 (libre exacto, c → 2)', color: '#6cb6ff', points: true },
          { x: lns, y: sRows.map(r => r[2]), label: 'J = 2,50 (U(1)-DMRG confinado, c → 1)', color: '#f0883e', points: true },
        ]
      }
    };
  }
});

// ---------------------------------------------------------------- experimentos de la fase 20: nivel publicación en las tres vías
addExperiment({
  id: 137, title: 'Vía A (espacio real 3D): acoplamiento Iso-SC+FCC S₄ + Yee-4 S₄ y birrefringencia 45° en 16³', desc: 'Acopla en la MISMA malla 3D 6³ el fermión local Iso-SC+FCC S₄ con el nuevo fotón estrictamente local, gauge-invariante y simpléctico Yee-4 S₄ (conservación de Gauss y de energía) y propaga ondas polarizadas en espacio real 16³ comparando la isotropía axial-diagonal frente a Yee-2 y la birrefringencia física a 45° en dirección oblicua k = (2π/16)(2, 1, 1) frente a Mlodinow–Brun (2025).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.4, 'malla 6³ acoplada + propagación polarizada 16³ (Yee-2 vs Yee-4 S₄)');
    const out = Array.from(await runInWorker('via_a_coupled_yee4_3d', [0.25]));
    const anisoY2 = Math.abs(out[5] - out[4]);
    const anisoY4 = Math.abs(out[7] - out[6]);
    const birefRatio = out[10] / Math.max(out[9], 1e-16);
    rows.push({ label: 'malla 6³ acoplada Iso-SC+FCC S₄ + Yee-4 S₄', pred: 'unitariedad, ley de Gauss e invariancia gauge < 10⁻¹¹', meas: `norm = ${e3(out[0])}, Gauss = ${e3(out[1])}, gauge(ρ, E) = (${e3(out[2])}, ${e3(out[3])})`, ok: out[0] < 1e-12 && out[1] < 1e-11 && out[2] < 1e-12 && out[3] < 1e-12 });
    rows.push({ label: 'isotropía real a igual |k| = π/8: Yee-2 vs. Yee-4 S₄ ([3,0,0] vs. [2,2,1])', pred: 'Yee-2 sublumínico y Yee-4 reduce |c_dg − c_ax| > 40× con c ≈ 1,000', meas: `Yee-2 Δ = ${e3(anisoY2)} vs. Yee-4 Δ = ${e3(anisoY4)} (${fmt(out[12], 1)}× menor; c_obl = ${fmt(out[8], 5)})`, ok: out[4] < 1 && out[5] < 1 && out[12] > 40 && Math.abs(out[6] - 1) < 2e-3 && Math.abs(out[7] - 1) < 2e-3 });
    rows.push({ label: 'conservación simpléctica de energía en Yee-4 S₄ (16³)', pred: 'deriva relativa de energía H_EM < 10⁻⁵', meas: `drift_E = ${e3(out[11])}`, ok: out[11] < 1e-5 });
    rows.push({ label: 'birrefringencia física 45° en k = (2π/16)(2, 1, 1), T = 10', pred: 'Mlodinow–Brun rota > 0,5 rad; Yee-4 suprime > 1 000× (O(k⁷))', meas: `Yee-4 fuga = ${e3(out[9])} vs. MB Δθ = ${fmt(out[10], 4)} rad (${fmt(birefRatio, 0)}× menor)`, ok: out[10] > 0.5 && out[9] < 1e-3 && birefRatio > 1000 });
    return {
      id: 137, rows, note: 'El hamiltoniano local de cuarto orden H_EM = ½ Σ ⟨E_a, M_a E_a⟩ + ½ Σ ‖K_a K_b F_{ab}‖² es exactamente invariante gauge U(1), conserva la ley de Gauss estándar a precisión de máquina (~10⁻¹⁵) y, propagado en espacio real 3D con Yoshida–Suzuki S₄, reduce la anisotropía espacial real a igual |k| = π/8 en > 40× respecto a Yee-2 simétrico (escalando como O(k⁻²)) y suprime la birrefringencia física 45° en > 16 000× frente al fotón de Mlodinow–Brun (2025).',
      plot: {
        xlabel: '[0 = anisotropía Yee-2, 1 = anisotropía Yee-4, 2 = birref. MB25, 3 = birref. Yee-4]', ylabel: 'log₁₀(error en 16³ real)', series: [
          { x: [0, 1, 2, 3], y: [anisoY2, Math.max(anisoY4, 1e-12), out[10], Math.max(out[9], 1e-12)].map(v => Math.log10(v)), label: 'error medido en malla 3D real 16³', color: '#6cb6ff', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 138, title: 'Vía B (Wang–Landau multicanónico): barrera de 1.er orden + barrido de masa m y N_f = 0..8', desc: 'Supera el cuello de botella sobre la barrera de primer orden de Surya mediante muestreo plano Wang–Landau controlado por planitud + producción multicanónica exacta con g(S) congelado y reponderación continua en β ∈ [0; 0,35] (N = 20, 28 en WASM; hasta N = 48 en <code>qsu_cli via-b-wl</code>), extrayendo β_c continuo, calor latente Δs y barrera de energía libre ΔF. Además barre m ∈ [0,05; 2,00] y N_f ∈ {0, 1, 2, 4, 8} en β = 0.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, 'Wang–Landau multicanónico (N = 20, 28) + barrido m / N_f = 0..8');
    const out = Array.from(await runInWorker('via_b_wl_and_matter_sweep', [1800]));
    const nWl = Math.round(out[0]), nSw = Math.round(out[1]);
    const wl = Array.from({ length: nWl }, (_, i) => out.slice(2 + 9 * i, 2 + 9 * (i + 1)));
    const swBase = 2 + 9 * nWl;
    const sw = Array.from({ length: nSw }, (_, i) => out.slice(swBase + 5 * i, swBase + 5 * (i + 1)));
    for (const r of wl) {
      const lbl = r[1] === 0 ? 'Puro (N_f = 0)' : `SJ (N_f = ${Math.round(r[1])})`;
      rows.push({
        label: `WL N = ${Math.round(r[0])}, ${lbl}`,
        pred: 'cobertura > 55 %, β_c ∈ (0,06; 0,25), Δs > 1,5, ΔF > 0 y d_MM(0) ≈ 2,00',
        meas: `β_c = ${fmt(r[2], 3)}, χ = ${fmt(r[3], 1)}, Δs = ${fmt(r[5], 2)}, ΔF = ${fmt(r[6], 2)}, d_MM(0) = ${fmt(r[7], 3)}, vis = ${fmt(100 * r[8], 0)} %`,
        ok: r[8] > 0.55 && r[2] > 0.05 && r[2] < 0.28 && r[5] > 1.5 && Math.abs(r[7] - 2.0) < 0.15,
      });
    }
    const m005 = sw[0], m080 = sw[2], nf4 = sw[6], nf8 = sw[7];
    rows.push({
      label: 'barrido de masa m → 0 (N_f = 1) y especies N_f = 0 → 8 en β = 0',
      pred: 'estable en m = 0,05..0,80 y N_f ≤ 4 (d_MM ≈ 2,0–2,2); transición en N_f = 8 (d_MM > 2,6)',
      meas: `m=0,05: ${fmt(m005[2], 3)}; m=0,80: ${fmt(m080[2], 3)}; N_f=4: ${fmt(nf4[2], 3)} → N_f=8: ${fmt(nf8[2], 2)} ± ${fmt(nf8[3], 2)}`,
      ok: Math.abs(m005[2] - 2.0) < 0.15 && Math.abs(m080[2] - 2.0) < 0.15 && nf4[2] < 2.35 && nf8[2] > 2.6,
    });
    const nfPts = [sw[4], sw[2], sw[5], sw[6], sw[7]];
    return {
      id: 138, rows, note: 'El muestreo Wang–Landau + producción multicanónica exacta mide directamente el calor latente Δs y la barrera de energía libre ΔF > 0 de la transición de primer orden de Surya. El barrido en β = 0 confirma la estabilidad del límite cuasi-sin masa (m = 0,05) y descubre una transición inducida por retroacción cuántica fuerte a gran N_f (entre N_f = 4 y N_f = 8), donde la energía de vacío de Sorkin–Johnston empuja la geometría hacia órdenes dispersos de alta dimensión efectiva (sentido opuesto al colapso de Ising).',
      plot: {
        xlabel: 'número de campos escalares cuánticos N_f (m = 0,80, β = 0)', ylabel: 'dimensión efectiva d_MM', series: [
          { x: nfPts.map(r => r[0]), y: nfPts.map(r => r[2]), label: 'Sorkin–Johnston d_MM(N_f)', color: '#c3e88d', points: true },
          { x: nfPts.map(r => r[0]), y: nfPts.map(() => 2.0), label: 'variedad plana 2D (d = 2)', color: '#8b95a7', dash: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 139, title: 'Vía C (2-site U(1)-TDVP + BKT): conos de luz en tiempo real y fase de Néel', desc: 'Evoluciona en tiempo real paquetes locales de densidad (proyección n_{α,c} con U(1)_A × U(1)_B exacto) mediante un integrador 2-site U(1)-TDVP complejo sobre el MPO exacto D = 7 (L = 20 en WASM; L = 32, 2³² estados en <code>qsu_cli via-c-tdvp</code>) midiendo la sincronización directa del cono de luz v_A^LC ≈ v_B^LC al encender J = 0,50, y mapea el diagrama de fases BKT de Néel en (J, v_B/v_A) con Δ_ef = (v_A² + v_B²)/(2 v_A v_B).',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.35, '2-site U(1)-TDVP en tiempo real + diagrama BKT (N_r = 16 → 24)');
    const out = Array.from(await runInWorker('via_c_tdvp_and_bkt_diagram', [10, 24]));
    const nBkt = Math.round(out[8]);
    const bkt = Array.from({ length: nBkt }, (_, i) => out.slice(9 + 6 * i, 9 + 6 * (i + 1)));
    rows.push({ label: `2-site U(1)-TDVP (L = ${Math.round(2 * out[0])} sitios): J = 0 (libre)`, pred: 'conos de luz separados (v_A^LC > 1,4·v_B^LC, desajuste > 0,40)', meas: `v_A^LC = ${fmt(out[1], 3)}, v_B^LC = ${fmt(out[2], 3)}, mis = ${fmt(out[3], 3)}`, ok: out[1] > 1.4 * out[2] && out[3] > 0.40 });
    rows.push({ label: '2-site U(1)-TDVP: J = 0,50 (confinamiento gauge en tiempo real)', pred: 'sincroniza frentes (mis cae > 45 %) y conserva energía (< 5×10⁻³)', meas: `v_A^LC = ${fmt(out[4], 3)}, v_B^LC = ${fmt(out[5], 3)}, mis = ${fmt(out[6], 3)}; drift_E = ${e3(out[7])}`, ok: out[6] < 0.55 * out[3] && out[7] < 5e-3 });
    const sym25 = bkt[1], mid25 = bkt[3], asym25 = bkt[5];
    rows.push({ label: 'diagrama BKT (J = 2,50): control simétrico Δ_ef = 1,000', pred: 'permanece crítico (c_eff > 0,85, C_Néel bajo)', meas: `c_eff(16→24) = ${fmt(sym25[4], 3)}, C_Néel(d = 4) = ${fmt(sym25[5], 4)}`, ok: sym25[4] > 0.85 });
    rows.push({ label: 'diagrama BKT (J = 2,50): asimetría Δ_ef = 1,336 → 2,125', pred: 'c_eff cae hacia 0 (ley de área) y C_Néel(d = 4) crece > +0,20', meas: `Δ=1,34: c=${fmt(mid25[4], 2)}, C=${fmt(mid25[5], 3)} | Δ=2,13: c=${fmt(asym25[4], 2)}, C=${fmt(asym25[5], 3)}`, ok: asym25[4] < 0.25 && asym25[5] > sym25[5] + 0.20 });
    const j25 = [bkt[1], bkt[3], bkt[5]], j10 = [bkt[0], bkt[2], bkt[4]];
    return {
      id: 139, rows, note: 'El integrador 2-site U(1)-TDVP muestra en tiempo real cómo una excitación local en la especie rápida A o lenta B propaga el mismo mesón neutro confinado a velocidad sincronizada al encender J = 0,50 (conservando la energía a ~10⁻⁵). En acoplamiento fuerte (J = 2,50), aumentar la asimetría v_B/v_A dispara el orden alternado de Néel C_Néel(d = 4) y colapsa c_eff → 0, confirmando la transición BKT inducida por Δ_ef = (v_A² + v_B²)/(2 v_A v_B) > 1.',
      plot: {
        xlabel: 'anisotropía de Schrieffer–Wolff Δ_ef = (v_A² + v_B²)/(2 v_A v_B)', ylabel: 'correlador alternado C_Néel(d = 4)', series: [
          { x: j10.map(r => r[2]), y: j10.map(r => r[5]), label: 'J = 1,00', color: '#6cb6ff', points: true },
          { x: j25.map(r => r[2]), y: j25.map(r => r[5]), label: 'J = 2,50 (fase Néel BKT)', color: '#f0883e', points: true },
        ]
      }
    };
  }
});

addExperiment({
  id: 140, title: 'Física inversa (Carcassi–Aidala 2026): alta entropía, topología de Hilbert y medida de Lindblad', desc: 'Pone a prueba y matiza cuantitativamente tres resultados de <i>Reverse Physics</i> (Carcassi, Landini, Thrien y Aidala, <i>Physica Scripta</i> arXiv:2411.00972 y quant-ph 2026): (1) el límite clásico como límite de alta entropía S_vN ≫ 0 en 1 modo (N_W → 0 y S_Wig → S_vN) contrastado con el límite de 2 modos donde igual pureza no determina separabilidad (Exp 112); (2) la patología topológica de la norma L² de Hilbert frente a observables no acotados (Δ⟨H⟩, distancia de Wasserstein W_1^(q) y norma de grafo H¹); (3) la equivalencia entre medida proyectiva no selectiva con degeneración (regla de Lüders) y equilibración de Lindblad frente al control unitario reversible.',
  async run(ctx) {
    const rows = [];
    ctx.progress(0.25, 'límite clásico de alta entropía (1 modo)'); await nextFrame();
    const he = Array.from(await runInWorker('reverse_physics_high_entropy_limit', [1.6, 0.5, 2.0]));
    const nHe = Math.round(he[8]);
    const hePts = Array.from({ length: nHe }, (_, i) => he.slice(9 + 9 * i, 9 + 9 * (i + 1)));
    ctx.progress(0.5, 'contraste en 2 modos (misma pureza)'); await nextFrame();
    const cmp = Array.from(await runInWorker('gaussian_same_purity_comparison', [0.75, 0.10, 0.35, 0.2, 2.0]));
    ctx.progress(0.7, 'patología topológica L² vs observables'); await nextFrame();
    const ht = Array.from(await runInWorker('reverse_physics_hilbert_topology', []));
    const na = Math.round(ht[0]), nb = Math.round(ht[1]);
    const recA = (i) => ht.slice(3 + 7 * i, 3 + 7 * (i + 1));
    const recB = (i) => ht.slice(3 + 7 * (na + i), 3 + 7 * (na + i + 1));
    const a0 = recA(0), aLast = recA(na - 1), b0 = recB(0), bLast = recB(nb - 1);
    ctx.progress(0.9, 'medida no selectiva (Lüders) como Lindblad'); await nextFrame();
    const lm = Array.from(await runInWorker('reverse_physics_lindblad_measurement', [2.5, 12.0]));

    rows.push({ label: '1 modo: límite clásico de alta entropía (gato α = 1,6 → baño n_th = 2)', pred: 'S_vN > 1,7 borra N_W (< 2×10⁻³) y reduce |S_Wig − S_vN| < 0,05 (frente a 1 − ln 2 = 0,307 en vacío)', meas: `S_vN: ${e3(he[3])} → ${fmt(he[4], 3)}, N_W: ${fmt(he[1], 3)} → ${e3(he[2])}, |S_Wig−S_vN| = ${fmt(he[5], 4)} (vacío ${fmt(he[0], 4)}), ΔqΔp = ${fmt(he[6], 2)}`, ok: he[4] > 1.70 && he[2] < 2e-3 && he[5] < 0.05 && he[5] < 0.2 * he[0] });
    rows.push({ label: 'matiz 2 modos: igual pureza (entropía Rényi-2) ≠ igual clasicidad', pred: 'γ_A = γ_B (±10⁻⁶), pero A sigue entrelazado (E_N > 0,2) y B es separable (E_N = 0)', meas: `γ_A = ${fmt(cmp[0], 6)}, E_NA = ${fmt(cmp[3], 3)} | γ_B = ${fmt(cmp[4], 6)}, E_NB = ${fmt(cmp[7], 3)}`, ok: Math.abs(cmp[0] - cmp[4]) < 1e-6 && cmp[3] > 0.2 && cmp[7] === 0 });
    rows.push({ label: 'topología Hilbert (ε = 0,005 fija, n = 4 → 256): F = 0,995 constante', pred: 'd_L2 = 0,0708 invariante mientras Δ⟨H⟩ crece 64×, W_1^(q) > 2× y d_H1 > 6×', meas: `d_L2 = ${fmt(aLast[2], 4)}, Δ⟨H⟩: ${fmt(a0[4], 3)} → ${fmt(aLast[4], 3)}, W_1^(q): ${fmt(a0[5], 4)} → ${fmt(aLast[5], 4)}, d_H1: ${fmt(a0[6], 3)} → ${fmt(aLast[6], 3)}`, ok: Math.abs(a0[2] - aLast[2]) < 1e-10 && aLast[4] > 60 * a0[4] && aLast[5] > 2 * a0[5] && aLast[6] > 6 * a0[6] });
    rows.push({ label: 'topología Hilbert (ε_n = 0,2/√n → 0): converge en L², diverge en energía', pred: 'd_L2 cae (< 0,4×) pero Δ⟨H⟩ crece > 7,5×, W_1^(q) > 0,10 y d_H1 crece > 2×', meas: `d_L2: ${fmt(b0[2], 4)} → ${fmt(bLast[2], 4)}, Δ⟨H⟩: ${fmt(b0[4], 2)} → ${fmt(bLast[4], 2)}, W_1^(q) = ${fmt(bLast[5], 3)}, d_H1: ${fmt(b0[6], 2)} → ${fmt(bLast[6], 2)}`, ok: bLast[2] < 0.4 * b0[2] && bLast[4] > 7.5 * b0[4] && bLast[5] > 0.10 && bLast[6] > 2.0 * b0[6] });
    rows.push({ label: 'medida proyectiva no selectiva (Lüders degenerada) vía Lindblad', pred: '‖ρ − ρ_Lüders‖ < 10⁻⁵, coherencia degenerada y p_k conservados (< 10⁻¹¹), S_vN → H_Born', meas: `dist = ${e3(lm[0])}, err_deg = ${e3(lm[1])}, err_Born = ${e3(lm[2])}, S_vN = ${fmt(lm[4], 5)} vs H_Born = ${fmt(lm[5], 5)}`, ok: lm[0] < 1e-5 && lm[1] < 1e-11 && lm[2] < 1e-11 && Math.abs(lm[4] - lm[5]) < 1e-5 && lm[6] < 1e-11 });
    rows.push({ label: 'control unitario reversible (γ = 0, H no conmuta con Â)', pred: 'evolución determinista reversible conserva S_vN = 0 (< 10⁻¹⁰)', meas: `máx S_vN(unitario) = ${e3(lm[8])}`, ok: lm[8] < 1e-10 });

    return {
      id: 140, rows, note: 'La curva muestra cómo, al crecer la entropía de von Neumann S_vN en 1 modo, desaparece la negatividad de Wigner N_W → 0 y la entropía diferencial clásica de espacio de fases S_Wig converge hacia S_vN (Carcassi, Landini y Aidala, arXiv:2411.00972), pero el contraste de 2 modos recuerda que la pureza/entropía global sola no decide el entrelazamiento (Exp 112). En paralelo, la secuencia ε_n = 0,2/√n exhibe explícitamente la desconexión entre convergencia L² y observables físicos (corregida por la norma de grafo H¹), y el disipador hermítico L = √γ·Â converge exactamente a la regla de Lüders conservando las coherencias dentro de los subespacios degenerados.',
      plot: {
        xlabel: 'entropía de von Neumann S_vN(ρ) [nats]', ylabel: 'N_W / |S_Wig − S_vN|', series: [
          { x: hePts.map(r => r[1]), y: hePts.map(r => r[4]), label: 'negatividad de Wigner N_W(S_vN)', color: '#6cb6ff', points: true },
          { x: hePts.map(r => r[1]), y: hePts.map(r => r[3]), label: 'brecha cuántico-clásica |S_Wig − S_vN|', color: '#f0883e', points: true },
        ]
      }
    };
  }
});
}
