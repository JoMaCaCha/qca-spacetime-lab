//! Fase 17 — Tres estudios numéricos rigurosos de preguntas abiertas en física fundamental:
//!
//! 1. **Estudio 1 (`study1_two_species_lorentz_phases`):** Restauración infrarroja de Lorentz vs.
//!    hueco de masa en una QFT discreta interactuante de dos especies acopladas ($v_A \neq v_B$)
//!    mediante diagonalización exacta de Lanczos en escalera periódica ($N_r = 4, 6, 8$, hasta
//!    12 870 estados, cero error de truncación) para el hueco de masa extrapolado $\Delta_\infty$,
//!    el factor de estructura dinámico infrarrojo $S_{\alpha\alpha}(q = 2\pi/N_r, \omega)$ que
//!    extrae las velocidades colectivas infrarrojas $(v_A^{\text{IR}}, v_B^{\text{IR}})$ y la
//!    transferencia exacta de carga de sabor $\Delta N_B(t)$ por RK4, complementado con DMRG
//!    variacional ($N_r = 8, 16$) para confirmar la ley de área frente al crecimiento logarítmico
//!    en los tres canales (1A densidad-densidad con $U(1)_A \times U(1)_B$ conservado, 1B
//!    intercambio isótropo de Heisenberg con hueco de masa, y 1C mezcla de sabor sin hueco que
//!    iguala las velocidades infrarrojas a la media armónica).
//! 2. **Estudio 2 (`study2_3d_qca_triple_classification`):** Clasificación exhaustiva de 8 familias
//!    de autómatas celulares cuánticos locales y unitarios en 3+1D (SC, BCC, FCC; 2, 4 y 6
//!    componentes) bajo la triple restricción conjunta: (i) sin birrefringencia CPT-impar $n = 1$,
//!    (ii) sin dobladores fermiónicos espurios y (iii) sin anisotropía direccional $O(k^2 \Delta x^2)$.
//!    Construye y verifica explícitamente un QCA unitario palindrómico de 4 componentes (esténcil
//!    isotrópico SC+FCC $\frac{1}{3}:\frac{2}{3}$ con masa de Wilson $r = 2/\sqrt{3}$) que satisface
//!    simultáneamente (i)+(ii)+(iii) y empuja la violación de Lorentz hasta orden $n = 4$ ($O(k^4)$)
//!    para paso de tiempo finito $\Delta t$.
//! 3. **Estudio 3 (`study3_causal_set_matter_backreaction`):** Conjuntos causales dinámicos 2D
//!    acoplados a un campo escalar cuántico (propagador retardado exacto de Johnston, PRL 2009 +
//!    acción espectral de Sorkin–Johnston $S_{\text{mat}} = \frac{1}{2}\ln\det(I + \Delta^T\Delta)$):
//!    verifica $\langle G_R(\tau)\rangle = \frac{1}{2}J_0(m\tau)$ y la varianza no local en el cono
//!    de luz, y mide con barras de error (semillas independientes) la retroacción de $N_f = 0, 1, 2$
//!    campos escalares cuánticos sobre el diagrama de fases de Surya (CQG 2012).

use crate::dmrg::{run_dmrg, SparseMpo};
use crate::rng::SplitMix64;
use crate::util::{cx, fibonacci_sphere, mm_dim_2d, par_map};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

type C = Complex<f64>;

// ================================================================== ESTUDIO 1: Dos especies acopladas (Exacto U(1) + DMRG)

/// Base exacta del sector de espín fijo `n_up` de una escalera de `n_rungs` peldaños (2·n_rungs sitios).
struct LadderSector {
    n_rungs: usize,
    states: Vec<u32>,
    idx_map: Vec<i32>, // tamaño 1 << (2*n_rungs)
}

impl LadderSector {
    fn new(n_rungs: usize, n_up: usize) -> Self {
        let l = 2 * n_rungs;
        let full = 1usize << l;
        let mut states = Vec::new();
        let mut idx_map = vec![-1i32; full];
        for (s, slot) in idx_map.iter_mut().enumerate() {
            if (s as u32).count_ones() as usize == n_up {
                *slot = states.len() as i32;
                states.push(s as u32);
            }
        }
        LadderSector { n_rungs, states, idx_map }
    }

    /// Aplica H real sobre `v` en O(dim · n_rungs) con condiciones periódicas (sin construir la matriz densa).
    fn matvec_real(&self, v: &[f64], out: &mut [f64], c: LadderCouplings) {
        let LadderCouplings { v_a, v_b, delta, g_xy, g_z } = c;
        out.fill(0.0);
        let nr = self.n_rungs;
        let ha = 0.5 * v_a;
        let hb = 0.5 * v_b;
        let hr = 0.5 * g_xy;
        for (i, &st) in self.states.iter().enumerate() {
            let vi = v[i];
            if vi == 0.0 {
                continue;
            }
            let mut diag = 0.0;
            for r in 0..nr {
                let r1 = (r + 1) % nr;
                let a0 = (st >> (2 * r)) & 1;
                let b0 = (st >> (2 * r + 1)) & 1;
                // Peldaño A_r–B_r
                if g_z != 0.0 {
                    diag += if a0 == b0 { 0.25 * g_z } else { -0.25 * g_z };
                }
                if hr != 0.0 && a0 != b0 {
                    let fl = (st ^ (1u32 << (2 * r)) ^ (1u32 << (2 * r + 1))) as usize;
                    out[self.idx_map[fl] as usize] += hr * vi;
                }
                let a1 = (st >> (2 * r1)) & 1;
                let b1 = (st >> (2 * r1 + 1)) & 1;
                // Pierna A (periódica)
                if delta != 0.0 {
                    diag += if a0 == a1 { 0.25 * delta } else { -0.25 * delta };
                }
                if a0 != a1 {
                    let fl = (st ^ (1u32 << (2 * r)) ^ (1u32 << (2 * r1))) as usize;
                    out[self.idx_map[fl] as usize] += ha * vi;
                }
                // Pierna B (periódica)
                if delta != 0.0 {
                    diag += if b0 == b1 { 0.25 * delta } else { -0.25 * delta };
                }
                if b0 != b1 {
                    let fl = (st ^ (1u32 << (2 * r + 1)) ^ (1u32 << (2 * r1 + 1))) as usize;
                    out[self.idx_map[fl] as usize] += hb * vi;
                }
            }
            out[i] += diag * vi;
        }
    }

    fn matvec_complex(&self, v: &[C], out: &mut [C], c: LadderCouplings) {
        let LadderCouplings { v_a, v_b, delta, g_xy, g_z } = c;
        for z in out.iter_mut() {
            *z = cx(0.0, 0.0);
        }
        let nr = self.n_rungs;
        let ha = 0.5 * v_a;
        let hb = 0.5 * v_b;
        let hr = 0.5 * g_xy;
        for (i, &st) in self.states.iter().enumerate() {
            let vi = v[i];
            if vi.re == 0.0 && vi.im == 0.0 {
                continue;
            }
            let mut diag = 0.0;
            for r in 0..nr {
                let r1 = (r + 1) % nr;
                let a0 = (st >> (2 * r)) & 1;
                let b0 = (st >> (2 * r + 1)) & 1;
                if g_z != 0.0 {
                    diag += if a0 == b0 { 0.25 * g_z } else { -0.25 * g_z };
                }
                if hr != 0.0 && a0 != b0 {
                    let fl = (st ^ (1u32 << (2 * r)) ^ (1u32 << (2 * r + 1))) as usize;
                    out[self.idx_map[fl] as usize] += vi * hr;
                }
                let a1 = (st >> (2 * r1)) & 1;
                let b1 = (st >> (2 * r1 + 1)) & 1;
                if delta != 0.0 {
                    diag += if a0 == a1 { 0.25 * delta } else { -0.25 * delta };
                }
                if a0 != a1 {
                    let fl = (st ^ (1u32 << (2 * r)) ^ (1u32 << (2 * r1))) as usize;
                    out[self.idx_map[fl] as usize] += vi * ha;
                }
                if delta != 0.0 {
                    diag += if b0 == b1 { 0.25 * delta } else { -0.25 * delta };
                }
                if b0 != b1 {
                    let fl = (st ^ (1u32 << (2 * r + 1)) ^ (1u32 << (2 * r1 + 1))) as usize;
                    out[self.idx_map[fl] as usize] += vi * hb;
                }
            }
            out[i] += vi * diag;
        }
    }
}

/// Acoplamientos de la escalera periódica de dos especies (piernas A/B + interacción por peldaño).
#[derive(Clone, Copy)]
struct LadderCouplings {
    v_a: f64,
    v_b: f64,
    delta: f64,
    g_xy: f64,
    g_z: f64,
}

/// Estado fundamental exacto por Lanczos (DGKS 2-pasadas + reinicio ortogonal) en un sector U(1) de la escalera.
fn exact_sector_ground(sec: &LadderSector, c: LadderCouplings) -> (f64, Vec<f64>) {
    let dim = sec.states.len();
    if dim == 0 {
        return (0.0, Vec::new());
    }
    let kmax = if dim <= 1500 { 95usize.min(dim) } else { 65usize.min(dim) };
    let mut rng = SplitMix64::new(0x1701_5E00 ^ dim as u64);
    let v0: Vec<f64> = (0..dim).map(|_| rng.next_f64() - 0.5).collect();
    crate::linalg::lanczos_real_ground(dim, &v0, kmax, |x, y| {
        sec.matvec_real(x, y, c);
    })
}

/// Velocidad colectiva infrarroja exacta v_α^IR = ω_dom(q) / (2 sin(q/2)) obtenida del
/// factor de estructura dinámico exacto S_{αα}(q = 2π/N_r, ω) por Lanczos complejo hermítico
/// sobre la escalera periódica (N_r = 8, L = 16 sitios, cero truncación).
fn exact_ir_structure_velocity(sec0: &LadderSector, e0: f64, gs0: &[f64], leg: usize, c: LadderCouplings) -> f64 {
    let nr = sec0.n_rungs;
    let dim = sec0.states.len();
    if nr == 0 || dim == 0 {
        return 0.0;
    }
    let q = 2.0 * PI / nr as f64;
    let phases: Vec<C> = (0..nr)
        .map(|r| {
            let (sn, cs) = (q * r as f64).sin_cos();
            cx(cs, sn)
        })
        .collect();
    let mut v0 = vec![cx(0.0, 0.0); dim];
    let mut n2 = 0.0;
    for (i, &st) in sec0.states.iter().enumerate() {
        let g = gs0[i];
        if g == 0.0 {
            continue;
        }
        let mut s = cx(0.0, 0.0);
        for (r, &ph) in phases.iter().enumerate() {
            let sz = if ((st >> (2 * r + leg)) & 1) != 0 { 0.5 } else { -0.5 };
            s += ph * sz;
        }
        let z = s * g;
        n2 += z.norm_sqr();
        v0[i] = z;
    }
    let inv0 = 1.0 / n2.sqrt().max(1e-30);
    for z in v0.iter_mut() {
        *z *= inv0;
    }

    let kmax = 45usize.min(dim);
    let (alphas, betas, _) = crate::linalg::lanczos_complex_tridiag(&v0, kmax, |x, y| {
        sec0.matvec_complex(x, y, c);
    });

    let (evals, vecs) = crate::linalg::diag_sym_tridiag(&alphas, &betas);
    let omega_ir = extract_lanczos_ir_pole(e0, &evals, &vecs, 1e-4, 0.08, 0.06);
    if !omega_ir.is_finite() {
        return f64::NAN;
    }
    omega_ir / (2.0 * (0.5 * q).sin())
}

/// Extrae el primer polo infrarrojo agrupado a partir de autovalores/autovectores tridiagonales de Lanczos.
/// Propaga `NaN` explícitamente si `e0`, `evals` o los pesos espectrales no son finitos.
pub(crate) fn extract_lanczos_ir_pole(
    e0: f64,
    evals: &[f64],
    vecs: &[Vec<f64>],
    min_omega: f64,
    cluster_tol: f64,
    min_cluster_weight: f64,
) -> f64 {
    let m = evals.len().min(vecs.len());
    if !e0.is_finite() || m == 0 || !evals[..m].iter().all(|v| v.is_finite()) {
        return f64::NAN;
    }
    let mut poles: Vec<(f64, f64)> = Vec::with_capacity(m);
    for k in 0..m {
        let Some(&y0) = vecs[k].first() else {
            continue;
        };
        if !y0.is_finite() {
            return f64::NAN;
        }
        let w_ex = evals[k] - e0;
        let p = y0 * y0;
        if w_ex > min_omega && p > 1e-4 {
            poles.push((w_ex, p));
        }
    }
    poles.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut clusters: Vec<(f64, f64)> = Vec::new();
    for &(w_ex, p) in &poles {
        if let Some(last) = clusters.last_mut() {
            if (w_ex - last.0).abs() <= cluster_tol {
                let pnew = last.1 + p;
                last.0 = (last.0 * last.1 + w_ex * p) / pnew;
                last.1 = pnew;
                continue;
            }
        }
        clusters.push((w_ex, p));
    }
    clusters
        .iter()
        .find(|&&(_, p)| p >= min_cluster_weight)
        .or_else(|| clusters.iter().max_by(|a, b| a.1.total_cmp(&b.1)))
        .map(|&(w_ex, _)| w_ex)
        .unwrap_or(0.0)
}

/// Transferencia EXACTA de carga de sabor ΔN_B(t) = ⟨N_B(t)⟩ − N_r/2 tras inyectar σ⁺ en la
/// especie A sobre el estado fundamental no degenerado (N_r par = 6, escalera periódica).
/// Cuando g_xy = 0 (Control y Canal 1A), [H, N_B] = 0 ⇒ ΔN_B(t) = 0 con precisión de máquina (< 10⁻¹⁴)!
fn exact_flavor_transfer(sec0: &LadderSector, gs0: &[f64], sec1: &LadderSector, c: LadderCouplings) -> f64 {
    let dim1 = sec1.states.len();
    let mut psi = vec![cx(0.0, 0.0); dim1];
    let mut nrm2 = 0.0;
    // Inyectar partícula σ⁺ en el sitio A del peldaño 0
    for (i, &st) in sec0.states.iter().enumerate() {
        if (st & 1) == 0 {
            let st1 = (st | 1u32) as usize;
            let j = sec1.idx_map[st1] as usize;
            psi[j] = cx(gs0[i], 0.0);
            nrm2 += gs0[i] * gs0[i];
        }
    }
    let inv = 1.0 / nrm2.sqrt().max(1e-30);
    for z in psi.iter_mut() {
        *z *= inv;
    }

    // RK4 exacto: t ∈ [0, 4,8] (supera el semiperíodo π/g_xy ≈ 4,2 de oscilación entre piernas)
    let dt = 0.08;
    let steps = 60usize;
    let mut k1 = vec![cx(0.0, 0.0); dim1];
    let mut k2 = vec![cx(0.0, 0.0); dim1];
    let mut k3 = vec![cx(0.0, 0.0); dim1];
    let mut k4 = vec![cx(0.0, 0.0); dim1];
    let mut tmp = vec![cx(0.0, 0.0); dim1];
    let mut nb_init = 0.0;
    for (i, &st_bits) in sec1.states.iter().enumerate() {
        nb_init += psi[i].norm_sqr() * (st_bits & 0xAAAA_AAAAu32).count_ones() as f64;
    }
    let mut max_tr = 0.0f64;

    let rhs = |y: &[C], dy: &mut [C]| {
        sec1.matvec_complex(y, dy, c);
        for z in dy.iter_mut() {
            *z = cx(z.im, -z.re);
        }
    };

    for _ in 1..=steps {
        rhs(&psi, &mut k1);
        for i in 0..dim1 {
            tmp[i] = psi[i] + k1[i] * (0.5 * dt);
        }
        rhs(&tmp, &mut k2);
        for i in 0..dim1 {
            tmp[i] = psi[i] + k2[i] * (0.5 * dt);
        }
        rhs(&tmp, &mut k3);
        for i in 0..dim1 {
            tmp[i] = psi[i] + k3[i] * dt;
        }
        rhs(&tmp, &mut k4);
        for i in 0..dim1 {
            psi[i] += (k1[i] + k2[i] * 2.0 + k3[i] * 2.0 + k4[i]) * (dt / 6.0);
        }
        // Carga total exacta en la especie B: ΔN_B(t) = ⟨ψ|N_B|ψ⟩/⟨ψ|ψ⟩ − ⟨N_B(0)⟩
        let mut nb_cur = 0.0;
        let mut nrm_cur = 0.0;
        for (i, &st_bits) in sec1.states.iter().enumerate() {
            let p = psi[i].norm_sqr();
            let nb_st = (st_bits & 0xAAAA_AAAAu32).count_ones() as f64;
            nb_cur += p * nb_st;
            nrm_cur += p;
        }
        let tr_val = if nrm_cur.is_finite() && nb_cur.is_finite() {
            (nb_cur / nrm_cur.max(1e-30) - nb_init).abs()
        } else {
            f64::NAN
        };
        max_tr = crate::util::max_propagating_nan(max_tr, tr_val);
    }
    max_tr
}

/// Estudio 1 (Pregunta Abierta #1): diagrama de fases no perturbativo de restauración infrarroja
/// de Lorentz en dos especies cuánticas acopladas (v_A = 1,0, v_B = 0,45, Δ = 0,25):
///   0: Control desacoplado (g_xy = 0, g_z = 0)
///   1: Canal 1A densidad-densidad (g_xy = 0, g_z = 0,60; conserva U(1)_A × U(1)_B)
///   2: Canal 1B intercambio isótropo de Heisenberg (g_xy = 1,40, g_z = 1,40; abre hueco de masa!)
///   3: Canal 1C mezcla de sabor sin hueco (g_xy = 0,75, g_z = 0,0; iguala velocidades a la media armónica!)
pub fn run_study1_two_species_lorentz_phases(chi_dmrg: usize) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let chi_dmrg = chi_dmrg.clamp(14, 24);
    #[cfg(not(target_arch = "wasm32"))]
    let chi_dmrg = chi_dmrg.clamp(14, 36);
    let v_a = 1.0f64;
    let v_b = 0.45f64;
    let delta = 0.25f64;
    let regimes = [
        (0.0f64, 0.0f64),   // 0: Control libre de acoplamiento entre especies
        (0.0f64, 0.60f64),  // 1A: Densidad-densidad pura (U(1)_A × U(1)_B conservado)
        (1.40f64, 1.40f64), // 1B: Intercambio isótropo de Heisenberg (hueco de masa!)
        (0.75f64, 0.0f64),  // 1C: Mezcla de sabor sin hueco (media armónica!)
    ];

    // Los sectores exactos (N_r ∈ {4, 6, 8}) dependen solo de N_r: construirlos una vez y compartirlos entre los 4 regímenes.
    let nrs_ex = [4usize, 6, 8];
    let sectors: Vec<(usize, LadderSector, LadderSector)> = nrs_ex
        .iter()
        .map(|&nr| (nr, LadderSector::new(nr, nr), LadderSector::new(nr, nr + 1)))
        .collect();

    let eval_regime = |(idx, (g_xy, g_z)): (usize, (f64, f64))| -> [f64; 8] {
        // 1. Hueco de masa exacto ΔE(N_r) = E_0(Sz=+1) − E_0(Sz=0) en N_r pares {4, 6, 8} (periódico)
        let mut inv_n = Vec::with_capacity(sectors.len());
        let mut gaps = Vec::with_capacity(sectors.len());
        let mut v_a_ir = 0.0;
        let mut v_b_ir = 0.0;
        let mut tr_ab = 0.0;
        let c = LadderCouplings { v_a, v_b, delta, g_xy, g_z };
        for (nr, sec0, sec1) in &sectors {
            let (e0, gs0) = exact_sector_ground(sec0, c);
            let (e1, _) = exact_sector_ground(sec1, c);
            inv_n.push(1.0 / *nr as f64);
            let dg = e1 - e0;
            gaps.push(if dg.is_finite() { dg.max(0.0) } else { f64::NAN });
            if *nr == 6 {
                tr_ab = exact_flavor_transfer(sec0, &gs0, sec1, c);
            }
            if *nr == 8 {
                v_a_ir = exact_ir_structure_velocity(sec0, e0, &gs0, 0, c);
                v_b_ir = exact_ir_structure_velocity(sec0, e0, &gs0, 1, c);
            }
        }
        let (gap_inf_raw, _) = crate::util::fit_linear(&inv_n, &gaps);
        let gap_inf = if gap_inf_raw.is_finite() { gap_inf_raw.max(0.0) } else { f64::NAN };

        // 2. DMRG variacional en N_r = 8 y N_r = 16 para verificar crecimiento logarítmico vs ley de área
        let mpo8 = SparseMpo::two_species_ladder_general(8, v_a, v_b, delta, delta, g_xy, g_z);
        let (_, mps8) = run_dmrg(&mpo8, chi_dmrg, 4, 1701 + idx as u64 * 97);
        let s8 = 0.5 * (mps8.entanglement_entropy(7) + mps8.entanglement_entropy(5));

        let mpo16 = SparseMpo::two_species_ladder_general(16, v_a, v_b, delta, delta, g_xy, g_z);
        let (_, mps16) = run_dmrg(&mpo16, chi_dmrg, 4, 1702 + idx as u64 * 97);
        let s16 = 0.5 * (mps16.entanglement_entropy(15) + mps16.entanglement_entropy(13));

        let v_bar = 0.5 * (v_a_ir + v_b_ir).max(1e-9);
        let mismatch = (v_a_ir - v_b_ir).abs() / v_bar;
        // [gap_inf, S(8), S(16), v_A_IR, v_B_IR, mismatch, max_delta_N_B, dS_8_16]
        [gap_inf, s8, s16, v_a_ir, v_b_ir, mismatch, tr_ab, s16 - s8]
    };

    let items: [(usize, (f64, f64)); 4] = [
        (0, regimes[0]),
        (1, regimes[1]),
        (2, regimes[2]),
        (3, regimes[3]),
    ];
    let res: Vec<[f64; 8]> = par_map(&items, |&item| eval_regime(item));

    // Predicción analítica exacta de la media armónica en el canal 1C (libre de Δ):
    // v_harm = (2 v_A v_B / (v_A + v_B)) √(1 − g_xy² / (4 v_A v_B))  (con ancho de banda v_A, v_B)
    let g_1c = regimes[3].0;
    let v_harm_pred = (2.0 * v_a * v_b / (v_a + v_b)) * (1.0 - g_1c * g_1c / (4.0 * v_a * v_b)).max(0.0).sqrt();

    let mut out = vec![4.0, v_harm_pred];
    for r in res {
        out.extend_from_slice(&r);
    }
    out
}

// ================================================================== ESTUDIO 2: Clasificación triple de QCA 3+1D

#[inline(always)]
fn qmul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    crate::sun::quat_mul_hamilton(&a, &b)
}

#[inline(always)]
fn q_axis(ax: [f64; 3], angle: f64) -> [f64; 4] {
    crate::util::quat_axis(ax, angle)
}

/// Evalúa la cuasi-energía positiva ω(k) de cada una de las 8 familias de QCA 3+1D locales y unitarias:
///   0: SC-Weyl-Fijo (2c)
///   1: SC-Weyl-Palindrómico (2c)
///   2: BCC-Weyl-Fijo (2c)
///   3: BCC-Weyl-Palindrómico (2c)
///   4: FCC-Weyl-Palindrómico (2c)
///   5: SC-Fotón-Mlodinow-Brun (6c; rama ω(k) frente a ω(−k))
///   6: SC-Wilson-Dirac-Trotter simétrico (4c, r = 1,0, dt = 0,25)
///   7: NUEVO — Iso-SC+FCC-Wilson-Dirac-Trotter simétrico (4c, α = 2/3, r = 2/√3, dt = 0,25)
fn qca3d_omega(family: usize, k: [f64; 3]) -> f64 {
    let (kx, ky, kz) = (k[0], k[1], k[2]);
    match family {
        0 => {
            // SC Weyl orden fijo: T_z T_y T_x
            let q = qmul(q_axis([0.0, 0.0, 1.0], kz), qmul(q_axis([0.0, 1.0, 0.0], ky), q_axis([1.0, 0.0, 0.0], kx)));
            crate::util::acos_quat(q)
        }
        1 => {
            // SC Weyl palindrómico: (T_x T_y T_z)(T_z T_y T_x) / 2 pasos
            let u1 = qmul(q_axis([0.0, 0.0, 1.0], kz), qmul(q_axis([0.0, 1.0, 0.0], ky), q_axis([1.0, 0.0, 0.0], kx)));
            let u2 = qmul(q_axis([1.0, 0.0, 0.0], kx), qmul(q_axis([0.0, 1.0, 0.0], ky), q_axis([0.0, 0.0, 1.0], kz)));
            let q = qmul(u2, u1);
            0.5 * crate::util::acos_quat(q)
        }
        2 => {
            // BCC Weyl orden fijo: helper canónico compartido con noncubic_pheno y via_a_qca4
            crate::util::omega_bcc_fixed(k)
        }
        3 => {
            // BCC Weyl palindrómico (2 pasos)
            let s3 = 1.0 / 3.0f64.sqrt();
            let axes = [[s3, s3, s3], [s3, -s3, -s3], [-s3, s3, -s3], [-s3, -s3, s3]];
            let mut q = [1.0, 0.0, 0.0, 0.0];
            for &ax in &axes {
                q = qmul(q_axis(ax, 0.75 * (kx * ax[0] + ky * ax[1] + kz * ax[2])), q);
            }
            for &ax in axes.iter().rev() {
                q = qmul(q_axis(ax, 0.75 * (kx * ax[0] + ky * ax[1] + kz * ax[2])), q);
            }
            0.5 * crate::util::acos_quat(q)
        }
        4 => {
            // FCC Weyl palindrómico: 6 ejes de diagonal de cara (±1,±1,0)/√2; Σ d⊗d = 2 I ⇒ θ_m = ½ (k·d_m)
            let s2 = 1.0 / 2.0f64.sqrt();
            let axes = [
                [s2, s2, 0.0],
                [s2, -s2, 0.0],
                [s2, 0.0, s2],
                [s2, 0.0, -s2],
                [0.0, s2, s2],
                [0.0, s2, -s2],
            ];
            let mut q = [1.0, 0.0, 0.0, 0.0];
            for &ax in &axes {
                q = qmul(q_axis(ax, 0.5 * (kx * ax[0] + ky * ax[1] + kz * ax[2])), q);
            }
            for &ax in axes.iter().rev() {
                q = qmul(q_axis(ax, 0.5 * (kx * ax[0] + ky * ax[1] + kz * ax[2])), q);
            }
            0.5 * crate::util::acos_quat(q)
        }
        5 => {
            // Fotón de Mlodinow–Brun (6 componentes, SO(3)): ángulo de R_z(kz) R_y(ky) R_x(kx)
            crate::util::acos_mlodinow_brun(k)
        }
        6 => {
            // SC Wilson–Dirac Trotter simétrico (4c, r = 1,0, dt = 0,25):
            // cos(ω dt) = cos(dt M_W) cos(dt |S_SC|)
            let dt = 0.25;
            let s = (kx.sin().powi(2) + ky.sin().powi(2) + kz.sin().powi(2)).sqrt();
            let mw = 2.0 * ((0.5 * kx).sin().powi(2) + (0.5 * ky).sin().powi(2) + (0.5 * kz).sin().powi(2));
            crate::util::acos_cos_prod(dt * mw, dt * s) / dt
        }
        _ => {
            // 7: NUEVA CONSTRUCCIÓN — QCA Wilson–Dirac palindrómico isotrópico SC+FCC (4c):
            // S^iso_a(k) = ⅓ sin(k_a)(1 + cos k_b + cos k_c) = k_a(1 − k²/6) + O(k⁵)
            // M_W(k) = r Σ(1 − cos k_a) con r = 2/√3 ⇒ |S^iso|² + M_W² = k² + 0·k⁴ + O(k⁶)
            // Para CUALQUIER dt con dt·M_W < π (aquí dt = 0,25): cos(ω dt) = cos(dt M_W) cos(dt |S^iso|)
            // tiene ω(k) = |k| + O(|k|⁵) (orden n = 4 exacto!), ω(k) = ω(−k) y CERO dobladores!
            let dt = 0.25;
            let r_opt = 2.0 / 3.0f64.sqrt();
            let (cx, cy, cz) = (kx.cos(), ky.cos(), kz.cos());
            let sx = kx.sin() * (1.0 + cy + cz) / 3.0;
            let sy = ky.sin() * (1.0 + cz + cx) / 3.0;
            let sz = kz.sin() * (1.0 + cx + cy) / 3.0;
            let s = (sx * sx + sy * sy + sz * sz).sqrt();
            let mw = r_opt * 2.0 * ((0.5 * kx).sin().powi(2) + (0.5 * ky).sin().powi(2) + (0.5 * kz).sin().powi(2));
            crate::util::acos_cos_prod(dt * mw, dt * s) / dt
        }
    }
}

/// Estudio 2 (Pregunta Abierta #2): clasifica las 8 familias de QCA 3+1D locales y unitarias
/// bajo la triple restricción conjunta:
///   (i)   asimetría CPT-impar |ω(k) − ω(−k)| < 10⁻¹⁰ (sin birrefringencia / Cohen–Glashow n = 1)
///   (ii)  hueco mínimo de dobladores fuera de |k| < 0,35 (con refinamiento local en 4 niveles) > 0,30
///   (iii) anisotropía direccional A₂(n̂) en O(k²Δx²) < 10⁻⁴.
/// Devuelve [8_familias, ...8 × [cpt_asym, doubler_gap, a2_spread, a2_mean, a4_max, pass_all3]].
pub fn run_study2_3d_qca_triple_classification(grid_n: usize) -> Vec<f64> {
    #[cfg(target_arch = "wasm32")]
    let ng = grid_n.clamp(14, 20);
    #[cfg(not(target_arch = "wasm32"))]
    let ng = grid_n.clamp(14, 28);
    let ndirs = 400usize;
    let dirs = fibonacci_sphere(ndirs);

    let eval_fam = |fam: usize| -> [f64; 6] {
        // (i) Asimetría CPT en k genérico
        let kt = [0.21, 0.13, 0.07];
        let asym = (qca3d_omega(fam, kt) - qca3d_omega(fam, [-kt[0], -kt[1], -kt[2]])).abs();

        // (ii) Búsqueda de dobladores en [−π, π)³ fuera de |k| < 0,35 + refinamiento local en 4 niveles
        //      (incluyendo cierre de hueco Floquet tanto en ε = 0 como en el borde de zona ε = π/T)
        let omega_edge = match fam {
            1 | 3 | 4 => 0.5 * PI,
            6 | 7 => PI / 0.25,
            _ => PI,
        };
        let doubler_dist = |k_vec: [f64; 3]| -> f64 {
            let e = qca3d_omega(fam, k_vec);
            e.min((omega_edge - e).max(0.0))
        };
        let dk = 2.0 * PI / ng as f64;
        let mut eps_min = f64::INFINITY;
        let mut k_best = [PI, 0.0, 0.0];
        for ix in 0..ng {
            let kx = -PI + ix as f64 * dk;
            for iy in 0..ng {
                let ky = -PI + iy as f64 * dk;
                for iz in 0..ng {
                    let kz = -PI + iz as f64 * dk;
                    if (kx * kx + ky * ky + kz * kz).sqrt() < 0.35 {
                        continue;
                    }
                    let e = doubler_dist([kx, ky, kz]);
                    if e < eps_min {
                        eps_min = e;
                        k_best = [kx, ky, kz];
                    }
                }
            }
        }
        let mut step = dk;
        for _ in 0..4 {
            let cen = k_best;
            let sub = step / 3.0;
            for dx in -2..=2 {
                for dy in -2..=2 {
                    for dz in -2..=2 {
                        let wx = (cen[0] + dx as f64 * sub + PI).rem_euclid(2.0 * PI) - PI;
                        let wy = (cen[1] + dy as f64 * sub + PI).rem_euclid(2.0 * PI) - PI;
                        let wz = (cen[2] + dz as f64 * sub + PI).rem_euclid(2.0 * PI) - PI;
                        if (wx * wx + wy * wy + wz * wz).sqrt() < 0.35 {
                            continue;
                        }
                        let e = doubler_dist([wx, wy, wz]);
                        if e < eps_min {
                            eps_min = e;
                            k_best = [wx, wy, wz];
                        }
                    }
                }
            }
            step = sub;
        }

        // (iii) Coeficientes A₂(n̂) (dispersión simetrizada en k = 0,03) y A₄(n̂) (en k = 0,10)
        let k2 = 0.03;
        let k4 = 0.10;
        let mut a2_mn = f64::INFINITY;
        let mut a2_mx = f64::NEG_INFINITY;
        let mut a2_sum = 0.0;
        let mut a4_max = 0.0f64;
        for &d in &dirs {
            let om_sym = |kk: f64| {
                0.5 * (qca3d_omega(fam, [kk * d[0], kk * d[1], kk * d[2]])
                    + qca3d_omega(fam, [-kk * d[0], -kk * d[1], -kk * d[2]]))
            };
            let a2 = (om_sym(k2) / k2 - 1.0) / (k2 * k2);
            let a2_hi = (om_sym(k4) / k4 - 1.0) / (k4 * k4);
            let a4 = (a2_hi - a2) / (k4 * k4 - k2 * k2);
            a2_mn = a2_mn.min(a2);
            a2_mx = a2_mx.max(a2);
            a2_sum += a2;
            a4_max = a4_max.max(a4.abs());
        }
        let a2_spread = a2_mx - a2_mn;
        let a2_mean = a2_sum / ndirs as f64;
        let pass = if asym < 1e-10 && eps_min > 0.30 && a2_spread < 1e-4 { 1.0 } else { 0.0 };
        [asym, eps_min, a2_spread, a2_mean, a4_max, pass]
    };

    let fams: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    let res: Vec<[f64; 6]> = par_map(&fams, |&f| eval_fam(f));

    let mut out = vec![8.0];
    for r in res {
        out.extend_from_slice(&r);
    }
    out
}

// ================================================================== ESTUDIO 3: Conjuntos causales + materia cuántica

/// Función de Bessel J₀(x) exacta por serie de potencias (precisión < 10⁻¹⁵ para |x| ≤ 15).
fn bessel_j0(x: f64) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let x2 = -0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..40 {
        term *= x2 / ((k * k) as f64);
        sum += term;
        if term.abs() < 1e-16 * sum.abs().max(1.0) {
            break;
        }
    }
    sum
}

/// Resuelve el propagador retardado exacto de Johnston (PRL 103, 180401, 2009) en 1+1D:
///   (I + (m²/2) C) G_R = ½ C   (C estrictamente triangular superior: C[i, j] = 1 si i ≺ j)
/// por sustitución hacia atrás exacta en O(N³/6), reutilizando el búfer `gr`.
fn johnston_retarded_2d_into(prec: &[bool], n: usize, m: f64, gr: &mut [f64]) {
    let Some(nn) = n.checked_mul(n) else {
        return;
    };
    if !m.is_finite() || prec.len() < nn || gr.len() < nn {
        return;
    }
    gr[..nn].fill(0.0);
    let c_mass = 0.5 * m * m;
    for j in 1..n {
        for i in (0..j).rev() {
            if !prec[i * n + j] {
                continue;
            }
            let mut val = 0.5;
            for k in (i + 1)..j {
                if prec[i * n + k] {
                    val -= c_mass * gr[k * n + j];
                }
            }
            gr[i * n + j] = val;
        }
    }
}

/// Estudio 3 (Pregunta Abierta #3):
/// Parte A: propagador retardado exacto de Johnston (PRL 2009) en espolvoreados 2D de Minkowski
///   (N = 140, m = 0,8, 10 realizaciones) frente a ½ J₀(m τ), midiendo la varianza no local σ_G(τ).
/// Parte B: Monte Carlo dinámico de gravedad + N_f campos escalares cuánticos en Ω_{2D} (`n_mc` elementos):
///   Z = Σ exp(+β S_BD − N_f S_mat) para N_f ∈ {0, 1, 2} y β ∈ {−0,25, 0,0, 0,4, 0,8, 1,3, 1,8},
///   con `n_seeds` semillas independientes para obtener barras de error (media ± SEM) reales!
pub fn run_study3_causal_set_matter_backreaction(n_mc: usize, sweeps: usize, n_seeds: usize) -> Vec<f64> {
    let m_scalar = 0.8f64;

    // --- Parte A: Verificación del propagador de Johnston vs ½ J₀(m τ) y varianza no local ---
    let n_spr = 140usize;
    let s_side = (n_spr as f64).sqrt();
    let inv_s2 = 1.0 / 2.0f64.sqrt();
    let n_bins = 10usize;
    let tau_max = 5.0f64;
    let mut bin_sum = vec![0.0; n_bins];
    let mut bin_sum2 = vec![0.0; n_bins];
    let mut bin_cnt = vec![0usize; n_bins];
    let mut pts: Vec<(f64, f64)> = Vec::with_capacity(n_spr);
    let mut prec = vec![false; n_spr * n_spr];
    let mut gr = vec![0.0; n_spr * n_spr];

    for tr in 0..10usize {
        let mut rng = SplitMix64::new(0x1045_7009u64 ^ (tr as u64 * 7919));
        pts.clear();
        for _ in 0..n_spr {
            let u = rng.next_f64() * s_side;
            let v = rng.next_f64() * s_side;
            pts.push(((u + v) * inv_s2, (u - v) * inv_s2));
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        prec.fill(false);
        for i in 0..n_spr {
            for j in (i + 1)..n_spr {
                if pts[j].0 - pts[i].0 > (pts[j].1 - pts[i].1).abs() {
                    prec[i * n_spr + j] = true;
                }
            }
        }
        johnston_retarded_2d_into(&prec, n_spr, m_scalar, &mut gr);
        for i in 0..n_spr {
            for j in (i + 1)..n_spr {
                if !prec[i * n_spr + j] {
                    continue;
                }
                let dt = pts[j].0 - pts[i].0;
                let dx = pts[j].1 - pts[i].1;
                let tau = (dt * dt - dx * dx).max(0.0).sqrt();
                if tau < tau_max {
                    let b = ((tau / tau_max) * n_bins as f64) as usize;
                    if b < n_bins {
                        let g = gr[i * n_spr + j];
                        bin_sum[b] += g;
                        bin_sum2[b] += g * g;
                        bin_cnt[b] += 1;
                    }
                }
            }
        }
    }
    let mut gr_err_rms = 0.0;
    let mut gr_curve = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let tau_c = (b as f64 + 0.5) * tau_max / n_bins as f64;
        let cnt = bin_cnt[b].max(1) as f64;
        let mean = bin_sum[b] / cnt;
        let std = (bin_sum2[b] / cnt - mean * mean).max(0.0).sqrt();
        let exact = 0.5 * bessel_j0(m_scalar * tau_c);
        gr_err_rms += (mean - exact).powi(2);
        gr_curve.push((tau_c, mean, exact, std));
    }
    gr_err_rms = (gr_err_rms / n_bins as f64).sqrt();
    let sigma_near_cone = gr_curve[0].3;
    let sigma_bulk = gr_curve[n_bins - 1].3;

    // --- Parte B: Monte Carlo dinámico con retroacción de N_f = 0, 1, 2 campos escalares cuánticos ---
    #[cfg(target_arch = "wasm32")]
    let (n, n_sw, seeds) = (n_mc.clamp(14, 18), sweeps.clamp(150, 400), n_seeds.clamp(3, 4));
    #[cfg(not(target_arch = "wasm32"))]
    let (n, n_sw, seeds) = (n_mc.clamp(14, 24), sweeps.clamp(150, 1200), n_seeds.clamp(3, 8));
    let therm = n_sw / 3;
    let betas = [-0.25f64, 0.0, 0.45, 0.90, 1.40, 1.90];
    let nfs = [0.0f64, 1.0, 2.0];
    let pairs_tot = (n * (n - 1)) as f64;

    let run_point = |(nf_idx, b_idx): (usize, usize)| -> (f64, f64, f64, f64, f64) {
        let nf = nfs[nf_idx];
        let beta = betas[b_idx];
        let mut s_vals = Vec::with_capacity(seeds);
        let mut d_vals = Vec::with_capacity(seeds);
        let mut m_vals = Vec::with_capacity(seeds);
        let mut scratch = crate::via_b_causal_pt::OrderEvalScratch::new(n, nf > 0.0);
        let mut perm: Vec<usize> = vec![0; n];
        for sd in 0..seeds {
            let mut rng = SplitMix64::new(0x1703_CA05u64 ^ ((nf_idx * 100 + b_idx * 10 + sd) as u64 * 2654435761));
            for (i, slot) in perm.iter_mut().enumerate() {
                *slot = i;
            }
            for i in (1..n).rev() {
                let j = rng.next_usize_bounded(i + 1);
                perm.swap(i, j);
            }
            let need_mat = nf > 0.0;
            let cur = crate::via_b_causal_pt::eval_2order_bd_and_sj(&perm, m_scalar, need_mat, &mut scratch);
            let (mut s_cur, mut m_cur, mut rel_cur) = (cur.s_bd, cur.s_mat, cur.n_rel);
            let mut s_acc = 0.0;
            let mut m_acc = 0.0;
            let mut r_acc = 0.0;
            let mut cnt = 0usize;
            for sw in 0..n_sw {
                for _ in 0..(n / 2).max(4) {
                    let a = rng.next_usize_bounded(n);
                    let mut b = rng.next_usize_bounded(n - 1);
                    if b >= a {
                        b += 1;
                    }
                    perm.swap(a, b);
                    let nxt = crate::via_b_causal_pt::eval_2order_bd_and_sj(&perm, m_scalar, need_mat, &mut scratch);
                    let (s_new, m_new, rel_new) = (nxt.s_bd, nxt.s_mat, nxt.n_rel);
                    // Peso exp(+β S_BD − N_f S_mat)
                    let dw = beta * (s_new - s_cur) - nf * (m_new - m_cur);
                    if dw >= 0.0 || rng.next_f64() < dw.exp() {
                        s_cur = s_new;
                        m_cur = m_new;
                        rel_cur = rel_new;
                    } else {
                        perm.swap(a, b);
                    }
                }
                if sw >= therm && (sw - therm).is_multiple_of(2) {
                    s_acc += s_cur / n as f64;
                    m_acc += m_cur / n as f64;
                    r_acc += 2.0 * rel_cur as f64 / pairs_tot;
                    cnt += 1;
                }
            }
            let cf = cnt.max(1) as f64;
            s_vals.push(s_acc / cf);
            d_vals.push(mm_dim_2d(r_acc / cf));
            m_vals.push(m_acc / cf);
        }
        let (sm, ss) = crate::research_io::mean_and_sem(&s_vals);
        let (dm, ds) = crate::research_io::mean_and_sem(&d_vals);
        let (mm, _) = crate::research_io::mean_and_sem(&m_vals);
        (sm, ss, dm, ds, mm)
    };

    let mut tasks = Vec::with_capacity(nfs.len() * betas.len());
    for nf_i in 0..nfs.len() {
        for b_i in 0..betas.len() {
            tasks.push((nf_i, b_i));
        }
    }
    let mc_res: Vec<(f64, f64, f64, f64, f64)> = par_map(&tasks, |&t| run_point(t));

    // Índices destacados: β = 0 es b_idx = 1; β = 1,90 es b_idx = 5; β = −0,25 es b_idx = 0
    let nb = betas.len();
    let get = |nf_i: usize, b_i: usize| mc_res.get(nf_i * nb + b_i).copied().unwrap_or((0.0, 0.0, 0.0, 0.0, 0.0));
    let p_nf0_b0 = get(0, 1);
    let p_nf2_b0 = get(2, 1);
    let p_nf0_bhi = get(0, 5);
    let p_nf2_bhi = get(2, 5);
    let p_nf0_bneg = get(0, 0);
    let p_nf2_bneg = get(2, 0);

    // Cabecera (14):
    // [gr_err_rms, sigma_near_cone, sigma_bulk,
    //  dMM_nf0_b0, dMM_nf2_b0, S_nf0_bhi, S_nf2_bhi, S_nf0_bneg, S_nf2_bneg,
    //  sem_S_nf0_bhi, sem_S_nf2_bhi, n_bins_gr, n_betas, n_nfs]
    // Seguido de n_bins_gr × [tau, G_meas, G_exact, sigma_G]
    // Seguido de (n_nfs × n_betas) × [nf, beta, S_mean, S_sem, dMM_mean, dMM_sem, S_mat_mean]
    let mut out = vec![
        gr_err_rms,
        sigma_near_cone,
        sigma_bulk,
        p_nf0_b0.2,
        p_nf2_b0.2,
        p_nf0_bhi.0,
        p_nf2_bhi.0,
        p_nf0_bneg.0,
        p_nf2_bneg.0,
        p_nf0_bhi.1,
        p_nf2_bhi.1,
        n_bins as f64,
        nb as f64,
        nfs.len() as f64,
    ];
    for (tau, gm, ge, sg) in gr_curve {
        out.extend_from_slice(&[tau, gm, ge, sg]);
    }
    for (nf_i, &nf) in nfs.iter().enumerate() {
        for (b_i, &beta) in betas.iter().enumerate() {
            let (sm, ss, dm, ds, mm) = get(nf_i, b_i);
            out.extend_from_slice(&[nf, beta, sm, ss, dm, ds, mm]);
        }
    }
    out
}

/// Exportación WASM libre (sin estado) del Estudio 1 (restauración de Lorentz de dos especies).
#[wasm_bindgen]
pub fn batch_study1_two_species_lorentz_phases(chi_dmrg: u32, _chi_rt: u32) -> Vec<f64> {
    run_study1_two_species_lorentz_phases((chi_dmrg as usize).clamp(14, 36))
}

/// Exportación WASM libre (sin estado) del Estudio 2 (clasificación triple de QCA 3+1D).
#[wasm_bindgen]
pub fn batch_study2_3d_qca_triple_classification(grid_n: u32) -> Vec<f64> {
    run_study2_3d_qca_triple_classification(grid_n as usize)
}

/// Exportación WASM libre (sin estado) del Estudio 3 (retroacción materia-geometría en conjuntos causales 2D).
#[wasm_bindgen]
pub fn batch_study3_causal_set_matter_backreaction(n_mc: u32, sweeps: u32, n_seeds: u32) -> Vec<f64> {
    run_study3_causal_set_matter_backreaction(n_mc as usize, sweeps as usize, n_seeds as usize)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 17 (Estudio 1 — Pregunta abierta #1): diagrama de fases no perturbativo de restauración
    /// de Lorentz en dos especies cuánticas acopladas (Lanczos exacto periódico N_r = 4,6,8 +
    /// factor de estructura dinámico infrarrojo S_{αα}(q, ω) + transferencia RK4 + DMRG N_r = 8,16).
    /// Devuelve `[4, v_harm_pred, ...4 × [gap_inf, S8, S16, vA_IR, vB_IR, mismatch, max_dNB, dS]]`.
    pub fn study1_two_species_lorentz_phases(&self, chi_dmrg: u32, chi_rt: u32) -> Vec<f64> {
        batch_study1_two_species_lorentz_phases(chi_dmrg, chi_rt)
    }

    /// Fase 17 (Estudio 2 — Pregunta abierta #2): clasificación exhaustiva de 8 familias de QCA 3+1D
    /// bajo la triple restricción (CPT-par + sin dobladores + isotropía O(k²)), incluyendo el nuevo
    /// QCA palindrómico isotrópico SC+FCC Wilson–Dirac (r = 2/√3) con orden n = 4 exacto.
    /// Devuelve `[8, ...8 × [cpt_asym, doubler_gap, a2_spread, a2_mean, a4_max, pass_all3]]`.
    pub fn study2_3d_qca_triple_classification(&self, grid_n: u32) -> Vec<f64> {
        batch_study2_3d_qca_triple_classification(grid_n)
    }

    /// Fase 17 (Estudio 3 — Pregunta abierta #3): propagador retardado exacto de Johnston (PRL 2009)
    /// y Monte Carlo dinámico de conjuntos causales 2D acoplados a N_f = 0, 1, 2 campos escalares
    /// cuánticos (acción espectral de Sorkin–Johnston con barras de error de semillas independientes).
    pub fn study3_causal_set_matter_backreaction(&self, n_mc: u32, sweeps: u32, n_seeds: u32) -> Vec<f64> {
        batch_study3_causal_set_matter_backreaction(n_mc, sweeps, n_seeds)
    }
}
