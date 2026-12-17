//! Contraste con la física real (§2.30): la cinemática de las caminatas a escala de Planck.
//!
//! - Para cada caminata sin masa, |v_g| − 1 = A₁(n̂)·kΔx + A₂(n̂)·(kΔx)² + … en 2000 direcciones de
//!   Fibonacci (ajuste en kΔx = 0,01–0,04), y la asimetría ω(k) − ω(−k), que decide si hay violación de
//!   Lorentz lineal. Con las cotas de LHAASO (GRB 221009A), la cota sobre Δx/ℓ_P.
//! - La banda simétrica de la caminata de Grover con k ≫ m: su velocidad tiende a ‖n̂‖∞ (anisotropía de
//!   orden 1 que depende de k/m, no de kΔx).
//! - Si ω(k) ≠ ω(−k), el fotón que es su propia antipartícula es birrefringente (helicidades con ω(k) y
//!   ω(−k)): el campo real del fotón de Mlodinow y Brun y la cota de polarización de Kislat y Krawczynski.

use crate::analog::{coin_matrix, shift_phases};
use crate::linalg::{self, m2x2_mul as m2_mul, M2x2 as M2, C};
use crate::rng::SplitMix64;
use crate::util::{clamp_finite, fibonacci_sphere, wrap_angle};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

/// Energía de Planck (GeV) y cotas de LHAASO (subluminales) para n = 1 y n = 2.
use crate::util::E_PLANCK_GEV as E_PLANCK;
const E_QG1: f64 = 1.0e20;
const E_QG2: f64 = 6.9e11;

/// exp(−iσ_a k) = cos k − i·sin k·σ_a.
fn t_axis(a: usize, k: f64) -> M2 {
    let (c, s) = (k.cos(), k.sin());
    let z = C::new(0.0, 0.0);
    let mi = C::new(0.0, -s);
    match a {
        0 => [[C::new(c, 0.0), mi], [mi, C::new(c, 0.0)]],
        1 => [[C::new(c, 0.0), C::new(-s, 0.0)], [C::new(s, 0.0), C::new(c, 0.0)]],
        _ => [[C::new(c, 0.0) + mi, z], [z, C::new(c, 0.0) - mi]],
    }
}

/// ω de F = a₀ − i·a·σ ∈ U(2) (normalizado a SU(2)): atan2(|a|, a₀), preciso para ω pequeño.
fn su2_omega(f: &M2) -> f64 {
    let det = f[0][0] * f[1][1] - f[0][1] * f[1][0];
    let ph = det.sqrt();
    if ph.norm_sqr() < 1e-30 {
        return 0.0;
    }
    let g = [[f[0][0] / ph, f[0][1] / ph], [f[1][0] / ph, f[1][1] / ph]];
    let a0 = 0.5 * (g[0][0] + g[1][1]).re;
    // a_x = (i/2)·tr(σ_x F), a_y = (i/2)·tr(σ_y F), a_z = (i/2)·tr(σ_z F)
    let i = C::new(0.0, 0.5);
    let ax = (i * (g[0][1] + g[1][0])).re;
    let ay = (i * (C::new(0.0, -1.0) * g[1][0] + C::new(0.0, 1.0) * g[0][1])).re;
    let az = (i * (g[0][0] - g[1][1])).re;
    (ax * ax + ay * ay + az * az).sqrt().atan2(a0)
}

fn proj(a: usize, s: f64) -> M2 {
    let half = |z: C| z * 0.5;
    let one = C::new(1.0, 0.0);
    let zero = C::new(0.0, 0.0);
    let sig: M2 = match a {
        0 => [[zero, one], [one, zero]],
        1 => [[zero, C::new(0.0, -1.0)], [C::new(0.0, 1.0), zero]],
        _ => [[one, zero], [zero, -one]],
    };
    [[half(one + sig[0][0] * s), half(sig[0][1] * s)], [half(sig[1][0] * s), half(one + sig[1][1] * s)]]
}

/// Bombeo U_j^± = P_j^±·e^{∓ik} + P_j^∓.
fn pump(a: usize, plus: bool, k: f64) -> M2 {
    let (pm, other) = if plus { (proj(a, 1.0), proj(a, -1.0)) } else { (proj(a, -1.0), proj(a, 1.0)) };
    let ph = if plus { C::new(k.cos(), -k.sin()) } else { C::new(k.cos(), k.sin()) };
    let mut r = other;
    for (r_row, pm_row) in r.iter_mut().zip(&pm) {
        for (rij, &pmij) in r_row.iter_mut().zip(pm_row) {
            *rij += pmij * ph;
        }
    }
    r
}

/// Cuasi-energía por paso de la banda positiva de cada caminata (k en unidades de 1/Δx).
pub(crate) fn walk_omega(walk: u32, k: [f64; 3]) -> f64 {
    if !k.iter().all(|v| v.is_finite()) {
        return 0.0;
    }
    match walk {
        0 => su2_omega(&m2_mul(&t_axis(2, k[2]), &m2_mul(&t_axis(1, k[1]), &t_axis(0, k[0])))),
        1 => {
            let f = m2_mul(&t_axis(2, k[2]), &m2_mul(&t_axis(1, k[1]), &t_axis(0, k[0])));
            let b = m2_mul(&t_axis(0, k[0]), &m2_mul(&t_axis(1, k[1]), &t_axis(2, k[2])));
            0.5 * su2_omega(&m2_mul(&b, &f))
        }
        2 => {
            let h = 0.5 * k[2];
            let seq = [pump(2, true, h), pump(1, true, k[1]), pump(2, false, h), pump(0, true, k[0]), pump(2, true, h), pump(1, false, k[1]), pump(2, false, h), pump(0, false, k[0])];
            let mut u: M2 = [[C::new(1.0, 0.0), C::new(0.0, 0.0)], [C::new(0.0, 0.0), C::new(1.0, 0.0)]];
            for p in seq.iter() {
                u = m2_mul(p, &u);
            }
            su2_omega(&u)
        }
        3 => {
            // fotón de red: salto de rana con κ = 1 y s = 2 subpasos
            let kk: f64 = k.iter().map(|q| 4.0 * (0.5 * q).sin().powi(2)).sum::<f64>().sqrt();
            let tau = 0.5;
            (2.0 / tau) * (0.5 * tau * kk).clamp(-1.0, 1.0).asin()
        }
        4 => {
            let s2: f64 = k.iter().map(|q| q.sin().powi(2)).sum();
            let w: f64 = k.iter().map(|q| 1.0 - q.cos()).sum();
            (s2 + w * w).sqrt()
        }
        _ => {
            // fotón de Mlodinow y Brun (2025), ec. (42), sin cancelación cerca de k = 0
            crate::util::acos_mlodinow_brun(k)
        }
    }
}

fn speed(walk: u32, k: [f64; 3]) -> f64 {
    let h = 1e-6;
    let g = [0usize, 1, 2].map(|a| {
        let (mut kp, mut km) = (k, k);
        kp[a] += h;
        km[a] -= h;
        (walk_omega(walk, kp) - walk_omega(walk, km)) / (2.0 * h)
    });
    (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]).sqrt()
}

/// [n, A_n mín, A_n máx, A_n rms, ω(k) − ω(−k), Δx/ℓ_P con el rms, Δx/ℓ_P en la peor dirección].
pub(crate) fn lorentz_coefficients(walk: u32, ndirs: usize) -> Vec<f64> {
    let ndirs = ndirs.clamp(16, 10_000);
    let ks = [0.01, 0.02, 0.03, 0.04];
    // mínimos cuadrados de y = A₁k + A₂k² + A₃k³ (ecuaciones normales 3 × 3, fijas)
    let mut g = [[0.0f64; 3]; 3];
    for &k in &ks {
        let v = [k, k * k, k * k * k];
        for (g_row, &vi) in g.iter_mut().zip(&v) {
            for (gij, &vj) in g_row.iter_mut().zip(&v) {
                *gij += vi * vj;
            }
        }
    }
    let dirs = fibonacci_sphere(ndirs);
    let (mut a1, mut a2) = (Vec::with_capacity(ndirs), Vec::with_capacity(ndirs));
    for d in &dirs {
        let mut h = [0.0f64; 3];
        for &k in &ks {
            let y = speed(walk, [k * d[0], k * d[1], k * d[2]]) - 1.0;
            let v = [k, k * k, k * k * k];
            for (hi, &vi) in h.iter_mut().zip(&v) {
                *hi += vi * y;
            }
        }
        let x = crate::util::solve_n::<3>(g, h);
        a1.push(x[0]);
        a2.push(x[1]);
    }
    let stats = |a: &[f64]| -> (f64, f64, f64) {
        let mn = a.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let rms = (a.iter().map(|v| v * v).sum::<f64>() / a.len().max(1) as f64).sqrt();
        (mn, mx, rms)
    };
    let kt = [0.21, 0.13, 0.07];
    let asym = walk_omega(walk, kt) - walk_omega(walk, [-kt[0], -kt[1], -kt[2]]);
    let (s1, s2) = (stats(&a1), stats(&a2));
    // el orden lo decide la simetría exacta ω(k) = ω(−k), no el ajuste (que tiene ruido de ~10⁻⁶)
    let linear = asym.abs() > 1e-10;
    if linear {
        let worst = s1.0.abs().max(s1.1.abs());
        let b = birefringence_bound(&dirs, &a1, 800);
        let dx_rms = if s1.2 > 1e-30 { E_PLANCK / (s1.2 * E_QG1) } else { f64::INFINITY };
        let dx_worst = if worst > 1e-30 { E_PLANCK / (worst * E_QG1) } else { f64::INFINITY };
        vec![1.0, s1.0, s1.1, s1.2, asym, dx_rms, dx_worst, b[0], b[1], b[2]]
    } else {
        let worst = s2.0.abs().max(s2.1.abs());
        let bound = |a: f64| if a > 1e-30 { E_PLANCK / (E_QG2 * (a / 1.5).sqrt()) } else { f64::INFINITY };
        vec![2.0, s2.0, s2.1, s2.2, asym, bound(s2.2), bound(worst), f64::NAN, f64::NAN, 0.0]
    }
}

/// Cotas al 95 % de Kislat y Krawczynski (PRD 95, 083013, 2017, tabla IV) sobre los coeficientes
/// k_(V)jm^(5) de la SME, en GeV⁻¹: (j, m, parte real, cota). Los de m < 0 se siguen de k_j,−m = (−1)^m k_jm*.
pub(crate) const KK_LIMITS: [(usize, usize, bool, f64); 16] = [
    (0, 0, true, 5.0e-26),
    (1, 0, true, 6.5e-26),
    (1, 1, true, 7.8e-27),
    (1, 1, false, 2.9e-26),
    (2, 0, true, 3.0e-26),
    (2, 1, true, 7.5e-27),
    (2, 1, false, 2.4e-26),
    (2, 2, true, 2.1e-26),
    (2, 2, false, 1.7e-26),
    (3, 0, true, 2.1e-26),
    (3, 1, true, 1.4e-26),
    (3, 1, false, 1.0e-26),
    (3, 2, true, 8.3e-27),
    (3, 2, false, 1.4e-26),
    (3, 3, true, 9.7e-27),
    (3, 3, false, 5.8e-27),
];

/// Constantes de normalización de los armónicos esféricos Y_jm para j ≤ 3, m ≥ 0.
#[inline]
fn ylm_norms() -> [f64; 10] {
    let k = |num: f64| (num / PI).sqrt();
    [
        0.5 / PI.sqrt(),
        k(3.0 / 4.0),
        -k(3.0 / 8.0),
        k(5.0 / 16.0),
        -k(15.0 / 8.0),
        k(15.0 / 32.0),
        k(7.0 / 16.0),
        -k(21.0 / 64.0),
        k(105.0 / 32.0),
        -k(35.0 / 64.0),
    ]
}

/// Y_jm(n̂) complejos (Condon–Shortley) con j ≤ 3 y m ≥ 0, en el orden (0,0), (1,0), (1,1), (2,0), …, (3,3).
#[cfg(all(test, feature = "research-batch"))]
#[inline]
fn ylm_all(n: [f64; 3], c: &[f64; 10]) -> [C; 10] {
    let (x, y, z) = (n[0], n[1], n[2]);
    let w = C::new(x, y);
    let w2 = w * w;
    let z2 = z * z;
    let r = |v: f64| C::new(v, 0.0);
    [
        r(c[0]),
        r(c[1] * z),
        w * c[2],
        r(c[3] * (3.0 * z2 - 1.0)),
        w * (c[4] * z),
        w2 * c[5],
        r(c[6] * (5.0 * z2 - 3.0) * z),
        w * (c[7] * (5.0 * z2 - 1.0)),
        w2 * (c[8] * z),
        w2 * w * c[9],
    ]
}

/// Índice de (j, m) en `ylm_all`.
fn ylm_index(j: usize, m: usize) -> usize {
    j * (j + 1) / 2 + m
}

/// Momentos cartesianos de orden 0..=3 de w_i = ½ A₁(d_i) ΔΩ sobre las direcciones de la red.
/// Como Y_jm^*(R d) para j ≤ 3 es exactamente un polinomio de grado ≤ 3 en s = R d, contraer estos
/// momentos con las filas de R reproduce la proyección directa ∑ w_i Y_jm^*(R d_i) a precisión de
/// máquina (~10⁻¹⁵) en O(1) por orientación en vez de O(N_dirs).
struct YlmMoments3 {
    m0: f64,
    m1: [f64; 3],
    m2: [[f64; 3]; 3],
    m3: [[[f64; 3]; 3]; 3],
}

impl YlmMoments3 {
    fn from_samples(dirs: &[[f64; 3]], a1: &[f64], wq: f64) -> Self {
        let mut m0 = 0.0f64;
        let mut m1 = [0.0f64; 3];
        let mut m2 = [[0.0f64; 3]; 3];
        let mut m3 = [[[0.0f64; 3]; 3]; 3];
        for (d, &a) in dirs.iter().zip(a1) {
            let w = 0.5 * a * wq;
            m0 += w;
            for p in 0..3 {
                let wp = w * d[p];
                m1[p] += wp;
                for q in 0..3 {
                    let wpq = wp * d[q];
                    m2[p][q] += wpq;
                    for r in 0..3 {
                        m3[p][q][r] += wpq * d[r];
                    }
                }
            }
        }
        Self { m0, m1, m2, m3 }
    }

    #[inline]
    fn project(&self, rot: &[[f64; 3]; 3], c: &[f64; 10]) -> [C; 10] {
        // s_z = z·d, s_x − i s_y = u·d con z = rot[2] y u = rot[0] − i rot[1].
        let z = rot[2];
        let u = [
            C::new(rot[0][0], -rot[1][0]),
            C::new(rot[0][1], -rot[1][1]),
            C::new(rot[0][2], -rot[1][2]),
        ];
        // Grado 1
        let vz = z[0] * self.m1[0] + z[1] * self.m1[1] + z[2] * self.m1[2];
        let vu = u[0] * self.m1[0] + u[1] * self.m1[1] + u[2] * self.m1[2];

        // Grado 2: M₂(z, z), M₂(u, z), M₂(u, u)
        let mut m2z = [0.0f64; 3];
        let mut m2u = [C::new(0.0, 0.0); 3];
        for p in 0..3 {
            m2z[p] = self.m2[p][0] * z[0] + self.m2[p][1] * z[1] + self.m2[p][2] * z[2];
            m2u[p] = u[0] * self.m2[p][0] + u[1] * self.m2[p][1] + u[2] * self.m2[p][2];
        }
        let zz = z[0] * m2z[0] + z[1] * m2z[1] + z[2] * m2z[2];
        let uz = u[0] * m2z[0] + u[1] * m2z[1] + u[2] * m2z[2];
        let uu = u[0] * m2u[0] + u[1] * m2u[1] + u[2] * m2u[2];

        // Grado 3: contracción con z (matriz real 3×3) y con u (vector complejo de longitud 3)
        let mut a_z = [[0.0f64; 3]; 3];
        for (az_row, m3_plane) in a_z.iter_mut().zip(&self.m3) {
            for (az_val, m3_line) in az_row.iter_mut().zip(m3_plane) {
                *az_val = m3_line[0] * z[0] + m3_line[1] * z[1] + m3_line[2] * z[2];
            }
        }
        let mut az_z = [0.0f64; 3];
        let mut az_u = [C::new(0.0, 0.0); 3];
        for p in 0..3 {
            az_z[p] = a_z[p][0] * z[0] + a_z[p][1] * z[1] + a_z[p][2] * z[2];
            az_u[p] = u[0] * a_z[p][0] + u[1] * a_z[p][1] + u[2] * a_z[p][2];
        }
        let zzz = z[0] * az_z[0] + z[1] * az_z[1] + z[2] * az_z[2];
        let uzz = u[0] * az_z[0] + u[1] * az_z[1] + u[2] * az_z[2];
        let uuz = u[0] * az_u[0] + u[1] * az_u[1] + u[2] * az_u[2];

        let mut uuu = C::new(0.0, 0.0);
        for p in 0..3 {
            let mut acc_q = C::new(0.0, 0.0);
            for q in 0..3 {
                let acc_r = u[0] * self.m3[p][q][0] + u[1] * self.m3[p][q][1] + u[2] * self.m3[p][q][2];
                acc_q += u[q] * acc_r;
            }
            uuu += u[p] * acc_q;
        }

        [
            C::new(c[0] * self.m0, 0.0),
            C::new(c[1] * vz, 0.0),
            vu * c[2],
            C::new(c[3] * (3.0 * zz - self.m0), 0.0),
            uz * c[4],
            uu * c[5],
            C::new(c[6] * (5.0 * zzz - 3.0 * vz), 0.0),
            (uzz * 5.0 - vu) * c[7],
            uuz * c[8],
            uuu * c[9],
        ]
    }
}

/// Orientación al azar (método de Shoemake) delegada en `crate::linalg::random_rotation_so3`.
fn random_rotation(u: [f64; 3]) -> [[f64; 3]; 3] {
    crate::linalg::random_rotation_so3(u)
}

/// Birrefringencia de un fotón autoconjugado con término lineal A₁(n̂) (coeficiente de la velocidad de grupo): sus
/// helicidades van con ω(k) y ω(−k), separadas Δω = A₁·k²·Δx, y en la SME la separación es 2k²·Σ_jm Y_jm·k_(V)jm^(5),
/// así que Σ_jm Y_jm(n̂)·k_(V)jm^(5) = A₁(n̂)·Δx/2. Proyecta A₁/2 (muestreado en las direcciones de Fibonacci, en el
/// marco de la red) sobre j ≤ 3 para `norients` orientaciones de la red respecto al marco ecuatorial y aplica
/// cada una de las 16 cotas de Kislat y Krawczynski. Devuelve [Δx/ℓ_P mediana, Δx/ℓ_P en la peor orientación,
/// norma (Σ_jm |k_jm|²)^½ por unidad de Δx].
fn birefringence_bound(dirs: &[[f64; 3]], a1: &[f64], norients: usize) -> [f64; 3] {
    if dirs.is_empty() {
        return [f64::INFINITY, f64::INFINITY, 0.0];
    }
    let wq = 4.0 * PI / dirs.len() as f64;
    let norms = ylm_norms();
    let moments = YlmMoments3::from_samples(dirs, a1, wq);
    let mut rng = SplitMix64::from_state(0x9E37_79B9_7F4A_7C15);
    let ident = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let k0 = moments.project(&ident, &norms);
    let mut norm2 = 0.0;
    for j in 0..4 {
        for m in 0..=j {
            norm2 += if m == 0 { 1.0 } else { 2.0 } * k0[ylm_index(j, m)].norm_sqr();
        }
    }
    let mut bounds = Vec::with_capacity(norients);
    for _ in 0..norients {
        let rot = random_rotation([rng.next_f64(), rng.next_f64(), rng.next_f64()]);
        let kjm = moments.project(&rot, &norms);
        let mut best = f64::INFINITY;
        for &(j, m, re, lim) in KK_LIMITS.iter() {
            let c = kjm[ylm_index(j, m)];
            let v = if re { c.re } else { c.im }.abs();
            if v > 1e-12 {
                best = best.min(lim / v);
            }
        }
        bounds.push(best * E_PLANCK);
    }
    bounds.sort_by(f64::total_cmp);
    if bounds.is_empty() {
        return [f64::INFINITY, f64::INFINITY, norm2.sqrt()];
    }
    [bounds[bounds.len() / 2], bounds[bounds.len() - 1], norm2.sqrt()]
}

#[cfg(all(test, feature = "research-batch"))]
pub(crate) fn verify_birefringence_moments_parity(dirs: &[[f64; 3]], a1: &[f64]) -> f64 {
    let wq = 4.0 * PI / dirs.len().max(1) as f64;
    let norms = ylm_norms();
    let moments = YlmMoments3::from_samples(dirs, a1, wq);
    let mut rng = SplitMix64::from_state(0xCAFE_BABE_1234_5678);
    let mut max_err = 0.0f64;
    for _ in 0..16 {
        let rot = random_rotation([rng.next_f64(), rng.next_f64(), rng.next_f64()]);
        let fast = moments.project(&rot, &norms);
        let mut direct = [C::new(0.0, 0.0); 10];
        for (d, &a) in dirs.iter().zip(a1) {
            let s = [0, 1, 2].map(|i| rot[i][0] * d[0] + rot[i][1] * d[1] + rot[i][2] * d[2]);
            let weight = 0.5 * a * wq;
            for (acc, y) in direct.iter_mut().zip(ylm_all(s, &norms)) {
                *acc += y.conj() * weight;
            }
        }
        for (f, d) in fast.iter().zip(&direct) {
            max_err = max_err.max((*f - *d).norm());
        }
    }
    max_err
}

type M3 = [[f64; 3]; 3];

/// Rotación de ángulo t alrededor del eje a.
fn rot3(a: usize, t: f64) -> M3 {
    let (c, s) = (t.cos(), t.sin());
    match a {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

fn m3_mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for (r_row, a_row) in r.iter_mut().zip(a) {
        for (j, rij) in r_row.iter_mut().enumerate() {
            *rij = (0..3).map(|l| a_row[l] * b[l][j]).sum();
        }
    }
    r
}

/// Paso del fotón de Mlodinow y Brun sobre el vector de Riemann–Silberstein F = E + iB: R_z(k_z)·R_y(k_y)·R_x(k_x),
/// cuyo ángulo de rotación es la ω de su ec. (42).
fn mb_rotation(k: [f64; 3]) -> M3 {
    m3_mul(&rot3(2, k[2]), &m3_mul(&rot3(1, k[1]), &rot3(0, k[0])))
}

/// Campo real (E y B reales) del fotón de Mlodinow y Brun en el par de modos k y −k, con polarización inicial
/// lineal y transversal. Devuelve [ritmo de rotación de la polarización lineal medido (rad/paso),
/// (ω(k) − ω(−k))/2, helicidad k̂·J del modo de frecuencia ω(k), helicidad del modo de frecuencia ω(−k)].
pub(crate) fn photon_rotation(k: [f64; 3], steps: usize) -> [f64; 4] {
    let k = [
        clamp_finite(k[0], -PI, PI, 0.1),
        clamp_finite(k[1], -PI, PI, 0.1),
        clamp_finite(k[2], -PI, PI, 0.1),
    ];
    let steps = steps.clamp(100, 100_000);
    let kn_raw = (k[0] * k[0] + k[1] * k[1] + k[2] * k[2]).sqrt();
    if !kn_raw.is_finite() || kn_raw < 1e-12 {
        return [0.0; 4];
    }
    let kh = [k[0] / kn_raw, k[1] / kn_raw, k[2] / kn_raw];
    let mk = [-k[0], -k[1], -k[2]];
    let (wk, wm) = (walk_omega(5, k), walk_omega(5, mk));
    let (rk, rm) = (mb_rotation(k), mb_rotation(mk));
    let to_c = |r: &M3| -> Vec<C> { r.iter().flat_map(|row| row.iter().map(|&v| C::new(v, 0.0))).collect() };
    // autovector de R con autovalor más cercano a `target`
    let pick = |r: &M3, target: C| -> [C; 3] {
        let e = linalg::eig(to_c(r), 3);
        if e.values.len() < 3 || e.vectors.len() < 3 || e.vectors[0].len() < 3 {
            return [C::new(0.0, 0.0); 3];
        }
        let mut best = 0;
        let mut best_d = (e.values[0] - target).norm();
        for (j, &val) in e.values.iter().enumerate().take(3).skip(1) {
            let d = (val - target).norm();
            if d < best_d {
                best_d = d;
                best = j;
            }
        }
        let v = &e.vectors[best];
        [v[0], v[1], v[2]]
    };
    // modos de frecuencia positiva de E en k: e^{−iω(k)} de R(k) y el conjugado del e^{+iω(−k)} de R(−k)
    let up = pick(&rk, C::new(wk.cos(), -wk.sin()));
    let um = pick(&rm, C::new(wm.cos(), wm.sin())).map(|c| c.conj());
    let helicity = |u: &[C; 3]| -> f64 {
        // (k̂·J)u = i·k̂ × u
        let cr = [kh[1] * u[2] - kh[2] * u[1], kh[2] * u[0] - kh[0] * u[2], kh[0] * u[1] - kh[1] * u[0]];
        let num: C = (0..3).map(|i| u[i].conj() * C::new(0.0, 1.0) * cr[i]).sum();
        let den: f64 = u.iter().map(|c| c.norm_sqr()).sum();
        if den > 1e-30 { num.re / den } else { 0.0 }
    };
    let proj = |u: &[C; 3], v: &[C; 3]| -> [C; 3] {
        let num: C = u[0].conj() * v[0] + u[1].conj() * v[1] + u[2].conj() * v[2];
        let den: f64 = u[0].norm_sqr() + u[1].norm_sqr() + u[2].norm_sqr();
        if den <= 1e-30 {
            return [C::new(0.0, 0.0); 3];
        }
        let fac = num / den;
        [u[0] * fac, u[1] * fac, u[2] * fac]
    };
    // polarización inicial: E(x) = e1·cos(k·x), B = 0
    let zz = if kh[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let mut e1 = [kh[1] * zz[2] - kh[2] * zz[1], kh[2] * zz[0] - kh[0] * zz[2], kh[0] * zz[1] - kh[1] * zz[0]];
    let n1 = (e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]).sqrt();
    if n1 <= 1e-30 || !n1.is_finite() {
        return [0.0, 0.5 * (wk - wm), helicity(&up), helicity(&um)];
    }
    e1 = e1.map(|v| v / n1);
    let e2 = [kh[1] * e1[2] - kh[2] * e1[1], kh[2] * e1[0] - kh[0] * e1[2], kh[0] * e1[1] - kh[1] * e1[0]];
    let mut fk = e1.map(|v| C::new(0.5 * v, 0.0));
    let mut fm = fk;
    let apply = |r: &M3, f: &[C; 3]| -> [C; 3] { [0, 1, 2].map(|i| (0..3).map(|j| f[j] * r[i][j]).sum()) };
    let (mut ts, mut angs) = (Vec::new(), Vec::new());
    let mut prev = 0.0f64;
    // Paso de muestreo adaptativo: garantiza |Δ(2θ)| ≤ 0,5 rad < π para evitar aliasing en k grandes
    let rate = (wk - wm).abs();
    let sample_stride = if rate > 1e-12 {
        ((0.5 / rate).floor() as usize).clamp(1, 10)
    } else {
        10
    };
    for t in 0..=steps {
        if t.is_multiple_of(sample_stride) {
            let fmc = [fm[0].conj(), fm[1].conj(), fm[2].conj()];
            let p1 = proj(&up, &fk);
            let p2 = proj(&um, &fmc);
            let fpos = [p1[0] + p2[0], p1[1] + p2[1], p1[2] + p2[2]];
            let a: C = fpos[0] * e1[0] + fpos[1] * e1[1] + fpos[2] * e1[2];
            let b: C = fpos[0] * e2[0] + fpos[1] * e2[1] + fpos[2] * e2[2];
            let (s1, s2) = (a.norm_sqr() - b.norm_sqr(), 2.0 * (a.conj() * b).re);
            // ángulo doble del eje mayor, desenrollado
            let raw_th2 = s2.atan2(s1);
            let th2 = prev + wrap_angle(raw_th2 - prev);
            prev = th2;
            ts.push(t as f64);
            angs.push(0.5 * th2);
        }
        fk = apply(&rk, &fk);
        fm = apply(&rm, &fm);
    }
    let (_, slope) = crate::util::fit_linear(&ts, &angs);
    [slope, 0.5 * (wk - wm), helicity(&up), helicity(&um)]
}

/// Velocidad radial de la banda simétrica de la caminata de Grover en |k| = k_over_m·m a lo largo de n̂:
/// se sigue la banda desde k = 0 (espinor simétrico) por solapamiento de autovectores.
pub(crate) fn grover_speed(dim: u32, m: f64, k_over_m: f64, n: [f64; 3]) -> f64 {
    let dim = if dim == 3 { 3 } else { 2 };
    let m = clamp_finite(m, 1e-6, 1.5, 0.1);
    let k_over_m = clamp_finite(k_over_m, 0.01, 1e4, 1.0);
    let n = [
        clamp_finite(n[0], -1e6, 1e6, 1.0),
        clamp_finite(n[1], -1e6, 1e6, 0.0),
        clamp_finite(n[2], -1e6, 1e6, 0.0),
    ];
    let nc = 2 * dim as usize;
    let coin = coin_matrix(m, nc);
    let raw_norm = (n[0] * n[0] + n[1] * n[1] + if dim == 3 { n[2] * n[2] } else { 0.0 }).sqrt();
    if !raw_norm.is_finite() || raw_norm < 1e-12 {
        return f64::NAN;
    }
    let nh = [n[0] / raw_norm, n[1] / raw_norm, if dim == 3 { n[2] / raw_norm } else { 0.0 }];
    #[cfg(target_arch = "wasm32")]
    let kmax = (k_over_m * m).min(40.0);
    #[cfg(not(target_arch = "wasm32"))]
    let kmax = (k_over_m * m).min(200.0);

    // Sigue adiabáticamente la rama simétrica a paso adaptativo: resuelve el cruce evitado
    // en k ~ m (y en los bordes de zona de Brillouin k ≈ j·π) con Δk ≤ 0,1·max(m, dist(k, πℤ))
    // y acota Δk ≤ 0,02 lejos de cruces, evitando saltos hacia la banda plana ω = 0.
    let step_track = |kk: f64, v_cur: &[C], om_cur: f64| -> Option<(Vec<C>, f64)> {
        let ph = shift_phases([kk * nh[0], kk * nh[1], kk * nh[2]], dim);
        let mut u = coin.clone();
        for (i, &phi) in ph.iter().enumerate().take(nc) {
            for j in 0..nc {
                u[i * nc + j] *= phi;
            }
        }
        let e = linalg::eig(u, nc);
        if e.vectors.is_empty() || e.values.is_empty() {
            return None;
        }
        let mut best = 0;
        let mut bo = -1.0;
        for (j, vec) in e.vectors.iter().enumerate() {
            let o: C = vec.iter().zip(v_cur).map(|(a, b)| a.conj() * b).sum();
            let on = o.norm();
            if on > bo {
                bo = on;
                best = j;
            }
        }
        let raw_om = -e.values[best].arg();
        let om = om_cur + wrap_angle(raw_om - om_cur);
        Some((e.vectors[best].clone(), om))
    };

    let mut v: Vec<C> = vec![C::new(1.0 / (nc as f64).sqrt(), 0.0); nc];
    let mut om_prev = m;
    let mut k_cur = 0.0f64;
    if let Some((v0, om0)) = step_track(0.0, &v, om_prev) {
        v = v0;
        om_prev = om0;
    }
    let dist_to_zone_crossing = |kk: f64| -> f64 {
        let mut d_min = (kk - (kk / PI).round() * PI).abs();
        for &c in nh.iter().take(dim as usize) {
            if c.abs() > 1e-9 {
                let ka = kk * c;
                let da = ((ka - (ka / PI).round() * PI) / c).abs();
                if da < d_min {
                    d_min = da;
                }
            }
        }
        d_min
    };
    const MAX_TRACK_STEPS: usize = 40_000;
    for _ in 0..MAX_TRACK_STEPS {
        if k_cur >= kmax {
            break;
        }
        let d_zone = dist_to_zone_crossing(k_cur);
        let dk_step = (0.1 * m.max(d_zone)).clamp(1e-9, 0.02);
        let k_next = (k_cur + dk_step).min(kmax);
        if let Some((vn, omn)) = step_track(k_next, &v, om_prev) {
            v = vn;
            om_prev = omn;
        }
        k_cur = k_next;
    }
    if (k_cur - kmax).abs() > 1e-15 {
        if let Some((vn, omn)) = step_track(kmax, &v, om_prev) {
            v = vn;
            om_prev = omn;
        }
    }
    let d_zone_end = dist_to_zone_crossing(kmax);
    let h = (0.01 * kmax)
        .min(0.05 * m.max(d_zone_end))
        .clamp(1e-11, 1e-4)
        .min(0.5 * kmax);
    if !(h.is_finite() && h > 0.0) {
        return f64::NAN;
    }
    let Some((_, om_plus)) = step_track(kmax + h, &v, om_prev) else {
        return f64::NAN;
    };
    let Some((_, om_minus)) = step_track(kmax - h, &v, om_prev) else {
        return f64::NAN;
    };
    (om_plus - om_minus) / (2.0 * h)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.30: walk = 0 Weyl de orden fijo, 1 Weyl alternado, 2 bombeos de Higashikawa, 3 fotón de red
    /// (κ = 1, s = 2), 4 Wilson–Dirac (dt → 0), 5 fotón de Mlodinow y Brun: [n, A_n mín, A_n máx,
    /// A_n rms, ω(k) − ω(−k), Δx/ℓ_P con el rms, Δx/ℓ_P en la peor dirección] (tiempo de vuelo, LHAASO),
    /// seguidos de [Δx/ℓ_P mediana, Δx/ℓ_P en la peor orientación, norma de k_(V)jm^(5) por unidad de Δx]
    /// por birrefringencia del fotón autoconjugado (Kislat y Krawczynski); NaN si n = 2.
    pub fn lorentz_violation_coefficients(&mut self, walk: u32) -> *const f64 {
        self.batch.lorentz_lv = lorentz_coefficients(walk.min(5), 2000);
        crate::util::slice_ptr_or_null(&self.batch.lorentz_lv)
    }

    /// Longitud en `f64` del resultado de `lorentz_violation_coefficients`.
    pub fn lorentz_violation_coefficients_len(&self) -> u32 {
        self.batch.lorentz_lv.len() as u32
    }

    /// §2.30: campo real (F = E + iB) del fotón de Mlodinow y Brun en el par k, −k con polarización inicial
    /// lineal: [rotación de la polarización medida (rad/paso), (ω(k) − ω(−k))/2, helicidad del modo ω(k),
    /// helicidad del modo ω(−k)].
    pub fn photon_polarization_rotation(&mut self, kx: f32, ky: f32, kz: f32, steps: u32) -> *const f64 {
        let k = [
            clamp_finite(kx as f64, -PI, PI, 0.1),
            clamp_finite(ky as f64, -PI, PI, 0.1),
            clamp_finite(kz as f64, -PI, PI, 0.1),
        ];
        self.batch.photon_rot = photon_rotation(k, steps.clamp(100, 100_000) as usize).to_vec();
        crate::util::slice_ptr_or_null(&self.batch.photon_rot)
    }

    /// Longitud en `f64` del resultado de `photon_polarization_rotation`.
    pub fn photon_polarization_rotation_len(&self) -> u32 {
        self.batch.photon_rot.len() as u32
    }

    /// §2.30: velocidad radial de la banda simétrica de la caminata de Grover con |k| = k_over_m·m en la
    /// dirección (nx, ny, nz). Con k ≫ m tiende a ‖n̂‖∞.
    pub fn grover_relativistic_speed(&self, dim: u32, m: f32, k_over_m: f32, nx: f32, ny: f32, nz: f32) -> f64 {
        if ![m, k_over_m, nx, ny, nz].iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        grover_speed(
            dim,
            (m as f64).clamp(1e-6, 1.5),
            (k_over_m as f64).clamp(0.01, 1e4),
            [
                (nx as f64).clamp(-1e6, 1e6),
                (ny as f64).clamp(-1e6, 1e6),
                (nz as f64).clamp(-1e6, 1e6),
            ],
        )
    }
}
