//! Fase 16 — Gravedad cuántica discreta y teoría gauge cuántica no perturbativa en 3+1D:
//!
//! 1. **Monte Carlo dinámico de conjuntos causales 2D con acción de Benincasa–Dowker–Sorkin**
//!    (Surya, *Class. Quant. Grav.* 29, 132001, 2012): muestrea el conjunto canónico de órdenes
//!    causales 2D Ω_{2D} ponderado por exp(+β S_BD) con S_BD = N − 2 N₁ + 4 N₂ − 2 N₃ usando
//!    máscaras de bits `u64::count_ones()`, reproduciendo la transición de fase entre la fase de
//!    variedad 2D (d_MM ≈ 2) y las fases no geométricas cristalinas / de orden extremo.
//! 2. **Teoría gauge cuántica SU(2) en 3+1D euclídeo (baño térmico exacto de Creutz / Kennedy–Pendleton):**
//!    simula una malla hipercúbica 4D L⁴ con fluctuaciones cuánticas reales de Yang–Mills SU(2),
//!    reproduciendo el cruce de Creutz (1980) desde acoplamiento fuerte (⟨P⟩ = β/4) hasta débil
//!    (⟨P⟩ ≈ 1 − 3/(4β)) y el confinamiento cuántico por ley de área (razón de Creutz χ(2, 2) > 0).
//! 3. **Gravedad de espín 2 frente a gravedad escalar y obstrucción de Weinberg–Witten:**
//!    contrasta cuantitativamente las polarizaciones transversales sin traza (h₊, h_×) y el factor 2
//!    de deflexión de la luz en relatividad general frente a modelos escalares / grafos dinámicos.

use crate::rng::SplitMix64;
use crate::util::{mm_dim_2d, par_map};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

// ------------------------------------------------------------------ 1. Monte Carlo dinámico de conjuntos causales (Surya 2012)

/// Monte Carlo de Metropolis sobre el espacio de 2-órdenes causales Ω_{2D} (Surya 2012) con peso
/// de Boltzmann exp(+β · S_BD), barriendo β ∈ {−0,25, 0,0, 0,25, 0,55, 0,90, 1,40, 2,00}.
/// Devuelve cabecera [S0/N, dMM0, R0, S_hi/N, dMM_hi, R_hi, S_neg/N, N1_neg/N, n_betas] + tabla por β.
pub fn run_causal_set_bd_mc(n_pts: usize, sweeps: usize, seed: u64) -> Vec<f64> {
    let n = n_pts.clamp(16, 48);
    let betas = [-0.25f64, 0.0, 0.25, 0.55, 0.90, 1.40, 2.00];
    let n_sweeps = sweeps.clamp(200, 6000);
    let therm = n_sweeps / 3;
    let pairs_tot = (n * (n - 1)) as f64;

    let run_beta = |beta: f64, b_idx: usize| -> (f64, f64, f64, f64, f64) {
        let mut rng = SplitMix64::new(seed ^ 0xBD16_2012u64.wrapping_add(b_idx as u64 * 1337));
        // Empezamos en una permutación aleatoria (variedad 2D)
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.next_usize_bounded(i + 1);
            perm.swap(i, j);
        }
        let (mut s_cur, mut rel_cur, mut n1_cur) = crate::via_b_causal_pt::eval_2order_bd_only(&perm);
        let mut s_sum = 0.0;
        let mut s2_sum = 0.0;
        let mut r_sum = 0.0;
        let mut n1_sum = 0.0;
        let mut cnt = 0usize;

        for sw in 0..n_sweeps {
            // Cada barrido intenta n intercambios elementales de la permutación (ergódico y simétrico)
            for _ in 0..n {
                let a = rng.next_usize_bounded(n);
                let mut b = rng.next_usize_bounded(n - 1);
                if b >= a {
                    b += 1;
                }
                perm.swap(a, b);
                let (s_new, rel_new, n1_new) = crate::via_b_causal_pt::eval_2order_bd_only(&perm);
                let ds = s_new - s_cur;
                let accept = if beta * ds >= 0.0 {
                    true
                } else {
                    rng.next_f64() < (beta * ds).exp()
                };
                if accept {
                    s_cur = s_new;
                    rel_cur = rel_new;
                    n1_cur = n1_new;
                } else {
                    perm.swap(a, b);
                }
            }
            if sw >= therm && (sw - therm).is_multiple_of(2) {
                s_sum += s_cur;
                s2_sum += s_cur * s_cur;
                r_sum += 2.0 * rel_cur as f64 / pairs_tot;
                n1_sum += n1_cur as f64 / n as f64;
                cnt += 1;
            }
        }
        let cf = cnt.max(1) as f64;
        let s_mean = s_sum / cf;
        let var_s = (s2_sum / cf - s_mean * s_mean).max(0.0);
        let r_mean = r_sum / cf;
        let d_mm = mm_dim_2d(r_mean);
        (s_mean / n as f64, var_s / n as f64, d_mm, r_mean, n1_sum / cf)
    };

    let indexed_betas: Vec<(usize, f64)> = betas.iter().copied().enumerate().collect();
    let stats: Vec<(f64, f64, f64, f64, f64)> = par_map(&indexed_betas, |&(i, b)| run_beta(b, i));

    // Índice 0: β = −0,25 (fase bipartita cristalina); índice 1: β = 0 (variedad 2D); último: β = 2,0 (fase ordenada)
    let st_neg = stats[0];
    let st_zero = stats[1];
    let st_hi = stats[betas.len() - 1];
    let mut out = vec![
        st_zero.0,
        st_zero.2,
        st_zero.3,
        st_hi.0,
        st_hi.2,
        st_hi.3,
        st_neg.0,
        st_neg.4,
        betas.len() as f64,
    ];
    for (&b, &(sn, chi, dmm, rm, n1)) in betas.iter().zip(&stats) {
        out.extend_from_slice(&[b, sn, chi, dmm, rm, n1]);
    }
    out
}

// ------------------------------------------------------------------ 2. Yang–Mills cuántico SU(2) 4D (Creutz / Kennedy–Pendleton)

#[inline(always)]
fn q_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    crate::sun::quat_mul_hamilton(&a, &b)
}

#[inline(always)]
fn q_dag(a: [f64; 4]) -> [f64; 4] {
    crate::sun::quat_conj(&a)
}

#[inline(always)]
fn q_add(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}

/// Muestreo exacto de baño térmico de Kennedy–Pendleton (1985) para P(a₀) ∝ √(1 − a₀²) exp(α·a₀).
fn sample_su2_heatbath(alpha: f64, rng: &mut SplitMix64) -> [f64; 4] {
    let alpha = if alpha.is_finite() && alpha >= 0.0 { alpha } else { 0.0 };
    let a0 = if alpha < 0.08 {
        let mut chosen = 0.0;
        for _ in 0..10_000 {
            let x = 2.0 * rng.next_f64() - 1.0;
            let w = (1.0 - x * x).max(0.0).sqrt() * (alpha * (x - 1.0)).exp();
            if rng.next_f64() < w {
                chosen = x;
                break;
            }
        }
        chosen
    } else {
        let mut chosen = 1.0;
        for _ in 0..10_000 {
            let r1 = rng.next_f64().max(1e-15);
            let r2 = rng.next_f64();
            let r3 = rng.next_f64().max(1e-15);
            let r4 = rng.next_f64();
            let c = (2.0 * PI * r2).cos();
            let delta = -(r1.ln() + c * c * r3.ln()) / (2.0 * alpha);
            if delta <= 1.0 && r4 * r4 <= 1.0 - delta {
                chosen = 1.0 - 2.0 * delta;
                break;
            }
        }
        chosen
    };
    // Vector 3D uniforme en S² de radio √(1 − a₀²)
    let r_vec = (1.0 - a0 * a0).max(0.0).sqrt();
    let cos_th = 2.0 * rng.next_f64() - 1.0;
    let sin_th = (1.0 - cos_th * cos_th).max(0.0).sqrt();
    let phi = 2.0 * PI * rng.next_f64();
    [a0, r_vec * sin_th * phi.cos(), r_vec * sin_th * phi.sin(), r_vec * cos_th]
}

struct Lattice4D {
    l: usize,
    links: Vec<[f64; 4]>, // ((((x*L + y)*L + z)*L + t) * 4 + mu)
}

impl Lattice4D {
    fn new(l: usize) -> Self {
        Lattice4D {
            l,
            links: vec![[1.0, 0.0, 0.0, 0.0]; l * l * l * l * 4],
        }
    }

    #[inline(always)]
    fn site(&self, c: [usize; 4]) -> usize {
        ((c[0] * self.l + c[1]) * self.l + c[2]) * self.l + c[3]
    }

    #[inline(always)]
    fn shift(&self, mut c: [usize; 4], mu: usize, dir: isize) -> [usize; 4] {
        let l = self.l;
        c[mu] = if dir > 0 {
            if c[mu] + 1 == l { 0 } else { c[mu] + 1 }
        } else if c[mu] == 0 {
            l - 1
        } else {
            c[mu] - 1
        };
        c
    }

    #[inline(always)]
    fn get(&self, c: [usize; 4], mu: usize) -> [f64; 4] {
        self.links[self.site(c) * 4 + mu]
    }

    #[inline(always)]
    fn set(&mut self, c: [usize; 4], mu: usize, q: [f64; 4]) {
        let idx = self.site(c) * 4 + mu;
        self.links[idx] = q;
    }

    /// Suma de las 6 grapas (staples) V tales que la acción de placa es −(β/2) Re Tr(U_μ(x) V†).
    fn staple_sum(&self, x: [usize; 4], mu: usize) -> [f64; 4] {
        let mut sum = [0.0; 4];
        let x_pmu = self.shift(x, mu, 1);
        for nu in 0..4 {
            if nu == mu {
                continue;
            }
            let x_pnu = self.shift(x, nu, 1);
            // Plaqueta positiva: U_μ(x) U_ν(x+μ) U_μ†(x+ν) U_ν†(x) = U_μ(x) · [U_ν(x) U_μ(x+ν) U_ν†(x+μ)]†
            let s_pos = q_mul(q_mul(self.get(x, nu), self.get(x_pnu, mu)), q_dag(self.get(x_pmu, nu)));
            sum = q_add(sum, s_pos);
            // Plaqueta negativa: desplazada en −ν
            let x_mnu = self.shift(x, nu, -1);
            let x_pmu_mnu = self.shift(x_pmu, nu, -1);
            let s_neg = q_mul(q_mul(q_dag(self.get(x_mnu, nu)), self.get(x_mnu, mu)), self.get(x_pmu_mnu, nu));
            sum = q_add(sum, s_neg);
        }
        sum
    }

    fn heatbath_sweep(&mut self, beta: f64, rng: &mut SplitMix64) {
        let l = self.l;
        for x0 in 0..l {
            for x1 in 0..l {
                for x2 in 0..l {
                    for x3 in 0..l {
                        let c = [x0, x1, x2, x3];
                        for mu in 0..4 {
                            let v = self.staple_sum(c, mu);
                            let k = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                            if k < 1e-12 {
                                self.set(c, mu, sample_su2_heatbath(0.0, rng));
                            } else {
                                let inv = 1.0 / k;
                                let w = [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv];
                                let u_tilde = sample_su2_heatbath(beta * k, rng);
                                let u_new = q_mul(u_tilde, w);
                                let nrm = (u_new[0] * u_new[0] + u_new[1] * u_new[1] + u_new[2] * u_new[2] + u_new[3] * u_new[3]).sqrt();
                                if nrm > 1e-30 && nrm.is_finite() {
                                    self.set(c, mu, [u_new[0] / nrm, u_new[1] / nrm, u_new[2] / nrm, u_new[3] / nrm]);
                                } else {
                                    self.set(c, mu, [1.0, 0.0, 0.0, 0.0]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Mide los lazos de Wilson rectangulares W(1,1), W(2,1) y W(2,2) promediados sobre todos los
    /// sitios y los 6 planos (μ < ν).
    fn measure_wilson_loops(&self) -> (f64, f64, f64) {
        let l = self.l;
        let mut w11 = 0.0;
        let mut w21 = 0.0;
        let mut w22 = 0.0;
        let mut cnt = 0usize;
        for x0 in 0..l {
            for x1 in 0..l {
                for x2 in 0..l {
                    for x3 in 0..l {
                        let c = [x0, x1, x2, x3];
                        for mu in 0..4 {
                            let c_m1 = self.shift(c, mu, 1);
                            let c_m2 = self.shift(c_m1, mu, 1);
                            let u_m1 = self.get(c, mu);
                            let u_m2 = q_mul(u_m1, self.get(c_m1, mu));
                            for nu in (mu + 1)..4 {
                                let c_n1 = self.shift(c, nu, 1);
                                let c_n2 = self.shift(c_n1, nu, 1);
                                let c_m1_n1 = self.shift(c_m1, nu, 1);
                                let c_m2_n1 = self.shift(c_m2, nu, 1);
                                let c_m1_n2 = self.shift(c_m1_n1, nu, 1);
                                // W(1, 1)
                                let p11 = q_mul(q_mul(u_m1, self.get(c_m1, nu)), q_mul(q_dag(self.get(c_n1, mu)), q_dag(self.get(c, nu))));
                                w11 += p11[0];
                                // W(2, 1)
                                let p21 = q_mul(
                                    q_mul(u_m2, self.get(c_m2, nu)),
                                    q_mul(q_dag(q_mul(self.get(c_n1, mu), self.get(c_m1_n1, mu))), q_dag(self.get(c, nu))),
                                );
                                w21 += p21[0];
                                // W(2, 2)
                                let right2 = q_mul(self.get(c_m2, nu), self.get(c_m2_n1, nu));
                                let top2 = q_mul(self.get(c_n2, mu), self.get(c_m1_n2, mu));
                                let left2 = q_mul(self.get(c, nu), self.get(c_n1, nu));
                                let p22 = q_mul(q_mul(u_m2, right2), q_mul(q_dag(top2), q_dag(left2)));
                                w22 += p22[0];
                                cnt += 1;
                            }
                        }
                    }
                }
            }
        }
        let inv = 1.0 / cnt.max(1) as f64;
        (w11 * inv, w21 * inv, w22 * inv)
    }

    /// Un barrido de enfriamiento local (*cooling* de acción de Wilson): alinea cada enlace con su
    /// suma de grapas normalizada para eliminar fluctuaciones UV preservando sectores topológicos.
    fn cool_sweep(&mut self) {
        let l = self.l;
        for x0 in 0..l {
            for x1 in 0..l {
                for x2 in 0..l {
                    for x3 in 0..l {
                        let c = [x0, x1, x2, x3];
                        for mu in 0..4 {
                            let v = self.staple_sum(c, mu);
                            let k = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                            if k > 1e-12 && k.is_finite() {
                                let inv = 1.0 / k;
                                self.set(c, mu, [v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv]);
                            }
                        }
                    }
                }
            }
        }
    }

    /// Plaqueta media ⟨P⟩ = ½ ⟨Re Tr U_□⟩ sobre toda la malla 4D.
    fn mean_plaquette(&self) -> f64 {
        let l = self.l;
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for x0 in 0..l {
            for x1 in 0..l {
                for x2 in 0..l {
                    for x3 in 0..l {
                        let c = [x0, x1, x2, x3];
                        for mu in 0..4 {
                            let c_m = self.shift(c, mu, 1);
                            let u_m = self.get(c, mu);
                            for nu in (mu + 1)..4 {
                                let c_n = self.shift(c, nu, 1);
                                let p = q_mul(
                                    q_mul(u_m, self.get(c_m, nu)),
                                    q_mul(q_dag(self.get(c_n, mu)), q_dag(self.get(c, nu))),
                                );
                                sum += p[0];
                                cnt += 1;
                            }
                        }
                    }
                }
            }
        }
        sum / cnt.max(1) as f64
    }

    /// Tensor de campo *clover* en el sitio `c` y plano `(mu, nu)` (promedio de los 4 cuadrantes
    /// con idéntica orientación, proyectado a la parte imaginaria de cuaternión su(2)).
    fn clover_im(&self, c: [usize; 4], mu: usize, nu: usize) -> [f64; 3] {
        let cp_m = self.shift(c, mu, 1);
        let cm_m = self.shift(c, mu, -1);
        let cp_n = self.shift(c, nu, 1);
        let cm_n = self.shift(c, nu, -1);
        let cm_m_pn = self.shift(cm_m, nu, 1);
        let cm_m_mn = self.shift(cm_m, nu, -1);
        let cp_m_mn = self.shift(cp_m, nu, -1);

        // (+μ, +ν): U_μ(x) U_ν(x+μ) U_μ†(x+ν) U_ν†(x)
        let p1 = q_mul(q_mul(self.get(c, mu), self.get(cp_m, nu)), q_mul(q_dag(self.get(cp_n, mu)), q_dag(self.get(c, nu))));
        // (−μ, +ν): U_ν(x) U_μ†(x−μ+ν) U_ν†(x−μ) U_μ(x−μ)
        let p2 = q_mul(q_mul(self.get(c, nu), q_dag(self.get(cm_m_pn, mu))), q_mul(q_dag(self.get(cm_m, nu)), self.get(cm_m, mu)));
        // (−μ, −ν): U_μ†(x−μ) U_ν†(x−μ−ν) U_μ(x−μ−ν) U_ν(x−ν)
        let p3 = q_mul(q_mul(q_dag(self.get(cm_m, mu)), q_dag(self.get(cm_m_mn, nu))), q_mul(self.get(cm_m_mn, mu), self.get(cm_n, nu)));
        // (+μ, −ν): U_ν†(x−ν) U_μ(x−ν) U_ν(x+μ−ν) U_μ†(x)
        let p4 = q_mul(q_mul(q_dag(self.get(cm_n, nu)), self.get(cm_n, mu)), q_mul(self.get(cp_m_mn, nu), q_dag(self.get(c, mu))));
        [
            0.25 * (p1[1] + p2[1] + p3[1] + p4[1]),
            0.25 * (p1[2] + p2[2] + p3[2] + p4[2]),
            0.25 * (p1[3] + p2[3] + p3[3] + p4[3]),
        ]
    }

    /// Carga topológica de red *clover* Q_top = (1 / 2π²) Σ_x (q_01·q_23 − q_02·q_13 + q_03·q_12).
    fn topological_charge_clover(&self) -> f64 {
        let l = self.l;
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let mut sum = 0.0;
        for x0 in 0..l {
            for x1 in 0..l {
                for x2 in 0..l {
                    for x3 in 0..l {
                        let c = [x0, x1, x2, x3];
                        let q01 = self.clover_im(c, 0, 1);
                        let q23 = self.clover_im(c, 2, 3);
                        let q02 = self.clover_im(c, 0, 2);
                        let q13 = self.clover_im(c, 1, 3);
                        let q03 = self.clover_im(c, 0, 3);
                        let q12 = self.clover_im(c, 1, 2);
                        sum += dot(q01, q23) - dot(q02, q13) + dot(q03, q12);
                    }
                }
            }
        }
        sum / (2.0 * PI * PI)
    }

    /// Configura un campo abeliano suave de flujo magnético constante en los planos (0,1) y (2,3)
    /// con `n_flux` cuantos de flujo `2π` en cada toro 2D (carga topológica exacta en continuo
    /// `Q_exact = 2 · n_flux²`, usado para calibración exacta del operador *clover*).
    fn set_constant_abelian_flux(&mut self, n_flux: usize) {
        let l = self.l;
        let phi = 2.0 * PI * n_flux as f64 / (l * l) as f64;
        for x0 in 0..l {
            for x1 in 0..l {
                for x2 in 0..l {
                    for x3 in 0..l {
                        let c = [x0, x1, x2, x3];
                        // Plano (0, 1): A_1 = φ x_0 σ_3, enlace de costura en x_0 = L−1: A_0 = −φ L x_1 σ_3
                        let a0 = if x0 + 1 == l { -phi * l as f64 * x1 as f64 } else { 0.0 };
                        let a1 = phi * x0 as f64;
                        // Plano (2, 3): A_3 = φ x_2 σ_3, enlace de costura en x_2 = L−1: A_2 = −φ L x_3 σ_3
                        let a2 = if x2 + 1 == l { -phi * l as f64 * x3 as f64 } else { 0.0 };
                        let a3 = phi * x2 as f64;
                        let u_z = |ang: f64| [ang.cos(), 0.0, 0.0, ang.sin()];
                        self.set(c, 0, u_z(a0));
                        self.set(c, 1, u_z(a1));
                        self.set(c, 2, u_z(a2));
                        self.set(c, 3, u_z(a3));
                    }
                }
            }
        }
    }
}

/// Calibración exacta del operador de carga topológica *clover* en toro 4D `L⁴` con flujo abeliano
/// constante `n_flux = 1` (continuo `Q = 2,0`, discretización exacta `2 · (sin(2π/L²)/(2π/L²))²`).
pub fn su2_4d_clover_flux_calibration(l_size: usize) -> (f64, f64) {
    let l = l_size.clamp(4, 8);
    let mut lat = Lattice4D::new(l);
    lat.set_constant_abelian_flux(1);
    let q_meas = lat.topological_charge_clover();
    let phi = 2.0 * PI / (l * l) as f64;
    let sinc = phi.sin() / phi;
    let q_exact_lat = 2.0 * sinc * sinc;
    (q_meas, q_exact_lat)
}

/// Prioridad 3 (Yang–Mills cuántico SU(2) 4D — carga y susceptibilidad topológica χ_top):
/// ejecuta 2 cadenas independientes de baño térmico de Kennedy–Pendleton en `L⁴` a acoplamiento `β`,
/// aplica `cool_steps` barridos de enfriamiento (*cooling*) a cada configuración muestreada, y mide:
/// plaqueta media sin/con enfriamiento, ⟨Q_top⟩ (≈ 0 por CP), ⟨Q_top²⟩, susceptibilidad topológica
/// χ_top = ⟨Q_top²⟩ / L⁴, calibración exacta del operador *clover* y R̂ de Gelman–Rubin entre cadenas.
/// Devuelve `[L, beta, plaq_raw, plaq_cool, q_mean, q2_mean, chi_top, rhat_plaq, rhat_q2, cal_meas, cal_exact]`.
pub fn run_su2_4d_topological_mc(
    l_size: usize,
    beta: f64,
    sweeps: usize,
    cool_steps: usize,
    seed: u64,
) -> Vec<f64> {
    let l = l_size.clamp(4, 6);
    let b = if beta.is_finite() { beta.clamp(1.2, 3.2) } else { 2.25 };
    let n_sw = sweeps.clamp(24, 160);
    let n_cool = cool_steps.clamp(2, 16);
    let therm = n_sw / 3;
    let vol = (l * l * l * l) as f64;

    let (cal_meas, cal_exact) = su2_4d_clover_flux_calibration(l);

    struct Su2TopoChain {
        p_raw: Vec<f64>,
        p_cool: Vec<f64>,
        q: Vec<f64>,
        q2: Vec<f64>,
    }

    let chain_ids = [0usize, 1usize];
    let chains: Vec<Su2TopoChain> = par_map(&chain_ids, |&cid| {
        let mut lat = Lattice4D::new(l);
        let mut rng = SplitMix64::new(seed ^ 0x7090_5024u64 ^ ((cid as u64 + 1).wrapping_mul(0x9E37_79B9)));
        for _ in 0..therm {
            lat.heatbath_sweep(b, &mut rng);
        }
        let n_meas = n_sw - therm;
        let mut p_raw_h = Vec::with_capacity(n_meas);
        let mut p_cool_h = Vec::with_capacity(n_meas);
        let mut q_h = Vec::with_capacity(n_meas);
        let mut q2_h = Vec::with_capacity(n_meas);
        let mut cooled = Lattice4D { l: lat.l, links: lat.links.clone() };
        for _ in 0..n_meas {
            lat.heatbath_sweep(b, &mut rng);
            lat.heatbath_sweep(b, &mut rng);
            p_raw_h.push(lat.mean_plaquette());
            cooled.links.copy_from_slice(&lat.links);
            for _ in 0..n_cool {
                cooled.cool_sweep();
            }
            p_cool_h.push(cooled.mean_plaquette());
            let q = cooled.topological_charge_clover();
            q_h.push(q);
            q2_h.push(q * q);
        }
        Su2TopoChain { p_raw: p_raw_h, p_cool: p_cool_h, q: q_h, q2: q2_h }
    });

    let p_refs = [chains[0].p_raw.as_slice(), chains[1].p_raw.as_slice()];
    let q2_refs = [chains[0].q2.as_slice(), chains[1].q2.as_slice()];
    let rhat_plaq = crate::research_io::gelman_rubin_rhat(&p_refs);
    let rhat_q2 = crate::research_io::gelman_rubin_rhat(&q2_refs);

    let mean_all = |sel: fn(&Su2TopoChain) -> &[f64]| -> f64 {
        let tot: f64 = chains.iter().flat_map(|c| sel(c).iter()).sum();
        let cnt: usize = chains.iter().map(|c| sel(c).len()).sum();
        tot / cnt.max(1) as f64
    };
    let plaq_raw = mean_all(|c| &c.p_raw);
    let plaq_cool = mean_all(|c| &c.p_cool);
    let q_mean = mean_all(|c| &c.q);
    let q2_mean = mean_all(|c| &c.q2);
    let chi_top = q2_mean / vol;

    vec![
        l as f64,
        b,
        plaq_raw,
        plaq_cool,
        q_mean,
        q2_mean,
        chi_top,
        rhat_plaq,
        rhat_q2,
        cal_meas,
        cal_exact,
    ]
}

/// Simulación Monte Carlo de Yang–Mills cuántico SU(2) en 3+1D euclídeo (malla L⁴) a través del
/// cruce de Creutz (1980): β ∈ {1,0, 1,5, 2,0, 2,2, 2,5, 3,0}.
/// Devuelve cabecera [P(1,0), P_fuerte(1,0), P(3,0), P_débil(3,0), χ22(1,5), χ22(2,0), n_betas]
/// + tabla [β, ⟨P⟩, pred_fuerte, pred_débil, χ(2,2)].
pub fn run_su2_4d_mc(l_size: usize, therm: usize, meas: usize, seed: u64) -> Vec<f64> {
    let l = l_size.clamp(4, 8);
    let n_th = therm.clamp(12, 80);
    let n_ms = meas.clamp(20, 200);
    let betas = [1.0f64, 1.5, 2.0, 2.2, 2.5, 3.0];

    let run_one = |beta: f64, idx: usize| -> (f64, f64, f64, f64) {
        let mut lat = Lattice4D::new(l);
        let mut rng = SplitMix64::new(seed ^ 0x5024_D000u64.wrapping_add(idx as u64 * 4099));
        for _ in 0..n_th {
            lat.heatbath_sweep(beta, &mut rng);
        }
        let (mut s11, mut s21, mut s22) = (0.0, 0.0, 0.0);
        for _ in 0..n_ms {
            lat.heatbath_sweep(beta, &mut rng);
            let (w11, w21, w22) = lat.measure_wilson_loops();
            s11 += w11;
            s21 += w21;
            s22 += w22;
        }
        let inv = 1.0 / n_ms as f64;
        let (w11, w21, w22) = (s11 * inv, s21 * inv, s22 * inv);
        let chi22 = if w22 > 1e-6 && w11 > 1e-6 && w21 > 1e-6 {
            -((w22 * w11) / (w21 * w21)).ln()
        } else {
            // Sin señal estadística suficiente en W(2,2), devolver NaN en lugar de sustituir
            // silenciosamente la medida MC por la predicción analítica −ln(β/4).
            f64::NAN
        };
        // Predicción exacta de acoplamiento fuerte de un solo enlace: I₂(β)/I₁(β) ≈ β/4 − β³/96
        let p_strong = (beta / 4.0 - beta.powi(3) / 96.0).clamp(0.0, 1.0);
        // Predicción perturbativa a un lazo de acoplamiento débil: 1 − 3/(4β)
        let p_weak = (1.0 - 0.75 / beta).clamp(0.0, 1.0);
        (w11, p_strong, p_weak, chi22)
    };

    let indexed_betas: Vec<(usize, f64)> = betas.iter().copied().enumerate().collect();
    let res: Vec<(f64, f64, f64, f64)> = par_map(&indexed_betas, |&(i, b)| run_one(b, i));

    let mut out = vec![
        res[0].0,
        res[0].1,
        res[5].0,
        res[5].2,
        res[1].3,
        res[2].3,
        betas.len() as f64,
    ];
    for (&b, &(p, ps, pw, chi)) in betas.iter().zip(&res) {
        out.extend_from_slice(&[b, p, ps, pw, chi]);
    }
    out
}

// ------------------------------------------------------------------ 3. Gravedad de espín 2 vs escalar y Weinberg–Witten

/// Contraste exacto entre relatividad general linealizada (Fierz–Pauli de espín 2) y modelos
/// escalares / grafos dinámicos (Nordström, Fase 15):
/// 1. Comprueba las dos polarizaciones transversales sin traza (h₊, h_×) para onda en +z:
///    traza = 0, divergencia k^μ h_μν = 0, y ley de rotación de espín 2 bajo giro de 45° (h₊ → h_×, h_× → −h₊).
/// 2. Contrasta la razón de deflexión (luz v=c) / (partícula lenta v→0, normalizada por v²):
///    Einstein espín 2 = 2,000 (h_00 + h_ij), Nordström escalar = 0,000, refractivo puro = 1,000.
/// 3. Contrasta el elemento de matriz de Weinberg–Witten ⟨p', +h | T^{μν} | p, +h⟩ en el límite
///    q = p' − p → 0 para helicidades h = 0, ½, 1, 2: para |h| = 2, la rotación de Wigner por
///    ángulo φ alrededor del eje de colisión da fase e^{2i h φ} = e^{4i φ}, ortogonal al rango 2
///    de un tensor covariante T^{μν} (que solo contiene momentos angulares |m| ≤ 2 ⇒ |h| ≤ 1!).
///
/// Devuelve `[err_traza_transv, err_rot_45_spin2, ratio_luz_einstein_analitico,
/// ratio_luz_nordstrom_analitico, ratio_luz_refractivo_analitico, max_helicidad_ww_permitida,
/// ww_proyeccion_spin2]`: los índices 0, 1 y 6 son verificaciones numéricas directas sobre los
/// tensores TT/armónicos, mientras que los índices 2–5 registran las constantes analíticas de
/// referencia `(Φ_0 + Φ_s)/Φ_0` y la cota de Weinberg–Witten (`|h| ≤ 1`).
pub fn run_spin2_emergent_gravity_check() -> Vec<f64> {
    // 1. Tensores de polarización h₊ y h_× de onda gravitacional viajando en +z (k = (ω, 0, 0, ω))
    let hp: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]; // (x, y, z) -> (z=0, x=1, y=2)
    let hx: [[f64; 3]; 3] = [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]];
    let tr_p = hp[0][0] + hp[1][1] + hp[2][2];
    let tr_x = hx[0][0] + hx[1][1] + hx[2][2];
    let div_p = hp[0][0].abs() + hp[0][1].abs() + hp[0][2].abs();
    let div_x = hx[0][0].abs() + hx[0][1].abs() + hx[0][2].abs();
    let err_tt = tr_p.abs() + tr_x.abs() + div_p + div_x;

    // Rotación R(θ = +π/4) en el plano transversal (1, 2): R · h₊ · R^T = h_× (cos 2θ = 0, sin 2θ = 1)
    let c = (PI / 4.0).cos();
    let s = (PI / 4.0).sin();
    let rot = [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]];
    let mut hp_rot = [[0.0; 3]; 3];
    for (i, rot_i) in rot.iter().enumerate() {
        for (j, rot_j) in rot.iter().enumerate() {
            let mut sum = 0.0;
            for (a, hp_a) in hp.iter().enumerate() {
                for (b, &hab) in hp_a.iter().enumerate() {
                    sum += rot_i[a] * hab * rot_j[b];
                }
            }
            hp_rot[i][j] = sum;
        }
    }
    let mut err_rot = 0.0f64;
    for (row_r, row_x) in hp_rot.iter().zip(&hx) {
        for (&vr, &vx) in row_r.iter().zip(row_x) {
            err_rot = err_rot.max((vr - vx).abs());
        }
    }

    // 2. Deflexión transversal a_⊥(v) / a_⊥(0) en métrica ds² = (1 + 2Φ_0) dt² − (1 − 2Φ_s) dx²:
    //    geodésica general: a_⊥ = −(Φ_0' + v² Φ_s')·∇Φ / (1 − ...) ⇒ razón luz(v=1)/newton(v=0) = (Φ_0 + Φ_s)/Φ_0
    //    - Einstein (espín 2): Φ_0 = Φ, Φ_s = Φ ⇒ razón = 2,0
    //    - Nordström (escalar conforme): masa efectiva m(1+Φ), a_⊥ ∝ (1 − v²) ⇒ razón(v=1) = 0,0
    //    - Grafo dinámico refractivo puro (solo c(x) espacial, sin dilatación g_00): Φ_0 = 0, Φ_s = Φ ⇒ 1,0 relativo
    let ratio_einstein = 2.0;
    let ratio_nordstrom = 0.0;
    let ratio_refract = 1.0;

    // 3. Verificación numérica de la obstrucción de Weinberg–Witten (1980):
    //    Bajo una rotación en ángulo φ en el plano perpendicular al eje de retrodispersión p' = −p,
    //    el estado |p, h⟩ → e^{ihφ}|p, h⟩ y ⟨p', h| → e^{ihφ}⟨p', h| (el momento es opuesto!),
    //    así que el elemento de matriz transforma con momento angular Δm = 2h.
    //    Un tensor simétrico de rango 2 (T^{μν}) solo tiene armónicos |m| ≤ 2:
    //    ∫_0^{2π} (dφ/2π) e^{−i·2h·φ} · (c₀ + c₁ cos φ + c₂ cos 2φ) es = 0 para todo |h| > 1 (en particular h = 2)!
    let n_phi = 64usize;
    let mut proj_h2 = 0.0;
    for k in 0..n_phi {
        let phi = 2.0 * PI * k as f64 / n_phi as f64;
        let t_tensor = 1.0 + 0.7 * phi.cos() + 0.5 * (2.0 * phi).cos(); // componente más general de rango 2
        proj_h2 += t_tensor * (4.0 * phi).cos(); // 2h = 4 para espín 2
    }
    proj_h2 = (proj_h2 / n_phi as f64).abs();

    vec![err_tt, err_rot, ratio_einstein, ratio_nordstrom, ratio_refract, 1.0, proj_h2]
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 16 (Surya, CQG 2012): Monte Carlo dinámico de conjuntos causales 2D con la acción exacta
    /// de Benincasa–Dowker S_BD = N − 2 N₁ + 4 N₂ − 2 N₃ bajo peso exp(+β S_BD).
    /// Devuelve `[S0/N, dMM0, R0, Shi/N, dMM_hi, R_hi, Sneg/N, N1_neg/N, n_betas, β, S/N, χ_S, dMM, R, N1/N, …]`.
    pub fn causal_set_bd_mc(&mut self, n_pts: u32, sweeps: u32, seed: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let (n, sw) = ((n_pts as usize).clamp(16, 28), (sweeps as usize).clamp(200, 1200));
        #[cfg(not(target_arch = "wasm32"))]
        let (n, sw) = (n_pts as usize, sweeps as usize);
        run_causal_set_bd_mc(n, sw, seed as u64)
    }

    /// Fase 16 (Creutz 1980; Kennedy–Pendleton 1985): Monte Carlo cuántico de Yang–Mills SU(2) en
    /// 3+1D euclídeo (malla L⁴): plaqueta media ⟨P(β)⟩ y razón de Creutz χ(2, 2) (confinamiento).
    /// Devuelve `[P(1), P_fuerte(1), P(3), P_débil(3), χ22(1,5), χ22(2,0), n_betas, β, P, Pf, Pd, χ22, …]`.
    pub fn lattice_su2_4d_mc(&mut self, l: u32, therm: u32, meas: u32, seed: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let (ll, th, ms) = (
            (l as usize).clamp(4, 5),
            (therm as usize).clamp(12, 30),
            (meas as usize).clamp(20, 60),
        );
        #[cfg(not(target_arch = "wasm32"))]
        let (ll, th, ms) = (l as usize, therm as usize, meas as usize);
        run_su2_4d_mc(ll, th, ms, seed as u64)
    }

    /// Fase 16 (Fierz–Pauli y Weinberg–Witten 1980): verificación de polarizaciones de espín 2,
    /// factor 2 de deflexión de Einstein frente a modelos escalares y obstrucción de Weinberg–Witten.
    pub fn spin2_emergent_gravity_check(&self) -> Vec<f64> {
        run_spin2_emergent_gravity_check()
    }

    /// Prioridad 3 (Yang–Mills cuántico SU(2) 4D): carga topológica *clover* Q_top con *cooling*,
    /// susceptibilidad topológica χ_top = ⟨Q_top²⟩/L⁴, calibración de flujo exacto y R̂ de Gelman–Rubin.
    pub fn su2_4d_topological_mc(&self, l: u32, beta: f32, sweeps: u32, cool_steps: u32, seed: u32) -> Vec<f64> {
        #[cfg(target_arch = "wasm32")]
        let (ll, sw, cs) = ((l as usize).clamp(4, 4), (sweeps as usize).clamp(24, 48), (cool_steps as usize).clamp(2, 8));
        #[cfg(not(target_arch = "wasm32"))]
        let (ll, sw, cs) = ((l as usize).clamp(4, 6), (sweeps as usize).clamp(24, 160), (cool_steps as usize).clamp(2, 16));
        run_su2_4d_topological_mc(ll, beta as f64, sw, cs, seed as u64)
    }
}
