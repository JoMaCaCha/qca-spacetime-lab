//! Función de Wigner exacta W(q, p), entropía de von Neumann y oscilador cuántico abierto en base de Fock.

use super::{
    add_lindblad_term, hermitian_op_norm_bound, mat_dag, mat_mul, mat_mul_into,
    CptpLindbladStepper, JumpKind, LindbladJump, LindbladScratch, C,
};
use crate::linalg::{expm_c64, hermitian_eigvals};
use crate::util::{clamp_finite, cx};
use std::f64::consts::PI;

/// Entropía exacta de von Neumann S_vN(ρ) = −Tr(ρ ln ρ) en nats de una matriz densidad
/// Calcula `(S_vN(ρ), λ_min(ρ))` de una matriz densidad hermítica `n × n` (fila mayor).
/// Si algún autovalor no es finito devuelve `(NaN, NaN)`; si `λ_min < -1e-4` (violación de
/// positividad física) devuelve `(NaN, λ_min)` en lugar de descartar silenciosamente autovalores negativos.
pub(super) fn hermitian_spectrum_stats(rho: &[C], n: usize) -> (f64, f64) {
    let Some(n2) = n.checked_mul(n) else {
        return (f64::NAN, f64::NAN);
    };
    if n == 0 || rho.len() < n2 {
        return (f64::NAN, f64::NAN);
    }
    let mut sym = vec![cx(0.0, 0.0); n2];
    for i in 0..n {
        let diag = rho[i * n + i].re;
        if !diag.is_finite() {
            return (f64::NAN, f64::NAN);
        }
        sym[i * n + i] = cx(diag, 0.0);
        for j in (i + 1)..n {
            let avg = (rho[i * n + j] + rho[j * n + i].conj()) * 0.5;
            if !(avg.re.is_finite() && avg.im.is_finite()) {
                return (f64::NAN, f64::NAN);
            }
            sym[i * n + j] = avg;
            sym[j * n + i] = avg.conj();
        }
    }
    let evals = hermitian_eigvals(sym, n);
    if evals.len() != n || !evals.iter().all(|v| v.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let mut min_eig = f64::INFINITY;
    let mut s = 0.0f64;
    for &lam in &evals {
        if lam < min_eig {
            min_eig = lam;
        }
        if lam > 1e-15 {
            s -= lam * lam.ln();
        }
    }
    if min_eig < -1e-4 {
        return (f64::NAN, min_eig);
    }
    (s.max(0.0), min_eig)
}

/// Entropía de von Neumann exacta `S_vN(ρ) = −Tr(ρ ln ρ)` (en nats) de una matriz densidad
/// hermítica `n × n` (fila mayor), diagonalizada con `hermitian_eigvals`.
/// Señala `NaN` explícito si `ρ` pierde positividad (`λ_min < -1e-4`).
pub(crate) fn von_neumann_entropy_hermitian(rho: &[C], n: usize) -> f64 {
    hermitian_spectrum_stats(rho, n).0
}

/// Evalúa la función de Wigner exacta W(q, p) de una matriz densidad ρ en base de Fock (n × n)
/// mediante la recurrencia escalada sin desbordamiento de polinomios de Laguerre asociados,
/// precalculando raíces/factores y explotando la simetría radial D₄ (8×) para cualquier ρ compleja.
/// Devuelve `(grid, w_neg, w_min, int_w, s_wig_pos)` donde `s_wig_pos = −∬_{W>0} W ln(2π W) dq dp`
/// coincide con la entropía diferencial clásica de espacio de fases (en celdas de Planck 2πħ)
/// cuando W(q, p) ≥ 0.
pub(crate) fn eval_wigner_grid(rho: &[C], n_fock: usize, grid_n: usize, lim: f64) -> (Vec<f64>, f64, f64, f64, f64) {
    let grid_n = grid_n.max(2);
    if n_fock == 0 || rho.len() < n_fock.saturating_mul(n_fock) {
        return (vec![0.0f64; grid_n.saturating_mul(grid_n)], 0.0, 0.0, 0.0, 0.0);
    }
    if !lim.is_finite() || lim <= 0.0 {
        return (vec![f64::NAN; grid_n.saturating_mul(grid_n)], f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let dq = 2.0 * lim / (grid_n - 1) as f64;
    let mut log_fact = vec![0.0f64; n_fock + 1];
    let mut sqrt_tab = vec![0.0f64; n_fock + 1];
    let mut inv_sqrt = vec![0.0f64; n_fock + 1];
    for k in 1..=n_fock {
        let kf = k as f64;
        log_fact[k] = log_fact[k - 1] + kf.ln();
        sqrt_tab[k] = kf.sqrt();
        inv_sqrt[k] = 1.0 / sqrt_tab[k];
    }
    let mut grid = vec![0.0f64; grid_n * grid_n];
    let mut cos_k = vec![0.0f64; n_fock];
    let mut sin_k = vec![0.0f64; n_fock];
    let mut a_rad = vec![0.0f64; n_fock];
    let mut b_rad = vec![0.0f64; n_fock];
    let inv_pi = 1.0 / PI;
    let half = grid_n.div_ceil(2);

    // Recorre solo el octante fundamental 0 ≤ iy ≤ ix < ceil(grid_n/2): los hasta 8 puntos de la
    // órbita D₄ comparten exactamente el mismo radio r² = q² + p², así que las sumas radiales O(n_fock²)
    // (a_rad[k], b_rad[k]) se evalúan una única vez y las 8 fases angulares se reconstruyen en O(n_fock).
    for iy in 0..half {
        let p = -lim + iy as f64 * dq;
        let my = grid_n - 1 - iy;
        for ix in iy..half {
            let q = -lim + ix as f64 * dq;
            let mx = grid_n - 1 - ix;
            let r2 = q * q + p * p;
            let x = 2.0 * r2;
            let u = x.sqrt();
            let ex = (-0.5 * x).exp();
            let use_mul_rec = ex > 1e-250;
            let ln_u = if !use_mul_rec && u >= 1e-30 { u.ln() } else { 0.0 };

            let mut f0_rec = ex;
            for k in 0..n_fock {
                let f0 = if k == 0 {
                    ex
                } else if u < 1e-30 {
                    0.0
                } else if use_mul_rec {
                    f0_rec *= u * inv_sqrt[k];
                    f0_rec
                } else {
                    (-0.5 * x + (k as f64) * ln_u - 0.5 * log_fact[k]).exp()
                };
                let mut f_prev2 = 0.0;
                let mut f_prev1 = f0;
                let mut ak = 0.0;
                let mut bk = 0.0;
                let mut sign = 1.0;
                let kf = k as f64;
                for m in 0..(n_fock - k) {
                    let fm = if m == 0 {
                        f0
                    } else if m == 1 {
                        (1.0 + kf - x) * inv_sqrt[1 + k] * f0
                    } else {
                        let mf = m as f64;
                        let inv_d = inv_sqrt[m] * inv_sqrt[m + k];
                        let prev2_c = sqrt_tab[m - 1] * sqrt_tab[m - 1 + k];
                        ((2.0 * mf - 1.0 + kf - x) * f_prev1 - prev2_c * f_prev2) * inv_d
                    };
                    if m >= 1 {
                        f_prev2 = f_prev1;
                        f_prev1 = fm;
                    }
                    let r_mn = rho[m * n_fock + (m + k)];
                    let sfm = sign * fm;
                    ak += sfm * r_mn.re;
                    bk += sfm * r_mn.im;
                    sign = -sign;
                }
                a_rad[k] = ak;
                b_rad[k] = bk;
            }

            let (ct, st) = if r2 > 1e-30 {
                let r = r2.sqrt();
                (q / r, p / r)
            } else {
                (1.0, 0.0)
            };
            cos_k[0] = 1.0;
            sin_k[0] = 0.0;
            for k in 1..n_fock {
                cos_k[k] = cos_k[k - 1] * ct - sin_k[k - 1] * st;
                sin_k[k] = sin_k[k - 1] * ct + cos_k[k - 1] * st;
            }

            // Reconstrucción exacta de los 8 puntos de la órbita D₄:
            //   w0:(q,p)  w1:(q,-p)  w2:(-q,p)  w3:(-q,-p)
            //   w4:(p,q)  w5:(-p,q)  w6:(p,-q)  w7:(-p,-q)
            let mut w = [a_rad[0]; 8];
            for k in 1..n_fock {
                let ak = 2.0 * a_rad[k];
                let bk = 2.0 * b_rad[k];
                let c = cos_k[k];
                let s = sin_k[k];
                let t_plus = ak * c - bk * s;
                let t_minus = ak * c + bk * s;
                w[0] += t_plus;
                w[1] += t_minus;
                if (k & 1) == 0 {
                    w[2] += t_minus;
                    w[3] += t_plus;
                } else {
                    w[2] -= t_minus;
                    w[3] -= t_plus;
                }
                match k & 3 {
                    0 => {
                        w[4] += t_minus;
                        w[5] += t_plus;
                        w[6] += t_plus;
                        w[7] += t_minus;
                    }
                    1 => {
                        let u_plus = ak * s - bk * c;
                        let u_minus = ak * s + bk * c;
                        w[4] += u_plus;
                        w[5] -= u_minus;
                        w[6] += u_minus;
                        w[7] -= u_plus;
                    }
                    2 => {
                        w[4] -= t_minus;
                        w[5] -= t_plus;
                        w[6] -= t_plus;
                        w[7] -= t_minus;
                    }
                    _ => {
                        let u_plus = ak * s - bk * c;
                        let u_minus = ak * s + bk * c;
                        w[4] -= u_plus;
                        w[5] += u_minus;
                        w[6] -= u_minus;
                        w[7] += u_plus;
                    }
                }
            }
            for v in &mut w {
                *v *= inv_pi;
            }
            grid[iy * grid_n + ix] = w[0];
            grid[my * grid_n + ix] = w[1];
            grid[iy * grid_n + mx] = w[2];
            grid[my * grid_n + mx] = w[3];
            grid[ix * grid_n + iy] = w[4];
            grid[ix * grid_n + my] = w[5];
            grid[mx * grid_n + iy] = w[6];
            grid[mx * grid_n + my] = w[7];
        }
    }

    let mut w_min = f64::INFINITY;
    let mut int_w = 0.0;
    let mut int_abs = 0.0;
    let mut s_wig_pos = 0.0;
    let two_pi = 2.0 * PI;
    let dq2 = dq * dq;
    for iy in 0..grid_n {
        let wy = if iy == 0 || iy + 1 == grid_n { 0.5 } else { 1.0 } * dq2;
        let row = iy * grid_n;
        for ix in 0..grid_n {
            let w_val = grid[row + ix];
            if w_val.is_nan() || w_val < w_min {
                w_min = w_val;
            }
            let wx = if ix == 0 || ix + 1 == grid_n { 0.5 } else { 1.0 };
            let wt = wx * wy;
            int_w += wt * w_val;
            int_abs += wt * w_val.abs();
            if w_val > 1e-15 {
                s_wig_pos -= wt * w_val * (two_pi * w_val).ln();
            }
        }
    }
    // Negatividad de Kenfack–Życzkowski invariante al recorte de colas en la caja finita:
    // ∫(|W| − W) = −2 ∫_{W<0} W (coincide con ∫|W| − 1 cuando ∫W = 1).
    let neg = crate::util::max_propagating_nan(int_abs - int_w, 0.0);
    (grid, neg, w_min, int_w, s_wig_pos)
}

/// Configuración del oscilador cuántico abierto en base de Fock (función de Wigner).
#[derive(Clone, Copy)]
pub struct WignerOscConfig {
    pub omega: f64,
    pub xi: f64,
    pub g3: f64,
    pub g4: f64,
    pub gamma_phi: f64,
    pub gamma_th: f64,
    pub n_th: f64,
    pub init_kind: u32,
    pub alpha0: f64,
    pub t_max: f64,
    pub steps: usize,
    pub grid_n: usize,
    pub lim: f64,
}

/// Operadores canónicos del oscilador armónico en base de Fock truncada a `nf` niveles.
pub(super) struct FockBasisOps {
    a_op: Vec<C>,
    adag_op: Vec<C>,
    pub(super) q_op: Vec<C>,
    pub(super) p_op: Vec<C>,
    pub(super) q2: Vec<C>,
    pub(super) p2: Vec<C>,
    pub(super) n_op: Vec<C>,
    pub(super) a_adag: Vec<C>,
}

impl FockBasisOps {
    pub(super) fn new(nf: usize) -> Self {
        if nf == 0 {
            return Self {
                a_op: Vec::new(),
                adag_op: Vec::new(),
                q_op: Vec::new(),
                p_op: Vec::new(),
                q2: Vec::new(),
                p2: Vec::new(),
                n_op: Vec::new(),
                a_adag: Vec::new(),
            };
        }
        let nf2 = nf * nf;
        let inv_s2 = 1.0 / 2.0f64.sqrt();
        let mut a_op = vec![cx(0.0, 0.0); nf2];
        for n in 0..nf.saturating_sub(1) {
            a_op[n * nf + (n + 1)] = cx(((n + 1) as f64).sqrt(), 0.0);
        }
        let adag_op = mat_dag(&a_op, nf);
        let mut q_op = vec![cx(0.0, 0.0); nf2];
        let mut p_op = vec![cx(0.0, 0.0); nf2];
        for (((q, p), &a), &ad) in q_op.iter_mut().zip(&mut p_op).zip(&a_op).zip(&adag_op) {
            *q = (a + ad) * inv_s2;
            *p = cx(0.0, inv_s2) * (ad - a);
        }
        let q2 = mat_mul(&q_op, &q_op, nf);
        let p2 = mat_mul(&p_op, &p_op, nf);
        let n_op = mat_mul(&adag_op, &a_op, nf);
        let a_adag = mat_mul(&a_op, &adag_op, nf);
        Self { a_op, adag_op, q_op, p_op, q2, p2, n_op, a_adag }
    }
}

/// Construye un estado puro normalizado en base de Fock (`init_kind`: 0 = vacío, 1 = coherente `|α₀⟩`,
/// 2 = gato par `(|α₀⟩ + |−α₀⟩)/√N`) y su matriz densidad `ρ = |ψ₀⟩⟨ψ₀|`.
pub(super) fn build_fock_pure_density(nf: usize, init_kind: u32, alpha0: f64) -> (Vec<C>, Vec<C>) {
    if nf == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut psi0 = vec![cx(0.0, 0.0); nf];
    match init_kind {
        1 => {
            let mut coef = (-0.5 * alpha0 * alpha0).exp();
            psi0[0] = cx(coef, 0.0);
            for (n, slot) in psi0.iter_mut().enumerate().skip(1) {
                coef *= alpha0 / (n as f64).sqrt();
                *slot = cx(coef, 0.0);
            }
        }
        2 => {
            let mut coef = (-0.5 * alpha0 * alpha0).exp();
            psi0[0] = cx(2.0 * coef, 0.0);
            for (n, slot) in psi0.iter_mut().enumerate().skip(1) {
                coef *= alpha0 / (n as f64).sqrt();
                if n.is_multiple_of(2) {
                    *slot = cx(2.0 * coef, 0.0);
                }
            }
        }
        _ => {
            psi0[0] = cx(1.0, 0.0);
        }
    }
    let nrm: f64 = psi0.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt().max(1e-30);
    for z in psi0.iter_mut() {
        *z /= nrm;
    }
    let mut rho = vec![cx(0.0, 0.0); nf * nf];
    for i in 0..nf {
        for j in 0..nf {
            rho[i * nf + j] = psi0[i] * psi0[j].conj();
        }
    }
    (psi0, rho)
}

/// Ejecuta un intento de subpaso CPTP de 2.º orden y verifica finitud, traza, pureza y diagonal ≥ −1e-6.
#[allow(clippy::too_many_arguments)]
pub(super) fn cptp_try_step(
    stepper: &mut CptpLindbladStepper,
    rho: &[C],
    cand: &mut [C],
    step_h: f64,
    h_op: Option<&[C]>,
    jumps: &[LindbladJump<'_>],
    nf: usize,
    sc: &mut LindbladScratch,
) -> bool {
    if !stepper.prepare(step_h, h_op, jumps, sc) {
        return false;
    }
    stepper.step(rho, cand, step_h, jumps, sc);
    if !cand.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return false;
    }
    let mut tr_c = 0.0;
    let mut min_diag = f64::INFINITY;
    for i in 0..nf {
        let d = cand[i * nf + i].re;
        tr_c += d;
        min_diag = min_diag.min(d);
    }
    let pur_c: f64 = cand.iter().map(|z| z.norm_sqr()).sum();
    (tr_c - 1.0).abs() <= 1e-4 && pur_c <= 1.0 + 1e-4 && min_diag >= -1e-6
}

/// Valor esperado real `Re Tr(op · rho)` de un operador `nf × nf`.
#[inline]
pub(super) fn expect_real_op(op: &[C], rho: &[C], nf: usize) -> f64 {
    let mut s = 0.0;
    for i in 0..nf {
        for j in 0..nf {
            s += (op[i * nf + j] * rho[j * nf + i]).re;
        }
    }
    s
}

/// Presupuesto de subpasos CPTP en `wasm32` diferenciado entre la ruta diagonal O(N²) y la densa O(N³) (P1-5).
#[cfg_attr(not(any(target_arch = "wasm32", all(test, feature = "research-batch"))), allow(dead_code))]
pub(crate) fn wigner_max_substeps_wasm(nf: usize, is_diagonal: bool) -> usize {
    if is_diagonal {
        120_000
    } else if nf > 24 {
        16_000
    } else {
        30_000
    }
}

/// Calcula el número inicial total de subpasos directamente sobre `t_max` sin cuantizar por paso externo (P1-5).
#[inline]
pub(crate) fn wigner_initial_substeps(t_max: f64, steps: usize, eff_norm: f64) -> usize {
    let n_sub_phys = if eff_norm > 0.0 && eff_norm.is_finite() {
        ((t_max * eff_norm) / 0.8).ceil().max(1.0) as usize
    } else {
        1usize
    };
    n_sub_phys.max(steps.clamp(1, 200))
}

/// Evolución Lindblad en base de Fock (N_F = 24) con compresión ξ, no linealidad g₃ q³ + g₄ q⁴,
/// desfase γ_φ D[q] y baño térmico γ_th [(n_th+1) D[a] + n_th D[a†]].
/// `init_kind`: 0 = vacío |0⟩, 1 = coherente |α₀⟩, 2 = gato de Schrödinger (|α₀⟩ + |−α₀⟩)/√N.
pub fn run_wigner_open_oscillator(cfg: WignerOscConfig) -> (Vec<f64>, Vec<f64>) {
    let omega = clamp_finite(cfg.omega, 0.0, 20.0, 1.0);
    let xi = clamp_finite(cfg.xi, -5.0, 5.0, 0.0);
    let g3 = clamp_finite(cfg.g3, -2.0, 2.0, 0.0);
    let g4 = clamp_finite(cfg.g4, -2.0, 2.0, 0.0);
    let gamma_phi = clamp_finite(cfg.gamma_phi, 0.0, 20.0, 0.0);
    let gamma_th = clamp_finite(cfg.gamma_th, 0.0, 20.0, 0.0);
    let n_th = clamp_finite(cfg.n_th, 0.0, 10.0, 0.0);
    let init_kind = cfg.init_kind;
    let alpha0 = clamp_finite(cfg.alpha0, -4.0, 4.0, 0.0);
    let t_max = clamp_finite(cfg.t_max, 0.0, 40.0, 1.0);
    let steps = cfg.steps.clamp(1, 4000);
    let grid_n = cfg.grid_n.clamp(16, 96);
    let lim = clamp_finite(cfg.lim, 2.0, 8.0, 4.0);

    #[cfg(target_arch = "wasm32")]
    let nf: usize = if n_th > 3.0 || alpha0.abs() > 2.5 { 32 } else { 24 };
    #[cfg(not(target_arch = "wasm32"))]
    let nf: usize = if n_th > 3.0 || alpha0.abs() > 2.5 { 40 } else { 24 };
    let nf2 = nf * nf;
    let fock = FockBasisOps::new(nf);
    let q3 = mat_mul(&fock.q2, &fock.q_op, nf);
    let q4 = mat_mul(&fock.q2, &fock.q2, nf);
    let a2 = mat_mul(&fock.a_op, &fock.a_op, nf);
    let adag2 = mat_mul(&fock.adag_op, &fock.adag_op, nf);

    // Hamiltoniano hermítico H = ω a†a + (iξ/2)(a†² − a²) + g₃ q³ + g₄ q⁴
    let mut h_op = vec![cx(0.0, 0.0); nf2];
    for n in 0..nf {
        h_op[n * nf + n] += cx(omega * n as f64, 0.0);
    }
    for ((((h, &ad2), &a2_v), &q3_v), &q4_v) in h_op.iter_mut().zip(&adag2).zip(&a2).zip(&q3).zip(&q4) {
        *h += cx(0.0, 0.5 * xi) * (ad2 - a2_v) + q3_v * g3 + q4_v * g4;
    }

    // Estado inicial |ψ₀⟩ y matriz densidad ρ₀ = |ψ₀⟩⟨ψ₀| en base de Fock
    let (psi0, mut rho) = build_fock_pure_density(nf, init_kind, alpha0);

    // Cota superior rigurosa de la norma del Liouvilliano completo:
    //   ‖L‖ ≤ 2‖H‖_∞ + 2 γ_φ ‖q²‖_∞ + 2 γ_th (n_th + 1) ‖a†a‖_∞ + 2 γ_th n_th ‖aa†‖_∞
    // incluyendo todos los términos anarmónicos g₃ q³ + g₄ q⁴ y todos los disipadores.
    let h_norm = hermitian_op_norm_bound(&h_op, nf);
    let d_phi_norm = 2.0 * gamma_phi * hermitian_op_norm_bound(&fock.q2, nf);
    let d_down_norm = 2.0 * gamma_th * (n_th + 1.0) * hermitian_op_norm_bound(&fock.n_op, nf);
    let d_up_norm = 2.0 * gamma_th * n_th * hermitian_op_norm_bound(&fock.a_adag, nf);
    let d_norm = d_phi_norm + d_down_norm + d_up_norm;

    let mut evolved_exact = false;
    if t_max > 0.0 && gamma_phi == 0.0 && gamma_th == 0.0 {
        // Evolución unitaria pura exacta: |ψ(t)⟩ = exp(−i H t_max) |ψ₀⟩, incondicionalmente estable
        // incluso para términos cuárticos rígidos g₄ q⁴.
        let minus_i_h_t: Vec<C> = h_op.iter().map(|&z| cx(0.0, -t_max) * z).collect();
        let u_mat = expm_c64(&minus_i_h_t, nf);
        if u_mat.len() == nf2 && u_mat.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            let mut psi_t = vec![cx(0.0, 0.0); nf];
            for (i, slot) in psi_t.iter_mut().enumerate() {
                let mut acc = cx(0.0, 0.0);
                for (j, &p0) in psi0.iter().enumerate() {
                    acc += u_mat[i * nf + j] * p0;
                }
                *slot = acc;
            }
            let norm2_t: f64 = psi_t.iter().map(|z| z.norm_sqr()).sum();
            if norm2_t.is_finite() && (norm2_t - 1.0).abs() < 1e-6 {
                for i in 0..nf {
                    for j in 0..nf {
                        rho[i * nf + j] = psi_t[i] * psi_t[j].conj();
                    }
                }
                evolved_exact = true;
            }
        }
    }

    if t_max > 0.0 && !evolved_exact {
        // En el integrador CPTP de 2.º orden, K₀ = exp(−i h H/2 − h Γ/4) integra exactamente la parte
        // unitaria y el decaimiento Γ = ½ Σ γ_k L_k†L_k; el paso se controla por la norma de saltos
        // `gamma_norm = ½ d_norm` y el término de conmutador `O(h³ ‖H‖² ‖Γ‖)` → `(‖H‖² ‖Γ‖)^{1/3}`.
        let gamma_norm = 0.5 * d_norm;
        let comm_norm = if h_norm > 0.0 && gamma_norm > 0.0 {
            (h_norm * h_norm * gamma_norm).cbrt()
        } else {
            0.0
        };
        let eff_norm = gamma_norm.max(comm_norm);
        let n_sub_total = wigner_initial_substeps(t_max, steps, eff_norm);
        let is_diagonal_path = gamma_phi == 0.0 && xi == 0.0 && g3 == 0.0 && g4 == 0.0;
        #[cfg(target_arch = "wasm32")]
        let max_total_substeps: usize = wigner_max_substeps_wasm(nf, is_diagonal_path);
        #[cfg(not(target_arch = "wasm32"))]
        let max_total_substeps: usize = {
            let _ = is_diagonal_path;
            500_000
        };

        // Fallo rápido antes de asignar ni ejecutar trabajo si la estimación mínima ya excede el presupuesto
        if n_sub_total > max_total_substeps {
            return (vec![f64::NAN; 11], vec![f64::NAN; grid_n * grid_n]);
        }

        let jumps = [
            LindbladJump { kind: JumpKind::PositionQ, ldag_l: &fock.q2, rate: gamma_phi },
            LindbladJump { kind: JumpKind::Annihilate, ldag_l: &fock.n_op, rate: gamma_th * (n_th + 1.0) },
            LindbladJump { kind: JumpKind::Create, ldag_l: &fock.a_adag, rate: gamma_th * n_th },
        ];
        let mut sc = LindbladScratch::new(nf);
        let mut stepper = CptpLindbladStepper::new(nf);
        let mut k1 = vec![cx(0.0, 0.0); nf2];
        let mut cand = vec![cx(0.0, 0.0); nf2];
        let mut total_substeps = 0usize;
        let mut h = t_max / n_sub_total as f64;
        let mut truncated = false;

        let rhs_full = |r: &[C], dr: &mut [C], sc_r: &mut LindbladScratch| {
            // H y ρ son hermíticas: [H, ρ]_{ij} = (H ρ)_{ij} − (H ρ)_{ji}^* (un único producto)
            mat_mul_into(&h_op, r, nf, &mut sc_r.t1);
            for i in 0..nf {
                for j in 0..nf {
                    let comm = sc_r.t1[i * nf + j] - sc_r.t1[j * nf + i].conj();
                    dr[i * nf + j] = cx(comm.im, -comm.re);
                }
            }
            for &jp in &jumps {
                add_lindblad_term(r, jp, nf, dr, sc_r);
            }
        };

        // Bucle continuo directo sobre [0, t_max]: al no registrar serie temporal intermedia, evita
        // recortes residuales repetidos por paso externo y mantiene el caché de `stepper` caliente.
        let mut t_cur = 0.0f64;
        let mut halvings = 0usize;
        while t_cur + 1e-14 * t_max < t_max {
            if total_substeps >= max_total_substeps {
                truncated = true;
                break;
            }
            let step_h = h.min(t_max - t_cur);
            // Detección periódica de estado estacionario (evita miles de pasos superfluos una vez relajado)
            if total_substeps.is_multiple_of(32) {
                rhs_full(&rho, &mut k1, &mut sc);
                let k1_norm = k1.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                let t_rem = (t_max - t_cur).max(0.0);
                if k1_norm.is_finite() && k1_norm * (nf as f64).sqrt() * t_rem < 1e-13 {
                    break;
                }
            }

            let step_ok = cptp_try_step(
                &mut stepper,
                &rho,
                &mut cand,
                step_h,
                Some(&h_op),
                &jumps,
                nf,
                &mut sc,
            );
            if step_ok {
                rho.copy_from_slice(&cand);
                t_cur += step_h;
                halvings = 0;
                total_substeps += 1;
            } else {
                halvings += 1;
                if halvings > 12 {
                    truncated = true;
                    break;
                }
                h = 0.5 * step_h;
            }
        }
        if truncated {
            return (vec![f64::NAN; 11], vec![f64::NAN; grid_n * grid_n]);
        }
    }

    // Observables finales (verificación espectral explícita de positividad λ_min ≥ −1e-4)
    let (s_vn, min_eig) = hermitian_spectrum_stats(&rho, nf);
    if !s_vn.is_finite() || !min_eig.is_finite() || min_eig < -1e-4 {
        return (vec![f64::NAN; 11], vec![f64::NAN; grid_n * grid_n]);
    }
    let tr: f64 = (0..nf).map(|i| rho[i * nf + i].re).sum();
    let purity: f64 = rho.iter().map(|z| z.norm_sqr()).sum();
    let mean_q = expect_real_op(&fock.q_op, &rho, nf);
    let mean_p = expect_real_op(&fock.p_op, &rho, nf);
    let var_q = crate::util::max_propagating_nan(expect_real_op(&fock.q2, &rho, nf) - mean_q * mean_q, 0.0);
    let var_p = crate::util::max_propagating_nan(expect_real_op(&fock.p2, &rho, nf) - mean_p * mean_p, 0.0);
    let edge_prob = crate::util::max_propagating_nan(rho[(nf - 1) * nf + (nf - 1)].re, 0.0);
    let mean_n = expect_real_op(&fock.n_op, &rho, nf);
    let (grid, w_neg, w_min, w_norm, s_wig_pos) = eval_wigner_grid(&rho, nf, grid_n, lim);
    // [0] w_neg, [1] w_min, [2] purity, [3] var_q, [4] var_p, [5] w_norm,
    // [6] trace_err, [7] edge_prob, [8] mean_n, [9] s_vn, [10] s_wig_pos
    let summary = vec![w_neg, w_min, purity, var_q, var_p, w_norm, (tr - 1.0).abs(), edge_prob, mean_n, s_vn, s_wig_pos];
    (summary, grid)
}
