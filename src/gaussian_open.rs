//! Fase 14 (Micheli, Oshima y Takahashi, PRD 2026): evolución gaussiana abierta de dos modos
//! `(k, −k)` con compresión paramétrica `λ`, amortiguamiento térmico `γ_damp` y difusión de
//! cuadratura `γ_diff`, invariantes simplécticos sin cancelación catastrófica y entrelazamiento
//! de pares de Bogoliubov.

use crate::linalg;
use crate::util::clamp_finite;
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

/// Núcleo puro (sin estado de universo) para comparar dos estados gaussianos abiertos con igual pureza γ
/// (Micheli et al., PRD 2026). Devuelve `[γ_A, r_A, ν̃_−A, E_NA, γ_B, r_B, ν̃_−B, E_NB, γ_diff_B]`.
pub fn run_gaussian_same_purity_comparison(lambda_a: f64, lambda_b: f64, gamma_a: f64, n_th: f64, t_max: f64) -> Vec<f64> {
    let la = clamp_finite(lambda_a, 0.05, 10.0, 1.0);
    let lb = clamp_finite(lambda_b, 0.0, 10.0, 0.2);
    let ga = clamp_finite(gamma_a, 1e-4, 1e3, 0.1);
    let nt = clamp_finite(n_th, 0.0, 1e6, 0.0);
    let tm_cap = (15.0 / la.max(lb).max(1e-6)).clamp(0.2, 20.0);
    let tm = clamp_finite(t_max, 0.2, tm_cap, 2.0_f64.min(tm_cap));
    let steps = 400usize;
    let sig_a = gaussian_two_mode_final(0.0, la, ga, nt, 0.0, tm, steps);
    let inv_a = gaussian_invariants(&sig_a);
    let target_pur = inv_a.0;
    if !target_pur.is_finite() {
        return vec![f64::NAN; 9];
    }
    // Bisección en γ_diff para que el estado B (con compresión lb) tenga exactamente pureza target_pur
    let mut lo = 0.0f64;
    let mut hi = 50.0f64;
    let mut bracketed = false;
    while hi < 1e9 {
        let s = gaussian_two_mode_final(0.0, lb, 0.0, 0.0, hi, tm, steps);
        let pur = gaussian_invariants(&s).0;
        if !pur.is_finite() {
            return vec![f64::NAN; 9];
        }
        if pur <= target_pur {
            bracketed = true;
            break;
        }
        lo = hi;
        hi *= 2.0;
    }
    if !bracketed {
        let s = gaussian_two_mode_final(0.0, lb, 0.0, 0.0, hi, tm, steps);
        let pur = gaussian_invariants(&s).0;
        if !pur.is_finite() || pur > target_pur + 1e-12 {
            return vec![f64::NAN; 9];
        }
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let s = gaussian_two_mode_final(0.0, lb, 0.0, 0.0, mid, tm, steps);
        let pur = gaussian_invariants(&s).0;
        if !pur.is_finite() {
            hi = mid;
            continue;
        }
        if pur > target_pur {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let gdiff = 0.5 * (lo + hi);
    let sig_b = gaussian_two_mode_final(0.0, lb, 0.0, 0.0, gdiff, tm, steps);
    let inv_b = gaussian_invariants(&sig_b);
    vec![inv_a.0, inv_a.1, inv_a.3, inv_a.4, inv_b.0, inv_b.1, inv_b.3, inv_b.4, gdiff]
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fase 14 (Micheli, Oshima y Takahashi, PRD 2026): evolución gaussiana de dos modos (k, −k)
    /// acoplados por compresión paramétrica λ y canales de Lindblad (amortiguamiento térmico γ_damp,
    /// ocupación n_th y difusión de cuadratura γ_diff).
    /// Devuelve puntero a [pureza_fin, r_eff_fin, r_libre_fin, nu_menos, nu_tilde_menos, E_N, n_pts,
    /// t0, pur0, r0, EN0, …] (guardado en `self.an.out`).
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_desqueezing_run(&mut self, omega: f32, lambda_sq: f32, gamma_damp: f32, n_th: f32, gamma_diff: f32, t_max: f32, steps: u32) -> *const f64 {
        let ls = clamp_finite(lambda_sq as f64, -10.0, 10.0, 0.5);
        let tm_cap = if ls.abs() > 1e-6 { (15.0 / ls.abs()).min(50.0) } else { 50.0 };
        let res = gaussian_two_mode_evolve(
            clamp_finite(omega as f64, -1e3, 1e3, 0.0),
            ls,
            clamp_finite(gamma_damp as f64, 0.0, 1e3, 0.0),
            clamp_finite(n_th as f64, 0.0, 1e6, 0.0),
            clamp_finite(gamma_diff as f64, 0.0, 1e3, 0.0),
            clamp_finite(t_max as f64, 0.05, tm_cap, 2.0_f64.min(tm_cap)),
            (steps as usize).clamp(20, 4000),
        );
        self.an.out = res;
        self.an.out.as_ptr()
    }

    /// Longitud en `f64` de la salida de `gaussian_desqueezing_run`.
    pub fn gaussian_desqueezing_len(&self) -> u32 {
        self.an.out.len() as u32
    }

    /// Fase 14 (Micheli et al., PRD 2026): construye dos estados gaussianos abiertos de dos modos
    /// con la MISMA pureza γ (ajustada por bisección a < 10⁻¹⁰).
    /// Devuelve [γ_A, r_A, ν̃_−A, E_NA, γ_B, r_B, ν̃_−B, E_NB, γ_diff_B].
    pub fn gaussian_same_purity_comparison(&self, lambda_a: f32, lambda_b: f32, gamma_a: f32, n_th: f32, t_max: f32) -> Vec<f64> {
        run_gaussian_same_purity_comparison(lambda_a as f64, lambda_b as f64, gamma_a as f64, n_th as f64, t_max as f64)
    }

    /// Diagnóstico gaussiano de un par de Bogoliubov con parámetro de compresión `r_sq` (p. ej.
    /// parejas de Hawking con tanh r = exp(−πω/κ_H)) sometido a un canal atenuador/térmico de
    /// transmitancia `eta` ∈ (0, 1] y ocupación térmica `n_th`.
    /// Devuelve [pureza, r_eff, nu_menos, nu_tilde_menos, E_N].
    pub fn analog_bogoliubov_entanglement(&self, r_sq: f32, eta: f32, n_th: f32) -> Vec<f64> {
        let r = clamp_finite(r_sq as f64, 0.0, 8.0, 0.5);
        let et = clamp_finite(eta as f64, 1e-6, 1.0, 1.0);
        let nt = clamp_finite(n_th as f64, 0.0, 1e6, 0.0);
        let noise = (1.0 - et) * (nt + 0.5);
        let a_plus_c = 0.5 * et * (2.0 * r).exp() + noise;
        let a_minus_c = 0.5 * et * (-2.0 * r).exp() + noise;
        let prod = (a_plus_c * a_minus_c).max(0.25);
        let pur = (1.0 / (4.0 * prod)).min(1.0);
        let reff = 0.25 * (a_plus_c / a_minus_c.max(1e-300)).ln().max(0.0);
        let nu_m = prod.sqrt();
        let nut_m = a_minus_c;
        let en = if nut_m < 0.5 { -(2.0 * nut_m).log2() } else { 0.0 };
        vec![pur, reff, nu_m, nut_m, en]
    }
}

/// Autovalores y autovectores ortonormales (columnas de `q`) de una matriz real simétrica 4 × 4
/// delegando al solucionador simétrico unificado (`linalg::jacobi_symmetric`).
fn sym4_eigen(mut a: [f64; 16]) -> ([f64; 4], [f64; 16]) {
    for i in 0..4 {
        for j in (i + 1)..4 {
            let m = 0.5 * (a[i * 4 + j] + a[j * 4 + i]);
            a[i * 4 + j] = m;
            a[j * 4 + i] = m;
        }
    }
    let (ev, vecs) = linalg::jacobi_symmetric(&a, 4);
    let mut vals = [f64::NAN; 4];
    let mut q = [0.0f64; 16];
    if ev.len() == 4 && vecs.len() == 4 {
        for col in 0..4 {
            vals[col] = ev[col];
            for row in 0..4 {
                q[row * 4 + col] = vecs[col][row];
            }
        }
    }
    (vals, q)
}

/// Menor autovalor simpléctico ν_− de una matriz de covarianza 4 × 4 (vía K = √S Ω √S,
/// cuya norma de Frobenius es suma de cuadrados sin cancelación catastrófica O(e^{4r}) → O(1)).
fn symp4_min_eigval(s: [f64; 16]) -> (f64, [f64; 4]) {
    let (raw_ev, q) = sym4_eigen(s);
    let mut ev = raw_ev;
    ev.sort_by(f64::total_cmp);
    if !raw_ev.iter().all(|v| v.is_finite()) || ev[0] < -1e-9 * ev[3].abs().max(1.0) {
        return (f64::NAN, ev);
    }
    let lam = [raw_ev[0].max(0.0), raw_ev[1].max(0.0), raw_ev[2].max(0.0), raw_ev[3].max(0.0)];
    let scale = ev[3].max(0.0);
    if scale <= 1e-300 || !scale.is_finite() {
        return (0.0, ev);
    }
    let ls = [lam[0] / scale, lam[1] / scale, lam[2] / scale, lam[3] / scale];
    let p_prod_s = (ls[0] * ls[1]).sqrt() * (ls[2] * ls[3]).sqrt();
    let mut delta_s = 0.0f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let qoq = (q[i] * q[4 + j] - q[4 + i] * q[j]) + (q[8 + i] * q[12 + j] - q[12 + i] * q[8 + j]);
            delta_s += ls[i] * ls[j] * qoq * qoq;
        }
    }
    if !(delta_s.is_finite() && p_prod_s.is_finite()) {
        return (f64::NAN, ev);
    }
    let s_plus = (delta_s + 2.0 * p_prod_s).max(0.0).sqrt();
    let s_minus = (delta_s - 2.0 * p_prod_s).max(0.0).sqrt();
    let nu_plus_s = 0.5 * (s_plus + s_minus);
    let nu_minus = if nu_plus_s > 1e-300 { scale * (p_prod_s / nu_plus_s) } else { 0.0 };
    (nu_minus, ev)
}

/// Invariantes gaussianos exactos de una matriz de covarianza 4 × 4 (orden q₁, p₁, q₂, p₂; vacío = ½ I₄):
/// (pureza γ, compresión efectiva r_eff, autovalor simpléctico menor ν_−, transpuesta parcial ν̃_−, negatividad logarítmica E_N).
fn gaussian_invariants(sig: &[f64; 16]) -> (f64, f64, f64, f64, f64) {
    if !sig.iter().all(|v| v.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let (nu_minus, ev) = symp4_min_eigval(*sig);
    if !nu_minus.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    // Rechazar también autovalores por debajo del piso de redondeo f64 (≤ 4·ε·λ_max) para no
    // enmascarar pérdida total de precisión entre x86_64 y wasm32.
    if ev.iter().any(|&v| !v.is_finite() || v <= 0.0) || ev[0] <= 4.0 * f64::EPSILON * ev[3] {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let log_i4_sqrt = 0.5 * (ev[0].ln() + ev[1].ln() + ev[2].ln() + ev[3].ln());
    if !log_i4_sqrt.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let purity = (-(log_i4_sqrt + 4.0_f64.ln())).exp().min(1.0);
    let mut st = *sig;
    for k in 0..3 {
        st[k * 4 + 3] = -st[k * 4 + 3];
        st[3 * 4 + k] = -st[3 * 4 + k];
    }
    let (nu_tilde, _) = symp4_min_eigval(st);
    if !nu_tilde.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let log_neg = if nu_tilde > 0.0 && nu_tilde < 0.5 { -(2.0 * nu_tilde).log2() } else { 0.0 };
    let r_eff = 0.25 * (ev[3].max(1e-300) / ev[0].max(1e-300)).ln().max(0.0);
    (purity, r_eff, nu_minus, nu_tilde, log_neg)
}

/// Ecuación de Lyapunov RK4 para dΣ/dt = A Σ + Σ Aᵀ + D sobre 4 × 4 simétrica.
fn gaussian_lyapunov_rhs(sig: &[f64; 16], a: &[f64; 16], d: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = d[i * 4 + j];
            for k in 0..4 {
                s += a[i * 4 + k] * sig[k * 4 + j] + sig[i * 4 + k] * a[j * 4 + k];
            }
            out[i * 4 + j] = s;
        }
    }
    out
}

fn gaussian_two_mode_matrices(omega: f64, lambda_sq: f64, gamma_damp: f64, n_th: f64, gamma_diff: f64) -> ([f64; 16], [f64; 16]) {
    let g2 = -0.5 * gamma_damp;
    let a = [
        g2, omega, lambda_sq, 0.0,
        -omega, g2, 0.0, -lambda_sq,
        lambda_sq, 0.0, g2, omega,
        0.0, -lambda_sq, -omega, g2,
    ];
    let d_th = gamma_damp * (n_th + 0.5) + gamma_diff;
    let d = [
        d_th, 0.0, 0.0, 0.0,
        0.0, d_th, 0.0, 0.0,
        0.0, 0.0, d_th, 0.0,
        0.0, 0.0, 0.0, d_th,
    ];
    (a, d)
}

fn gaussian_rk4_step(sig: &mut [f64; 16], a: &[f64; 16], d: &[f64; 16], dt: f64, n_sub: usize) {
    let h = dt / n_sub as f64;
    for _ in 0..n_sub {
        let k1 = gaussian_lyapunov_rhs(sig, a, d);
        let mut t2 = [0.0; 16];
        for i in 0..16 {
            t2[i] = sig[i] + 0.5 * h * k1[i];
        }
        let k2 = gaussian_lyapunov_rhs(&t2, a, d);
        let mut t3 = [0.0; 16];
        for i in 0..16 {
            t3[i] = sig[i] + 0.5 * h * k2[i];
        }
        let k3 = gaussian_lyapunov_rhs(&t3, a, d);
        let mut t4 = [0.0; 16];
        for i in 0..16 {
            t4[i] = sig[i] + h * k3[i];
        }
        let k4 = gaussian_lyapunov_rhs(&t4, a, d);
        for i in 0..16 {
            sig[i] += (h / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                let m = 0.5 * (sig[i * 4 + j] + sig[j * 4 + i]);
                sig[i * 4 + j] = m;
                sig[j * 4 + i] = m;
            }
        }
    }
}

fn gaussian_lyapunov_substeps(omega: f64, lambda_sq: f64, gamma_damp: f64, dt: f64) -> usize {
    let l_norm = 2.0 * (0.5 * gamma_damp.abs() + omega.abs() + lambda_sq.abs());
    ((l_norm * dt) / 1.5).ceil().clamp(1.0, 4096.0) as usize
}

fn gaussian_two_mode_final(omega: f64, lambda_sq: f64, gamma_damp: f64, n_th: f64, gamma_diff: f64, t_max: f64, steps: usize) -> [f64; 16] {
    let (a, d) = gaussian_two_mode_matrices(omega, lambda_sq, gamma_damp, n_th, gamma_diff);
    let mut sig = [0.0f64; 16];
    sig[0] = 0.5;
    sig[5] = 0.5;
    sig[10] = 0.5;
    sig[15] = 0.5;
    let dt = t_max / steps as f64;
    let n_sub = gaussian_lyapunov_substeps(omega, lambda_sq, gamma_damp, dt);
    for _ in 0..steps {
        gaussian_rk4_step(&mut sig, &a, &d, dt, n_sub);
    }
    sig
}

fn gaussian_two_mode_evolve(omega: f64, lambda_sq: f64, gamma_damp: f64, n_th: f64, gamma_diff: f64, t_max: f64, steps: usize) -> Vec<f64> {
    let (a, d) = gaussian_two_mode_matrices(omega, lambda_sq, gamma_damp, n_th, gamma_diff);
    let mut sig = [0.0f64; 16];
    sig[0] = 0.5;
    sig[5] = 0.5;
    sig[10] = 0.5;
    sig[15] = 0.5;
    let dt = t_max / steps as f64;
    let n_sub = gaussian_lyapunov_substeps(omega, lambda_sq, gamma_damp, dt);
    let sample_every = (steps / 60).max(1);
    let mut series = Vec::new();
    let i0 = gaussian_invariants(&sig);
    series.extend_from_slice(&[0.0, i0.0, i0.1, i0.4]);
    for step in 1..=steps {
        gaussian_rk4_step(&mut sig, &a, &d, dt, n_sub);
        if step % sample_every == 0 || step == steps {
            let inv = gaussian_invariants(&sig);
            series.extend_from_slice(&[step as f64 * dt, inv.0, inv.1, inv.4]);
        }
    }
    let fin = gaussian_invariants(&sig);
    let sig_free = gaussian_two_mode_final(omega, lambda_sq, 0.0, 0.0, 0.0, t_max, steps);
    let r_free = gaussian_invariants(&sig_free).1;
    let n_pts = (series.len() / 4) as f64;
    let mut out = vec![fin.0, fin.1, r_free, fin.2, fin.3, fin.4, n_pts];
    out.extend_from_slice(&series);
    out
}
