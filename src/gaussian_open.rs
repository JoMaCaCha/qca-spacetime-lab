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
    // Rango dinámico compatible con `gaussian_invariants` (r_max ≤ 8.0 ⇒ e^{-32} ≫ 4·ε_mach)
    let tm_cap = (8.0 / la.max(lb).max(1e-6)).clamp(0.2, 20.0);
    let tm = clamp_finite(t_max, 0.2, tm_cap, 2.0_f64.min(tm_cap));
    let inv_a = gaussian_invariants_omega0(la, ga, nt, 0.0, tm);
    let target_pur = inv_a.0;
    if !target_pur.is_finite() || target_pur <= 0.0 {
        return vec![f64::NAN; 9];
    }
    // Solución cerrada exacta en O(1) para γ_diff del estado B (ω = 0, γ_damp = 0):
    //   s±(t) = ½ e^{±2 lb t} + γ_diff · t · φ₁(±2 lb t),   pureza = 1 / (4 s_+ s_-) = target_pur
    //   ⇒ (α_+ α_-) g² + (p₀ α_- + m₀ α_+) g - (1 - target_pur) / (4 target_pur) = 0.
    let z = 2.0 * lb * tm;
    let p0 = 0.5 * z.exp();
    let m0 = 0.5 * (-z).exp();
    let ap = tm * phi1(z);
    let am = tm * phi1(-z);
    let aq = ap * am;
    let bq = p0 * am + m0 * ap;
    let cq = ((1.0 - target_pur) / (4.0 * target_pur)).max(0.0);
    let gdiff = if cq == 0.0 {
        0.0
    } else if aq.is_finite() && bq.is_finite() && cq.is_finite() && aq > 0.0 && bq > 0.0 {
        // Fórmula sin cancelación (Citardauq) con escalado ante números grandes
        let disc = bq.hypot(2.0 * (aq * cq).sqrt());
        let denom = bq + disc;
        if denom.is_finite() && denom > 0.0 {
            (2.0 * cq) / denom
        } else {
            f64::NAN
        }
    } else {
        f64::NAN
    };
    if !gdiff.is_finite() {
        return vec![f64::NAN; 9];
    }
    let inv_b = gaussian_invariants_omega0(lb, 0.0, 0.0, gdiff, tm);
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
        let res = gaussian_two_mode_evolve(
            clamp_finite(omega as f64, -1e3, 1e3, 0.0),
            ls,
            clamp_finite(gamma_damp as f64, 0.0, 1e3, 0.0),
            clamp_finite(n_th as f64, 0.0, 1e6, 0.0),
            clamp_finite(gamma_diff as f64, 0.0, 1e3, 0.0),
            clamp_finite(t_max as f64, 0.05, 50.0, 2.0),
            (steps as usize).clamp(20, 4000),
        );
        self.an.out = res;
        crate::util::slice_ptr_or_null(&self.an.out)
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

/// Función entera φ₁(z) = (e^z − 1) / z evaluada sin cancelación cerca de z = 0.
#[inline]
fn phi1(z: f64) -> f64 {
    if z.abs() < 1e-4 {
        1.0 + z * (0.5 + z * (1.0 / 6.0 + z * (1.0 / 24.0 + z / 120.0)))
    } else {
        z.exp_m1() / z
    }
}

/// Reconstruye la matriz de covarianza simétrica 4 × 4 desde las coordenadas exactas `(c0, c2, c3)`
/// en la base cerrada `{I₄, σ_x ⊗ σ_z, -(σ_x ⊗ σ_x)}`.
#[inline]
fn cov_from_coords(c0: f64, c2: f64, c3: f64) -> [f64; 16] {
    [
        c0, 0.0, c2, -c3,
        0.0, c0, -c3, -c2,
        c2, -c3, c0, 0.0,
        -c3, -c2, 0.0, c0,
    ]
}

#[inline]
fn mat4_mul(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut out = [0.0f64; 16];
    for i in 0..4 {
        for k in 0..4 {
            let aik = a[i * 4 + k];
            for j in 0..4 {
                out[i * 4 + j] += aik * b[k * 4 + j];
            }
        }
    }
    out
}

/// Resuelve `D · X = N` para matrices reales 4 × 4 con pivoteo parcial.
fn solve_4x4_mat(mut d: [f64; 16], mut n: [f64; 16]) -> Option<[f64; 16]> {
    for col in 0..4 {
        let mut piv = col;
        let mut best = d[col * 4 + col].abs();
        for r in (col + 1)..4 {
            let a = d[r * 4 + col].abs();
            if a > best {
                best = a;
                piv = r;
            }
        }
        if !best.is_finite() || best <= 1e-300 {
            return None;
        }
        if piv != col {
            for j in 0..4 {
                d.swap(col * 4 + j, piv * 4 + j);
                n.swap(col * 4 + j, piv * 4 + j);
            }
        }
        let diag = d[col * 4 + col];
        for r in (col + 1)..4 {
            let fac = d[r * 4 + col] / diag;
            d[r * 4 + col] = 0.0;
            for j in (col + 1)..4 {
                d[r * 4 + j] -= fac * d[col * 4 + j];
            }
            for j in 0..4 {
                n[r * 4 + j] -= fac * n[col * 4 + j];
            }
        }
    }
    let mut x = [0.0f64; 16];
    for col in 0..4 {
        for r in (0..4).rev() {
            let mut s = n[r * 4 + col];
            for j in (r + 1)..4 {
                s -= d[r * 4 + j] * x[j * 4 + col];
            }
            let val = s / d[r * 4 + r];
            if !val.is_finite() {
                return None;
            }
            x[r * 4 + col] = val;
        }
    }
    Some(x)
}

/// Exponencial matricial 4 × 4 exacta (Padé diagonal [6/6] con escalado y cuadratura).
/// Preserva la unitariedad / estructura simpléctica incluso para ω ≫ 1 con γ = 0.
fn expm4(m: &[f64; 16]) -> [f64; 16] {
    let mut norm_inf = 0.0f64;
    for i in 0..4 {
        let row: f64 = (0..4).map(|j| m[i * 4 + j].abs()).sum();
        if !row.is_finite() {
            return [f64::NAN; 16];
        }
        if row > norm_inf {
            norm_inf = row;
        }
    }
    let s: u32 = if norm_inf > 0.25 {
        ((norm_inf / 0.25).log2().ceil().max(0.0) as u32).min(40)
    } else {
        0
    };
    let scale = 2.0_f64.powi(-(s as i32));
    let mut a = [0.0f64; 16];
    for i in 0..16 {
        a[i] = m[i] * scale;
    }
    let a2 = mat4_mul(&a, &a);
    let a4 = mat4_mul(&a2, &a2);
    let a6 = mat4_mul(&a4, &a2);
    const B: [f64; 7] = [665_280.0, 332_640.0, 75_600.0, 10_080.0, 840.0, 42.0, 1.0];
    let mut u_inner = [0.0f64; 16];
    let mut v = [0.0f64; 16];
    for i in 0..16 {
        let id = if i % 5 == 0 { 1.0 } else { 0.0 };
        u_inner[i] = B[1] * id + B[3] * a2[i] + B[5] * a4[i];
        v[i] = B[0] * id + B[2] * a2[i] + B[4] * a4[i] + B[6] * a6[i];
    }
    let u = mat4_mul(&a, &u_inner);
    let mut num = [0.0f64; 16];
    let mut den = [0.0f64; 16];
    for i in 0..16 {
        num[i] = v[i] + u[i];
        den[i] = v[i] - u[i];
    }
    let Some(mut e) = solve_4x4_mat(den, num) else {
        return [f64::NAN; 16];
    };
    for _ in 0..s {
        e = mat4_mul(&e, &e);
        if e.iter().any(|x| !x.is_finite()) {
            return [f64::NAN; 16];
        }
    }
    e
}

/// Estado exacto `Σ(t)` de la ecuación de Lyapunov `dΣ/dt = A Σ + Σ Aᵀ + D` con `Σ(0) = ½ I₄`.
///
/// En el subespacio cerrado `{I₄, σ_x ⊗ σ_z, -(σ_x ⊗ σ_x)}`, la dinámica se reduce exactamente a
///   c0' = -γ c0 + 2λ c2 + d_th,   c2' = 2λ c0 - γ c2 - 2ω c3,   c3' = 2ω c2 - γ c3.
/// Para ω = 0 se evalúa en forma cerrada analítica O(1); para ω ≠ 0 mediante `expm4` exacto
/// del sistema lineal aumentado 4 × 4 (unitario/simpléctico sin amortiguamiento artificial RK4).
fn gaussian_two_mode_state(omega: f64, lambda_sq: f64, gamma_damp: f64, n_th: f64, gamma_diff: f64, t: f64) -> [f64; 16] {
    if t <= 0.0 {
        return cov_from_coords(0.5, 0.0, 0.0);
    }
    let d_th = gamma_damp * (n_th + 0.5) + gamma_diff;
    if omega == 0.0 {
        let ap = -gamma_damp + 2.0 * lambda_sq;
        let am = -gamma_damp - 2.0 * lambda_sq;
        let sp = 0.5 * (ap * t).exp() + d_th * t * phi1(ap * t);
        let sm = 0.5 * (am * t).exp() + d_th * t * phi1(am * t);
        return cov_from_coords(0.5 * (sp + sm), 0.5 * (sp - sm), 0.0);
    }
    // Semejanza diagonal exacta D = diag(1, 1, 1, d_scale): acota |d_th * t / d_scale| <= 1
    // evitando docenas de elevaciones al cuadrado extra en `expm4` para baños térmicos intensos.
    let d_t = d_th * t;
    let d_scale = d_t.abs().max(1.0);
    let m = [
        -gamma_damp * t, 2.0 * lambda_sq * t, 0.0, d_t / d_scale,
        2.0 * lambda_sq * t, -gamma_damp * t, -2.0 * omega * t, 0.0,
        0.0, 2.0 * omega * t, -gamma_damp * t, 0.0,
        0.0, 0.0, 0.0, 0.0,
    ];
    let e = expm4(&m);
    let c0 = 0.5 * e[0] + e[3] * d_scale;
    let c2 = 0.5 * e[4] + e[7] * d_scale;
    let c3 = 0.5 * e[8] + e[11] * d_scale;
    cov_from_coords(c0, c2, c3)
}

/// Invariantes analíticos exactos para `ω = 0` directamente desde `(s_+, s_-)`, evitando la
/// cancelación `0.5·(s_+ − s_-)` para compresión alta (`r > 8.66`) y propagando `NaN` ante overflow.
fn gaussian_invariants_omega0(
    lambda_sq: f64,
    gamma_damp: f64,
    n_th: f64,
    gamma_diff: f64,
    t: f64,
) -> (f64, f64, f64, f64, f64) {
    if t <= 0.0 {
        return (1.0, 0.0, 0.5, 0.5, 0.0);
    }
    let d_th = gamma_damp * (n_th + 0.5) + gamma_diff;
    let ap = -gamma_damp + 2.0 * lambda_sq;
    let am = -gamma_damp - 2.0 * lambda_sq;
    let sp = 0.5 * (ap * t).exp() + d_th * t * phi1(ap * t);
    let sm = 0.5 * (am * t).exp() + d_th * t * phi1(am * t);
    if !(sp.is_finite() && sm.is_finite()) || sp <= 0.0 || sm <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let s_min = sp.min(sm);
    let s_max = sp.max(sm);
    let log_prod = sp.ln() + sm.ln();
    if !log_prod.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN);
    }
    let purity = (-(log_prod + 4.0_f64.ln())).exp().min(1.0);
    let nu_minus = (0.5 * log_prod).exp();
    let nu_tilde = s_min;
    let log_neg = if nu_tilde > 0.0 && nu_tilde < 0.5 { -(2.0 * nu_tilde).log2() } else { 0.0 };
    let r_eff = (0.25 * (s_max.ln() - s_min.ln())).max(0.0);
    (purity, r_eff, nu_minus, nu_tilde, log_neg)
}

fn gaussian_two_mode_evolve(omega: f64, lambda_sq: f64, gamma_damp: f64, n_th: f64, gamma_diff: f64, t_max: f64, steps: usize) -> Vec<f64> {
    let dt = t_max / steps as f64;
    let sample_every = (steps / 60).max(1);
    let mut series = Vec::new();
    let eval_inv = |gd: f64, nt: f64, gdiff: f64, t: f64| -> (f64, f64, f64, f64, f64) {
        if omega == 0.0 {
            gaussian_invariants_omega0(lambda_sq, gd, nt, gdiff, t)
        } else {
            let sig = gaussian_two_mode_state(omega, lambda_sq, gd, nt, gdiff, t);
            gaussian_invariants(&sig)
        }
    };
    let i0 = eval_inv(gamma_damp, n_th, gamma_diff, 0.0);
    series.extend_from_slice(&[0.0, i0.0, i0.1, i0.4]);
    let mut fin = i0;
    for step in 1..=steps {
        if step % sample_every == 0 || step == steps {
            let t = step as f64 * dt;
            let inv = eval_inv(gamma_damp, n_th, gamma_diff, t);
            series.extend_from_slice(&[t, inv.0, inv.1, inv.4]);
            if step == steps {
                fin = inv;
            }
        }
    }
    let r_free = eval_inv(0.0, 0.0, 0.0, t_max).1;
    let n_pts = (series.len() / 4) as f64;
    let mut out = vec![fin.0, fin.1, r_free, fin.2, fin.3, fin.4, n_pts];
    out.extend_from_slice(&series);
    out
}
