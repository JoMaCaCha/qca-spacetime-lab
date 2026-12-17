//! Álgebra lineal densa compleja y real unificada (modularizada por responsabilidad):
//! - `eigen`: Schur (`eig`, `eigvals`), hermítica (`hermitian_eig*`), simétrica (`jacobi_symmetric`) y QL tridiagonal.
//! - `svd`: SVD de Jacobi (`svd_real_tall`, `svd_complex_tall`) y ortonormalización/isometrías DGKS.
//! - `krylov`: eigensolucionadores y tridiagonalización de Lanczos (real y complejo).
//! - `mod`: tipos base (`C`, `M2`, `M2x2`, `G8`, `Eigen`), exponencial matricial (`expm_c64`),
//!   sistemas lineales (`solve_linear_dense`), Cholesky y rotación aleatoria en `SO(3)`.

#![cfg_attr(not(feature = "research-batch"), allow(dead_code, unused_imports))]

mod eigen;
#[cfg(feature = "research-batch")]
mod krylov;
mod svd;

pub use eigen::{
    diag_sym_tridiag, eig, eigvals, hermitian_eig, hermitian_eigvals, jacobi_symmetric,
};
pub(crate) use eigen::sym_tridiag_ql;
#[cfg(feature = "research-batch")]
pub use krylov::{
    lanczos_complex_tridiag, lanczos_real_ground, lanczos_real_ground_into, lanczos_real_tridiag,
    LanczosWorkspace,
};
#[cfg(all(test, feature = "research-batch"))]
pub use krylov::lanczos_restart_vec;
pub use svd::{
    complete_complex_isometry, lq_complex_thin, lq_real_thin, orthonormalize_columns,
    qr_complex_thin, qr_real_thin, reorth_complex_dgks, reorth_real_dgks, svd_complex_tall,
    svd_real_tall,
};
pub(crate) use svd::{reorth_complex_dgks_flat, reorth_real_dgks_flat};
#[cfg(test)]
pub use svd::complete_real_isometry;

use rustfft::num_complex::Complex;

pub type C = Complex<f64>;
/// Matriz compleja 2×2 en orden fila mayor `[m00, m01, m10, m11]`.
pub type M2 = [C; 4];
/// Matriz compleja 2×2 en representación bidimensional `[[m00, m01], [m10, m11]]`.
pub type M2x2 = [[C; 2]; 2];

/// Autovalores y autovectores (normalizados) de una matriz n×n (fila mayor).
pub struct Eigen {
    pub values: Vec<C>,
    pub vectors: Vec<Vec<C>>,
}

#[inline(always)]
pub(super) fn cz() -> C {
    Complex::new(0.0, 0.0)
}

pub(super) use crate::util::pow2_scale;

/// División compleja escalada (algoritmo de Smith) que evita *overflow*/*underflow* de `|den|^2`.
#[inline]
pub(super) fn cdiv_scaled(num: C, den: C) -> C {
    if !(num.re.is_finite() && num.im.is_finite() && den.re.is_finite() && den.im.is_finite()) {
        return Complex::new(f64::NAN, f64::NAN);
    }
    if den.re.abs() >= den.im.abs() {
        if den.re == 0.0 {
            return Complex::new(f64::NAN, f64::NAN);
        }
        let r = den.im / den.re;
        let d = den.re + den.im * r;
        Complex::new((num.re + num.im * r) / d, (num.im - num.re * r) / d)
    } else {
        let r = den.re / den.im;
        let d = den.im + den.re * r;
        Complex::new((num.re * r + num.im) / d, (num.im * r - num.re) / d)
    }
}

#[inline(always)]
pub fn m2_id() -> M2 {
    [Complex::new(1.0, 0.0), cz(), cz(), Complex::new(1.0, 0.0)]
}

#[inline(always)]
pub fn m2_mul(a: &M2, b: &M2) -> M2 {
    [
        a[0] * b[0] + a[1] * b[2],
        a[0] * b[1] + a[1] * b[3],
        a[2] * b[0] + a[3] * b[2],
        a[2] * b[1] + a[3] * b[3],
    ]
}

#[inline(always)]
pub fn m2_dag(a: &M2) -> M2 {
    [a[0].conj(), a[2].conj(), a[1].conj(), a[3].conj()]
}

#[inline(always)]
pub fn m2_apply(a: &M2, v: [C; 2]) -> [C; 2] {
    [a[0] * v[0] + a[1] * v[1], a[2] * v[0] + a[3] * v[1]]
}

#[inline(always)]
pub fn m2_trace(a: &M2) -> C {
    a[0] + a[3]
}

/// Producto matricial complejo 2×2 (`[[C; 2]; 2]`).
#[inline(always)]
pub fn m2x2_mul(a: &M2x2, b: &M2x2) -> M2x2 {
    [
        [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
        [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
    ]
}

/// Adjunta hermítica 2×2 (`[[C; 2]; 2]`).
#[inline(always)]
pub fn m2x2_dag(a: &M2x2) -> M2x2 {
    [[a[0][0].conj(), a[1][0].conj()], [a[0][1].conj(), a[1][1].conj()]]
}

/// Rotación uniforme aleatoria en `SO(3)` (método de Shoemake) a partir de tres uniformes en `[0, 1]`.
pub fn random_rotation_so3(u: [f64; 3]) -> [[f64; 3]; 3] {
    let u0 = u[0].clamp(0.0, 1.0);
    let (a, b) = ((1.0 - u0).sqrt(), u0.sqrt());
    let (s1, c1) = (2.0 * std::f64::consts::PI * u[1]).sin_cos();
    let (s2, c2) = (2.0 * std::f64::consts::PI * u[2]).sin_cos();
    let (q0, q1, q2, q3) = (a * s1, a * c1, b * s2, b * c2);
    [
        [q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q1 * q3 + q0 * q2)],
        [2.0 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 - q0 * q1)],
        [2.0 * (q1 * q3 - q0 * q2), 2.0 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3],
    ]
}

/// Matriz compleja fija 8×8 (compuerta unitaria de dos sitios para QCA Wilson–Dirac / Iso-SC+FCC).
pub type G8 = [[C; 8]; 8];

/// Coeficientes `1 / k!` para Paterson–Stockmeyer de grado 15 (error < 1e-18 con `‖B‖∞ ≤ 0.5`).
const EXPM_INV_FACT: [f64; 16] = [
    1.0,
    1.0,
    0.5,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5_040.0,
    1.0 / 40_320.0,
    1.0 / 362_880.0,
    1.0 / 3_628_800.0,
    1.0 / 39_916_800.0,
    1.0 / 479_001_600.0,
    1.0 / 6_227_020_800.0,
    1.0 / 87_178_291_200.0,
    1.0 / 1_307_674_368_000.0,
];

/// Exponencial `exp(A)` de una matriz compleja 8×8 enteramente en stack (`[C; 64]`, cero reservas
/// en heap), equivalente bit a bit al esquema Paterson–Stockmeyer de grado 15 de `expm_c64`.
pub(crate) fn expm8(a: &G8) -> G8 {
    let mut nrm = 0.0f64;
    for row in a {
        let mut rs = 0.0f64;
        for &z in row {
            if !(z.re.is_finite() && z.im.is_finite()) {
                return [[Complex::new(f64::NAN, f64::NAN); 8]; 8];
            }
            rs += z.re.hypot(z.im);
        }
        if !rs.is_finite() {
            return [[Complex::new(f64::NAN, f64::NAN); 8]; 8];
        }
        nrm = nrm.max(rs);
    }
    if nrm == 0.0 {
        let mut id = [[cz(); 8]; 8];
        for (i, row) in id.iter_mut().enumerate() {
            row[i] = Complex::new(1.0, 0.0);
        }
        return id;
    }
    let s_raw = if nrm > 0.5 { (nrm / 0.5).log2().ceil() } else { 0.0 };
    if !s_raw.is_finite() || s_raw > 64.0 {
        return [[Complex::new(f64::NAN, f64::NAN); 8]; 8];
    }
    let s = s_raw.max(0.0) as u32;
    let scale = 0.5f64.powi(s as i32);
    let mut b1 = [cz(); 64];
    for (i, row) in a.iter().enumerate() {
        for (j, &z) in row.iter().enumerate() {
            b1[i * 8 + j] = z * scale;
        }
    }
    #[inline]
    fn mul8(x: &[C; 64], y: &[C; 64], out: &mut [C; 64]) {
        out.fill(cz());
        for i in 0..8 {
            let out_row = &mut out[i * 8..(i + 1) * 8];
            for k in 0..8 {
                let xik = x[i * 8 + k];
                if xik.re == 0.0 && xik.im == 0.0 {
                    continue;
                }
                let y_row = &y[k * 8..(k + 1) * 8];
                for (oj, &ykj) in out_row.iter_mut().zip(y_row.iter()) {
                    *oj += xik * ykj;
                }
            }
        }
    }
    let mut b2 = [cz(); 64];
    let mut b3 = [cz(); 64];
    let mut b4 = [cz(); 64];
    mul8(&b1, &b1, &mut b2);
    mul8(&b2, &b1, &mut b3);
    mul8(&b2, &b2, &mut b4);

    let add_block = |dst: &mut [C; 64], c0: f64, c1: f64, c2: f64, c3: f64| {
        for k in 0..64 {
            dst[k] += b1[k] * c1 + b2[k] * c2 + b3[k] * c3;
        }
        for i in 0..8 {
            dst[i * 8 + i].re += c0;
        }
    };
    let mut res = [cz(); 64];
    let mut next = [cz(); 64];
    add_block(&mut res, EXPM_INV_FACT[12], EXPM_INV_FACT[13], EXPM_INV_FACT[14], EXPM_INV_FACT[15]);
    mul8(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, EXPM_INV_FACT[8], EXPM_INV_FACT[9], EXPM_INV_FACT[10], EXPM_INV_FACT[11]);
    mul8(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, EXPM_INV_FACT[4], EXPM_INV_FACT[5], EXPM_INV_FACT[6], EXPM_INV_FACT[7]);
    mul8(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, EXPM_INV_FACT[0], EXPM_INV_FACT[1], EXPM_INV_FACT[2], EXPM_INV_FACT[3]);

    for _ in 0..s {
        mul8(&res, &res, &mut next);
        std::mem::swap(&mut res, &mut next);
    }
    let mut out = [[cz(); 8]; 8];
    for (i, row) in out.iter_mut().enumerate() {
        row.copy_from_slice(&res[i * 8..(i + 1) * 8]);
    }
    out
}

/// Exponencial matricial `exp(A)` para matrices complejas `n×n` (fila mayor) por escalado y
/// elevación al cuadrado con evaluación Paterson–Stockmeyer de grado 15 (6 productos en lugar de 14)
/// y `std::mem::swap` sin copias en los cuadrados repetidos.
pub fn expm_c64(a: &[C], n: usize) -> Vec<C> {
    let Some(n2) = n.checked_mul(n) else {
        return Vec::new();
    };
    if n == 0 || a.len() < n2 {
        return Vec::new();
    }
    if !a[..n2].iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return vec![Complex::new(f64::NAN, f64::NAN); n2];
    }
    let mut nrm = 0.0f64;
    for i in 0..n {
        let rs: f64 = (0..n).map(|j| a[i * n + j].re.hypot(a[i * n + j].im)).sum();
        if !rs.is_finite() {
            return vec![Complex::new(f64::NAN, f64::NAN); n2];
        }
        nrm = nrm.max(rs);
    }
    if !nrm.is_finite() {
        return vec![Complex::new(f64::NAN, f64::NAN); n2];
    }
    if nrm == 0.0 {
        let mut id = vec![cz(); n2];
        for i in 0..n {
            id[i * n + i] = Complex::new(1.0, 0.0);
        }
        return id;
    }
    let s_raw = if nrm > 0.5 { (nrm / 0.5).log2().ceil() } else { 0.0 };
    if !s_raw.is_finite() || s_raw > 64.0 {
        return vec![Complex::new(f64::NAN, f64::NAN); n2];
    }
    let s = s_raw.max(0.0) as u32;
    let scale = 0.5f64.powi(s as i32);
    let mut b1 = vec![cz(); n2];
    for (dst, &src) in b1.iter_mut().zip(&a[..n2]) {
        *dst = src * scale;
    }
    let mul = |x: &[C], y: &[C], out: &mut [C]| {
        out.fill(cz());
        for i in 0..n {
            let out_row = &mut out[i * n..(i + 1) * n];
            for k in 0..n {
                let xik = x[i * n + k];
                if xik.re == 0.0 && xik.im == 0.0 {
                    continue;
                }
                let y_row = &y[k * n..(k + 1) * n];
                for (oj, &ykj) in out_row.iter_mut().zip(y_row.iter()) {
                    *oj += xik * ykj;
                }
            }
        }
    };
    let mut b2 = vec![cz(); n2];
    let mut b3 = vec![cz(); n2];
    let mut b4 = vec![cz(); n2];
    mul(&b1, &b1, &mut b2);
    mul(&b2, &b1, &mut b3);
    mul(&b2, &b2, &mut b4);

    let add_block = |dst: &mut [C], c0: f64, c1: f64, c2: f64, c3: f64| {
        for k in 0..n2 {
            dst[k] += b1[k] * c1 + b2[k] * c2 + b3[k] * c3;
        }
        for i in 0..n {
            dst[i * n + i].re += c0;
        }
    };
    let mut res = vec![cz(); n2];
    let mut next = vec![cz(); n2];
    add_block(&mut res, EXPM_INV_FACT[12], EXPM_INV_FACT[13], EXPM_INV_FACT[14], EXPM_INV_FACT[15]);
    mul(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, EXPM_INV_FACT[8], EXPM_INV_FACT[9], EXPM_INV_FACT[10], EXPM_INV_FACT[11]);
    mul(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, EXPM_INV_FACT[4], EXPM_INV_FACT[5], EXPM_INV_FACT[6], EXPM_INV_FACT[7]);
    mul(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, EXPM_INV_FACT[0], EXPM_INV_FACT[1], EXPM_INV_FACT[2], EXPM_INV_FACT[3]);

    for _ in 0..s {
        mul(&res, &res, &mut next);
        std::mem::swap(&mut res, &mut next);
    }
    res
}

/// Resuelve `G · x = h` (densa, pivoteo parcial) con penalización Ridge opcional `ridge >= 0`,
/// validando finitud y umbral de pivote relativo para evitar pivotes `NaN` o casi singulares.
pub fn solve_linear_dense(mut g: Vec<f64>, mut h: Vec<f64>, ridge: f64) -> Option<Vec<f64>> {
    let n = h.len();
    let n2 = n.checked_mul(n)?;
    if n == 0 || g.len() < n2 || !ridge.is_finite() || ridge < 0.0 {
        return None;
    }
    if !g[..n2].iter().all(|v| v.is_finite()) || !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut scale = 0.0f64;
    for i in 0..n {
        if ridge > 0.0 {
            g[i * n + i] += ridge;
        }
        for j in 0..n {
            scale = scale.max(g[i * n + j].abs());
        }
    }
    if scale <= 0.0 || !scale.is_finite() {
        return None;
    }
    let (inv_s, _) = pow2_scale(scale);
    if inv_s != 1.0 {
        for v in &mut g[..n2] {
            *v *= inv_s;
        }
        for v in &mut h {
            *v *= inv_s;
        }
        if !h.iter().all(|v| v.is_finite()) {
            return None;
        }
        scale *= inv_s;
    }
    let piv_tol = scale * 1e-13;
    for c in 0..n {
        let mut p = c;
        let mut p_abs = g[c * n + c].abs();
        for r in c + 1..n {
            let v = g[r * n + c].abs();
            if v > p_abs {
                p_abs = v;
                p = r;
            }
        }
        if !p_abs.is_finite() || p_abs <= piv_tol {
            return None;
        }
        if p != c {
            for k in 0..n {
                g.swap(c * n + k, p * n + k);
            }
            h.swap(c, p);
        }
        let diag = g[c * n + c];
        for r in c + 1..n {
            let f = g[r * n + c] / diag;
            if f != 0.0 {
                for k in c..n {
                    g[r * n + k] -= f * g[c * n + k];
                }
                h[r] -= f * h[c];
            }
        }
    }
    let mut x = vec![0.0; n];
    for r in (0..n).rev() {
        let mut s = h[r];
        for k in r + 1..n {
            s -= g[r * n + k] * x[k];
        }
        let diag = g[r * n + r];
        if !diag.is_finite() || diag.abs() <= piv_tol {
            return None;
        }
        let xr = s / diag;
        if !xr.is_finite() {
            return None;
        }
        x[r] = xr;
    }
    Some(x)
}

/// Factorización de Cholesky in-place sobre el triángulo inferior de una matriz simétrica definida
/// positiva `mat` (`n × n`, row-major) devolviendo `½ ln det(M) = Σ ln L_{ii}` o `NaN` si algún
/// elemento diagonal no es finito.
pub fn cholesky_half_log_det_lower(mat: &mut [f64], n: usize) -> f64 {
    let Some(n2) = n.checked_mul(n) else {
        return f64::NAN;
    };
    if n == 0 {
        return 0.0;
    }
    if mat.len() < n2 {
        return f64::NAN;
    }
    let mut log_det_half = 0.0;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = mat[i * n + j];
            for k in 0..j {
                sum -= mat[i * n + k] * mat[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return f64::NAN;
                }
                let diag = sum.sqrt();
                mat[i * n + i] = diag;
                log_det_half += diag.ln();
            } else {
                mat[i * n + j] = sum / mat[j * n + j];
            }
        }
    }
    log_det_half
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigen_residuals() {
        let mut rng = crate::rng::SplitMix64::new(11);
        for &n in &[2usize, 7, 40] {
            let a: Vec<C> = (0..n * n).map(|_| Complex::new(rng.gauss(), rng.gauss())).collect();
            let e = eig(a.clone(), n);
            for k in 0..n {
                let v = &e.vectors[k];
                let mut worst = 0.0f64;
                for i in 0..n {
                    let mut s = Complex::new(0.0, 0.0);
                    for j in 0..n {
                        s += a[i * n + j] * v[j];
                    }
                    worst = worst.max((s - e.values[k] * v[i]).norm());
                }
                assert!(worst < 1e-8, "n = {n}, k = {k}: residuo {worst:e}");
            }
        }
    }

    #[test]
    fn hermitian_eigenvalues_match() {
        let mut rng = crate::rng::SplitMix64::new(5);
        for &n in &[3usize, 17, 60] {
            let mut a = vec![Complex::new(0.0, 0.0); n * n];
            for i in 0..n {
                a[i * n + i] = Complex::new(rng.gauss(), 0.0);
                for j in i + 1..n {
                    let z = Complex::new(rng.gauss(), rng.gauss());
                    a[i * n + j] = z;
                    a[j * n + i] = z.conj();
                }
            }
            let h = hermitian_eigvals(a.clone(), n);
            let mut g: Vec<f64> = eig(a, n).values.iter().map(|v| v.re).collect();
            g.sort_by(f64::total_cmp);
            let err = h.iter().zip(&g).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
            assert!(err < 1e-9, "n = {n}: {err:e}");
        }
    }

    #[test]
    fn svd_and_linear_nan_safe() {
        // SVD real y compleja con entrada NaN/Inf deben propagar NaN en lugar de sustituir silenciosamente por 0.0
        let a = vec![1.0, f64::NAN, 0.0, 2.0, 0.0, 0.0];
        let (u, s, vt) = svd_real_tall(&a, 3, 2);
        assert_eq!((u.len(), s.len(), vt.len()), (6, 2, 4));
        assert!(s.iter().all(|v| v.is_nan()) && u.iter().all(|v| v.is_nan()) && vt.iter().all(|v| v.is_nan()));
        let ac = vec![
            C::new(1.0, 0.0), C::new(0.0, f64::INFINITY),
            C::new(0.0, 0.0), C::new(2.0, 0.0),
            C::new(0.0, 0.0), C::new(0.0, 0.0),
        ];
        let (uc, sc, vhc) = svd_complex_tall(&ac, 3, 2);
        assert_eq!((uc.len(), sc.len(), vhc.len()), (6, 2, 4));
        assert!(
            sc.iter().all(|v| v.is_nan())
                && uc.iter().all(|z| z.re.is_nan() && z.im.is_nan())
                && vhc.iter().all(|z| z.re.is_nan() && z.im.is_nan())
        );
        assert!(solve_linear_dense(vec![f64::NAN, 0.0, 0.0, 1.0], vec![1.0, 1.0], 0.0).is_none());
        assert!(expm_c64(&[], 4).is_empty());
    }
}
