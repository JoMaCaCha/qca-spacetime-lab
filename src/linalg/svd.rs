//! SVD de Jacobi en búferes planos (`svd_real_tall`, `svd_complex_tall`), completado isométrico y ortonormalización DGKS.

use super::{cz, pow2_scale, Complex, C};

trait DgksScalar: Copy {
    fn zero() -> Self;
    fn one() -> Self;
    fn conj(self) -> Self;
    fn abs_max(self) -> f64;
    fn norm_sqr(self) -> f64;
    fn mul(self, rhs: Self) -> Self;
    fn add_assign(&mut self, rhs: Self);
    fn sub_assign(&mut self, rhs: Self);
    fn scale_f64(self, s: f64) -> Self;
}

impl DgksScalar for f64 {
    #[inline(always)]
    fn zero() -> Self {
        0.0
    }
    #[inline(always)]
    fn one() -> Self {
        1.0
    }
    #[inline(always)]
    fn conj(self) -> Self {
        self
    }
    #[inline(always)]
    fn abs_max(self) -> f64 {
        self.abs()
    }
    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        self * self
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self -= rhs;
    }
    #[inline(always)]
    fn scale_f64(self, s: f64) -> Self {
        self * s
    }
}

impl DgksScalar for C {
    #[inline(always)]
    fn zero() -> Self {
        cz()
    }
    #[inline(always)]
    fn one() -> Self {
        Complex::new(1.0, 0.0)
    }
    #[inline(always)]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }
    #[inline(always)]
    fn abs_max(self) -> f64 {
        self.re.abs().max(self.im.abs())
    }
    #[inline(always)]
    fn norm_sqr(self) -> f64 {
        Complex::norm_sqr(&self)
    }
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self * rhs
    }
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        *self += rhs;
    }
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        *self -= rhs;
    }
    #[inline(always)]
    fn scale_f64(self, s: f64) -> Self {
        self * s
    }
}

/// Norma euclídea escalada por `max_abs` cuando el rango excede `[1e-100, 1e100]`
/// para evitar desbordamiento (> 1e154) y subdesbordamiento (< 1e-154) sin sobrecoste en rango normal.
#[inline]
fn scaled_norm_dgks<T: DgksScalar>(w: &[T]) -> f64 {
    let mut scale = 0.0f64;
    for &x in w {
        let a = x.abs_max();
        if !a.is_finite() {
            return f64::NAN;
        }
        if a > scale {
            scale = a;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    if (1e-100..=1e100).contains(&scale) {
        w.iter().map(|&x| x.norm_sqr()).sum::<f64>().sqrt()
    } else {
        let inv = 1.0 / scale;
        let sum: f64 = w.iter().map(|&x| x.scale_f64(inv).norm_sqr()).sum();
        scale * sum.sqrt()
    }
}

trait DgksBasis<T: DgksScalar> {
    fn project_out(&self, w: &mut [T]);
}

impl<T: DgksScalar> DgksBasis<T> for [Vec<T>] {
    #[inline]
    fn project_out(&self, w: &mut [T]) {
        for vk in self {
            if vk.len() != w.len() {
                continue;
            }
            let mut dot = T::zero();
            for (&vi, &wi) in vk.iter().zip(w.iter()) {
                dot.add_assign(vi.conj().mul(wi));
            }
            for (wi, &vi) in w.iter_mut().zip(vk.iter()) {
                wi.sub_assign(vi.mul(dot));
            }
        }
    }
}

struct RowMajorCols<'a, T> {
    u: &'a [T],
    k: usize,
    filled: usize,
}

impl<T: DgksScalar> DgksBasis<T> for RowMajorCols<'_, T> {
    #[inline]
    fn project_out(&self, w: &mut [T]) {
        for col in 0..self.filled {
            let mut dot = T::zero();
            for (r, &wr) in w.iter().enumerate() {
                dot.add_assign(self.u[r * self.k + col].conj().mul(wr));
            }
            for (r, wr) in w.iter_mut().enumerate() {
                wr.sub_assign(self.u[r * self.k + col].mul(dot));
            }
        }
    }
}

/// Núcleo unificado de reortogonalización Gram–Schmidt modificada con segunda pasada DGKS (`0.7`)
/// y norma escalada segura contra desbordamiento/subdesbordamiento.
#[inline]
fn reorth_dgks_core<T: DgksScalar, B: DgksBasis<T> + ?Sized>(w: &mut [T], basis: &B) -> f64 {
    let mut nrm = scaled_norm_dgks(w);
    if !nrm.is_finite() || nrm == 0.0 {
        return nrm;
    }
    for pass in 0..2 {
        basis.project_out(w);
        let new_nrm = scaled_norm_dgks(w);
        if !new_nrm.is_finite() {
            return new_nrm;
        }
        if pass == 0 && new_nrm >= 0.7 * nrm {
            return new_nrm;
        }
        nrm = new_nrm;
    }
    nrm
}

fn complete_isometry_core<T: DgksScalar>(u: &mut [T], m: usize, k: usize, rank: usize) {
    let Some(mk) = m.checked_mul(k) else {
        return;
    };
    if m == 0 || k == 0 || u.len() < mk {
        return;
    }
    let mut filled = rank.min(k).min(m);
    let mut v = vec![T::zero(); m];
    for cand in 0..m {
        if filled >= k || filled >= m {
            break;
        }
        v.fill(T::zero());
        v[cand] = T::one();
        let nrm = reorth_dgks_core(&mut v, &RowMajorCols { u, k, filled });
        if nrm > 1e-10 && nrm.is_finite() {
            let inv = 1.0 / nrm;
            for (r, &vr) in v.iter().enumerate() {
                u[r * k + filled] = vr.scale_f64(inv);
            }
            filled += 1;
        }
    }
}

/// Completa con Gram–Schmidt (doble pasada DGKS) las columnas nulas de una matriz real `m×k` (fila mayor)
/// a partir de `rank` para garantizar isometría (`U^T U = I`) incluso ante rango deficiente.
pub fn complete_real_isometry(u: &mut [f64], m: usize, k: usize, rank: usize) {
    complete_isometry_core(u, m, k, rank);
}

/// Completa con Gram–Schmidt (doble pasada DGKS) las columnas nulas de una matriz compleja `m×k` (fila mayor)
/// a partir de `rank` para garantizar isometría (`U† U = I`) incluso ante rango deficiente.
pub fn complete_complex_isometry(u: &mut [C], m: usize, k: usize, rank: usize) {
    complete_isometry_core(u, m, k, rank);
}

/// SVD delgada real `A = U · diag(S) · V^T` para matriz `m × n` (fila mayor) con `m >= n`,
/// usando Jacobi unilateral en búferes planos contiguos y protección ante `NaN` en el ordenamiento.
pub fn svd_real_tall(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let Some(mn) = m.checked_mul(n) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    if m == 0 || n == 0 || a.len() < mn {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if m < n {
        let mut at = vec![0.0; mn];
        for i in 0..m {
            for j in 0..n {
                at[j * m + i] = a[i * n + j];
            }
        }
        let (ut, s, vt) = svd_real_tall(&at, n, m);
        let k = s.len();
        let mut u = vec![0.0; m * k];
        let mut v_tr = vec![0.0; k * n];
        for i in 0..m {
            for c in 0..k {
                u[i * k + c] = vt[c * m + i];
            }
        }
        for c in 0..k {
            for j in 0..n {
                v_tr[c * n + j] = ut[j * k + c];
            }
        }
        return (u, s, v_tr);
    }
    let max_abs = a[..mn]
        .iter()
        .filter(|v| v.is_finite())
        .map(|v| v.abs())
        .fold(0.0f64, f64::max);
    let mut vcols = vec![0.0f64; n * n];
    for j in 0..n {
        vcols[j * n + j] = 1.0;
    }
    if max_abs == 0.0 {
        let mut u = vec![0.0; mn];
        complete_real_isometry(&mut u, m, n, 0);
        return (u, vec![0.0; n], vcols);
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    // Column-major flat buffers pre-escalados por potencia exacta de 2 (0 ULP) si max_abs es extremo
    let mut cols = vec![0.0f64; mn];
    for i in 0..m {
        for j in 0..n {
            let val = a[i * n + j];
            cols[j * m + i] = if val.is_finite() { val * inv_scale } else { 0.0 };
        }
    }

    let mut col_norm2: Vec<f64> = (0..n)
        .map(|j| cols[j * m..(j + 1) * m].iter().map(|&v| v * v).sum::<f64>())
        .collect();
    let mut col_norm: Vec<f64> = col_norm2
        .iter()
        .map(|&n2| {
            let nr = n2.sqrt();
            if nr.is_finite() { nr } else { 0.0 }
        })
        .collect();

    for _ in 0..60 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let app = col_norm2[p];
                let aqq = col_norm2[q];
                if app == 0.0 || aqq == 0.0 {
                    continue;
                }
                let cp = p * m;
                let cq = q * m;
                let mut apq = 0.0;
                for i in 0..m {
                    apq += cols[cp + i] * cols[cq + i];
                }
                if apq.abs() <= 1e-14 * (col_norm[p] * col_norm[q]).max(1e-300) {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let (mut new_app, mut new_aqq) = (0.0, 0.0);
                for i in 0..m {
                    let xp = cols[cp + i];
                    let xq = cols[cq + i];
                    let np = c * xp - s * xq;
                    let nq = s * xp + c * xq;
                    cols[cp + i] = np;
                    cols[cq + i] = nq;
                    new_app += np * np;
                    new_aqq += nq * nq;
                }
                col_norm2[p] = new_app;
                col_norm2[q] = new_aqq;
                col_norm[p] = if new_app.is_finite() { new_app.sqrt() } else { 0.0 };
                col_norm[q] = if new_aqq.is_finite() { new_aqq.sqrt() } else { 0.0 };
                let vp = p * n;
                let vq = q * n;
                for i in 0..n {
                    let xp = vcols[vp + i];
                    let xq = vcols[vq + i];
                    vcols[vp + i] = c * xp - s * xq;
                    vcols[vq + i] = s * xp + c * xq;
                }
            }
        }
        if converged {
            break;
        }
    }

    let norms = col_norm;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));

    let k = n;
    let s_max = norms[order[0]];
    let rank_tol = 1e-15 * s_max;
    let mut u = vec![0.0; m * k];
    let mut s = vec![0.0; k];
    let mut vt = vec![0.0; k * n];
    let mut rank = 0usize;
    for (idx, &col) in order.iter().enumerate() {
        let sig = norms[col];
        s[idx] = sig * scale_back;
        if sig > rank_tol && sig > 0.0 {
            let inv = 1.0 / sig;
            let dst_col = rank;
            for i in 0..m {
                u[i * k + dst_col] = cols[col * m + i] * inv;
            }
            rank += 1;
        }
        for j in 0..n {
            vt[idx * n + j] = vcols[col * n + j];
        }
    }
    if rank < k {
        complete_real_isometry(&mut u, m, k, rank);
    }
    (u, s, vt)
}

/// SVD delgada compleja `A = U · diag(S) · V†` para matriz `m × n` (fila mayor),
/// usando Jacobi unilateral en búferes planos contiguos y protección ante `NaN`.
pub fn svd_complex_tall(a: &[C], m: usize, n: usize) -> (Vec<C>, Vec<f64>, Vec<C>) {
    let Some(mn) = m.checked_mul(n) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    if m == 0 || n == 0 || a.len() < mn {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    if m < n {
        let mut ah = vec![cz(); mn];
        for i in 0..m {
            for j in 0..n {
                ah[j * m + i] = a[i * n + j].conj();
            }
        }
        let (ut, s, vt) = svd_complex_tall(&ah, n, m);
        let k = s.len();
        let mut u = vec![cz(); m * k];
        let mut v_dag = vec![cz(); k * n];
        for i in 0..m {
            for c in 0..k {
                u[i * k + c] = vt[c * m + i].conj();
            }
        }
        for c in 0..k {
            for j in 0..n {
                v_dag[c * n + j] = ut[j * k + c].conj();
            }
        }
        return (u, s, v_dag);
    }
    let max_abs = a[..mn]
        .iter()
        .filter(|z| z.re.is_finite() && z.im.is_finite())
        .map(|z| z.re.abs().max(z.im.abs()))
        .fold(0.0f64, f64::max);
    let mut vcols = vec![cz(); n * n];
    for j in 0..n {
        vcols[j * n + j] = Complex::new(1.0, 0.0);
    }
    if max_abs == 0.0 {
        let mut u = vec![cz(); mn];
        complete_complex_isometry(&mut u, m, n, 0);
        return (u, vec![0.0; n], vcols);
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    let mut cols = vec![cz(); mn];
    for i in 0..m {
        for j in 0..n {
            let z = a[i * n + j];
            cols[j * m + i] = if z.re.is_finite() && z.im.is_finite() { z * inv_scale } else { cz() };
        }
    }

    let mut col_norm2: Vec<f64> = (0..n)
        .map(|j| cols[j * m..(j + 1) * m].iter().map(|z| z.norm_sqr()).sum::<f64>())
        .collect();
    let mut col_norm: Vec<f64> = col_norm2
        .iter()
        .map(|&n2| {
            let nr = n2.sqrt();
            if nr.is_finite() { nr } else { 0.0 }
        })
        .collect();

    for _ in 0..60 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let app = col_norm2[p];
                let aqq = col_norm2[q];
                if app == 0.0 || aqq == 0.0 {
                    continue;
                }
                let cp = p * m;
                let cq = q * m;
                let mut apq = cz();
                for i in 0..m {
                    apq += cols[cp + i].conj() * cols[cq + i];
                }
                let mag = apq.re.hypot(apq.im);
                if mag <= 1e-14 * (col_norm[p] * col_norm[q]).max(1e-300) {
                    continue;
                }
                converged = false;
                let ph = apq / mag;
                let tau = (aqq - app) / (2.0 * mag);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let s_ph = ph * s;
                let s_ph_conj = ph.conj() * s;
                let (mut new_app, mut new_aqq) = (0.0, 0.0);
                for i in 0..m {
                    let xp = cols[cp + i];
                    let xq = cols[cq + i];
                    let np = xp * c - xq * s_ph_conj;
                    let nq = xp * s_ph + xq * c;
                    cols[cp + i] = np;
                    cols[cq + i] = nq;
                    new_app += np.norm_sqr();
                    new_aqq += nq.norm_sqr();
                }
                col_norm2[p] = new_app;
                col_norm2[q] = new_aqq;
                col_norm[p] = if new_app.is_finite() { new_app.sqrt() } else { 0.0 };
                col_norm[q] = if new_aqq.is_finite() { new_aqq.sqrt() } else { 0.0 };
                let vp = p * n;
                let vq = q * n;
                for i in 0..n {
                    let xp = vcols[vp + i];
                    let xq = vcols[vq + i];
                    vcols[vp + i] = xp * c - xq * s_ph_conj;
                    vcols[vq + i] = xp * s_ph + xq * c;
                }
            }
        }
        if converged {
            break;
        }
    }

    let norms = col_norm;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| norms[j].total_cmp(&norms[i]));

    let k = n;
    let s_max = norms[order[0]];
    let rank_tol = 1e-15 * s_max;
    let mut u = vec![cz(); m * k];
    let mut s = vec![0.0; k];
    let mut vdag = vec![cz(); k * n];
    let mut rank = 0usize;
    for (idx, &col) in order.iter().enumerate() {
        let sig = norms[col];
        s[idx] = sig * scale_back;
        if sig > rank_tol && sig > 0.0 {
            let inv = 1.0 / sig;
            let dst_col = rank;
            for i in 0..m {
                u[i * k + dst_col] = cols[col * m + i] * inv;
            }
            rank += 1;
        }
        for j in 0..n {
            vdag[idx * n + j] = vcols[col * n + j].conj();
        }
    }
    if rank < k {
        complete_complex_isometry(&mut u, m, k, rank);
    }
    (u, s, vdag)
}

/// Ortonormaliza un conjunto de vectores complejos mediante Gram–Schmidt modificado con doble pasada DGKS.
/// Devuelve los vectores linealmente independientes ortonormales (descartando longitudes incompatibles).
pub fn orthonormalize_columns(vecs: &[Vec<C>], tol: f64) -> Vec<Vec<C>> {
    if !tol.is_finite() || tol < 0.0 {
        return Vec::new();
    }
    let mut out: Vec<Vec<C>> = Vec::with_capacity(vecs.len());
    let mut expected_len: Option<usize> = None;
    for v in vecs {
        if v.is_empty() {
            continue;
        }
        if let Some(elen) = expected_len {
            if v.len() != elen {
                continue;
            }
        }
        let n0 = scaled_norm_dgks(v);
        if !n0.is_finite() || n0 <= tol {
            continue;
        }
        // Pre-escalar por 1/n0 evita overflow/underflow durante los productos internos de DGKS.
        let inv0 = 1.0 / n0;
        let mut cur: Vec<C> = v.iter().map(|&z| z * inv0).collect();
        let nrm_rel = reorth_dgks_core(&mut cur, out.as_slice());
        let nrm_eff = nrm_rel * n0;
        if nrm_rel.is_finite() && nrm_rel > 0.0 && nrm_eff > tol {
            let inv = 1.0 / nrm_rel;
            for z in &mut cur {
                *z *= inv;
            }
            if expected_len.is_none() {
                expected_len = Some(cur.len());
            }
            out.push(cur);
        }
    }
    out
}

/// Reortogonalización Gram–Schmidt modificada real con segunda pasada DGKS (`||w_after|| < 0.7 ||w_before||`).
pub fn reorth_real_dgks(w: &mut [f64], basis: &[Vec<f64>]) -> f64 {
    reorth_dgks_core(w, basis)
}

/// Reortogonalización Gram–Schmidt modificada compleja con segunda pasada DGKS.
pub fn reorth_complex_dgks(w: &mut [C], basis: &[Vec<C>]) -> f64 {
    reorth_dgks_core(w, basis)
}
