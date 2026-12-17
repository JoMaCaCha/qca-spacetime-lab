//! SVD de Jacobi en búferes planos (`svd_real_tall`, `svd_complex_tall`), completado isométrico y ortonormalización DGKS.

use super::{cz, pow2_scale, Complex, C};

trait DgksScalar: Copy {
    fn zero() -> Self;
    fn one() -> Self;
    fn nan() -> Self;
    fn is_zero(self) -> bool;
    fn is_finite_val(self) -> bool;
    fn conj(self) -> Self;
    fn abs_max(self) -> f64;
    fn abs_hypot(self) -> f64;
    fn norm_sqr(self) -> f64;
    fn mul(self, rhs: Self) -> Self;
    fn add_assign(&mut self, rhs: Self);
    fn sub_assign(&mut self, rhs: Self);
    fn scale_f64(self, s: f64) -> Self;
    fn div_f64(self, s: f64) -> Self;
    fn slice_norm(w: &[Self]) -> f64;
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
    fn nan() -> Self {
        f64::NAN
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0.0
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.is_finite()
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
    fn abs_hypot(self) -> f64 {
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
    #[inline(always)]
    fn div_f64(self, s: f64) -> Self {
        self / s
    }
    #[inline]
    fn slice_norm(w: &[Self]) -> f64 {
        crate::util::scaled_norm_f64(w)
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
    fn nan() -> Self {
        Complex::new(f64::NAN, f64::NAN)
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    #[inline(always)]
    fn is_finite_val(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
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
    fn abs_hypot(self) -> f64 {
        self.re.hypot(self.im)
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
    #[inline(always)]
    fn div_f64(self, s: f64) -> Self {
        Complex::new(self.re / s, self.im / s)
    }
    #[inline]
    fn slice_norm(w: &[Self]) -> f64 {
        crate::util::scaled_norm_c64(w)
    }
}

/// Norma euclídea escalada (delegada a `crate::util::scaled_norm_{f64,c64}`).
#[inline]
fn scaled_norm_dgks<T: DgksScalar>(w: &[T]) -> f64 {
    T::slice_norm(w)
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

struct FlatBasis<'a, T> {
    data: &'a [T],
    dim: usize,
    count: usize,
}

impl<T: DgksScalar> DgksBasis<T> for FlatBasis<'_, T> {
    #[inline]
    fn project_out(&self, w: &mut [T]) {
        if self.dim == 0 || w.len() != self.dim {
            return;
        }
        for k in 0..self.count {
            let vk = &self.data[k * self.dim..(k + 1) * self.dim];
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
    if !a[..mn].iter().all(|v| v.is_finite()) {
        let k = m.min(n);
        return (vec![f64::NAN; m * k], vec![f64::NAN; k], vec![f64::NAN; k * n]);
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
    if m >= 2 * n && n >= 4 {
        // Prerreducción QR delgada A = Q·R (m×n, n×n) para reducir Jacobi de O(m n² sweeps) a O(n³ sweeps).
        let (q, r) = qr_thin_core(&a[..mn], m, n);
        if q.len() == mn && r.len() == n * n && r.iter().all(|v| v.is_finite()) {
            let (u_r, s, vt) = svd_real_tall(&r, n, n);
            if s.len() == n && u_r.len() == n * n && vt.len() == n * n && s.iter().all(|v| v.is_finite()) {
                let mut u = vec![0.0f64; mn];
                for i in 0..m {
                    let q_row = &q[i * n..(i + 1) * n];
                    let u_row = &mut u[i * n..(i + 1) * n];
                    for k in 0..n {
                        let qik = q_row[k];
                        if qik != 0.0 {
                            let ur_row = &u_r[k * n..(k + 1) * n];
                            for (dst, &urkj) in u_row.iter_mut().zip(ur_row) {
                                *dst += qik * urkj;
                            }
                        }
                    }
                }
                return (u, s, vt);
            }
        }
    }
    let max_abs = a[..mn].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    let mut vcols = vec![0.0f64; n * n];
    for j in 0..n {
        vcols[j * n + j] = 1.0;
    }
    if max_abs == 0.0 {
        let mut u = vec![0.0; mn];
        for j in 0..n {
            u[j * n + j] = 1.0;
        }
        return (u, vec![0.0; n], vcols);
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    // Column-major flat buffers pre-escalados por potencia exacta de 2 (0 ULP) si max_abs es extremo
    let mut cols = vec![0.0f64; mn];
    for i in 0..m {
        for j in 0..n {
            cols[j * m + i] = a[i * n + j] * inv_scale;
        }
    }

    let mut col_norm: Vec<f64> = (0..n)
        .map(|j| crate::util::scaled_norm_f64(&cols[j * m..(j + 1) * m]))
        .collect();
    if !col_norm.iter().all(|v| v.is_finite()) {
        return (vec![f64::NAN; mn], vec![f64::NAN; n], vec![f64::NAN; n * n]);
    }
    let mut col_norm2: Vec<f64> = col_norm.iter().map(|&nr| nr * nr).collect();

    let mut did_converge = false;
    for _ in 0..100 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let np_cur = col_norm[p];
                let nq_cur = col_norm[q];
                if np_cur == 0.0 || nq_cur == 0.0 {
                    continue;
                }
                let cp = p * m;
                let cq = q * m;
                let (app, aqq, apq, prod_norm) = if (1e-140..=1e140).contains(&np_cur)
                    && (1e-140..=1e140).contains(&nq_cur)
                {
                    let mut dot = 0.0;
                    for i in 0..m {
                        dot += cols[cp + i] * cols[cq + i];
                    }
                    (col_norm2[p], col_norm2[q], dot, np_cur * nq_cur)
                } else {
                    let spq = np_cur.max(nq_cur);
                    let np_s = np_cur / spq;
                    let nq_s = nq_cur / spq;
                    let mut dot = 0.0;
                    for i in 0..m {
                        dot += (cols[cp + i] / spq) * (cols[cq + i] / spq);
                    }
                    (np_s * np_s, nq_s * nq_s, dot, np_s * nq_s)
                };
                if !apq.is_finite() {
                    return (vec![f64::NAN; mn], vec![f64::NAN; n], vec![f64::NAN; n * n]);
                }
                if apq.abs() <= 1e-14 * prod_norm {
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
                if !new_app.is_finite() || !new_aqq.is_finite() {
                    return (vec![f64::NAN; mn], vec![f64::NAN; n], vec![f64::NAN; n * n]);
                }
                let nr_p = if new_app > 1e-280 {
                    new_app.sqrt()
                } else {
                    crate::util::scaled_norm_f64(&cols[cp..cp + m])
                };
                let nr_q = if new_aqq > 1e-280 {
                    new_aqq.sqrt()
                } else {
                    crate::util::scaled_norm_f64(&cols[cq..cq + m])
                };
                if !nr_p.is_finite() || !nr_q.is_finite() {
                    return (vec![f64::NAN; mn], vec![f64::NAN; n], vec![f64::NAN; n * n]);
                }
                col_norm[p] = nr_p;
                col_norm[q] = nr_q;
                col_norm2[p] = new_app;
                col_norm2[q] = new_aqq;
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
            did_converge = true;
            break;
        }
    }
    if !did_converge {
        return (vec![f64::NAN; mn], vec![f64::NAN; n], vec![f64::NAN; n * n]);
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
    if !a[..mn].iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        let k = m.min(n);
        let nan_c = Complex::new(f64::NAN, f64::NAN);
        return (vec![nan_c; m * k], vec![f64::NAN; k], vec![nan_c; k * n]);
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
    if m >= 2 * n && n >= 4 {
        // Prerreducción QR compleja delgada A = Q·R para acelerar Jacobi en matrices altas (DMRG/MPS).
        let (q, r) = qr_thin_core(&a[..mn], m, n);
        if q.len() == mn && r.len() == n * n && r.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            let (u_r, s, vt) = svd_complex_tall(&r, n, n);
            if s.len() == n && u_r.len() == n * n && vt.len() == n * n && s.iter().all(|v| v.is_finite()) {
                let mut u = vec![cz(); mn];
                for i in 0..m {
                    let q_row = &q[i * n..(i + 1) * n];
                    let u_row = &mut u[i * n..(i + 1) * n];
                    for k in 0..n {
                        let qik = q_row[k];
                        if qik.re != 0.0 || qik.im != 0.0 {
                            let ur_row = &u_r[k * n..(k + 1) * n];
                            for (dst, &urkj) in u_row.iter_mut().zip(ur_row) {
                                *dst += qik * urkj;
                            }
                        }
                    }
                }
                return (u, s, vt);
            }
        }
    }
    let max_abs = a[..mn]
        .iter()
        .map(|z| z.re.abs().max(z.im.abs()))
        .fold(0.0f64, f64::max);
    let mut vcols = vec![cz(); n * n];
    for j in 0..n {
        vcols[j * n + j] = Complex::new(1.0, 0.0);
    }
    if max_abs == 0.0 {
        let mut u = vec![cz(); mn];
        for j in 0..n {
            u[j * n + j] = Complex::new(1.0, 0.0);
        }
        return (u, vec![0.0; n], vcols);
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    let mut cols = vec![cz(); mn];
    for i in 0..m {
        for j in 0..n {
            cols[j * m + i] = a[i * n + j] * inv_scale;
        }
    }

    let nan_out = || {
        let nan_c = Complex::new(f64::NAN, f64::NAN);
        (vec![nan_c; mn], vec![f64::NAN; n], vec![nan_c; n * n])
    };
    let mut col_norm: Vec<f64> = (0..n)
        .map(|j| crate::util::scaled_norm_c64(&cols[j * m..(j + 1) * m]))
        .collect();
    if !col_norm.iter().all(|v| v.is_finite()) {
        return nan_out();
    }
    let mut col_norm2: Vec<f64> = col_norm.iter().map(|&nr| nr * nr).collect();

    let mut did_converge = false;
    for _ in 0..100 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let np_cur = col_norm[p];
                let nq_cur = col_norm[q];
                if np_cur == 0.0 || nq_cur == 0.0 {
                    continue;
                }
                let cp = p * m;
                let cq = q * m;
                let (app, aqq, apq, prod_norm) = if (1e-140..=1e140).contains(&np_cur)
                    && (1e-140..=1e140).contains(&nq_cur)
                {
                    let mut dot = cz();
                    for i in 0..m {
                        dot += cols[cp + i].conj() * cols[cq + i];
                    }
                    (col_norm2[p], col_norm2[q], dot, np_cur * nq_cur)
                } else {
                    let spq = np_cur.max(nq_cur);
                    let np_s = np_cur / spq;
                    let nq_s = nq_cur / spq;
                    let mut dot = cz();
                    for i in 0..m {
                        dot += (cols[cp + i] / spq).conj() * (cols[cq + i] / spq);
                    }
                    (np_s * np_s, nq_s * nq_s, dot, np_s * nq_s)
                };
                if !(apq.re.is_finite() && apq.im.is_finite()) {
                    return nan_out();
                }
                let mag = apq.re.hypot(apq.im);
                if !mag.is_finite() {
                    return nan_out();
                }
                if mag <= 1e-14 * prod_norm {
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
                if !new_app.is_finite() || !new_aqq.is_finite() {
                    return nan_out();
                }
                let nr_p = if new_app > 1e-280 {
                    new_app.sqrt()
                } else {
                    crate::util::scaled_norm_c64(&cols[cp..cp + m])
                };
                let nr_q = if new_aqq > 1e-280 {
                    new_aqq.sqrt()
                } else {
                    crate::util::scaled_norm_c64(&cols[cq..cq + m])
                };
                if !nr_p.is_finite() || !nr_q.is_finite() {
                    return nan_out();
                }
                col_norm[p] = nr_p;
                col_norm[q] = nr_q;
                col_norm2[p] = new_app;
                col_norm2[q] = new_aqq;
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
            did_converge = true;
            break;
        }
    }
    if !did_converge {
        return (
            vec![Complex::new(f64::NAN, f64::NAN); mn],
            vec![f64::NAN; n],
            vec![Complex::new(f64::NAN, f64::NAN); n * n],
        );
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
        // Dividir directamente por `n0` evita overflow/underflow incluso en subnormales (`1.0 / n0 -> +Inf`).
        let mut cur: Vec<C> = v.iter().map(|&z| z / n0).collect();
        let nrm_rel = reorth_dgks_core(&mut cur, out.as_slice());
        let nrm_eff = nrm_rel * n0;
        if nrm_rel.is_finite() && nrm_rel > 0.0 && nrm_eff > tol {
            for z in &mut cur {
                *z /= nrm_rel;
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

/// Reortogonalización DGKS real contra una base contigua plana (`count × dim`).
pub(crate) fn reorth_real_dgks_flat(w: &mut [f64], basis: &[f64], dim: usize, count: usize) -> f64 {
    reorth_dgks_core(w, &FlatBasis { data: basis, dim, count })
}

/// Reortogonalización Gram–Schmidt modificada compleja con segunda pasada DGKS.
pub fn reorth_complex_dgks(w: &mut [C], basis: &[Vec<C>]) -> f64 {
    reorth_dgks_core(w, basis)
}

/// Reortogonalización DGKS compleja contra una base contigua plana (`count × dim`).
pub(crate) fn reorth_complex_dgks_flat(w: &mut [C], basis: &[C], dim: usize, count: usize) -> f64 {
    reorth_dgks_core(w, &FlatBasis { data: basis, dim, count })
}

/// Factorización QR delgada de Householder `A = Q · R` (`m × n`, fila mayor) con `k = min(m, n)`,
/// `Q` (`m × k`, `Q† Q = I_k`) y `R` (`k × n`, trapezoidal superior). Escala por potencia exacta de 2
/// ante rangos extremos para evitar desbordamiento/subdesbordamiento.
fn qr_thin_core<T: DgksScalar>(a: &[T], m: usize, n: usize) -> (Vec<T>, Vec<T>) {
    let Some(mn) = m.checked_mul(n) else {
        return (Vec::new(), Vec::new());
    };
    if m == 0 || n == 0 || a.len() < mn {
        return (Vec::new(), Vec::new());
    }
    let k = m.min(n);
    let mut max_abs = 0.0f64;
    for &val in &a[..mn] {
        if !val.is_finite_val() {
            return (vec![T::nan(); m * k], vec![T::nan(); k * n]);
        }
        let am = val.abs_max();
        if am > max_abs {
            max_abs = am;
        }
    }
    if max_abs == 0.0 {
        let mut q = vec![T::zero(); m * k];
        for j in 0..k {
            q[j * k + j] = T::one();
        }
        return (q, vec![T::zero(); k * n]);
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    let mut work: Vec<T> = a[..mn].iter().map(|&v| v.scale_f64(inv_scale)).collect();
    let mut taus = vec![0.0f64; k];
    let mut dots = vec![T::zero(); n.max(k)];

    for j in 0..k {
        if j + 1 >= m {
            break;
        }
        let mut sub_scale = 0.0f64;
        for r in (j + 1)..m {
            let a = work[r * n + j].abs_max();
            if !a.is_finite() {
                return (vec![T::nan(); m * k], vec![T::nan(); k * n]);
            }
            if a > sub_scale {
                sub_scale = a;
            }
        }
        if sub_scale == 0.0 {
            continue;
        }
        let sub_norm = if (1e-100..=1e100).contains(&sub_scale) {
            let mut sigma = 0.0f64;
            for r in (j + 1)..m {
                sigma += work[r * n + j].norm_sqr();
            }
            sigma.sqrt()
        } else {
            let mut sigma = 0.0f64;
            for r in (j + 1)..m {
                sigma += work[r * n + j].div_f64(sub_scale).norm_sqr();
            }
            sub_scale * sigma.sqrt()
        };
        if !sub_norm.is_finite() || sub_norm == 0.0 {
            continue;
        }
        let x0 = work[j * n + j];
        let ax0 = x0.abs_hypot();
        let xnorm = ax0.hypot(sub_norm);
        if !xnorm.is_finite() || xnorm == 0.0 {
            continue;
        }
        let phase = if ax0 > 0.0 { x0.div_f64(ax0) } else { T::one() };
        let alpha = phase.scale_f64(-xnorm);
        let denom = ax0 + xnorm;
        let phase_conj = phase.conj();

        let mut v_norm2 = 1.0f64;
        for r in (j + 1)..m {
            let vr = work[r * n + j].div_f64(denom).mul(phase_conj);
            work[r * n + j] = vr;
            v_norm2 += vr.norm_sqr();
        }
        let tau = 2.0 / v_norm2;
        taus[j] = tau;
        work[j * n + j] = alpha;

        let rem_cols = n - (j + 1);
        if rem_cols > 0 {
            let d = &mut dots[..rem_cols];
            let row_j = j * n + (j + 1);
            d.copy_from_slice(&work[row_j..row_j + rem_cols]);
            for r in (j + 1)..m {
                let vr_conj = work[r * n + j].conj();
                if vr_conj.is_zero() {
                    continue;
                }
                let row_r = r * n + (j + 1);
                for c in 0..rem_cols {
                    d[c].add_assign(vr_conj.mul(work[row_r + c]));
                }
            }
            for dc in d.iter_mut() {
                *dc = dc.scale_f64(tau);
            }
            for c in 0..rem_cols {
                work[row_j + c].sub_assign(d[c]);
            }
            for r in (j + 1)..m {
                let vr = work[r * n + j];
                if vr.is_zero() {
                    continue;
                }
                let row_r = r * n + (j + 1);
                for c in 0..rem_cols {
                    work[row_r + c].sub_assign(vr.mul(d[c]));
                }
            }
        }
    }

    // Acumulación retrógrada exacta de Q = H_0 · H_1 · ... · H_{k-1} · [I_k; 0]
    let mut q = vec![T::zero(); m * k];
    for j in 0..k {
        q[j * k + j] = T::one();
    }
    for j in (0..k).rev() {
        let tau = taus[j];
        if tau == 0.0 {
            continue;
        }
        let rem_cols = k - j;
        let d = &mut dots[..rem_cols];
        let q_row_j = j * k + j;
        d.copy_from_slice(&q[q_row_j..q_row_j + rem_cols]);
        for r in (j + 1)..m {
            let vr_conj = work[r * n + j].conj();
            if vr_conj.is_zero() {
                continue;
            }
            let q_row_r = r * k + j;
            for c in 0..rem_cols {
                d[c].add_assign(vr_conj.mul(q[q_row_r + c]));
            }
        }
        for dc in d.iter_mut() {
            *dc = dc.scale_f64(tau);
        }
        for c in 0..rem_cols {
            q[q_row_j + c].sub_assign(d[c]);
        }
        for r in (j + 1)..m {
            let vr = work[r * n + j];
            if vr.is_zero() {
                continue;
            }
            let q_row_r = r * k + j;
            for c in 0..rem_cols {
                q[q_row_r + c].sub_assign(vr.mul(d[c]));
            }
        }
    }

    let mut r_mat = vec![T::zero(); k * n];
    for i in 0..k {
        for c in i..n {
            r_mat[i * n + c] = work[i * n + c].scale_f64(scale_back);
        }
    }
    (q, r_mat)
}

/// Factorización LQ delgada `A = L · Q` (`m × n`, fila mayor) con `k = min(m, n)`,
/// `L` (`m × k`, trapezoidal inferior) y `Q` (`k × n`, `Q Q† = I_k`) mediante QR de `A†`.
fn lq_thin_core<T: DgksScalar>(a: &[T], m: usize, n: usize) -> (Vec<T>, Vec<T>) {
    let Some(mn) = m.checked_mul(n) else {
        return (Vec::new(), Vec::new());
    };
    if m == 0 || n == 0 || a.len() < mn {
        return (Vec::new(), Vec::new());
    }
    let mut ah = vec![T::zero(); mn];
    for i in 0..m {
        for j in 0..n {
            ah[j * m + i] = a[i * n + j].conj();
        }
    }
    let (qt, rt) = qr_thin_core(&ah, n, m);
    let k = m.min(n);
    if qt.len() != n * k || rt.len() != k * m {
        return (Vec::new(), Vec::new());
    }
    let mut l_mat = vec![T::zero(); m * k];
    for i in 0..m {
        let c_end = (i + 1).min(k);
        for c in 0..c_end {
            l_mat[i * k + c] = rt[c * m + i].conj();
        }
    }
    let mut q_mat = vec![T::zero(); k * n];
    for c in 0..k {
        for j in 0..n {
            q_mat[c * n + j] = qt[j * k + c].conj();
        }
    }
    (l_mat, q_mat)
}

/// Factorización QR delgada real de Householder (`A = Q · R`, `Q^T Q = I_k`).
pub fn qr_real_thin(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    qr_thin_core(a, m, n)
}

/// Factorización LQ delgada real de Householder (`A = L · Q`, `Q Q^T = I_k`).
pub fn lq_real_thin(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>) {
    lq_thin_core(a, m, n)
}

/// Factorización QR delgada compleja de Householder (`A = Q · R`, `Q† Q = I_k`).
pub fn qr_complex_thin(a: &[C], m: usize, n: usize) -> (Vec<C>, Vec<C>) {
    qr_thin_core(a, m, n)
}

/// Factorización LQ delgada compleja de Householder (`A = L · Q`, `Q Q† = I_k`).
pub fn lq_complex_thin(a: &[C], m: usize, n: usize) -> (Vec<C>, Vec<C>) {
    lq_thin_core(a, m, n)
}
