//! Álgebra lineal densa compleja y real unificada:
//! - Descomposición de Schur / autovalores (`eig`, `eigvals`), hermítica (`hermitian_eigvals`) y Jacobi simétrica (`jacobi_symmetric`).
//! - SVD de Jacobi en búferes planos (`svd_real_tall`, `svd_complex_tall`) con protección ante `NaN` y completado isométrico DGKS.
//! - Orthonormalización DGKS (`orthonormalize_columns`), eliminación densa con Ridge (`solve_linear_dense`), exponencial matricial (`expm_c64`) y álgebra 2×2 (`M2`).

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
fn cz() -> C {
    Complex::new(0.0, 0.0)
}

/// Par `(inv_scale, scale_back)` con potencia exacta de 2 (0 ULP) cuando `max_abs` está en escala
/// extrema (`< 1e-50` o `> 1e50`) para evitar *overflow*/*underflow* en normas cuadradas.
#[inline]
fn pow2_scale(max_abs: f64) -> (f64, f64) {
    if max_abs > 0.0 && max_abs.is_finite() && !(1e-50..=1e50).contains(&max_abs) {
        let exp = (((max_abs.to_bits() >> 52) & 0x7ff) as i32 - 1023).clamp(-900, 900);
        (2.0f64.powi(-exp), 2.0f64.powi(exp))
    } else {
        (1.0, 1.0)
    }
}

/// División compleja escalada (algoritmo de Smith) que evita *overflow*/*underflow* de `|den|^2`.
#[inline]
fn cdiv_scaled(num: C, den: C) -> C {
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

/// Autovalores y autovectores de `a` (n×n, fila mayor). `a` se destruye.
pub fn eig(a: Vec<C>, n: usize) -> Eigen {
    schur_eig(a, n, true)
}

/// Solo los autovalores de `a` (n×n, fila mayor): la misma iteración QR sin acumular Z.
pub fn eigvals(a: Vec<C>, n: usize) -> Vec<C> {
    schur_eig(a, n, false).values
}

fn schur_eig(mut a: Vec<C>, n: usize, want_vectors: bool) -> Eigen {
    let Some(n2) = n.checked_mul(n) else {
        return Eigen { values: Vec::new(), vectors: Vec::new() };
    };
    if n == 0 || a.len() < n2 {
        return Eigen { values: Vec::new(), vectors: Vec::new() };
    }
    if !a[..n2].iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return Eigen {
            values: vec![Complex::new(f64::NAN, f64::NAN); n],
            vectors: if want_vectors { vec![vec![cz(); n]; n] } else { Vec::new() },
        };
    }
    let max_abs = a[..n2]
        .iter()
        .fold(0.0f64, |acc, z| acc.max(z.re.abs().max(z.im.abs())));
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    if inv_scale != 1.0 {
        for z in &mut a[..n2] {
            *z *= inv_scale;
        }
    }
    let idx = |i: usize, j: usize| i * n + j;
    let mut z = vec![cz(); if want_vectors { n2 } else { 0 }];
    if want_vectors {
        for i in 0..n {
            z[idx(i, i)] = Complex::new(1.0, 0.0);
        }
    }
    // 1) Hessenberg: A ← P·A·P con P = I − 2vv†, acumulando Z ← Z·P
    let mut hv = vec![cz(); n];
    let mut work = vec![cz(); n];
    for k in 0..n.saturating_sub(2) {
        let len = n - (k + 1);
        let mut scale_col = 0.0f64;
        for i in k + 1..n {
            scale_col = scale_col.max(a[idx(i, k)].re.abs().max(a[idx(i, k)].im.abs()));
        }
        if scale_col < 1e-300 {
            continue;
        }
        let inv_sc = 1.0 / scale_col;
        let norm_scaled: f64 = (k + 1..n).map(|i| (a[idx(i, k)] * inv_sc).norm_sqr()).sum::<f64>().sqrt();
        let norm = norm_scaled * scale_col;
        let x0 = a[idx(k + 1, k)];
        let x0n = x0.re.hypot(x0.im);
        let ph = if x0n > 0.0 { x0 / x0n } else { Complex::new(1.0, 0.0) };
        let alpha = -ph * norm;
        for (t, i) in (k + 1..n).enumerate() {
            hv[t] = a[idx(i, k)];
        }
        hv[0] -= alpha;
        let v_sc = hv[..len]
            .iter()
            .fold(0.0f64, |acc, c| acc.max(c.re.abs().max(c.im.abs())));
        if v_sc < 1e-300 {
            continue;
        }
        let vn = hv[..len].iter().map(|c| (*c / v_sc).norm_sqr()).sum::<f64>().sqrt() * v_sc;
        if vn < 1e-300 {
            continue;
        }
        for c in &mut hv[..len] {
            *c /= vn;
        }
        // filas k+1..n, columnas k..n (columnas 0..k ya son cero bajo la subdiagonal):
        // acceso contiguo fila-mayor `w = v† A`, `A ← A − 2 v w`.
        work[k..n].fill(cz());
        for (t, i) in (k + 1..n).enumerate() {
            let hc = hv[t].conj();
            let row = &a[i * n + k..i * n + n];
            for (wj, &aij) in work[k..n].iter_mut().zip(row.iter()) {
                *wj += hc * aij;
            }
        }
        for (t, i) in (k + 1..n).enumerate() {
            let h2 = hv[t] * 2.0;
            let row = &mut a[i * n + k..i * n + n];
            for (aij, &wj) in row.iter_mut().zip(work[k..n].iter()) {
                *aij -= h2 * wj;
            }
        }
        // columnas k+1..n: A ← A − 2(Av)v†, y lo mismo en Z
        for m in [&mut a, &mut z] {
            if m.is_empty() {
                continue;
            }
            for i in 0..n {
                let row = &mut m[i * n + k + 1..i * n + n];
                let mut s = cz();
                for (&mij, &hvt) in row.iter().zip(hv[..len].iter()) {
                    s += mij * hvt;
                }
                let s2 = s * 2.0;
                for (mij, &hvt) in row.iter_mut().zip(hv[..len].iter()) {
                    *mij -= s2 * hvt.conj();
                }
            }
        }
    }
    for i in 0..n {
        for j in 0..i.saturating_sub(1) {
            a[idx(i, j)] = cz();
        }
    }
    // 2) QR con desplazamiento sobre el bloque activo [lo, hi]
    let eps = 1e-15;
    let mut unconverged_hi: Option<usize> = None;
    if n > 1 {
        let mut hi = n - 1;
        let mut iter = 0usize;
        let mut total = 0usize;
        let mut rots: Vec<(C, C)> = Vec::with_capacity(n);
        while hi > 0 && total < 200 * n {
            let mut lo = hi;
            let mut non_finite = false;
            while lo > 0 {
                let d0 = a[idx(lo - 1, lo - 1)];
                let d1 = a[idx(lo, lo)];
                let sub = a[idx(lo, lo - 1)];
                if !(d0.re.is_finite() && d0.im.is_finite() && d1.re.is_finite() && d1.im.is_finite() && sub.re.is_finite() && sub.im.is_finite()) {
                    non_finite = true;
                    break;
                }
                let s = d0.re.hypot(d0.im) + d1.re.hypot(d1.im);
                if sub.re.hypot(sub.im) <= eps * s.max(1e-300) {
                    a[idx(lo, lo - 1)] = cz();
                    break;
                }
                lo -= 1;
            }
            if non_finite {
                break;
            }
            if lo == hi {
                hi -= 1;
                iter = 0;
                continue;
            }
            iter += 1;
            total += 1;
            // desplazamiento de Wilkinson escalado (excepcional complejo cada 10 iteraciones para romper ciclos reales)
            let (p, q, r, s) = (a[idx(hi - 1, hi - 1)], a[idx(hi - 1, hi)], a[idx(hi, hi - 1)], a[idx(hi, hi)]);
            let sc2 = p.re.hypot(p.im).max(q.re.hypot(q.im)).max(r.re.hypot(r.im)).max(s.re.hypot(s.im));
            let mu = if sc2 <= 1e-300 || !sc2.is_finite() {
                s
            } else if iter.is_multiple_of(10) {
                s + Complex::new(0.75, 0.4375) * r.re.hypot(r.im)
            } else {
                let (ps, qs, rs, ss) = (p / sc2, q / sc2, r / sc2, s / sc2);
                let half = (ps - ss) * 0.5;
                let disc = (half * half + qs * rs).sqrt();
                let m1 = (ps + ss) * 0.5 + disc;
                let m2 = (ps + ss) * 0.5 - disc;
                if (m1 - ss).norm() < (m2 - ss).norm() {
                    m1 * sc2
                } else {
                    m2 * sc2
                }
            };
            if !(mu.re.is_finite() && mu.im.is_finite()) {
                break;
            }
            for i in lo..=hi {
                a[idx(i, i)] -= mu;
            }
            rots.clear();
            for k in lo..hi {
                let x = a[idx(k, k)];
                let y = a[idx(k + 1, k)];
                let rr = x.re.hypot(x.im).hypot(y.re.hypot(y.im));
                if rr < 1e-300 || !rr.is_finite() {
                    rots.push((Complex::new(1.0, 0.0), cz()));
                    continue;
                }
                let inv_r = 1.0 / rr;
                let (cx_n, cy_n) = (x * inv_r, y * inv_r);
                rots.push((cx_n, cy_n));
                for j in k..n {
                    let (u, w) = (a[idx(k, j)], a[idx(k + 1, j)]);
                    a[idx(k, j)] = cx_n.conj() * u + cy_n.conj() * w;
                    a[idx(k + 1, j)] = -cy_n * u + cx_n * w;
                }
                a[idx(k + 1, k)] = cz();
            }
            for (t, k) in (lo..hi).enumerate() {
                let (cx_n, cy_n) = rots[t];
                let top = (k + 2).min(hi);
                for i in 0..=top {
                    let (u, w) = (a[idx(i, k)], a[idx(i, k + 1)]);
                    a[idx(i, k)] = cx_n * u + cy_n * w;
                    a[idx(i, k + 1)] = -cy_n.conj() * u + cx_n.conj() * w;
                }
                if want_vectors {
                    for i in 0..n {
                        let (u, w) = (z[idx(i, k)], z[idx(i, k + 1)]);
                        z[idx(i, k)] = cx_n * u + cy_n * w;
                        z[idx(i, k + 1)] = -cy_n.conj() * u + cx_n.conj() * w;
                    }
                }
            }
            for i in lo..=hi {
                a[idx(i, i)] += mu;
            }
        }
        if hi > 0 {
            unconverged_hi = Some(hi);
        }
    }
    // 3) autovectores de T (triangular superior) y vuelta a la base original
    let mut values: Vec<C> = (0..n).map(|i| a[idx(i, i)]).collect();
    if let Some(uhi) = unconverged_hi {
        for v in &mut values[..=uhi] {
            *v = Complex::new(f64::NAN, f64::NAN);
        }
    }
    if !want_vectors {
        if scale_back != 1.0 {
            for v in &mut values {
                *v *= scale_back;
            }
        }
        return Eigen { values, vectors: Vec::new() };
    }
    let scale = a
        .iter()
        .take(n * n)
        .map(|v| v.re.hypot(v.im))
        .filter(|v| v.is_finite())
        .fold(0.0f64, f64::max);
    let floor_den = (1e-13 * scale).max(1e-290);
    let mut vectors = Vec::with_capacity(n);
    let mut y = vec![cz(); n];
    for k in 0..n {
        if !(values[k].re.is_finite() && values[k].im.is_finite()) {
            vectors.push(vec![Complex::new(f64::NAN, f64::NAN); n]);
            continue;
        }
        y[..=k].fill(cz());
        y[k] = Complex::new(1.0, 0.0);
        for i in (0..k).rev() {
            let mut s = cz();
            for j in (i + 1)..=k {
                s += a[idx(i, j)] * y[j];
            }
            let den = a[idx(i, i)] - values[k];
            let den_n = den.re.hypot(den.im);
            let s_n = s.re.hypot(s.im);
            if den_n < floor_den {
                // Subespacio degenerado o bloque de Jordan: evitar amplificar ruido o desbordar a Inf/NaN
                if s_n <= 1e-11 * scale {
                    y[i] = cz();
                } else {
                    let q = -s / Complex::new(floor_den, 0.0);
                    y[i] = if q.re.is_finite() && q.im.is_finite() { q } else { cz() };
                }
            } else {
                let q = cdiv_scaled(-s, den);
                y[i] = if q.re.is_finite() && q.im.is_finite() { q } else { cz() };
            }
        }
        let mut v = vec![cz(); n];
        for (i, vi) in v.iter_mut().enumerate() {
            let mut s = cz();
            for (j, &yj) in y.iter().enumerate().take(k + 1) {
                s += z[idx(i, j)] * yj;
            }
            *vi = s;
        }
        let v_sc = v.iter().fold(0.0f64, |acc, c| acc.max(c.re.abs().max(c.im.abs())));
        let nn = if v_sc > 1e-300 {
            v.iter().map(|c| (*c / v_sc).norm_sqr()).sum::<f64>().sqrt() * v_sc
        } else {
            1.0
        };
        if nn > 1e-300 && nn.is_finite() {
            for c in &mut v {
                *c /= nn;
            }
        }
        vectors.push(v);
    }
    if scale_back != 1.0 {
        for v in &mut values {
            *v *= scale_back;
        }
    }
    Eigen { values, vectors }
}

/// Autovalores (ordenados) de una matriz hermítica n×n (fila mayor): reducción de Householder a una
/// tridiagonal hermítica, fases para hacerla real y QL implícito compartido (`sym_tridiag_ql_core`).
pub fn hermitian_eigvals(mut a: Vec<C>, n: usize) -> Vec<f64> {
    let Some(n2) = n.checked_mul(n) else {
        return Vec::new();
    };
    if n == 0 || a.len() < n2 {
        return Vec::new();
    }
    if !a[..n2].iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return vec![f64::NAN; n];
    }
    let max_abs = a[..n2]
        .iter()
        .fold(0.0f64, |acc, z| acc.max(z.re.abs().max(z.im.abs())));
    if max_abs == 0.0 {
        return vec![0.0; n];
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    if inv_scale != 1.0 {
        for z in &mut a[..n2] {
            *z *= inv_scale;
        }
    }
    let idx = |i: usize, j: usize| i * n + j;
    let mut v = vec![cz(); n];
    let mut p = vec![cz(); n];
    let mut w = vec![cz(); n];
    for k in 0..n.saturating_sub(2) {
        let col_max = (k + 1..n)
            .map(|i| a[idx(i, k)].re.abs().max(a[idx(i, k)].im.abs()))
            .fold(0.0f64, f64::max);
        if col_max == 0.0 || !col_max.is_finite() {
            continue;
        }
        let norm: f64 = (k + 1..n)
            .map(|i| (a[idx(i, k)] / col_max).norm_sqr())
            .sum::<f64>()
            .sqrt()
            * col_max;
        if norm == 0.0 || !norm.is_finite() {
            continue;
        }
        let x0 = a[idx(k + 1, k)];
        let x0n = x0.re.hypot(x0.im);
        let phase = if x0n > 0.0 { x0 / x0n } else { Complex::new(1.0, 0.0) };
        v[k..n].fill(cz());
        v[k + 1] = x0 + phase * norm;
        for i in k + 2..n {
            v[i] = a[idx(i, k)];
        }
        let v_sc = v[k + 1..n]
            .iter()
            .map(|z| z.re.abs().max(z.im.abs()))
            .fold(0.0f64, f64::max);
        if v_sc == 0.0 || !v_sc.is_finite() {
            continue;
        }
        let vn: f64 = v[k + 1..n].iter().map(|z| (*z / v_sc).norm_sqr()).sum::<f64>().sqrt() * v_sc;
        if vn == 0.0 || !vn.is_finite() {
            continue;
        }
        for z in &mut v[k + 1..n] {
            *z /= vn;
        }
        for (i, pi) in p.iter_mut().enumerate().skip(k) {
            let mut s = cz();
            for (j, &vj) in v.iter().enumerate().skip(k + 1) {
                s += a[idx(i, j)] * vj;
            }
            *pi = s;
        }
        let kk: C = (k + 1..n).map(|i| v[i].conj() * p[i]).sum();
        for i in k..n {
            w[i] = p[i] - kk * v[i];
        }
        for i in k..n {
            let vi = v[i];
            let wi = w[i];
            for j in k..n {
                a[idx(i, j)] -= (vi * w[j].conj() + wi * v[j].conj()) * 2.0;
            }
        }
    }
    let d_raw: Vec<f64> = (0..n).map(|i| a[idx(i, i)].re).collect();
    let e_raw: Vec<f64> = (0..n)
        .map(|i| {
            if i + 1 < n {
                a[idx(i + 1, i)].re.hypot(a[idx(i + 1, i)].im)
            } else {
                0.0
            }
        })
        .collect();
    let (mut d, _) = sym_tridiag_ql_core(d_raw, e_raw, false);
    if scale_back != 1.0 {
        for x in &mut d {
            *x *= scale_back;
        }
    }
    d.sort_by(f64::total_cmp);
    d
}

/// Diagonalización hermítica completa delegando en `jacobi_symmetric` (si es real simétrica) o en
/// `eig` + ortonormalización DGKS de clústeres degenerados (si tiene entradas imaginarias).
/// Devuelve `(evals, v)` con autovectores como columnas en orden fila mayor `v[row * n + col]`.
pub fn hermitian_eig(a: Vec<C>, n: usize) -> (Vec<f64>, Vec<C>) {
    let Some(n2) = n.checked_mul(n) else {
        return (Vec::new(), Vec::new());
    };
    if n == 0 || a.len() < n2 {
        return (Vec::new(), Vec::new());
    }
    if a[..n2].iter().all(|z| z.im == 0.0) {
        let real_a: Vec<f64> = a[..n2].iter().map(|z| z.re).collect();
        let (evals, vecs) = jacobi_symmetric(&real_a, n);
        let mut v = vec![C::new(0.0, 0.0); n2];
        for (col, col_vec) in vecs.iter().enumerate() {
            for (row, &val) in col_vec.iter().enumerate() {
                v[row * n + col] = C::new(val, 0.0);
            }
        }
        return (evals, v);
    }
    let res = eig(a, n);
    if res.values.len() < n || res.vectors.len() < n {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| res.values[i].re.total_cmp(&res.values[j].re));
    let evals: Vec<f64> = order.iter().map(|&i| res.values[i].re).collect();
    let mut vecs: Vec<Vec<C>> = order.iter().map(|&i| res.vectors[i].clone()).collect();
    let scale = evals.iter().map(|x| x.abs()).filter(|x| x.is_finite()).fold(1.0f64, f64::max);
    let deg_tol = 1e-9 * scale;
    let mut i = 0usize;
    while i < n {
        let mut j = i + 1;
        while j < n && (evals[j] - evals[i]).abs() <= deg_tol {
            j += 1;
        }
        if j - i > 1 {
            let ortho = orthonormalize_columns(&vecs[i..j], 1e-12);
            for (k, col_vec) in ortho.into_iter().enumerate() {
                vecs[i + k] = col_vec;
            }
        }
        i = j;
    }
    let mut v = vec![C::new(0.0, 0.0); n2];
    for (col, col_vec) in vecs.iter().enumerate().take(n) {
        for (row, &val) in col_vec.iter().enumerate().take(n) {
            v[row * n + col] = val;
        }
    }
    (evals, v)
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

/// Autovalores (ordenados ascendentemente) y autovectores (como columnas) de una matriz real
/// simétrica `n×n` (fila mayor) mediante tridiagonalización de Householder (`tred2`) y QL implícito
/// (`sym_tridiag_ql`, O(n³) reducido con acceso fila-mayor + O(n²)), con pre-escalado exacto por 2^k.
pub fn jacobi_symmetric(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let Some(n2) = n.checked_mul(n) else {
        return (Vec::new(), Vec::new());
    };
    if n == 0 || a_in.len() < n2 {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in[..n2].to_vec();
    let scale = a.iter().fold(0.0f64, |acc, &x| if x.is_finite() { acc.max(x.abs()) } else { f64::NAN });
    if !scale.is_finite() {
        return (vec![f64::NAN; n], vec![vec![0.0; n]; n]);
    }
    if n == 1 {
        return (vec![a[0]], vec![vec![1.0]]);
    }
    if scale == 0.0 {
        let vecs = (0..n)
            .map(|col| {
                let mut v = vec![0.0; n];
                v[col] = 1.0;
                v
            })
            .collect();
        return (vec![0.0; n], vecs);
    }
    let (inv_scale, scale_back) = pow2_scale(scale);
    if inv_scale != 1.0 {
        for x in &mut a {
            *x *= inv_scale;
        }
    }
    // Simetrizar (trabajamos sobre el triángulo inferior)
    for p in 0..n {
        for q in (p + 1)..n {
            let sym = 0.5 * (a[p * n + q] + a[q * n + p]);
            a[p * n + q] = sym;
            a[q * n + p] = sym;
        }
    }

    // 1) Tridiagonalización simétrica de Householder (tred2): A = Q T Qᵀ
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    let mut p_vec = vec![0.0f64; n];
    for i in (1..n).rev() {
        let l = i - 1;
        let mut h = 0.0f64;
        let mut row_scale = 0.0f64;
        if l > 0 {
            for k in 0..=l {
                row_scale += a[i * n + k].abs();
            }
            if row_scale == 0.0 {
                e[l] = a[i * n + l];
            } else {
                let inv_rs = 1.0 / row_scale;
                for k in 0..=l {
                    let v = a[i * n + k] * inv_rs;
                    a[i * n + k] = v;
                    h += v * v;
                }
                let f = a[i * n + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[l] = row_scale * g;
                h -= f * g;
                a[i * n + l] = f - g;
                let mut f_dot = 0.0f64;
                for j in 0..=l {
                    a[j * n + i] = a[i * n + j] / h;
                    let mut g_acc = 0.0f64;
                    for k in 0..=j {
                        g_acc += a[j * n + k] * a[i * n + k];
                    }
                    for k in (j + 1)..=l {
                        g_acc += a[k * n + j] * a[i * n + k];
                    }
                    let pj = g_acc / h;
                    p_vec[j] = pj;
                    f_dot += pj * a[i * n + j];
                }
                let hh = f_dot / (h + h);
                for j in 0..=l {
                    let f_j = a[i * n + j];
                    let g_j = p_vec[j] - hh * f_j;
                    p_vec[j] = g_j;
                    let row_j = j * n;
                    let row_i = i * n;
                    for k in 0..=j {
                        a[row_j + k] -= f_j * p_vec[k] + g_j * a[row_i + k];
                    }
                }
            }
        } else {
            e[l] = a[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[n - 1] = 0.0;

    // 2) Acumular la matriz ortogonal Q en `a` (fila mayor) y extraer diagonal `d` de T
    for i in 0..n {
        if d[i] != 0.0 {
            for j in 0..i {
                let mut g = 0.0f64;
                for k in 0..i {
                    g += a[i * n + k] * a[k * n + j];
                }
                for k in 0..i {
                    a[k * n + j] -= g * a[k * n + i];
                }
            }
        }
        d[i] = a[i * n + i];
        a[i * n + i] = 1.0;
        for j in 0..i {
            a[j * n + i] = 0.0;
            a[i * n + j] = 0.0;
        }
    }

    // 3) Transponer Q a orden por columnas para `sym_tridiag_ql_with_z` (Z ← Q · Z_T en O(n²))
    let mut z_col = vec![0.0f64; n2];
    for row in 0..n {
        for col in 0..n {
            z_col[col * n + row] = a[row * n + col];
        }
    }
    let (vals_raw, z_fin) = sym_tridiag_ql_with_z(d, e, Some(z_col), true);
    if vals_raw.len() != n || z_fin.len() != n2 || !vals_raw.iter().all(|v| v.is_finite()) {
        return (vec![f64::NAN; n], vec![vec![0.0; n]; n]);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| vals_raw[i].total_cmp(&vals_raw[j]));
    let vals: Vec<f64> = order.iter().map(|&i| vals_raw[i] * scale_back).collect();
    let vecs: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| z_fin[col * n..(col + 1) * n].to_vec())
        .collect();
    (vals, vecs)
}

/// Matriz compleja fija 8×8 (compuerta unitaria de dos sitios para QCA Wilson–Dirac / Iso-SC+FCC).
pub type G8 = [[C; 8]; 8];

/// Exponencial `exp(A)` de una matriz compleja 8×8 delegada a `expm_c64`.
pub(crate) fn expm8(a: &G8) -> G8 {
    let mut flat = [cz(); 64];
    for (i, row) in a.iter().enumerate() {
        flat[i * 8..(i + 1) * 8].copy_from_slice(row);
    }
    let out = expm_c64(&flat, 8);
    let mut res = [[cz(); 8]; 8];
    for (i, row) in res.iter_mut().enumerate() {
        row.copy_from_slice(&out[i * 8..(i + 1) * 8]);
    }
    res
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
    // Paterson–Stockmeyer (m = 4, grado 15): 6 multiplicaciones totales para error < 1e-18 con ‖B‖∞ ≤ 0,5
    const INV_FACT: [f64; 16] = [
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
    add_block(&mut res, INV_FACT[12], INV_FACT[13], INV_FACT[14], INV_FACT[15]);
    mul(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, INV_FACT[8], INV_FACT[9], INV_FACT[10], INV_FACT[11]);
    mul(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, INV_FACT[4], INV_FACT[5], INV_FACT[6], INV_FACT[7]);
    mul(&res, &b4, &mut next);
    std::mem::swap(&mut res, &mut next);
    add_block(&mut res, INV_FACT[0], INV_FACT[1], INV_FACT[2], INV_FACT[3]);

    for _ in 0..s {
        mul(&res, &res, &mut next);
        std::mem::swap(&mut res, &mut next);
    }
    res
}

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
    let piv_tol = (scale * 1e-13).max(1e-300);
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

/// Núcleo QL implícito unificado para matrices reales simétricas tridiagonales (diagonal `d`,
/// subdiagonal `e` con `e[n-1] = 0`). Pre-escala por potencia exacta de 2, marca `NaN` ante
/// falta de convergencia o entradas no finitas y acumula autovectores en columnas de `Z` solo si
/// `want_vecs == true`.
fn sym_tridiag_ql_core(d: Vec<f64>, e: Vec<f64>, want_vecs: bool) -> (Vec<f64>, Vec<f64>) {
    sym_tridiag_ql_with_z(d, e, None, want_vecs)
}

fn sym_tridiag_ql_with_z(
    mut d: Vec<f64>,
    mut e: Vec<f64>,
    init_z: Option<Vec<f64>>,
    want_vecs: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n = d.len();
    if n == 0 || e.len() < n {
        return (Vec::new(), Vec::new());
    }
    let z_len = if want_vecs {
        let Some(n2) = n.checked_mul(n) else {
            return (Vec::new(), Vec::new());
        };
        n2
    } else {
        0
    };
    if !d.iter().all(|v| v.is_finite()) || !e[..n].iter().all(|v| v.is_finite()) {
        return (vec![f64::NAN; n], vec![0.0; z_len]);
    }
    e[n - 1] = 0.0;
    let mut z = if want_vecs {
        if let Some(q) = init_z {
            if q.len() == z_len {
                q
            } else {
                let mut id = vec![0.0f64; z_len];
                for i in 0..n {
                    id[i * n + i] = 1.0;
                }
                id
            }
        } else {
            let mut id = vec![0.0f64; z_len];
            for i in 0..n {
                id[i * n + i] = 1.0;
            }
            id
        }
    } else {
        Vec::new()
    };
    let max_abs = d
        .iter()
        .chain(&e[..n])
        .fold(0.0f64, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 {
        return (d, z);
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    if inv_scale != 1.0 {
        for x in &mut d {
            *x *= inv_scale;
        }
        for x in &mut e[..n] {
            *x *= inv_scale;
        }
    }
    let scaled_max = (max_abs * inv_scale).max(1e-300);
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            let mut non_finite = false;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if !dd.is_finite() || !e[m].is_finite() {
                    non_finite = true;
                    break;
                }
                let tol = if dd > 0.0 { 1e-15 * dd } else { 1e-30 * scaled_max };
                if e[m].abs() <= tol || e[m].abs() <= 1e-30 * scaled_max {
                    e[m] = 0.0;
                    break;
                }
                m += 1;
            }
            if non_finite {
                d[l] = f64::NAN;
                break;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 100 {
                d[l] = f64::NAN;
                break;
            }
            if e[l] == 0.0 {
                break;
            }
            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r.abs() } else { -r.abs() });
            let (mut s, mut c, mut pv) = (1.0, 1.0, 0.0);
            let mut i = m;
            let mut early = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= pv;
                    e[m] = 0.0;
                    early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - pv;
                r = (d[i] - g) * s + 2.0 * c * b;
                pv = s * r;
                d[i + 1] = g + pv;
                g = c * r - b;
                if want_vecs {
                    let col_i = i * n;
                    let col_ip1 = (i + 1) * n;
                    let (left, right) = z.split_at_mut(col_ip1);
                    let ci = &mut left[col_i..col_i + n];
                    let cip1 = &mut right[..n];
                    for (a, b) in ci.iter_mut().zip(cip1.iter_mut()) {
                        let (zi, zip1) = (*a, *b);
                        *a = c * zi - s * zip1;
                        *b = s * zi + c * zip1;
                    }
                }
            }
            if early {
                continue;
            }
            d[l] -= pv;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    if scale_back != 1.0 {
        for x in &mut d {
            *x *= scale_back;
        }
    }
    (d, z)
}

/// Diagonalización implícita QL de una matriz real simétrica tridiagonal (diagonal `d`, subdiagonal
/// `e` con `e[n-1] = 0`). Devuelve `(autovalores, Z)` con los autovectores en columnas de `Z`
/// (almacenamiento por columnas, O(n²) en total).
pub(crate) fn sym_tridiag_ql(d: Vec<f64>, e: Vec<f64>) -> (Vec<f64>, Vec<f64>) {
    sym_tridiag_ql_core(d, e, true)
}

/// Diagonaliza una matriz tridiagonal real simétrica (`diag = alphas`, `subdiag = betas`)
/// mediante QL implícito en O(m²). Devuelve `(autovalores ascendentes, autovectores como columnas)`.
pub fn diag_sym_tridiag(alphas: &[f64], betas: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let m = alphas.len();
    if m == 0 {
        return (Vec::new(), Vec::new());
    }
    if m == 1 {
        return (vec![alphas[0]], vec![vec![1.0]]);
    }
    let Some(_) = m.checked_mul(m) else {
        return (Vec::new(), Vec::new());
    };
    let d = alphas.to_vec();
    let mut e = vec![0.0; m];
    for (dst, &b) in e.iter_mut().take(m - 1).zip(betas.iter()) {
        *dst = b;
    }
    let (vals_raw, z) = sym_tridiag_ql(d, e);
    if vals_raw.len() != m || z.len() != m * m {
        return (Vec::new(), Vec::new());
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&i, &j| vals_raw[i].total_cmp(&vals_raw[j]));
    let vals: Vec<f64> = order.iter().map(|&i| vals_raw[i]).collect();
    let vecs: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| z[col * m..(col + 1) * m].to_vec())
        .collect();
    (vals, vecs)
}

/// Reortogonalización Gram–Schmidt modificada real con segunda pasada DGKS (`||w_after|| < 0.7 ||w_before||`).
pub fn reorth_real_dgks(w: &mut [f64], basis: &[Vec<f64>]) -> f64 {
    reorth_dgks_core(w, basis)
}

/// Reortogonalización Gram–Schmidt modificada compleja con segunda pasada DGKS.
pub fn reorth_complex_dgks(w: &mut [C], basis: &[Vec<C>]) -> f64 {
    reorth_dgks_core(w, basis)
}

fn coprime_stride(dim: usize) -> usize {
    if dim <= 1 {
        return 1;
    }
    let gcd = |mut a: usize, mut b: usize| -> usize {
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        a
    };
    for s in [11usize, 13, 17, 7, 5, 3, 1] {
        let r = s % dim;
        if r != 0 && gcd(r, dim) == 1 {
            return r;
        }
    }
    1
}

/// Vector de reinicio determinista ortogonal a `basis` cuando Lanczos alcanza un subespacio invariante.
/// Usa paso coprimo con `dim` para garantizar cobertura de coordenadas aunque `11 | dim`.
pub fn lanczos_restart_vec(dim: usize, step: usize, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    if dim == 0 {
        return None;
    }
    let stride = coprime_stride(dim);
    let n_probes = dim;
    let mut cand = vec![0.0; dim];
    for attempt in 0..(2 + n_probes) {
        if attempt < 2 {
            for (i, x) in cand.iter_mut().enumerate() {
                *x = (((i.wrapping_mul(17 + attempt * 6) + attempt * 31 + step * 13 + 5) % 29) as f64) - 14.0;
            }
        } else {
            cand.fill(0.0);
            let idx = (step.wrapping_mul(7) + (attempt - 2).wrapping_mul(stride)) % dim;
            cand[idx] = 1.0;
        }
        let nrm = reorth_real_dgks(&mut cand, basis);
        if nrm.is_finite() && nrm > 1e-10 {
            let inv = 1.0 / nrm;
            for x in &mut cand {
                *x *= inv;
            }
            return Some(cand);
        }
    }
    None
}

/// Eigensolucionador Lanczos real para el estado fundamental con DGKS 2-pasadas y reinicio ortogonal.
pub fn lanczos_real_ground<F>(dim: usize, init: &[f64], max_iter: usize, mut matvec: F) -> (f64, Vec<f64>)
where
    F: FnMut(&[f64], &mut [f64]),
{
    if dim == 0 {
        return (0.0, Vec::new());
    }
    let kmax = max_iter.min(dim).max(1);
    let mut v0 = if init.len() == dim {
        init.iter().map(|&x| if x.is_finite() { x } else { 0.0 }).collect::<Vec<f64>>()
    } else {
        vec![0.0; dim]
    };
    let n0 = v0.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !n0.is_finite() || n0 < 1e-15 {
        for (i, x) in v0.iter_mut().enumerate() {
            *x = ((i * 7 + 3) % 13) as f64 - 6.0;
        }
    }
    let n0 = v0.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
    for x in &mut v0 {
        *x /= n0;
    }
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(kmax);
    vs.push(v0);
    let mut alphas = Vec::with_capacity(kmax);
    let mut betas = Vec::with_capacity(kmax);
    let mut w = vec![0.0; dim];
    let mut failed = false;

    for j in 0..kmax {
        w.fill(0.0);
        matvec(&vs[j], &mut w);
        let alpha: f64 = vs[j].iter().zip(&w).map(|(a, b)| a * b).sum();
        if !alpha.is_finite() {
            failed = true;
            break;
        }
        alphas.push(alpha);
        for (wi, &vi) in w.iter_mut().zip(&vs[j]) {
            *wi -= alpha * vi;
        }
        if j > 0 {
            let bp = betas[j - 1];
            if bp != 0.0 {
                for (wi, &vi) in w.iter_mut().zip(&vs[j - 1]) {
                    *wi -= bp * vi;
                }
            }
        }
        let beta = reorth_real_dgks(&mut w, &vs);
        if !beta.is_finite() {
            failed = true;
            break;
        }
        if j + 1 == kmax {
            break;
        }
        if beta < 1e-12 {
            if let Some(cand) = lanczos_restart_vec(dim, j, &vs) {
                betas.push(0.0);
                vs.push(cand);
            } else {
                break;
            }
        } else {
            betas.push(beta);
            let inv = 1.0 / beta;
            vs.push(w.iter().map(|x| x * inv).collect());
        }
    }

    if failed || alphas.is_empty() {
        return (f64::NAN, vec![f64::NAN; dim]);
    }
    let (evals, vecs) = diag_sym_tridiag(&alphas, &betas);
    if evals.is_empty() || vecs.is_empty() || !evals[0].is_finite() {
        return (f64::NAN, vec![f64::NAN; dim]);
    }
    let mut out = vec![0.0; dim];
    for (&yk, vk) in vecs[0].iter().zip(&vs) {
        for (oi, &vi) in out.iter_mut().zip(vk) {
            *oi += yk * vi;
        }
    }
    let nrm = out.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !nrm.is_finite() {
        return (f64::NAN, vec![f64::NAN; dim]);
    }
    if nrm > 1e-30 {
        for x in &mut out {
            *x /= nrm;
        }
    } else {
        out.fill(0.0);
        out[0] = 1.0;
    }
    (evals[0], out)
}

/// Construye la tridiagonal de Krylov real (sin reinicio, DGKS 2-pasadas) a partir de `v0` unitario.
pub fn lanczos_real_tridiag<F>(v0: &[f64], max_iter: usize, mut matvec: F) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>)
where
    F: FnMut(&[f64], &mut [f64]),
{
    let dim = v0.len();
    if dim == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let kmax = max_iter.min(dim).max(1);
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(kmax);
    vs.push(v0.to_vec());
    let mut alphas = Vec::with_capacity(kmax);
    let mut betas = Vec::with_capacity(kmax);
    let mut w = vec![0.0; dim];
    for j in 0..kmax {
        w.fill(0.0);
        matvec(&vs[j], &mut w);
        let a: f64 = vs[j].iter().zip(&w).map(|(x, y)| x * y).sum();
        if !a.is_finite() {
            break;
        }
        alphas.push(a);
        for (wi, &vi) in w.iter_mut().zip(&vs[j]) {
            *wi -= a * vi;
        }
        if j > 0 {
            let bp = betas[j - 1];
            for (wi, &vi) in w.iter_mut().zip(&vs[j - 1]) {
                *wi -= bp * vi;
            }
        }
        let b = reorth_real_dgks(&mut w, &vs);
        if !b.is_finite() || b < 1e-12 || j + 1 == kmax {
            break;
        }
        betas.push(b);
        let inv = 1.0 / b;
        vs.push(w.iter().map(|x| x * inv).collect());
    }
    (alphas, betas, vs)
}

/// Construye la tridiagonal de Krylov compleja hermítica (sin reinicio, DGKS 2-pasadas) a partir de `v0` unitario.
pub fn lanczos_complex_tridiag<F>(v0: &[C], max_iter: usize, mut matvec: F) -> (Vec<f64>, Vec<f64>, Vec<Vec<C>>)
where
    F: FnMut(&[C], &mut [C]),
{
    let dim = v0.len();
    if dim == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let kmax = max_iter.min(dim).max(1);
    let mut vs: Vec<Vec<C>> = Vec::with_capacity(kmax);
    vs.push(v0.to_vec());
    let mut alphas = Vec::with_capacity(kmax);
    let mut betas = Vec::with_capacity(kmax);
    let mut w = vec![cz(); dim];
    for j in 0..kmax {
        w.fill(cz());
        matvec(&vs[j], &mut w);
        let a: f64 = vs[j].iter().zip(&w).map(|(x, y)| x.re * y.re + x.im * y.im).sum();
        if !a.is_finite() {
            break;
        }
        alphas.push(a);
        for (wi, &vi) in w.iter_mut().zip(&vs[j]) {
            *wi -= vi * a;
        }
        if j > 0 {
            let bp = betas[j - 1];
            for (wi, &vi) in w.iter_mut().zip(&vs[j - 1]) {
                *wi -= vi * bp;
            }
        }
        let b = reorth_complex_dgks(&mut w, &vs);
        if !b.is_finite() || b < 1e-12 || j + 1 == kmax {
            break;
        }
        betas.push(b);
        let inv = 1.0 / b;
        vs.push(w.iter().map(|&z| z * inv).collect());
    }
    (alphas, betas, vs)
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
        // SVD real con entrada NaN no debe corromper isometría U^T U = I
        let a = vec![1.0, f64::NAN, 0.0, 2.0, 0.0, 0.0];
        let (u, s, _vt) = svd_real_tall(&a, 3, 2);
        assert!(s.iter().all(|v| v.is_finite()));
        for i in 0..2 {
            for j in 0..2 {
                let dot: f64 = (0..3).map(|r| u[r * 2 + i] * u[r * 2 + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < 1e-12);
            }
        }
        assert!(solve_linear_dense(vec![f64::NAN, 0.0, 0.0, 1.0], vec![1.0, 1.0], 0.0).is_none());
        assert!(expm_c64(&[], 4).is_empty());
    }
}
