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
        // filas k+1..n: A ← A − 2v(v†A)
        for j in 0..n {
            let mut s = cz();
            for (t, i) in (k + 1..n).enumerate() {
                s += hv[t].conj() * a[idx(i, j)];
            }
            let s2 = s * 2.0;
            for (t, i) in (k + 1..n).enumerate() {
                a[idx(i, j)] -= hv[t] * s2;
            }
        }
        // columnas k+1..n: A ← A − 2(Av)v†, y lo mismo en Z
        for m in [&mut a, &mut z] {
            if m.is_empty() {
                continue;
            }
            for i in 0..n {
                let mut s = cz();
                for (t, j) in (k + 1..n).enumerate() {
                    s += m[idx(i, j)] * hv[t];
                }
                let s2 = s * 2.0;
                for (t, j) in (k + 1..n).enumerate() {
                    m[idx(i, j)] -= s2 * hv[t].conj();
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

/// Autovalores (ordenados ascendentemente) y autovectores (como columnas) de una matriz real
/// simétrica `n×n` (fila mayor) por rotaciones de Jacobi con pre-escalado por potencia exacta de 2.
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
    let (inv_scale, scale_back) = pow2_scale(scale);
    if inv_scale != 1.0 {
        for x in &mut a {
            *x *= inv_scale;
        }
    }
    let scaled_max = scale * inv_scale;
    for p in 0..n {
        for q in (p + 1)..n {
            let sym = 0.5 * (a[p * n + q] + a[q * n + p]);
            a[p * n + q] = sym;
            a[q * n + p] = sym;
        }
    }
    let mut v = vec![0.0f64; n2];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    if scaled_max > 0.0 {
        let stop_tol = scaled_max * 1e-14;
        let elem_tol = scaled_max * 1e-15;
        let mut non_finite = false;
        for _ in 0..80 {
            let mut max_off = 0.0f64;
            'scan: for p in 0..n {
                for q in p + 1..n {
                    let x = a[p * n + q].abs();
                    if !x.is_finite() {
                        non_finite = true;
                        break 'scan;
                    }
                    if x > max_off {
                        max_off = x;
                    }
                }
            }
            if non_finite {
                return (vec![f64::NAN; n], vec![vec![0.0; n]; n]);
            }
            if max_off <= stop_tol {
                break;
            }
            for p in 0..n {
                for q in p + 1..n {
                    let apq = a[p * n + q];
                    if !apq.is_finite() {
                        return (vec![f64::NAN; n], vec![vec![0.0; n]; n]);
                    }
                    if apq.abs() <= elem_tol {
                        continue;
                    }
                    let app = a[p * n + p];
                    let aqq = a[q * n + q];
                    let tau = (aqq - app) / (2.0 * apq);
                    let t = if tau >= 0.0 {
                        1.0 / (tau + tau.hypot(1.0))
                    } else {
                        -1.0 / (-tau + tau.hypot(1.0))
                    };
                    let c = 1.0 / t.hypot(1.0);
                    let s = t * c;
                    a[p * n + p] = app - t * apq;
                    a[q * n + q] = aqq + t * apq;
                    a[p * n + q] = 0.0;
                    a[q * n + p] = 0.0;
                    for r in 0..n {
                        if r != p && r != q {
                            let arp = a[r * n + p];
                            let arq = a[r * n + q];
                            let nrp = c * arp - s * arq;
                            let nrq = s * arp + c * arq;
                            a[r * n + p] = nrp;
                            a[p * n + r] = nrp;
                            a[r * n + q] = nrq;
                            a[q * n + r] = nrq;
                        }
                    }
                    for r in 0..n {
                        let vrp = v[r * n + p];
                        let vrq = v[r * n + q];
                        v[r * n + p] = c * vrp - s * vrq;
                        v[r * n + q] = s * vrp + c * vrq;
                    }
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[i * n + i].total_cmp(&a[j * n + j]));
    let vals: Vec<f64> = order.iter().map(|&i| a[i * n + i] * scale_back).collect();
    let vecs: Vec<Vec<f64>> = order
        .iter()
        .map(|&col| (0..n).map(|row| v[row * n + col]).collect())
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
/// elevación al cuadrado con serie de Taylor de orden 14. Valida dimensiones antes de asignar.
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
    let s_raw = if nrm > 0.5 { (nrm / 0.5).log2().ceil() } else { 0.0 };
    if !s_raw.is_finite() || s_raw > 64.0 {
        return vec![Complex::new(f64::NAN, f64::NAN); n2];
    }
    let mut id = vec![cz(); n2];
    for i in 0..n {
        id[i * n + i] = Complex::new(1.0, 0.0);
    }
    let s = s_raw.max(0.0) as u32;
    let scale = 0.5f64.powi(s as i32);
    let mut b = vec![cz(); n2];
    for (dst, &src) in b.iter_mut().zip(&a[..n2]) {
        *dst = src * scale;
    }
    let mul = |x: &[C], y: &[C], out: &mut [C]| {
        out.fill(cz());
        for i in 0..n {
            for k in 0..n {
                let xik = x[i * n + k];
                if xik.re == 0.0 && xik.im == 0.0 {
                    continue;
                }
                for j in 0..n {
                    out[i * n + j] += xik * y[k * n + j];
                }
            }
        }
    };
    let mut res = id.clone();
    let mut term = id;
    let mut next = vec![cz(); n2];
    for deg in 1..=14 {
        mul(&term, &b, &mut next);
        let inv = 1.0 / deg as f64;
        for k in 0..n2 {
            term[k] = next[k] * inv;
            res[k] += term[k];
        }
    }
    for _ in 0..s {
        mul(&res, &res, &mut next);
        res.copy_from_slice(&next);
    }
    res
}

trait DgksScalar: Copy {
    fn zero() -> Self;
    fn one() -> Self;
    fn conj(self) -> Self;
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

trait DgksBasis<T: DgksScalar> {
    fn project_out(&self, w: &mut [T]);
}

impl<T: DgksScalar> DgksBasis<T> for [Vec<T>] {
    #[inline]
    fn project_out(&self, w: &mut [T]) {
        for vk in self {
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

/// Núcleo unificado de reortogonalización Gram–Schmidt modificada con segunda pasada DGKS (`0.7`).
#[inline]
fn reorth_dgks_core<T: DgksScalar, B: DgksBasis<T> + ?Sized>(w: &mut [T], basis: &B) -> f64 {
    let mut nrm = w.iter().map(|&x| x.norm_sqr()).sum::<f64>().sqrt();
    if !nrm.is_finite() {
        return nrm;
    }
    for pass in 0..2 {
        basis.project_out(w);
        let new_nrm = w.iter().map(|&x| x.norm_sqr()).sum::<f64>().sqrt();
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

    for _ in 0..60 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let cp = p * m;
                let cq = q * m;
                let (mut app, mut aqq, mut apq) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let xp = cols[cp + i];
                    let xq = cols[cq + i];
                    app += xp * xp;
                    aqq += xq * xq;
                    apq += xp * xq;
                }
                if apq.abs() <= 1e-14 * (app.sqrt() * aqq.sqrt()).max(1e-300) {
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
                for i in 0..m {
                    let xp = cols[cp + i];
                    let xq = cols[cq + i];
                    cols[cp + i] = c * xp - s * xq;
                    cols[cq + i] = s * xp + c * xq;
                }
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

    let norms: Vec<f64> = (0..n)
        .map(|j| {
            let nrm = cols[j * m..(j + 1) * m].iter().map(|v| v * v).sum::<f64>().sqrt();
            if nrm.is_finite() { nrm } else { 0.0 }
        })
        .collect();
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

    for _ in 0..60 {
        let mut converged = true;
        for p in 0..n {
            for q in p + 1..n {
                let cp = p * m;
                let cq = q * m;
                let (mut app, mut aqq) = (0.0, 0.0);
                let mut apq = cz();
                for i in 0..m {
                    let xp = cols[cp + i];
                    let xq = cols[cq + i];
                    app += xp.norm_sqr();
                    aqq += xq.norm_sqr();
                    apq += xp.conj() * xq;
                }
                let mag = apq.re.hypot(apq.im);
                if mag <= 1e-14 * (app.sqrt() * aqq.sqrt()).max(1e-300) {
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
                for i in 0..m {
                    let xp = cols[cp + i];
                    let xq = cols[cq + i];
                    cols[cp + i] = xp * c - xq * s_ph_conj;
                    cols[cq + i] = xp * s_ph + xq * c;
                }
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

    let norms: Vec<f64> = (0..n)
        .map(|j| {
            let nrm = cols[j * m..(j + 1) * m].iter().map(|v| v.norm_sqr()).sum::<f64>().sqrt();
            if nrm.is_finite() { nrm } else { 0.0 }
        })
        .collect();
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
/// Devuelve los vectores linealmente independientes ortonormales.
pub fn orthonormalize_columns(vecs: &[Vec<C>], tol: f64) -> Vec<Vec<C>> {
    let mut out: Vec<Vec<C>> = Vec::with_capacity(vecs.len());
    for v in vecs {
        let mut cur = v.clone();
        let n0 = cur.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if !n0.is_finite() || n0 <= tol {
            continue;
        }
        let nrm = reorth_dgks_core(&mut cur, out.as_slice());
        if nrm.is_finite() && nrm > tol {
            let inv = 1.0 / nrm;
            for z in &mut cur {
                *z *= inv;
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
    if n == 0 || g.len() < n2 {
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
        x[r] = s / diag;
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
fn sym_tridiag_ql_core(mut d: Vec<f64>, mut e: Vec<f64>, want_vecs: bool) -> (Vec<f64>, Vec<f64>) {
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
    let mut z = vec![0.0f64; z_len];
    if want_vecs {
        for i in 0..n {
            z[i * n + i] = 1.0;
        }
    }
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

    for j in 0..kmax {
        w.fill(0.0);
        matvec(&vs[j], &mut w);
        let alpha: f64 = vs[j].iter().zip(&w).map(|(a, b)| a * b).sum();
        if !alpha.is_finite() {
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
        if j + 1 == kmax {
            break;
        }
        if !beta.is_finite() || beta < 1e-12 {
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

    let (evals, vecs) = diag_sym_tridiag(&alphas, &betas);
    if evals.is_empty() || vecs.is_empty() {
        let mut e0_vec = vec![0.0; dim];
        e0_vec[0] = 1.0;
        return (alphas.first().copied().unwrap_or(0.0), e0_vec);
    }
    let mut out = vec![0.0; dim];
    for (&yk, vk) in vecs[0].iter().zip(&vs) {
        for (oi, &vi) in out.iter_mut().zip(vk) {
            *oi += yk * vi;
        }
    }
    let nrm = out.iter().map(|x| x * x).sum::<f64>().sqrt();
    if nrm.is_finite() && nrm > 1e-30 {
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
