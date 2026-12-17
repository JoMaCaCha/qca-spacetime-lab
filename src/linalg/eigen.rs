//! Autovalores y autovectores: Schur QR complejo, tridiagonalización hermítica/real de Householder y QL implícito.

use super::{cdiv_scaled, cz, pow2_scale, Complex, Eigen, C};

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
            vectors: if want_vectors {
                vec![vec![Complex::new(f64::NAN, f64::NAN); n]; n]
            } else {
                Vec::new()
            },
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
    let norm_a = a[..n2]
        .iter()
        .fold(0.0f64, |acc, v| acc.max(v.re.hypot(v.im)));
    let tiny = (eps * eps * norm_a).max(1e-290);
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
                if sub.re.hypot(sub.im) <= (eps * s).max(tiny) {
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
            let mu = if sc2 == 0.0 || !sc2.is_finite() {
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
                let sc = x.re.hypot(x.im).max(y.re.hypot(y.im));
                if sc == 0.0 || !sc.is_finite() {
                    rots.push((Complex::new(1.0, 0.0), cz()));
                    continue;
                }
                let (xs, ys) = (x / sc, y / sc);
                let rr = xs.re.hypot(xs.im).hypot(ys.re.hypot(ys.im));
                if rr == 0.0 || !rr.is_finite() {
                    rots.push((Complex::new(1.0, 0.0), cz()));
                    continue;
                }
                let inv_r = 1.0 / rr;
                let (cx_n, cy_n) = (xs * inv_r, ys * inv_r);
                rots.push((cx_n, cy_n));
                let col_end = if want_vectors { n } else { hi + 1 };
                for j in k..col_end {
                    let (u, w) = (a[idx(k, j)], a[idx(k + 1, j)]);
                    a[idx(k, j)] = cx_n.conj() * u + cy_n.conj() * w;
                    a[idx(k + 1, j)] = -cy_n * u + cx_n * w;
                }
                a[idx(k + 1, k)] = cz();
            }
            let row_start = if want_vectors { 0 } else { lo };
            // Rotaciones Givens derechas por streaming contiguo de filas (evita saltos de columna de 16·n B).
            for i in row_start..=hi {
                let k_start = if i >= 2 { lo.max(i - 2) } else { lo };
                let a_row = &mut a[i * n..(i + 1) * n];
                for k in k_start..hi {
                    let (cx_n, cy_n) = rots[k - lo];
                    let (u, w) = (a_row[k], a_row[k + 1]);
                    a_row[k] = cx_n * u + cy_n * w;
                    a_row[k + 1] = -cy_n.conj() * u + cx_n.conj() * w;
                }
            }
            if want_vectors {
                for i in 0..n {
                    let z_row = &mut z[i * n..(i + 1) * n];
                    for (t, k) in (lo..hi).enumerate() {
                        let (cx_n, cy_n) = rots[t];
                        let (u, w) = (z_row[k], z_row[k + 1]);
                        z_row[k] = cx_n * u + cy_n * w;
                        z_row[k + 1] = -cy_n.conj() * u + cx_n.conj() * w;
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
    let smin = (f64::EPSILON * scale).max(1e-290);
    let normal_tol = 16.0 * (n as f64).max(1.0) * smin;
    // Vía rápida normal/unitaria: si la forma de Schur T es diagonal a precisión de máquina
    // (‖T_strict_upper‖_max ≤ 16·n·ε·scale), las columnas unitarias de Z son ya autovectores
    // exactamente ortonormales (V†V = I) incluso con degeneración arbitraria (P1-1).
    if unconverged_hi.is_none()
        && values.iter().all(|v| v.re.is_finite() && v.im.is_finite())
    {
        let mut max_strict_upper = 0.0f64;
        for i in 0..n {
            for j in (i + 1)..n {
                let mag = a[idx(i, j)].re.hypot(a[idx(i, j)].im);
                if !mag.is_finite() || mag > max_strict_upper {
                    max_strict_upper = mag;
                }
            }
        }
        if max_strict_upper.is_finite() && max_strict_upper <= normal_tol {
            let mut vectors = Vec::with_capacity(n);
            for k in 0..n {
                let mut v: Vec<C> = (0..n).map(|i| z[idx(i, k)]).collect();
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
            return Eigen { values, vectors };
        }
    }
    let mut vectors = Vec::with_capacity(n);
    let mut y = vec![cz(); n];
    for k in 0..n {
        if !(values[k].re.is_finite() && values[k].im.is_finite()) {
            vectors.push(vec![Complex::new(f64::NAN, f64::NAN); n]);
            continue;
        }
        y[..=k].fill(cz());
        y[k] = Complex::new(1.0, 0.0);
        let mut y_max = 1.0f64;
        let mut vec_invalid = false;
        for i in (0..k).rev() {
            let mut s = cz();
            for j in (i + 1)..=k {
                s += a[idx(i, j)] * y[j];
            }
            if !(s.re.is_finite() && s.im.is_finite()) {
                // Reescalado defensivo ante desbordamiento intermedio en sumas largas
                let shrink = if y_max > 0.0 && y_max.is_finite() { 1.0 / y_max } else { 1e-100 };
                for yj in &mut y[(i + 1)..=k] {
                    *yj *= shrink;
                }
                y_max = 1.0;
                s = cz();
                for j in (i + 1)..=k {
                    s += a[idx(i, j)] * y[j];
                }
            }
            if !(s.re.is_finite() && s.im.is_finite()) {
                vec_invalid = true;
                break;
            }
            let s_n = s.re.hypot(s.im);
            // Si el bloque superior [0..=uhi] no convergió (no es triangular), cualquier acoplamiento
            // distinto de cero hacia esas filas invalida la sustitución regresiva de la columna k.
            if unconverged_hi.is_some_and(|uhi| i <= uhi) {
                if s_n > 1e-12 * scale * y_max {
                    vec_invalid = true;
                    break;
                }
                y[i] = cz();
                continue;
            }
            let den = a[idx(i, i)] - values[k];
            let den_n = den.re.hypot(den.im);
            let eff_den = if den_n < smin {
                if s_n <= normal_tol * y_max {
                    y[i] = cz();
                    continue;
                }
                if den_n > 0.0 && den_n.is_finite() {
                    (den / den_n) * smin
                } else {
                    Complex::new(smin, 0.0)
                }
            } else {
                den
            };
            let eff_den_n = eff_den.re.hypot(eff_den.im);
            // Reescalado dinámico tipo LAPACK `ztrevc`: impide desbordar a +Inf en bloques defectivos grandes (J_m, m >= 25)
            if s_n > 1e100 * eff_den_n {
                let rec = (eff_den_n / s_n).min(1e-100);
                if rec == 0.0 || !rec.is_finite() {
                    let shrink = 1e-100;
                    for yj in &mut y[(i + 1)..=k] {
                        *yj *= shrink;
                    }
                    s *= shrink;
                    y_max *= shrink;
                } else {
                    for yj in &mut y[(i + 1)..=k] {
                        *yj *= rec;
                    }
                    s *= rec;
                    y_max *= rec;
                }
            }
            let q = cdiv_scaled(-s, eff_den);
            if !(q.re.is_finite() && q.im.is_finite()) {
                vec_invalid = true;
                break;
            }
            y[i] = q;
            let q_abs = q.re.abs().max(q.im.abs());
            if q_abs > y_max {
                y_max = q_abs;
            }
            if y_max > 1e100 {
                let inv_ym = 1.0 / y_max;
                for yj in &mut y[i..=k] {
                    *yj *= inv_ym;
                }
                y_max = 1.0;
            }
        }
        if vec_invalid {
            vectors.push(vec![Complex::new(f64::NAN, f64::NAN); n]);
            continue;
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

/// Núcleo unificado de diagonalización hermítica por reducción tridiagonal de Householder +
/// gauge diagonal unitario + QL implícito (`sym_tridiag_ql_core`). Garantiza `V† V = I` para
/// cualquier multiplicidad degenerada y cualquier escala de matriz sin pasar por `eig()` no hermítico.
fn hermitian_tridiag_core(mut a: Vec<C>, n: usize, want_vectors: bool) -> (Vec<f64>, Vec<C>) {
    let Some(n2) = n.checked_mul(n) else {
        return (Vec::new(), Vec::new());
    };
    if n == 0 || a.len() < n2 {
        return (Vec::new(), Vec::new());
    }
    if !a[..n2].iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return (
            vec![f64::NAN; n],
            if want_vectors { vec![Complex::new(f64::NAN, f64::NAN); n2] } else { Vec::new() },
        );
    }
    let idx = |i: usize, j: usize| i * n + j;
    let max_abs = a[..n2]
        .iter()
        .fold(0.0f64, |acc, z| acc.max(z.re.abs().max(z.im.abs())));
    if max_abs == 0.0 {
        let mut eye = Vec::new();
        if want_vectors {
            eye = vec![cz(); n2];
            for i in 0..n {
                eye[idx(i, i)] = Complex::new(1.0, 0.0);
            }
        }
        return (vec![0.0; n], eye);
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    if inv_scale != 1.0 {
        for z in &mut a[..n2] {
            *z *= inv_scale;
        }
    }
    // Hermitizar explícitamente A ← ½(A + A†) (igual que `jacobi_symmetric` simetriza en real)
    for i in 0..n {
        a[idx(i, i)] = Complex::new(a[idx(i, i)].re, 0.0);
        for j in (i + 1)..n {
            let h = (a[idx(i, j)] + a[idx(j, i)].conj()) * 0.5;
            a[idx(i, j)] = h;
            a[idx(j, i)] = h.conj();
        }
    }
    let mut q = if want_vectors {
        let mut mat = vec![cz(); n2];
        for i in 0..n {
            mat[idx(i, i)] = Complex::new(1.0, 0.0);
        }
        mat
    } else {
        Vec::new()
    };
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
        let kk: f64 = (k + 1..n).map(|i| (v[i].conj() * p[i]).re).sum();
        for i in k..n {
            w[i] = p[i] - v[i] * kk;
        }
        // A es hermítica: actualizar solo el triángulo superior (j >= i) y reflejar el conjugado (2× menos ops).
        for i in k..n {
            let vi = v[i];
            let wi = w[i];
            let diag = (vi * wi.conj() + wi * vi.conj()).re * 2.0;
            a[idx(i, i)] = Complex::new(a[idx(i, i)].re - diag, 0.0);
            for j in (i + 1)..n {
                let delta = (vi * w[j].conj() + wi * v[j].conj()) * 2.0;
                let nv = a[idx(i, j)] - delta;
                a[idx(i, j)] = nv;
                a[idx(j, i)] = nv.conj();
            }
        }
        if want_vectors {
            // Acumular Q ← Q · (I − 2 v v†)
            for i in 0..n {
                let row = &mut q[i * n + k + 1..i * n + n];
                let mut s = cz();
                for (&qij, &vj) in row.iter().zip(&v[k + 1..n]) {
                    s += qij * vj;
                }
                let s2 = s * 2.0;
                for (qij, &vj) in row.iter_mut().zip(&v[k + 1..n]) {
                    *qij -= s2 * vj.conj();
                }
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
    if want_vectors {
        // Transformación diagonal unitaria D = diag(φ_0..φ_{n-1}) tal que (D† T_herm D)_{i+1,i} = |t_i| ≥ 0:
        // φ_{i+1} = (t_i / |t_i|) · φ_i, absorbida en Q ← Q · D por filas contiguas.
        let mut phis = vec![Complex::new(1.0, 0.0); n];
        let mut phi = Complex::new(1.0, 0.0);
        let mut any_non_unit = false;
        for j in 1..n {
            let t = a[idx(j, j - 1)];
            let tn = e_raw[j - 1];
            if tn > 0.0 {
                phi = (t / tn) * phi;
                let pn = phi.re.hypot(phi.im);
                if pn > 0.0 {
                    phi /= pn;
                }
            }
            phis[j] = phi;
            if phi != Complex::new(1.0, 0.0) {
                any_non_unit = true;
            }
        }
        if any_non_unit {
            for row in 0..n {
                for (qij, &ph) in q[row * n..(row + 1) * n].iter_mut().zip(&phis) {
                    *qij *= ph;
                }
            }
        }
    }
    let (mut d, z_real) = sym_tridiag_ql_core(d_raw, e_raw, want_vectors);
    if scale_back != 1.0 {
        for x in &mut d {
            *x *= scale_back;
        }
    }
    if !want_vectors {
        d.sort_by(f64::total_cmp);
        return (d, Vec::new());
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[i].total_cmp(&d[j]));
    let evals: Vec<f64> = order.iter().map(|&i| d[i]).collect();
    // V = Q · U (z_real está almacenada por columnas: columna `old_col` en `z_real[old_col*n .. (old_col+1)*n]`)
    let mut vecs = vec![cz(); n2];
    for (new_col, &old_col) in order.iter().enumerate() {
        if !d[old_col].is_finite() {
            for row in 0..n {
                vecs[idx(row, new_col)] = Complex::new(f64::NAN, f64::NAN);
            }
            continue;
        }
        let u_col = &z_real[old_col * n..(old_col + 1) * n];
        for row in 0..n {
            let q_row = &q[row * n..(row + 1) * n];
            let mut s = cz();
            for (&qrp, &up) in q_row.iter().zip(u_col.iter()) {
                s += qrp * up;
            }
            vecs[idx(row, new_col)] = s;
        }
    }
    (evals, vecs)
}

/// Autovalores (ordenados) de una matriz hermítica n×n (fila mayor): reducción de Householder a una
/// tridiagonal hermítica, fases para hacerla real y QL implícito compartido (`sym_tridiag_ql_core`).
pub fn hermitian_eigvals(a: Vec<C>, n: usize) -> Vec<f64> {
    hermitian_tridiag_core(a, n, false).0
}

/// Diagonalización hermítica completa delegando en `jacobi_symmetric` (si es real simétrica) o en
/// reducción tridiagonal hermítica de Householder + QL implícito (garantizando `V† V = I` exacta).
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
        let (evals, z_col) = symmetric_eig_flat(&real_a, n);
        let mut v = vec![C::new(0.0, 0.0); n2];
        for col in 0..n {
            let nan_col = !evals.get(col).copied().unwrap_or(f64::NAN).is_finite();
            let base = col * n;
            for row in 0..n {
                let val = z_col.get(base + row).copied().unwrap_or(f64::NAN);
                v[row * n + col] = if nan_col || !val.is_finite() {
                    C::new(f64::NAN, f64::NAN)
                } else {
                    C::new(val, 0.0)
                };
            }
        }
        return (evals, v);
    }
    hermitian_tridiag_core(a, n, true)
}

/// Núcleo real simétrico sobre búfer plano (`(evals, z_col)` con columna `col` en `z_col[col*n..(col+1)*n]`)
/// sin reservas `Vec<Vec<f64>>` y con producto simétrico fila-mayor contiguo en `tred2`.
fn symmetric_eig_flat(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let Some(n2) = n.checked_mul(n) else {
        return (Vec::new(), Vec::new());
    };
    if n == 0 || a_in.len() < n2 {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in[..n2].to_vec();
    let scale = a.iter().fold(0.0f64, |acc, &x| if x.is_finite() { acc.max(x.abs()) } else { f64::NAN });
    if !scale.is_finite() {
        return (vec![f64::NAN; n], vec![f64::NAN; n2]);
    }
    if n == 1 {
        return (vec![a[0]], vec![1.0]);
    }
    if scale == 0.0 {
        let mut z = vec![0.0; n2];
        for col in 0..n {
            z[col * n + col] = 1.0;
        }
        return (vec![0.0; n], z);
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
            let row_i = i * n;
            for k in 0..=l {
                row_scale += a[row_i + k].abs();
            }
            if row_scale == 0.0 {
                e[l] = a[row_i + l];
            } else {
                for k in 0..=l {
                    let v = a[row_i + k] / row_scale;
                    a[row_i + k] = v;
                    h += v * v;
                }
                let f = a[row_i + l];
                let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
                e[l] = row_scale * g;
                h -= f * g;
                a[row_i + l] = f - g;
                // Producto simétrico `p = A_lower · v / h` con acceso estrictamente fila-mayor contiguo
                p_vec[..=l].fill(0.0);
                for r in 0..=l {
                    let vr = a[row_i + r];
                    let row_r = r * n;
                    let mut dot = 0.0f64;
                    for c in 0..r {
                        let arc = a[row_r + c];
                        dot += arc * a[row_i + c];
                        p_vec[c] += arc * vr;
                    }
                    p_vec[r] += dot + a[row_r + r] * vr;
                }
                let mut f_dot = 0.0f64;
                for j in 0..=l {
                    let vj = a[row_i + j];
                    a[j * n + i] = vj / h;
                    let pj = p_vec[j] / h;
                    p_vec[j] = pj;
                    f_dot += pj * vj;
                }
                let hh = f_dot / (h + h);
                for j in 0..=l {
                    let f_j = a[row_i + j];
                    let g_j = p_vec[j] - hh * f_j;
                    p_vec[j] = g_j;
                    let row_j = j * n;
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

    // 2) Acumular la matriz ortogonal Q en `a` (fila mayor contigua: bucles internos sobre j)
    for i in 0..n {
        if d[i] != 0.0 {
            p_vec[..i].fill(0.0);
            let row_i = i * n;
            for k in 0..i {
                let aik = a[row_i + k];
                if aik != 0.0 {
                    let row_k = k * n;
                    for (pj, &akj) in p_vec[..i].iter_mut().zip(&a[row_k..row_k + i]) {
                        *pj += aik * akj;
                    }
                }
            }
            for k in 0..i {
                let aki = a[k * n + i];
                if aki != 0.0 {
                    let row_k = k * n;
                    for (akj, &pj) in a[row_k..row_k + i].iter_mut().zip(&p_vec[..i]) {
                        *akj -= aki * pj;
                    }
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
        return (vec![f64::NAN; n], vec![f64::NAN; n2]);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| vals_raw[i].total_cmp(&vals_raw[j]));
    let vals: Vec<f64> = order.iter().map(|&i| vals_raw[i] * scale_back).collect();
    let mut sorted_z = vec![0.0f64; n2];
    for (new_col, &old_col) in order.iter().enumerate() {
        sorted_z[new_col * n..(new_col + 1) * n]
            .copy_from_slice(&z_fin[old_col * n..(old_col + 1) * n]);
    }
    (vals, sorted_z)
}

/// Autovalores (ordenados ascendentemente) y autovectores (como columnas) de una matriz real
/// simétrica `n×n` (fila mayor) mediante tridiagonalización de Householder (`tred2`) y QL implícito
/// (`sym_tridiag_ql`, O(n³) reducido con acceso fila-mayor + O(n²)), con pre-escalado exacto por 2^k.
pub fn jacobi_symmetric(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let (vals, z_col) = symmetric_eig_flat(a_in, n);
    if vals.len() != n || z_col.len() != n.saturating_mul(n) {
        return (vals, Vec::new());
    }
    let vecs: Vec<Vec<f64>> = (0..n)
        .map(|col| z_col[col * n..(col + 1) * n].to_vec())
        .collect();
    (vals, vecs)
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
        return (vec![f64::NAN; n], vec![f64::NAN; z_len]);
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
    let mut l = 0usize;
    while l < n {
        let mut iter = 0usize;
        let mut jump_to: Option<usize> = None;
        loop {
            let mut m = l;
            let mut non_finite = false;
            while m + 1 < n {
                let dd = d[m].abs() + d[m + 1].abs();
                if !dd.is_finite() || !e[m].is_finite() {
                    non_finite = true;
                    break;
                }
                if e[m] == 0.0 || (dd > 0.0 && e[m].abs() <= 1e-15 * dd) {
                    e[m] = 0.0;
                    break;
                }
                m += 1;
            }
            if non_finite {
                let mut end = m;
                while end + 1 < n && e[end] != 0.0 {
                    end += 1;
                }
                for k in l..=end {
                    d[k] = f64::NAN;
                    if k < end {
                        e[k] = 0.0;
                    }
                    if want_vecs {
                        z[k * n..(k + 1) * n].fill(f64::NAN);
                    }
                }
                jump_to = Some(end + 1);
                break;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 100 {
                // No convergencia en el bloque irreducible `l..=m`: invalidar el bloque entero
                // para impedir que `l+1..=m` se resuelva luego como si estuviera desacoplado de `l`.
                for k in l..=m {
                    d[k] = f64::NAN;
                    if k < m {
                        e[k] = 0.0;
                    }
                    if want_vecs {
                        z[k * n..(k + 1) * n].fill(f64::NAN);
                    }
                }
                jump_to = Some(m + 1);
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
        l = jump_to.unwrap_or(l + 1);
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
        return if alphas[0].is_finite() {
            (vec![alphas[0]], vec![vec![1.0]])
        } else {
            (vec![f64::NAN], vec![vec![f64::NAN]])
        };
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
