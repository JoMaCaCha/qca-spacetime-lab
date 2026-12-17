//! SVD delgada real y compleja (`svd_real_tall`, `svd_complex_tall` y variantes `*_into` con
//! `SvdWorkspace` reutilizable): bidiagonalización de Householder + QR implícito de Golub–Kahan
//! para bloques `n >= 24`, Jacobi unilateral para bloques pequeños o respaldo, completado
//! isométrico y ortonormalización DGKS.

use super::{cz, pow2_scale, Complex, C};

/// Búferes de trabajo reutilizables para `svd_real_tall_into` y `svd_complex_tall_into` (P2-10),
/// eliminando las asignaciones temporales por enlace/sector en barridos DMRG y TDVP.
pub struct SvdWorkspace<T> {
    cols: Vec<T>,
    vcols: Vec<T>,
    work: Vec<T>,
    col_norm: Vec<f64>,
    col_norm2: Vec<f64>,
    d: Vec<f64>,
    e: Vec<f64>,
    tau_u: Vec<T>,
    tau_v: Vec<T>,
    hvec: Vec<T>,
    order: Vec<usize>,
    trans: Vec<T>,
    u_tmp: Vec<T>,
    vt_tmp: Vec<T>,
}

impl<T> Default for SvdWorkspace<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> SvdWorkspace<T> {
    pub fn new() -> Self {
        Self {
            cols: Vec::new(),
            vcols: Vec::new(),
            work: Vec::new(),
            col_norm: Vec::new(),
            col_norm2: Vec::new(),
            d: Vec::new(),
            e: Vec::new(),
            tau_u: Vec::new(),
            tau_v: Vec::new(),
            hvec: Vec::new(),
            order: Vec::new(),
            trans: Vec::new(),
            u_tmp: Vec::new(),
            vt_tmp: Vec::new(),
        }
    }
}

/// Rotación de Givens real estable `(c, s, r)` tal que `[[c, s], [-s, c]] [f; g] = [r; 0]`.
#[inline(always)]
fn givens_rot(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        let s = if g >= 0.0 { 1.0 } else { -1.0 };
        (0.0, s, g.abs())
    } else {
        let r = f.hypot(g) * if f >= 0.0 { 1.0 } else { -1.0 };
        (f / r, g / r, r)
    }
}

/// Aplica la rotación de Givens real `[[c, -s], [s, c]]` sobre las columnas `p` y `q` de una matriz
/// almacenada por columnas (`cols[col * rows + row]`).
#[inline]
fn rot_cols_real(cols: &mut [f64], rows: usize, p: usize, q: usize, c: f64, s: f64) {
    let cp = p * rows;
    let cq = q * rows;
    for i in 0..rows {
        let xp = cols[cp + i];
        let xq = cols[cq + i];
        cols[cp + i] = c * xp + s * xq;
        cols[cq + i] = -s * xp + c * xq;
    }
}

#[inline]
fn rot_cols_complex(cols: &mut [C], rows: usize, p: usize, q: usize, c: f64, s: f64) {
    let cp = p * rows;
    let cq = q * rows;
    for i in 0..rows {
        let xp = cols[cp + i];
        let xq = cols[cq + i];
        cols[cp + i] = xp * c + xq * s;
        cols[cq + i] = xq * c - xp * s;
    }
}

/// SVD por QR implícito de Golub–Kahan (con desplazamiento de Wilkinson y paso de desplazamiento nulo
/// cada 20 iteraciones estancadas) sobre la bidiagonal real superior `(d[0..n], e[0..n-1])`.
fn bidiag_svd_qr_gen<T>(
    d: &mut [f64],
    e: &mut [f64],
    u_cols: &mut [T],
    v_cols: &mut [T],
    m: usize,
    n: usize,
    rot_fn: fn(&mut [T], usize, usize, usize, f64, f64),
) -> bool {
    if n == 0 {
        return true;
    }
    let eps = f64::EPSILON;
    let mut b_norm = 0.0f64;
    for k in 0..n {
        let row_norm = d[k].abs() + if k + 1 < n { e[k].abs() } else { 0.0 };
        if !row_norm.is_finite() {
            return false;
        }
        if row_norm > b_norm {
            b_norm = row_norm;
        }
    }
    if b_norm == 0.0 {
        return true;
    }
    let mut q = n - 1;
    let max_iter = 40 * n;
    let mut iter = 0usize;
    let mut stall_iters = 0usize;
    let tiny_floor = eps * b_norm * 1e-2;
    let d_tol = eps * b_norm;
    while q > 0 {
        if iter >= max_iter {
            return false;
        }
        let mut deflated = false;
        while q > 0 {
            let tol = (eps * (d[q - 1].abs() + d[q].abs())).max(tiny_floor);
            if e[q - 1].abs() <= tol {
                e[q - 1] = 0.0;
                q -= 1;
                deflated = true;
            } else {
                break;
            }
        }
        if q == 0 {
            break;
        }
        if deflated {
            stall_iters = 0;
        }
        let mut p = q;
        while p > 0 {
            let tol = (eps * (d[p - 1].abs() + d[p].abs())).max(tiny_floor);
            if e[p - 1].abs() <= tol {
                e[p - 1] = 0.0;
                break;
            }
            p -= 1;
        }
        let mut zero_k = None;
        for (k, &dk) in d.iter().enumerate().take(q).skip(p) {
            if dk.abs() <= d_tol {
                zero_k = Some(k);
                break;
            }
        }
        if let Some(k) = zero_k {
            d[k] = 0.0;
            let mut bulge = e[k];
            e[k] = 0.0;
            for j in (k + 1)..=q {
                let (c, s, r) = givens_rot(d[j], bulge);
                d[j] = r;
                if j < q {
                    bulge = -s * e[j];
                    e[j] *= c;
                }
                rot_fn(u_cols, m, k, j, c, -s);
            }
            continue;
        }
        if d[q].abs() <= d_tol {
            d[q] = 0.0;
            let mut bulge = e[q - 1];
            e[q - 1] = 0.0;
            for j in (p..q).rev() {
                let (c, s, r) = givens_rot(d[j], bulge);
                d[j] = r;
                if j > p {
                    bulge = -s * e[j - 1];
                    e[j - 1] *= c;
                }
                rot_fn(v_cols, n, j, q, c, s);
            }
            continue;
        }
        iter += 1;
        stall_iters += 1;
        let (mut f, mut g) = if stall_iters.is_multiple_of(20) {
            (d[p], e[p])
        } else {
            let dm1 = d[q - 1];
            let dq = d[q];
            let eq1 = e[q - 1];
            let eq2 = if q >= p + 2 { e[q - 2] } else { 0.0 };
            let a11 = dm1 * dm1 + eq2 * eq2;
            let a22 = dq * dq + eq1 * eq1;
            let a12 = dm1 * eq1;
            let delta = 0.5 * (a11 - a22);
            let shift = if a12 == 0.0 {
                a22
            } else {
                let h = delta.hypot(a12);
                let denom = delta + if delta >= 0.0 { h } else { -h };
                a22 - (a12 * a12) / denom
            };
            (d[p] * d[p] - shift, d[p] * e[p])
        };
        for k in p..q {
            let (cr, sr, rr) = givens_rot(f, g);
            if k > p {
                e[k - 1] = rr;
            }
            let dk = d[k];
            let ek = e[k];
            let dkp1 = d[k + 1];
            let f_l = cr * dk + sr * ek;
            let ek_new = -sr * dk + cr * ek;
            let g_l = sr * dkp1;
            let dkp1_new = cr * dkp1;
            rot_fn(v_cols, n, k, k + 1, cr, sr);

            let (cl, sl, rl) = givens_rot(f_l, g_l);
            d[k] = rl;
            f = cl * ek_new + sl * dkp1_new;
            d[k + 1] = -sl * ek_new + cl * dkp1_new;
            if k + 1 < q {
                g = sl * e[k + 1];
                e[k + 1] *= cl;
            }
            rot_fn(u_cols, m, k, k + 1, cl, sl);
        }
        e[q - 1] = f;
        if !(d[q].is_finite() && e[q - 1].is_finite()) {
            return false;
        }
    }
    d.iter().all(|v| v.is_finite())
}

/// Bidiagonalización de Householder + QR implícito de Golub–Kahan para matriz real `m × n` (`m >= n >= 24`),
/// ya preescalada por `inv_scale`. Escribe `(u, s, vt)` en los búferes de salida; devuelve `false` si debe
/// recurrir al respaldo de Jacobi.
#[allow(clippy::too_many_arguments)]
fn svd_real_bidiag_into(
    a: &[f64],
    m: usize,
    n: usize,
    inv_scale: f64,
    scale_back: f64,
    ws: &mut SvdWorkspace<f64>,
    u_out: &mut Vec<f64>,
    s_out: &mut Vec<f64>,
    vt_out: &mut Vec<f64>,
) -> bool {
    let mn = m * n;
    ws.work.resize(mn, 0.0);
    for (dst, &src) in ws.work[..mn].iter_mut().zip(&a[..mn]) {
        *dst = src * inv_scale;
    }
    ws.d.resize(n, 0.0);
    ws.e.resize(n.saturating_sub(1), 0.0);
    ws.tau_u.resize(n, 0.0);
    ws.tau_v.resize(n.saturating_sub(1), 0.0);
    ws.hvec.resize(m, 0.0);

    for k in 0..n {
        let len_l = m - k;
        for i in 0..len_l {
            ws.hvec[i] = ws.work[(k + i) * n + k];
        }
        let norm = crate::util::scaled_norm_f64(&ws.hvec[..len_l]);
        if !norm.is_finite() {
            return false;
        }
        if norm == 0.0 {
            ws.d[k] = 0.0;
            ws.tau_u[k] = 0.0;
        } else {
            let x0 = ws.hvec[0];
            let alpha = if x0 >= 0.0 { -norm } else { norm };
            let v0 = x0 - alpha;
            let inv_v0 = 1.0 / v0;
            let tau = -v0 / alpha;
            ws.d[k] = alpha;
            ws.tau_u[k] = tau;
            ws.hvec[0] = 1.0;
            for i in 1..len_l {
                let vi = ws.hvec[i] * inv_v0;
                ws.hvec[i] = vi;
                ws.work[(k + i) * n + k] = vi;
            }
            for j in (k + 1)..n {
                let mut dot = ws.work[k * n + j];
                for i in 1..len_l {
                    dot += ws.hvec[i] * ws.work[(k + i) * n + j];
                }
                let s = tau * dot;
                ws.work[k * n + j] -= s;
                for i in 1..len_l {
                    ws.work[(k + i) * n + j] -= s * ws.hvec[i];
                }
            }
        }

        if k + 1 < n {
            let r_start = k + 1;
            let len_r = n - r_start;
            let norm = crate::util::scaled_norm_f64(&ws.work[k * n + r_start..k * n + n]);
            if !norm.is_finite() {
                return false;
            }
            if norm == 0.0 {
                ws.e[k] = 0.0;
                ws.tau_v[k] = 0.0;
            } else {
                let x0 = ws.work[k * n + r_start];
                let alpha = if x0 >= 0.0 { -norm } else { norm };
                let v0 = x0 - alpha;
                let inv_v0 = 1.0 / v0;
                let tau = -v0 / alpha;
                ws.e[k] = alpha;
                ws.tau_v[k] = tau;
                ws.hvec[0] = 1.0;
                for j in 1..len_r {
                    let vj = ws.work[k * n + r_start + j] * inv_v0;
                    ws.hvec[j] = vj;
                    ws.work[k * n + r_start + j] = vj;
                }
                for i in (k + 1)..m {
                    let row = &mut ws.work[i * n + r_start..i * n + n];
                    let mut dot = row[0];
                    for (&rv, &hv) in row[1..len_r].iter().zip(&ws.hvec[1..len_r]) {
                        dot += rv * hv;
                    }
                    let s = tau * dot;
                    row[0] -= s;
                    for (rv, &hv) in row[1..len_r].iter_mut().zip(&ws.hvec[1..len_r]) {
                        *rv -= s * hv;
                    }
                }
            }
        }
    }

    ws.cols.resize(mn, 0.0);
    ws.cols[..mn].fill(0.0);
    for j in 0..n {
        ws.cols[j * m + j] = 1.0;
    }
    for k in (0..n).rev() {
        let tau = ws.tau_u[k];
        if tau == 0.0 {
            continue;
        }
        let len_l = m - k;
        ws.hvec[0] = 1.0;
        for i in 1..len_l {
            ws.hvec[i] = ws.work[(k + i) * n + k];
        }
        for j in k..n {
            let col = &mut ws.cols[j * m + k..j * m + m];
            let mut dot = col[0];
            for (&cv, &hv) in col[1..len_l].iter().zip(&ws.hvec[1..len_l]) {
                dot += hv * cv;
            }
            let s = tau * dot;
            col[0] -= s;
            for (cv, &hv) in col[1..len_l].iter_mut().zip(&ws.hvec[1..len_l]) {
                *cv -= s * hv;
            }
        }
    }

    ws.vcols.resize(n * n, 0.0);
    ws.vcols[..n * n].fill(0.0);
    for j in 0..n {
        ws.vcols[j * n + j] = 1.0;
    }
    for k in (0..n.saturating_sub(1)).rev() {
        let tau = ws.tau_v[k];
        if tau == 0.0 {
            continue;
        }
        let r_start = k + 1;
        let len_r = n - r_start;
        ws.hvec[0] = 1.0;
        for j in 1..len_r {
            ws.hvec[j] = ws.work[k * n + r_start + j];
        }
        for j in r_start..n {
            let col = &mut ws.vcols[j * n + r_start..j * n + n];
            let mut dot = col[0];
            for (&cv, &hv) in col[1..len_r].iter().zip(&ws.hvec[1..len_r]) {
                dot += hv * cv;
            }
            let s = tau * dot;
            col[0] -= s;
            for (cv, &hv) in col[1..len_r].iter_mut().zip(&ws.hvec[1..len_r]) {
                *cv -= s * hv;
            }
        }
    }

    if !bidiag_svd_qr_gen(
        &mut ws.d[..n],
        &mut ws.e[..n - 1],
        &mut ws.cols[..mn],
        &mut ws.vcols[..n * n],
        m,
        n,
        rot_cols_real,
    ) {
        return false;
    }

    ws.order.clear();
    ws.order.extend(0..n);
    ws.order.sort_by(|&i, &j| ws.d[j].abs().total_cmp(&ws.d[i].abs()));

    u_out.resize(mn, 0.0);
    s_out.resize(n, 0.0);
    vt_out.resize(n * n, 0.0);
    for (idx, &col) in ws.order.iter().enumerate() {
        let dk = ws.d[col];
        let sgn = if dk < 0.0 { -1.0 } else { 1.0 };
        s_out[idx] = dk.abs() * scale_back;
        let u_col = &ws.cols[col * m..(col + 1) * m];
        for i in 0..m {
            u_out[i * n + idx] = u_col[i] * sgn;
        }
        let v_col = &ws.vcols[col * n..(col + 1) * n];
        vt_out[idx * n..(idx + 1) * n].copy_from_slice(v_col);
    }
    u_out[..mn].iter().all(|v| v.is_finite())
        && s_out[..n].iter().all(|v| v.is_finite())
        && vt_out[..n * n].iter().all(|v| v.is_finite())
}

/// Bidiagonalización de Householder compleja (`zlarfg` → bidiagonal real `(d, e)`) + QR implícito
/// de Golub–Kahan para matriz compleja `m × n` (`m >= n >= 24`).
#[allow(clippy::too_many_arguments)]
fn svd_complex_bidiag_into(
    a: &[C],
    m: usize,
    n: usize,
    inv_scale: f64,
    scale_back: f64,
    ws: &mut SvdWorkspace<C>,
    u_out: &mut Vec<C>,
    s_out: &mut Vec<f64>,
    vdag_out: &mut Vec<C>,
) -> bool {
    let mn = m * n;
    ws.work.resize(mn, cz());
    for (dst, &src) in ws.work[..mn].iter_mut().zip(&a[..mn]) {
        *dst = src * inv_scale;
    }
    ws.d.resize(n, 0.0);
    ws.e.resize(n.saturating_sub(1), 0.0);
    ws.tau_u.resize(n, cz());
    ws.tau_v.resize(n.saturating_sub(1), cz());
    ws.hvec.resize(m, cz());

    for k in 0..n {
        let len_l = m - k;
        for i in 0..len_l {
            ws.hvec[i] = ws.work[(k + i) * n + k];
        }
        let norm = crate::util::scaled_norm_c64(&ws.hvec[..len_l]);
        if !norm.is_finite() {
            return false;
        }
        if norm == 0.0 {
            ws.d[k] = 0.0;
            ws.tau_u[k] = cz();
        } else {
            let x0 = ws.hvec[0];
            let beta = if x0.re >= 0.0 { -norm } else { norm };
            let v0 = x0 - Complex::new(beta, 0.0);
            let tau = -v0 / beta;
            let tau_c = tau.conj();
            ws.d[k] = beta;
            ws.tau_u[k] = tau;
            ws.hvec[0] = Complex::new(1.0, 0.0);
            for i in 1..len_l {
                let vi = ws.hvec[i] / v0;
                ws.hvec[i] = vi;
                ws.work[(k + i) * n + k] = vi;
            }
            for j in (k + 1)..n {
                let mut dot = ws.work[k * n + j];
                for i in 1..len_l {
                    dot += ws.hvec[i].conj() * ws.work[(k + i) * n + j];
                }
                let s = tau_c * dot;
                ws.work[k * n + j] -= s;
                for i in 1..len_l {
                    ws.work[(k + i) * n + j] -= s * ws.hvec[i];
                }
            }
        }

        if k + 1 < n {
            let r_start = k + 1;
            let len_r = n - r_start;
            for j in 0..len_r {
                ws.hvec[j] = ws.work[k * n + r_start + j].conj();
            }
            let norm = crate::util::scaled_norm_c64(&ws.hvec[..len_r]);
            if !norm.is_finite() {
                return false;
            }
            if norm == 0.0 {
                ws.e[k] = 0.0;
                ws.tau_v[k] = cz();
            } else {
                let x0 = ws.hvec[0];
                let beta = if x0.re >= 0.0 { -norm } else { norm };
                let v0 = x0 - Complex::new(beta, 0.0);
                let tau = -v0 / beta;
                ws.e[k] = beta;
                ws.tau_v[k] = tau;
                ws.hvec[0] = Complex::new(1.0, 0.0);
                for j in 1..len_r {
                    let wj = ws.hvec[j] / v0;
                    ws.hvec[j] = wj;
                    ws.work[k * n + r_start + j] = wj;
                }
                for i in (k + 1)..m {
                    let row = &mut ws.work[i * n + r_start..i * n + n];
                    let mut dot = row[0];
                    for (&rv, &hv) in row[1..len_r].iter().zip(&ws.hvec[1..len_r]) {
                        dot += rv * hv;
                    }
                    let s = tau * dot;
                    row[0] -= s;
                    for (rv, &hv) in row[1..len_r].iter_mut().zip(&ws.hvec[1..len_r]) {
                        *rv -= s * hv.conj();
                    }
                }
            }
        }
    }

    ws.cols.resize(mn, cz());
    ws.cols[..mn].fill(cz());
    for j in 0..n {
        ws.cols[j * m + j] = Complex::new(1.0, 0.0);
    }
    for k in (0..n).rev() {
        let tau = ws.tau_u[k];
        if tau.re == 0.0 && tau.im == 0.0 {
            continue;
        }
        let len_l = m - k;
        ws.hvec[0] = Complex::new(1.0, 0.0);
        for i in 1..len_l {
            ws.hvec[i] = ws.work[(k + i) * n + k];
        }
        for j in k..n {
            let col = &mut ws.cols[j * m + k..j * m + m];
            let mut dot = col[0];
            for (&cv, &hv) in col[1..len_l].iter().zip(&ws.hvec[1..len_l]) {
                dot += hv.conj() * cv;
            }
            let s = tau * dot;
            col[0] -= s;
            for (cv, &hv) in col[1..len_l].iter_mut().zip(&ws.hvec[1..len_l]) {
                *cv -= s * hv;
            }
        }
    }

    ws.vcols.resize(n * n, cz());
    ws.vcols[..n * n].fill(cz());
    for j in 0..n {
        ws.vcols[j * n + j] = Complex::new(1.0, 0.0);
    }
    for k in (0..n.saturating_sub(1)).rev() {
        let tau = ws.tau_v[k];
        if tau.re == 0.0 && tau.im == 0.0 {
            continue;
        }
        let r_start = k + 1;
        let len_r = n - r_start;
        ws.hvec[0] = Complex::new(1.0, 0.0);
        for j in 1..len_r {
            ws.hvec[j] = ws.work[k * n + r_start + j];
        }
        for j in r_start..n {
            let col = &mut ws.vcols[j * n + r_start..j * n + n];
            let mut dot = col[0];
            for (&cv, &hv) in col[1..len_r].iter().zip(&ws.hvec[1..len_r]) {
                dot += hv.conj() * cv;
            }
            let s = tau * dot;
            col[0] -= s;
            for (cv, &hv) in col[1..len_r].iter_mut().zip(&ws.hvec[1..len_r]) {
                *cv -= s * hv;
            }
        }
    }

    if !bidiag_svd_qr_gen(
        &mut ws.d[..n],
        &mut ws.e[..n - 1],
        &mut ws.cols[..mn],
        &mut ws.vcols[..n * n],
        m,
        n,
        rot_cols_complex,
    ) {
        return false;
    }

    ws.order.clear();
    ws.order.extend(0..n);
    ws.order.sort_by(|&i, &j| ws.d[j].abs().total_cmp(&ws.d[i].abs()));

    u_out.resize(mn, cz());
    s_out.resize(n, 0.0);
    vdag_out.resize(n * n, cz());
    for (idx, &col) in ws.order.iter().enumerate() {
        let dk = ws.d[col];
        let sgn = if dk < 0.0 { -1.0 } else { 1.0 };
        s_out[idx] = dk.abs() * scale_back;
        let u_col = &ws.cols[col * m..(col + 1) * m];
        for i in 0..m {
            u_out[i * n + idx] = u_col[i] * sgn;
        }
        let v_col = &ws.vcols[col * n..(col + 1) * n];
        for j in 0..n {
            vdag_out[idx * n + j] = v_col[j].conj();
        }
    }
    u_out[..mn].iter().all(|z| z.re.is_finite() && z.im.is_finite())
        && s_out[..n].iter().all(|v| v.is_finite())
        && vdag_out[..n * n].iter().all(|z| z.re.is_finite() && z.im.is_finite())
}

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

/// Variante con `SvdWorkspace` reutilizable de [`svd_real_tall`] que escribe `(U, S, V^T)` en
/// `u_out`, `s_out`, `vt_out` sin realocar búferes de trabajo entre llamadas (P2-10).
/// Para `m >= n >= 24` usa bidiagonalización de Householder + QR implícito de Golub–Kahan (~10× más
/// rápido que Jacobi) con respaldo automático a Jacobi unilateral si el QR no converge.
pub fn svd_real_tall_into(
    a: &[f64],
    m: usize,
    n: usize,
    ws: &mut SvdWorkspace<f64>,
    u_out: &mut Vec<f64>,
    s_out: &mut Vec<f64>,
    vt_out: &mut Vec<f64>,
) {
    u_out.clear();
    s_out.clear();
    vt_out.clear();
    let Some(mn) = m.checked_mul(n) else {
        return;
    };
    if m == 0 || n == 0 || a.len() < mn {
        return;
    }
    if !a[..mn].iter().all(|v| v.is_finite()) {
        let k = m.min(n);
        u_out.resize(m * k, f64::NAN);
        s_out.resize(k, f64::NAN);
        vt_out.resize(k * n, f64::NAN);
        return;
    }
    if m < n {
        let mut trans = std::mem::take(&mut ws.trans);
        trans.resize(mn, 0.0);
        for i in 0..m {
            for j in 0..n {
                trans[j * m + i] = a[i * n + j];
            }
        }
        let mut ut = std::mem::take(&mut ws.u_tmp);
        let mut vt = std::mem::take(&mut ws.vt_tmp);
        svd_real_tall_into(&trans[..mn], n, m, ws, &mut ut, s_out, &mut vt);
        let k = s_out.len();
        u_out.resize(m * k, 0.0);
        vt_out.resize(k * n, 0.0);
        for i in 0..m {
            for c in 0..k {
                u_out[i * k + c] = vt[c * m + i];
            }
        }
        for c in 0..k {
            for j in 0..n {
                vt_out[c * n + j] = ut[j * k + c];
            }
        }
        ws.trans = trans;
        ws.u_tmp = ut;
        ws.vt_tmp = vt;
        return;
    }
    if m >= 2 * n && n >= 4 {
        // Prerreducción QR delgada A = Q·R (m×n, n×n) para reducir el bloque interno a n×n.
        let (q, r) = qr_thin_core(&a[..mn], m, n);
        if q.len() == mn && r.len() == n * n && r.iter().all(|v| v.is_finite()) {
            let mut u_r = std::mem::take(&mut ws.u_tmp);
            svd_real_tall_into(&r, n, n, ws, &mut u_r, s_out, vt_out);
            if s_out.len() == n && u_r.len() == n * n && vt_out.len() == n * n && s_out.iter().all(|v| v.is_finite()) {
                u_out.resize(mn, 0.0);
                u_out[..mn].fill(0.0);
                for i in 0..m {
                    let q_row = &q[i * n..(i + 1) * n];
                    let u_row = &mut u_out[i * n..(i + 1) * n];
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
                ws.u_tmp = u_r;
                return;
            }
            ws.u_tmp = u_r;
            u_out.clear();
            s_out.clear();
            vt_out.clear();
        }
    }
    let max_abs = a[..mn].iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if max_abs == 0.0 {
        u_out.resize(mn, 0.0);
        s_out.resize(n, 0.0);
        vt_out.resize(n * n, 0.0);
        for j in 0..n {
            u_out[j * n + j] = 1.0;
            vt_out[j * n + j] = 1.0;
        }
        return;
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    if n >= 24 && svd_real_bidiag_into(&a[..mn], m, n, inv_scale, scale_back, ws, u_out, s_out, vt_out) {
        return;
    }
    u_out.clear();
    s_out.clear();
    vt_out.clear();

    ws.vcols.resize(n * n, 0.0);
    ws.vcols[..n * n].fill(0.0);
    for j in 0..n {
        ws.vcols[j * n + j] = 1.0;
    }
    ws.cols.resize(mn, 0.0);
    for i in 0..m {
        for j in 0..n {
            ws.cols[j * m + i] = a[i * n + j] * inv_scale;
        }
    }
    ws.col_norm.resize(n, 0.0);
    ws.col_norm2.resize(n, 0.0);
    for j in 0..n {
        let nr = crate::util::scaled_norm_f64(&ws.cols[j * m..(j + 1) * m]);
        if !nr.is_finite() {
            u_out.resize(mn, f64::NAN);
            s_out.resize(n, f64::NAN);
            vt_out.resize(n * n, f64::NAN);
            return;
        }
        ws.col_norm[j] = nr;
        ws.col_norm2[j] = nr * nr;
    }
    let cols = &mut ws.cols[..mn];
    let vcols = &mut ws.vcols[..n * n];
    let col_norm = &mut ws.col_norm[..n];
    let col_norm2 = &mut ws.col_norm2[..n];

    let mut did_converge = false;
    for sweep in 0..100 {
        let mut converged = true;
        let sweep_scale = col_norm.iter().copied().fold(0.0f64, f64::max);
        // Tras 25 barridos con tolerancia relativa estricta (que convergen en matrices graduadas
        // bien condicionadas), ignorar columnas de espacio nulo en el piso de redondeo (≤ 1e-14·σ_max)
        // evita ciclos límite de ruido en matrices de rango deficiente (p. ej. MPS proyectado en TDVP).
        let noise_col = if sweep >= 25 { 1e-14 * sweep_scale } else { 0.0 };
        for p in 0..n {
            for q in p + 1..n {
                let np_cur = col_norm[p];
                let nq_cur = col_norm[q];
                if np_cur <= noise_col || nq_cur <= noise_col {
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
                    u_out.resize(mn, f64::NAN);
                    s_out.resize(n, f64::NAN);
                    vt_out.resize(n * n, f64::NAN);
                    return;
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
                    u_out.resize(mn, f64::NAN);
                    s_out.resize(n, f64::NAN);
                    vt_out.resize(n * n, f64::NAN);
                    return;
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
                    u_out.resize(mn, f64::NAN);
                    s_out.resize(n, f64::NAN);
                    vt_out.resize(n * n, f64::NAN);
                    return;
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
        u_out.resize(mn, f64::NAN);
        s_out.resize(n, f64::NAN);
        vt_out.resize(n * n, f64::NAN);
        return;
    }

    ws.order.clear();
    ws.order.extend(0..n);
    ws.order.sort_by(|&i, &j| col_norm[j].total_cmp(&col_norm[i]));

    let k = n;
    let s_max = col_norm[ws.order[0]];
    let rank_tol = 1e-15 * s_max;
    u_out.resize(m * k, 0.0);
    u_out[..m * k].fill(0.0);
    s_out.resize(k, 0.0);
    vt_out.resize(k * n, 0.0);
    let mut rank = 0usize;
    for (idx, &col) in ws.order.iter().enumerate() {
        let sig = col_norm[col];
        s_out[idx] = sig * scale_back;
        if sig > rank_tol && sig > 0.0 {
            let inv = 1.0 / sig;
            let dst_col = rank;
            for i in 0..m {
                u_out[i * k + dst_col] = cols[col * m + i] * inv;
            }
            rank += 1;
        }
        vt_out[idx * n..(idx + 1) * n].copy_from_slice(&vcols[col * n..(col + 1) * n]);
    }
    if rank < k {
        complete_real_isometry(u_out, m, k, rank);
    }
}

/// SVD delgada real `A = U · diag(S) · V^T` para matriz `m × n` (fila mayor),
/// usando bidiagonalización Householder + QR de Golub–Kahan para `n >= 24` y Jacobi unilateral para `n < 24`.
pub fn svd_real_tall(a: &[f64], m: usize, n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut ws = SvdWorkspace::new();
    let (mut u, mut s, mut vt) = (Vec::new(), Vec::new(), Vec::new());
    svd_real_tall_into(a, m, n, &mut ws, &mut u, &mut s, &mut vt);
    (u, s, vt)
}

/// Variante con `SvdWorkspace` reutilizable de [`svd_complex_tall`] que escribe `(U, S, V†)` en
/// `u_out`, `s_out`, `vdag_out` sin realocar búferes de trabajo entre llamadas (P2-10).
/// Para `m >= n >= 24` usa bidiagonalización de Householder + QR implícito de Golub–Kahan con respaldo Jacobi.
pub fn svd_complex_tall_into(
    a: &[C],
    m: usize,
    n: usize,
    ws: &mut SvdWorkspace<C>,
    u_out: &mut Vec<C>,
    s_out: &mut Vec<f64>,
    vdag_out: &mut Vec<C>,
) {
    u_out.clear();
    s_out.clear();
    vdag_out.clear();
    let Some(mn) = m.checked_mul(n) else {
        return;
    };
    if m == 0 || n == 0 || a.len() < mn {
        return;
    }
    let nan_c = Complex::new(f64::NAN, f64::NAN);
    if !a[..mn].iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        let k = m.min(n);
        u_out.resize(m * k, nan_c);
        s_out.resize(k, f64::NAN);
        vdag_out.resize(k * n, nan_c);
        return;
    }
    if m < n {
        let mut trans = std::mem::take(&mut ws.trans);
        trans.resize(mn, cz());
        for i in 0..m {
            for j in 0..n {
                trans[j * m + i] = a[i * n + j].conj();
            }
        }
        let mut ut = std::mem::take(&mut ws.u_tmp);
        let mut vt = std::mem::take(&mut ws.vt_tmp);
        svd_complex_tall_into(&trans[..mn], n, m, ws, &mut ut, s_out, &mut vt);
        let k = s_out.len();
        u_out.resize(m * k, cz());
        vdag_out.resize(k * n, cz());
        for i in 0..m {
            for c in 0..k {
                u_out[i * k + c] = vt[c * m + i].conj();
            }
        }
        for c in 0..k {
            for j in 0..n {
                vdag_out[c * n + j] = ut[j * k + c].conj();
            }
        }
        ws.trans = trans;
        ws.u_tmp = ut;
        ws.vt_tmp = vt;
        return;
    }
    if m >= 2 * n && n >= 4 {
        // Prerreducción QR compleja delgada A = Q·R para reducir el bloque interno a n×n.
        let (q, r) = qr_thin_core(&a[..mn], m, n);
        if q.len() == mn && r.len() == n * n && r.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            let mut u_r = std::mem::take(&mut ws.u_tmp);
            svd_complex_tall_into(&r, n, n, ws, &mut u_r, s_out, vdag_out);
            if s_out.len() == n && u_r.len() == n * n && vdag_out.len() == n * n && s_out.iter().all(|v| v.is_finite()) {
                u_out.resize(mn, cz());
                u_out[..mn].fill(cz());
                for i in 0..m {
                    let q_row = &q[i * n..(i + 1) * n];
                    let u_row = &mut u_out[i * n..(i + 1) * n];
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
                ws.u_tmp = u_r;
                return;
            }
            ws.u_tmp = u_r;
            u_out.clear();
            s_out.clear();
            vdag_out.clear();
        }
    }
    let max_abs = a[..mn]
        .iter()
        .map(|z| z.re.abs().max(z.im.abs()))
        .fold(0.0f64, f64::max);
    if max_abs == 0.0 {
        u_out.resize(mn, cz());
        s_out.resize(n, 0.0);
        vdag_out.resize(n * n, cz());
        for j in 0..n {
            u_out[j * n + j] = Complex::new(1.0, 0.0);
            vdag_out[j * n + j] = Complex::new(1.0, 0.0);
        }
        return;
    }
    let (inv_scale, scale_back) = pow2_scale(max_abs);
    if n >= 24 && svd_complex_bidiag_into(&a[..mn], m, n, inv_scale, scale_back, ws, u_out, s_out, vdag_out) {
        return;
    }
    u_out.clear();
    s_out.clear();
    vdag_out.clear();

    ws.vcols.resize(n * n, cz());
    ws.vcols[..n * n].fill(cz());
    for j in 0..n {
        ws.vcols[j * n + j] = Complex::new(1.0, 0.0);
    }
    ws.cols.resize(mn, cz());
    for i in 0..m {
        for j in 0..n {
            ws.cols[j * m + i] = a[i * n + j] * inv_scale;
        }
    }
    ws.col_norm.resize(n, 0.0);
    ws.col_norm2.resize(n, 0.0);
    for j in 0..n {
        let nr = crate::util::scaled_norm_c64(&ws.cols[j * m..(j + 1) * m]);
        if !nr.is_finite() {
            u_out.resize(mn, nan_c);
            s_out.resize(n, f64::NAN);
            vdag_out.resize(n * n, nan_c);
            return;
        }
        ws.col_norm[j] = nr;
        ws.col_norm2[j] = nr * nr;
    }
    let cols = &mut ws.cols[..mn];
    let vcols = &mut ws.vcols[..n * n];
    let col_norm = &mut ws.col_norm[..n];
    let col_norm2 = &mut ws.col_norm2[..n];

    let mut did_converge = false;
    for sweep in 0..100 {
        let mut converged = true;
        let sweep_scale = col_norm.iter().copied().fold(0.0f64, f64::max);
        // Tras 25 barridos con tolerancia relativa estricta (que convergen en matrices graduadas
        // bien condicionadas), ignorar columnas de espacio nulo en el piso de redondeo (≤ 1e-14·σ_max)
        // evita ciclos límite de ruido en matrices de rango deficiente (p. ej. MPS proyectado en TDVP).
        let noise_col = if sweep >= 25 { 1e-14 * sweep_scale } else { 0.0 };
        for p in 0..n {
            for q in p + 1..n {
                let np_cur = col_norm[p];
                let nq_cur = col_norm[q];
                if np_cur <= noise_col || nq_cur <= noise_col {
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
                    u_out.resize(mn, nan_c);
                    s_out.resize(n, f64::NAN);
                    vdag_out.resize(n * n, nan_c);
                    return;
                }
                let mag = apq.re.hypot(apq.im);
                if !mag.is_finite() {
                    u_out.resize(mn, nan_c);
                    s_out.resize(n, f64::NAN);
                    vdag_out.resize(n * n, nan_c);
                    return;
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
                    u_out.resize(mn, nan_c);
                    s_out.resize(n, f64::NAN);
                    vdag_out.resize(n * n, nan_c);
                    return;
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
                    u_out.resize(mn, nan_c);
                    s_out.resize(n, f64::NAN);
                    vdag_out.resize(n * n, nan_c);
                    return;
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
        u_out.resize(mn, nan_c);
        s_out.resize(n, f64::NAN);
        vdag_out.resize(n * n, nan_c);
        return;
    }

    ws.order.clear();
    ws.order.extend(0..n);
    ws.order.sort_by(|&i, &j| col_norm[j].total_cmp(&col_norm[i]));

    let k = n;
    let s_max = col_norm[ws.order[0]];
    let rank_tol = 1e-15 * s_max;
    u_out.resize(m * k, cz());
    u_out[..m * k].fill(cz());
    s_out.resize(k, 0.0);
    vdag_out.resize(k * n, cz());
    let mut rank = 0usize;
    for (idx, &col) in ws.order.iter().enumerate() {
        let sig = col_norm[col];
        s_out[idx] = sig * scale_back;
        if sig > rank_tol && sig > 0.0 {
            let inv = 1.0 / sig;
            let dst_col = rank;
            for i in 0..m {
                u_out[i * k + dst_col] = cols[col * m + i] * inv;
            }
            rank += 1;
        }
        for j in 0..n {
            vdag_out[idx * n + j] = vcols[col * n + j].conj();
        }
    }
    if rank < k {
        complete_complex_isometry(u_out, m, k, rank);
    }
}

/// SVD delgada compleja `A = U · diag(S) · V†` para matriz `m × n` (fila mayor),
/// usando bidiagonalización Householder + QR de Golub–Kahan para `n >= 24` y Jacobi unilateral para `n < 24`.
pub fn svd_complex_tall(a: &[C], m: usize, n: usize) -> (Vec<C>, Vec<f64>, Vec<C>) {
    let mut ws = SvdWorkspace::new();
    let (mut u, mut s, mut vdag) = (Vec::new(), Vec::new(), Vec::new());
    svd_complex_tall_into(a, m, n, &mut ws, &mut u, &mut s, &mut vdag);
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
