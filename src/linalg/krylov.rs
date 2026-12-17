//! Subespacios de Krylov y tridiagonalización de Lanczos (real y compleja hermítica) con DGKS de 2 pasadas.

use super::{
    cz, diag_sym_tridiag, reorth_complex_dgks, reorth_real_dgks, reorth_real_dgks_flat, C,
};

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
#[cfg(test)]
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

/// Workspace plano reutilizable para `lanczos_real_ground_into` que elimina reservas por enlace en DMRG.
#[derive(Default)]
pub struct LanczosWorkspace {
    vs: Vec<f64>,
    w: Vec<f64>,
    cand: Vec<f64>,
    alphas: Vec<f64>,
    betas: Vec<f64>,
}

impl LanczosWorkspace {
    pub fn new() -> Self {
        Self::default()
    }
}

fn lanczos_restart_flat(
    dim: usize,
    step: usize,
    basis: &[f64],
    count: usize,
    cand: &mut Vec<f64>,
) -> bool {
    if dim == 0 {
        return false;
    }
    let stride = coprime_stride(dim);
    if !crate::util::try_resize_vec(cand, dim, 0.0) {
        return false;
    }
    cand.truncate(dim);
    for attempt in 0..(2 + dim) {
        if attempt < 2 {
            for (i, x) in cand.iter_mut().enumerate() {
                *x = (((i.wrapping_mul(17 + attempt * 6) + attempt * 31 + step * 13 + 5) % 29) as f64)
                    - 14.0;
            }
        } else {
            cand.fill(0.0);
            let idx = (step.wrapping_mul(7) + (attempt - 2).wrapping_mul(stride)) % dim;
            cand[idx] = 1.0;
        }
        let nrm = reorth_real_dgks_flat(cand, basis, dim, count);
        if nrm.is_finite() && nrm > 1e-10 {
            let inv = 1.0 / nrm;
            for x in cand.iter_mut() {
                *x *= inv;
            }
            return true;
        }
    }
    false
}

use crate::util::{scaled_norm_c64, scaled_norm_f64};

/// Eigensolucionador Lanczos real para el estado fundamental reutilizando un `LanczosWorkspace` plano
/// (una única reserva contigua `kmax × dim` reutilizada entre enlaces) y escribiendo el autovector en `out`.
pub fn lanczos_real_ground_into<F>(
    dim: usize,
    init: &[f64],
    max_iter: usize,
    ws: &mut LanczosWorkspace,
    out: &mut Vec<f64>,
    mut matvec: F,
) -> f64
where
    F: FnMut(&[f64], &mut [f64]),
{
    if dim == 0 {
        out.clear();
        return 0.0;
    }
    let kmax = max_iter.min(dim).max(1);
    let Some(vs_cap) = kmax.checked_mul(dim) else {
        out.clear();
        return f64::NAN;
    };
    if ws.vs.len() < vs_cap && !crate::util::try_resize_vec(&mut ws.vs, vs_cap, 0.0) {
        out.clear();
        return f64::NAN;
    }
    if ws.w.len() < dim && !crate::util::try_resize_vec(&mut ws.w, dim, 0.0) {
        out.clear();
        return f64::NAN;
    }
    ws.w.truncate(dim);
    ws.alphas.clear();
    ws.betas.clear();

    let v0 = &mut ws.vs[..dim];
    if init.len() == dim {
        if !init.iter().all(|v| v.is_finite()) {
            out.clear();
            return f64::NAN;
        }
        v0.copy_from_slice(init);
    } else {
        v0.fill(0.0);
    }
    let mut n0 = scaled_norm_f64(v0);
    if !n0.is_finite() || n0 == 0.0 {
        for (i, x) in v0.iter_mut().enumerate() {
            *x = ((i * 7 + 3) % 13) as f64 - 6.0;
        }
        n0 = scaled_norm_f64(v0);
    }
    if !n0.is_finite() || n0 == 0.0 {
        out.clear();
        return f64::NAN;
    }
    for x in v0.iter_mut() {
        *x /= n0;
    }

    let mut n_basis = 1usize;
    let mut failed = false;
    let mut op_scale = 0.0f64;

    for j in 0..kmax {
        ws.w.fill(0.0);
        let vj_off = j * dim;
        matvec(&ws.vs[vj_off..vj_off + dim], &mut ws.w);
        let alpha: f64 = ws.vs[vj_off..vj_off + dim]
            .iter()
            .zip(&ws.w)
            .map(|(a, b)| a * b)
            .sum();
        if !alpha.is_finite() {
            failed = true;
            break;
        }
        op_scale = op_scale.max(alpha.abs());
        ws.alphas.push(alpha);
        for (wi, &vi) in ws.w.iter_mut().zip(&ws.vs[vj_off..vj_off + dim]) {
            *wi -= alpha * vi;
        }
        if j > 0 {
            let bp = ws.betas[j - 1];
            if bp != 0.0 {
                let vp_off = (j - 1) * dim;
                for (wi, &vi) in ws.w.iter_mut().zip(&ws.vs[vp_off..vp_off + dim]) {
                    *wi -= bp * vi;
                }
            }
        }
        let beta = reorth_real_dgks_flat(&mut ws.w, &ws.vs, dim, n_basis);
        if !beta.is_finite() {
            failed = true;
            break;
        }
        op_scale = op_scale.max(beta);
        if j + 1 == kmax {
            break;
        }
        let tol_beta = if op_scale > 0.0 { 1e-12 * op_scale } else { 0.0 };
        let next_off = n_basis * dim;
        if beta <= tol_beta {
            if lanczos_restart_flat(dim, j, &ws.vs, n_basis, &mut ws.cand) {
                ws.betas.push(0.0);
                ws.vs[next_off..next_off + dim].copy_from_slice(&ws.cand[..dim]);
                n_basis += 1;
            } else {
                break;
            }
        } else {
            ws.betas.push(beta);
            for (dst, &wi) in ws.vs[next_off..next_off + dim].iter_mut().zip(&ws.w) {
                *dst = wi / beta;
            }
            n_basis += 1;
        }
    }

    if !crate::util::try_resize_vec(out, dim, 0.0) {
        out.clear();
        return f64::NAN;
    }
    out.truncate(dim);
    if failed || ws.alphas.is_empty() {
        out.fill(f64::NAN);
        return f64::NAN;
    }
    let (evals, vecs) = diag_sym_tridiag(&ws.alphas, &ws.betas);
    if evals.is_empty()
        || vecs.is_empty()
        || !evals.iter().all(|v| v.is_finite())
        || !vecs[0].iter().all(|v| v.is_finite())
    {
        out.fill(f64::NAN);
        return f64::NAN;
    }
    out.fill(0.0);
    for (k, &yk) in vecs[0].iter().enumerate().take(n_basis) {
        let vk = &ws.vs[k * dim..(k + 1) * dim];
        for (oi, &vi) in out.iter_mut().zip(vk) {
            *oi += yk * vi;
        }
    }
    let nrm = out.iter().map(|x| x * x).sum::<f64>().sqrt();
    if !nrm.is_finite() {
        out.fill(f64::NAN);
        return f64::NAN;
    }
    if nrm > 1e-30 {
        for x in out.iter_mut() {
            *x /= nrm;
        }
    } else {
        out.fill(0.0);
        out[0] = 1.0;
    }
    evals[0]
}

/// Eigensolucionador Lanczos real para el estado fundamental con DGKS 2-pasadas y reinicio ortogonal.
pub fn lanczos_real_ground<F>(dim: usize, init: &[f64], max_iter: usize, matvec: F) -> (f64, Vec<f64>)
where
    F: FnMut(&[f64], &mut [f64]),
{
    let mut ws = LanczosWorkspace::new();
    let mut out = Vec::new();
    let e0 = lanczos_real_ground_into(dim, init, max_iter, &mut ws, &mut out, matvec);
    (e0, out)
}

/// Construye la tridiagonal de Krylov real (sin reinicio, DGKS 2-pasadas) a partir de `v0` (normalizado internamente).
pub fn lanczos_real_tridiag<F>(v0: &[f64], max_iter: usize, mut matvec: F) -> (Vec<f64>, Vec<f64>, Vec<Vec<f64>>)
where
    F: FnMut(&[f64], &mut [f64]),
{
    let dim = v0.len();
    if dim == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let nrm0 = scaled_norm_f64(v0);
    if !nrm0.is_finite() || nrm0 <= 0.0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let Some(mut v0_unit) = crate::util::try_alloc_vec(dim, 0.0f64) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    for (dst, &x) in v0_unit.iter_mut().zip(v0) {
        *dst = x / nrm0;
    }
    if !v0_unit.iter().all(|x| x.is_finite()) {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let kmax = max_iter.min(dim).max(1);
    let mut vs: Vec<Vec<f64>> = Vec::new();
    let mut alphas: Vec<f64> = Vec::new();
    let mut betas: Vec<f64> = Vec::new();
    if vs.try_reserve_exact(kmax).is_err()
        || alphas.try_reserve_exact(kmax).is_err()
        || betas.try_reserve_exact(kmax).is_err()
    {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let Some(mut w) = crate::util::try_alloc_vec(dim, 0.0f64) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    vs.push(v0_unit);
    let mut op_scale = 0.0f64;
    for j in 0..kmax {
        w.fill(0.0);
        matvec(&vs[j], &mut w);
        let a: f64 = vs[j].iter().zip(&w).map(|(x, y)| x * y).sum();
        if !a.is_finite() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        op_scale = op_scale.max(a.abs());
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
        if !b.is_finite() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        op_scale = op_scale.max(b);
        let tol_b = if op_scale > 0.0 { 1e-12 * op_scale } else { 0.0 };
        if b <= tol_b || j + 1 == kmax {
            break;
        }
        betas.push(b);
        let Some(mut next_v) = crate::util::try_alloc_vec(dim, 0.0f64) else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        for (dst, &x) in next_v.iter_mut().zip(&w) {
            *dst = x / b;
        }
        vs.push(next_v);
    }
    (alphas, betas, vs)
}

/// Construye la tridiagonal de Krylov compleja hermítica (sin reinicio, DGKS 2-pasadas) a partir de `v0` (normalizado internamente).
pub fn lanczos_complex_tridiag<F>(v0: &[C], max_iter: usize, mut matvec: F) -> (Vec<f64>, Vec<f64>, Vec<Vec<C>>)
where
    F: FnMut(&[C], &mut [C]),
{
    let dim = v0.len();
    if dim == 0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let nrm0 = scaled_norm_c64(v0);
    if !nrm0.is_finite() || nrm0 <= 0.0 {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let Some(mut v0_unit) = crate::util::try_alloc_vec(dim, cz()) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    for (dst, &z) in v0_unit.iter_mut().zip(v0) {
        *dst = z / nrm0;
    }
    if !v0_unit.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let kmax = max_iter.min(dim).max(1);
    let mut vs: Vec<Vec<C>> = Vec::new();
    let mut alphas: Vec<f64> = Vec::new();
    let mut betas: Vec<f64> = Vec::new();
    if vs.try_reserve_exact(kmax).is_err()
        || alphas.try_reserve_exact(kmax).is_err()
        || betas.try_reserve_exact(kmax).is_err()
    {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let Some(mut w) = crate::util::try_alloc_vec(dim, cz()) else {
        return (Vec::new(), Vec::new(), Vec::new());
    };
    vs.push(v0_unit);
    let mut op_scale = 0.0f64;
    for j in 0..kmax {
        w.fill(cz());
        matvec(&vs[j], &mut w);
        let a: f64 = vs[j].iter().zip(&w).map(|(x, y)| x.re * y.re + x.im * y.im).sum();
        if !a.is_finite() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        op_scale = op_scale.max(a.abs());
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
        if !b.is_finite() {
            return (Vec::new(), Vec::new(), Vec::new());
        }
        op_scale = op_scale.max(b);
        let tol_b = if op_scale > 0.0 { 1e-12 * op_scale } else { 0.0 };
        if b <= tol_b || j + 1 == kmax {
            break;
        }
        betas.push(b);
        let Some(mut next_v) = crate::util::try_alloc_vec(dim, cz()) else {
            return (Vec::new(), Vec::new(), Vec::new());
        };
        for (dst, &z) in next_v.iter_mut().zip(&w) {
            *dst = z / b;
        }
        vs.push(next_v);
    }
    (alphas, betas, vs)
}
