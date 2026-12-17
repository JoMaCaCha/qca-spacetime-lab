//! Fase 20 — Integrador 2-site U(1)-TDVP en tiempo real con exponencial de Krylov adaptativa
//! (base plana reutilizable), velocidad del frente balístico y diagrama de fases BKT (J, v_B/v_A).

use super::exact_ed::Schwinger2fCouplings;
use super::u1_mps::{
    reset_buckets, run_u1_dmrg, schwinger_2f_exact_mpo, u1_apply_two_site_heff,
    u1_contract_two_site_into, u1_svd_split_two_site, u1_update_left_into, u1_update_right_into,
    validate_u1_mpo, U1Cmps, U1HeffScratch, U1Mpo, U1MpoSite, U1MpoTerm, U1Mps, U1MpsGen,
    U1TwoSiteCtx, PHYS_Q,
};
use crate::linalg::{diag_sym_tridiag, reorth_complex_dgks_flat};
use crate::research_io::lin_fit_r2;
use crate::spinor::cx;
use crate::sun::C;
use crate::util::par_map;

// ================================================================== 3. Fase 20: 2-site U(1)-TDVP en tiempo real + diagrama de fases BKT (J, v_B/v_A)

impl U1Cmps {
    pub fn from_real(r: &U1Mps) -> Self {
        U1MpsGen {
            l: r.l,
            q_bonds: r.q_bonds.clone(),
            tensors: r.tensors.iter().map(|v| v.iter().map(|&x| cx(x, 0.0)).collect()).collect(),
            center_s: r.center_s.clone(),
            bond_s: r.bond_s.clone(),
        }
    }
}

/// Workspace plano reutilizable para `krylov_expm_complex_into`, evitando reservas `Vec<Vec<C>>` por enlace en TDVP.
#[derive(Default)]
struct KrylovComplexWorkspace {
    vs: Vec<C>,
    w: Vec<C>,
    alphas: Vec<f64>,
    betas: Vec<f64>,
}

#[derive(Default)]
struct OneSiteScratch {
    valid1: Vec<(usize, usize, usize, usize)>,
    v0: Vec<C>,
    res: Vec<C>,
    le_by_wl_bl: Vec<Vec<(usize, C)>>,
    re_by_ar_wr: Vec<Vec<(usize, C)>>,
    w_ops: Vec<(usize, usize, usize, usize, f64)>,
    lt: Vec<C>,
    wt: Vec<C>,
    lt_active: Vec<Vec<usize>>,
    wt_active: Vec<Vec<usize>>,
    lt_mark: Vec<u32>,
    wt_mark: Vec<u32>,
    mark_gen: u32,
}

/// Workspace persistente con doble búfer para `tdvp_2site_step_ws` (A-9).
/// Elimina clonaciones profundas de `U1Cmps`/entornos y reinstanciación de scratch en cada paso temporal,
/// manteniendo atomicidad exacta mediante `swap` en el commit final.
pub(crate) struct TdvpWorkspace {
    mps_w: U1Cmps,
    l_w: Vec<Vec<C>>,
    r_w: Vec<Vec<C>>,
    s1_sc: OneSiteScratch,
    krylov_ws: KrylovComplexWorkspace,
    scratch: U1HeffScratch<C>,
    ctx: U1TwoSiteCtx<C>,
    sweep_order: Vec<(usize, bool)>,
    v0_two: Vec<C>,
    psi_next: Vec<C>,
}

impl Default for TdvpWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl TdvpWorkspace {
    pub(crate) fn new() -> Self {
        TdvpWorkspace {
            mps_w: U1MpsGen {
                l: 0,
                q_bonds: Vec::new(),
                tensors: Vec::new(),
                center_s: Vec::new(),
                bond_s: Vec::new(),
            },
            l_w: Vec::new(),
            r_w: Vec::new(),
            s1_sc: OneSiteScratch::default(),
            krylov_ws: KrylovComplexWorkspace::default(),
            scratch: U1HeffScratch::new(),
            ctx: U1TwoSiteCtx::new(),
            sweep_order: Vec::new(),
            v0_two: Vec::new(),
            psi_next: Vec::new(),
        }
    }
}

fn copy_vec_slice_into<T: Copy>(src: &[Vec<T>], dst: &mut Vec<Vec<T>>) {
    if dst.len() < src.len() {
        dst.resize_with(src.len(), Vec::new);
    } else {
        dst.truncate(src.len());
    }
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        d.clear();
        d.extend_from_slice(s);
    }
}

fn copy_u1cmps_into(src: &U1Cmps, dst: &mut U1Cmps) {
    dst.l = src.l;
    copy_vec_slice_into(&src.q_bonds, &mut dst.q_bonds);
    copy_vec_slice_into(&src.tensors, &mut dst.tensors);
    dst.center_s.clear();
    dst.center_s.extend_from_slice(&src.center_s);
    copy_vec_slice_into(&src.bond_s, &mut dst.bond_s);
}

/// Exponencial de Krylov compleja adaptativa `exp(−i τ H) v` mediante Lanczos hermítico con
/// doble pasada DGKS, base contigua reutilizable y control de error a posteriori de Saad / Hochbruck–Lubich:
///   `err ≈ |β_m · τ · [exp(−i τ T_m) e_1]_{m-1}|`.
/// Comienza en `k_min` (p. ej. 10), amplía la base hasta `k_max` (hasta 28) si el residuo supera
/// `tol = 1e-10` y subdivide `τ` en medios pasos (hasta 6 niveles) si el espectro sigue siendo rígido.
/// Propaga `NaN` explícitamente ante entradas o autovalores no finitos.
fn krylov_expm_complex_into<F>(
    v0: &[C],
    tau: f64,
    k_min: usize,
    ws: &mut KrylovComplexWorkspace,
    out: &mut Vec<C>,
    mut matvec: F,
)
where
    F: FnMut(&[C], &mut [C]),
{
    fn eval_tridiag_expm(alphas: &[f64], betas: &[f64], tau: f64) -> Option<Vec<C>> {
        let m = alphas.len();
        if m == 0 || !alphas.iter().all(|v| v.is_finite()) || !betas.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (evals, vecs) = diag_sym_tridiag(alphas, betas);
        if evals.len() != m || vecs.len() != m || !evals.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut coeffs = vec![cx(0.0, 0.0); m];
        for r in 0..m {
            let er = evals[r];
            let v0r = vecs[r][0];
            if !v0r.is_finite() {
                return None;
            }
            let ph = C::from_polar(1.0, -tau * er) * v0r;
            if !(ph.re.is_finite() && ph.im.is_finite()) {
                return None;
            }
            for (k, ck) in coeffs.iter_mut().enumerate() {
                *ck += ph * vecs[r][k];
            }
        }
        if coeffs.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            Some(coeffs)
        } else {
            None
        }
    }

    #[inline]
    fn fill_nan_or_clear(out: &mut Vec<C>, n: usize) {
        out.clear();
        if crate::util::try_resize_vec(out, n, cx(f64::NAN, f64::NAN)) {
            out.truncate(n);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_step<F: FnMut(&[C], &mut [C])>(
        v0: &[C],
        tau: f64,
        k_min: usize,
        k_max: usize,
        tol: f64,
        depth: usize,
        ws: &mut KrylovComplexWorkspace,
        out: &mut Vec<C>,
        matvec: &mut F,
    ) {
        let n = v0.len();
        out.clear();
        if n == 0 {
            return;
        }
        if !tau.is_finite() {
            fill_nan_or_clear(out, n);
            return;
        }
        if tau == 0.0 {
            if out.try_reserve_exact(n).is_ok() {
                out.extend_from_slice(v0);
            }
            return;
        }
        let norm0 = crate::util::scaled_norm_c64(v0);
        if !norm0.is_finite() {
            fill_nan_or_clear(out, n);
            return;
        }
        if norm0 == 0.0 {
            if crate::util::try_resize_vec(out, n, cx(0.0, 0.0)) {
                out.truncate(n);
            }
            return;
        }
        let k_limit = k_max.min(n).max(1);
        let k_check0 = k_min.min(k_limit).max(1);
        let Some(vs_cap) = k_limit.checked_mul(n) else {
            fill_nan_or_clear(out, n);
            return;
        };
        if !crate::util::try_resize_vec(&mut ws.vs, vs_cap, cx(0.0, 0.0))
            || !crate::util::try_resize_vec(&mut ws.w, n, cx(0.0, 0.0))
        {
            fill_nan_or_clear(out, n);
            return;
        }
        ws.w.truncate(n);
        ws.alphas.clear();
        ws.betas.clear();

        for (dst, &z) in ws.vs[..n].iter_mut().zip(v0) {
            *dst = z / norm0;
        }
        let mut n_basis = 1usize;
        let mut converged_coeffs: Option<Vec<C>> = None;
        let mut last_err = f64::INFINITY;
        let mut op_scale = 0.0f64;

        for j in 0..k_limit {
            ws.w.fill(cx(0.0, 0.0));
            let vj_off = j * n;
            matvec(&ws.vs[vj_off..vj_off + n], &mut ws.w);
            if !ws.w.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
                fill_nan_or_clear(out, n);
                return;
            }
            let a: f64 = ws.vs[vj_off..vj_off + n]
                .iter()
                .zip(&ws.w)
                .map(|(x, y)| x.re * y.re + x.im * y.im)
                .sum();
            if !a.is_finite() {
                fill_nan_or_clear(out, n);
                return;
            }
            ws.alphas.push(a);
            for (wi, &vi) in ws.w.iter_mut().zip(&ws.vs[vj_off..vj_off + n]) {
                *wi -= vi * a;
            }
            if j > 0 {
                let bp = ws.betas[j - 1];
                let vp_off = (j - 1) * n;
                for (wi, &vi) in ws.w.iter_mut().zip(&ws.vs[vp_off..vp_off + n]) {
                    *wi -= vi * bp;
                }
            }
            let b = reorth_complex_dgks_flat(&mut ws.w, &ws.vs, n, n_basis);
            if !b.is_finite() {
                fill_nan_or_clear(out, n);
                return;
            }
            op_scale = op_scale.max(a.abs()).max(b);
            let m = ws.alphas.len();
            let invariant = b <= 1e-12 * op_scale.max(1e-30) || m == n;
            let at_check = invariant || m == k_limit || (m >= k_check0 && (m - k_check0).is_multiple_of(4));
            if at_check {
                let Some(coeffs) = eval_tridiag_expm(&ws.alphas, &ws.betas, tau) else {
                    fill_nan_or_clear(out, n);
                    return;
                };
                if invariant {
                    last_err = 0.0;
                    converged_coeffs = Some(coeffs);
                    break;
                }
                let tail = coeffs[m - 1].norm();
                last_err = b * tau.abs() * tail;
                if last_err <= tol {
                    converged_coeffs = Some(coeffs);
                    break;
                }
                if m == k_limit {
                    converged_coeffs = Some(coeffs);
                    break;
                }
            }
            ws.betas.push(b);
            let next_off = n_basis * n;
            for (dst, &z) in ws.vs[next_off..next_off + n].iter_mut().zip(&ws.w) {
                *dst = z / b;
            }
            n_basis += 1;
        }

        // Si el error a posteriori en `k_limit` sigue superando `tol`, subdividimos τ → τ/2
        if last_err > tol && depth < 6 {
            let mut mid = Vec::new();
            if mid.try_reserve_exact(n).is_err() {
                fill_nan_or_clear(out, n);
                return;
            }
            run_step(v0, 0.5 * tau, k_min, k_max, 0.5 * tol, depth + 1, ws, &mut mid, matvec);
            if mid.len() != n {
                fill_nan_or_clear(out, n);
                return;
            }
            run_step(&mid, 0.5 * tau, k_min, k_max, 0.5 * tol, depth + 1, ws, out, matvec);
            return;
        }
        if !last_err.is_finite() || last_err > tol {
            fill_nan_or_clear(out, n);
            return;
        }

        let Some(coeffs) = converged_coeffs else {
            fill_nan_or_clear(out, n);
            return;
        };
        if !crate::util::try_resize_vec(out, n, cx(0.0, 0.0)) {
            out.clear();
            return;
        }
        out.truncate(n);
        for (k, &ck) in coeffs.iter().enumerate().take(n_basis) {
            let scale = ck * norm0;
            let vk = &ws.vs[k * n..(k + 1) * n];
            for (oi, &vi) in out.iter_mut().zip(vk) {
                *oi += vi * scale;
            }
        }
    }

    run_step(v0, tau, k_min.max(2), k_min.max(28), 1e-10, 0, ws, out, &mut matvec);
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn krylov_expm_complex<F>(v0: &[C], tau: f64, k_min: usize, matvec: F) -> Vec<C>
where
    F: FnMut(&[C], &mut [C]),
{
    let mut ws = KrylovComplexWorkspace::default();
    let mut out = Vec::with_capacity(v0.len());
    krylov_expm_complex_into(v0, tau, k_min, &mut ws, &mut out, matvec);
    out
}

/// Un paso completo simétrico de 2.º orden del integrador **2-site U(1)-TDVP** (Haegeman et al., PRB 2016)
/// sobre el MPO exacto `mpo` (ida derecha con Δt/2 + vuelta izquierda con Δt/2).
/// Si `|dt| > 0.5`, subdivide automáticamente en subpasos de `|dt_sub| <= 0.5` para mantener la
/// convergencia de Krylov adaptativo (`k ∈ [k_min, 28]`). Conserva carga U(1), norma y energía ⟨ψ|H|ψ⟩.
/// Devuelve `true` si el paso completó todos los subpasos con estados finitos y `false` si se abortó
/// por entrada malformada, sector U(1) vacío o divergencia no finita en Krylov.
pub fn tdvp_2site_step(
    mps: &mut U1Cmps,
    mpo: &U1Mpo,
    l_env: &mut [Vec<C>],
    r_env: &mut [Vec<C>],
    dt: f64,
    chi_max: usize,
) -> bool {
    let mut ws = TdvpWorkspace::new();
    tdvp_2site_step_ws(mps, mpo, l_env, r_env, dt, chi_max, &mut ws)
}

/// Estima la huella total de memoria (bytes) de `tdvp_2site_step_ws` usando `eff_chi = max(chi_max, max_input_bond)`:
/// entornos doblemente bufereados (`4·L·D_w·χ²`), `U1HeffScratch` (`(3·D_w + 1)·4·χ²`), `OneSiteScratch`
/// (`4·D_w·χ²·(C+u32)`), marcas de `U1TwoSiteCtx` (`12·D_w·χ²·u32`) y `KrylovComplexWorkspace` (`29·4·χ²`).
pub(crate) fn estimate_u1_tdvp_bytes(l: usize, max_dw: usize, eff_chi: usize) -> Option<usize> {
    let chi2 = eff_chi.checked_mul(eff_chi)?;
    let c_sz = std::mem::size_of::<C>();
    let u32_sz = std::mem::size_of::<u32>();
    let env_bytes = l
        .checked_mul(4)?
        .checked_mul(max_dw)?
        .checked_mul(chi2)?
        .checked_mul(c_sz)?;
    let scratch_bytes = max_dw
        .checked_mul(3)?
        .checked_add(1)?
        .checked_mul(4)?
        .checked_mul(chi2)?
        .checked_mul(c_sz)?;
    let s1_bytes = max_dw
        .checked_mul(4)?
        .checked_mul(chi2)?
        .checked_mul(c_sz.checked_add(u32_sz)?)?;
    let ctx_bytes = max_dw
        .checked_mul(12)?
        .checked_mul(chi2)?
        .checked_mul(u32_sz)?;
    let krylov_bytes = 29usize
        .checked_mul(4)?
        .checked_mul(chi2)?
        .checked_mul(c_sz)?;
    env_bytes
        .checked_add(scratch_bytes)?
        .checked_add(s1_bytes)?
        .checked_add(ctx_bytes)?
        .checked_add(krylov_bytes)
}

/// Variante reutilizable de `tdvp_2site_step` con `TdvpWorkspace` persistente (cero clonaciones
/// en régimen estacionario y commit atómico vía `swap`).
pub(crate) fn tdvp_2site_step_ws(
    mps: &mut U1Cmps,
    mpo: &U1Mpo,
    l_env: &mut [Vec<C>],
    r_env: &mut [Vec<C>],
    dt: f64,
    chi_max: usize,
    ws: &mut TdvpWorkspace,
) -> bool {
    let l = mps.l;
    if l < 2
        || chi_max == 0
        || !dt.is_finite()
        || !validate_u1_mpo(mpo)
        || mpo.sites.len() != l
        || mps.q_bonds.len() != l + 1
        || mps.tensors.len() != l
        || mps.q_bonds[0].len() != 1
        || mps.q_bonds[l].len() != 1
        || l_env.len() <= l
        || r_env.len() <= l
        || l_env[0].len() != 1
        || r_env[l].len() != 1
    {
        return false;
    }
    for i in 0..l {
        let dl = mps.q_bonds[i].len();
        let dr = mps.q_bonds[i + 1].len();
        let Some(expected_t) = 2usize.checked_mul(dl).and_then(|v| v.checked_mul(dr)) else {
            return false;
        };
        if dl == 0 || dr == 0 || mps.tensors[i].len() != expected_t {
            return false;
        }
        let Some(expected_r) = dr
            .checked_mul(mpo.sites[i].dr)
            .and_then(|v| v.checked_mul(dr))
        else {
            return false;
        };
        if r_env[i + 1].len() < expected_r {
            return false;
        }
    }
    if dt.abs() > 10.0 {
        return false;
    }
    if dt == 0.0 {
        return true;
    }
    let chi_max = chi_max.clamp(1, 256);
    let max_in_chi = mps.q_bonds.iter().map(Vec::len).max().unwrap_or(1);
    let eff_chi = chi_max.max(max_in_chi);
    let max_dw = mpo.sites.iter().map(|s| s.dl.max(s.dr)).max().unwrap_or(1);
    #[cfg(target_arch = "wasm32")]
    let max_total_env_bytes: usize = 128 * 1024 * 1024;
    #[cfg(not(target_arch = "wasm32"))]
    let max_total_env_bytes: usize = 1024 * 1024 * 1024;
    let env_budget_ok =
        estimate_u1_tdvp_bytes(l, max_dw, eff_chi).is_some_and(|b| b <= max_total_env_bytes);
    if !env_budget_ok {
        return false;
    }
    let n_sub = if dt.abs() > 0.5 { (dt.abs() / 0.5).ceil() as usize } else { 1 };
    let half_dt = 0.5 * (dt / n_sub as f64);

    // Doble búfer persistente para garantizar atomicidad: el barrido LR solo lee `l_env[0]`
    // y sobrescribe `l_w[1..l]`, evitando copiar `l_env[1..=l]` en cada paso temporal.
    copy_u1cmps_into(mps, &mut ws.mps_w);
    if ws.l_w.len() <= l {
        ws.l_w.resize_with(l + 1, Vec::new);
    }
    ws.l_w[0].clear();
    ws.l_w[0].extend_from_slice(&l_env[0]);
    copy_vec_slice_into(&r_env[..=l], &mut ws.r_w);

    let TdvpWorkspace {
        mps_w,
        l_w,
        r_w,
        s1_sc,
        krylov_ws,
        scratch,
        ctx,
        sweep_order,
        v0_two,
        psi_next,
    } = ws;

    #[allow(clippy::too_many_arguments)]
    let evolve_1site_back = |site_t: &mut [C],
                             dl: usize,
                             dr: usize,
                             ql: &[i32],
                             qr: &[i32],
                             le: &[C],
                             re: &[C],
                             w: &U1MpoSite,
                             sc1: &mut OneSiteScratch,
                             kws: &mut KrylovComplexWorkspace|
     -> bool {
        sc1.valid1.clear();
        for (s, &pq) in PHYS_Q.iter().enumerate() {
            for (a, &qla) in ql.iter().enumerate() {
                let Some(qa) = qla.checked_add(pq) else {
                    continue;
                };
                for (b, &qrb) in qr.iter().enumerate() {
                    if qa == qrb {
                        let idx = (s * dl + a) * dr + b;
                        sc1.valid1.push((s, a, b, idx));
                    }
                }
            }
        }
        if sc1.valid1.is_empty() {
            return false;
        }
        sc1.v0.clear();
        sc1.v0.extend(sc1.valid1.iter().map(|&(_, _, _, idx)| site_t[idx]));
        reset_buckets(&mut sc1.le_by_wl_bl, w.dl * dl);
        for w_l in 0..w.dl {
            for al in 0..dl {
                let l_off = (al * w.dl + w_l) * dl;
                for bl in 0..dl {
                    let lv = le[l_off + bl];
                    if lv.re != 0.0 || lv.im != 0.0 {
                        sc1.le_by_wl_bl[w_l * dl + bl].push((al, lv));
                    }
                }
            }
        }
        reset_buckets(&mut sc1.re_by_ar_wr, dr * w.dr);
        for ar in 0..dr {
            for w_r in 0..w.dr {
                let r_off = (ar * w.dr + w_r) * dr;
                let dst = &mut sc1.re_by_ar_wr[ar * w.dr + w_r];
                for br in 0..dr {
                    let rv = re[r_off + br];
                    if rv.re != 0.0 || rv.im != 0.0 {
                        dst.push((br, rv));
                    }
                }
            }
        }
        sc1.w_ops.clear();
        for t in &w.terms {
            for s2 in 0..2 {
                for s1 in 0..2 {
                    let c = t.c * t.op[s2][s1];
                    if c != 0.0 {
                        sc1.w_ops.push((t.l, t.r, s2, s1, c));
                    }
                }
            }
        }
        let Some(stride) = dl.checked_mul(dr) else {
            return false;
        };
        let Some(lt_len) = w.dl.checked_mul(2).and_then(|v| v.checked_mul(stride)) else {
            return false;
        };
        let Some(wt_len) = w.dr.checked_mul(2).and_then(|v| v.checked_mul(stride)) else {
            return false;
        };
        if !crate::util::try_resize_vec(&mut sc1.lt, lt_len, cx(0.0, 0.0))
            || !crate::util::try_resize_vec(&mut sc1.wt, wt_len, cx(0.0, 0.0))
            || !crate::util::try_resize_vec(&mut sc1.lt_mark, lt_len, 0)
            || !crate::util::try_resize_vec(&mut sc1.wt_mark, wt_len, 0)
        {
            return false;
        }
        sc1.lt[..lt_len].fill(cx(0.0, 0.0));
        sc1.wt[..wt_len].fill(cx(0.0, 0.0));
        if sc1.mark_gen == u32::MAX {
            sc1.lt_mark.fill(0);
            sc1.wt_mark.fill(0);
            sc1.mark_gen = 0;
        }
        sc1.mark_gen += 1;
        let gen = sc1.mark_gen;
        reset_buckets(&mut sc1.lt_active, w.dl * 2);
        for &(s1, bl, br, _) in &sc1.valid1 {
            for w_l in 0..w.dl {
                let l_list = &sc1.le_by_wl_bl[w_l * dl + bl];
                if l_list.is_empty() {
                    continue;
                }
                let chan = w_l * 2 + s1;
                let base = chan * stride;
                let dst = &mut sc1.lt_active[chan];
                for &(al, _) in l_list {
                    let idx = al * dr + br;
                    if sc1.lt_mark[base + idx] != gen {
                        sc1.lt_mark[base + idx] = gen;
                        dst.push(idx);
                    }
                }
            }
        }
        reset_buckets(&mut sc1.wt_active, w.dr * 2);
        for &(tl, tr, s2, s1, _) in &sc1.w_ops {
            let src_idxs = &sc1.lt_active[tl * 2 + s1];
            if src_idxs.is_empty() {
                continue;
            }
            let chan_r = tr * 2 + s2;
            let base_r = chan_r * stride;
            let dst = &mut sc1.wt_active[chan_r];
            for &idx in src_idxs {
                if sc1.wt_mark[base_r + idx] != gen {
                    sc1.wt_mark[base_r + idx] = gen;
                    dst.push(idx);
                }
            }
        }
        let valid1 = &sc1.valid1;
        let le_by_wl_bl = &sc1.le_by_wl_bl;
        let re_by_ar_wr = &sc1.re_by_ar_wr;
        let w_ops = &sc1.w_ops;
        let lt_active = &sc1.lt_active;
        let wt_active = &sc1.wt_active;
        let lt = &mut sc1.lt[..lt_len];
        let wt = &mut sc1.wt[..wt_len];
        krylov_expm_complex_into(&sc1.v0, -half_dt, 10, kws, &mut sc1.res, |x, y| {
            for (k, &(s1, bl, br, _)) in valid1.iter().enumerate() {
                let xk = x[k];
                if xk.re == 0.0 && xk.im == 0.0 {
                    continue;
                }
                for w_l in 0..w.dl {
                    let l_list = &le_by_wl_bl[w_l * dl + bl];
                    if l_list.is_empty() {
                        continue;
                    }
                    let base = (w_l * 2 + s1) * stride + br;
                    for &(al, lv) in l_list {
                        lt[base + al * dr] += lv * xk;
                    }
                }
            }
            for &(tl, tr, s2, s1, c) in w_ops {
                let idxs = &lt_active[tl * 2 + s1];
                if idxs.is_empty() {
                    continue;
                }
                let src = (tl * 2 + s1) * stride;
                let dst = (tr * 2 + s2) * stride;
                for &idx in idxs {
                    wt[dst + idx] += lt[src + idx] * c;
                }
            }
            for (k, &(s2, al, ar, _)) in valid1.iter().enumerate() {
                let mut s = cx(0.0, 0.0);
                for w_r in 0..w.dr {
                    let r_list = &re_by_ar_wr[ar * w.dr + w_r];
                    if r_list.is_empty() {
                        continue;
                    }
                    let src = ((w_r * 2 + s2) * dl + al) * dr;
                    for &(br, rv) in r_list {
                        s += wt[src + br] * rv;
                    }
                }
                y[k] = s;
            }
            for (chan, idxs) in lt_active.iter().enumerate() {
                let base = chan * stride;
                for &idx in idxs {
                    lt[base + idx] = cx(0.0, 0.0);
                }
            }
            for (chan, idxs) in wt_active.iter().enumerate() {
                let base = chan * stride;
                for &idx in idxs {
                    wt[base + idx] = cx(0.0, 0.0);
                }
            }
        });
        if sc1.res.len() != sc1.v0.len() || !sc1.res.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            return false;
        }
        site_t.fill(cx(0.0, 0.0));
        for (k, &(_, _, _, idx)) in sc1.valid1.iter().enumerate() {
            site_t[idx] = sc1.res[k];
        }
        true
    };

    sweep_order.clear();
    sweep_order.extend((0..(l - 1)).map(|i| (i, true)));
    sweep_order.extend((0..(l - 1)).rev().map(|i| (i, false)));

    for _ in 0..n_sub {
        for &(i, going_right) in sweep_order.iter() {
            let dl = mps_w.q_bonds[i].len();
            let dm = mps_w.q_bonds[i + 1].len();
            let dr = mps_w.q_bonds[i + 2].len();
            let n_val = ctx.prepare(
                &mps_w.q_bonds[i],
                &mps_w.q_bonds[i + 2],
                &l_w[i],
                &r_w[i + 2],
                &mpo.sites[i],
                &mpo.sites[i + 1],
            );
            if n_val == 0 {
                return false;
            }
            u1_contract_two_site_into(&mps_w.tensors[i], &mps_w.tensors[i + 1], dl, dm, dr, &ctx.valid, v0_two);
            krylov_expm_complex_into(v0_two, half_dt, 10, krylov_ws, psi_next, |x, y| {
                u1_apply_two_site_heff(ctx, x, y, scratch);
            });
            if psi_next.len() != v0_two.len() || !psi_next.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
                return false;
            }
            let Some((new_q, new_a, new_b, s_vec)) = u1_svd_split_two_site(
                &mps_w.q_bonds[i],
                &mps_w.q_bonds[i + 2],
                &ctx.valid,
                psi_next,
                chi_max,
                going_right,
                scratch,
            ) else {
                return false;
            };
            let k_new = new_q.len();
            mps_w.q_bonds[i + 1] = new_q;
            mps_w.tensors[i] = new_a;
            mps_w.tensors[i + 1] = new_b;
            if !going_right && i == 0 {
                if 1 < mps_w.bond_s.len() {
                    mps_w.bond_s[1].clear();
                    mps_w.bond_s[1].extend_from_slice(&s_vec);
                }
                if l / 2 == 1 {
                    mps_w.center_s = s_vec;
                }
            }

            if going_right {
                let (left_part, right_part) = l_w.split_at_mut(i + 1);
                u1_update_left_into(&left_part[i], &mps_w.tensors[i], dl, k_new, &mpo.sites[i], scratch, &mut right_part[0]);
                if i + 2 < l
                    && !evolve_1site_back(
                        &mut mps_w.tensors[i + 1],
                        k_new,
                        dr,
                        &mps_w.q_bonds[i + 1],
                        &mps_w.q_bonds[i + 2],
                        &l_w[i + 1],
                        &r_w[i + 2],
                        &mpo.sites[i + 1],
                        s1_sc,
                        krylov_ws,
                    )
                {
                    return false;
                }
            } else {
                let (left_part, right_part) = r_w.split_at_mut(i + 2);
                u1_update_right_into(&right_part[0], &mps_w.tensors[i + 1], k_new, dr, &mpo.sites[i + 1], scratch, &mut left_part[i + 1]);
                if i > 0
                    && !evolve_1site_back(
                        &mut mps_w.tensors[i],
                        dl,
                        k_new,
                        &mps_w.q_bonds[i],
                        &mps_w.q_bonds[i + 1],
                        &l_w[i],
                        &r_w[i + 1],
                        &mpo.sites[i],
                        s1_sc,
                        krylov_ws,
                    )
                {
                    return false;
                }
            }
        }
    }
    // Refrescar `r_w[0]` desde `r_w[1]` y el tensor final en el sitio 0 para que `r_env[0]`
    // contenga la energía variacional actualizada ⟨ψ(t+dt)|H|ψ(t+dt)⟩ en lugar del valor en t = 0.
    {
        let (left_part, right_part) = r_w.split_at_mut(1);
        u1_update_right_into(
            &right_part[0],
            &mps_w.tensors[0],
            1,
            mps_w.q_bonds[1].len(),
            &mpo.sites[0],
            scratch,
            &mut left_part[0],
        );
    }
    // Solo el enlace 1 (último corte del barrido RL sin `evolve_1site_back` posterior) conserva
    // el espectro de Schmidt exacto del estado final; los enlaces >= 2 (y `center_s` si l/2 >= 2)
    // se limpian para no exponer espectros obsoletos de mitad de barrido (llamar `right_canonicalize()`).
    for bs in mps_w.bond_s.iter_mut().skip(2) {
        bs.clear();
    }
    if l / 2 >= 2 {
        mps_w.center_s.clear();
    }
    std::mem::swap(mps, mps_w);
    l_env[..l].swap_with_slice(&mut l_w[..l]);
    r_env[..=l].swap_with_slice(&mut r_w[..=l]);
    true
}

/// Mide en tiempo real (mediante 2-site U(1)-TDVP sobre un MPS de `n_rungs` peldaños, L = 2·n_rungs sitios)
/// la velocidad del frente de onda balístico v_LC = d(r_rms)/dt de una excitación local de densidad creada
/// en la especie `leg` (0 = A, 1 = B) en el centro de la cadena!
fn measure_tdvp_front_speed(
    n_rungs: usize,
    c: Schwinger2fCouplings,
    leg: usize,
    chi: usize,
    n_steps: usize,
    dt: f64,
) -> (f64, f64) {
    let mpo = schwinger_2f_exact_mpo(n_rungs, c.v_a, c.v_b, c.j_gauge);
    let (e_gs, gs_real) = run_u1_dmrg(&mpo, chi, 5);
    if !e_gs.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    let mut gs_c = U1Cmps::from_real(&gs_real);
    let occ0 = gs_c.local_occupations_right_canonical();
    if occ0.len() < 2 * n_rungs || occ0.iter().any(|v| !v.is_finite()) {
        return (f64::NAN, f64::NAN);
    }

    // Proyección estrictamente local de ocupación n_{leg, center} |GS⟩ / ‖·‖:
    // - conserva EXACTAMENTE U(1)_A × U(1)_B (n es diagonal en la base de ocupación!);
    // - en t = 0 el exceso positivo δn_r^+(0) = max(0, ⟨n_r⟩ − ⟨n_r⟩_0) se concentra 100 % en r = center
    //   (r_rms^+(0) = 0 exacto, sin meseta discreta 1/√2!);
    // - en J = 0 lanza una partícula libre en la especie `leg` a velocidad exacta v_A o v_B;
    // - en J = 0,50 (vacío confinado), proyectar n_A = 1 o n_B = 1 excita el MISMO mesón neutro confinado
    //   que propaga el frente de luz de AMBAS especies a la misma velocidad infrarroja v_A^LC ≈ v_B^LC!
    let center = n_rungs / 2;
    let target_site = 2 * center + leg;
    let dl = gs_c.q_bonds[target_site].len();
    let dr = gs_c.q_bonds[target_site + 1].len();
    for a in 0..dl {
        for b in 0..dr {
            // s = 0 es ocupado (n = 1), s = 1 es vacío (n = 0) ⇒ anulamos s = 1!
            gs_c.tensors[target_site][dl * dr + a * dr + b] = cx(0.0, 0.0);
        }
    }
    let norm0 = gs_c.right_canonicalize();
    if !norm0.is_finite()
        || norm0 <= 0.0
        || gs_c.tensors.iter().any(|t| t.iter().any(|z| !z.re.is_finite() || !z.im.is_finite()))
    {
        return (f64::NAN, f64::NAN);
    }

    let l = gs_c.l;
    let mut l_env = vec![Vec::new(); l + 1];
    let mut r_env = vec![Vec::new(); l + 1];
    l_env[0] = vec![cx(1.0, 0.0)];
    r_env[l] = vec![cx(1.0, 0.0)];
    let mut env_scratch = U1HeffScratch::<C>::new();
    for i in (0..l).rev() {
        let dli = gs_c.q_bonds[i].len();
        let dri = gs_c.q_bonds[i + 1].len();
        let (left_part, right_part) = r_env.split_at_mut(i + 1);
        u1_update_right_into(&right_part[0], &gs_c.tensors[i], dli, dri, &mpo.sites[i], &mut env_scratch, &mut left_part[i]);
    }
    // Energía inicial del estado excitado (reutiliza r_env[0] recién contraído arriba)
    let e_init = r_env[0][0].re;
    if !e_init.is_finite() {
        return (f64::NAN, f64::NAN);
    }

    let mut ts = Vec::with_capacity(n_steps + 1);
    let mut r_rms = Vec::with_capacity(n_steps + 1);
    ts.push(0.0);
    r_rms.push(0.0);
    let mut tdvp_ws = TdvpWorkspace::new();
    for st in 1..=n_steps {
        if !tdvp_2site_step_ws(&mut gs_c, &mpo, &mut l_env, &mut r_env, dt, chi, &mut tdvp_ws) {
            return (f64::NAN, f64::NAN);
        }
        let occ = gs_c.local_occupations_right_canonical();
        if occ.len() < 2 * n_rungs || occ.iter().any(|v| !v.is_finite()) {
            return (f64::NAN, f64::NAN);
        }
        // Exceso positivo de densidad en cada peldaño (aísla el paquete balístico +0,5·J_d(v t)² sin hueco estático!)
        let mut w_sum = 0.0;
        let mut r2_sum = 0.0;
        for r in 0..n_rungs {
            let dn = (occ[2 * r] - occ0[2 * r]).max(0.0) + (occ[2 * r + 1] - occ0[2 * r + 1]).max(0.0);
            let dx = (r as f64 - center as f64).abs();
            w_sum += dn;
            r2_sum += dn * dx * dx;
        }
        ts.push(st as f64 * dt);
        r_rms.push((r2_sum / w_sum.max(1e-12)).sqrt());
    }
    let mut e_fin_buf = Vec::with_capacity(1);
    u1_update_right_into(&r_env[1], &gs_c.tensors[0], 1, gs_c.q_bonds[1].len(), &mpo.sites[0], &mut env_scratch, &mut e_fin_buf);
    let e_fin = e_fin_buf[0].re;
    let e_drift = ((e_fin - e_init) / e_init.abs().max(1.0)).abs();
    // Velocidad balística efectiva: √2 · pendiente de r_rms^+(t) (identidad exacta Σ d² J_d(vt)² = ½ v² t²!)
    let (_, slope, _) = lin_fit_r2(&ts, &r_rms);
    (2.0f64.sqrt() * slope, e_drift)
}

/// Campo de anclaje mínimo en los bordes (peldaño 0: doblón, último peldaño: holón) que rompe
/// exclusivamente la degeneración Z₂ de estado gato en la fase de Néel con brecha (evitando saltos
/// espurios ±ln 2 en S_vN(N_r)) sin alterar el escalado crítico de volumen c = 1 en Δ_ef = 1.
fn pin_bkt_edges(mpo: &mut U1Mpo, h_pin: f64) {
    let l = mpo.sites.len();
    if l < 4 || h_pin == 0.0 {
        return;
    }
    let sz = [[1.0, 0.0], [0.0, -1.0]];
    // Rung 0 (sitios 0, 1): −h_pin·σ^z favorece ocupación (1, 1)
    mpo.sites[0].terms.push(U1MpoTerm { l: 0, r: 6, op: sz, c: -h_pin });
    mpo.sites[1].terms.push(U1MpoTerm { l: 0, r: 6, op: sz, c: -h_pin });
    // Último rung (sitios L-2, L-1): +h_pin·σ^z favorece vacío (0, 0), compatible con llenado mitad
    mpo.sites[l - 2].terms.push(U1MpoTerm { l: 0, r: 6, op: sz, c: h_pin });
    mpo.sites[l - 1].terms.push(U1MpoTerm { l: 0, r: 0, op: sz, c: h_pin });
}

/// Fase 20 (Vía C — 2-site U(1)-TDVP en tiempo real en L = 24–32 sitios + diagrama de fases BKT):
/// 1. Valida el integrador 2-site U(1)-TDVP en cadena de `nr_tdvp` peldaños (12 en WASM ⇒ L = 24,
///    16 en nativo ⇒ L = 32 sitios, espacio de Hilbert 2³² ≈ 4,3×10⁹!) midiendo en tiempo real
///    la velocidad del frente balístico de A vs B en J = 0 (conos de luz separados v_A ≠ v_B) frente
///    a J = 0,50 (ambas especies se acoplan al MISMO cono de luz infrarrojo con energía conservada!).
/// 2. Mapea el diagrama de fases (J, v_B/v_A) de la brecha BKT inducida por asimetría de velocidades
///    Δ_ef = (v_A² + v_B²)/(2 v_A v_B) en N_r = 16 → 24 midiendo el correlador de Néel alternado
///    C_Néel(d = 4) y la pendiente efectiva de entropía c_eff(16 → 24) en 6 puntos:
///    v_B/v_A ∈ {1,00; 0,45; 0,25} × J ∈ {1,0; 2,5}.
pub fn run_via_c_tdvp_and_bkt_diagram(nr_tdvp: usize, chi_tdvp: usize) -> Vec<f64> {
    let nr = (nr_tdvp / 2 * 2).clamp(10, 18);
    let chi = chi_tdvp.clamp(24, 48);
    let dt = 0.25f64;
    let n_steps = 12usize; // T = 3,0: frente balístico limpio sin rebote en bordes

    // 1. 4 corridas TDVP en paralelo: (J=0, leg A), (J=0, leg B), (J=0.50, leg A), (J=0.50, leg B)
    let tdvp_jobs = [(0.0f64, 0usize), (0.0, 1), (0.50, 0), (0.50, 1)];
    let tdvp_res: Vec<(f64, f64)> = par_map(&tdvp_jobs, |&(jg, leg)| {
        measure_tdvp_front_speed(nr, Schwinger2fCouplings { v_a: 1.0, v_b: 0.45, j_gauge: jg }, leg, chi, n_steps, dt)
    });

    let (va_j0, ed0) = tdvp_res[0];
    let (vb_j0, ed1) = tdvp_res[1];
    let (va_jc, ed2) = tdvp_res[2];
    let (vb_jc, ed3) = tdvp_res[3];
    let mis_j0 = (va_j0 - vb_j0).abs() / crate::util::max_propagating_nan(0.5 * (va_j0 + vb_j0), 1e-9);
    let mis_jc = (va_jc - vb_jc).abs() / crate::util::max_propagating_nan(0.5 * (va_jc + vb_jc), 1e-9);
    let max_e_drift = crate::util::max_propagating_nan(
        crate::util::max_propagating_nan(ed0, ed1),
        crate::util::max_propagating_nan(ed2, ed3),
    );

    // 2. Diagrama de fases (J, v_B/v_A) de la brecha BKT de Néel en N_r = 16 → 24
    let bkt_pts: [(f64, f64); 6] = [
        (1.00, 1.00), // Δ_ef = 1,000, J = 1,0
        (1.00, 2.50), // Δ_ef = 1,000, J = 2,5 (control crítico c = 1)
        (0.45, 1.00), // Δ_ef = 1,336, J = 1,0
        (0.45, 2.50), // Δ_ef = 1,336, J = 2,5
        (0.25, 1.00), // Δ_ef = 2,125, J = 1,0
        (0.25, 2.50), // Δ_ef = 2,125, J = 2,5 (fase Néel profunda!)
    ];
    let eval_bkt = |(vb, jg): (f64, f64)| -> [f64; 6] {
        let delta_eff = (1.0 + vb * vb) / (2.0 * vb);
        let mut m16 = schwinger_2f_exact_mpo(16, 1.0, vb, jg);
        pin_bkt_edges(&mut m16, 0.05);
        let (e16, p16) = run_u1_dmrg(&m16, chi.max(32), 6);
        let s16 = if e16.is_finite() { p16.entanglement_at(16) } else { f64::NAN };
        let mut m24 = schwinger_2f_exact_mpo(24, 1.0, vb, jg);
        pin_bkt_edges(&mut m24, 0.05);
        let (e24, p24) = run_u1_dmrg(&m24, chi.max(32), 6);
        if !e16.is_finite() || !e24.is_finite() {
            return [vb, jg, delta_eff, s16, f64::NAN, f64::NAN];
        }
        let s24 = p24.entanglement_at(24);
        let c_eff = 6.0 * (s24 - s16) / (24.0f64 / 16.0).ln();
        let neel_d4 = p24.rung_neel_correlator_right_canonical(10, 4);
        [vb, jg, delta_eff, s16, c_eff, neel_d4]
    };

    let bkt_rows: Vec<[f64; 6]> = par_map(&bkt_pts, |&pt| eval_bkt(pt));

    // Salida:
    // Cabecera (9): [nr_tdvp, va_j0, vb_j0, mis_j0, va_jc, vb_jc, mis_jc, max_e_drift, n_bkt (6)]
    // 6 × [vB/vA, J, Delta_eff, S16, c_eff_16_24, C_neel_d4]
    let mut out = vec![nr as f64, va_j0, vb_j0, mis_j0, va_jc, vb_jc, mis_jc, max_e_drift, bkt_rows.len() as f64];
    for r in &bkt_rows {
        out.extend_from_slice(r);
    }
    out
}

/// Auditoría de convergencia en dimensión de enlace χ ∈ {24, 32, 44, 56} para el diagrama de fases BKT
/// en J = 2,50: compara el punto crítico simétrico (v_B/v_A = 1,00, Δ_ef = 1,000) frente a la fase de
/// Néel profunda (v_B/v_A = 0,25, Δ_ef = 2,125) en N_r = 16 → 24, devolviendo por fila:
///   [vB/vA, J, chi, E0(N_r=24), S_vN(N_r=16), c_eff(16→24), C_Neel(d=4)]
pub fn run_via_c_chi_convergence() -> Vec<[f64; 7]> {
    let tasks: [(f64, f64, usize); 8] = [
        (1.00, 2.50, 24),
        (1.00, 2.50, 32),
        (1.00, 2.50, 44),
        (1.00, 2.50, 56),
        (0.25, 2.50, 24),
        (0.25, 2.50, 32),
        (0.25, 2.50, 44),
        (0.25, 2.50, 56),
    ];
    let eval_one = |(vb, jg, chi): (f64, f64, usize)| -> [f64; 7] {
        let mut m16 = schwinger_2f_exact_mpo(16, 1.0, vb, jg);
        pin_bkt_edges(&mut m16, 0.05);
        let (e16, p16) = run_u1_dmrg(&m16, chi, 6);
        let s16 = if e16.is_finite() { p16.entanglement_at(16) } else { f64::NAN };
        let mut m24 = schwinger_2f_exact_mpo(24, 1.0, vb, jg);
        pin_bkt_edges(&mut m24, 0.05);
        let (e24, p24) = run_u1_dmrg(&m24, chi, 6);
        if !e16.is_finite() || !e24.is_finite() {
            return [vb, jg, chi as f64, e24, s16, f64::NAN, f64::NAN];
        }
        let s24 = p24.entanglement_at(24);
        let c_eff = 6.0 * (s24 - s16) / (24.0f64 / 16.0).ln();
        let neel = p24.rung_neel_correlator_right_canonical(10, 4);
        [vb, jg, chi as f64, e24, s16, c_eff, neel]
    };
    let mut dispatch: Vec<(usize, f64, f64, usize)> = tasks
        .iter()
        .enumerate()
        .map(|(idx, &(vb, jg, chi))| (idx, vb, jg, chi))
        .collect();
    // Planificación LPT: encolar χ = 56 (O(χ³)) primero para minimizar la cola paralela.
    dispatch.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
    let mut out_idx: Vec<(usize, [f64; 7])> = par_map(&dispatch, |&(idx, vb, jg, chi)| (idx, eval_one((vb, jg, chi))));
    out_idx.sort_by_key(|(idx, _)| *idx);
    out_idx.into_iter().map(|(_, r)| r).collect()
}

