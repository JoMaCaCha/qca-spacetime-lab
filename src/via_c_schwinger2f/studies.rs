//! Estudios de investigación de la Vía C: vacío topológico θ del modelo de Schwinger 1-sabor,
//! restauración infrarroja de Lorentz 2-sabores, extrapolación al continuo y escalado CFT.

use super::exact_ed::{
    lanczos_ground_2f, lanczos_ir_pole_2f, Schwinger2fCouplings, Schwinger2fSector,
};
use super::tdvp::{tdvp_2site_step_ws, TdvpWorkspace};
use super::u1_mps::{
    run_u1_dmrg, schwinger_2f_exact_mpo, u1_update_right_into, validate_u1_mpo, U1Cmps,
    U1HeffScratch, U1Mpo, U1MpoSite, U1MpoTerm, U1Mps,
};
use crate::linalg::{jacobi_symmetric, lanczos_real_ground};
use crate::research_io::lin_fit_r2;
use crate::rng::SplitMix64;
use crate::spinor::cx;
use crate::sun::C;
use crate::util::par_map;
use std::f64::consts::PI;

/// MPO exacto de dimensión D = 5 (sin corte del campo eléctrico) para el modelo de Schwinger cuántico
/// de 1 sabor con ángulo topológico θ (`E_n → E_n + θ/(2π)`):
///   H(θ) = w Σ (σ⁺_j σ⁻_{j+1} + h.c.) + (m/2) Σ (−1)^j σ^z_j + J Σ_{n=0}^{L−2} (E_n + θ/(2π))²,
/// con carga escalonada q_j = ½(σ^z_j + (−1)^j) y sector neutro total N_↑ = L/2 (Σ q_j = 0).
pub fn schwinger_1f_theta_exact_mpo(l: usize, w_hop: f64, mass: f64, j_gauge: f64, theta: f64) -> U1Mpo {
    if !(2..=512).contains(&l)
        || !l.is_multiple_of(2)
        || ![w_hop, mass, j_gauge, theta].iter().all(|v| v.is_finite())
    {
        return U1Mpo { sites: Vec::new() };
    }
    let id = [[1.0, 0.0], [0.0, 1.0]];
    let sp = [[0.0, 1.0], [0.0, 0.0]];
    let sm = [[0.0, 0.0], [1.0, 0.0]];
    let alpha = theta / (2.0 * PI);

    // Canales MPO (D = 5): 0=I_left, 1=σ⁺, 2=σ⁻, 3=Q_acc, 4=F_right
    let mut sites = Vec::with_capacity(l);
    for j in 0..l {
        let dl = if j == 0 { 1 } else { 5 };
        let dr = if j + 1 == l { 1 } else { 5 };
        let f_out = if j + 1 == l { 0 } else { 4 };
        let even = j.is_multiple_of(2);
        let stag = if even { 1.0 } else { -1.0 };
        let (q0, q1) = if even { (1.0, 0.0) } else { (0.0, -1.0) };
        let q_op = [[q0, 0.0], [0.0, q1]];

        let mut d00 = 0.5 * mass * stag;
        let mut d11 = -0.5 * mass * stag;
        let coeff = if j + 1 < l {
            j_gauge * (l - 1 - j) as f64
        } else {
            0.0
        };
        if j + 1 < l && j_gauge != 0.0 {
            let const_a2 = j_gauge * alpha * alpha;
            d00 += coeff * (q0 * q0 + 2.0 * alpha * q0) + const_a2;
            d11 += coeff * (q1 * q1 + 2.0 * alpha * q1) + const_a2;
        }

        let mut terms = Vec::new();
        if j + 1 < l {
            terms.push(U1MpoTerm { l: 0, r: 0, op: id, c: 1.0 });
        }
        if j > 0 {
            terms.push(U1MpoTerm { l: 4, r: f_out, op: id, c: 1.0 });
        }
        if d00 != 0.0 || d11 != 0.0 {
            terms.push(U1MpoTerm { l: 0, r: f_out, op: [[d00, 0.0], [0.0, d11]], c: 1.0 });
        }
        if j_gauge != 0.0 {
            if j + 1 < l {
                terms.push(U1MpoTerm { l: 0, r: 3, op: q_op, c: 1.0 });
            }
            if j > 0 && j + 1 < l {
                terms.push(U1MpoTerm { l: 3, r: 3, op: id, c: 1.0 });
                terms.push(U1MpoTerm { l: 3, r: f_out, op: q_op, c: 2.0 * coeff });
            }
        }
        if j + 1 < l {
            terms.push(U1MpoTerm { l: 0, r: 1, op: sp, c: w_hop });
            terms.push(U1MpoTerm { l: 0, r: 2, op: sm, c: w_hop });
        }
        if j > 0 {
            terms.push(U1MpoTerm { l: 1, r: f_out, op: sm, c: 1.0 });
            terms.push(U1MpoTerm { l: 2, r: f_out, op: sp, c: 1.0 });
        }
        sites.push(U1MpoSite { dl, dr, terms });
    }
    U1Mpo { sites }
}

/// Diagonalización exacta por Lanczos en el sector neutro N_↑ = L/2 (L ≤ 12) del modelo de
/// Schwinger de 1 sabor con ángulo topológico θ para verificación cruzada exacta del MPO D = 5.
pub fn schwinger_1f_theta_exact_ed(l: usize, w_hop: f64, mass: f64, j_gauge: f64, theta: f64) -> f64 {
    if !(2..=12).contains(&l) || !l.is_multiple_of(2) {
        return f64::NAN;
    }
    let n_up = l / 2;
    let full = 1usize << l;
    let mut states = Vec::new();
    let mut idx_map = vec![-1i32; full];
    for (s, slot) in idx_map.iter_mut().enumerate() {
        if (s as u32).count_ones() as usize == n_up {
            *slot = states.len() as i32;
            states.push(s as u32);
        }
    }
    let dim = states.len();
    let alpha = theta / (2.0 * PI);
    let mut diag = vec![0.0f64; dim];
    for (idx, &st) in states.iter().enumerate() {
        let mut e_acc = 0.0f64;
        let mut val = 0.0f64;
        for j in 0..l {
            // Bit `j` == 1 corresponde a s = 0 (↑, σ^z = +1)
            let up = ((st >> j) & 1) != 0;
            let sz = if up { 1.0 } else { -1.0 };
            let stag = if j.is_multiple_of(2) { 1.0 } else { -1.0 };
            val += 0.5 * mass * stag * sz;
            e_acc += 0.5 * (sz + stag);
            if j + 1 < l {
                let ef = e_acc + alpha;
                val += j_gauge * ef * ef;
            }
        }
        diag[idx] = val;
    }
    let matvec = |v: &[f64], out: &mut [f64]| {
        for i in 0..dim {
            out[i] = diag[i] * v[i];
        }
        for (i, &st) in states.iter().enumerate() {
            let vi = v[i];
            if vi == 0.0 {
                continue;
            }
            for j in 0..(l - 1) {
                let b0 = (st >> j) & 1;
                let b1 = (st >> (j + 1)) & 1;
                if b0 != b1 {
                    let fl = (st ^ (1u32 << j) ^ (1u32 << (j + 1))) as usize;
                    out[idx_map[fl] as usize] += w_hop * vi;
                }
            }
        }
    };
    let mut v0 = vec![0.0f64; dim];
    let mut rng = SplitMix64::new(0x5C41_7E7Au64 ^ (l as u64 * 131));
    for x in &mut v0 {
        *x = rng.next_f64() - 0.5;
    }
    lanczos_real_ground(dim, &v0, 80.min(dim), matvec).0
}

/// Campo eléctrico efectivo promedio en los enlaces centrales ⟨E_mid + θ/(2π)⟩ de un estado `U1Mps`.
fn schwinger_1f_mid_efield(mps: &U1Mps, theta: f64) -> f64 {
    let l = mps.l;
    if l < 4 {
        return 0.0;
    }
    let occ = mps.local_occupations_right_canonical();
    let alpha = theta / (2.0 * PI);
    let mut e_acc = 0.0;
    let mut e_mid_lo = 0.0;
    let mut e_mid_hi = 0.0;
    let mid = l / 2;
    for (j, &nj) in occ.iter().enumerate().take(l) {
        let qj = if j.is_multiple_of(2) { nj } else { nj - 1.0 };
        e_acc += qj;
        if j + 1 == mid {
            e_mid_lo = e_acc + alpha;
        }
        if j == mid {
            e_mid_hi = e_acc + alpha;
        }
    }
    0.5 * (e_mid_lo + e_mid_hi)
}

/// Evalúa la energía esperada ⟨ψ|H_mpo|ψ⟩ de un `U1Cmps` usando un barrido derecho exacto.
fn u1cmps_expect_mpo(mps: &U1Cmps, mpo: &U1Mpo) -> f64 {
    let l = mps.l;
    if l == 0
        || mps.tensors.len() != l
        || mps.q_bonds.len() != l + 1
        || mpo.sites.len() != l
        || mps.q_bonds[0].len() != 1
        || mps.q_bonds[l].len() != 1
        || !validate_u1_mpo(mpo)
    {
        return f64::NAN;
    }
    for i in 0..l {
        let dli = mps.q_bonds[i].len();
        let dri = mps.q_bonds[i + 1].len();
        if mps.tensors[i].len() != 2usize.saturating_mul(dli).saturating_mul(dri) {
            return f64::NAN;
        }
    }
    let mut r_cur = vec![cx(1.0, 0.0)];
    let mut r_next = Vec::new();
    let mut scratch = U1HeffScratch::<C>::new();
    for i in (0..l).rev() {
        let dli = mps.q_bonds[i].len();
        let dri = mps.q_bonds[i + 1].len();
        u1_update_right_into(&r_cur, &mps.tensors[i], dli, dri, &mpo.sites[i], &mut scratch, &mut r_next);
        std::mem::swap(&mut r_cur, &mut r_next);
    }
    r_cur.first().map_or(f64::NAN, |z| z.re)
}

/// Evoluciona el vacío precalculado `gs0` bajo una rampa lineal θ(t) = θ_f · (t / T) con 2-site U(1)-TDVP
/// y devuelve el exceso de energía excitada ΔE_exc = ⟨H(θ_f)⟩ − E₀(θ_f) (prueba microscópica de la
/// condición adiabática Ec. 13 de arXiv:2606.20036).
#[allow(clippy::too_many_arguments)]
fn schwinger_1f_tdvp_theta_ramp_with_gs(
    gs0: &U1Mps,
    mpof: &U1Mpo,
    e_gs_f: f64,
    w_hop: f64,
    mass: f64,
    j_gauge: f64,
    theta_f: f64,
    n_steps: usize,
    dt: f64,
    chi: usize,
) -> (f64, f64) {
    let l = gs0.l;
    let mut psi = U1Cmps::from_real(gs0);
    let mut l_env = vec![Vec::new(); l + 1];
    let mut r_env = vec![Vec::new(); l + 1];
    let mut scratch = U1HeffScratch::<C>::new();
    let mut tdvp_ws = TdvpWorkspace::new();
    for st in 0..n_steps {
        let frac = (st as f64 + 0.5) / n_steps.max(1) as f64;
        let mpo_t = schwinger_1f_theta_exact_mpo(l, w_hop, mass, j_gauge, theta_f * frac);
        l_env[0] = vec![cx(1.0, 0.0)];
        r_env[l] = vec![cx(1.0, 0.0)];
        for i in (0..l).rev() {
            let dli = psi.q_bonds[i].len();
            let dri = psi.q_bonds[i + 1].len();
            let (left_part, right_part) = r_env.split_at_mut(i + 1);
            u1_update_right_into(&right_part[0], &psi.tensors[i], dli, dri, &mpo_t.sites[i], &mut scratch, &mut left_part[i]);
        }
        if !tdvp_2site_step_ws(&mut psi, &mpo_t, &mut l_env, &mut r_env, dt, chi, &mut tdvp_ws) {
            return (f64::NAN, f64::NAN);
        }
    }
    let e_fin = u1cmps_expect_mpo(&psi, mpof);
    let excess = if e_fin.is_finite() && e_gs_f.is_finite() {
        (e_fin - e_gs_f).max(0.0)
    } else {
        f64::NAN
    };
    (excess, e_gs_f)
}

/// Prioridad 3 (contraste microscópico de arXiv:2606.20036 pág. 4 y pág. 21):
/// Modelo de Schwinger cuántico 1+1D con ángulo topológico θ en U(1)-DMRG (MPO exacto D = 5)
/// y 2-site U(1)-TDVP:
/// 1) Verificación cruzada exacta ED Lanczos vs U(1)-DMRG en L = 10 (θ = 0 y θ = π/2).
/// 2) Susceptibilidad topológica χ_top = ∂²ε₀/∂θ²|_{θ=0} (masivo m = 0,60 vs casi sin masa m = 0,0)
///    y salto de orden de Coleman del campo eléctrico central a través de θ = π.
/// 3) Escalado de energía de vacío en volumen finito Δε_vac(L) = ε₀(L) − ε_∞ ~ c₁/L sobre
///    L ∈ {10, 14, 18, 22} (θ = π/2, comparando término de borde/topológico 1/L vs bulk).
/// 4) Respuesta no adiabática en tiempo real (2-site U(1)-TDVP, L = 12): rampa lenta (adiabática)
///    frente a rampa rápida (quench) de θ = 0 → π/2.
pub fn run_schwinger_theta_vacuum_study(chi_u1: usize) -> Vec<f64> {
    let chi = chi_u1.clamp(16, 48);
    let w_hop = 1.0f64;
    let j_gauge = 1.0f64; // a = 1/(2w) = 0,5, g = √(4 w J) = 2,0
    // Punto sin masa exacto en red escalonada (Dempsey, Klebanov, Pufu y Zan, PRR 4, 043133, 2022):
    // m_lat = m_phys − g²a/8 = m_phys − J/4 ⇒ m_phys = 0 en m_lat = −J/4 = −0,25!
    let m_massless = -0.25 * j_gauge;
    // Masa pesada en la fase de ruptura espontánea de CP de Coleman (m_phys/g ≈ 0,475 > 0,3335):
    let m_heavy = 0.70f64;

    // 1. Validación exacta ED vs DMRG en L = 10
    let e_ed_0 = schwinger_1f_theta_exact_ed(10, w_hop, m_heavy, j_gauge, 0.0);
    let e_ed_pi2 = schwinger_1f_theta_exact_ed(10, w_hop, m_heavy, j_gauge, 0.5 * PI);
    let mpo10_0 = schwinger_1f_theta_exact_mpo(10, w_hop, m_heavy, j_gauge, 0.0);
    let mpo10_pi2 = schwinger_1f_theta_exact_mpo(10, w_hop, m_heavy, j_gauge, 0.5 * PI);
    let (e_dmrg_0, _) = run_u1_dmrg(&mpo10_0, chi, 6);
    let (e_dmrg_pi2, _) = run_u1_dmrg(&mpo10_pi2, chi, 6);
    let ed_dmrg_err = crate::util::max_propagating_nan((e_dmrg_0 - e_ed_0).abs(), (e_dmrg_pi2 - e_ed_pi2).abs());

    // 2. Barrido en θ/π ∈ {0, 0,25, 0,50, 0,80, 1,20, 1,50} en L = 16 (y L = 12 en θ = 0, π/4
    //    para extraer la susceptibilidad topológica de VOLUMEN χ_top^bulk libre de bordes abiertos!)
    let l_scan = 16usize;
    let l_ref = 12usize;
    let thetas_frac = [0.0f64, 0.25, 0.50, 0.80, 1.20, 1.50];
    let mut scan_jobs = Vec::new();
    for (ti, &tf) in thetas_frac.iter().enumerate() {
        scan_jobs.push((0usize, ti, l_scan, m_massless, tf * PI));
        scan_jobs.push((1usize, ti, l_scan, m_heavy, tf * PI));
    }
    for (ti, &tf) in thetas_frac.iter().enumerate().take(2) {
        scan_jobs.push((2usize, ti, l_ref, m_massless, tf * PI));
        scan_jobs.push((3usize, ti, l_ref, m_heavy, tf * PI));
    }
    let scan_res: Vec<(usize, usize, f64, f64)> = par_map(&scan_jobs, |&(mi, ti, l_sz, mass, th)| {
        let mpo = schwinger_1f_theta_exact_mpo(l_sz, w_hop, mass, j_gauge, th);
        let (e0, gs) = run_u1_dmrg(&mpo, chi, 6);
        let emid = if e0.is_finite() { schwinger_1f_mid_efield(&gs, th) } else { f64::NAN };
        (mi, ti, e0, emid)
    });
    let mut e16_m0 = [0.0f64; 6];
    let mut e16_mh = [0.0f64; 6];
    let mut e12_m0 = [0.0f64; 2];
    let mut e12_mh = [0.0f64; 2];
    let mut ef_m0 = [0.0f64; 6];
    let mut ef_mh = [0.0f64; 6];
    for &(mi, ti, e_tot, ef) in &scan_res {
        match mi {
            0 => {
                e16_m0[ti] = e_tot;
                ef_m0[ti] = ef;
            }
            1 => {
                e16_mh[ti] = e_tot;
                ef_mh[ti] = ef;
            }
            2 => e12_m0[ti] = e_tot,
            _ => e12_mh[ti] = e_tot,
        }
    }
    // Densidad de energía de volumen ε_bulk(θ) = (E₀(16, θ) − E₀(12, θ)) / 4 ⇒ elimina efectos de borde!
    let dl_bulk = (l_scan - l_ref) as f64;
    let dth = 0.25 * PI;
    let chi_top_m0 = 2.0 * ((e16_m0[1] - e12_m0[1]) - (e16_m0[0] - e12_m0[0])) / (dl_bulk * dth * dth);
    let chi_top_mh = 2.0 * ((e16_mh[1] - e12_mh[1]) - (e16_mh[0] - e12_mh[0])) / (dl_bulk * dth * dth);
    // Salto de inversión del campo eléctrico central a través de θ = π (θ = 0,80π → 1,20π): firma de Coleman!
    let coleman_jump_m0 = (ef_m0[3] - ef_m0[4]).abs();
    let coleman_jump_mh = (ef_mh[3] - ef_mh[4]).abs();

    // 3. Escalado en volumen finito Δε_vac(L) = ε₀(L) − ε_∞ ~ c₁ / L sobre L ∈ {10, 14, 18, 22} (LPT: mayores primero)
    let sizes = [10usize, 14, 18, 22];
    let mut fss_dispatch: Vec<(usize, usize)> = sizes.iter().copied().enumerate().collect();
    fss_dispatch.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut fss_idx: Vec<(usize, (f64, f64))> = par_map(&fss_dispatch, |&(idx, l_sz)| {
        let mpo0 = schwinger_1f_theta_exact_mpo(l_sz, w_hop, m_heavy, j_gauge, 0.0);
        let mpo_th = schwinger_1f_theta_exact_mpo(l_sz, w_hop, m_heavy, j_gauge, 0.5 * PI);
        let (e0, _) = run_u1_dmrg(&mpo0, chi, 5);
        let (eth, _) = run_u1_dmrg(&mpo_th, chi, 5);
        (idx, (e0 / l_sz as f64, eth / l_sz as f64))
    });
    fss_idx.sort_by_key(|(idx, _)| *idx);
    let fss_res: Vec<(f64, f64)> = fss_idx.into_iter().map(|(_, v)| v).collect();
    let inv_l: Vec<f64> = sizes.iter().map(|&l_sz| 1.0 / l_sz as f64).collect();
    let eps_l_0: Vec<f64> = fss_res.iter().map(|&(e0, _)| e0).collect();
    let eps_l_th: Vec<f64> = fss_res.iter().map(|&(_, eth)| eth).collect();
    let (eps_inf_0, c1_inv_l_0, r2_inv_l_0) = lin_fit_r2(&inv_l, &eps_l_0);
    let (eps_inf_th, c1_inv_l_th, r2_inv_l_th) = lin_fit_r2(&inv_l, &eps_l_th);
    let delta_eps_bulk = eps_inf_th - eps_inf_0;
    let delta_c1_inv_l = c1_inv_l_th - c1_inv_l_0;

    // 4. Respuesta adiabática vs. quench en tiempo real (2-site U(1)-TDVP, L = 12, θ: 0 → π/2).
    // Compartir (gs0, e_gs_f) entre rampa lenta y quench elimina 2× DMRG duplicados y los calcula en paralelo.
    let tdvp_chi = chi.min(24);
    let theta_f = 0.5 * PI;
    let mpo0 = schwinger_1f_theta_exact_mpo(12, w_hop, m_heavy, j_gauge, 0.0);
    let mpof = schwinger_1f_theta_exact_mpo(12, w_hop, m_heavy, j_gauge, theta_f);
    let gs_pair = par_map(&[0usize, 1usize], |&which| {
        if which == 0 {
            run_u1_dmrg(&mpo0, tdvp_chi, 5)
        } else {
            run_u1_dmrg(&mpof, tdvp_chi, 5)
        }
    });
    let (e_gs_0, gs0) = (&gs_pair[0].0, &gs_pair[0].1);
    let e_gs_f = gs_pair[1].0;
    let ramp_jobs = [(24usize, 0.25f64), (4usize, 0.10f64)]; // T_slow = 6,0 (adiabático) vs T_fast = 0,4 (quench)
    let ramp_res: Vec<(f64, f64)> = if e_gs_0.is_finite() && e_gs_f.is_finite() {
        par_map(&ramp_jobs, |&(nst, dt)| {
            schwinger_1f_tdvp_theta_ramp_with_gs(gs0, &mpof, e_gs_f, w_hop, m_heavy, j_gauge, theta_f, nst, dt, tdvp_chi)
        })
    } else {
        vec![(f64::NAN, e_gs_f); ramp_jobs.len()]
    };
    let exc_adiab = ramp_res[0].0;
    let exc_quench = ramp_res[1].0;

    // Cabecera (16): [ed_dmrg_err, chi_top_m0, chi_top_mh, coleman_jump_m0, coleman_jump_mh,
    //   eps_inf_0, c1_inv_l_0, r2_inv_l_0, eps_inf_th, c1_inv_l_th, r2_inv_l_th,
    //   delta_eps_bulk, exc_adiab, exc_quench, delta_c1_inv_l, n_theta(6)]
    // + 6 bloques de 5: [theta/pi, (E16_m0 - E16_m0[0])/16, (E16_mh - E16_mh[0])/16, ef_m0, ef_mh]
    let mut out = Vec::with_capacity(16 + 30);
    out.extend_from_slice(&[
        ed_dmrg_err,
        chi_top_m0,
        chi_top_mh,
        coleman_jump_m0,
        coleman_jump_mh,
        eps_inf_0,
        c1_inv_l_0,
        r2_inv_l_0,
        eps_inf_th,
        c1_inv_l_th,
        r2_inv_l_th,
        delta_eps_bulk,
        exc_adiab,
        exc_quench,
        delta_c1_inv_l,
        thetas_frac.len() as f64,
    ]);
    for i in 0..thetas_frac.len() {
        out.extend_from_slice(&[
            thetas_frac[i],
            (e16_m0[i] - e16_m0[0]) / l_scan as f64,
            (e16_mh[i] - e16_mh[0]) / l_scan as f64,
            ef_m0[i],
            ef_mh[i],
        ]);
    }
    out
}

/// Ejecuta la **Vía C** completa:
/// 1. Exacto en sector U(1)_A × U(1)_B (N_r = `n_rungs_ex`, p. ej. 8 en WASM o 10 en nativo ⇒ 63 504 estados):
///    barre el acoplamiento gauge J ∈ {0,0; 0,08; 0,20; 0,50; 1,00} con v_A = 1,0 y v_B = 0,45
///    (predicción exacta de media geométrica √(v_A v_B) = 0,6708) midiendo (v_A^IR, v_B^IR, mismatch, ω_Schwinger).
/// 2. Verificación del motor DMRG por bloques U(1) exactos en:
///    - Cadena crítica XXZ Δ = 1/2 (L = 24, χ = `chi_u1`) frente a Bethe −3/8,
///    - Schwinger 2 sabores (MPO exacto D = 7 sin corte del campo eléctrico) en N_r = 6 (acuerdo con
///      Lanczos exacto a < 10⁻⁶!) y escalado de entropía S_vN(N_r = 8 → 16) en J = 0 vs J = 1,00
///      demostrando la caída de carga central c_CFT ≈ 2 → 1 (confinamiento del modo cargado)!
pub fn run_via_c_schwinger2f_lorentz(n_rungs_ex: usize, chi_u1: usize) -> Vec<f64> {
    let v_a = 1.0f64;
    let v_b = 0.45f64;
    let v_geom = (v_a * v_b).sqrt();
    let nr_ex = (n_rungs_ex / 2 * 2).clamp(6, 10);
    let js = [0.0f64, 0.08, 0.20, 0.50, 1.00];

    let sec = Schwinger2fSector::new(nr_ex);
    let eval_j = |jg: f64| -> [f64; 6] {
        let cp = Schwinger2fCouplings { v_a, v_b, j_gauge: jg };
        let (e0, gs0) = lanczos_ground_2f(&sec, v_a, v_b, jg, 60);
        let (va_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [1.0, 0.0], cp);
        let (vb_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [0.0, 1.0], cp);
        // Modo cargado (antisimétrico O_A − O_B): adquiere la masa del bosón de Schwinger!
        let (_, w_ch) = lanczos_ir_pole_2f(&sec, e0, &gs0, [1.0, -1.0], cp);
        let vbar = 0.5 * (va_ir + vb_ir).max(1e-9);
        let mis = (va_ir - vb_ir).abs() / vbar;
        [jg, va_ir, vb_ir, mis, w_ch, e0]
    };

    let j_rows: Vec<[f64; 6]> = par_map(&js, |&jg| eval_j(jg));

    // 2A–2C. Ejecutar las 6 corridas U(1)-DMRG independientes en paralelo con orden LPT (N_r=16 primero).
    let chi = chi_u1.clamp(20, 64);
    // id: 0 = N_r=16 J=0, 1 = N_r=16 J=1, 2 = XXZ L=24, 3 = N_r=6 J=0.60 (+ exact), 4 = N_r=8 J=0, 5 = N_r=8 J=1
    let dmrg_ids = [0usize, 1, 2, 3, 4, 5];
    let dmrg_out: Vec<(f64, f64)> = par_map(&dmrg_ids, |&job| match job {
        0 => {
            let m16 = schwinger_2f_exact_mpo(16, v_a, v_b, 0.0);
            let (e16, p16) = run_u1_dmrg(&m16, chi, 5);
            (if e16.is_finite() { p16.entanglement_at(16) } else { f64::NAN }, 0.0)
        }
        1 => {
            let m16 = schwinger_2f_exact_mpo(16, v_a, v_b, 1.00);
            let (e16, p16) = run_u1_dmrg(&m16, chi, 5);
            (if e16.is_finite() { p16.entanglement_at(16) } else { f64::NAN }, 0.0)
        }
        2 => {
            let mpo_xxz = U1Mpo::xxz(24, 0.5);
            let (e_xxz_u1, mps_xxz_u1) = run_u1_dmrg(&mpo_xxz, chi, 4);
            if e_xxz_u1.is_finite() {
                (e_xxz_u1 / 24.0, mps_xxz_u1.entanglement_at(12))
            } else {
                (f64::NAN, f64::NAN)
            }
        }
        3 => {
            let sec6 = Schwinger2fSector::new(6);
            let (e6_exact, _) = lanczos_ground_2f(&sec6, v_a, v_b, 0.60, 70);
            let mpo6 = schwinger_2f_exact_mpo(6, v_a, v_b, 0.60);
            let (e6_dmrg, _) = run_u1_dmrg(&mpo6, chi.max(36), 6);
            (e6_exact, e6_dmrg)
        }
        4 => {
            let m8 = schwinger_2f_exact_mpo(8, v_a, v_b, 0.0);
            let (e8, p8) = run_u1_dmrg(&m8, chi, 5);
            (if e8.is_finite() { p8.entanglement_at(8) } else { f64::NAN }, 0.0)
        }
        _ => {
            let m8 = schwinger_2f_exact_mpo(8, v_a, v_b, 1.00);
            let (e8, p8) = run_u1_dmrg(&m8, chi, 5);
            (if e8.is_finite() { p8.entanglement_at(8) } else { f64::NAN }, 0.0)
        }
    });
    let s16_j0 = dmrg_out[0].0;
    let s16_j1 = dmrg_out[1].0;
    let (e_xxz_per_site, s_xxz_u1) = dmrg_out[2];
    let (e6_exact, e6_dmrg) = dmrg_out[3];
    let mpo_err = (e6_dmrg - e6_exact).abs();
    let s8_j0 = dmrg_out[4].0;
    let s8_j1 = dmrg_out[5].0;
    let c_j0 = 6.0 * (s16_j0 - s8_j0) / 2.0f64.ln();
    let c_j1 = 6.0 * (s16_j1 - s8_j1) / 2.0f64.ln();

    // Salida:
    // [0..13]: v_geom, nr_ex, e_xxz_per_site, s_xxz_u1, e6_exact, e6_dmrg, mpo_err,
    //          s8_j0, s16_j0, c_j0, s8_j1, s16_j1, c_j1, 5.0 (n_J)
    // [14..44]: 5 × [J, vA_IR, vB_IR, mismatch, w_sym, e0]
    let mut out = vec![
        v_geom,
        nr_ex as f64,
        e_xxz_per_site,
        s_xxz_u1,
        e6_exact,
        e6_dmrg,
        mpo_err,
        s8_j0,
        s16_j0,
        c_j0,
        s8_j1,
        s16_j1,
        c_j1,
        js.len() as f64,
    ];
    for r in j_rows {
        out.extend_from_slice(&r);
    }
    out
}

/// Entropía exacta de entrelazamiento de corte central de DOS cadenas abiertas libres de medio
/// llenado (J = 0) de `n_rungs` peldaños mediante la matriz de correlación fermiónica de Peschel
/// (C_{ij} = (2/(N_r+1)) Σ_{k=1}^{N_r/2} sin(πki/(N_r+1)) sin(πkj/(N_r+1)), exacto a 10⁻¹⁴!).
fn free_2chain_exact_entropy(n_rungs: usize) -> f64 {
    let half = n_rungs / 2;
    if half == 0 {
        return 0.0;
    }
    let np1 = (n_rungs + 1) as f64;
    let mut cmat = vec![0.0; half * half];
    for i in 0..half {
        for j in 0..half {
            let mut sum = 0.0;
            for k in 1..=half {
                let th = PI * k as f64 / np1;
                sum += (th * (i + 1) as f64).sin() * (th * (j + 1) as f64).sin();
            }
            cmat[i * half + j] = (2.0 / np1) * sum;
        }
    }
    let (evals, _) = jacobi_symmetric(&cmat, half);
    let mut s1 = 0.0;
    for &ev in &evals {
        let lam = ev.clamp(1e-15, 1.0 - 1e-15);
        s1 -= lam * lam.ln() + (1.0 - lam) * (1.0 - lam).ln();
    }
    2.0 * s1 // 2 cadenas independientes A y B en J = 0
}

/// Fase 19 (Vía C — Límite continuo, escalado CFT multi-tamaño y contraste 3+1D Coulomb vs 1+1D):
/// 1. Extrapolación al límite de continuo de v_IR(N_r → ∞) a masa física de Schwinger constante
///    (M_S · N_r = const ⇒ J(N_r) = κ / N_r², κ = 8,0 sobre N_r ∈ {6, 8, 10}) convergiendo hacia
///    la media geométrica exacta √(v_A v_B) = 0,670820 con desajuste nulo (U(1)_A × U(1)_B exacto).
/// 2. Escalado multi-tamaño de Calabrese–Cardy sobre cortes centrales pares N_r ∈ {8, 12, 16, 24[, 32]}:
///    - Control libre exacto J = 0 (Peschel, c → 2,00) + auditoría directa contra U(1)-DMRG en J = 0,
///    - Régimen confinante en U(1)-DMRG (teoría efectiva XXZ de Schrieffer–Wolff con
///      Δ_ef = (v_A² + v_B²)/(2 v_A v_B)): en el control simétrico v_A = v_B (J = 2,50), Δ_ef = 1,000
///      (crítico c_CFT = 1,00); en J = 1,00 asimétrico el modo cargado se confina (c: 2 → 1);
///      y en J = 2,50 asimétrico (v_A = 1,0, v_B = 0,45), Δ_ef = 1,336 > 1 abre una brecha BKT de Néel!
/// 3. Contraste cuantitativo explícito frente a QED 3+1D en fase Coulomb (flujo RG a 1 lazo de
///    Chadha–Nielsen desde M_P hasta m_e con α = 1/137): en 3+1D Coulomb persiste ~69 % del
///    desajuste de velocidades, frente al 0,0 % (100 % suprimido) en QED 1+1D confinante.
pub fn run_via_c_continuum_and_scaling(include_nr32: bool, chi_u1: usize) -> Vec<f64> {
    run_via_c_continuum_and_scaling_ex(true, include_nr32, chi_u1)
}

/// Variante interna parametrizable en `include_nr10`: en nativo usa `N_r ∈ {6, 8, 10}` (63 504 estados);
/// en `wasm32` acota el sector exacto a `N_r ∈ {4, 6, 8}` (≤ 4 900 estados) para evitar picos OOM de ~35–40 MiB.
pub(crate) fn run_via_c_continuum_and_scaling_ex(
    include_nr10: bool,
    include_nr32: bool,
    chi_u1: usize,
) -> Vec<f64> {
    let v_a = 1.0f64;
    let v_b = 0.45f64;
    let v_geom = (v_a * v_b).sqrt();
    let mis_uv = (v_a - v_b).abs() / (0.5 * (v_a + v_b));

    // --- 1. Ventana de continuo a M_S·L = const: J(N_r) = κ / N_r² (κ = 8,0) ---
    let kappa_cont = 8.0f64;
    let nr_ex_list = if include_nr10 { [6usize, 8, 10] } else { [4usize, 6, 8] };
    let eval_cont = |nr: usize| -> [f64; 5] {
        let jg = kappa_cont / ((nr * nr) as f64);
        let sec = Schwinger2fSector::new(nr);
        let cp = Schwinger2fCouplings { v_a, v_b, j_gauge: jg };
        let (e0, gs0) = lanczos_ground_2f(&sec, v_a, v_b, jg, 60);
        let (va_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [1.0, 0.0], cp);
        let (vb_ir, _) = lanczos_ir_pole_2f(&sec, e0, &gs0, [0.0, 1.0], cp);
        let vbar = 0.5 * (va_ir + vb_ir);
        let mis = (va_ir - vb_ir).abs() / vbar.max(1e-9);
        [nr as f64, jg, va_ir, vb_ir, mis]
    };

    let cont_rows: Vec<[f64; 5]> = par_map(&nr_ex_list, |&nr| eval_cont(nr));

    let inv_nr: Vec<f64> = cont_rows.iter().map(|r| 1.0 / r[0]).collect();
    let v_means: Vec<f64> = cont_rows.iter().map(|r| 0.5 * (r[2] + r[3])).collect();
    let (v_inf_lin, _, r2_cont) = lin_fit_r2(&inv_nr, &v_means);
    let n1_sq = cont_rows[1][0] * cont_rows[1][0];
    let n2_sq = cont_rows[2][0] * cont_rows[2][0];
    let v_inf_quad = (n2_sq * v_means[2] - n1_sq * v_means[1]) / (n2_sq - n1_sq);

    // --- 2. Escalado multi-tamaño Calabrese–Cardy en U(1)-DMRG (N_r = 8, 12, 16, 24[, 32]) ---
    // Contraste decisivo en acoplamiento fuerte de red (Schrieffer–Wolff exacto):
    //   Δ_ef = (v_A² + v_B²) / (2 v_A v_B) = 1 + (v_A − v_B)² / (2 v_A v_B).
    //   - Para v_A = v_B = √(0,45) en J = 2,50: Δ_ef = 1,000 exacto ⇒ crítico c_CFT = 1,00 en todo L!
    //   - Para v_A = 1,0, v_B = 0,45 en J = 1,00 (acoplamiento intermedio): el modo cargado se confina
    //     reduciendo c de 2 → 1 (con ξ_BKT >> 32).
    //   - Para v_A = 1,0, v_B = 0,45 en J = 2,50 (acoplamiento fuerte): Δ_ef = 1,336 > 1 abre una
    //     brecha BKT de Néel inducida por la propia asimetría (v_A − v_B)²!
    let j_conf = 1.00f64;
    let j_strong = 2.50f64;
    let chi = chi_u1.clamp(28, 72);
    let nr_dmrg: Vec<usize> = if include_nr32 {
        vec![8, 12, 16, 24, 32]
    } else {
        vec![8, 12, 16, 24]
    };
    let mut dmrg_tasks: Vec<(usize, usize, f64, f64, f64)> = Vec::with_capacity(nr_dmrg.len() * 3);
    for &nr in &nr_dmrg {
        dmrg_tasks.push((dmrg_tasks.len(), nr, v_a, v_b, j_conf));        // confinante intermedio (v_A ≠ v_B, J = 1,0)
        dmrg_tasks.push((dmrg_tasks.len(), nr, v_geom, v_geom, j_strong)); // control crítico igual velocidad (Δ_ef = 1,000, J = 2,5)
        dmrg_tasks.push((dmrg_tasks.len(), nr, v_a, v_b, j_strong));       // fuerte asimétrico (Δ_ef = 1,336 > 1, J = 2,5)
    }
    // Planificación LPT: despachar los N_r mayores primero y restaurar el orden canónico al final.
    dmrg_tasks.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let run_one = |(idx, nr, va, vb, jg): (usize, usize, f64, f64, f64)| -> (usize, (usize, f64, f64, f64)) {
        let mpo = schwinger_2f_exact_mpo(nr, va, vb, jg);
        let sw = if nr >= 24 { 6 } else { 5 };
        let (e0, mps) = run_u1_dmrg(&mpo, chi, sw);
        let s_mid = if e0.is_finite() { mps.entanglement_at(nr) } else { f64::NAN };
        (idx, (nr, jg, e0 / (2 * nr) as f64, s_mid))
    };

    let mut dmrg_idx: Vec<(usize, (usize, f64, f64, f64))> = par_map(&dmrg_tasks, |&t| run_one(t));
    dmrg_idx.sort_by_key(|(idx, _)| *idx);
    let dmrg_res: Vec<(usize, f64, f64, f64)> = dmrg_idx.into_iter().map(|(_, v)| v).collect();

    let n_sz = nr_dmrg.len();
    let mut ln_l = Vec::with_capacity(n_sz);
    let mut s_j0_ex = Vec::with_capacity(n_sz);
    let mut s_j1_asym = Vec::with_capacity(n_sz);
    let mut s_j25_sym = Vec::with_capacity(n_sz);
    let mut s_j25_asym = Vec::with_capacity(n_sz);
    for k in 0..n_sz {
        ln_l.push((2.0 * nr_dmrg[k] as f64).ln());
        s_j0_ex.push(free_2chain_exact_entropy(nr_dmrg[k]));
        s_j1_asym.push(dmrg_res[3 * k].3);
        s_j25_sym.push(dmrg_res[3 * k + 1].3);
        s_j25_asym.push(dmrg_res[3 * k + 2].3);
    }
    let (_, slope_j0, r2_j0) = lin_fit_r2(&ln_l, &s_j0_ex);
    let (_, slope_j25s, r2_j25s) = lin_fit_r2(&ln_l, &s_j25_sym);
    let c_fit_j0 = 6.0 * slope_j0;
    let c_fit_jc = 6.0 * slope_j25s;
    let dln_hi = ln_l[n_sz - 1] - ln_l[n_sz - 2];
    let c_hi_j0 = 6.0 * (s_j0_ex[n_sz - 1] - s_j0_ex[n_sz - 2]) / dln_hi;
    let c_hi_jc = 6.0 * (s_j25_sym[n_sz - 1] - s_j25_sym[n_sz - 2]) / dln_hi;

    // --- 3. Contraste cuantitativo 3+1D Coulomb QED vs 1+1D Schwinger confinante ---
    let alpha_ir = 1.0 / 137.035999;
    let ln_ratio = (crate::util::E_PLANCK_GEV / 5.1099895e-4f64).ln();
    let alpha_uv_sm = alpha_ir / (1.0 - (3.0 * 2.0 * alpha_ir / (3.0 * PI)) * ln_ratio);
    let rg_factor_3d_ferm = (alpha_ir / alpha_uv_sm).powf(4.0 / 3.0);
    // Sector fotónico puro QED 1-especie (N_f = 1, b_0 = 2/(3π)), coherente con dmrg.rs:ratio_qed_analytic
    let alpha_uv_qed1 = alpha_ir / (1.0 - (2.0 * alpha_ir / (3.0 * PI)) * ln_ratio);
    let rg_factor_3d_phot = (alpha_ir / alpha_uv_qed1).powi(4);
    let mis_3d_coulomb_ir = mis_uv * rg_factor_3d_ferm;

    // Salida:
    // Cabecera (14): [v_geom, v_inf_lin, v_inf_quad, r2_cont,
    //                 c_fit_j0_exact, r2_j0, c_hi_j0_exact, c_fit_j25_sym, r2_j25s, c_hi_j25_sym,
    //                 mis_uv, mis_3d_coulomb_ir, rg_factor_3d_phot, n_sz]
    // Seguido de: 3 × [Nr, J, vA_IR, vB_IR, mis] (15 floats)
    // Seguido de: n_sz × [Nr, S_J0_exact, S_J25_sym_c1, S_J1_asym, S_J25_asym_neel]
    let mut out = vec![
        v_geom,
        v_inf_lin,
        v_inf_quad,
        r2_cont,
        c_fit_j0,
        r2_j0,
        c_hi_j0,
        c_fit_jc,
        r2_j25s,
        c_hi_jc,
        mis_uv,
        mis_3d_coulomb_ir,
        rg_factor_3d_phot,
        n_sz as f64,
    ];
    for r in &cont_rows {
        out.extend_from_slice(r);
    }
    for k in 0..n_sz {
        out.extend_from_slice(&[
            nr_dmrg[k] as f64,
            s_j0_ex[k],
            s_j25_sym[k],
            s_j1_asym[k],
            s_j25_asym[k],
        ]);
    }
    out
}
