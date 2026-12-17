//! Diagnósticos de Reverse Physics (Carcassi et al., 2024/2026) y superoscilación de tiempo propio (Aharonov–Elitzur, 2026).

use super::wigner::{
    build_fock_pure_density, cptp_try_step, eval_wigner_grid, expect_real_op,
    hermitian_spectrum_stats, von_neumann_entropy_hermitian, FockBasisOps,
};
use super::{
    hermitian_op_norm_bound, mat_dag, mat_mul, mat_mul_dag_hermitian_into, mat_mul_into,
    CptpLindbladStepper, JumpKind, LindbladJump, LindbladScratch, C,
};
use crate::linalg::{diag_sym_tridiag, expm_c64};
use crate::util::{clamp_finite, cx};
use std::f64::consts::PI;

/// Diagnóstico 1 de Reverse Physics (Carcassi, Landini y Aidala, Physica Scripta / arXiv:2411.00972):
/// evalúa el límite clásico de alta entropía en 1 modo evolucionando un gato de Schrödinger
/// (|α₀⟩ + |−α₀⟩)/√N en base de Fock (N_F = 28) acoplado a un baño térmico de Lindblad
/// (γ_th, n_th) a lo largo de t ∈ {0, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0}.
/// Compara además contra el vacío puro |0⟩ (donde S_vN = 0 pero S_Wig − S_vN = 1 − ln 2 ≈ 0,3069).
///
/// Devuelve cabecera de 9 valores:
/// `[vac_ent_gap, init_neg, final_neg, init_svn, final_svn, final_ent_gap, final_dqdp, max_trace_err, n_pts]`
/// seguida de `n_pts` bloques de 9 valores:
/// `[t, s_vn, s_wig_pos, ent_gap, w_neg, purity, dq_dp, mean_n, edge_prob]`.
pub fn run_reverse_physics_high_entropy_limit(alpha0: f64, gamma_th: f64, n_th: f64) -> Vec<f64> {
    let alpha0 = clamp_finite(alpha0, 0.5, 2.4, 1.6);
    let gamma_th = clamp_finite(gamma_th, 0.05, 5.0, 0.5);
    let n_th = clamp_finite(n_th, 0.2, 4.0, 2.0);

    let nf = 28usize;
    let nf2 = nf * nf;
    let grid_n = 60usize;
    let lim = 6.2f64;

    let fock = FockBasisOps::new(nf);

    // Control de vacío puro |0⟩: S_vN = 0, S_Wig = 1 − ln 2 ≈ 0,3069
    let mut rho_vac = vec![cx(0.0, 0.0); nf2];
    rho_vac[0] = cx(1.0, 0.0);
    let (_, _, _, _, s_wig_vac) = eval_wigner_grid(&rho_vac, nf, grid_n, lim);
    let s_vn_vac = von_neumann_entropy_hermitian(&rho_vac, nf);
    let vac_ent_gap = (s_wig_vac - s_vn_vac).abs();

    // Estado inicial: gato par (|α₀⟩ + |−α₀⟩)/√N
    let (_psi0, mut rho) = build_fock_pure_density(nf, 2, alpha0);

    let times = [0.0f64, 0.10, 0.25, 0.50, 1.0, 2.0, 4.0];
    let gamma_norm = gamma_th * (n_th + 1.0) * hermitian_op_norm_bound(&fock.n_op, nf)
        + gamma_th * n_th * hermitian_op_norm_bound(&fock.a_adag, nf);
    let dt_base = if gamma_norm > 0.0 && gamma_norm.is_finite() {
        (0.4 / gamma_norm).min(0.025)
    } else {
        0.01
    };

    let jumps = [
        LindbladJump { kind: JumpKind::Annihilate, ldag_l: &fock.n_op, rate: gamma_th * (n_th + 1.0) },
        LindbladJump { kind: JumpKind::Create, ldag_l: &fock.a_adag, rate: gamma_th * n_th },
    ];
    let mut sc = LindbladScratch::new(nf);
    let mut stepper = CptpLindbladStepper::new(nf);
    let mut cand = vec![cx(0.0, 0.0); nf2];

    let mut records: Vec<[f64; 9]> = Vec::with_capacity(times.len());
    let mut max_trace_err = 0.0f64;
    let mut t_cur = 0.0f64;
    let mut failed = false;

    for &t_target in &times {
        let dt_seg = (t_target - t_cur).max(0.0);
        if dt_seg > 0.0 && !failed {
            let n_sub_init = ((dt_seg / dt_base).ceil() as usize).clamp(1, 20_000);
            let mut h = dt_seg / n_sub_init as f64;
            let mut t_in = 0.0f64;
            let mut halvings = 0usize;
            let mut sub_count = 0usize;
            while t_in + 1e-14 * dt_seg < dt_seg {
                if sub_count >= 40_000 {
                    failed = true;
                    break;
                }
                let step_h = h.min(dt_seg - t_in);
                let step_ok = cptp_try_step(
                    &mut stepper,
                    &rho,
                    &mut cand,
                    step_h,
                    None,
                    &jumps,
                    nf,
                    &mut sc,
                );
                if step_ok {
                    rho.copy_from_slice(&cand);
                    t_in += step_h;
                    halvings = 0;
                    sub_count += 1;
                } else {
                    halvings += 1;
                    if halvings > 12 {
                        failed = true;
                        break;
                    }
                    h = 0.5 * step_h;
                }
            }
            t_cur = t_target;
        }
        if failed {
            records.push([t_cur, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN]);
            max_trace_err = f64::NAN;
            continue;
        }

        let tr: f64 = (0..nf).map(|i| rho[i * nf + i].re).sum();
        max_trace_err = crate::util::max_propagating_nan(max_trace_err, (tr - 1.0).abs());
        let purity: f64 = rho.iter().map(|z| z.norm_sqr()).sum();
        let mean_q = expect_real_op(&fock.q_op, &rho, nf);
        let mean_p = expect_real_op(&fock.p_op, &rho, nf);
        let var_q = (expect_real_op(&fock.q2, &rho, nf) - mean_q * mean_q).max(0.0);
        let var_p = (expect_real_op(&fock.p2, &rho, nf) - mean_p * mean_p).max(0.0);
        let dq_dp = (var_q * var_p).sqrt();
        let mean_n = expect_real_op(&fock.n_op, &rho, nf);
        let edge_prob = rho[(nf - 1) * nf + (nf - 1)].re.max(0.0);
        let (s_vn, min_eig) = hermitian_spectrum_stats(&rho, nf);
        if !s_vn.is_finite() || !min_eig.is_finite() || min_eig < -1e-4 {
            failed = true;
            records.push([t_cur, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN]);
            max_trace_err = f64::NAN;
            continue;
        }
        let (_, w_neg, _, _, s_wig_pos) = eval_wigner_grid(&rho, nf, grid_n, lim);
        let ent_gap = (s_wig_pos - s_vn).abs();
        records.push([t_cur, s_vn, s_wig_pos, ent_gap, w_neg, purity, dq_dp, mean_n, edge_prob]);
    }

    let first = records[0];
    let last = *records.last().unwrap_or(&first);
    let mut out = Vec::with_capacity(9 + 9 * records.len());
    out.extend_from_slice(&[
        vac_ent_gap,
        first[4],
        last[4],
        first[1],
        last[1],
        last[3],
        last[6],
        max_trace_err,
        records.len() as f64,
    ]);
    for rec in &records {
        out.extend_from_slice(rec);
    }
    out
}

/// Diagnóstico 2 de Reverse Physics (Carcassi, Thrien y Aidala, quant-ph 2026):
/// demuestra la patología topológica de la norma L² estándar del espacio de Hilbert frente a
/// observables físicos no acotados sobre el oscilador armónico 1D (ħ = ω = m = 1).
///
/// Para |ψ_{ε,n}⟩ = √(1 − ε)|0⟩ + √ε|n⟩ (n ∈ {4, 16, 64, 256}), evalúa dos secuencias:
/// - Secuencia A (ε = 0,005 fija): fidelidad F = 0,995 y d_L2 = 0,0707 constantes, mientras
///   Δ⟨H⟩ = ε·n y la distancia de Wasserstein W_1^(q) de la densidad |ψ(q)|² crecen con n.
/// - Secuencia B (ε_n = 0,2/√n → 0): d_L2 → 0 (convergencia en norma L² de Hilbert!), pero
///   Δ⟨H⟩ = 0,2√n diverge, W_1^(q) no se anula y la norma de grafo H¹ ponderada por energía
///   d_{H1} = √(‖δψ‖² + ⟨δψ|H|δψ⟩) detecta la divergencia física.
///
/// Devuelve `[n_a, n_b, max_quad_err]` seguido de 8 bloques de 7 valores:
/// `[n, eps, d_l2, fidelity, delta_h, w1_q, d_h1]`.
pub fn run_reverse_physics_hilbert_topology() -> Vec<f64> {
    let ns = [4usize, 16, 64, 256];
    let max_n = 256usize;
    let n_q = 3000usize;
    let q_lim = 30.0f64;
    let dq = 2.0 * q_lim / n_q as f64;
    let pi_m14 = PI.powf(-0.25);

    // Evaluamos φ_0(q) y φ_n(q) para n ∈ {4, 16, 64, 256} mediante la recurrencia ortonormal
    // estable de Hermite–Gauss (sin desbordamiento ni bajo flujo).
    let mut phi0 = vec![0.0f64; n_q];
    let mut phi_ns = vec![vec![0.0f64; n_q]; ns.len()];
    for i in 0..n_q {
        let q = -q_lim + (i as f64 + 0.5) * dq;
        let p0 = pi_m14 * (-0.5 * q * q).exp();
        phi0[i] = p0;
        let mut prev2 = p0;
        let mut prev1 = 2.0f64.sqrt() * q * p0;
        for k in 1..max_n {
            let kf = k as f64;
            let next = ((2.0 / (kf + 1.0)).sqrt() * q * prev1) - (kf / (kf + 1.0)).sqrt() * prev2;
            prev2 = prev1;
            prev1 = next;
            let n_cur = k + 1;
            for (slot, &target_n) in ns.iter().enumerate() {
                if n_cur == target_n {
                    phi_ns[slot][i] = next;
                }
            }
        }
    }

    // CDF del estado fundamental P_0(q) = |φ_0(q)|²
    let mut cdf0 = vec![0.0f64; n_q];
    let mut acc0 = 0.0;
    for i in 0..n_q {
        acc0 += phi0[i] * phi0[i] * dq;
        cdf0[i] = acc0;
    }

    let mut max_quad_err = 0.0f64;
    let mut eval_state = |slot: usize, eps: f64| -> [f64; 7] {
        let n = ns[slot] as f64;
        let a = (1.0 - eps).sqrt();
        let b = eps.sqrt();
        let d_l2 = (2.0 * (1.0 - a)).max(0.0).sqrt();
        let fidelity = 1.0 - eps;
        let delta_h = eps * n; // exacto: ⟨H⟩ − E_0 = ε·n (también W_1 en espectro de H)
        // Norma de grafo H¹: ‖δψ‖² + ⟨δψ|H|δψ⟩ con δψ = (a − 1)|0⟩ + b|n⟩
        let d0 = a - 1.0;
        let d_h1 = (d0 * d0 * (1.0 + 0.5) + eps * (1.0 + n + 0.5)).sqrt();

        // Integración numérica de la densidad espacial |ψ(q)|²: W_1^(q) y comprobación de Δ⟨q²⟩ = ε·n
        let mut acc = 0.0;
        let mut w1_q = 0.0;
        let mut q2_mean = 0.0;
        let pn = &phi_ns[slot];
        for i in 0..n_q {
            let q = -q_lim + (i as f64 + 0.5) * dq;
            let psi = a * phi0[i] + b * pn[i];
            let prob = psi * psi;
            acc += prob * dq;
            w1_q += (acc - cdf0[i]).abs() * dq;
            q2_mean += q * q * prob * dq;
        }
        let dq2_err = ((q2_mean - 0.5) - eps * n).abs();
        max_quad_err = max_quad_err.max(dq2_err);
        [n, eps, d_l2, fidelity, delta_h, w1_q, d_h1]
    };

    let mut out = vec![ns.len() as f64, ns.len() as f64, 0.0];
    // Secuencia A: ε fija = 0,005
    for slot in 0..ns.len() {
        out.extend_from_slice(&eval_state(slot, 0.005));
    }
    // Secuencia B: ε_n = 0,2 / √n → 0
    for (slot, &n) in ns.iter().enumerate() {
        let eps = 0.2 / (n as f64).sqrt();
        out.extend_from_slice(&eval_state(slot, eps));
    }
    out[2] = max_quad_err;
    out
}

/// Diagnóstico 3 de Reverse Physics (Carcassi, Thrien y Aidala, quant-ph 2026):
/// verifica numéricamente que una medida proyectiva no selectiva (regla de Lüders general con
/// subespacios degenerados) equivale a un proceso de equilibración de Lindblad con disipador
/// hermítico L = √γ·Â, frente al control unitario reversible (γ = 0, H ≠ 0) que conserva S_vN = 0.
///
/// Sistema de M = 6 niveles con observable degenerado Â = U·diag(−1, −1, 0, 0, +1, +1)·Uᵀ en base
/// rotada no diagonal:
/// - Las coherencias entre subespacios distintos decaen exponencialmente hasta 0.
/// - Las coherencias internas dentro de cada bloque degenerado se conservan (Lüders exacto).
/// - Las probabilidades de Born p_k = Tr(P_k ρ) son invariantes exactos.
/// - S_vN(ρ(t)) crece de forma monótona de 0 a H_Born = −Σ_k p_k ln p_k.
///
/// Devuelve cabecera de 10 valores:
/// `[dist_luders_final, deg_coherence_err, born_prob_err, s_vn_init, s_vn_final, h_born_exact,
/// s_monotone_violation, max_trace_err, s_unitary_max, n_pts]`
/// seguida de `n_pts` cuaternas `[t, s_vn, dist_luders, purity]`.
pub fn run_reverse_physics_lindblad_measurement(gamma: f64, t_max: f64) -> Vec<f64> {
    let gamma = clamp_finite(gamma, 0.1, 20.0, 2.5);
    let t_max = clamp_finite(t_max, 0.5, 40.0, 12.0);
    let m = 6usize;
    let m2 = m * m;

    // Matriz ortogonal 6×6 no trivial U mediante producto de rotaciones de Givens
    let mut u = vec![0.0f64; m2];
    for i in 0..m {
        u[i * m + i] = 1.0;
    }
    let givens = [
        (0usize, 1usize, 0.53f64),
        (2, 3, -0.71),
        (4, 5, 0.42),
        (1, 2, 0.88),
        (3, 4, -0.64),
        (0, 5, 0.37),
        (1, 4, -0.49),
    ];
    for &(p, q, th) in &givens {
        let (c, s) = (th.cos(), th.sin());
        for row in 0..m {
            let up = u[row * m + p];
            let uq = u[row * m + q];
            u[row * m + p] = c * up - s * uq;
            u[row * m + q] = s * up + c * uq;
        }
    }

    let eig_a = [-1.0f64, -1.0, 0.0, 0.0, 1.0, 1.0];
    let mut a_op = vec![cx(0.0, 0.0); m2];
    let mut projs = vec![vec![cx(0.0, 0.0); m2]; 3];
    for i in 0..m {
        for j in 0..m {
            let mut sum_a = 0.0;
            for k in 0..m {
                let prod = u[i * m + k] * u[j * m + k];
                sum_a += eig_a[k] * prod;
                projs[k / 2][i * m + j] += cx(prod, 0.0);
            }
            a_op[i * m + j] = cx(sum_a, 0.0);
        }
    }

    // Estado puro inicial |ψ₀⟩ con fases complejas y coherencias en todos los bloques
    let raw_psi = [
        cx(0.42, 0.19),
        cx(-0.27, 0.36),
        cx(0.51, -0.14),
        cx(0.22, 0.31),
        cx(-0.18, -0.25),
        cx(0.24, 0.12),
    ];
    let nrm = raw_psi.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    let psi0: Vec<C> = raw_psi.iter().map(|&z| z / nrm).collect();

    let mut rho0 = vec![cx(0.0, 0.0); m2];
    for i in 0..m {
        for j in 0..m {
            rho0[i * m + j] = psi0[i] * psi0[j].conj();
        }
    }

    // Estado objetivo exacto de Lüders: ρ_Lüders = Σ_k P_k ρ(0) P_k y entropía de Born
    let mut rho_luders = vec![cx(0.0, 0.0); m2];
    let mut born_p = [0.0f64; 3];
    for k in 0..3 {
        let block = mat_mul(&mat_mul(&projs[k], &rho0, m), &projs[k], m);
        let pk: f64 = (0..m).map(|i| block[i * m + i].re).sum();
        born_p[k] = pk;
        for (dst, &val) in rho_luders.iter_mut().zip(&block) {
            *dst += val;
        }
    }
    let h_born_exact: f64 = born_p.iter().filter(|&&p| p > 1e-15).map(|&p| -p * p.ln()).sum();

    let frob_dist = |x: &[C], y: &[C]| -> f64 {
        x.iter().zip(y).map(|(a, b)| (*a - *b).norm_sqr()).sum::<f64>().sqrt()
    };

    // Solución espectral analítica exacta de dρ/dt = γ (Â ρ Â − ½ {Â², ρ}) en la base propia U de Â:
    //   (Uᵀ ρ(t) U)_{pq} = exp(−½ γ (a_p − a_q)² t) · (Uᵀ ρ(0) U)_{pq}.
    // Exactamente CPTP y en O(1) por muestra frente a 12 000 pasos RK4.
    let mut psi_eig = vec![cx(0.0, 0.0); m];
    for p in 0..m {
        let mut s = cx(0.0, 0.0);
        for i in 0..m {
            s += psi0[i] * u[i * m + p];
        }
        psi_eig[p] = s;
    }
    let mut rho_eig0 = vec![cx(0.0, 0.0); m2];
    let mut rho_luders_eig = vec![cx(0.0, 0.0); m2];
    let mut decay_rate = vec![0.0f64; m2];
    for p in 0..m {
        for q in 0..m {
            let v = psi_eig[p] * psi_eig[q].conj();
            rho_eig0[p * m + q] = v;
            let da = eig_a[p] - eig_a[q];
            decay_rate[p * m + q] = 0.5 * gamma * da * da;
            if p / 2 == q / 2 {
                rho_luders_eig[p * m + q] = v;
            }
        }
    }

    let n_samples = 40usize;
    let mut rho_eig = rho_eig0.clone();
    let s_vn_init = von_neumann_entropy_hermitian(&rho_eig, m);
    let mut s_prev = s_vn_init;
    let mut s_monotone_violation = 0.0f64;
    let mut max_trace_err = 0.0f64;
    let mut series: Vec<[f64; 4]> = Vec::with_capacity(n_samples + 1);
    let pur0: f64 = rho_eig.iter().map(|z| z.norm_sqr()).sum();
    series.push([0.0, s_vn_init, frob_dist(&rho_eig, &rho_luders_eig), pur0]);

    for step in 1..=n_samples {
        let t = t_max * (step as f64 / n_samples as f64);
        for idx in 0..m2 {
            let d = decay_rate[idx];
            rho_eig[idx] = if d == 0.0 { rho_eig0[idx] } else { rho_eig0[idx] * (-d * t).exp() };
        }
        let tr: f64 = (0..m).map(|i| rho_eig[i * m + i].re).sum();
        max_trace_err = max_trace_err.max((tr - 1.0).abs());
        let s_cur = von_neumann_entropy_hermitian(&rho_eig, m);
        if s_cur < s_prev {
            s_monotone_violation = s_monotone_violation.max(s_prev - s_cur);
        }
        s_prev = s_cur;
        let pur: f64 = rho_eig.iter().map(|z| z.norm_sqr()).sum();
        series.push([t, s_cur, frob_dist(&rho_eig, &rho_luders_eig), pur]);
    }

    // Rotamos ρ(t_max) de vuelta a la base original: ρ = U ρ_eig Uᵀ
    let u_c: Vec<C> = u.iter().map(|&v| cx(v, 0.0)).collect();
    let mut tmp_u = vec![cx(0.0, 0.0); m2];
    let mut rho = vec![cx(0.0, 0.0); m2];
    mat_mul_into(&u_c, &rho_eig, m, &mut tmp_u);
    mat_mul_dag_hermitian_into(&tmp_u, &u_c, m, &mut rho);
    let tr_final: f64 = (0..m).map(|i| rho[i * m + i].re).sum();
    max_trace_err = max_trace_err.max((tr_final - 1.0).abs());

    let dist_luders_final = frob_dist(&rho, &rho_luders);
    let s_vn_final = von_neumann_entropy_hermitian(&rho, m);
    let mut deg_coherence_err = 0.0f64;
    let mut born_prob_err = 0.0f64;
    for k in 0..3 {
        let blk_f = mat_mul(&mat_mul(&projs[k], &rho, m), &projs[k], m);
        let blk_0 = mat_mul(&mat_mul(&projs[k], &rho0, m), &projs[k], m);
        deg_coherence_err = deg_coherence_err.max(frob_dist(&blk_f, &blk_0));
        let pk_f: f64 = (0..m).map(|i| blk_f[i * m + i].re).sum();
        born_prob_err = born_prob_err.max((pk_f - born_p[k]).abs());
    }

    // Control unitario reversible (γ = 0, H no conmuta con Â): entropía S_vN = 0 constante
    let mut h_ctrl = a_op.clone();
    for i in 0..(m - 1) {
        h_ctrl[i * m + (i + 1)] += cx(0.35, 0.12);
        h_ctrl[(i + 1) * m + i] += cx(0.35, -0.12);
    }
    let mut s_unitary_max = 0.0f64;
    for frac in [0.25f64, 0.5, 0.75, 1.0] {
        let m_iht: Vec<C> = h_ctrl.iter().map(|&z| cx(0.0, -frac * t_max) * z).collect();
        let u_t = expm_c64(&m_iht, m);
        let u_dag = mat_dag(&u_t, m);
        let rho_u = mat_mul(&mat_mul(&u_t, &rho0, m), &u_dag, m);
        s_unitary_max = s_unitary_max.max(von_neumann_entropy_hermitian(&rho_u, m));
    }

    let mut out = Vec::with_capacity(10 + 4 * series.len());
    out.extend_from_slice(&[
        dist_luders_final,
        deg_coherence_err,
        born_prob_err,
        s_vn_init,
        s_vn_final,
        h_born_exact,
        s_monotone_violation,
        max_trace_err,
        s_unitary_max,
        series.len() as f64,
    ]);
    for pt in &series {
        out.extend_from_slice(pt);
    }
    out
}

// ================================================================== 4. Superoscilación de tiempo propio (Aharonov y Elitzur, 2026)

/// Amplitud de supervivencia A(τ) para línea lorentziana con corte lorentziano Λ (Ec. 17 de
/// arXiv:2611.12971): `A(τ) = [Λ exp(−Γ|τ|/2) − (Γ/2) exp(−Λ|τ|)] / (Λ − Γ/2)`.
#[inline]
pub(crate) fn lorentz_cutoff_survival(tau: f64, gamma: f64, lambda: f64) -> f64 {
    let t = tau.abs();
    let hg = 0.5 * gamma;
    let diff = lambda - hg;
    if diff.abs() <= 1e-12 * (lambda + hg).max(1.0) {
        let avg = 0.5 * (lambda + hg);
        (1.0 + avg * t) * (-avg * t).exp()
    } else {
        (lambda * (-hg * t).exp() - hg * (-lambda * t).exp()) / diff
    }
}

/// Déficit exacto `1 − A(τ)` sin cancelación catastrófica para `Λ|τ| ≪ 1` (incluso δ ~ 10⁻²⁵):
/// el término lineal en `τ` se cancela analíticamente, dejando `½ ΔH² τ² = ¼ Γ Λ τ² + O(τ³)`.
#[inline]
pub(crate) fn lorentz_cutoff_one_minus_a(tau: f64, gamma: f64, lambda: f64) -> f64 {
    let t = tau.abs();
    let hg = 0.5 * gamma;
    let lt = lambda * t;
    if lt < 1.0e-3 && hg * t < 1.0e-3 {
        // Serie exacta: (Λ(1 − e^{−gt}) − hg(1 − e^{−lt})) / (Λ − hg)
        //   = hg·Λ·t²/2 · [1 − (Λ + hg) t / 3 + (Λ² + Λ·hg + hg²) t² / 12 − …]
        let s1 = (lambda + hg) * t / 3.0;
        let s2 = (lambda * lambda + lambda * hg + hg * hg) * t * t / 12.0;
        let s3 = (lambda * lambda * lambda + lambda * lambda * hg + lambda * hg * hg + hg * hg * hg) * t * t * t / 60.0;
        0.5 * hg * lambda * t * t * (1.0 - s1 + s2 - s3)
    } else {
        let diff = lambda - hg;
        if diff.abs() <= 1e-12 * (lambda + hg).max(1.0) {
            let avg = 0.5 * (lambda + hg);
            1.0 - (1.0 + avg * t) * (-avg * t).exp()
        } else {
            (-lambda * (-hg * t).exp_m1() + hg * (-lt).exp_m1()) / diff
        }
    }
}

#[inline]
fn sinhc(u: f64) -> f64 {
    let a = u.abs();
    if a < 1.0e-4 {
        let u2 = u * u;
        1.0 + u2 / 6.0 + (u2 * u2) / 120.0
    } else {
        u.sinh() / u
    }
}

/// Evalúa exactamente la fracción excitada post-seleccionada `p_exc(f)` (Ec. 15–16 de
/// arXiv:2611.12971) para 2 ramas (`α_{1,2} = ᾱ ∓ δ`, `c_{1,2} = (1 ∓ K)/2`, `α_w = ᾱ − Kδ`)
/// y `n_atoms` átomos idénticos en la celda, devolviendo `(p_exc, denom, p_f_exact)`.
/// Usa la identidad exacta con `sinhc(u) = sinh(u)/u` y `expm1` para evitar cancelación
/// catastrófica tanto en el numerador como en el denominador hasta `δ ~ 10⁻²⁵`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn two_branch_lorentz_p_exc(
    tau_0: f64,
    t_run: f64,
    alpha_bar: f64,
    delta: f64,
    alpha_w: f64,
    gamma: f64,
    lambda: f64,
    n_atoms: f64,
) -> (f64, f64, f64) {
    if !delta.is_finite() || delta <= 0.0 || !lambda.is_finite() || !gamma.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let k_amp = (alpha_bar - alpha_w) / delta.max(1e-30);
    let t_mid = tau_0 + alpha_bar * t_run;
    let h = (delta * t_run).abs();
    let hg = 0.5 * gamma;
    let num_amp = if t_mid > h && lambda > hg + 1e-12 * (lambda + hg).max(1.0) {
        // Identidad analítica exacta sin cancelación ni overflow para T > h > 0 (incluso con λ·h > 709.78):
        //   ½(A(T−h) + A(T+h)) + ½K(A(T−h) − A(T+h)), con A(u) = e^{-hg·u}·[1 − (hg/den_lg)·expm1(−den_lg·u)] ≥ 0.
        let den_lg = lambda - hg;
        let u_m = t_mid - h;
        let u_p = t_mid + h;
        let surv_pos = |u: f64| -> f64 {
            (-hg * u).exp() * (1.0 - (hg / den_lg) * (-den_lg * u).exp_m1())
        };
        let sym = 0.5 * (surv_pos(u_m) + surv_pos(u_p));
        let antisym = if lambda * h <= 100.0 && hg * h <= 100.0 {
            let e_g = (-hg * t_mid).exp();
            let sh_g = sinhc(hg * h);
            let sh_l = sinhc(lambda * h);
            let diff_bracket = e_g * ((sh_g - sh_l) - sh_l * (-den_lg * t_mid).exp_m1());
            (alpha_bar - alpha_w) * t_run * (hg * lambda / den_lg) * diff_bracket
        } else if h > 0.0 {
            0.5 * ((alpha_bar - alpha_w) * t_run / h) * (surv_pos(u_m) - surv_pos(u_p))
        } else {
            0.0
        };
        sym + antisym
    } else {
        let a1 = lorentz_cutoff_survival(t_mid - h, gamma, lambda);
        let a2 = lorentz_cutoff_survival(t_mid + h, gamma, lambda);
        0.5 * (a1 + a2) + 0.5 * k_amp * (a1 - a2)
    };
    let num = num_amp * num_amp;
    // Solapamiento entre ramas para N átomos: 1 − (1 − ε)^N = −expm1(N · ln1p(−ε)), sin cancelación
    let eps = lorentz_cutoff_one_minus_a(2.0 * delta * t_run, gamma, lambda).clamp(0.0, 1.0);
    let one_minus_a_n = if eps >= 1.0 {
        if n_atoms > 0.0 { 1.0 } else { 0.0 }
    } else {
        -(n_atoms * (-eps).ln_1p()).exp_m1()
    };
    let denom = (1.0 + 0.5 * (k_amp * k_amp - 1.0) * one_minus_a_n).max(1e-30);
    let p_exc = (num / denom).clamp(0.0, 1.0);
    // Probabilidad exacta de post-selección para preparación óptima |⟨f|i⟩|² = 1/(1 + K²):
    let pf_exact = denom / (1.0 + k_amp * k_amp);
    (p_exc, denom, pf_exact)
}

/// Baño unitario microscópico discreto en red 1D (cadena tight-binding de `m_bath` sitios con
/// salto `j_hop` ⇒ espectro estrictamente acotado `|E| ≤ 2 J_hop`, acoplado al átomo con fuerza `g`).
/// Devuelve `(autovalores E_ν, pesos |⟨e,0|E_ν⟩|²)` mediante `diag_sym_tridiag` O(N²).
pub(crate) fn build_bounded_lattice_bath_spectrum(m_bath: usize, j_hop: f64, g_coup: f64) -> (Vec<f64>, Vec<f64>) {
    let dim = m_bath + 1;
    let alphas = vec![0.0f64; dim];
    let mut betas = vec![-j_hop; m_bath];
    if m_bath > 0 {
        // Sitio 0 = átomo excitado |e, 0⟩; sitios 1..=m_bath = modos de red del campo de radiación
        betas[0] = g_coup;
    }
    let (evals, evecs) = diag_sym_tridiag(&alphas, &betas);
    let mut weights = Vec::with_capacity(dim);
    for vec in evecs.iter().take(dim) {
        let c0 = vec[0];
        weights.push(c0 * c0);
    }
    (evals, weights)
}

/// Evalúa exactamente la amplitud de supervivencia compleja `A_lat(τ) = Σ_ν w_ν exp(−i E_ν τ)`
/// sobre el espectro discreto acotado.
#[inline]
pub(crate) fn eval_lattice_survival(evals: &[f64], weights: &[f64], tau: f64) -> C {
    let mut re = 0.0;
    let mut im = 0.0;
    for (&e, &w) in evals.iter().zip(weights.iter()) {
        let (s, c) = (e * tau).sin_cos();
        re += w * c;
        im -= w * s;
    }
    cx(re, im)
}

/// Evalúa la evolución condicional superoscilatoria de Berry con `n_steps + 1` ramas estrictamente
/// hacia delante `α_k = ᾱ + δ·(2k − N)/N` (Ec. 5 y Ec. 15 de arXiv:2611.12971) sobre el baño
/// unitario de red acotado. Devuelve `(p_exc, denom, p_f_opt, kappa_1)`.
#[allow(clippy::too_many_arguments)]
fn berry_n_branch_lattice_eval(
    evals: &[f64],
    weights: &[f64],
    tau_0: f64,
    t_run: f64,
    alpha_bar: f64,
    delta: f64,
    alpha_w: f64,
    n_steps: usize,
) -> (f64, f64, f64, f64) {
    let n = n_steps.max(1);
    let a = (alpha_w - alpha_bar) / delta.max(1e-12);
    let p_plus = 0.5 * (1.0 + a);
    let p_minus = 0.5 * (1.0 - a);
    // Suma L1 exacta κ₁ = Σ_k |c_k| con c_k = C(N, k) p_plus^k p_minus^{N-k}
    let mut binom = 1.0f64;
    let mut kappa_1 = 0.0f64;
    for k in 0..=n {
        if k > 0 {
            binom = binom * (n + 1 - k) as f64 / k as f64;
        }
        let ck = binom * p_plus.powi(k as i32) * p_minus.powi((n - k) as i32);
        kappa_1 += ck.abs();
    }
    // Evaluación directa en base de autoestados (exacta y sin coste cuadrático en N):
    //   g(E) = Σ_k c_k exp(−i α_k E t) = exp(−i ᾱ E t) · (cos(δ E t / N) − i a sin(δ E t / N))^N
    //   Numerador = |Σ_ν w_ν g(E_ν) exp(−i E_ν τ_0)|²
    //   Denominador = Σ_ν w_ν |g(E_ν)|²
    // (Equivalente algebraicamente a la Ec. 15, pero con máxima estabilidad en f64!)
    let mut num_re = 0.0;
    let mut num_im = 0.0;
    let mut denom = 0.0;
    for (&e, &w) in evals.iter().zip(weights.iter()) {
        let theta = delta * e * t_run / n as f64;
        let (st, ct) = theta.sin_cos();
        let base = cx(ct, -a * st);
        // base^n por exponenciación binaria
        let mut pow = cx(1.0, 0.0);
        let mut b = base;
        let mut p = n;
        while p > 0 {
            if p & 1 == 1 {
                pow *= b;
            }
            b *= b;
            p >>= 1;
        }
        let (sb, cb) = (alpha_bar * e * t_run).sin_cos();
        let g_e = pow * cx(cb, -sb);
        denom += w * g_e.norm_sqr();
        let (s0, c0) = (e * tau_0).sin_cos();
        let prod = g_e * cx(c0, -s0);
        num_re += w * prod.re;
        num_im += w * prod.im;
    }
    let num = num_re * num_re + num_im * num_im;
    let p_exc = if denom > 1e-30 { (num / denom).clamp(0.0, 1.0) } else { 0.0 };
    // Probabilidad óptima de post-selección P_f = denom / (Σ |c_k|)² (saturando Cauchy–Schwarz)
    let pf_opt = denom / (kappa_1 * kappa_1).max(1e-30);
    (p_exc, denom, pf_opt, kappa_1)
}

/// Prioridad 2 (Aharonov y Elitzur, arXiv:2611.12971):
/// 1) Reproducción exacta de la Fig. 2 con amplitud lorentziana con corte Λ (`τ_c = 1/Λ`):
///    testigo proyectivo `p_exc(f) > |A(τ_0)|²` con 2 ramas, cruce en `τ_0 ≈ 1,2 τ_c`, fracaso
///    inmediato en el control estrictamente Markoviano (Lindblad, Λ → ∞), umbral informacional
///    de `N_atoms` (Ec. 23) y conservación del ensamble total / Cauchy–Schwarz (Ec. 24).
/// 2) Baño unitario microscópico de red 1D (`M = 80`, espectro estrictamente acotado `|E| ≤ 2 J_b`):
///    a `τ_0 = 4 τ_c` (pasado el tiempo de memoria), 2 ramas fracasan, mientras la superoscilación
///    de Berry de `N` ramas recupera el testigo a coste exponencial `P_f ∝ |a|^{-2N}`.
pub fn run_proper_time_superoscillation(lambda_ratio: f64, n_multi: usize) -> Vec<f64> {
    let gamma = 1.0f64;
    let lr = clamp_finite(lambda_ratio, 100.0, 1.0e6, 1.0e4);
    let lambda = lr * gamma;
    let tau_c = 1.0 / lambda;
    let delta = 1.0e-6;
    let alpha_bar = 1.0;

    // 1. Curva logarítmica tipo Fig. 2: τ_0 / τ_c ∈ [10⁻², 10³] con t = τ_0 / 10 y α_w t = −τ_0
    let n_curve = 31usize;
    let mut curve = Vec::with_capacity(3 * n_curve);
    let mut prev_ratio = 0.0f64;
    let mut prev_margin = 0.0f64;
    let mut tau_cross_over_tau_c = f64::NAN;
    for i in 0..n_curve {
        let log_r = -2.0 + 5.0 * i as f64 / (n_curve - 1) as f64;
        let ratio = 10.0f64.powf(log_r);
        let tau_0 = ratio * tau_c;
        let t_run = 0.1 * tau_0;
        let alpha_w = -tau_0 / t_run;
        let a_ins = lorentz_cutoff_survival(tau_0, gamma, lambda);
        let p_ins = a_ins * a_ins;
        let dec_ins = (1.0 - p_ins).max(1e-16);
        let (p_post, _, _) = two_branch_lorentz_p_exc(tau_0, t_run, alpha_bar, delta, alpha_w, gamma, lambda, 1.0);
        let dec_post = (1.0 - p_post).max(1e-16);
        let margin = p_post - p_ins;
        if i > 0 && prev_margin > 0.0 && margin <= 0.0 && tau_cross_over_tau_c.is_nan() {
            // Bisección fina del cruce exacto p_exc(f) = |A(τ_0)|²
            let mut lo = prev_ratio;
            let mut hi = ratio;
            for _ in 0..45 {
                let mid = 0.5 * (lo + hi);
                let tm = mid * tau_c;
                let tr = 0.1 * tm;
                let am = lorentz_cutoff_survival(tm, gamma, lambda);
                let (pm, _, _) = two_branch_lorentz_p_exc(tm, tr, alpha_bar, delta, -tm / tr, gamma, lambda, 1.0);
                if pm > am * am {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            tau_cross_over_tau_c = 0.5 * (lo + hi);
        }
        prev_ratio = ratio;
        prev_margin = margin;
        curve.extend_from_slice(&[log_r, dec_ins.log10(), dec_post.log10()]);
    }

    // Puntos de referencia corto (0,2 τ_c) y largo (100 τ_c)
    let eval_at = |ratio: f64| -> (f64, f64, f64) {
        let t0 = ratio * tau_c;
        let tr = 0.1 * t0;
        let a0 = lorentz_cutoff_survival(t0, gamma, lambda);
        let (pp, _, pf) = two_branch_lorentz_p_exc(t0, tr, alpha_bar, delta, -t0 / tr, gamma, lambda, 1.0);
        (1.0 - a0 * a0, 1.0 - pp, pf)
    };
    let (p_dec_ins_short, p_dec_post_short, pf_short) = eval_at(0.2);
    let (p_dec_ins_long, p_dec_post_long, _) = eval_at(100.0);

    // Control estrictamente Markoviano (Lindblad puro: A(τ) = exp(−Γ|τ|/2), Λ → ∞):
    // 1 − A(2δt) = Γδt es LINEAL en δt ⇒ denominador ~ 1 + ½ K² Γ δ t = 1 + ½ K (ᾱ − α_w) Γ t ≫ 1!
    let t0_m = 0.2 * tau_c;
    let tr_m = 0.1 * t0_m;
    let k_m = (alpha_bar + t0_m / tr_m) / delta;
    // Evaluar sin cancelación catastrófica en `λ_ratio ~ 1e6`: a₁ − a₂ = 2·a_mid·sinh(u)
    let a_mid_m = (-0.5 * gamma * (t0_m + alpha_bar * tr_m)).exp();
    let u_m = 0.5 * gamma * delta * tr_m;
    let amp_m = a_mid_m * (u_m.cosh() + k_m * u_m.sinh());
    let num_m = amp_m * amp_m;
    let den_m = 1.0 + 0.5 * (k_m * k_m - 1.0) * (-(-gamma * delta * tr_m).exp_m1());
    let p_exc_markov = num_m / den_m;
    let markov_margin = p_exc_markov - (-gamma * t0_m).exp();

    // Umbral informacional de N átomos (Ec. 23) en τ_0 = 0,5 τ_c:
    let t0_na = 0.5 * tau_c;
    let tr_na = 0.1 * t0_na;
    let aw_na = -t0_na / tr_na;
    let dh2 = 0.5 * gamma * lambda;
    let n_atom_crit = 1.0 / (dh2 * ((alpha_bar - aw_na) * tr_na).powi(2)).max(1e-30);
    let (p_exc_1atom, _, _) = two_branch_lorentz_p_exc(t0_na, tr_na, alpha_bar, delta, aw_na, gamma, lambda, 1.0);
    let (p_exc_over_ncrit, _, _) =
        two_branch_lorentz_p_exc(t0_na, tr_na, alpha_bar, delta, aw_na, gamma, lambda, 4.0 * n_atom_crit);

    // Cota termodinámica de Cauchy–Schwarz / no-señalización (Ec. 24) en τ_0 = 0,2 τ_c:
    let t0_cs = 0.2 * tau_c;
    let tr_cs = 0.1 * t0_cs;
    let a_b1 = lorentz_cutoff_survival(t0_cs + (alpha_bar - delta) * tr_cs, gamma, lambda);
    let a_b2 = lorentz_cutoff_survival(t0_cs + (alpha_bar + delta) * tr_cs, gamma, lambda);
    let p_exc_ensemble = 0.5 * (a_b1 * a_b1 + a_b2 * a_b2);
    let p_joint_post_exc = pf_short * (1.0 - p_dec_post_short);
    let cauchy_schwarz_margin = p_exc_ensemble - p_joint_post_exc;

    // 2. Baño unitario microscópico discreto en red 1D (M = 80, J_b = 1, g = 0,55, |E| ≤ 2,0):
    let (evals, weights) = build_bounded_lattice_bath_spectrum(80, 1.0, 0.55);
    let lat_tau_c = 0.5; // 1 / Λ_lat con Λ_lat = 2 J_b = 2,0
    let lat_tau_0 = 2.0; // 4 · τ_c (pasado el tiempo de memoria del baño discreto)
    let lat_t_run = 1.0;
    let lat_alpha_bar = 1.0;
    let lat_delta = 0.9; // todas las ramas en [0,1; 1,9] > 0 (estrictamente hacia delante)
    let lat_alpha_w = -lat_tau_0 / lat_t_run; // −2,0 (reversión completa α_w t = −τ_0)
    let lat_p_exc_ins = eval_lattice_survival(&evals, &weights, lat_tau_0).norm_sqr();
    let (lat_p_exc_2br, _, lat_pf_2br, _) =
        berry_n_branch_lattice_eval(&evals, &weights, lat_tau_0, lat_t_run, lat_alpha_bar, lat_delta, lat_alpha_w, 1);
    let nm = n_multi.clamp(6, 12);
    let (lat_p_exc_multi, _, lat_pf_multi, lat_kappa1_multi) =
        berry_n_branch_lattice_eval(&evals, &weights, lat_tau_0, lat_t_run, lat_alpha_bar, lat_delta, lat_alpha_w, nm);

    let mut out = Vec::with_capacity(20 + curve.len());
    out.extend_from_slice(&[
        lr,
        tau_cross_over_tau_c,
        p_dec_ins_short,
        p_dec_post_short,
        p_dec_ins_long,
        p_dec_post_long,
        markov_margin,
        n_atom_crit,
        p_exc_1atom,
        p_exc_over_ncrit,
        cauchy_schwarz_margin,
        lat_tau_c,
        lat_p_exc_ins,
        lat_p_exc_2br,
        lat_p_exc_multi,
        lat_pf_2br.max(1e-300).log10(),
        lat_pf_multi.max(1e-300).log10(),
        lat_kappa1_multi,
        n_curve as f64,
        nm as f64,
    ]);
    out.extend_from_slice(&curve);
    out
}

#[cfg(test)]
mod ola1_matmul_tests {
    use super::*;

    #[test]
    fn matmul_undersized_slices_do_not_panic() {
        let a = vec![cx(1.0, 0.0); 3];
        let b = vec![cx(1.0, 0.0); 4];
        let mut out = vec![cx(2.0, 0.0); 4];
        mat_mul_into(&a, &b, 2, &mut out);
        mat_mul_dag_hermitian_into(&a, &b, 2, &mut out);
        assert_eq!(out[0], cx(2.0, 0.0));
    }

    #[test]
    fn cptp_prepare_failure_invalidates_overwritten_slot_cache() {
        // CRIT-02: tras poblar ambas ranuras LRU con h1 y h2, un fallo en prepare(h3)
        // sobre la ranura `other` debe invalidar `cached_h` para evitar falsos *cache hits*
        // con operadores de Kraus híbridos al reutilizar h2.
        let nf = 6usize;
        let nf2 = nf * nf;
        let mut h_diag = vec![cx(0.0, 0.0); nf2];
        for i in 0..nf {
            h_diag[i * nf + i] = cx(i as f64 + 0.5, 0.0);
        }
        let mut ldag_a = vec![cx(0.0, 0.0); nf2];
        let mut ldag_ad = vec![cx(0.0, 0.0); nf2];
        for i in 0..nf {
            ldag_a[i * nf + i] = cx(i as f64, 0.0);
            if i + 1 < nf {
                ldag_ad[i * nf + i] = cx((i + 1) as f64, 0.0);
            }
        }
        let jumps_diag = [
            LindbladJump { kind: JumpKind::Annihilate, rate: 0.4, ldag_l: &ldag_a },
            LindbladJump { kind: JumpKind::Create, rate: 0.15, ldag_l: &ldag_ad },
        ];
        let mut sc = LindbladScratch::new(nf);
        let mut stepper = CptpLindbladStepper::new(nf);
        assert!(stepper.prepare(0.01, Some(&h_diag), &jumps_diag, &mut sc));
        assert!(stepper.prepare(0.02, Some(&h_diag), &jumps_diag, &mut sc));
        assert!(stepper.prepare(0.01, Some(&h_diag), &jumps_diag, &mut sc));
        // Ahora active=0 (h=0.01) y other=1 (h=0.02); h3=5.0 sobrescribe slot 1 y falla en r_ii.
        let recomputes_before = stepper.prepare_recomputes;
        assert!(!stepper.prepare(5.0, Some(&h_diag), &jumps_diag, &mut sc));
        assert!(
            stepper.slots[1].cached_h <= 0.0,
            "la ranura sobrescrita debe quedar invalidada tras fallo de prepare"
        );
        // Al pedir de nuevo h2=0.02 DEBE recomputar (no usar caché corrupto) y coincidir con un stepper fresco.
        assert!(stepper.prepare(0.02, Some(&h_diag), &jumps_diag, &mut sc));
        assert_eq!(stepper.prepare_recomputes, recomputes_before + 2);

        let mut rho = vec![cx(0.0, 0.0); nf2];
        rho[2 * nf + 2] = cx(0.6, 0.0);
        rho[3 * nf + 3] = cx(0.4, 0.0);
        rho[2 * nf + 3] = cx(0.2, -0.1);
        rho[3 * nf + 2] = cx(0.2, 0.1);
        let mut out_cached = vec![cx(0.0, 0.0); nf2];
        let mut out_fresh = vec![cx(0.0, 0.0); nf2];
        stepper.step(&rho, &mut out_cached, 0.02, &jumps_diag, &mut sc);

        let mut fresh = CptpLindbladStepper::new(nf);
        assert!(fresh.prepare(0.02, Some(&h_diag), &jumps_diag, &mut sc));
        fresh.step(&rho, &mut out_fresh, 0.02, &jumps_diag, &mut sc);

        let tr: f64 = (0..nf).map(|i| out_cached[i * nf + i].re).sum();
        assert!((tr - 1.0).abs() < 1e-12, "CPTP trace drift: {tr}");
        let max_diff = out_cached
            .iter()
            .zip(&out_fresh)
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-12, "cached Kraus diverged from fresh stepper: {max_diff}");

        // También verificar la ruta no diagonal (PositionQ + H no diagonal)
        let mut q2 = vec![cx(0.0, 0.0); nf2];
        for i in 0..nf {
            q2[i * nf + i] = cx(i as f64 + 0.5, 0.0);
            if i + 2 < nf {
                let c = 0.5 * (((i + 1) * (i + 2)) as f64).sqrt();
                q2[i * nf + (i + 2)] = cx(c, 0.0);
                q2[(i + 2) * nf + i] = cx(c, 0.0);
            }
        }
        let jumps_nd = [LindbladJump { kind: JumpKind::PositionQ, rate: 0.3, ldag_l: &q2 }];
        let mut st_nd = CptpLindbladStepper::new(nf);
        assert!(st_nd.prepare(0.005, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(st_nd.prepare(0.01, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(st_nd.prepare(0.005, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(!st_nd.prepare(10.0, Some(&h_diag), &jumps_nd, &mut sc));
        assert!(st_nd.slots[1].cached_h <= 0.0);
        assert!(st_nd.prepare(0.01, Some(&h_diag), &jumps_nd, &mut sc));
        let mut nd_out = vec![cx(0.0, 0.0); nf2];
        st_nd.step(&rho, &mut nd_out, 0.01, &jumps_nd, &mut sc);
        let tr_nd: f64 = (0..nf).map(|i| nd_out[i * nf + i].re).sum();
        assert!((tr_nd - 1.0).abs() < 1e-12, "non-diag CPTP trace drift: {tr_nd}");
    }
}
