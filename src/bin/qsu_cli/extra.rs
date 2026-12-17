//! Subcomando `reverse-physics` (Fase 14 — Carcassi, Aidala et al. 2026).

use crate::common::CliCtx;
use qca_spacetime_lab::batch;
use std::time::Instant;

pub fn run_reverse_physics(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== [Fase 14 — Reverse Physics] Carcassi, Aidala et al. (2026) ===");
    let he = batch::run_reverse_physics_high_entropy_limit(1.6, 0.5, 2.0);
    if ctx.check_len("reverse_physics_high_entropy_limit", &he, 8)
        && ctx.check_all_finite("reverse_physics_high_entropy_limit", &he[..8])
    {
        println!(
            "  1) Límite clásico de alta entropía (arXiv:2411.00972, gato α=1,6, γ_th=0,5, n_th=2,0):"
        );
        println!(
            "     Vacío |S_Wig−S_vN| = {:.4} (exacto 1−ln2 = 0,3069); gato t=0→4: S_vN = {:.2e}→{:.4}, N_W = {:.4}→{:.2e}, |S_Wig−S_vN| = {:.4}, ΔqΔp = {:.3}, tr_err = {:.2e}",
            he[0], he[3], he[4], he[1], he[2], he[5], he[6], he[7]
        );
    }
    let cmp = batch::run_gaussian_same_purity_comparison(0.75, 0.10, 0.35, 0.2, 2.0);
    if ctx.check_len("gaussian_same_purity_comparison", &cmp, 8)
        && ctx.check_all_finite("gaussian_same_purity_comparison", &cmp[..8])
    {
        println!(
            "     Matiz 2 modos (Micheli et al., PRD 2026): igual pureza γ_A={:.6} = γ_B={:.6}, pero E_NA={:.4} (entrelazado) vs E_NB={:.4} (separable)",
            cmp[0], cmp[4], cmp[3], cmp[7]
        );
    }
    let ht = batch::run_reverse_physics_hilbert_topology();
    let parse_count = |v: f64| -> Option<usize> {
        if v.is_finite() && (1.0..=1024.0).contains(&v) && v.fract() == 0.0 {
            Some(v as usize)
        } else {
            None
        }
    };
    let (na, nb) = if ht.len() >= 3 {
        match (parse_count(ht[0]), parse_count(ht[1])) {
            (Some(a), Some(b)) => (a, b),
            _ => (0, 0),
        }
    } else {
        (0, 0)
    };
    let need_ht = na.checked_add(nb).and_then(|s| s.checked_mul(7)).and_then(|k| k.checked_add(3));
    match need_ht {
        Some(need) if na > 0 && nb > 0 && ht.len() >= need => {
            if ctx.check_all_finite("reverse_physics_hilbert_topology", &ht[..need]) {
                let a0 = &ht[3..10];
                let af = &ht[3 + 7 * (na - 1)..3 + 7 * na];
                let b0 = &ht[3 + 7 * na..3 + 7 * (na + 1)];
                let bf = &ht[3 + 7 * (na + nb - 1)..3 + 7 * (na + nb)];
                println!(
                    "  2a) Patología L² (ε=0,005 fija, n={:.0}→{:.0}): d_L2={:.4}→{:.4} (F={:.4}), Δ⟨H⟩={:.3}→{:.3}, W1_q={:.4}→{:.4}, d_H1={:.3}→{:.3}",
                    a0[0], af[0], a0[2], af[2], af[3], a0[4], af[4], a0[5], af[5], a0[6], af[6]
                );
                println!(
                    "  2b) Patología L² (ε_n=0,2/√n, n={:.0}→{:.0}): d_L2={:.4}→{:.4} (F={:.4}), Δ⟨H⟩={:.3}→{:.3}, W1_q={:.4}→{:.4}, d_H1={:.3}→{:.3} (err_quad={:.2e})",
                    b0[0], bf[0], b0[2], bf[2], bf[3], b0[4], bf[4], b0[5], bf[5], b0[6], bf[6], ht[2]
                );
            }
        }
        _ => {
            eprintln!(
                "ERROR: salida incompleta de reverse_physics_hilbert_topology (len={}, na={}, nb={})",
                ht.len(),
                na,
                nb
            );
            ctx.had_err = true;
        }
    }
    let lm = batch::run_reverse_physics_lindblad_measurement(2.5, 12.0);
    if ctx.check_len("reverse_physics_lindblad_measurement", &lm, 9)
        && ctx.check_all_finite("reverse_physics_lindblad_measurement", &lm[..9])
    {
        println!(
            "  3) Medida no selectiva (Lüders degenerada) como Lindblad: dist_Lüders = {:.2e}, err_coh_deg = {:.2e}, err_Born = {:.2e}, S_vN = {:.2e}→{:.6} (H_Born={:.6}), mono_viol = {:.2e}, S_unit = {:.2e} ({:.2} s)",
            lm[0], lm[1], lm[2], lm[3], lm[4], lm[5], lm[6], lm[8], t0.elapsed().as_secs_f64()
        );
    }
}

/// Subcomando `papers-2026`: ejecuta las 4 mejoras derivadas de arXiv:2606.20036 (Lee et al.,
/// ApJ 2026) y arXiv:2611.12971 (Aharonov & Elitzur, 2026).
pub fn run_papers_2026(ctx: &mut CliCtx) {
    let t0 = Instant::now();
    println!("=== [Papers 2026] arXiv:2606.20036 (QCD-DE / Bayes / Vacío θ) + arXiv:2611.12971 (Superoscilación de tiempo propio) ===");

    let cosmo = batch::run_cosmo_qcd_de_and_liv_systematics(1500);
    if ctx.check_len("cosmo_qcd_de_and_liv_systematics", &cosmo, 22)
        && ctx.check_all_finite("cosmo_qcd_de_and_liv_systematics", &cosmo[..22])
    {
        println!(
            "  1) QCD-DE (Lee et al. 2026): H̄ = {:.2} km/s/Mpc, A_q = {:.4}, w_DE(0) = {:.4}, w_DE(1,5) = {:.4}, z_phantom = {:.3} (CPL: {:.3})",
            cosmo[0], cosmo[1], cosmo[2], cosmo[3], cosmo[5], cosmo[6]
        );
        println!(
            "     Adiabático |Ḣ|/(H·H̄): z=2 → {:.2}, z=0 → {:.2}, z=-0,5 → {:.3} | BAO(z=0,7) (DM, DH, DV)/ΛCDM = ({:.4}, {:.4}, {:.4})",
            cosmo[7], cosmo[8], cosmo[9], cosmo[10], cosmo[11], cosmo[12]
        );
        println!(
            "     Vía A LIV sistemática cosmológica: ΔK1(GRB090510) = {:.2}%, ΔK1(GRB221009A) = {:.2}% | SO(3) Bayes: dx_95(Haar) = {:.2e} vs perfil = {:.2e}, lnB(1e-6) = {:.2}, lnB(3e-6) = {:.2}, ΔDIC = {:.2}",
            100.0 * cosmo[13], 100.0 * cosmo[14], cosmo[17], cosmo[16], cosmo[18], cosmo[19], cosmo[20]
        );
    }

    let rhat = qca_spacetime_lab::via_b_causal_pt::run_via_b_multichain_rhat(24, 1, 0.80, 900, 4, 0x2606_B001);
    if ctx.check_len("via_b_multichain_rhat", &rhat, 10)
        && ctx.check_all_finite("via_b_multichain_rhat", &rhat[..10])
    {
        println!(
            "  2) Vía B Gelman–Rubin (N={:.0}, Nf={:.0}, {:.0} cadenas): R̂(d_MM) = {:.4}, split-R̂ = {:.4}, R̂(S) = {:.4}, d_MM = {:.4}±{:.4} (τ_int = {:.2})",
            rhat[0], rhat[1], rhat[2], rhat[3], rhat[4], rhat[5], rhat[7], rhat[8], rhat[9]
        );
    }

    let sup = batch::run_proper_time_superoscillation(1.0e4, 10);
    if ctx.check_len("proper_time_superoscillation", &sup, 20)
        && ctx.check_all_finite("proper_time_superoscillation", &sup[..20])
    {
        println!(
            "  3) Aharonov–Elitzur (arXiv:2611.12971): cruce 2 ramas τ₀*/τ_c = {:.3} (pred ~1,2), Markov margen = {:+.2e} (<0), N_crit = {:.1}, Cauchy–Schwarz margen = {:+.2e}",
            sup[1], sup[6], sup[7], sup[10]
        );
        println!(
            "     Baño unitario acotado 1D (τ₀ = 4 τ_c): ins = {:.4}, 2 ramas = {:.4} (falla), {:.0} ramas Berry = {:.4} (recupera; log10 P_f: {:.2} → {:.2}, κ₁ = {:.2e})",
            sup[12], sup[13], sup[19], sup[14], sup[15], sup[16], sup[17]
        );
    }

    let clk = batch::run_clock_interferometry_witness(0.04, 0.25, 0.05);
    if ctx.check_len("clock_interferometry_witness", &clk, 12)
        && ctx.check_all_finite("clock_interferometry_witness", &clk[..12])
    {
        println!(
            "  4) Interferometría de relojes conformes: V_Q = {:.6} vs V_MF = {:.6}, Δφ_Dirac = {:.5} (pred {:.5}), p_exc: ins={:.5}, Q-post={:.5}, MF={:.5}",
            clk[3], clk[4], clk[5], clk[6], clk[7], clk[8], clk[9]
        );
    }

    let th = qca_spacetime_lab::via_c_schwinger2f::run_schwinger_theta_vacuum_study(32);
    if ctx.check_len("schwinger_theta_vacuum_study", &th, 16)
        && ctx.check_all_finite("schwinger_theta_vacuum_study", &th[..16])
    {
        println!(
            "  5) Schwinger 1+1D vacío θ (DMRG D=5 + TDVP): err ED–DMRG = {:.2e}, χ_top(m_phys=0) = {:.4} vs χ_top(masivo) = {:.4}, salto Coleman = {:.3} (m_phys=0: {:.3})",
            th[0], th[1], th[2], th[4], th[3]
        );
        println!(
            "     FSS 1/L (θ=π/2): c₁ = {:.4} (R²={:.5}), Δε_bulk = {:+.5}, TDVP rampa lenta ΔE = {:.2e} vs quench ΔE = {:.2e}",
            th[9], th[10], th[11], th[12], th[13]
        );
    }

    let ym = batch::run_su2_4d_topological_mc(4, 2.10, 64, 3, 0x2606_5024);
    if ctx.check_len("su2_4d_topological_mc", &ym, 11)
        && ctx.check_all_finite("su2_4d_topological_mc", &ym[..11])
    {
        println!(
            "  6) Yang–Mills SU(2) 4D topológico (L={:.0}, β={:.2}): ⟨P⟩ = {:.4} → cool {:.4}, ⟨Q⟩ = {:+.3}, ⟨Q²⟩ = {:.3}, χ_top = {:.2e}, R̂(P) = {:.4}, cal = {:.5}/{:.5} ({:.2} s)",
            ym[0], ym[1], ym[2], ym[3], ym[4], ym[5], ym[6], ym[7], ym[9], ym[10], t0.elapsed().as_secs_f64()
        );
    }
}
