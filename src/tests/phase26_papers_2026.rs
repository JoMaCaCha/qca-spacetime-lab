//! Tests de la Fase 26 (`t237`–`t242`) — Verificación física, estadística y numérica de todas
//! las mejoras derivadas de `arXiv:2606.20036v3` (Lee et al., ApJ 2026) y `arXiv:2611.12971v1`
//! (Aharonov & Elitzur, 2026):
//! - `t237`: Gelman–Rubin R̂ / split-R̂, AIC/BIC/DIC, escala de Jeffreys y `log_sum_exp`.
//! - `t238`: Cosmología FLRW QCD-DE vs ΛCDM/CPL, cruce fantasma, adiabático, BAO y evidencia SO(3).
//! - `t239`: Superoscilación de tiempo propio (Aharonov–Elitzur), cruce en τ_c, control Markoviano,
//!   baño unitario discreto de red 1D con recuperación de Berry N ramas e interferometría de relojes.
//! - `t240`: Vacío θ en Schwinger 1+1D (MPO exacto D=5 vs ED Lanczos, χ_top bulk, Coleman, 1/L y TDVP)
//!   + `Mps::apply_schwinger_electric_mpo_theta`.
//! - `t241`: Yang–Mills SU(2) 4D carga topológica *clover* (calibración exacta de flujo), *cooling*,
//!   susceptibilidad χ_top y Gelman–Rubin R̂.
//! - `t242`: Selector de expansión FLRW (`EdS`, `ΛCDM`, `QCD-DE`) en `gravity.rs` y `light.rs`, más
//!   convergencia multi-cadena R̂ en la Vía B.

use crate::batch::{
    run_clock_interferometry_witness, run_cosmo_qcd_de_and_liv_systematics,
    run_proper_time_superoscillation, run_su2_4d_topological_mc, su2_4d_clover_flux_calibration,
    FlrwModel,
};
use crate::research_io::{
    aic, bic, compare_non_nested_models, dic_from_chi2_samples, gelman_rubin_rhat,
    jeffreys_evidence_tier, log_sum_exp, split_gelman_rubin_rhat, ModelFitInput,
};
use crate::rng::SplitMix64;
use crate::via_b_causal_pt::run_via_b_multichain_rhat;
use crate::via_c_schwinger2f::{
    run_schwinger_theta_vacuum_study, run_u1_dmrg, schwinger_1f_theta_exact_ed,
    schwinger_1f_theta_exact_mpo,
};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;

#[test]
fn t237_statistical_model_selection_and_gelman_rubin() {
    // 1. Gelman–Rubin R̂ sobre cadenas estacionarias idénticas vs. cadenas desplazadas
    let mut rng = SplitMix64::new(202_606);
    let mut c1 = Vec::with_capacity(400);
    let mut c2 = Vec::with_capacity(400);
    let mut c3 = Vec::with_capacity(400);
    for _ in 0..400 {
        c1.push(rng.gauss());
        c2.push(rng.gauss());
        c3.push(rng.gauss() + 4.0);
    }
    let r_conv = gelman_rubin_rhat(&[&c1, &c2]);
    let sr_conv = split_gelman_rubin_rhat(&[&c1, &c2]);
    assert!((1.0..1.02).contains(&r_conv), "cadenas convergidas deben dar R̂ ≈ 1, got {r_conv}");
    assert!((1.0..1.02).contains(&sr_conv), "split-R̂ convergido ≈ 1, got {sr_conv}");

    let r_div = gelman_rubin_rhat(&[&c1, &c3]);
    assert!(r_div > 2.0, "cadenas desplazadas deben dar R̂ ≫ 1, got {r_div}");

    // Deriva lineal dentro de una misma cadena detectada por split-R̂
    let drift_a: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
    let drift_b: Vec<f64> = (0..200).map(|i| i as f64 * 0.05 + 0.01).collect();
    assert!(
        split_gelman_rubin_rhat(&[&drift_a, &drift_b]) > 1.5,
        "split-R̂ debe detectar deriva no estacionaria"
    );

    // Entradas degeneradas / NaN
    assert!(gelman_rubin_rhat(&[&c1]).is_nan());
    assert!(gelman_rubin_rhat(&[&[1.0, f64::NAN, 2.0, 3.0], &[1.0, 2.0, 3.0, 4.0]]).is_nan());

    // 2. AIC, BIC, DIC, log_sum_exp y escala de Jeffreys (Ecs. 24–28 de arXiv:2606.20036)
    assert!((aic(100.0, 8) - 116.0).abs() < 1e-12);
    assert!((bic(100.0, 2, 100) - (100.0 + 2.0 * 100.0f64.ln())).abs() < 1e-12);
    let lse = log_sum_exp(&[-1000.0, -1000.0]);
    assert!((lse - (-1000.0 + 2.0f64.ln())).abs() < 1e-12);

    let samples = [10.0, 12.0, 14.0, 16.0];
    let (dic, mean_c, pd) = dic_from_chi2_samples(&samples);
    assert!((mean_c - 13.0).abs() < 1e-12);
    assert!((pd - (0.5 * 20.0 / 3.0)).abs() < 1e-12);
    assert!((dic - (mean_c + pd)).abs() < 1e-12);

    assert_eq!(jeffreys_evidence_tier(0.4), "inconclusive");
    assert_eq!(jeffreys_evidence_tier(2.02), "weak");
    assert_eq!(jeffreys_evidence_tier(3.5), "moderate");
    assert_eq!(jeffreys_evidence_tier(6.2), "strong");

    let cmp = compare_non_nested_models(
        ModelFitInput { chi2_ml: 88.79, k_params: 8, chi2_samples: &[92.0, 94.0, 96.0], ln_evidence: -48.0 },
        ModelFitInput { chi2_ml: 100.0, k_params: 6, chi2_samples: &[102.0, 103.0, 104.0], ln_evidence: -50.02 },
    );
    assert!(cmp.delta_chi2 < -11.0 && cmp.delta_aic < -7.0 && cmp.delta_dic < -6.0);
    assert!((cmp.ln_bayes_factor - 2.02).abs() < 1e-12);
}

#[test]
fn t238_qcd_de_cosmology_and_so3_bayesian_evidence() {
    let qcd = FlrwModel::lee2026_qcd_de();
    let lcdm = FlrwModel::desi_lcdm();
    let cpl = FlrwModel::desi_w0wa();

    // Exactitud de ligaduras en z = 0 y límite de Sitter z → −1
    assert!((qcd.e_of_z(0.0) - 1.0).abs() < 1e-12, "E(0) debe ser exactamente 1");
    assert!((lcdm.e_of_z(0.0) - 1.0).abs() < 1e-12);
    assert!((cpl.e_of_z(0.0) - 1.0).abs() < 1e-12);
    let (beta_ds, _, _) = qcd.qcd_beta_and_deriv(-1.0);
    assert!((beta_ds - 1.0).abs() < 1e-12, "β(−1) = 1 exacto");
    assert!((qcd.w_de(-0.999) + 1.0).abs() < 1e-3, "w_DE → −1 en de Sitter");

    // Verificación cuantitativa frente a las Tablas 2–3 y Fig. 6 de Lee et al. (ApJ 2026)
    let out = run_cosmo_qcd_de_and_liv_systematics(900);
    assert!(out.len() >= 22 + 5 * 34 && out.iter().all(|v| v.is_finite()));
    let h_bar = out[0];
    let w0 = out[2];
    let w15 = out[3];
    let z_ph_qcd = out[5];
    let z_ph_cpl = out[6];
    assert!(h_bar > 55.0 && h_bar < 63.0, "H̄ inesperado: {h_bar}");
    assert!(w0 > -1.0 && w0 < -0.85, "w_DE(0) debe ser tipo quintaesencia: {w0}");
    assert!(w15 < -1.05, "w_DE(1,5) debe ser fantasma efectivo: {w15}");
    assert!(z_ph_qcd > 0.55 && z_ph_qcd < 0.78, "z_phantom QCD-DE inesperado: {z_ph_qcd}");
    assert!(z_ph_cpl > 0.25 && z_ph_cpl < 0.45, "z_phantom CPL inesperado: {z_ph_cpl}");
    assert!(z_ph_qcd > z_ph_cpl + 0.15, "QCD-DE debe cruzar antes que CPL");
    // Condición adiabática |Ḣ|/(H·H̄) decreciente hacia de Sitter
    assert!(out[7] > 2.0 && out[8] < out[7] && out[9] < 0.15);
    // Sistemática cosmológica LIV sobre GRBs acotada (< 2 %)
    assert!(out[13] < 0.02 && out[14] < 0.02 && out[15] < 0.02);
    // Evidencia bayesiana SO(3): cota bayesiana más ajustada que el peor perfil frecuentista y exclusión fuerte en 3e-6
    assert!(out[17] < out[16] && out[18] < -1.0 && out[19] < -5.0 && out[20] > 1.0);

    // Exportación WASM
    let u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    let w_out = u.cosmo_qcd_de_and_liv_systematics(400);
    assert_eq!(w_out.len(), out.len());
    assert!(w_out.iter().all(|v| v.is_finite()));
}

#[test]
fn t239_aharonov_elitzur_superoscillation_and_clock_interferometry() {
    // 1. Prueba de estabilidad sin cancelación en f64 hasta δ = 10⁻²⁵ (Tabla 1: capas de 1 tonelada)
    let (p_tiny, _, pf_tiny) = crate::open_quantum::two_branch_lorentz_p_exc(
        2.0e-5,
        2.0e-6,
        1.0,
        4.0e-25,
        -10.0,
        1.0,
        1.0e4,
        1.0,
    );
    let a_tiny = crate::open_quantum::lorentz_cutoff_survival(2.0e-5, 1.0, 1.0e4);
    assert!(
        p_tiny.is_finite() && pf_tiny.is_finite() && p_tiny > a_tiny * a_tiny,
        "sin cancelación a δ = 4e-25: p_tiny={p_tiny}, ins={}",
        a_tiny * a_tiny
    );

    // 2. Estudio completo de superoscilación de tiempo propio (Fig. 2 + baño acotado 1D + control Lindblad)
    let sup = run_proper_time_superoscillation(1.0e4, 10);
    assert_eq!(sup.len(), 20 + 3 * 31);
    assert!(sup.iter().all(|v| v.is_finite()));
    // Cruce de 2 ramas en τ₀* ≈ 1,2 τ_c (pág. 8 de arXiv:2611.12971)
    assert!(sup[1] > 1.10 && sup[1] < 1.35, "cruce τ₀*/τ_c inesperado: {}", sup[1]);
    // Testigo válido a 0,2 τ_c y fallido a 100 τ_c
    assert!(sup[3] < sup[2] && sup[5] > sup[4]);
    // Control Markoviano (Lindblad puro) falla estrictamente
    assert!(sup[6] < -0.5, "control Markoviano debe fallar: {}", sup[6]);
    // Umbral informacional de N átomos y cota de Cauchy–Schwarz (no señalización)
    assert!(sup[7] > 1000.0 && sup[8] > sup[9] && sup[10] >= -1e-12);
    // Baño unitario discreto de red 1D en τ₀ = 4 τ_c: 2 ramas fallan, 10 ramas de Berry recuperan a coste exponencial
    assert!(sup[13] < sup[12], "2 ramas deben fallar en τ₀ = 4 τ_c: {} vs {}", sup[13], sup[12]);
    assert!(sup[14] > sup[12] && sup[14] > 0.85, "10 ramas Berry deben recuperar: {}", sup[14]);
    assert!(sup[16] < sup[15] - 6.0, "P_f debe caer exponencialmente: {} vs {}", sup[16], sup[15]);

    // Invariancia de τ₀*/τ_c al variar Λ/Γ en un orden de magnitud (pág. 8 del paper)
    let sup_1e3 = run_proper_time_superoscillation(1.0e3, 10);
    assert!(
        (sup_1e3[1] - sup[1]).abs() < 0.05,
        "τ₀*/τ_c debe ser casi independiente de Λ/Γ: {} vs {}",
        sup_1e3[1],
        sup[1]
    );

    // 3. Interferometría de relojes conformes (cuántico vs campo medio semiclásico)
    let clk = run_clock_interferometry_witness(0.04, 0.25, 0.05);
    assert_eq!(clk.len(), 12);
    assert!(clk.iter().all(|v| v.is_finite()));
    assert!(clk[3] < 1.0 && (clk[4] - 1.0).abs() < 1e-12);
    assert!((clk[5] - clk[6]).abs() < 1e-10, "reloj de Dirac exacto: {} vs {}", clk[5], clk[6]);
    assert!(clk[8] > clk[7] && clk[9] < clk[7], "Q-post > ins > MF");
    assert!(
        (1.5e-25..2.2e-25).contains(&clk[11]),
        "Tabla 1 semidiferencia δ de capa de 1 ton a 1m/2m (2δ ≈ 3.71e-25): {}",
        clk[11]
    );

    let u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    assert_eq!(u.proper_time_superoscillation(1e4, 10).len(), sup.len());
    assert_eq!(u.clock_interferometry_witness(0.04, 0.25, 0.05).len(), clk.len());
}

#[test]
fn t240_schwinger_theta_vacuum_dmrg_tdvp_and_mps() {
    // 1. Verificación exacta ED Lanczos vs U(1)-DMRG D = 5 en L = 8 y L = 10 para θ ≠ 0
    for &th in &[0.0, 0.37 * PI, 0.85 * PI] {
        let e_ed = schwinger_1f_theta_exact_ed(8, 1.0, 0.7, 1.0, th);
        let mpo = schwinger_1f_theta_exact_mpo(8, 1.0, 0.7, 1.0, th);
        let (e_dmrg, _) = run_u1_dmrg(&mpo, 24, 6);
        assert!(
            (e_ed - e_dmrg).abs() < 1e-10,
            "MPO D=5 debe coincidir exactamente con ED en θ={th}: ED={e_ed}, DMRG={e_dmrg}"
        );
    }

    // 2. Estudio completo de vacío θ (susceptibilidad bulk, Coleman, 1/L y TDVP)
    let th = run_schwinger_theta_vacuum_study(24);
    assert_eq!(th.len(), 16 + 30);
    assert!(th.iter().all(|v| v.is_finite()));
    assert!(th[0] < 1e-10, "err ED–DMRG: {}", th[0]);
    assert!(th[2] > 3.0 * th[1].abs() && th[2] > 0.01, "χ_top masivo ({}) > sin masa ({})", th[2], th[1]);
    assert!(th[4] > 0.25 && th[4] > 2.0 * th[3], "salto Coleman masivo ({}) > sin masa ({})", th[4], th[3]);
    assert!(th[10] > 0.999, "ajuste 1/L R² = {}", th[10]);
    assert!(th[12] < 0.1 * th[13], "rampa adiabática TDVP ({}) ≪ quench ({})", th[12], th[13]);

    // 3. Extensión θ del MPO de flujo eléctrico en `mps.rs` (preserva norma en tiempo real)
    let mut mps = crate::mps::Mps::neel_vacuum(6);
    let q_ext = vec![0i32; 6];
    let clipped = mps.apply_schwinger_electric_mpo_theta(
        rustfft::num_complex::Complex::new(0.0, 0.1),
        &q_ext,
        0.5 * PI,
        4,
        16,
        1e-12,
    );
    assert_eq!(clipped, 0);
    let norm = mps.canonicalize_and_normalize();
    assert!((norm - 1.0).abs() < 1e-10, "MPO θ unitario debe conservar norma: {norm}");
}

#[test]
fn t241_su2_4d_topological_charge_and_susceptibility() {
    // 1. Calibración exacta del operador clover en L = 4 y L = 6 (flujo abeliano constante)
    for &l in &[4usize, 6usize] {
        let (q_meas, q_exact) = su2_4d_clover_flux_calibration(l);
        assert!(
            (q_meas - q_exact).abs() < 1e-12,
            "calibración clover L={l}: medido={q_meas}, exacto={q_exact}"
        );
    }

    // 2. Monte Carlo topológico SU(2) 4D con cooling y Gelman–Rubin R̂
    let ym = run_su2_4d_topological_mc(4, 2.10, 36, 3, 2606);
    assert_eq!(ym.len(), 11);
    assert!(ym.iter().all(|v| v.is_finite()));
    assert!(ym[2] > 0.40 && ym[2] < 0.70, "⟨P_raw⟩ en β=2,10: {}", ym[2]);
    assert!(ym[3] > ym[2] + 0.25, "cooling debe elevar plaqueta: {} → {}", ym[2], ym[3]);
    assert!(ym[4].abs() < 0.30, "⟨Q⟩ ≈ 0 por simetría CP: {}", ym[4]);
    assert!(ym[6] > 0.0, "χ_top debe ser positiva: {}", ym[6]);
    assert!((1.0..1.25).contains(&ym[7]), "R̂(P) razonable: {}", ym[7]);
    assert!((ym[9] - ym[10]).abs() < 1e-12);

    let u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    assert_eq!(u.su2_4d_topological_mc(4, 2.10, 24, 3, 2606).len(), 11);
}

#[test]
fn t242_flrw_expansion_selector_and_via_b_rhat() {
    // 1. Expansión FLRW en `gravity.rs`: EdS (0) vs ΛCDM (1) vs QCD-DE (2)
    let run_exp = |model: u32| -> f64 {
        let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
        u.seed_uniform_background(0.4, 1e-4, 42);
        u.set_gravity(1, 5e-5);
        u.set_expansion_model(model);
        assert_eq!(u.expansion_model(), model);
        u.set_expansion(true, 10.0);
        u.step_n(25);
        u.scale_factor()
    };
    let a_eds = run_exp(0);
    let a_lcdm = run_exp(1);
    let a_qcd = run_exp(2);
    assert!(a_eds > 1.0 && a_lcdm > 1.0 && a_qcd > 1.0);
    // Con energía oscura (ΛCDM y QCD-DE), a(τ) crece más rápido que en Einstein–de Sitter puro
    assert!(
        a_lcdm > a_eds && a_qcd > a_eds,
        "DE debe acelerar respecto a EdS: EdS={a_eds}, LCDM={a_lcdm}, QCD-DE={a_qcd}"
    );
    assert!((a_lcdm - a_qcd).abs() > 1e-6, "ΛCDM y QCD-DE deben diferir: {a_lcdm} vs {a_qcd}");

    // 2. Expansión FLRW en `light.rs` (`metric_kind` = 1 EdS, 3 ΛCDM, 4 QCD-DE)
    let mut ul = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    ul.set_scenario(4);
    ul.set_light_metric_t(1, 3.0, 100.0);
    let e_eds = ul.light_band_energy(0.5 * PI as f32 + 0.3, 0.5 * PI as f32, 120.0);
    ul.set_light_metric_t(3, 3.0, 100.0);
    let e_lcdm = ul.light_band_energy(0.5 * PI as f32 + 0.3, 0.5 * PI as f32, 120.0);
    ul.set_light_metric_t(4, 3.0, 100.0);
    let e_qcd = ul.light_band_energy(0.5 * PI as f32 + 0.3, 0.5 * PI as f32, 120.0);
    // Mayor a(t) ⇒ mayor corrimiento al rojo ⇒ menor energía de banda
    assert!(
        e_lcdm < e_eds && e_qcd < e_eds && (e_lcdm - e_qcd).abs() > 1e-5,
        "corrimiento al rojo FLRW en light.rs: EdS={e_eds}, LCDM={e_lcdm}, QCD={e_qcd}"
    );

    // 3. Convergencia multi-cadena Gelman–Rubin en Vía B
    let rh = run_via_b_multichain_rhat(20, 1, 0.80, 450, 4, 0x2606_B001);
    assert_eq!(rh.len(), 10);
    assert!(rh.iter().all(|v| v.is_finite()));
    assert!(rh[3] < 1.03 && rh[4] < 1.03, "Vía B R̂={:.4}, split-R̂={:.4}", rh[3], rh[4]);
    assert!(rh[7] > 1.90 && rh[7] < 2.15, "d_MM(β=0) ≈ 2,0: {}", rh[7]);
}
