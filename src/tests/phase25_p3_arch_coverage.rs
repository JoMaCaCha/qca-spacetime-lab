//! Tests de la Fase 25 (`t229`–`t236`) — Suite de regresión de las mejoras P3, endurecimiento P0
//! y cobertura exhaustiva de la superficie `#[wasm_bindgen]` de `QuantumSpacetimeUniverse`:
//! - `ActiveEngine` y liberación real de búferes ociosos en motores autónomos (`lib.rs`, `render.rs`).
//! - Los 7 casos borde medios de la auditoría (`rng`, `sun`, `higgs`, `pairs`, `kaplan`, `skyrme`, `sm`)
//!   y motores numéricos consolidados (`par_map_indexed`, `kaplan_sen_edge_modes`).
//! - Cobertura con aserciones físicas/invariantes de todas las exportaciones WASM secundarias.

use crate::noncubic_pheno::{kaplan_sen_edge_modes, kaplan_sen_slab_eig};
use crate::rng::SplitMix64;
use crate::sun::{exp_i_hermitian3, Algebra, Mat};
use crate::{par_map_indexed, QuantumSpacetimeUniverse};
use rustfft::num_complex::Complex;

#[test]
fn t229_active_engine_transitions_and_idle_buffer_release() {
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    assert!(u.e_eff_len() == 256 && !u.e_eff_ptr().is_null());
    u.set_e_max(2.0);
    u.set_brightness_gamma(0.75);
    u.set_view(1, 0);
    u.add_wall(4, 4, 0, 2, 2, 1);
    u.clear_barriers();
    u.inject_energy_blob(8, 8, 0, 2.0, 10.0);
    u.step_n(3);
    assert_eq!(u.time_step(), 3);
    u.reset_capacity_stats();

    // Motor autónomo Higgs libera buffer_read / buffer_write / e_eff ociosos
    u.set_em(2, 0.2, 0.25);
    u.set_higgs(1, 1.0, 0.04);
    assert_eq!(u.e_eff_len(), 0, "Higgs autónomo debe liberar e_eff ocioso");
    u.step_n(2);
    u.render_rgba();

    // Desactivar Higgs restaura Grover y realoja búferes de materia limpiamente
    u.set_higgs(0, 1.0, 0.04);
    assert_eq!(u.e_eff_len(), 256, "al volver a Grover debe restaurar e_eff");
    u.inject_energy_blob(8, 8, 0, 2.0, 12.0);
    assert!(u.total_norm() > 1.0);

    // Transiciones por escenarios autónomos: Light (4), Kaplan (5), Floquet (9) y vuelta a Grover (0)
    u.set_scenario(4);
    assert_eq!(u.e_eff_len(), 0);
    u.step();
    u.render_rgba();

    u.set_scenario(5);
    assert_eq!(u.e_eff_len(), 0);
    u.step();
    u.render_rgba();

    u.set_scenario(9);
    assert_eq!(u.e_eff_len(), 0);
    u.step();
    u.render_rgba();

    u.set_scenario(0);
    assert_eq!(u.e_eff_len(), 256);
    u.reset_lab_buffers();
    assert_eq!(u.soliton_stats_len(), 0);
}

#[test]
fn t230_p3_medium_edge_cases_and_consolidated_engines() {
    // 1. SplitMix64 snapshot conserva Box–Muller spare bit a bit
    let mut r1 = SplitMix64::new(777);
    let _ = r1.gauss();
    let (st, sp) = r1.snapshot();
    assert!(sp.is_some());
    let mut r2 = SplitMix64::from_snapshot(st, sp);
    for _ in 0..6 {
        assert_eq!(r1.gauss().to_bits(), r2.gauss().to_bits());
    }

    // 2. Mat::reunitarize ante overflow/underflow/NaN y exp_i_hermitian3 con norma grande (scaling-and-squaring)
    let mut m_huge = Mat::identity(3).scale(Complex::new(1e200, 0.0));
    m_huge.reunitarize();
    assert!((m_huge.det() - Complex::new(1.0, 0.0)).norm() < 1e-12);
    let mut m_nan = Mat::identity(3);
    m_nan.set(0, 0, Complex::new(f64::NAN, 0.0));
    m_nan.reunitarize();
    assert!(m_nan.a.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!((m_nan.det() - Complex::new(1.0, 0.0)).norm() < 1e-12);

    let alg3 = Algebra::new(3);
    let q_big = alg3.combine(&[120.0, -85.0, 60.0, 40.0, -50.0, 75.0, -30.0, 90.0]);
    let u_big = exp_i_hermitian3(&q_big);
    assert!(u_big.a.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    let prod = u_big.dag_mul(&u_big);
    assert!((prod.get(0, 0) - Complex::new(1.0, 0.0)).norm() < 1e-10);
    assert!((u_big.det() - Complex::new(1.0, 0.0)).norm() < 1e-10);
    let mut q_bad = Mat::zero(3);
    q_bad.set(1, 2, Complex::new(f64::INFINITY, 0.0));
    let u_bad = exp_i_hermitian3(&q_bad);
    assert!((u_bad.det() - Complex::new(1.0, 0.0)).norm() < 1e-12);

    // 3. higgs_masses con g < 0 devuelve masas y cos(theta_W) estrictamente positivos (modo 2 y modo 3)
    let mut uh = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    uh.set_em(2, 0.1, 0.25);
    uh.set_electroweak_couplings(-0.6, -0.3);
    uh.set_higgs(2, 1.0, 0.04);
    let m2 = uh.higgs_masses();
    assert!(m2.iter().all(|&v| v.is_finite() && v > 0.0), "doblete g<0: {m2:?}");
    uh.set_adjoint_higgs(-0.6, 1.0, 0.04);
    let m3 = uh.higgs_masses();
    assert!(m3[0] > 0.0 && m3[1] > 0.0 && m3[2] > 0.0, "adjunto g<0: {m3:?}");

    // 4. pairs::Ring ventana disjunta en cuerda corta + string_breaking_profiles_ptr / info
    let mut up = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    up.string_breaking_start(32, 0.1, 0.3, 0.4, 8);
    let info = up.string_breaking_info();
    assert_eq!(info.len(), 4);
    assert!(info[0] == 32.0 && info.iter().all(|v| v.is_finite()));
    assert!(!up.string_breaking_profiles_ptr().is_null());

    // 5. kaplan ventana disjunta en tira corta (Ls = 16) + los 8 exports de kaplan.rs
    let mut uk = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uk.set_scenario(5);
    uk.set_scenario_kaplan(16, 0.35, 0.1, 0.0, 0.0, true);
    assert_eq!(uk.kaplan_length(), 16);
    uk.inject_kaplan_packet(0, 1.5);
    let fa = uk.kaplan_wall_fraction(0);
    let fb = uk.kaplan_wall_fraction(1);
    assert!(fa + fb <= 1.0 + 1e-12 && fa > 0.5, "ventanas de pared deben ser disjuntas: fa={fa}, fb={fb}");
    let ch0 = uk.kaplan_chirality(0);
    assert!(ch0.is_finite());
    let dens = uk.kaplan_density();
    assert_eq!(dens.len(), 16);
    let spec = uk.kaplan_spectrum(0.5);
    assert!(!spec.is_empty() && spec.len().is_multiple_of(5));
    uk.kaplan_start_autocorrelation(11);
    uk.step_n(8);
    let ac = uk.kaplan_autocorrelation_spectrum();
    assert!(!ac.is_empty() && ac.iter().all(|v| v.is_finite()));

    // 6. skyrme_set_centered refresca densidad coherente + skyrme_grid
    let mut usky = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    usky.set_scenario(8);
    usky.skyrme_init(1, 0.35, 1.4);
    assert_eq!(usky.skyrme_grid(), 9);
    usky.skyrme_set_centered(true);
    usky.render_rgba();
    usky.skyrme_set_centered(false);

    // 7. sm: validación atómica de set_yukawa_matrices_sm + resincronización Z'
    let mut usm = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    usm.set_scenario(6);
    usm.set_scenario_sm(3, true, false, 0.6, 0.4, 0.8);
    let ym1 = usm.random_yukawa_matrices(3, false);
    usm.set_yukawa_matrices_sm(&ym1[0..18], &ym1[18..36], &ym1[36..54]);
    let masses_before = usm.sm_masses();
    assert_eq!(masses_before.len(), 9);
    assert!(!usm.ckm_ptr().is_null());
    let sw = usm.sm_spectrum_weights(0.1, 0.0, 0.0);
    assert!(!sw.is_empty() && sw.len().is_multiple_of(5));

    // Rechazo atómico si y_u contiene NaN (y_e e y_d no deben mutar!)
    let mut ym_bad = usm.random_yukawa_matrices(9, false);
    ym_bad[53] = f32::NAN;
    usm.set_yukawa_matrices_sm(&ym_bad[0..18], &ym_bad[18..36], &ym_bad[36..54]);
    assert_eq!(usm.sm_masses(), masses_before, "set_yukawa_matrices_sm debe ser atómico ante NaN");

    // Z' debe resincronizarse al cambiar matrices de Yukawa sin requerir re-invocar set_sm_zprime_field
    usm.set_sm_bosons_dynamic(false);
    usm.set_sm_zprime_field(2, 0.05, 0.02);
    let ym2: Vec<f32> = usm.random_yukawa_matrices(17, false).into_iter().map(|v| v * 1e-6).collect();
    usm.set_yukawa_matrices_sm(&ym2[0..18], &ym2[18..36], &ym2[36..54]);
    usm.clear();
    usm.inject_sm_mass_state(4, 2, 4.0, 4.0, 4.0, 50.0, 0.0, 0.0, 0.0, 0);
    usm.step_n(10);
    let n_zp = usm.sm_down_mass_norms();
    let pred_s = (0.05_f64 * 10.0).sin().powi(2);
    assert!((n_zp[1] - pred_s).abs() < 1e-4, "Z' no se resincronizó tras cambiar Yukawas: {} vs {pred_s}", n_zp[1]);

    // 8. Motores consolidados: par_map_indexed y kaplan_sen_edge_modes (proyector 2×2 P_L degenerado)
    let items: Vec<usize> = (0..12).collect();
    let res = par_map_indexed(&items, |i, &v| i * 100 + v);
    assert_eq!(res, (0..12).map(|i| i * 101).collect::<Vec<_>>());
    let k_ks = [0.15_f64, 0.0, 0.0];
    let s_ks = [k_ks[0].sin(), 0.0, 0.0];
    let (evals_ks, vecs_ks) = kaplan_sen_slab_eig(14, 0.55, k_ks, s_ks);
    let ks = kaplan_sen_edge_modes(&evals_ks, &vecs_ks, 14);
    assert!(
        ks.chi_left > 0.99 && ks.chi_right < -0.99,
        "proyector 2×2 P_L debe separar paredes degeneradas: chi_L={}, chi_R={}",
        ks.chi_left,
        ks.chi_right
    );
}

#[test]
fn t231_wasm_coverage_core_analysis_seed_spectral_vortex_ergo() {
    let mut u = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.1, 1.0);
    u.inject_wavepacket_at(16.0, 16.0, 0.0, 3.0, 80.0, 0.2, 0.0, 0.0, 0.5);
    assert!(u.max_density_in_sphere(16.0, 16.0, 0.0, 5.0) > 0.0);
    assert!(u.norm_in_sphere(16.0, 16.0, 0.0, 6.0) > 10.0);
    let ph = u.local_phase(16.0, 16.0, 0.0, 4.0, 0.2, 0.0, 0.0);
    assert!(ph.is_finite());
    let mc0 = u.density_mode_cos(1);
    assert!(mc0.is_finite());
    u.translate_field(4, 0, 0);
    assert!(u.norm_in_sphere(20.0, 16.0, 0.0, 6.0) > 10.0);

    // Solitones y análisis
    u.step_n(20);
    let sc = u.analyze_solitons();
    assert_eq!(sc, u.soliton_count());
    let _ = u.soliton_stats_ptr();
    let sid = u.soliton_at(20, 16, 0);
    assert!(sid >= -1);

    // Autocorrelación espectral
    u.start_autocorrelation(7);
    u.step_n(10);
    assert!(u.autocorrelation_length() >= 10);
    assert!(u.autocorrelation_rate().is_finite());
    let nb = u.autocorrelation_spectrum();
    assert_eq!(u.autocorrelation_spectrum_len(), 2 * nb);
    assert!(!u.autocorrelation_spectrum_ptr().is_null());
    u.stop_autocorrelation();

    // Bandas de Grover y dispersión fotónica
    let gb = u.grover_bands(0.2, 0.1, 0.0);
    assert_eq!(gb.len(), 4);
    let lp = u.lattice_photon_omega(0.3, 0.2, 0.0);
    assert!(lp > 0.0 && lp.is_finite());

    // Vórtices 2D
    let mut uv = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, -0.05, 1.0);
    uv.set_scenario(1);
    uv.seed_uniform_background(0.5, 0.0, 1);
    uv.imprint_vortex(12.0, 16.0, 1);
    uv.imprint_vortex(20.0, 16.0, -1);
    assert_eq!(uv.imprinted_vortex_count(), 2);
    assert!(uv.healing_length() > 0.0 && uv.sound_speed() > 0.0);
    assert!(uv.vortex_winding_error().is_finite());
    let vc = uv.analyze_vortices();
    assert_eq!(vc, uv.vortex_stored_count());
    let _ = uv.vortex_data_ptr();

    // Ergo (disco 2D con R/ξ > j_{0,1} ≈ 2,405 para que exista condensado + anillo de vórtice 3D)
    let mut ue = QuantumSpacetimeUniverse::new(24, 24, 1, 0.5, -0.5, 1.0);
    ue.set_scenario(1);
    ue.set_g(-0.5);
    ue.seed_uniform_background(0.5, 0.0, 1);
    ue.add_disk_wall(12.0, 12.0, 10.0);
    ue.seed_disk_multipole(2, 0.25);
    assert!(ue.total_norm() > 0.0);
    let mut u3 = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, -0.05, 1.0);
    u3.seed_uniform_background(0.5, 0.0, 1);
    u3.imprint_vortex_ring(8.0, 8.0, 8.0, 3.5, 1);
    let pts = u3.vortex_line_points();
    assert!(pts.len().is_multiple_of(3));
}

#[test]
fn t232_wasm_coverage_em_yangmills_bosons_plasma() {
    // EM + dark photon + plasma + copy_em_from
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u.set_field_substeps(2);
    assert_eq!(u.field_substeps(), 2);
    u.set_em(2, 0.1, 0.25);
    assert_eq!(u.em_mode(), 2);
    u.set_current_ramp(5);
    u.set_absorbing_layer(2, 0.1);
    u.add_static_charge(8, 8, 0, 1.0, 1.0);
    assert!(u.em_markers_len() > 0 && !u.em_markers_ptr().is_null());
    u.add_transverse_wave(1, 1, 0.1);
    assert!(u.field_mode_x(1, 1).is_finite());
    u.set_dark_photon(true, 0.2, 0.15);
    u.step_n(4);
    assert!(u.dark_link_a(8, 8, 0, 1).is_finite());
    assert!(u.dark_link_e(8, 8, 0, 1).is_finite());
    u.compute_field_energy_density();
    assert!(!u.field_energy_density_ptr().is_null());

    let mut u_copy = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_copy.set_em(2, 0.1, 0.25);
    u_copy.copy_em_from(&u);
    u.clear_em();

    // Yang–Mills SU(2) + bosons
    let mut uy = QuantumSpacetimeUniverse::new(12, 12, 1, 0.5, 0.0, 1.0);
    uy.set_gauge_group(2);
    uy.set_em(2, 0.3, 0.25);
    uy.inject_colour_vector_packet(6.0, 6.0, 0.0, 2.0, 20.0, 0.1, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0);
    uy.add_static_colour_charge(3, 6, 0, 0.5, 0);
    uy.add_static_colour_vector(9, 6, 0, 0.5, 1.0, &[1.0, 0.0, 0.0]);
    uy.set_colour_link(6, 6, 0, 0, 0, 0.15);
    uy.step_n(3);
    assert!(uy.colour_fraction(0).is_finite() && uy.colour_centroid(0, 0).is_finite());
    assert!(uy.colour_plaquette_flux(6, 6, 0, 0).is_finite());
    assert!(uy.gauge_e_len() > 0 && !uy.gauge_e_ptr().is_null());
    uy.compute_colour_field_densities();
    assert!(uy.colour_electric_density_len() > 0 && !uy.colour_electric_density_ptr().is_null());
    let _ = uy.analyze_solitons();
    let _ = (uy.soliton_colour_ptr(), uy.soliton_colour_len());

    // Bosons EW 3D: shell power, energy split y condensado W
    let mut ub = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    ub.set_em(2, 0.2, 0.25);
    ub.set_electroweak_couplings(0.5, 0.3);
    ub.set_higgs(2, 1.0, 0.04);
    ub.set_w_condensate(0.15, 1, 0.02);
    ub.step_n(2);
    let p_sh = ub.gauge_shell_power_ptr();
    assert!(!p_sh.is_null());
    let split = ub.gauge_energy_split();
    assert!(!split.is_empty() && split.iter().all(|v| v.is_finite()));
    ub.stop_w_condensate_record();
}

#[test]
fn t233_wasm_coverage_gravity_higgs_string_metric() {
    // Gravity
    let mut ug = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    ug.inject_energy_blob(8, 8, 0, 3.0, 40.0);
    ug.set_gravity(2, 0.02);
    ug.set_gravity_speed(0.5, 0.02);
    assert_eq!(ug.gravity_mode(), 2);
    assert!((ug.gravity_gamma() - 0.02).abs() < 1e-6);
    assert!((ug.gravity_speed() - 0.5).abs() < 1e-6);
    ug.refresh_gravity();
    ug.boost_region(8.0, 8.0, 0.0, 4.0, 0.1, 0.0, 0.0);
    let nb = ug.compute_radial_profile(8.0, 8.0, 0.0);
    assert!(nb > 0 && !ug.radial_profile_ptr().is_null());
    assert!(ug.expansion_tau_infinity().is_finite() || ug.expansion_tau_infinity().is_infinite());
    let _ = ug.expansion_stopped();

    // Higgs + string
    let mut uh = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uh.set_em(2, 0.25, 0.25);
    uh.set_compact_magnetic_energy(true);
    assert!(uh.compact_magnetic_energy());
    uh.set_higgs(1, 1.0, 0.04);
    assert_eq!(uh.higgs_components(), 2);
    assert!(uh.higgs_phi_len() > 0 && !uh.higgs_phi_ptr().is_null());
    assert!(uh.higgs_pi_len() > 0 && !uh.higgs_pi_ptr().is_null());
    assert!(uh.higgs_abs_at(8, 8, 0) > 0.5);
    uh.imprint_higgs_vortex(8.0, 8.0, 1, 1.5);
    uh.step_n(2);
    let _ = uh.higgs_vortex_count();
    let _ = (uh.higgs_vortices_ptr(), uh.higgs_vortices_len());
    assert!(uh.higgs_energy() > 0.0);
    assert!(uh.higgs_energy_density_len() > 0 && !uh.higgs_energy_density_ptr().is_null());
    assert!(uh.higgs_string_mass(8, 8).is_finite());

    // Metric (Nordström conformal factor)
    let mut um = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    um.set_scenario(2);
    um.set_conformal_potential(2, 0.2, 8.0, 8.0, 4.0);
    let om = um.conformal_omega_at(8.0, 8.0);
    assert!(om.is_finite() && om > 0.0);
}

#[test]
fn t234_wasm_coverage_dirac2d_walls_flavour_light_spinor_weyl_twd() {
    // Dirac 2D + walls + flavour
    let mut ud = QuantumSpacetimeUniverse::new(24, 24, 1, 0.3, 0.0, 1.0);
    ud.set_scenario(2);
    assert!(ud.dirac_berry_phase(0.4, 32).is_finite());
    ud.inject_dirac_packet(12.0, 12.0, 3.0, 0.2, 0.0, 1);
    assert!(ud.dirac_spin(2).is_finite());
    let m0 = ud.dirac_mass_at(11, 12);
    ud.paint_dirac_mass(10, 0, 4, 24, -0.3);
    assert!((ud.dirac_mass_at(11, 12) + 0.3).abs() < 1e-5);
    let wf = ud.near_wall_fraction(3);
    assert!(wf.is_finite() && (0.0..=1.0).contains(&wf));
    ud.mask_near_dirac_wall(3);
    let prof = ud.dirac_strip_mode_profile(24, 0.3, -0.3, 8.0, 0.1, 0.1);
    assert_eq!(prof.len(), 24);
    ud.clear_dirac_mass();
    assert!((ud.dirac_mass_at(11, 12) - m0).abs() < 1e-5);

    ud.set_flavour_mixing(&[0.1, 0.2], &[0.5], 0.0);
    assert!(!ud.flavour_norms_ptr().is_null());

    // Light 2D
    let mut ul = QuantumSpacetimeUniverse::new(16, 16, 1, 0.0, 0.0, 1.0);
    ul.set_scenario(4);
    ul.step();
    assert!(ul.light_index_at(8, 8).is_finite());
    assert!(ul.light_rounds() >= 1);
    assert!(ul.light_mode_phase(0.2, 0.1).is_finite());
    assert!(ul.light_band_energy_th(0.3, 0.3, 0.2, 0.1).is_finite());

    // Spinor 3D + Weyl
    let mut us = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, 0.0, 1.0);
    us.set_scenario(2);
    assert!(!us.dirac_order_fixed());
    us.set_packet_parts(true);
    us.set_distinguishable_parts(true);
    us.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.2, 0.0, 0.0, 1, 0);
    assert!(us.part_norm(0) > 0.5);
    assert_eq!(us.spinor_band_levels(0.2, 0.1, 0.0).len(), 2);
    assert!(us.spinor_dispersion(0.2, 0.1, 0.0).is_finite());
    assert!(us.part_field_mean(0, 0, 0).is_finite());
    assert!(us.spinor_matter_energy().is_finite());
    let mut us2 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, 0.0, 1.0);
    us2.set_scenario(2);
    assert!(us.spinor_density_distance(&us2).is_finite());

    let mut uw = QuantumSpacetimeUniverse::new(8, 8, 1, 0.0, 0.0, 1.0);
    uw.set_scenario(3);
    assert_eq!(uw.weyl_variant(), 0);
    assert!(uw.weyl_kz().is_finite());
    let nodes = uw.weyl_nodes(6, 7);
    assert!(nodes.len().is_multiple_of(5));
    let pump = uw.weyl_pump_run(0.0, 0.05, 6, 2);
    assert!(!pump.is_empty() && pump.iter().all(|v| v.is_finite()));

    // Wilson–Dirac 3D
    let mut ut = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    ut.set_scenario(7);
    ut.twd_store_gauss();
    assert!(ut.gauss_residual() < 1e-12);
}

#[test]
fn t235_wasm_coverage_analog_unruh_floquet_open_quantum() {
    // Analog strip + Hawking incremental API + parametric_resonance
    let mut ua = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    let pr = ua.parametric_resonance(0.5, -0.05, 0.5, 1, 64, 0.0);
    assert_eq!(pr.len(), 5);
    assert!(pr.iter().all(|v| v.is_finite()));
    ua.acoustic_strip_init(64, 2, -0.05, -0.01, 20.0, 1.35);
    ua.strip_step(4);
    assert_eq!(ua.strip_time(), 4.0);
    ua.strip_history(4, 2);
    assert_eq!(ua.strip_density().len(), 64);
    assert_eq!(ua.strip_sound_profile().len(), 64);
    assert!(ua.hawking_begin(0, 2, 4, 8));
    let frac = ua.hawking_advance(100);
    assert!((frac - 1.0).abs() < 1e-12);
    assert!(ua.hawking_map_size() > 0 && !ua.hawking_map_ptr().is_null());
    assert!(!ua.hawking_rows().is_empty());
    ua.hawking_cancel();

    // Unruh entanglement spectrum
    let ue = ua.unruh_entanglement_spectrum(16, 4);
    assert!(!ue.is_empty() && ue.iter().all(|v| v.is_finite()));

    // Floquet grid accessors
    let mut uf = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uf.set_scenario(9);
    assert!(uf.floquet_size() > 0);
    let _ = uf.floquet_site(0, 0);

    // Open quantum legacy length + Wigner grid accessors
    let mut uo = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    assert_eq!(uo.open_quantum_out_len(), 0);
    let w = uo.wigner_open_oscillator(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.1, 4, 16, 4.0);
    assert_eq!(w.len(), 11);
    assert_eq!(uo.wigner_grid_size(), 16);
    assert!(!uo.wigner_grid_ptr().is_null());
}

#[test]
fn t236_p0_cross_engine_ffi_safety_parser_dos_and_chiral_cap() {
    use crate::floquet::chiral_counts;
    use crate::via_b_causal_pt::parse_pt_checkpoint_json;

    // 1. Matriz FFI cross-engine: los 9 motores autónomos (buffer_read vacío) no deben hacer panic
    //    al invocar mutadores de materia/barreras (`add_wall`, `mask_near_dirac_wall`, `add_field_from`).
    let check_autonomous = |u: &mut QuantumSpacetimeUniverse, other: &QuantumSpacetimeUniverse, label: &str| {
        assert!(!u.has_matter_read(), "{label} debería liberar buffer_read");
        assert!(!other.has_matter_read(), "{label} (par) debería liberar buffer_read");
        u.add_wall(1, 1, 0, 2, 2, 1);
        u.mask_near_dirac_wall(2);
        u.inject_wall_packet(4, 4.0, 2.0, 0.1);
        u.imprint_vortex(4.0, 4.0, 1);
        u.add_field_from(other, 0, 0, 0, 0.0);
    };

    // 1a. Motores autónomos 2D: Higgs, Light (4), Kaplan (5), Skyrme (8), Floquet (9), AnalogStrip (10/0), AnalogBatch (10/1)
    let mut uh1 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    let mut uh2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    uh1.set_em(2, 0.2, 0.25);
    uh1.set_higgs(1, 1.0, 0.04);
    uh2.set_em(2, 0.2, 0.25);
    uh2.set_higgs(1, 1.0, 0.04);
    check_autonomous(&mut uh1, &uh2, "Higgs");

    for sc in [4u32, 5, 8, 9, 10] {
        let mut u1 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
        let mut u2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
        u1.set_scenario(sc);
        u2.set_scenario(sc);
        check_autonomous(&mut u1, &u2, &format!("scenario {sc}"));
        if sc == 10 {
            u1.set_analog_setup(1);
            u2.set_analog_setup(1);
            check_autonomous(&mut u1, &u2, "AnalogBatch");
        }
    }

    // 1b. Motores autónomos 3D: StandardModel (6) y WilsonDirac3d (7)
    for sc in [6u32, 7] {
        let mut u1 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, 0.0, 1.0);
        let mut u2 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, 0.0, 1.0);
        u1.set_scenario(sc);
        u2.set_scenario(sc);
        check_autonomous(&mut u1, &u2, &format!("3D scenario {sc}"));
    }

    // 2. Parser JSON estricto de checkpoints PT: escapes truncados, strings sin cerrar y UTF-8 tras `\`
    let valid = r#"{
      "note": "ok\"val\\esc",
      "n_elem": 2,
      "matter_mode": 0,
      "rng_seed": 42,
      "betas": [0.0, 0.15],
      "perms": [[0, 1], [1, 0]],
      "spins": [[1, -1], [-1, 1]]
    }"#;
    assert!(parse_pt_checkpoint_json(valid, 2, 0, 2).is_some());
    for malformed in [
        r#"{"a":"\}"#,
        r#"{"n_elem":2,"a":"\}"#,
        "{\"\\á\":1,\"n_elem\":2}",
        "{\"n_elem\":2,\"a\":\"\\á\"}",
        r#"{"n_elem":2,"unterminated":"abc}"#,
        r#"{"\"}"#,
    ] {
        assert!(
            parse_pt_checkpoint_json(malformed, 2, 0, 2).is_none(),
            "El parser JSON debía rechazar limpiamente sin panic: {malformed:?}"
        );
    }

    // 3. `analog.rs`: búsqueda binaria exacta en `horizon_formation` y cota de `ramp` en `hawking_begin`
    let mut ua = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    // Configuración transónica (c_sub > v_g > c_super) para que el horizonte se forme a mitad de la rampa
    ua.acoustic_strip_init(128, 2, -0.01, -0.01 / 16.0, 60.0, 1.35);
    let st = ua.an.strip.as_ref().expect("strip inicializada");
    let linear_ref = |ramp: u32| -> f64 {
        if ramp == 0 {
            return 0.0;
        }
        let v = st.vg.abs();
        for n in 0..=ramp {
            let x = (n as f64 / ramp as f64).clamp(0.0, 1.0);
            let sr = x * x * (3.0 - 2.0 * x);
            let cmin = st.g.iter().map(|g| st.sound(st.g_sub + (g - st.g_sub) * sr)).fold(f64::INFINITY, f64::min);
            if cmin <= v {
                return n as f64;
            }
        }
        f64::NAN
    };
    for ramp in [0u32, 1, 7, 100, 1000] {
        let got = st.horizon_formation(ramp);
        let want = linear_ref(ramp);
        assert!(
            (got.is_nan() && want.is_nan()) || (got - want).abs() == 0.0,
            "horizon_formation({ramp}): got={got} vs want={want}"
        );
        if ramp >= 100 {
            assert!(got > 0.0 && got < ramp as f64, "Se esperaba formación interior del horizonte en ramp={ramp}, got={got}");
        }
    }
    // Incluso con `u32::MAX` debe terminar en O(W + log ramp) y acotarse en `hawking_begin`
    let th_huge = st.horizon_formation(u32::MAX);
    assert!(th_huge.is_finite() && th_huge > 0.0 && th_huge < u32::MAX as f64);
    assert!(ua.hawking_begin(0, u32::MAX, 4, 32));
    let info = ua.hawking_vacuum_info();
    assert_eq!(info[2], 50_000.0, "hawking_begin debe acotar ramp a 50_000, recibido {}", info[2]);
    assert!((ua.hawking_advance(100) - 1.0).abs() < 1e-12);
    let lobe = ua.hawking_lobe(0.5, 0.1, 0.5, 0.1);
    assert!(lobe.len() >= 4);
    ua.hawking_cancel();

    // Tira sin horizonte (subsónica en todo el dominio): `horizon_formation(u32::MAX)` devuelve NaN sin colgarse
    ua.acoustic_strip_init(64, 1, -0.05, -0.05, 0.0, 1.35);
    assert!(ua.an.strip.as_ref().unwrap().horizon_formation(u32::MAX).is_nan());

    // 4. `floquet.rs`: `chiral_counts` rechaza mallas sobredimensionadas antes de asignar O(n²)
    assert!(chiral_counts(0, 512, 1, 0.0, 0.05).iter().all(|v| v.is_nan()));
    assert!(chiral_counts(1, 6, 1, 0.0, 0.05).iter().all(|v| v.is_nan()));
    let ok = chiral_counts(0, 6, 1, 0.0, 0.05);
    assert!(ok.iter().all(|v| v.is_finite()) && ok[2].abs() < 1e-12);
}

#[test]
fn t237_p1_physics_clear_em_higgs_and_weyl_worker_helpers() {
    use crate::mps::mps_interacting_lightcone;

    // 1. `seed_thomas_fermi`: evita R½ negativo si la densidad media satura ρ₀ y respeta `ncol > 1`
    let mut utf = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.05, 1.0);
    utf.set_gravity(1, 1e-6);
    let tf_small = utf.seed_thomas_fermi(0.05);
    assert_eq!(tf_small.len(), 3);
    assert!(
        tf_small[2].is_nan(),
        "seed_thomas_fermi en caja menor que la estrella debe devolver R½ = NaN (no negativo): {:?}",
        tf_small
    );
    let mut utf_col = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.5, 1.0);
    utf_col.set_gauge_group(2);
    utf_col.set_gravity(1, 0.05);
    let tf_col = utf_col.seed_thomas_fermi(0.5);
    assert!(tf_col[0].is_finite() && tf_col[2].is_finite() && tf_col[2] > 0.0, "TF SU(2): {:?}", tf_col);
    let center = (8 * 16 + 8) * 16 + 8;
    let stride = utf_col.stride();
    let ncol = utf_col.ncol;
    assert_eq!(ncol, 2);
    for k in 0..utf_col.nc {
        assert!(
            utf_col.buffer_read[center * stride + 2 * (k * ncol)] > 0.0,
            "canal {k} color 0 debe estar poblado"
        );
        assert_eq!(
            utf_col.buffer_read[center * stride + 2 * (k * ncol + 1)],
            0.0,
            "canal {k} color 1 no debe contaminarse"
        );
    }

    // 2. `mps_interacting_lightcone`: L % 4 == 2 en fase gapped (|2Δ/w| > 1) no aniquila y devuelve v_bethe = NaN
    let gapped = mps_interacting_lightcone(10, 0.5, 1.5, 8, 0.1, 6);
    assert_eq!(gapped.len(), 5);
    assert!(gapped[1].is_nan(), "v_bethe debe ser NaN en fase gapped |2Δ/w| > 1, got {}", gapped[1]);
    assert!(gapped[4].is_finite() && gapped[4] > 0.0, "r_final debe ser positivo y finito (no aniquilado): {}", gapped[4]);
    let gapless = mps_interacting_lightcone(10, 0.5, 0.0, 8, 0.1, 6);
    assert!((gapless[1] - 1.0).abs() < 1e-12, "v_bethe en Δ=0 debe ser 2w=1.0, got {}", gapless[1]);

    // 3. `clear_em()` limpia SU(2) y SU(3) en el Modelo Estándar (donde `ncol == 1`) y SU(2) en Higgs doblete
    let mut usm = QuantumSpacetimeUniverse::new(8, 8, 8, 0.0, 0.0, 1.0);
    usm.set_scenario_sm(1, true, true, 0.4, 0.2, 0.5);
    assert_eq!(usm.ncol, 1);
    usm.ym.e.fill(0.25);
    usm.sm.ym3.e.fill(-0.35);
    usm.em.e.fill(0.15);
    usm.clear_em();
    assert!(usm.ym.e.iter().all(|&v| v == 0.0), "clear_em debe poner a cero SU(2) en SM");
    assert!(usm.sm.ym3.e.iter().all(|&v| v == 0.0), "clear_em debe poner a cero SU(3) en SM");
    assert!(usm.em.e.iter().all(|&v| v == 0.0), "clear_em debe poner a cero U(1)_Y en SM");
    assert!(usm.sm_gauss_residuals().iter().all(|&r| r < 1e-12), "residuos de Gauss en SM tras clear_em");

    let mut uh = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    uh.set_em(2, 0.0, 0.25);
    uh.set_electroweak_couplings(0.35, 0.22);
    uh.set_higgs(2, 1.0, 0.01);
    assert!((uh.higgs_g() - 0.35).abs() < 1e-6);
    assert!((uh.higgs_gp() - 0.22).abs() < 1e-6);
    uh.ym.e.fill(0.4);
    uh.clear_em();
    assert!(uh.ym.e.iter().all(|&v| v == 0.0), "clear_em debe poner a cero SU(2) en Higgs doblete");
    assert!(uh.higgs_gauss_residuals().iter().all(|&r| r < 1e-12));

    // 4. Helpers sin estado de Weyl para Web Worker
    let uw = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let nodes = uw.weyl_nodes_for(2, 20, 56);
    assert!(!nodes.is_empty() && nodes.len().is_multiple_of(5));
    let w3 = uw.weyl_winding_for(2, 8, true);
    assert!(w3.is_finite() && (w3 - 1.0).abs() < 0.05, "W3 media zona bombeos ≈ 1, got {w3}");
    let sp = uw.weyl_branch_autocorr_2d(8, 8, 0, 2, 0.1, 32, 56);
    assert!(!sp.is_empty() && sp.len().is_multiple_of(2) && sp.iter().all(|v| v.is_finite()));
    let br = uw.weyl_adiabatic_branch_2d(4, 4, 0, 1, 0.05, 0.15, 0.1, 0.05);
    assert!(!br.is_empty() && br.len().is_multiple_of(3) && br.iter().all(|v| v.is_finite()));
    let pump = uw.weyl_pump_run_2d(4, 4, 0, 1, 0.05, 0.02, 4, 2);
    assert!(!pump.is_empty() && pump.len().is_multiple_of(3) && pump.iter().all(|v| v.is_finite()));
}

#[test]
fn t238_p2_fft_cache_sm_twd_invariants_and_json_fuzz() {
    use crate::dmrg::run_two_species_lorentz_rg;
    use crate::research_io::write_research_file;
    use crate::rng::SplitMix64;
    use crate::via_b_causal_pt::parse_pt_checkpoint_json;

    // 1. Sin doble asignación 3D: set_scenario_sm / set_scenario_twd desde escenario 0 aplican directo
    let mut usm = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.1, 1.0);
    assert_eq!(usm.scenario(), 0);
    usm.set_scenario_sm(1, false, false, 0.55, 0.25, 0.7);
    assert_eq!(usm.scenario(), 6);
    assert!(usm.sm.active && !usm.sm.quarks && usm.sm.ym3.u.is_empty());
    let sm_res = usm.sm_gauss_residuals();
    assert!(sm_res[0].is_nan() && sm_res[1] < 1e-12 && sm_res[2] < 1e-12, "residuos SM sin quarks: {:?}", sm_res);

    let mut utwd = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.1, 1.0);
    utwd.set_scenario_twd(0.2, 1.0, 0.25, 0.5, true);
    assert_eq!(utwd.scenario(), 7);
    assert!(utwd.scenario_state.twd().is_some_and(|t| t.active && t.dynamic));

    // 2. Sincronización de `scenario` en skyrme_init / floquet_anomalous_init y corte 3D en render_skyrme
    let mut usky = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.0, 1.0);
    usky.skyrme_init(1, 0.35, 1.4);
    assert_eq!(usky.scenario(), 8, "skyrme_init debe mantener scenario == 8");
    usky.set_view(1, 0);
    usky.render_rgba();
    let img_edge = usky.image.clone();
    usky.set_view(1, 8);
    usky.render_rgba();
    assert_ne!(img_edge, usky.image, "render_skyrme en modo corte debe responder a self.slice");

    let mut uflq = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uflq.floquet_anomalous_init(0, 10, 0.0);
    assert_eq!(uflq.scenario(), 9, "floquet_anomalous_init debe mantener scenario == 9");

    // 3. `reset_lab_buffers()` libera capacidad de twd_out y sky_quant
    utwd.twd_out = vec![1.0; 1024];
    utwd.sky_quant = vec![2.0; 1024];
    utwd.reset_lab_buffers();
    assert_eq!(utwd.twd_out.capacity(), 0);
    assert_eq!(utwd.sky_quant.capacity(), 0);

    // 4. `dmrg`: corte inter-peldaño limpio con `n_rungs` impar (nr = 7)
    let drg = run_two_species_lorentz_rg(7, 1.0, 0.6, 0.5, 12);
    assert!(drg.len() >= 8 && drg.iter().all(|v| v.is_finite()), "DMRG con nr impar debe ser finito: {:?}", drg);

    // 5. `analog`: bisección dinámica en `gaussian_same_purity_comparison` no satura en γ_diff = 50
    let ua = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let cmp = ua.gaussian_same_purity_comparison(0.6, 0.1, 10.0, 500.0, 2.0);
    assert_eq!(cmp.len(), 9);
    assert!(cmp.iter().all(|v| v.is_finite()), "gaussian_same_purity_comparison debe ser finito: {:?}", cmp);
    assert!(
        (cmp[0] - cmp[4]).abs() < 1e-4,
        "pureza A ({}) y B ({}) deben igualarse incluso con γ_diff > 50 (got γ_diff={})",
        cmp[0],
        cmp[4],
        cmp[8]
    );
    assert!(cmp[8] > 50.0, "esperado γ_diff > 50 para baño térmico fuerte, recibido {}", cmp[8]);

    // 6. `research_io`: rechazo de caracteres de control y barra invertida en rutas
    for bad in ["sub\\file.json", "bad\nname.json", "bad\rname.json", "bad\tname.json", "a\x07b.json"] {
        assert!(write_research_file(bad, "{}").is_err(), "debía rechazar ruta insegura {bad:?}");
    }

    // 7. Fuzzing determinista de `parse_pt_checkpoint_json` (200 entradas mutadas/UTF-8/truncadas, cero panics)
    let mut rng = SplitMix64::new(0xF022_B175);
    let alphabet = [
        "{", "}", "[", "]", "\"", "\\", ":", ",", " ", "\n", "\t", "0", "1", "9", "-", ".", "e",
        "n_elem", "perm", "á", "π", "🚀", "\\\"", "\\\\", "\\u00",
    ];
    for _ in 0..200 {
        let len = (rng.next_u64() as usize) % 48;
        let mut s = String::new();
        for _ in 0..len {
            let tok = alphabet[(rng.next_u64() as usize) % alphabet.len()];
            s.push_str(tok);
        }
        let _ = parse_pt_checkpoint_json(&s, 4, 0, 2);
    }
}

#[test]
fn t239_p3_scenario_state_algebra_and_cholesky_invariants() {
    use crate::linalg::{cholesky_half_log_det_lower, m2x2_dag, m2x2_mul, M2x2};
    use crate::spinor::cx;
    use crate::sun::{quat_mul, quat_mul_hamilton};
    use crate::ScenarioState;

    // 1. Exclusividad compile-time de `ScenarioState` (solo un escenario autónomo activo a la vez)
    let mut u2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    assert!(matches!(u2.scenario_state, ScenarioState::Base));

    u2.set_scenario(4);
    assert!(matches!(u2.scenario_state, ScenarioState::Light(_)));
    assert!(u2.scenario_state.kaplan().is_none() && u2.scenario_state.floquet().is_none());

    u2.set_scenario(5);
    assert!(matches!(u2.scenario_state, ScenarioState::Kaplan(_)));
    assert!(u2.scenario_state.light().is_none());

    u2.floquet_anomalous_init(0, 10, 0.0);
    assert!(matches!(u2.scenario_state, ScenarioState::Floquet(_)));
    assert!(u2.scenario_state.kaplan().is_none());

    u2.set_scenario(0);
    assert!(matches!(u2.scenario_state, ScenarioState::Base));

    let mut u3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u3.set_scenario_twd(0.1, 1.0, 0.3, 0.2, true);
    assert!(matches!(u3.scenario_state, ScenarioState::WilsonDirac3d(_)));

    u3.skyrme_init(1, 0.5, 2.0);
    assert!(matches!(u3.scenario_state, ScenarioState::Skyrme(_)));
    assert!(u3.scenario_state.twd().is_none());

    u3.set_scenario(0);
    assert!(matches!(u3.scenario_state, ScenarioState::Base));

    // Los métodos por lotes independientes del escenario (twd_homogeneous_run, skyrme_radial_quantization)
    // siguen funcionando desde `ScenarioState::Base` escribiendo en `twd_out` y `sky_quant`.
    let p_sky = u3.skyrme_radial_quantization();
    assert!(!p_sky.is_null() && u3.sky_quant.len() == 7 && u3.sky_quant.iter().all(|v| v.is_finite()));
    let p_twd = u3.twd_homogeneous_run(0.3, 0.3, 0.01, 1, 1.0, 0.2);
    assert!(!p_twd.is_null() && !u3.twd_out.is_empty() && u3.twd_out[0].is_finite());
    assert!(matches!(u3.scenario_state, ScenarioState::Base));
    assert_eq!(u3.open_quantum_out_len(), 0);

    // 2. Separación explícita de convenciones de cuaterniones: Pauli (SU(2), −a×b) vs Hamilton (+a×b)
    let qi = [0.0, 1.0, 0.0, 0.0];
    let qj = [0.0, 0.0, 1.0, 0.0];
    let p_ij = quat_mul(&qi, &qj);
    let h_ij = quat_mul_hamilton(&qi, &qj);
    assert!((p_ij[3] + 1.0).abs() < 1e-15, "Pauli (iσ₁)(iσ₂) = -iσ₃ ⇒ k=-1, got {:?}", p_ij);
    assert!((h_ij[3] - 1.0).abs() < 1e-15, "Hamilton i·j = +k ⇒ k=+1, got {:?}", h_ij);

    // 3. Álgebra 2×2 unificada: U·U† = I para una matriz unitaria SU(2)
    let th = 0.73f64;
    let u2x2: M2x2 = [
        [cx(th.cos(), 0.0), cx(0.0, -th.sin())],
        [cx(0.0, -th.sin()), cx(th.cos(), 0.0)],
    ];
    let prod = m2x2_mul(&u2x2, &m2x2_dag(&u2x2));
    assert!((prod[0][0] - cx(1.0, 0.0)).norm() < 1e-15);
    assert!((prod[1][1] - cx(1.0, 0.0)).norm() < 1e-15);
    assert!(prod[0][1].norm() < 1e-15 && prod[1][0].norm() < 1e-15);

    // 4. `cholesky_half_log_det_lower` rechaza matrices no definidas positivas con NaN
    let mut non_pd = vec![1.0, 2.0, 2.0, 1.0]; // autovalores 3 y -1
    assert!(cholesky_half_log_det_lower(&mut non_pd, 2).is_nan());
    let mut pd = vec![4.0, 0.0, 0.0, 9.0]; // det = 36 => 0.5 ln(36) = ln(6)
    let half_ld = cholesky_half_log_det_lower(&mut pd, 2);
    assert!((half_ld - 6.0f64.ln()).abs() < 1e-14);
}
