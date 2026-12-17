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
fn t260_p3_medium_edge_cases_and_consolidated_engines() {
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
fn t261_wasm_coverage_core_analysis_seed_spectral_vortex_ergo() {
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
fn t262_wasm_coverage_em_yangmills_bosons_plasma() {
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
fn t263_wasm_coverage_gravity_higgs_string_metric() {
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
fn t265_wasm_coverage_dirac2d_walls_flavour_light_spinor_weyl_twd() {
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
fn t266_wasm_coverage_analog_unruh_floquet_open_quantum() {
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
fn t267_p0_cross_engine_ffi_safety_parser_dos_and_chiral_cap() {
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
fn t268_p1_physics_clear_em_higgs_and_weyl_worker_helpers() {
    use crate::mps::mps_interacting_lightcone;

    // 1. `seed_thomas_fermi`: evita R½ negativo si la densidad media satura ρ₀ y respeta `ncol > 1`
    let mut utf = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, -0.05, 1.0);
    utf.set_gravity(1, 1e-6);
    let tf_small = utf.seed_thomas_fermi(0.05);
    assert_eq!(tf_small.len(), 3);
    assert!(
        tf_small[2].is_nan(),
        "seed_thomas_fermi en caja menor que la estrella debe devolver R½ = NaN (no negativo): {:?}",
        tf_small
    );
    let mut utf_col = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, -0.5, 1.0);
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
fn t269_p2_fft_cache_sm_twd_invariants_and_json_fuzz() {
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

    // 3. `reset_lab_buffers()` libera capacidad de batch.twd_out y batch.sky_quant
    utwd.batch.twd_out = vec![1.0; 1024];
    utwd.batch.sky_quant = vec![2.0; 1024];
    utwd.reset_lab_buffers();
    assert_eq!(utwd.batch.twd_out.capacity(), 0);
    assert_eq!(utwd.batch.sky_quant.capacity(), 0);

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
fn t271_p3_scenario_state_algebra_and_cholesky_invariants() {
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
    // siguen funcionando desde `ScenarioState::Base` escribiendo en `batch.twd_out` y `batch.sky_quant`.
    let p_sky = u3.skyrme_radial_quantization();
    assert!(!p_sky.is_null() && u3.batch.sky_quant.len() == 7 && u3.batch.sky_quant.iter().all(|v| v.is_finite()));
    let p_twd = u3.twd_homogeneous_run(0.3, 0.3, 0.01, 1, 1.0, 0.2);
    assert!(!p_twd.is_null() && !u3.batch.twd_out.is_empty() && u3.batch.twd_out[0].is_finite());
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

#[test]
fn t272_p0_audit_fixes() {
    use crate::mps::Mps;
    use rustfft::num_complex::Complex;
    use std::f64::consts::PI;

    let cx = |re: f64, im: f64| Complex::new(re, im);

    // C-01: Contracción de entornos derechos en MPS complejos en forma canónica izquierda (sin canonizar a derecha)
    let inv_s2 = 1.0 / 2.0f64.sqrt();
    let mps = Mps {
        l: 2,
        dl: vec![1, 2],
        dr: vec![2, 1],
        // A0(s=0) = [1/√2, i/√2], A0(s=1) = [1/√2, -i/√2]; A1(s=0) = [1, i]^T, A1(s=1) = [0, 0]^T
        // Estado exacto: |ψ⟩ = √2 |10⟩ => ⟨σ^z_0⟩ = -1.0, ⟨σ^z_1⟩ = +1.0, ⟨σ^+_0 σ^-_1 + h.c.⟩ = 0.0
        a: vec![
            vec![cx(inv_s2, 0.0), cx(0.0, inv_s2), cx(inv_s2, 0.0), cx(0.0, -inv_s2)],
            vec![cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 1.0), cx(0.0, 0.0)],
        ],
        bond_s: vec![vec![1.0]],
        right_canonical: false,
        scratch: Default::default(),
    };
    let sz = mps.expect_sz();
    assert!(
        (sz[0] + 1.0).abs() < 1e-14 && (sz[1] - 1.0).abs() < 1e-14,
        "C-01: MPS complejo canónico izquierdo debe dar ⟨σ^z⟩=(-1, +1), obtenido {:?}",
        sz
    );
    // Estado con ⟨σ^+_0 σ^-_1 + h.c.⟩ != 0 en forma canónica izquierda compleja:
    // |ψ⟩ = (|01⟩ + i|10⟩)/√2 tiene ⟨σ^+_0 σ^-_1 + σ^-_0 σ^+_1⟩ = 0 y (|01⟩ + |10⟩)/√2 tiene +1.
    // A0(0) = [1, 0], A0(1) = [0, i]; A1(0) = [0, -i]^T, A1(1) = [1, 0]^T => |ψ⟩ = |01⟩ + |10⟩
    let mps_xy = Mps {
        l: 2,
        dl: vec![1, 2],
        dr: vec![2, 1],
        a: vec![
            vec![cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0), cx(0.0, 1.0)],
            vec![cx(0.0, 0.0), cx(1.0, 0.0), cx(0.0, -1.0), cx(0.0, 0.0)],
        ],
        bond_s: vec![vec![1.0]],
        right_canonical: false,
        scratch: Default::default(),
    };
    let (e_xy, _) = mps_xy.schwinger_energy(1.0, 0.0, 0.0, &[0, 0]);
    assert!(
        (e_xy - 1.0).abs() < 1e-14,
        "C-01: energía XY compleja sobre (|01⟩+|10⟩)/√2 debe ser +1.0, obtenido {e_xy}"
    );

    // C-02: Proyección longitudinal vs transversal en analyze_growing_mode para k oblicuo (π/2, -π/2)
    let make_field_snapshot = |w: usize, h: usize, longitudinal: bool| -> Vec<f64> {
        let n = w * h;
        let kx = 0.5 * PI;
        let ky = -0.5 * PI;
        // Para E_a(r) = Re[amp_a * exp(i(kx*x + ky*y))], el modo (kx, ky) tiene Ê_a = (n/2)*amp_a.
        // d = (1 - e^{-i kx}, 1 - e^{-i ky}) = (1 + i, 1 - i).
        // Longitudinal: amp = d* = (1 - i, 1 + i) => d·amp = |d|^2 != 0.
        // Transversal:  amp = (1 - i, -(1 + i)) => d·amp = (1+i)(1-i) - (1-i)(1+i) = 0.
        let (ax, ay) = if longitudinal { (cx(1.0, -1.0), cx(1.0, 1.0)) } else { (cx(1.0, -1.0), cx(-1.0, -1.0)) };
        let mut frame = vec![0.0f64; 2 * n];
        for y in 0..h {
            for x in 0..w {
                let ph = Complex::from_polar(1.0, kx * x as f64 + ky * y as f64);
                let i = y * w + x;
                frame[i] = (ax * ph).re;
                frame[n + i] = (ay * ph).re;
            }
        }
        frame
    };
    let mut ulon = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    let mut utrn = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    let flon = make_field_snapshot(16, 16, true);
    let ftrn = make_field_snapshot(16, 16, false);
    for _ in 0..8 {
        ulon.modes.frames.push_back(flon.clone());
        utrn.modes.frames.push_back(ftrn.clone());
    }
    let mlon = ulon.analyze_growing_mode(0.5);
    let mtrn = utrn.analyze_growing_mode(0.5);
    assert!(
        mlon[3] > 0.999 && mtrn[3] < 1e-12,
        "C-02: fracción longitudinal invertida en k=(π/2,-π/2): lon={}, trn={}",
        mlon[3],
        mtrn[3]
    );

    // C-03: free_vortex_profile satura en 1.0 para r >= 20ξ (sin caer a la pared en 40ξ) y add_disk_wall preserva interior si rad/ξ > 200
    let (vh, vtab) = crate::ergo::free_vortex_profile(1, 0.5, 1.0);
    assert!(
        vtab.last().copied().unwrap_or(0.0) > 0.99,
        "C-03: free_vortex_profile no debe incluir la caída de la pared en 40ξ (last={:?}, h={vh})",
        vtab.last()
    );
    let mut uv = QuantumSpacetimeUniverse::new(64, 64, 1, 0.5, -0.5, 1.0);
    uv.set_scenario(1);
    uv.set_g(-0.5);
    uv.seed_uniform_background(0.5, 0.0, 1);
    uv.imprint_vortex_radial(10.0, 10.0, 1);
    let far_rho = uv.density(uv.idx(42, 42, 0)) as f64;
    assert!(
        far_rho > 0.45,
        "C-03: fondo superfluido a r >> 20ξ destruido tras imprint_vortex_radial: rho={far_rho}"
    );
    // add_disk_wall con rad / xi > 200 (aquí g grande => xi muy pequeño) no debe vaciar la corona interior ni r = 0
    let mut ud = QuantumSpacetimeUniverse::new(64, 64, 1, 0.5, -10.0, 1.0);
    ud.set_scenario(1);
    ud.set_g(-10.0);
    ud.seed_uniform_background(0.5, 0.0, 1);
    ud.add_disk_wall(32.0, 32.0, 28.0);
    let center_rho = ud.density(ud.idx(32, 32, 0)) as f64;
    let inner_rho = ud.density(ud.idx(32 + 20, 32, 0)) as f64;
    assert!(
        center_rho > 0.45 && inner_rho > 0.45,
        "C-03: add_disk_wall vació el interior para rad/ξ > 200 (centro={center_rho}, r=20={inner_rho})"
    );

    // C-04: Estabilidad CFL de gravity_wave_step con amortiguamiento centrado en el borde c_g = 0.999/√dim y η alto
    for &(eta, cg) in &[(0.02f32, 0.999 / 2.0f32.sqrt()), (0.5f32, 0.7f32), (1.0f32, 0.999 / 2.0f32.sqrt())] {
        let mut ug = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
        ug.set_gravity(2, 1e-6);
        ug.set_gravity_speed(cg, eta);
        ug.inject_energy_blob(8, 8, 0, 2.0, 10.0);
        ug.step_n(200);
        let rng_phi = ug.gravity_phi_range();
        assert!(
            rng_phi.is_finite() && rng_phi < 1e4,
            "C-04: onda gravitatoria inestable para cg={cg}, eta={eta}: phi_range={rng_phi}"
        );
    }

    // C-05: sm_apply_zprime_hop preserva exactamente las leyes de Gauss SU(3)×SU(2)×U(1)_Y con bosones dinámicos
    let mut usm = QuantumSpacetimeUniverse::new(6, 6, 6, 0.0, 0.0, 1.0);
    usm.set_scenario(6);
    usm.set_scenario_sm(3, true, true, 0.6, 0.4, 0.8);
    let ym = usm.random_yukawa_matrices(11, false);
    usm.set_yukawa_matrices_sm(&ym[0..18], &ym[18..36], &ym[36..54]);
    usm.set_sm_bosons_dynamic(true);
    usm.seed_sm_random(0.05, 99);
    usm.set_sm_zprime_field(2, 0.15, 0.12);
    usm.step_n(4);
    let gr = usm.sm_gauss_residuals();
    assert!(
        gr.iter().all(|&v| v.is_finite() && v < 1e-11),
        "C-05: Z' con bosones dinámicos violó la ley de Gauss: {:?}",
        gr
    );

    // C-06: set_uniform_colour_b desde modos Higgs 1 y 2 reasigna búferes y permite step() sin panic
    for hmode in [1u32, 2u32] {
        let mut ub = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
        ub.set_higgs(hmode, 1.0, 0.01);
        ub.set_uniform_colour_b(1, 0.01);
        ub.step_n(2);
        assert!(ub.charged_gluon_energy().is_finite());
        assert!(ub.gauss_residual().is_finite() && ub.gauss_residual() < 1e-10);
    }

    // C-07: copy_gauge_from no debe hacer panic cuando difieren los tamaños auxiliares (YmField::new vs new_minimal)
    let mut ua = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    ua.set_gauge_group(2);
    let mut ub = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    ub.set_gauge_group(2);
    ub.ym = crate::yangmills::YmField::new_minimal(2, ub.dim, ub.n);
    ua.copy_gauge_from(&ub);
    ub.copy_gauge_from(&ua);
    assert_eq!(ua.ym.u.len(), ub.ym.u.len());

    // C-08: skyrme_init llamado directamente desde Modelo Estándar (escenario 6) desactiva SM y activa Skyrme
    let mut us = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    us.set_scenario(6);
    assert!(us.sm.active);
    us.skyrme_init(1, 0.5, 2.0);
    assert!(!us.sm.active, "C-08: skyrme_init debe desactivar SM");
    assert_eq!(us.scenario(), 8);
    assert_eq!(us.engine, crate::ActiveEngine::Skyrme);
    assert_eq!(us.time_step(), 0);
    us.step();
    assert_eq!(us.time_step(), 1);
    assert!(us.skyrme_energy().is_finite());
}

/// Regresión integral de auditoría P1 (álgebra lineal, física numérica, FFI, I/O y máquinas de estado).
#[test]
fn t273_p1_audit_fixes() {
    use rustfft::num_complex::Complex;
    let cx = Complex::new;

    // 1. linalg::schur_eig: bloque de Jordan [[0,1],[0,0]] y escalado Wilkinson a 1e200
    let jordan = vec![cx(0.0, 0.0), cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)];
    let ej = crate::linalg::eig(jordan, 2);
    assert_eq!(ej.values.len(), 2);
    assert!(ej.values.iter().all(|v| v.re.is_finite() && v.im.is_finite() && v.norm() < 1e-12));
    assert!(ej.vectors.iter().all(|vec| vec.iter().all(|z| z.re.is_finite() && z.im.is_finite())));
    let big = vec![cx(1e200, 0.0), cx(1e200, 0.0), cx(0.0, 0.0), cx(2e200, 0.0)];
    let eb = crate::linalg::eig(big, 2);
    assert!(eb.values.iter().all(|v| v.re.is_finite() && v.im.is_finite()));

    // 2. linalg::hermitian_eigvals: matriz multiescala (1e6 y 1e-12) y gran escala (1e200)
    let multi = vec![
        cx(1e6, 0.0), cx(0.0, 0.0), cx(0.0, 0.0),
        cx(0.0, 0.0), cx(1.0, 0.0), cx(0.0, 0.0),
        cx(0.0, 0.0), cx(0.0, 0.0), cx(1e-12, 0.0),
    ];
    let ev_m = crate::linalg::hermitian_eigvals(multi, 3);
    assert!((ev_m[0] - 1e-12).abs() < 1e-24, "autovalor pequeño destruido: {:?}", ev_m);
    assert!((ev_m[1] - 1.0).abs() < 1e-12 && (ev_m[2] - 1e6).abs() < 1e-6);
    let huge_h = vec![
        cx(1e200, 0.0), cx(0.5e200, 0.0), cx(0.0, 0.0),
        cx(0.5e200, 0.0), cx(2e200, 0.0), cx(0.5e200, 0.0),
        cx(0.0, 0.0), cx(0.5e200, 0.0), cx(3e200, 0.0),
    ];
    let ev_h = crate::linalg::hermitian_eigvals(huge_h, 3);
    assert!(ev_h.iter().all(|v| v.is_finite() && *v > 0.0), "hermitian_eigvals 1e200: {:?}", ev_h);

    // 3. metric.rs: Ω y geodésica estables sin cancelación en cc = -50 (x* = -98, M = 1)
    let om_near = crate::metric::schwarzschild_omega(-98.0, 1.0);
    let expected_om = (-50.0_f64).exp().sqrt();
    assert!(om_near.is_finite() && (om_near / expected_om - 1.0).abs() < 1e-6, "Ω cerca del horizonte: {om_near} vs {expected_om}");
    let u_m = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let geo = u_m.schwarzschild_geodesic(-98.0, 1.0, 10);
    assert_eq!(geo.len(), 11);
    assert!(geo[10] < geo[0] && geo[10].is_finite(), "geodésica debe caer hacia el horizonte: {:?}", &geo[..3]);

    // 4. open_quantum.rs: RK4 subpasos en pozo doble rígido + partición Strang en Wigner cuártico rígido
    let dw = crate::open_quantum::run_false_vacuum_lockdown(crate::open_quantum::DoubleWellConfig {
        lambda: 5.0,
        v: 3.0,
        eps: 0.0,
        hbar: 0.5,
        gamma_dec: 0.0,
        monitor_kind: 0,
        t_max: 100.0,
        steps: 400,
    });
    assert!(dw.len() >= 10);
    assert!(dw[5] < dw[6], "energía inicial debe estar por debajo de la barrera: {} vs {}", dw[5], dw[6]);
    assert_eq!(dw[7], 0.0, "trayectoria clásica sub-barrera no debe cruzar por explosión RK4: cl_cross={}", dw[7]);
    let (w_sum, w_grid) = crate::open_quantum::run_wigner_open_oscillator(crate::open_quantum::WignerOscConfig {
        omega: 1.0,
        xi: 0.0,
        g3: 0.0,
        g4: 1.5,
        gamma_phi: 0.1,
        gamma_th: 0.2,
        n_th: 0.5,
        init_kind: 1,
        alpha0: 0.8,
        t_max: 2.0,
        steps: 20,
        grid_n: 24,
        lim: 4.0,
    });
    assert!(w_sum.iter().all(|v| v.is_finite()), "Wigner Strang rígido debe ser finito: {:?}", w_sum);
    assert!(w_grid.iter().all(|v| v.is_finite()));

    // 5. frontier.rs: detección de cierre en ε = π y c_cone mínimo en los 3 ejes
    let f_aniso = crate::frontier::scan_3d_lightlike_walk_impl(0.0, 0.0, 1.5, false, 16);
    assert!(f_aniso[4] < 0.15, "c_cone debe tomar el mínimo entre ejes (z tiene cos 1,5 ≈ 0,07): {}", f_aniso[4]);
    let f_pi = crate::frontier::scan_3d_lightlike_walk_impl(std::f64::consts::FRAC_PI_2, 0.0, 0.0, false, 16);
    assert!(f_pi[0] < 1e-2, "dobladores en ε=π deben detectarse como cierre de hueco: {}", f_pi[0]);

    // 6. analog.rs: invariantes gaussianos sin desbordamiento en compresión fuerte
    let u_an = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    let cmp = u_an.gaussian_same_purity_comparison(2.5, 1.0, 0.1, 0.5, 6.0);
    assert_eq!(cmp.len(), 9);
    assert!(cmp.iter().all(|v| v.is_finite()), "gaussian_same_purity_comparison debe evitar overflow: {:?}", cmp);

    // 7. planck.rs: grover_speed con k_over_m grande y photon_rotation sin aliasing + k=0
    let gs = crate::planck::grover_speed(2, 1.0, 100.0, [1.0, 0.0, 0.0]);
    assert!(gs.is_finite() && gs.abs() <= 1.05, "grover_speed estable: {gs}");
    assert_eq!(crate::planck::photon_rotation([0.0, 0.0, 0.0], 200), [0.0; 4]);
    let pr = crate::planck::photon_rotation([1.1, 0.7, 0.4], 400);
    assert!(pr.iter().all(|v| v.is_finite()) && (pr[0] - pr[1]).abs() < 1e-2, "photon_rotation sin aliasing: {:?}", pr);

    // 8. noncubic_pheno.rs: hermitian_eig complejo degenerado ortonormal y ordenado + guarda l=0
    let h_deg = vec![
        cx(2.0, 0.0), cx(0.0, -1.0), cx(0.0, 0.0),
        cx(0.0, 1.0), cx(2.0, 0.0), cx(0.0, 0.0),
        cx(0.0, 0.0), cx(0.0, 0.0), cx(3.0, 0.0),
    ];
    let (ev_nc, v_nc) = crate::noncubic_pheno::hermitian_eig(h_deg, 3);
    assert_eq!(ev_nc.len(), 3);
    assert!(ev_nc[0] <= ev_nc[1] + 1e-12 && ev_nc[1] <= ev_nc[2] + 1e-12);
    for a in 0..3 {
        for b in 0..3 {
            let dot: Complex<f64> = (0..3).map(|r| v_nc[r * 3 + a].conj() * v_nc[r * 3 + b]).sum();
            let exp = if a == b { 1.0 } else { 0.0 };
            assert!((dot - cx(exp, 0.0)).norm() < 1e-10, "base hermítica no ortonormal ({a},{b}): {dot}");
        }
    }
    let ks_empty = crate::noncubic_pheno::kaplan_sen_edge_modes(&[], &[], 0);
    assert!(ks_empty.omega_left.is_nan());

    // 9. mps.rs: cero recorte falso de flujo en vacío de Néel
    let mut mps_neel = crate::mps::Mps::neel_vacuum(6);
    let clipped = mps_neel.apply_schwinger_electric_mpo_with_cutoff(cx(0.1, 0.0), &[0; 6], 4, 16, 1e-12);
    assert_eq!(clipped, 0, "vacío de Néel no debe reportar flujo recortado espurio: {clipped}");

    // 10. unruh.rs: core_half_radius en campo uniforme devuelve NaN (omite capas vacías)
    let mut u_un = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, -0.01, 1.0);
    u_un.set_capacity(0.0);
    u_un.seed_uniform_background(1.0, 0.0, 1);
    let chr = u_un.core_half_radius();
    assert!(chr[0].is_nan() && (chr[1] - 1.0).abs() < 1e-4, "campo uniforme no debe tener R_1/2 finito: {:?}", chr);

    // 11. twd.rs: inject_twd_packet con masa negativa en k=0 inyecta norma no nula
    let mut u_twd = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_twd.set_scenario_bare(7);
    assert!(u_twd.buffer_read.is_empty(), "set_scenario_bare(7) no debe asignar búfer Grover");
    u_twd.set_scenario_twd(-0.5, 1.0, 0.2, 0.0, false);
    u_twd.inject_twd_packet(3.0, 3.0, 3.0, 1.5, 0.0, 0.0, 0.0, 1.0);
    assert!(u_twd.twd_norm() > 0.5, "inject_twd_packet con m < 0, k = 0 debe inyectar norma: {}", u_twd.twd_norm());

    // 12. vortex.rs: coordenadas fuera de [-4L, 5L] envueltas antes de las imágenes
    let mut u_v = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, -0.03, 1.0);
    u_v.set_scenario(1);
    u_v.seed_uniform_background(0.5, 0.0, 7);
    u_v.imprint_vortex(1000.5, -500.5, 1);
    u_v.imprint_vortex(1016.5, -500.5, -1);
    assert!(u_v.detect_vortices(0) >= 2, "vórtices con coordenadas grandes deben detectarse tras envolver");

    // 13. higgs.rs + em.rs + lib.rs: CFL clamp, rechazo set_em(0) en Higgs abeliano, limpieza al cambiar escenario
    let mut u_h = QuantumSpacetimeUniverse::new(12, 12, 1, 0.5, 0.1, 1.0);
    u_h.set_higgs(1, 1000.0, 1000.0);
    assert_eq!(u_h.higgs_mode(), 1);
    u_h.set_em(0, 0.1, 0.25);
    assert_eq!(u_h.em_mode(), 2, "set_em(0) debe rechazarse con Higgs abeliano activo");
    assert!(!u_h.take_message().is_empty());
    u_h.step_n(5);
    assert!(u_h.higgs_energy().is_finite(), "Higgs con parámetros extremos acotados debe permanecer finito");
    u_h.set_scenario(0);
    assert_eq!(u_h.higgs_mode(), 0);
    assert_eq!(u_h.em_mode(), 0, "salir de Higgs abeliano mediante set_scenario(0) debe reiniciar em.mode");
    assert!(u_h.take_message().is_empty(), "set_scenario tras Higgs no debe dejar aviso falso");

    // 14. walls.rs: set_yukawa con v mínimo y m_h grande permanece finito
    let mut u_w = QuantumSpacetimeUniverse::new(16, 16, 1, 0.1, 0.0, 1.0);
    u_w.set_scenario(2);
    u_w.inject_dirac_packet(8.0, 8.0, 2.0, 0.2, 0.0, 1);
    u_w.set_yukawa(2, 10.0, 1e-3, 2.0);
    u_w.step_n(20);
    assert!(u_w.total_norm().is_finite());

    // 15. walk.rs: capacity_pass con e_cap diminuto y bolsillo imposible (sin DoS 200k)
    let mut u_c = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_c.set_capacity(1e-32);
    u_c.inject_wavepacket(4, 4, 0, 1.5, 1e-30, 0.0, 0.0, 0.0, 0.0);
    let norm_before = u_c.total_norm();
    u_c.step();
    assert!((u_c.total_norm() - norm_before).abs() <= 1e-35 * norm_before.max(1e-40) + 1e-34);
    let mut u_dos = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_dos.set_capacity(1.0);
    u_dos.seed_uniform_background(1.02, 0.0, 1);
    u_dos.step();
    assert!(u_dos.cap_last_iters <= 2001, "capacity_pass imposible debe cortar en <=2001 iters: {}", u_dos.cap_last_iters);

    // 16. research_io.rs: rechazo de nombre > 200 bytes
    let long_name = format!("{}.csv", "a".repeat(205));
    assert!(crate::research_io::read_research_file_result(&long_name).is_err());

    // 17. plasma.rs: analyze_growing_mode_x con frames nulos devuelve NaN
    let mut u_p = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_p.modes.frames = vec![vec![0.0; 2 * u_p.n]; 10].into();
    let pg = u_p.analyze_growing_mode_x(0);
    assert!(pg.iter().all(|v| v.is_nan()), "campo nulo debe devolver NaN en analyze_growing_mode_x: {:?}", pg);

    // 18. weyl.rs: weyl_pump_run sincroniza flujo z con kz en t = 0
    let mut u_wy = QuantumSpacetimeUniverse::new(4, 4, 1, 0.0, 0.0, 1.0);
    u_wy.set_scenario(3);
    u_wy.set_em(1, 1.0, 0.25);
    u_wy.set_uniform_magnetic_field(1);
    let pump = u_wy.weyl_pump_run(0.2, 0.02, 4, 2);
    assert!(pump.len() >= 6 && pump.iter().all(|v| v.is_finite()));
    assert!(pump[2].abs() > 0.1, "weyl_pump_run t=0 debe reportar flujo sincronizado no nulo: {:?}", &pump[..3]);
}

#[test]
fn t274_p2_audit_fixes() {
    use rustfft::num_complex::Complex;

    let cx = |re: f64, im: f64| Complex::new(re, im);

    // 1. util::par_map_indexed sin Mutex preserva orden exacto
    let items: Vec<usize> = (0..64).collect();
    let mapped = crate::util::par_map_indexed(&items, |idx, &v| idx * 100 + v * 3);
    assert_eq!(mapped.len(), 64);
    for (i, &val) in mapped.iter().enumerate() {
        assert_eq!(val, i * 103);
    }

    // 2. walls::clear_dirac_mass libera búferes de masa variable y Yukawa
    let mut uw = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    uw.set_scenario(2);
    uw.set_yukawa(2, 0.3, 1.0, 0.3);
    assert!(!uw.dmass.m.is_empty() && !uw.dmass.phi.is_empty());
    uw.clear_dirac_mass();
    assert!(!uw.dmass.active);
    assert!(uw.dmass.m.is_empty() && uw.dmass.m.capacity() == 0);
    assert!(uw.dmass.phi.is_empty() && uw.dmass.phi.capacity() == 0);
    assert!(uw.dmass.pi.is_empty() && uw.dmass.pi.capacity() == 0);
    assert!(uw.dmass.src_buf.is_empty() && uw.dmass.src_buf.capacity() == 0);

    // 3. gravity::set_gravity_sine con mode == 0 solo asigna phi_ext (no phi/phi_prev/gbuf/poisson_kernel)
    let mut ug = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    ug.set_gravity_sine(0.05);
    assert!(ug.grav.has_ext && ug.grav.phi_ext.len() == 256);
    assert!(ug.grav.phi.is_empty() && ug.grav.phi_prev.is_empty());
    assert!(ug.grav.gbuf.is_empty() && ug.grav.poisson_kernel.is_empty());
    ug.set_gravity_sine(0.0);
    assert!(!ug.grav.has_ext && ug.grav.phi_ext.is_empty() && ug.grav.phi_ext.capacity() == 0);

    // 4. linalg: diag_sym_tridiag (QL O(m^2)), expm_c64(NaN), cholesky truncado, lanczos_restart_vec dim > 32
    let m_tri = 12usize;
    let alphas: Vec<f64> = (0..m_tri).map(|i| 2.0 + 0.1 * i as f64).collect();
    let betas = vec![-0.5; m_tri - 1];
    let (vals, vecs) = crate::linalg::diag_sym_tridiag(&alphas, &betas);
    assert_eq!(vals.len(), m_tri);
    assert!(vals.windows(2).all(|w| w[0] <= w[1] + 1e-12));
    for (k, &lam) in vals.iter().enumerate() {
        let v = &vecs[k];
        let mut res2 = 0.0;
        for i in 0..m_tri {
            let mut tv = alphas[i] * v[i];
            if i > 0 {
                tv += betas[i - 1] * v[i - 1];
            }
            if i + 1 < m_tri {
                tv += betas[i] * v[i + 1];
            }
            res2 += (tv - lam * v[i]).powi(2);
        }
        assert!(res2.sqrt() < 1e-12, "residuo propio QL excesivo en modo {k}: {}", res2.sqrt());
    }
    let exp_nan = crate::linalg::expm_c64(&[cx(f64::NAN, 0.0), cx(0.0, 0.0), cx(0.0, 0.0), cx(1.0, 0.0)], 2);
    assert!(exp_nan.iter().all(|z| z.re.is_nan() && z.im.is_nan()), "expm_c64(NaN) debe devolver NaN, no I");
    let mut trunc = vec![1.0, 0.0, 0.0];
    assert!(crate::linalg::cholesky_half_log_det_lower(&mut trunc, 2).is_nan());
    let mut basis40 = Vec::new();
    for i in 0..36 {
        let mut e = vec![0.0; 40];
        e[i] = 1.0;
        basis40.push(e);
    }
    let restart = crate::linalg::lanczos_restart_vec(40, 0, &basis40);
    assert!(restart.is_some(), "lanczos_restart_vec debe encontrar vector ortogonal para dim=40 con 36 ejes ocupados");

    // 5. util: mm_dim_2d(NaN), fit_linear subnormal, dispersión sin cancelación cerca de k = 0
    assert!(crate::util::mm_dim_2d(f64::NAN).is_nan());
    let xs_tiny = [1e-180, 2e-180, 3e-180, 4e-180];
    let ys_tiny = [2e-180, 4e-180, 6e-180, 8e-180];
    let (a_tiny, b_tiny) = crate::util::fit_linear(&xs_tiny, &ys_tiny);
    assert!((b_tiny - 2.0).abs() < 1e-12 && a_tiny.abs() < 1e-185, "fit_linear subnormal falló: a={a_tiny}, b={b_tiny}");
    let k_small = [1e-8, 2e-8, 2e-8];
    let kmag = (1e-16_f64 + 4e-16 + 4e-16).sqrt();
    let om_mb = crate::util::acos_mlodinow_brun(k_small);
    let om_sc = crate::util::acos_sc_fixed(k_small[0], k_small[1], k_small[2]);
    let om_prod = crate::util::acos_cos_prod(1e-8, 2e-8);
    assert!(((om_mb - kmag) / kmag).abs() < 1e-6, "acos_mlodinow_brun en k=1e-8 perdió precisión: {om_mb} vs {kmag}");
    assert!(((om_sc - kmag) / kmag).abs() < 1e-6, "acos_sc_fixed en k=1e-8 perdió precisión: {om_sc} vs {kmag}");
    assert!(((om_prod - (1e-16_f64 + 4e-16).sqrt()) / (1e-16_f64 + 4e-16).sqrt()).abs() < 1e-12);

    // 6. research_io: Welford O(1) bootstrap + umbrales relativos en señal de amplitud diminuta + roundtrip atómico
    let small_sig: Vec<f64> = (0..64).map(|i| 1e-18 * (1.0 + (0.2 * i as f64).sin())).collect();
    let tau_small = crate::research_io::integrated_autocorr_time(&small_sig);
    assert!(tau_small.is_finite() && tau_small > 0.5, "tau_int en señal 1e-18 debe detectar autocorrelación: {tau_small}");
    let xs_s: Vec<f64> = (0..10).map(|i| 1e-18 * i as f64).collect();
    let ys_s: Vec<f64> = xs_s.iter().map(|&x| 3.0 * x + 1e-18).collect();
    let (_, b_s, r2_s) = crate::research_io::lin_fit_r2(&xs_s, &ys_s);
    assert!((b_s - 3.0).abs() < 1e-12 && (r2_s - 1.0).abs() < 1e-12, "lin_fit_r2 en 1e-18 falló: b={b_s}, r2={r2_s}");
    let (mu_b, err_b) = crate::research_io::block_bootstrap_mean_err(&small_sig, 4, 64, 42);
    assert!(mu_b.is_finite() && err_b.is_finite() && err_b > 0.0);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let base_tmp = std::env::temp_dir().join(format!("qca_p2_atomic_roundtrip_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_tmp);
        let _guard = crate::tests::common::TempPathGuard(base_tmp.clone());
        let fname = "roundtrip.tmp";
        let payload = "alpha,beta\n1,2\n";
        crate::research_io::write_research_file_in_dir(&base_tmp, fname, payload).expect("roundtrip write");
        let got = crate::research_io::read_research_file_in_dir(&base_tmp, fname).expect("roundtrip read");
        assert_eq!(got, payload);
    }

    // 7. via_b_causal_pt: parse_pt_checkpoint_json estricto (concatenación, duplicados, basura tras ']', betas fuera de rango)
    #[cfg(not(target_arch = "wasm32"))]
    {
        let valid = r#"{"n_elem":2,"matter_mode":0,"betas":[0.0,0.5],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(valid, 2, 0, 2).is_some());
        let concat = format!("{valid}{valid}");
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(&concat, 2, 0, 2).is_none());
        let dup_key = r#"{"n_elem":2,"n_elem":2,"matter_mode":0,"betas":[0.0,0.5],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(dup_key, 2, 0, 2).is_none());
        let junk_after = r#"{"n_elem":2,"matter_mode":0,"betas":[0.0,0.5]JUNK,"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(junk_after, 2, 0, 2).is_none());
        let beta_oob = r#"{"n_elem":2,"matter_mode":0,"betas":[0.0,99.0],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(beta_oob, 2, 0, 2).is_none());
    }

    // 8. spacetime: muestreo uniforme a lo largo de todo el diamante causal (no solo el tercio inferior)
    let cs = crate::spacetime::run_causal_set_analysis(360, 0.5, 2, 123);
    let keep = cs[6] as usize;
    assert_eq!(keep, 120);
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for i in 0..keep {
        let tv = cs[7 + 2 * i + 1];
        t_min = t_min.min(tv);
        t_max = t_max.max(tv);
    }
    assert!(t_max > 0.35 && t_min < -0.35, "muestreo del diamante debe cubrir todo el rango temporal: [{t_min}, {t_max}]");

    // 9. em.rs: set_absorbing_layer en tira 1D (h == 1) no amortigua el interior
    let mut u_strip = QuantumSpacetimeUniverse::new(32, 1, 1, 0.5, 0.0, 1.0);
    u_strip.set_em(2, 0.1, 0.25);
    u_strip.set_absorbing_layer(3, 0.5);
    assert!(u_strip.em.absorb[0] > 0.0 && u_strip.em.absorb[31] > 0.0);
    assert_eq!(u_strip.em.absorb[16], 0.0, "el interior de una tira 32x1 no debe amortiguarse por el eje degenerado h=1");

    // 10. higgs.rs: pin_higgs_phase omite celdas nulas; monopole_flux acota half en el toro; seed_vacuum_bubble rechaza sesgo espinodal
    let mut u_h = QuantumSpacetimeUniverse::new(12, 12, 1, 0.5, 0.0, 1.0);
    u_h.set_higgs(1, 1.0, 0.04);
    u_h.higgs.phi[0] = 0.0;
    u_h.higgs.phi[1] = 0.0;
    u_h.pin_higgs_phase(0.0, 0.0, 0.5);
    assert_eq!(u_h.higgs.pinned[0], 0, "pin_higgs_phase debe omitir celdas con |φ| ≈ 0");
    u_h.set_higgs_bias(5.0);
    u_h.seed_vacuum_bubble(6.0, 6.0, 0.0, 3.0, 1.0);
    assert!(!u_h.take_message().is_empty(), "seed_vacuum_bubble sobre el espinodal debe avisar");
    let mut u_h3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u_h3.set_adjoint_higgs(1.0, 0.04, 0.5);
    u_h3.seed_thooft_polyakov(4.0, 4.0, 4.0);
    assert_eq!(u_h3.monopole_flux(4.0, 4.0, 4.0, 0), 0.0);
    let fl_clamped = u_h3.monopole_flux(4.0, 4.0, 4.0, 4);
    let fl_safe = u_h3.monopole_flux(4.0, 4.0, 4.0, 3);
    assert!((fl_clamped - fl_safe).abs() < 1e-12, "monopole_flux(half=L/2) debe acotarse para no envolver y cancelarse: {fl_clamped} vs {fl_safe}");

    // 11. dirac2d_berry sin subdesbordamiento en points grandes + guard points==0
    assert!(crate::dirac2d::dirac2d_berry(0.2, 0.5, 0).is_nan());
    let b5000 = crate::dirac2d::dirac2d_berry(0.2, 0.5, 5000);
    assert!(b5000.is_finite() && b5000 >= 0.0);

    // 12. mps/dmrg entanglement_entropy propaga NaN y no devuelve negativos
    let mut mps_nan = crate::mps::Mps::neel_vacuum(4);
    mps_nan.bond_s[0] = vec![f64::NAN];
    assert!(mps_nan.entanglement_entropy(0).is_nan());
    let (_, mut dmrg_nan) = crate::dmrg::run_dmrg(&crate::dmrg::SparseMpo::xxz(4, 1.0, 1.0), 4, 1, 7);
    dmrg_nan.bond_s[0] = vec![f64::NAN];
    assert!(dmrg_nan.entanglement_entropy(0).is_nan());

    // 13. lib.rs: clear() limpia autocorr/modes y restaura vacío de Higgs; reset_lab_buffers preserva escenario 10
    let mut u_cl = QuantumSpacetimeUniverse::new(12, 12, 1, 0.5, 0.0, 1.0);
    u_cl.inject_energy_blob(6, 6, 0, 2.0, 10.0);
    u_cl.start_autocorrelation(7);
    u_cl.modes.frames.push_back(vec![1.0; 4]);
    u_cl.clear();
    assert!(!u_cl.autocorr.active && u_cl.autocorr.count == 0 && u_cl.modes.frames.is_empty());
    u_cl.set_higgs(1, 1.0, 0.04);
    u_cl.higgs.phi[0] = -0.5;
    u_cl.higgs.pi[0] = 0.25;
    u_cl.clear();
    assert!((u_cl.higgs.phi[0] - 1.0).abs() < 1e-12 && u_cl.higgs.pi[0] == 0.0);

    let mut u_an = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_an.set_scenario(10);
    u_an.set_analog_setup(2);
    u_an.reset_lab_buffers();
    assert_eq!(u_an.an.setup, 2, "reset_lab_buffers no debe borrar an.setup en escenario 10");

    // 14. seed.rs: seed_random_soup en SU(3) produce campo finito sin pico extra
    let mut u_su3 = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    u_su3.set_gauge_group(3);
    u_su3.seed_random_soup(0.25, 99);
    assert!(u_su3.total_norm().is_finite() && u_su3.total_norm() > 0.0);
}

#[test]
fn t243_p3_arch_refactor() {
    // 1. SplitMix64::next_usize_bounded sin sesgo + snapshot/from_snapshot con spare de Box-Muller
    let mut rng = crate::rng::SplitMix64::new(0x5EED_C0DE);
    assert_eq!(rng.next_usize_bounded(0), 0);
    assert_eq!(rng.next_usize_bounded(1), 0);
    let mut buckets = [0usize; 7];
    for _ in 0..7000 {
        let v = rng.next_usize_bounded(7);
        assert!(v < 7);
        buckets[v] += 1;
    }
    for &c in &buckets {
        assert!(c > 750 && c < 1250, "distribución next_usize_bounded(7) sesgada: {buckets:?}");
    }
    // Generar una gaussiana deja un spare en el RNG; snapshot + from_snapshot debe replicar la siguiente secuencia
    let _first = rng.gauss();
    let (st, sp) = rng.snapshot();
    assert!(sp.is_some());
    let expected = [rng.gauss(), rng.gauss(), rng.next_f64()];
    let mut restored = crate::rng::SplitMix64::from_snapshot(st, sp);
    let actual = [restored.gauss(), restored.gauss(), restored.next_f64()];
    assert_eq!(actual, expected, "from_snapshot debe preservar exactamente el spare gaussiano");

    // 2. theta_ref en f64: precisión tras 100 000 pasos sin deriva de f32
    let mut u_phase = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    let mass = u_phase.mass() as f64;
    let mut manual_theta = 0.0f64;
    for _ in 0..100_000 {
        manual_theta = crate::util::wrap_angle(manual_theta + mass);
    }
    u_phase.theta_ref = manual_theta;
    let exact = crate::util::wrap_angle(100_000.0 * mass);
    let diff = crate::util::wrap_angle(u_phase.theta_ref - exact).abs();
    assert!(diff < 1e-8, "theta_ref f64 derivó tras 100k pasos: diff={diff:.3e}");

    // 3. crate::linalg::expm8 consolidado: unitariedad para generador antihermítico + propagación de NaN
    use crate::linalg::C as Lc;
    let mut gen: crate::linalg::G8 = [[Lc::ZERO; 8]; 8];
    for i in 0..8 {
        gen[i][i] = Lc::new(0.0, 0.1 * (i as f64 + 1.0));
        if i + 1 < 8 {
            gen[i][i + 1] = Lc::new(0.15, -0.05);
            gen[i + 1][i] = Lc::new(-0.15, -0.05);
        }
    }
    let u8 = crate::linalg::expm8(&gen);
    let mut max_unit_err = 0.0f64;
    for i in 0..8 {
        for j in 0..8 {
            let mut sum = Lc::ZERO;
            for row in &u8 {
                sum += row[i].conj() * row[j];
            }
            let target = if i == j { Lc::ONE } else { Lc::ZERO };
            let err = ((sum.re - target.re).powi(2) + (sum.im - target.im).powi(2)).sqrt();
            max_unit_err = max_unit_err.max(err);
        }
    }
    assert!(max_unit_err < 1e-12, "expm8 perdió unitariedad: err={max_unit_err:.3e}");
    let mut bad_gen = gen;
    bad_gen[0][0] = Lc::new(f64::NAN, 0.0);
    let u8_nan = crate::linalg::expm8(&bad_gen);
    assert!(u8_nan[0][0].re.is_nan(), "expm8 debe propagar NaN");

    // 4. CausalBitMask unificado (u64 <= 64 y u128 > 64): cadenas y anticadenas exactas
    for &n in &[16usize, 72usize] {
        let chain: Vec<usize> = (0..n).collect();
        let (s_ch, rel_ch, n1_ch) = crate::via_b_causal_pt::eval_2order_bd_only(&chain);
        assert_eq!(rel_ch, n * (n - 1) / 2);
        assert_eq!(n1_ch, n - 1);
        assert!((s_ch - n as f64).abs() < 1e-12, "cadena N={n}: S_BD={s_ch}");

        let anti: Vec<usize> = (0..n).rev().collect();
        let (s_an, rel_an, n1_an) = crate::via_b_causal_pt::eval_2order_bd_only(&anti);
        assert_eq!(rel_an, 0);
        assert_eq!(n1_an, 0);
        assert!((s_an - n as f64).abs() < 1e-12, "anticadena N={n}: S_BD={s_an}");

        let mut sc = crate::via_b_causal_pt::OrderEvalScratch::new(n, true);
        let res = crate::via_b_causal_pt::eval_2order_bd_and_sj(&chain, 0.8, true, &mut sc);
        assert!((res.s_bd - n as f64).abs() < 1e-12 && res.s_mat.is_finite() && res.s_mat >= 0.0);
    }

    // 5. YmField::reunitarize_periodic restaura norma unitaria de enlaces SU(2) cada 100 pasos
    let mut uy = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    uy.set_gauge_group(2);
    uy.set_em(2, 0.3, 0.25);
    // Perturbar el primer enlace SU(2) (matriz 2×2: [[1.05, 0], [0, 1.05]])
    uy.ym.u[0] = 1.05;
    uy.ym.u[6] = 1.05;
    uy.ym.reunit_counter = 99;
    let n_links = uy.ym.u.len() / 8;
    uy.ym.reunitarize_periodic(n_links);
    let m0 = &uy.ym.u[0..8];
    let det_re = m0[0] * m0[6] - m0[1] * m0[7] - (m0[2] * m0[4] - m0[3] * m0[5]);
    assert!((det_re - 1.0).abs() < 1e-6, "reunitarize_periodic no renormalizó SU(2): det={det_re}");

    // 6. research_io::mean_and_sem + constante canónica E_PLANCK_GEV
    assert_eq!(crate::research_io::mean_and_sem(&[]), (0.0, 0.0));
    assert_eq!(crate::research_io::mean_and_sem(&[3.5]), (3.5, 0.0));
    let (mu, sem) = crate::research_io::mean_and_sem(&[2.0, 4.0, 6.0, 8.0]);
    assert!((mu - 5.0).abs() < 1e-12);
    // std = sqrt(20/3), sem = sqrt(20/3)/2 = sqrt(5/3)
    assert!((sem - (5.0f64 / 3.0).sqrt()).abs() < 1e-12);
    assert!((crate::util::E_PLANCK_GEV - 1.22089e19).abs() < 1.0);
}

#[test]
fn t244_p3_consolidation_ffi_clean_code() {
    use crate::linalg::{
        complete_complex_isometry, complete_real_isometry, diag_sym_tridiag, eig, expm_c64,
        hermitian_eigvals, jacobi_symmetric, orthonormalize_columns, reorth_complex_dgks,
        reorth_real_dgks, C,
    };
    use crate::sun::{quat_exp_minus_i, Algebra};

    // 1. linalg: QL unificado y Jacobi a escala extrema 1e-200 + propagación de NaN + expm_c64 overflow -> NaN
    let sc = 1e-200_f64;
    let d_tiny = [2.0 * sc, 5.0 * sc, 3.0 * sc];
    let e_tiny = [sc, -0.5 * sc];
    let (v_tri, vecs_tri) = diag_sym_tridiag(&d_tiny, &e_tiny);
    assert_eq!(v_tri.len(), 3);
    assert!(v_tri.iter().all(|v| v.is_finite() && *v > 0.0), "diag_sym_tridiag falló en escala 1e-200: {v_tri:?}");
    let tr_sum: f64 = v_tri.iter().sum();
    assert!((tr_sum / (10.0 * sc) - 1.0).abs() < 1e-12, "traza QL 1e-200 incorrecta: {tr_sum:e}");
    assert_eq!(vecs_tri.len(), 3);

    let h_tiny = vec![
        C::new(2.0 * sc, 0.0),
        C::new(sc, 0.0),
        C::new(0.0, 0.0),
        C::new(sc, 0.0),
        C::new(5.0 * sc, 0.0),
        C::new(-0.5 * sc, 0.0),
        C::new(0.0, 0.0),
        C::new(-0.5 * sc, 0.0),
        C::new(3.0 * sc, 0.0),
    ];
    let h_vals = hermitian_eigvals(h_tiny.clone(), 3);
    for (a, b) in v_tri.iter().zip(&h_vals) {
        assert!(((a - b) / sc).abs() < 1e-11, "hermitian_eigvals y diag_sym_tridiag divergieron en 1e-200: {a:e} vs {b:e}");
    }
    let eig_tiny = eig(h_tiny, 3);
    assert!(eig_tiny.values.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    let mut eig_re: Vec<f64> = eig_tiny.values.iter().map(|z| z.re).collect();
    eig_re.sort_by(f64::total_cmp);
    for (a, b) in v_tri.iter().zip(&eig_re) {
        assert!(((a - b) / sc).abs() < 1e-10, "schur_eig falló en escala 1e-200: {a:e} vs {b:e}");
    }

    let j_mat = [
        2.0 * sc, sc, 0.0,
        sc, 5.0 * sc, -0.5 * sc,
        0.0, -0.5 * sc, 3.0 * sc,
    ];
    let (jv, _) = jacobi_symmetric(&j_mat, 3);
    for (a, b) in v_tri.iter().zip(&jv) {
        assert!(((a - b) / sc).abs() < 1e-11, "jacobi_symmetric falló en 1e-200: {a:e} vs {b:e}");
    }
    let (jv_nan, _) = jacobi_symmetric(&[1.0, f64::NAN, f64::NAN, 2.0], 2);
    assert!(jv_nan.iter().all(|v| v.is_nan()), "jacobi_symmetric debe propagar NaN");
    let (tri_nan, _) = diag_sym_tridiag(&[1.0, f64::NAN], &[0.5]);
    assert!(tri_nan.iter().all(|v| v.is_nan()), "diag_sym_tridiag debe propagar NaN");

    let exp_ovf = expm_c64(&[C::new(1e308, 0.0), C::new(1e308, 0.0), C::new(0.0, 0.0), C::new(0.0, 0.0)], 2);
    assert!(exp_ovf.iter().all(|z| z.re.is_nan() && z.im.is_nan()), "expm_c64 con overflow debe devolver NaN, no I");

    // 2. DGKS unificado (real y complejo: reortogonalización + completado de isometrías + orthonormalize_columns)
    let mut wr = vec![1.0, 1.0, 1.0];
    let n_r = reorth_real_dgks(&mut wr, &[vec![1.0, 0.0, 0.0]]);
    assert!((n_r - 2.0f64.sqrt()).abs() < 1e-12 && wr[0].abs() < 1e-12);
    let mut wc = vec![C::new(1.0, 1.0), C::new(0.0, 1.0)];
    let n_c = reorth_complex_dgks(&mut wc, &[vec![C::new(1.0, 0.0), C::new(0.0, 0.0)]]);
    assert!((n_c - 1.0).abs() < 1e-12 && wc[0].norm() < 1e-12);
    let mut ur = vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    complete_real_isometry(&mut ur, 3, 2, 1);
    let dot_r: f64 = (0..3).map(|r| ur[r * 2] * ur[r * 2 + 1]).sum();
    let n1_r: f64 = (0..3).map(|r| ur[r * 2 + 1].powi(2)).sum::<f64>().sqrt();
    assert!(dot_r.abs() < 1e-12 && (n1_r - 1.0).abs() < 1e-12);
    let mut uc = vec![C::new(0.0, 1.0), C::new(0.0, 0.0), C::new(0.0, 0.0), C::new(0.0, 0.0)];
    complete_complex_isometry(&mut uc, 2, 2, 1);
    let dot_c: C = (0..2).map(|r| uc[r * 2].conj() * uc[r * 2 + 1]).sum();
    assert!(dot_c.norm() < 1e-12);
    let orth = orthonormalize_columns(&[vec![C::new(2.0, 0.0), C::new(0.0, 0.0)], vec![C::new(1.0, 0.0), C::new(1.0, 0.0)]], 1e-12);
    assert_eq!(orth.len(), 2);

    // 3. sun.rs M-11: quat_exp_minus_i y SU(2) exp_minus_i sin overflow para |θ| = 1e160
    let big_th = [1e160_f64, 0.0, 0.0];
    let q_big = quat_exp_minus_i(&big_th);
    let q_nrm = (q_big[0] * q_big[0] + q_big[1] * q_big[1] + q_big[2] * q_big[2] + q_big[3] * q_big[3]).sqrt();
    assert!(q_big.iter().all(|v| v.is_finite()) && (q_nrm - 1.0).abs() < 1e-12, "quat_exp_minus_i(1e160) perdió unitariedad: {q_big:?}");
    let alg2 = Algebra::new(2);
    let u2_big = alg2.exp_minus_i(&big_th);
    assert!(u2_big.a.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!((u2_big.det() - C::new(1.0, 0.0)).norm() < 1e-12, "SU(2) exp_minus_i(1e160) no es unitaria");

    // 4. M-14 FFI & resets: set_view(2, 0) acotado en 2D, get_image_len(), render_higgs view==2 en 3D,
    //    reset_after_field_replace() en seeders y &self en analyze_soup_complexity / study2
    let mut u2d = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    assert_eq!(u2d.get_image_len(), 16 * 16 * 4);
    u2d.set_view(2, 0);
    assert_eq!(u2d.view, 0, "set_view(2, 0) en 2D debe fijarse a 0 para no congelar render_rgba()");
    u2d.inject_energy_blob(8, 8, 0, 2.0, 20.0);
    u2d.render_rgba();
    assert!(u2d.image.as_chunks::<4>().0.iter().any(|px| px[0] > 0 || px[1] > 0 || px[2] > 0), "render_rgba en 2D tras set_view(2,0) no debe quedar en negro");

    // reset_after_field_replace limpia autocorr/modes y resincroniza Gauss en em.mode == 2
    u2d.set_em(2, 0.05, 0.25);
    u2d.start_autocorrelation(17);
    u2d.modes.frames.push_back(vec![1.0; 4]);
    u2d.seed_gaussian_gas(0.4, 0.5, 91);
    assert!(!u2d.autocorr.active && u2d.modes.frames.is_empty(), "seed_gaussian_gas debe limpiar autocorr/modes");
    assert!(u2d.gauss_residual() < 1e-6, "seed_gaussian_gas debe resincronizar Gauss: {}", u2d.gauss_residual());
    u2d.start_autocorrelation(19);
    u2d.seed_density_mode(0.5, 0.1, 1, 0.0);
    assert!(!u2d.autocorr.active && u2d.gauss_residual() < 1e-6, "seed_density_mode debe limpiar autocorr y resincronizar Gauss");
    let u2d_ref: &QuantumSpacetimeUniverse = &u2d;
    let soup_c = u2d_ref.analyze_soup_complexity();
    assert_eq!(soup_c.len(), 7);
    assert!(soup_c.iter().all(|v| v.is_finite()));

    // render_higgs en 3D con view == 2 rellena e_eff para el render volumétrico
    let mut u3h = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u3h.set_em(2, 0.2, 0.25);
    u3h.set_higgs(1, 1.0, 0.04);
    u3h.higgs.phi[0] = 0.0;
    u3h.higgs.phi[1] = 0.0;
    u3h.set_view(2, 0);
    u3h.render_rgba();
    assert_eq!(u3h.e_eff_len(), 8 * 8 * 8);
    assert!(u3h.e_eff[0] > 0.5, "render_higgs 3D view==2 debe poblar e_eff en el núcleo del vórtice: {}", u3h.e_eff[0]);

    // 5. dmrg/mps pub fn core clamp_finite resiste entradas NaN
    let (e_gs, ef_gs, s_gs) = crate::mps::schwinger_ground_state(4, f64::NAN, f64::NAN, f64::NAN, 2, 4, 2);
    assert!(e_gs.is_finite() && ef_gs.is_finite() && s_gs.is_finite());
    let lc_nan = crate::mps::mps_interacting_lightcone(6, f64::NAN, f64::NAN, 4, f64::NAN, 2);
    assert_eq!(lc_nan.len(), 5);
    assert!(lc_nan.iter().all(|v| v.is_finite()));
}

#[test]
fn t245_p3_audit_round2_modularity_guards_and_microperf() {
    use crate::linalg::{hermitian_eig, random_rotation_so3};
    use crate::rng::SplitMix64;
    use crate::util::{clamp_finite, clamp_finite32};
    use rustfft::num_complex::Complex;

    // 1. clamp_finite / clamp_finite32 ante cotas invertidas y NaN (sin panic)
    assert_eq!(clamp_finite(5.0, 10.0, 2.0, 3.0), 5.0);
    assert_eq!(clamp_finite(0.0, 10.0, 2.0, 3.0), 2.0);
    assert_eq!(clamp_finite(f64::NAN, 10.0, 2.0, f64::NAN), 2.0);
    assert_eq!(clamp_finite(1.0, f64::NAN, 2.0, 4.5), 4.5);
    assert_eq!(clamp_finite(1.0, f64::NAN, 2.0, f64::NAN), 0.0);
    assert_eq!(clamp_finite32(5.0, 10.0, 2.0, 3.0), 5.0);
    assert_eq!(clamp_finite32(f32::NAN, 10.0, 2.0, f32::NAN), 2.0);

    // 2. SplitMix64::snapshot / from_snapshot preserva reserva Box-Muller bit a bit
    let mut r1 = SplitMix64::new(0x93_2026);
    let _g0 = r1.gauss();
    let (st, sp) = r1.snapshot();
    assert!(sp.is_some(), "primer gauss() debe poblar reserva Box-Muller");
    let mut r2 = SplitMix64::from_snapshot(st, sp);
    for _ in 0..8 {
        assert_eq!(r1.gauss().to_bits(), r2.gauss().to_bits());
    }

    // 3. linalg::random_rotation_so3 (ortogonal + det = +1) y linalg::hermitian_eig
    let rot = random_rotation_so3([0.37, 0.81, 0.19]);
    for i in 0..3 {
        for j in 0..3 {
            let dot: f64 = (0..3).map(|k| rot[k][i] * rot[k][j]).sum();
            let tgt = if i == j { 1.0 } else { 0.0 };
            assert!((dot - tgt).abs() < 1e-14, "random_rotation_so3 no ortogonal");
        }
    }
    let det = rot[0][0] * (rot[1][1] * rot[2][2] - rot[1][2] * rot[2][1])
        - rot[0][1] * (rot[1][0] * rot[2][2] - rot[1][2] * rot[2][0])
        + rot[0][2] * (rot[1][0] * rot[2][1] - rot[1][1] * rot[2][0]);
    assert!((det - 1.0).abs() < 1e-14, "det(R) != +1: {det}");
    let h2 = vec![
        Complex::new(1.0, 0.0), Complex::new(0.0, -2.0),
        Complex::new(0.0, 2.0), Complex::new(1.0, 0.0),
    ];
    let (ev_h, _) = hermitian_eig(h2, 2);
    assert!((ev_h[0] + 1.0).abs() < 1e-12 && (ev_h[1] - 3.0).abs() < 1e-12);

    // 4. sw_projector en nodo degenerado (m = 0, k = 0) satisface P_+ + P_- = I
    let mut usw = QuantumSpacetimeUniverse::new(4, 4, 4, 0.0, 0.0, 1.0);
    usw.set_scenario(3); // Weyl 3D sin masa
    let pp = usw.sw_projector(0, [0.0, 0.0, 0.0], 1);
    let pm = usw.sw_projector(0, [0.0, 0.0, 0.0], -1);
    let ns = usw.sw.ns;
    for i in 0..ns {
        for j in 0..ns {
            let sum = pp[i][j] + pm[i][j];
            let tgt = if i == j { Complex::new(1.0, 0.0) } else { Complex::new(0.0, 0.0) };
            assert!((sum - tgt).norm() < 1e-12, "P_+ + P_- != I en nodo ({i},{j}): {sum:?}");
        }
    }

    // 5. metric.rs bloquea set_conformal_potential / inject_dirac_plane_wave_y si fl.active
    let mut ufl = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    ufl.set_scenario(2);
    ufl.set_flavour_mixing(&[0.1, 0.3], &[0.4], 0.0);
    assert!(ufl.fl.active);
    ufl.set_conformal_potential(1, 0.2, 8.0, 8.0, 3.0);
    assert_eq!(ufl.conf.kind, 0, "set_conformal_potential debe bloquearse con mezcla de sabores activa");
    let before = ufl.buffer_read.clone();
    ufl.inject_dirac_plane_wave_y(8.0, 2.0, 0.2, 1);
    assert_eq!(ufl.buffer_read, before, "inject_dirac_plane_wave_y debe bloquearse si fl.active");

    // 6. light_step con métrica uniforme (metric_kind = 1) conserva norma y expone light_index_at + render_rgba
    let mut ul = QuantumSpacetimeUniverse::new(16, 16, 1, 0.0, 0.0, 1.0);
    ul.set_scenario(4);
    ul.set_light_metric_t(1, 2.0, 10.0);
    ul.inject_light_packet(8.0, 8.0, 2.0, 2.0, 0.3);
    let n0 = ul.total_norm();
    ul.step_n(4);
    let n1 = ul.total_norm();
    assert!((n1 - n0).abs() < 1e-10, "light_step métrica uniforme perdió norma: {n0} -> {n1}");
    let idx_val = ul.light_index_at(0, 0);
    assert!(idx_val.is_finite() && idx_val > 1.05, "light_index_at en expansión debe crecer: {idx_val}");
    ul.render_rgba();
    assert!(ul.image.iter().step_by(4).any(|&r| r > 0));

    // 7. Módulos separados (gaussian_open + dark_matter_tf) y reset_lab_buffers limpia caché PLANNER_F64
    let mut ug = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    let _ = ug.gaussian_desqueezing_run(0.0, 0.5, 0.2, 0.1, 0.0, 1.0, 40);
    let _ = ug.thomas_fermi_radial(0.1, 0.02, 0.5, 0.5);
    ug.reset_lab_buffers();
    let p_after = crate::fftn::plan_fft_forward_f64(16);
    assert_eq!(p_after.len(), 16);

    // 8. research_io rechaza CONIN$ y CONOUT$, y parser modularizado via_b_checkpoint_json funciona
    #[cfg(not(target_arch = "wasm32"))]
    {
        assert!(crate::research_io::write_research_file("CONIN$", "x").is_err());
        assert!(crate::research_io::write_research_file("CONOUT$.txt", "x").is_err());
        let ck_json = r#"{"n_elem":4,"matter_mode":0,"rng_seed":42,"betas":[0.0,0.5],"perms":[[0,1,2,3],[3,2,1,0]],"spins":[[1,-1,1,-1],[-1,1,-1,1]]}"#;
        let parsed = crate::via_b_causal_pt::parse_pt_checkpoint_json(ck_json, 4, 0, 2);
        assert!(parsed.is_some(), "parse_pt_checkpoint_json modularizado debe validar JSON válido");
    }
}

/// Test 249 (P3 ronda 3): verificación arquitectónica de la fachada `batch` sin estado, deduplicación
/// de utilidades (`cx`, `circular_mean_trig`, `fit_linear_r2`), modularización `src/linalg/`, y
/// núcleos unificados en `via_b_causal_pt` y `open_quantum`.
#[test]
fn t276_p3_audit_round3_arch_dedup() {
    use crate::util::{circular_mean_trig, cx, fit_linear, fit_linear_r2};

    // 1. Constructor canónico `cx` y `circular_mean_trig` (casos normales, nulos y NaN)
    let z = cx(3.0, -4.0);
    assert_eq!(z, crate::spinor::cx(3.0, -4.0));
    assert_eq!(z, crate::dirac2d::c(3.0, -4.0));
    assert!((circular_mean_trig(1.0, 0.0, 16.0) - 4.0).abs() < 1e-12);
    assert!(circular_mean_trig(0.0, 0.0, 16.0).is_nan());
    assert!(circular_mean_trig(f64::NAN, 1.0, 16.0).is_nan());
    assert!(circular_mean_trig(1.0, 0.0, 0.0).is_nan());

    // 2. Regresión lineal unificada: `util::fit_linear_r2` == `research_io::lin_fit_r2` y `fit_linear`
    let xs = [1.0, 2.0, 3.0, 4.0, 5.0];
    let ys = [2.5, 4.5, 6.5, 8.5, 10.5];
    let (a1, b1, r2_1) = fit_linear_r2(&xs, &ys);
    let (a2, b2, r2_2) = crate::research_io::lin_fit_r2(&xs, &ys);
    let (a3, b3) = fit_linear(&xs, &ys);
    assert!((a1 - 0.5).abs() < 1e-12 && (b1 - 2.0).abs() < 1e-12 && (r2_1 - 1.0).abs() < 1e-12);
    assert_eq!((a1, b1, r2_1), (a2, b2, r2_2));
    assert_eq!((a1, b1), (a3, b3));
    assert!(fit_linear_r2(&[1.0, f64::NAN], &[1.0, 2.0]).0.is_nan());

    // 3. Fachada sin estado `crate::batch::*` (sin instanciar QuantumSpacetimeUniverse) coincide con wrappers WASM
    let u_dummy = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.1, 1.0);
    let sp_batch = crate::batch::run_spin2_emergent_gravity_check();
    let sp_wasm = u_dummy.spin2_emergent_gravity_check();
    assert_eq!(sp_batch.len(), sp_wasm.len());
    assert!(sp_batch.iter().all(|v| v.is_finite()));
    for (x, y) in sp_batch.iter().zip(&sp_wasm) {
        assert!((x - y).abs() < 1e-12);
    }

    let flv_batch = crate::batch::fermion_cpt_cohen_glashow_bounds();
    let flv_wasm = u_dummy.fermion_cpt_lorentz_bounds();
    assert_eq!(flv_batch, flv_wasm);
    assert!(flv_batch.len() >= 5 && flv_batch.iter().all(|v| v.is_finite()));

    let gp_batch = crate::batch::run_gaussian_same_purity_comparison(0.75, 0.10, 0.35, 0.2, 2.0);
    let gp_wasm = u_dummy.gaussian_same_purity_comparison(0.75, 0.10, 0.35, 0.2, 2.0);
    assert_eq!(gp_batch.len(), 9);
    for (x, y) in gp_batch.iter().zip(&gp_wasm) {
        assert!((x - y).abs() < 1e-6, "gaussian batch vs wasm mismatch: {x} vs {y}");
    }

    let lm_batch = crate::batch::run_reverse_physics_lindblad_measurement(2.5, 6.0);
    assert!(lm_batch.len() >= 9 && lm_batch.iter().all(|v| v.is_finite()));

    // 4. Núcleo PT unificado (`run_parallel_tempering_2d` y `run_parallel_tempering_adaptive_ex`) determinista y finito
    let betas = [-0.2, 0.0, 0.2, 0.5];
    let pt_a = crate::via_b_causal_pt::run_parallel_tempering_2d(12, &betas, 40, 0, 777);
    let pt_b = crate::via_b_causal_pt::run_parallel_tempering_2d(12, &betas, 40, 0, 777);
    assert_eq!(pt_a.replicas.len(), 4);
    assert!((pt_a.swap_acceptance - pt_b.swap_acceptance).abs() < 1e-15);
    assert!(pt_a.replicas.iter().all(|r| r.s_mean.is_finite() && r.dmm_mean.is_finite()));

    let pt_ad = crate::via_b_causal_pt::run_parallel_tempering_adaptive_ex(crate::via_b_causal_pt::PtAdaptiveConfig {
        n_elem: 12,
        base_betas: &betas,
        zero_idx: 1,
        sweeps: 60,
        matter_mode: 0,
        seed: 777,
        ckpt_tag: None,
        resume: false,
    });
    assert_eq!(pt_ad.replicas.len(), 4);
    assert_eq!(pt_ad.beta_zero_idx, 1);
    assert!(pt_ad.replicas.iter().all(|r| r.s_mean.is_finite() && r.dmm_mean.is_finite()));

    // 5. Núcleo Fock/CPTP unificado en `open_quantum` (`run_wigner_open_oscillator` + `run_reverse_physics_high_entropy_limit`)
    let (w_sum, w_grid) = crate::open_quantum::run_wigner_open_oscillator(crate::open_quantum::WignerOscConfig {
        omega: 1.0,
        xi: 0.0,
        g3: 0.0,
        g4: 0.0,
        gamma_phi: 0.1,
        gamma_th: 0.2,
        n_th: 0.5,
        init_kind: 2,
        alpha0: 1.2,
        t_max: 0.4,
        steps: 10,
        grid_n: 16,
        lim: 4.0,
    });
    assert_eq!(w_sum.len(), 11);
    assert_eq!(w_grid.len(), 256);
    assert!(w_sum.iter().all(|v| v.is_finite()) && w_grid.iter().all(|v| v.is_finite()));
    assert!(w_sum[6] < 1e-4, "error de traza Wigner demasiado grande: {}", w_sum[6]);

    // 6. Submódulos de `src/linalg/` (`mod`, `eigen`, `svd`, `krylov`) operativos y coherentes
    let sym = [2.0, -1.0, -1.0, 2.0];
    let (ev, _) = crate::linalg::jacobi_symmetric(&sym, 2);
    assert!((ev[0] - 1.0).abs() < 1e-12 && (ev[1] - 3.0).abs() < 1e-12);
    let (e_gs, v_gs) = crate::linalg::lanczos_real_ground(2, &[1.0, 0.2], 4, |x, y| {
        y[0] = 2.0 * x[0] - x[1];
        y[1] = -x[0] + 2.0 * x[1];
    });
    assert!((e_gs - 1.0).abs() < 1e-12 && (v_gs[0] - v_gs[1]).abs() < 1e-11);
}

#[test]
fn t251_p3_round4_unification_and_modularization() {
    use crate::frontier::fermion_cpt_cohen_glashow_bounds;
    use crate::noncubic_pheno::run_real_catalog_lv_likelihood;
    use crate::util::{
        cohen_glashow_dx_bound, omega_bcc_fixed, quat_axis, E_ICECUBE_GLASHOW_GEV, E_KM3NET_LO90_GEV,
        E_KM3NET_NOMINAL_GEV,
    };
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_1f_theta_exact_ed, schwinger_2f_exact_mpo, U1Cmps,
    };

    // 1. Primitivas canónicas `quat_axis` y `omega_bcc_fixed` (única fuente para BCC de orden fijo)
    let q = quat_axis([1.0 / 3.0, 2.0 / 3.0, -2.0 / 3.0], 0.6);
    let q_norm = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    assert!((q_norm - 1.0).abs() < 1e-15, "quat_axis debe devolver cuaternión unitario");
    assert_eq!(omega_bcc_fixed([0.0, 0.0, 0.0]), 0.0);
    let k_obl = [0.21, 0.13, 0.07];
    let om_pos = omega_bcc_fixed(k_obl);
    let om_neg = omega_bcc_fixed([-k_obl[0], -k_obl[1], -k_obl[2]]);
    assert!(om_pos.is_finite() && om_pos > 0.0 && om_neg.is_finite() && om_neg > 0.0);
    assert!(
        (om_pos - om_neg).abs() > 1e-4,
        "BCC de orden fijo debe romper simetría k → -k: {om_pos} vs {om_neg}"
    );

    // 2. Paridad exacta de cotas de Cohen–Glashow entre `util`, `frontier` y `noncubic_pheno`
    assert!(cohen_glashow_dx_bound(0.0).is_nan());
    assert!(cohen_glashow_dx_bound(-5.0).is_nan());
    assert!(cohen_glashow_dx_bound(f64::NAN).is_nan());
    let dx_ic = cohen_glashow_dx_bound(E_ICECUBE_GLASHOW_GEV);
    let dx_km_nom = cohen_glashow_dx_bound(E_KM3NET_NOMINAL_GEV);
    let dx_km_lo90 = cohen_glashow_dx_bound(E_KM3NET_LO90_GEV);
    assert!(dx_km_nom < dx_km_lo90 && dx_km_lo90 < dx_ic);
    assert!(((dx_km_lo90 / dx_km_nom) - 8.0).abs() < 1e-12, "(220/110)^3 == 8 exacto");

    let flv = fermion_cpt_cohen_glashow_bounds();
    let lik = run_real_catalog_lv_likelihood(60);
    assert!((flv[2] - dx_ic).abs() < 1e-18, "frontier IceCube debe coincidir con util");
    assert!((flv[3] - dx_km_nom).abs() < 1e-22, "frontier KM3NeT nominal debe coincidir con util");
    assert!((lik[3] - dx_km_lo90).abs() < 1e-21, "noncubic_pheno KM3NeT 90% CL debe coincidir con util");
    assert!((lik[4] - flv[2]).abs() < 1e-18, "IceCube debe ser idéntico en frontier y noncubic_pheno");

    // 3. Re-exportaciones y coherencia de submódulos de `src/via_c_schwinger2f/`
    let mpo = schwinger_2f_exact_mpo(4, 1.0, 0.5, 0.25);
    let (e_dmrg, mps) = run_u1_dmrg(&mpo, 12, 4);
    assert!(e_dmrg.is_finite());
    let cmps = U1Cmps::from_real(&mps);
    assert_eq!(cmps.l, 8);
    let e_th = schwinger_1f_theta_exact_ed(4, 0.5, 0.25, 0.4, 0.0);
    assert!(e_th.is_finite());

    // 4. Ciclo de vida refactorizado `set_scenario_core` y `clear` en `QuantumSpacetimeUniverse`
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.1, 1.0);
    for sc in [2u32, 6, 8, 0] {
        u.set_scenario(sc);
        assert_eq!(u.scenario(), sc);
        u.clear();
        assert_eq!(u.time_step(), 0);
    }
    assert!(u.buffer_read.len() == 8 * 8 * 8 * 6 * 2);
}

#[test]
fn t277_ola4_p3_arch_dedup_dmrg_and_batch_invariants() {
    use crate::batch::{batch_discover_envelope_equation, batch_study2_3d_qca_triple_classification};
    use crate::util::{
        complex_powi_unit, periodic_vortex_phase_unit, scaled_norm_f64, von_neumann_entropy_from_sv,
    };

    // 1. P3-1: Funciones libres batch_* sin estado coinciden bit a bit con los métodos `&self` del universo
    let u_ro = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    let env_free = batch_discover_envelope_equation(0.5, 0.1, 0.0, 17);
    let env_meth = u_ro.discover_envelope_equation(0.5, 0.1, 0.0, 17);
    assert_eq!(env_free.len(), env_meth.len());
    assert!(env_free.iter().zip(&env_meth).all(|(a, b)| a.to_bits() == b.to_bits()));

    let st2_free = batch_study2_3d_qca_triple_classification(12);
    let st2_meth = u_ro.study2_3d_qca_triple_classification(12);
    assert_eq!(st2_free.len(), st2_meth.len());
    assert!(st2_free.iter().zip(&st2_meth).all(|(a, b)| a.to_bits() == b.to_bits()));

    // 2. P3-2/P3-3: Helpers unificados `scaled_norm_f64` y `von_neumann_entropy_from_sv`
    assert!((scaled_norm_f64(&[3e-200, 4e-200]) - 5e-200).abs() < 1e-214);
    assert!((scaled_norm_f64(&[3e200, 4e200]) - 5e200).abs() < 1e186);
    assert!(scaled_norm_f64(&[1.0, f64::NAN]).is_nan());

    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    assert!((von_neumann_entropy_from_sv(&[inv_s2, inv_s2], false) - 2.0_f64.ln()).abs() < 1e-14);
    assert!((von_neumann_entropy_from_sv(&[1e150, 1e150], true) - 2.0_f64.ln()).abs() < 1e-14);
    assert_eq!(von_neumann_entropy_from_sv(&[1.0, 0.0], true), 0.0);
    assert!(von_neumann_entropy_from_sv(&[inv_s2, f64::NAN], true).is_nan());

    // 3. P3-3: Fase periódica de vórtice sin `atan2` coincide con la suma directa `atan2` a < 1e-13
    for &half_img in &[4i32, 8i32] {
        let (dx, dy, w, h) = (13.25, -7.75, 32.0, 32.0);
        let (pr, pi) = periodic_vortex_phase_unit(dx, dy, w, h, half_img);
        let mut th_ref = 0.0;
        for jy in -half_img..=half_img {
            for ix in -half_img..=half_img {
                th_ref += (dy - jy as f64 * h).atan2(dx - ix as f64 * w);
            }
        }
        for q in [-3i32, -1, 1, 2, 4] {
            let (cs, sn) = complex_powi_unit(pr, pi, q);
            let (s_ref, c_ref) = (q as f64 * th_ref).sin_cos();
            let err = (cs - c_ref).hypot(sn - s_ref);
            assert!(err < 1e-12, "periodic_vortex_phase_unit(m={half_img}, q={q}) err={err:e}");
        }
    }

    // 4. P3-2: `dmrg::run_two_species_lorentz_rg` con `r_env` transpuesto corregido produce resultados finitos y coherentes
    let rg = crate::batch::run_two_species_lorentz_rg(4, 1.0, 0.5, 0.4, 16);
    assert!(rg.len() >= 8 && rg.iter().all(|v| v.is_finite()), "run_two_species_lorentz_rg inválido: {rg:?}");

    // 5. P3-3: Inyección de paquetes en `yangmills` y `metric` respeta muros sólidos (`wall != 0`)
    let mut ud = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    ud.set_scenario(2);
    ud.set_dirac_colour(2);
    ud.add_wall(6, 6, 0, 4, 4, 1);
    ud.inject_colour_wavepacket(8, 8, 0, 3.0, 2.0, 0.3, 0.0, 0.0, 0);
    for y in 6..10 {
        for x in 6..10 {
            let i = ud.idx(x, y, 0);
            assert_eq!(ud.density(i), 0.0, "add_dirac_colour_packet no debe escribir sobre muros en ({x},{y})");
        }
    }
    let mut um = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    um.set_scenario(2);
    um.add_wall(7, 0, 0, 2, 16, 1);
    um.inject_dirac_plane_wave_y(8.0, 2.5, 0.2, 1);
    for y in 0..16 {
        for x in 7..9 {
            let i = um.idx(x, y, 0);
            assert_eq!(um.density(i), 0.0, "inject_dirac_plane_wave_y no debe escribir sobre muros en ({x},{y})");
        }
    }
}

/// Test 281 (Auditoría Ola 4 / P3): M-13 (modularización `src/render/` + `ConformalPotential` +
/// `check_engine_invariants`), B-2 (`research_io` sin overflow en `1e308`/`1e155`), B-3 (parseo
/// directo de matrices checkpoint sin doble asignación + `checkpoint_io_errors`), B-4 (`eigen`
/// NaN coherente), B-5 (DMRG LQ + TWD 2 pasadas sin heap), B-6 (`plasma.rs` paso adaptativo y
/// `kz` en corte 2D), B-10/B-11 (`circular_mean_marginal`, `SplitMix64::snapshot`, `run_beta0_mc_chain`).
#[test]
fn t281_ola4_p3_arch_clean_code_and_edge_cases() {
    // 1. M-13 & B-1: invariantes de motor en transiciones 2D/3D + render modularizado con `!has_potential`
    let mut u2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    for sc in [0u32, 1, 2, 4, 5, 8, 9, 10, 0] {
        u2.set_scenario(sc);
        assert!(u2.check_engine_invariants(), "M-13: invariante violada tras 2D set_scenario({sc})");
        u2.render_rgba();
    }
    let mut u3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.1, 1.0);
    for sc in [0u32, 2, 3, 6, 7, 8, 10, 0] {
        u3.set_scenario(sc);
        assert!(u3.check_engine_invariants(), "M-13: invariante violada tras 3D set_scenario({sc})");
        u3.render_rgba();
    }
    // ConformalPotential agrupado en `self.conf`
    let mut uc = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    uc.set_scenario(2);
    uc.set_conformal_potential(2, 0.25, 8.0, 8.0, 3.0);
    assert_eq!(uc.conf.kind, 2);
    assert!(uc.check_engine_invariants());
    uc.set_mass(0.35);
    assert!((uc.conf.m0 - 0.35).abs() < 1e-6);

    // 2. B-2: `mean_and_std`, `block_bootstrap_mean_err` y `susceptibility_cv_binder` sin overflow en escala extrema
    let big = [1e308, 0.5e308, 1e308, 0.5e308, 1e308, 0.5e308, 1e308, 0.5e308];
    let (mu_b, sd_b) = crate::research_io::mean_and_std(&big);
    assert!(mu_b.is_finite() && (mu_b / 0.75e308 - 1.0).abs() < 1e-12, "B-2: mean_and_std overflow: {mu_b}");
    assert!(sd_b.is_finite() && sd_b > 0.0, "B-2: mean_and_std std overflow: {sd_b}");
    let (b_mu, b_err) = crate::research_io::block_bootstrap_mean_err(&big, 2, 40, 123);
    assert!(b_mu.is_finite() && b_err.is_finite(), "B-2: block_bootstrap overflow: ({b_mu}, {b_err})");
    // `m2_s * dev_scale^2` desbordaría (> 1.8e308) para dev_scale = 1e155, pero `chi = m2 / 100` y `cv` son finitos
    let huge = [1e155, -1e155, 1e155, -1e155, 1e155, -1e155, 1e155, -1e155];
    let (chi_h, cv_h, b4_h) = crate::research_io::susceptibility_cv_binder(&huge, 1e-100, 100);
    assert!(chi_h.is_finite() && (chi_h / 1e308 - 1.0).abs() < 1e-10, "B-2: chi desbordó indebidamente: {chi_h}");
    assert!(cv_h.is_finite() && (cv_h / 1e108 - 1.0).abs() < 1e-10, "B-2: cv desbordó indebidamente: {cv_h}");
    assert!(b4_h.is_finite(), "B-2: binder no finito: {b4_h}");

    // 3. B-3: parseo directo sin `Vec<Vec<i64>>` intermedio en `parse_pt_checkpoint_json` + `checkpoint_io_errors`
    #[cfg(not(target_arch = "wasm32"))]
    {
        let valid = r#"{"schema_version":"1.1","n_elem":4,"matter_mode":0,"rng_seed":99,"betas":[0.0,0.25],"perms":[[0,2,1,3],[3,1,2,0]],"spins":[[1,-1,1,-1],[-1,1,-1,1]]}"#;
        let ck = crate::via_b_causal_pt::parse_pt_checkpoint_json(valid, 4, 0, 2).expect("checkpoint válido");
        assert_eq!(ck.perms, vec![vec![0, 2, 1, 3], vec![3, 1, 2, 0]]);
        assert_eq!(ck.spins, vec![vec![1, -1, 1, -1], vec![-1, 1, -1, 1]]);
        // Permutación duplicada y espín fuera de {-1, 1} rechazados en vuelo
        let dup_perm = r#"{"schema_version":"1.1","n_elem":4,"matter_mode":0,"rng_seed":99,"betas":[0.0,0.25],"perms":[[0,0,1,2],[3,1,2,0]],"spins":[[1,-1,1,-1],[-1,1,-1,1]]}"#;
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(dup_perm, 4, 0, 2).is_none());
        let bad_spin = r#"{"schema_version":"1.1","n_elem":4,"matter_mode":0,"rng_seed":99,"betas":[0.0,0.25],"perms":[[0,2,1,3],[3,1,2,0]],"spins":[[1,0,1,-1],[-1,1,-1,1]]}"#;
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(bad_spin, 4, 0, 2).is_none());
        let pt_ok = crate::via_b_causal_pt::run_parallel_tempering_2d(12, &[0.0, 0.1], 12, 0, 7);
        assert_eq!(pt_ok.checkpoint_io_errors, 0);
    }

    // 4. B-4: convención NaN consistente en `diag_sym_tridiag` (m=1) y `jacobi_symmetric`
    let (ev1, vec1) = crate::linalg::diag_sym_tridiag(&[f64::NAN], &[]);
    assert_eq!(ev1.len(), 1);
    assert!(ev1[0].is_nan() && vec1[0][0].is_nan(), "B-4: diag_sym_tridiag m=1 con NaN debe propagar NaN");

    // 5. B-5: DMRG con `lq_real_thin` + resize in situ, e `inject_twd_packet` en 2 pasadas sin heap
    let mpo = crate::dmrg::SparseMpo::xxz(6, 1.0, 1.0);
    let (e_gs, mps_gs) = crate::dmrg::run_dmrg(&mpo, 8, 3, 42);
    assert!(e_gs.is_finite() && e_gs < -2.4 && mps_gs.entanglement_entropy(2).is_finite(), "B-5: DMRG LQ/in-place falló: {e_gs}");

    let mut utwd = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    utwd.set_scenario(7);
    utwd.clear();
    utwd.inject_twd_packet(4.0, 4.0, 4.0, 1.5, 0.2, 0.0, 0.0, 2.5);
    let twd_n = utwd.twd_norm();
    assert!((twd_n - 2.5).abs() < 1e-6, "B-5: inject_twd_packet 2-pass debe normalizar a 2.5, obtuvo {twd_n}");

    // 6. B-6: `plasma.rs` paso adaptativo en brecha pequeña y `kz` en resonancia 2D slice
    let mut upl = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    upl.set_scenario(2);
    upl.set_mass(1e-4);
    let curv = upl.dirac_band_curvature(0);
    // Para Dirac 3D con masa pequeña m=1e-4, ω(k) ≈ sqrt(m² + k²) ⇒ ∂²ω/∂k²|_{0} ≈ 1/m ≈ 1e4
    assert!(curv.is_finite() && (curv / 1e4 - 1.0).abs() < 0.01, "B-6: curvatura en brecha 1e-4 subestimada: {curv}");

    let mut up2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.1, 0.0, 1.0);
    up2.set_scenario(2);
    up2.set_dirac_slice(true);
    up2.set_weyl_kz(0.0);
    up2.set_em(2, 0.2, 0.5);
    let r_kz0 = up2.dirac_photon_resonance_x();
    up2.set_weyl_kz(0.6);
    let r_kz6 = up2.dirac_photon_resonance_x();
    assert!(
        r_kz0.is_finite() && r_kz6 != r_kz0,
        "B-6: dirac_photon_resonance_x en slice 2D debe responder a sw.kz: kz=0 -> {r_kz0}, kz=0.6 -> {r_kz6}"
    );

    // 7. B-10 / B-11: `circular_mean_marginal`, `SplitMix64::snapshot`, y `run_beta0_mc_chain` unificado
    let mut marg = vec![0.0; 16];
    marg[15] = 1.0;
    marg[1] = 1.0;
    let cm = crate::util::circular_mean_marginal(&marg);
    assert!(cm.is_finite() && (cm.min(16.0 - cm)) < 1e-12, "B-11: circular_mean_marginal en frontera periódica: {cm}");
    assert!(crate::util::circular_mean_marginal(&[1.0, f64::NAN]).is_nan());
    let mut rng_a = crate::rng::SplitMix64::new(777);
    let _ = rng_a.gauss(); // llena `spare`
    let (st_a, sp_a) = rng_a.snapshot();
    assert!(sp_a.is_some());
    let mut rng_b = crate::rng::SplitMix64::from_snapshot(st_a, sp_a);
    assert_eq!(rng_a.gauss().to_bits(), rng_b.gauss().to_bits());
    let lnf = crate::via_b_causal_pt::run_via_b_large_nf_point(16, 0, 0.80, 24, 55);
    assert!(lnf.iter().all(|v| v.is_finite()), "B-11: run_beta0_mc_chain unificado no finito: {lnf:?}");
}

#[test]
fn t285_wave4_p3_clean_code_edges_and_arch() {
    use crate::linalg::{lanczos_complex_tridiag, lanczos_real_tridiag, solve_linear_dense, C};
    use crate::research_io::susceptibility_cv_binder;
    use crate::util::solve_n;
    use crate::via_b_causal_pt::{
        eval_2order_bd_and_sj, pt_nan_result, run_via_b_multichain_rhat, OrderEvalScratch,
    };

    // 1. LOW-02: lanczos_*_tridiag normaliza v0 no unitario y rechaza v0 nulo / NaN
    let (al_r, be_r, vs_r) = lanczos_real_tridiag(&[3.0, 4.0], 2, |x, y| {
        y[0] = 2.0 * x[0];
        y[1] = 5.0 * x[1];
    });
    assert_eq!(al_r.len(), 2);
    assert_eq!(be_r.len(), 1);
    let n0_r = (vs_r[0][0].powi(2) + vs_r[0][1].powi(2)).sqrt();
    assert!((n0_r - 1.0).abs() < 1e-12, "LOW-02: lanczos_real_tridiag debe normalizar v0");
    assert!(lanczos_real_tridiag(&[0.0, 0.0], 2, |_, _| {}).0.is_empty());
    assert!(lanczos_real_tridiag(&[f64::NAN, 1.0], 2, |_, _| {}).0.is_empty());

    let (al_c, _, vs_c) = lanczos_complex_tridiag(&[C::new(0.0, 3.0), C::new(4.0, 0.0)], 2, |x, y| {
        y[0] = x[0] * 2.0;
        y[1] = x[1] * 5.0;
    });
    assert_eq!(al_c.len(), 2);
    let n0_c = (vs_c[0][0].norm_sqr() + vs_c[0][1].norm_sqr()).sqrt();
    assert!((n0_c - 1.0).abs() < 1e-12, "LOW-02: lanczos_complex_tridiag debe normalizar v0");
    assert!(lanczos_complex_tridiag(&[C::new(0.0, 0.0); 2], 2, |_, _| {}).0.is_empty());

    // 2. LOW-02: solve_linear_dense y util::solve_n resuelven sistemas bien condicionados a escala 1e-305
    let s = 1e-305_f64;
    let x_d = solve_linear_dense(vec![2.0 * s, s, s, 3.0 * s], vec![5.0 * s, 8.0 * s], 0.0)
        .expect("LOW-02: solve_linear_dense debe escalar sistemas 1e-305");
    assert!((x_d[0] - 1.4).abs() < 1e-12 && (x_d[1] - 2.2).abs() < 1e-12, "x_d={x_d:?}");
    let x_n = solve_n([[2.0 * s, s], [s, 3.0 * s]], [5.0 * s, 8.0 * s]);
    assert!((x_n[0] - 1.4).abs() < 1e-12 && (x_n[1] - 2.2).abs() < 1e-12, "x_n={x_n:?}");

    // 3. LOW-02: density_mode_cos/amplitude propagan NaN, set_mass(PI/2) da cos_m==0, step_n vacío devuelve 0
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u.set_mass(std::f32::consts::FRAC_PI_2);
    assert_eq!(u.cos_m, 0.0, "LOW-02: set_mass(PI/2) debe fijar cos_m = 0.0 exacto");
    assert_eq!(u.sin_m, 1.0);
    u.buffer_read[0] = f32::NAN;
    assert!(u.density_mode_cos(1).is_nan(), "LOW-02: density_mode_cos debe propagar NaN");
    assert!(u.density_mode_amplitude(1).is_nan(), "LOW-02: density_mode_amplitude debe propagar NaN");
    u.buffer_read.clear();
    assert_eq!(u.step_n(50), 0, "LOW-02: step_n con buffer_read vacío debe salir con 0 pasos");

    // 4. LOW-02: render_twd no mapea campo eléctrico NaN a azul saturado
    let mut utwd = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    utwd.set_scenario_twd(0.1, 1.0, 0.3, 0.2, true);
    utwd.clear();
    if let Some(twd) = utwd.scenario_state.twd_mut() {
        twd.e[0] = f64::NAN;
    }
    utwd.set_view(1, 0);
    utwd.render_rgba();
    assert_eq!(utwd.image[2], 0, "LOW-02: render_twd no debe pintar azul (b={}) para E=NaN", utwd.image[2]);

    // 5. LOW-03: eval_2order_bd_and_sj(n=129) -> NaN, pt_nan_result preserva ckpt_io_errors, nf cap en 64, two_branch_lorentz_p_exc
    let perm129: Vec<usize> = (0..129).collect();
    let mut sc = OrderEvalScratch::new(8, true);
    let m129 = eval_2order_bd_and_sj(&perm129, 0.8, true, &mut sc);
    assert!(m129.s_bd.is_nan() && m129.s_mat.is_nan(), "LOW-03: n > 128 debe devolver NaN");
    assert_eq!(pt_nan_result(12, 0, 0, 3).checkpoint_io_errors, 3, "LOW-03: pt_nan_result debe preservar ckpt_io_errors");
    let rhat_cap = run_via_b_multichain_rhat(16, 200, f64::NAN, 120, 2, 1);
    assert_eq!(rhat_cap[1], 64.0, "LOW-03: run_via_b_multichain_rhat debe acotar nf a 64");
    let (p_exc, denom, pf) = crate::open_quantum::two_branch_lorentz_p_exc(0.3, 0.05, 1.0, 1e-12, 0.5, 0.2, 5.0, 1e6);
    assert!(p_exc.is_finite() && denom.is_finite() && pf.is_finite());

    // 6. LOW-04: susceptibility_cv_binder propaga NaN incluso cuando n < 4
    let (chi, cv, b4) = susceptibility_cv_binder(&[f64::NAN, 1.0], 0.2, 16);
    assert!(chi.is_nan() && cv.is_nan() && b4.is_nan(), "LOW-04: susceptibility_cv_binder debe propagar NaN con n < 4");

    // 7. LOW-05: inject_dirac_plane_wave_y, inject_wall_packet, seed_dirac_condensate flux reset y SU(2) bump_rev
    let mut ud = QuantumSpacetimeUniverse::new(16, 16, 1, 0.1, 0.0, 1.0);
    ud.set_scenario(2);
    ud.inject_dirac_plane_wave_y(8.0, 2.0, 0.2, 1);
    assert!((ud.total_norm() - 1.0).abs() < 1e-5, "LOW-05: inject_dirac_plane_wave_y norma={}", ud.total_norm());
    ud.clear();
    ud.set_domain_walls(0.3);
    ud.inject_wall_packet(8, 8.0, 2.0, 0.0);
    assert!((ud.total_norm() - 1.0).abs() < 1e-5, "LOW-05: inject_wall_packet norma={}", ud.total_norm());

    let mut upl = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    upl.set_scenario(2);
    upl.sw.flux = [1.0, 2.0, 3.0];
    upl.sw.part_flux.push([1.0, 0.0, 0.0]);
    upl.seed_dirac_condensate(0.5, 0.0, 0, 0.0, 7);
    assert_eq!(upl.sw.flux, [0.0; 3], "LOW-05: seed_dirac_condensate debe limpiar sw.flux");
    assert!(upl.sw.part_flux.is_empty(), "LOW-05: seed_dirac_condensate debe limpiar sw.part_flux");

    let mut uym = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    uym.set_gauge_group(2);
    uym.set_em(2, 0.3, 0.25);
    let rev0 = uym.ym.rev;
    uym.ym.reunit_counter = 99;
    let n_links = uym.ym.u.len() / 8;
    uym.ym.reunitarize_periodic(n_links);
    assert_ne!(uym.ym.rev, rev0, "LOW-05: reunitarize_periodic SU(2) debe incrementar ym.rev");

    // 8. LOW-07: scenario_fsm mantiene invariantes a través de transiciones encadenadas
    let mut ufsm = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    for &sc in &[2u32, 4, 5, 8, 9, 0] {
        ufsm.set_scenario(sc);
        assert_eq!(ufsm.scenario(), sc);
        assert!(ufsm.check_engine_invariants(), "LOW-07: invariantes violados en escenario {sc}");
    }
}

#[test]
fn t287_ola4_audit_p3_regressions() {
    use crate::linalg::C;
    use crate::open_quantum::{eval_wigner_grid, lorentz_cutoff_one_minus_a, lorentz_cutoff_survival};
    use crate::util::{scaled_norm_c64, scaled_norm_f64};
    use crate::via_b_causal_pt::run_parallel_tempering_2d;

    // 1. 4.1.1: QuantumSpacetimeUniverse::new aplica mass_cos_sin idéntico a set_mass(FRAC_PI_2)
    let u_pi2 = QuantumSpacetimeUniverse::new(8, 8, 1, std::f32::consts::FRAC_PI_2, 0.0, 1.0);
    assert_eq!(u_pi2.cos_m, 0.0, "4.1.1: new(FRAC_PI_2) debe tener cos_m == 0.0 (no negativo)");
    assert_eq!(u_pi2.sin_m, 1.0, "4.1.1: new(FRAC_PI_2) debe tener sin_m == 1.0");

    // 2. 4.1.2: NaN en potential o mapa Hawking no inyecta tintes espurios por NaN.min(1.0)
    let mut u_ren = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_ren.potential[0] = f32::NAN;
    u_ren.has_potential = true;
    u_ren.render_rgba();
    assert_eq!(&u_ren.image[0..3], &[0, 0, 0], "4.1.2: potential=NaN no debe teñir el píxel");
    u_ren.set_scenario(10);
    u_ren.set_analog_setup(1);
    u_ren.an.map_n = 2;
    u_ren.an.map = vec![f64::NAN, 0.0, 0.0, 0.0];
    u_ren.render_rgba();
    // píxel (0, h-1) corresponde a (i=0, j=0) -> NaN -> color neutro ~(20, 20, 26), nunca rojo/azul saturado
    let p_nan = (7 * 8) * 4;
    assert!(
        u_ren.image[p_nan] < 40 && u_ren.image[p_nan + 2] < 40,
        "4.1.2: an.map=NaN no debe saturar color divergente: {:?}",
        &u_ren.image[p_nan..p_nan + 4]
    );

    // 3. 4.1.4: sigma subnormal en add_dirac_packet no genera NaN y light_step reancla centroide NaN
    let mut u_d2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    u_d2.set_scenario(2);
    u_d2.add_dirac_packet(8.0, 8.0, 1e-200, 0.2, 0.0, 1);
    assert!(u_d2.buffer_read.iter().all(|v| v.is_finite()), "4.1.4: sigma subnormal no debe producir NaN");

    let mut u_l = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_l.set_scenario(4);
    u_l.inject_light_packet(8.0, 8.0, 2.0, 2.0, 0.3);
    if let Some(l) = u_l.scenario_state.light_mut() {
        l.last = [f64::NAN, f64::NAN];
        l.unwrapped = [f64::NAN, f64::NAN];
    }
    u_l.step();
    assert!(
        u_l.light_centroid(0).is_finite() && u_l.light_centroid(1).is_finite(),
        "4.1.4: light_step debe reanclar centroide desplegado tras NaN"
    );

    // 4. 4.1.5: set_flavour_mixing desactiva EM + inject_flavour_packet con muros normaliza a 1.0
    let mut u_fl = QuantumSpacetimeUniverse::new(32, 4, 1, 0.2, 0.0, 1.0);
    u_fl.set_scenario(2);
    u_fl.set_em(2, 0.2, 0.25);
    u_fl.set_flavour_mixing(&[0.1, 0.25], &[0.5], 0.0);
    assert_eq!(u_fl.em_mode(), 0, "4.1.5: set_flavour_mixing debe desactivar EM dinámico");
    for x in 0..8 {
        for y in 0..4 {
            u_fl.wall[y * 32 + x] = 1;
        }
    }
    u_fl.has_walls = true;
    u_fl.inject_flavour_packet(16.0, 4.0, 0.4, 0);
    let fl_tot: f64 = u_fl.flavour_norms().iter().sum();
    assert!((fl_tot - 1.0).abs() < 1e-10, "4.1.5: inject_flavour_packet con muros debe normalizar a 1.0 (got {fl_tot})");

    // hawking_cancel limpia mapa obsoleto solo al cancelar un trabajo inacabado, preservando mapas terminados
    let mut u_hk = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    u_hk.acoustic_strip_init(32, 2, -1.2, -0.05, 8.0, 0.4);
    assert!(u_hk.hawking_begin(0, 4, 8, 4));
    while u_hk.hawking_advance(4) < 1.0 {}
    let n_done = u_hk.hawking_map_size();
    assert!(n_done > 0);
    u_hk.hawking_cancel();
    assert_eq!(u_hk.hawking_map_size(), n_done, "4.1.5: hawking_cancel tras job.done() debe conservar el mapa final");
    assert!(u_hk.hawking_begin(0, 4, 8, 4));
    assert_eq!(u_hk.hawking_map_size(), 0, "4.1.5: hawking_begin nuevo debe limpiar mapa previo");
    u_hk.an.map = vec![1.0; 4];
    u_hk.an.map_n = 2;
    u_hk.hawking_cancel();
    assert_eq!(u_hk.hawking_map_size(), 0, "4.1.5: hawking_cancel en curso debe limpiar mapa parcial/obsoleto");

    // core_half_radius en campo vacío devuelve NaN en lugar de 0.5
    let u_empty = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, -0.05, 1.0);
    let chr = u_empty.core_half_radius();
    assert!(chr[0].is_nan(), "4.1.5: core_half_radius en campo vacío debe ser NaN, obtenido {chr:?}");

    // pt_summarize_run con todos betas < 0 devuelve chi_peak = NaN (no -1.0) y con 1 réplica min_pair_swap = 0.0
    let pt_neg = run_parallel_tempering_2d(8, &[-0.4, -0.1], 10, 0, 123);
    assert!(pt_neg.chi_peak.is_nan(), "4.1.5: betas < 0 debe dar chi_peak=NaN, obtenido {}", pt_neg.chi_peak);
    let pt_one = run_parallel_tempering_2d(8, &[0.1], 10, 0, 124);
    assert_eq!(pt_one.min_pair_swap, 0.0, "4.1.5: 1 réplica debe dar min_pair_swap=0.0, obtenido {}", pt_one.min_pair_swap);

    // bos_radial_amplitude en modo de Nyquist k = w/2 recupera amplitud exacta A (sin factor 2x)
    let mut u_bos = QuantumSpacetimeUniverse::new(8, 4, 1, 0.5, 0.0, 1.0);
    u_bos.set_higgs(2, 1.0, 0.02);
    for y in 0..4 {
        for x in 0..8 {
            let i = y * 8 + x;
            let amp = 1.0 + 0.15 * if x % 2 == 0 { 1.0 } else { -1.0 };
            u_bos.higgs.phi[4 * i] = amp;
            u_bos.higgs.phi[4 * i + 1] = 0.0;
            u_bos.higgs.phi[4 * i + 2] = 0.0;
            u_bos.higgs.phi[4 * i + 3] = 0.0;
        }
    }
    let a_nyq = u_bos.bos_radial_amplitude(4);
    assert!((a_nyq - 0.15).abs() < 1e-12, "4.1.5: modo Nyquist k=w/2 debe recuperar 0.15, obtenido {a_nyq}");

    // lorentz_cutoff_survival y one_minus_a en límite degenerado Lambda == Gamma/2 y lim <= 0 en Wigner
    let surv_deg = lorentz_cutoff_survival(1.0, 2.0, 1.0);
    let surv_want = 2.0 * (-1.0f64).exp();
    assert!((surv_deg - surv_want).abs() < 1e-12, "4.1.5: límite degenerado Λ=Γ/2: {surv_deg} vs {surv_want}");
    let oma_deg = lorentz_cutoff_one_minus_a(1.0, 2.0, 1.0);
    assert!((oma_deg - (1.0 - surv_want)).abs() < 1e-12, "4.1.5: one_minus_a Λ=Γ/2: {oma_deg}");
    let (_, w_neg_bad, w_min_bad, _, _) = eval_wigner_grid(&[C::new(1.0, 0.0)], 1, 4, -1.0);
    assert!(w_neg_bad.is_nan() && w_min_bad.is_nan(), "4.1.5: eval_wigner_grid con lim<=0 debe devolver NaN");

    // 5. 4.2.1: norma escalada única (util.rs) cubre subnormales, overflow, cero y NaN
    let sub_r = [0.0, 3.0e-315, 4.0e-315];
    assert!((scaled_norm_f64(&sub_r) - 5.0e-315).abs() < 1e-320);
    let big_r = [3.0e305, 4.0e305];
    assert!((scaled_norm_f64(&big_r) - 5.0e305).abs() < 1e293);
    assert!(scaled_norm_f64(&[1.0, f64::NAN]).is_nan());
    let sub_c = [C::new(0.0, 0.0), C::new(3.0e-315, 4.0e-315)];
    assert!((scaled_norm_c64(&sub_c) - 5.0e-315).abs() < 1e-320);
    let big_c = [C::new(3.0e305, 0.0), C::new(0.0, 4.0e305)];
    assert!((scaled_norm_c64(&big_c) - 5.0e305).abs() < 1e293);
    assert!(scaled_norm_c64(&[C::new(1.0, f64::NAN)]).is_nan());

    // 6. 4.2.3: escenario 10 en check_engine_invariants y kaplan_modes con hermitian_eig
    let mut u_sc10 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_sc10.set_scenario(10);
    assert!(u_sc10.check_engine_invariants());
    u_sc10.higgs.mode = 1;
    assert!(!u_sc10.check_engine_invariants(), "4.2.3: escenario 10 con higgs activo debe violar invariante");

    let mut u_kap = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_kap.set_scenario_kaplan(24, 0.4, 0.1, 0.0, 0.0, false);
    let kmodes = u_kap.kaplan_modes(0.6);
    assert!(!kmodes.is_empty() && kmodes.iter().all(|m| m.iter().all(|v| v.is_finite())));
}

#[test]
fn t289_ola4_p3_arch_typed_structs_fsm_invariants_and_render_dedup() {
    use crate::batch::{
        run_false_vacuum_lockdown_typed, run_two_species_lorentz_rg, run_two_species_lorentz_rg_typed,
        CoupledYee4Result,
    };
    use crate::open_quantum::{run_false_vacuum_lockdown, DoubleWellConfig};

    // 1. ARCH-03: structs tipados internos con roundtrip exacto .to_vec() frente a API plana WASM
    let cfg = DoubleWellConfig {
        lambda: 0.5,
        v: 1.0,
        eps: 0.12,
        hbar: 0.5,
        gamma_dec: 0.2,
        monitor_kind: 0,
        t_max: 4.0,
        steps: 80,
    };
    let fv_typed = run_false_vacuum_lockdown_typed(cfg);
    let fv_flat = run_false_vacuum_lockdown(cfg);
    assert_eq!(fv_typed.to_vec(), fv_flat, "ARCH-03: FalseVacuumResult::to_vec debe coincidir bit a bit");
    assert!(fv_typed.max_trace_err < 1e-11 && !fv_typed.series.is_empty());

    let rg_typed = run_two_species_lorentz_rg_typed(6, 1.0, 0.4, 0.25, 16);
    let rg_flat = run_two_species_lorentz_rg(6, 1.0, 0.4, 0.25, 16);
    assert_eq!(rg_typed.to_vec(), rg_flat, "ARCH-03: TwoSpeciesRgResult::to_vec debe coincidir bit a bit");
    assert!(rg_typed.de_bind.is_finite() && rg_typed.curve.len() > 10);

    let y4 = CoupledYee4Result {
        norm_drift: 1e-15,
        gauss_res: 2e-15,
        gauge_dens_err: 3e-15,
        gauge_e_err: 4e-15,
        c_ax_y2: 0.99,
        c_dg_y2: 0.98,
        c_ax_y4: 0.9999,
        c_dg_y4: 0.9998,
        c_obl_y4: 0.9997,
        pol_leak_y4: 1e-5,
        pol_rot_mb: 0.63,
        max_e_drift_y4: 1e-6,
        aniso_ratio_y2_over_y4: 100.0,
    };
    assert_eq!(y4.to_vec().len(), 13);
    assert_eq!(y4.to_vec()[12], 100.0);

    // 2. ARCH-02: invariantes reforzadas de exclusión mutua entre motores planos y ScenarioState
    let mut u_sm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.3, 0.0, 1.0);
    u_sm.set_scenario_sm(1, false, false, 0.6, 0.4, 0.0);
    assert!(u_sm.check_engine_invariants());
    u_sm.scenario = 0;
    assert!(!u_sm.check_engine_invariants(), "ARCH-02: sm.active con scenario != 6 debe violar invariante");
    u_sm.scenario = 6;
    u_sm.sw.active = true;
    assert!(!u_sm.check_engine_invariants(), "ARCH-02: sm.active + sw.active simultáneos debe violar invariante");

    let mut u_fl = QuantumSpacetimeUniverse::new(16, 16, 1, 0.3, 0.0, 1.0);
    u_fl.set_scenario(2);
    u_fl.set_flavour_mixing(&[0.1, 0.16], &[0.6], 0.0);
    assert!(u_fl.check_engine_invariants());
    u_fl.higgs.mode = 1;
    assert!(!u_fl.check_engine_invariants(), "ARCH-02: fl.active + higgs.mode!=0 debe violar invariante");

    let mut u_hg = QuantumSpacetimeUniverse::new(8, 8, 1, 0.3, 0.0, 1.0);
    u_hg.set_higgs(1, 1.0, 0.1);
    assert!(u_hg.check_engine_invariants());
    u_hg.scenario = 2;
    assert!(!u_hg.check_engine_invariants(), "ARCH-02: higgs independiente con scenario != 0 debe violar invariante");

    // 3. ARCH-03: ensure_render_e_eff unificado en vista volumétrica 3D (view == 2) para Grover, Spinor, Higgs y SM
    let mut u_vol = QuantumSpacetimeUniverse::new(4, 4, 4, 0.3, 0.0, 1.0);
    u_vol.set_view(2, 0);
    u_vol.inject_energy_blob(2, 2, 2, 1.0, 2.0);
    u_vol.render_rgba();
    assert_eq!(u_vol.e_eff.len(), u_vol.n);
    assert!(u_vol.e_eff.iter().all(|v| v.is_finite()));

    u_vol.set_scenario(2); // Spinor 3D
    u_vol.set_view(2, 0);
    u_vol.inject_dirac_packet_3d(2.0, 2.0, 2.0, 1.0, 0.1, 0.0, 0.0, 1, 0);
    u_vol.render_rgba();
    assert_eq!(u_vol.e_eff.len(), u_vol.n);
    assert!(u_vol.e_eff.iter().all(|v| v.is_finite()));

    u_vol.set_scenario(0);
    u_vol.set_higgs(1, 1.0, 0.1);
    u_vol.set_view(2, 0);
    u_vol.render_rgba();
    assert_eq!(u_vol.e_eff.len(), u_vol.n);
    assert!(u_vol.e_eff.iter().all(|v| v.is_finite()));

    u_vol.set_scenario_sm(1, false, false, 0.6, 0.4, 0.0);
    u_vol.set_view(2, 0);
    u_vol.render_rgba();
    assert_eq!(u_vol.e_eff.len(), u_vol.n);
    assert!(u_vol.e_eff.iter().all(|v| v.is_finite()));
}

#[test]
fn t290_wave4_p3_render_seed_caps_linalg_monopole_and_krylov() {
    use crate::higgs::nambu_monopole_pair_ansatz;
    use crate::linalg::{
        expm4_real, lanczos_complex_tridiag, lanczos_real_ground_into, lanczos_real_tridiag,
        mat_mul_cx_real_into, mat_mul_dag_hermitian_into, mat_mul_into, mat_mul_real_cx_into,
        LanczosWorkspace, C,
    };

    // 1. P3-4: render_rgba limpia el búfer RGBA a negro en escenarios sin inicializar (sin frames fantasma)
    let check_black_rgba = |u: &QuantumSpacetimeUniverse, label: &str| {
        assert!(!u.image.is_empty(), "{label}: image vacío");
        for (px, rgba) in u.image.as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(*rgba, [0, 0, 0, 255], "{label}: píxel {px} conservó basura {rgba:?}");
        }
    };
    // Escenario Skyrme inactivo (sin skyrme_init válido)
    let mut u_sky = QuantumSpacetimeUniverse::new(8, 8, 8, 0.3, 0.0, 1.0);
    u_sky.set_scenario(8);
    if let Some(sky) = u_sky.scenario_state.skyrme_mut() {
        sky.active = false;
    }
    u_sky.image.fill(200);
    u_sky.render_rgba();
    check_black_rgba(&u_sky, "Skyrme uninit");

    // Escenario Analog Hawking con mapa vacío/inconsistente
    let mut u_an = QuantumSpacetimeUniverse::new(8, 8, 1, 0.3, 0.0, 1.0);
    u_an.set_scenario(10);
    u_an.an.setup = 1;
    u_an.an.map_n = 4;
    u_an.an.map.clear();
    u_an.image.fill(180);
    u_an.render_rgba();
    check_black_rgba(&u_an, "Analog map uninit");

    // Escenario Floquet inactivo
    let mut u_flq = QuantumSpacetimeUniverse::new(8, 8, 1, 0.3, 0.0, 1.0);
    u_flq.set_scenario(9);
    if let Some(flq) = u_flq.scenario_state.floquet_mut() {
        flq.active = false;
    }
    u_flq.image.fill(180);
    u_flq.render_rgba();
    check_black_rgba(&u_flq, "Floquet uninit");

    // Escenario Spinor 3D con búfer vacío simulado (2D RGBA + 3D volumétrico e_eff)
    let mut u_sp = QuantumSpacetimeUniverse::new(8, 8, 8, 0.3, 0.0, 1.0);
    u_sp.set_scenario(2);
    u_sp.sw.psi.clear();
    u_sp.image.fill(180);
    u_sp.render_rgba();
    check_black_rgba(&u_sp, "Spinor uninit");
    u_sp.set_view(2, 0);
    u_sp.e_eff = vec![0.75; u_sp.n];
    u_sp.render_rgba();
    assert!(u_sp.e_eff.iter().all(|&v| v == 0.0), "Spinor 3D vol uninit debe poner e_eff a 0");

    // 2. P3-4: step() y step_n(1) coinciden en Skyrme sin inicializar (0 pasos, t==0, steps_total==0)
    assert_eq!(u_sky.time_step(), 0);
    u_sky.step();
    assert_eq!(u_sky.time_step(), 0, "step() en Skyrme no inicializado no debe incrementar t");
    assert_eq!(u_sky.steps_total, 0, "step() en Skyrme no inicializado no debe incrementar steps_total");
    u_sky.step_n(1);
    assert_eq!(u_sky.time_step(), 0);
    assert_eq!(u_sky.steps_total, 0);

    // 3. P3-4: add_gaussian_potential con v == 0.0 no activa has_potential; add_symmetric_packet resetea sol
    let mut u_seed = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_seed.add_gaussian_potential(8.0, 8.0, 0.0, 2.0, 0.0);
    assert!(!u_seed.has_potential, "v=0.0 no debe activar has_potential");
    u_seed.add_gaussian_potential(8.0, 8.0, 0.0, 2.0, 0.5);
    assert!(u_seed.has_potential);

    u_seed.inject_energy_blob(8, 8, 0, 2.5, 40.0);
    let _ = u_seed.analyze_solitons();
    u_seed.sol.count = 3;
    u_seed.add_symmetric_packet([8.0, 8.0, 0.0], 2.0, 10.0, [0.0, 0.0, 0.0], 0.0);
    assert_eq!(u_seed.soliton_count(), 0, "add_symmetric_packet (ncol=1) debe resetear sol");

    let mut u_col = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_col.set_gauge_group(2);
    u_col.sol.count = 2;
    u_col.add_symmetric_packet([8.0, 8.0, 0.0], 2.0, 10.0, [0.0, 0.0, 0.0], 0.0);
    assert_eq!(u_col.soliton_count(), 0, "add_symmetric_packet (ncol=2) debe resetear sol");

    // 4. P3-4: wasm_step_n_cap aplica pesos realistas a Kaplan (48) y WilsonDirac3d (28)
    let mut u_kap = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_kap.set_scenario_kaplan(64, 0.35, 0.1, 0.0, 0.0, false);
    let cap_kap = u_kap.wasm_step_n_cap(100_000);
    assert_eq!(cap_kap, (64_000_000usize / (64 * 48)) as u32);

    let mut u_twd = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    u_twd.set_scenario_twd(0.2, 1.0, 0.25, 0.5, true);
    let cap_twd = u_twd.wasm_step_n_cap(100_000);
    assert_eq!(cap_twd, (64_000_000usize / (512 * 28)) as u32);

    // 5. P3-1: álgebra lineal consolidada (mat_mul*, expm4_real simpléctica) y ansatz de Nambu compartido
    let a = [C::new(1.0, 2.0), C::new(-0.5, 0.25), C::new(0.0, -1.0), C::new(3.0, 0.5)];
    let b = [C::new(2.0, -1.0), C::new(0.5, 1.5), C::new(-1.0, 0.0), C::new(0.25, -2.0)];
    let mut c_out = [C::new(0.0, 0.0); 4];
    mat_mul_into(&a, &b, 2, &mut c_out);
    assert!((c_out[0] - (a[0] * b[0] + a[1] * b[2])).norm() < 1e-14);
    assert!((c_out[3] - (a[2] * b[1] + a[3] * b[3])).norm() < 1e-14);

    let rmat = [1.5, -0.5, 2.0, 0.25];
    let rcx: Vec<C> = rmat.iter().map(|&v| C::new(v, 0.0)).collect();
    let mut out_rc = [C::new(0.0, 0.0); 4];
    let mut ref_rc = [C::new(0.0, 0.0); 4];
    mat_mul_real_cx_into(&rmat, &b, 2, &mut out_rc);
    mat_mul_into(&rcx, &b, 2, &mut ref_rc);
    for (x, y) in out_rc.iter().zip(&ref_rc) {
        assert!((*x - *y).norm() < 1e-14);
    }
    let mut out_cr = [C::new(0.0, 0.0); 4];
    let mut ref_cr = [C::new(0.0, 0.0); 4];
    mat_mul_cx_real_into(&a, &rmat, 2, &mut out_cr);
    mat_mul_into(&a, &rcx, 2, &mut ref_cr);
    for (x, y) in out_cr.iter().zip(&ref_cr) {
        assert!((*x - *y).norm() < 1e-14);
    }
    let mut herm = [C::new(0.0, 0.0); 4];
    mat_mul_dag_hermitian_into(&a, &a, 2, &mut herm);
    assert!((herm[0].im).abs() < 1e-14 && (herm[1] - herm[2].conj()).norm() < 1e-14);

    // expm4_real de generador hamiltoniano J·S preserva la forma simpléctica Mᵀ J M = J
    let j_symp = [
        [0.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0, 0.0],
    ];
    let s_sym = [
        [1.2, 0.1, 0.3, -0.2],
        [0.1, 0.9, 0.05, 0.15],
        [0.3, 0.05, 1.4, -0.1],
        [-0.2, 0.15, -0.1, 0.8],
    ];
    let mut gen = [0.0f64; 16];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                gen[i * 4 + j] += j_symp[i][k] * s_sym[k][j] * 0.7;
            }
        }
    }
    let m_exp = expm4_real(&gen);
    for i in 0..4 {
        for j in 0..4 {
            let mut val = 0.0;
            for r in 0..4 {
                for c in 0..4 {
                    val += m_exp[r * 4 + i] * j_symp[r][c] * m_exp[c * 4 + j];
                }
            }
            assert!((val - j_symp[i][j]).abs() < 1e-12, "expm4_real no preservó Mᵀ J M en ({i},{j}): {val}");
        }
    }

    let (dir_near, h_near) = nambu_monopole_pair_ansatz([1.2, -0.7, 0.5], [0.0, 0.0, -2.0], [0.0, 0.0, 2.0], 16.0, 0.5);
    let norm_near = (dir_near[0] * dir_near[0] + dir_near[1] * dir_near[1] + dir_near[2] * dir_near[2]).sqrt();
    assert!((norm_near - 1.0).abs() < 1e-12 && h_near > 0.0 && h_near < 1.0);
    let (dir_far, h_far) = nambu_monopole_pair_ansatz([30.0, 0.0, 0.0], [0.0, 0.0, -2.0], [0.0, 0.0, 2.0], 16.0, 0.5);
    assert!((dir_far[2] - 1.0).abs() < 1e-12 && (h_far - 1.0).abs() < 1e-10);

    // 6. P2-12: Lanczos con reservas falibles recupera autovalor mínimo exacto (real y complejo)
    let diag = [-3.25, -1.0, 0.5, 2.0, 4.5];
    let v0 = [1.0, 0.7, -0.4, 0.2, 0.5];
    let mut ws = LanczosWorkspace::new();
    let mut eigvec = Vec::new();
    let e0 = lanczos_real_ground_into(
        5,
        &v0,
        10,
        &mut ws,
        &mut eigvec,
        |x, y| {
            for i in 0..5 {
                y[i] = diag[i] * x[i];
            }
        },
    );
    assert!((e0 - (-3.25)).abs() < 1e-10 && eigvec.len() == 5, "lanczos_real_ground_into: got {e0}");
    let (al, _be, qs) = lanczos_real_tridiag(
        &[1.0, 1.0, 1.0, 1.0, 1.0],
        5,
        |x, y| {
            for i in 0..5 {
                y[i] = diag[i] * x[i];
            }
        },
    );
    assert!(!al.is_empty() && qs.len() == al.len());
    let (alc, _bec, qsc) = lanczos_complex_tridiag(
        &[C::new(1.0, 0.0); 5],
        5,
        |x, y| {
            for i in 0..5 {
                y[i] = x[i] * diag[i];
            }
        },
    );
    assert!(!alc.is_empty() && qsc.len() == alc.len());
}
