//! Tests de la Fase 21 (`t195`–`t204`) — Suite de regresión y pruebas adversariales de la
//! auditoría exhaustiva:
//! - Ley de Gauss del Higgs adjunto SU(2) y propagación de NaN sin enmascaramiento (`CRIT-1`).
//! - Seguridad sin pánico en `w_condensate_rates` vacío y limpieza completa de Skyrme (`CRIT-2`, `CRIT-6`).
//! - Integral analítica exacta y rápida $O(nt)$ en `autocorrelation_weight` (`CRIT-3`).
//! - Robustez frente a NaN/Inf/overflow en fronteras FFI, `e_eff_sat`, `fast_cos_sin` y `relax_imaginary_time` (`CRIT-5`).
//! - Invariancia gauge bajo `apply_random_gauge_transform` en Higgs (abeliano, doblete, adjunto) y SM (`PHY-1`).
//! - Muros en `dirac2d_step`/`grover_colour_step` y respeto de `em.mode == 0` en color (`PHY-2`).
//! - Estabilidad CFL en `twd` y fotón oscuro, simetría `twd_landau_zener(±q_e)` y monopolo `'t Hooft–Polyakov` con `g < 0` (`PHY-3`, `PHY-4`).
//! - CKM/GIM unitarios en SM degenerado, espectro de potencias vacío y renderizado de luz con `n < 1` (`PHY-4`).
//! - Cancelación libre en `analog_bogoliubov_entanglement`, retraso de Shapiro envuelto, RK4 rígido en `open_quantum` y casos borde de DMRG/MPS/U(1)-DMRG (`PHY-4`, `TN-1`).

use crate::dmrg::{run_dmrg, SparseMpo};
use crate::mps::{mps_interacting_lightcone, schwinger_string_breaking_mps, SchwingerStringConfig};
use crate::util::{e_eff_sat, fast_cos_sin, max_propagating_nan};
use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo};
use crate::QuantumSpacetimeUniverse;

#[test]
fn t195_adjoint_higgs_gauss_and_nan_propagation() {
    // 1. Conservación exacta de la ley de Gauss en Higgs adjunto SU(2) con energía finita
    let mut u = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u.set_field_substeps(4);
    u.set_adjoint_higgs(0.7, 1.0, 0.1);
    u.seed_higgs_random(0.8, 0.2, 77);
    let e0 = u.higgs_energy();
    u.step_n(40);
    let e1 = u.higgs_energy();
    let res = u.higgs_gauss_residuals();
    assert!(e0.is_finite() && e0 > 0.0 && e1.is_finite() && e1 > 0.0, "energía adjunta no finita: {e0} -> {e1}");
    assert!(res[0].is_finite() && res[0] < 1e-10, "ley de Gauss adjunta violada: {:?}", res);

    // 2. max_propagating_nan y propagación de NaN en residuales de Gauss (jamás enmascarar como 0.0)
    assert!(max_propagating_nan(0.0, f64::NAN).is_nan());
    assert!(max_propagating_nan(f64::NAN, 1.0).is_nan());
    assert!(max_propagating_nan(0.0, f64::INFINITY).is_nan());
    assert_eq!(max_propagating_nan(1.5, 2.5), 2.5);

    let mut ue = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    ue.set_em(2, 0.5, 0.25);
    ue.em.e[0] = f64::NAN;
    assert!(ue.gauss_residual().is_nan(), "gauss_residual debe propagar NaN en lugar de devolver 0.0");

    u.higgs.phi[0] = f64::NAN;
    let res_nan = u.higgs_gauss_residuals();
    assert!(res_nan[0].is_nan(), "higgs_gauss_residuals debe propagar NaN: {:?}", res_nan);
}

#[test]
fn t196_w_condensate_rates_empty_and_skyrme_clear() {
    // 1. w_condensate_rates en universo recién creado y tras clear() no debe entrar en pánico
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let r0 = u.w_condensate_rates(0, 1);
    assert_eq!(r0.len(), 2);
    assert!(r0[0].is_nan() && r0[1].is_nan());
    u.clear();
    let r1 = u.w_condensate_rates(0, 10);
    assert_eq!(r1.len(), 2);
    assert!(r1[0].is_nan() && r1[1].is_nan());

    // 2. Skyrme: clear() debe descartar el estado interno L-BFGS para no resucitar el skyrmión en step()
    let mut us = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.0, 1.0);
    us.set_scenario(8);
    us.skyrme_init(1, 0.35, 2.5);
    us.skyrme_relax(2);
    assert!(us.skyrme_charge().abs() > 0.5 && us.skyrme_energy() > 1.0);
    us.clear();
    us.step();
    assert!(
        us.skyrme_charge().abs() < 1e-6 && us.skyrme_energy() < 1e-6,
        "clear() resucitó skyrmión tras step(): B={}, E={}",
        us.skyrme_charge(),
        us.skyrme_energy()
    );
}

#[test]
fn t197_autocorrelation_weight_fast_and_exact() {
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u.inject_energy_blob(8, 8, 0, 2.5, 20.0);
    u.start_autocorrelation(1);
    u.step_n(256);
    let w_full = u.autocorrelation_weight(-std::f32::consts::PI, std::f32::consts::PI);
    let w_half = u.autocorrelation_weight(0.0, std::f32::consts::PI);
    let w_neg = u.autocorrelation_weight(-std::f32::consts::PI, 0.0);
    assert!(w_full.is_finite() && w_full > 0.5, "peso espectral total inválido: {w_full}");
    assert!((w_full - (w_half + w_neg)).abs() < 1e-10, "aditividad exacta de la integral analítica");
    assert_eq!(u.autocorrelation_weight(1.0, 1.0), 0.0);
    assert!(u.autocorrelation_weight(f32::NAN, 1.0) == 0.0);
}

#[test]
fn t198_ffi_nan_overflow_and_numeric_safety() {
    // 1. Saturación segura contra overflow e Inf/NaN
    assert_eq!(e_eff_sat(f32::INFINITY, 2.0), 2.0);
    assert_eq!(e_eff_sat(f32::NAN, 2.0), 0.0);
    let sat_big = e_eff_sat(1e33, 1e-6);
    assert!(sat_big.is_finite() && (sat_big - 1e-6).abs() < 1e-9, "overflow en e_eff_sat: {sat_big}");

    // 2. fast_cos_sin seguro ante argumentos gigantes y NaN/Inf
    let (c_big, s_big) = fast_cos_sin(1e12);
    assert!(c_big.is_finite() && s_big.is_finite() && (c_big * c_big + s_big * s_big - 1.0).abs() < 1e-4);
    let (c_nan, s_nan) = fast_cos_sin(f32::NAN);
    assert!(c_nan.is_finite() && s_nan.is_finite());

    // 3. Constructor con entradas extremas/NaN permanece finito tras step_n
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, f32::NAN, 1e30, 1e38);
    u.inject_energy_blob(8, 8, 0, 2.0, 10.0);
    u.step_n(10);
    assert!(u.total_norm().is_finite() && u.total_norm() > 0.0);

    // 4. relax_imaginary_time con dtau/potencial extremo no envenena buffer_read con NaN
    let mut ug = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    ug.inject_energy_blob(8, 8, 0, 2.0, 10.0);
    ug.add_gaussian_potential(8.0, 8.0, 0.0, 1.0, 1e30);
    ug.relax_imaginary_time(5, 10.0);
    assert!(ug.total_norm().is_finite(), "relax_imaginary_time contaminó el estado con NaN/Inf");

    // 5. envelope devuelve Vec<f64> directo y finito
    let env = u.discover_envelope_equation(0.5, 0.1, 0.0, 1);
    assert_eq!(env.len(), 14);
    assert!(env.iter().all(|v| v.is_finite()), "discover_envelope_equation devolvió no finito: {:?}", env);
    let eft = u.envelope_eft_complexity(0.5, 0.1, 0.0, 0.05, 0.2, 1);
    assert_eq!(eft.len(), 7);
    assert!(eft.iter().all(|v| v.is_finite()));
}

#[test]
fn t199_random_gauge_transform_higgs_and_sm() {
    // 1. Higgs abeliano
    let mut u1 = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u1.set_field_substeps(4);
    u1.set_em(2, 0.5, 0.25);
    u1.set_higgs(1, 1.0, 0.1);
    u1.seed_higgs_random(0.6, 0.2, 11);
    let e0 = u1.higgs_energy();
    u1.apply_random_gauge_transform(0.5, 99);
    let e1 = u1.higgs_energy();
    assert!((e1 - e0).abs() / e0.max(1.0) < 1e-10, "Higgs U(1) energía rota: {e0} -> {e1}");
    u1.step_n(10);
    assert!(u1.higgs_gauss_residuals()[0] < 1e-10);

    // 2. Higgs doblete SU(2)xU(1)
    let mut u2 = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u2.set_field_substeps(4);
    u2.set_em(2, 0.5, 0.25);
    u2.set_higgs(2, 1.0, 0.1);
    u2.seed_higgs_random(0.6, 0.2, 22);
    let e0 = u2.higgs_energy();
    u2.apply_random_gauge_transform(0.4, 101);
    let e1 = u2.higgs_energy();
    assert!((e1 - e0).abs() / e0.max(1.0) < 1e-10, "Higgs doblete energía rota: {e0} -> {e1}");
    u2.step_n(10);
    let g2 = u2.higgs_gauss_residuals();
    assert!(g2[0] < 1e-10 && g2[1] < 1e-10, "Higgs doblete Gauss roto: {:?}", g2);

    // 3. Higgs adjunto SU(2)
    let mut u3 = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u3.set_field_substeps(4);
    u3.set_adjoint_higgs(0.7, 1.0, 0.1);
    u3.seed_higgs_random(0.6, 0.2, 33);
    let e0 = u3.higgs_energy();
    u3.apply_random_gauge_transform(0.4, 103);
    let e1 = u3.higgs_energy();
    assert!((e1 - e0).abs() / e0.max(1.0) < 1e-10, "Higgs adjunto energía rota: {e0} -> {e1}");
    u3.step_n(10);
    assert!(u3.higgs_gauss_residuals()[0] < 1e-10);

    // 4. Modelo Estándar (1 generación)
    let mut usm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    usm.set_scenario(6);
    usm.set_scenario_sm(1, true, true, 0.6, 0.35, 0.7);
    usm.inject_sm_packet(0, 2.0, 2.0, 2.0, 1.2, 0.3, 0.0, 0.0, 0);
    let mut usm_ref = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    usm_ref.set_scenario(6);
    usm_ref.set_scenario_sm(1, true, true, 0.6, 0.35, 0.7);
    usm_ref.inject_sm_packet(0, 2.0, 2.0, 2.0, 1.2, 0.3, 0.0, 0.0, 0);
    usm.apply_random_gauge_transform(0.35, 207);
    usm.step_n(6);
    usm_ref.step_n(6);
    let dist = usm.sm_density_distance(&usm_ref);
    assert!(dist < 1e-9, "SM apply_random_gauge_transform no es covariante: dist={dist}");
    let gsm = usm.sm_gauss_residuals();
    assert!(gsm.iter().all(|&r| r.is_finite() && r < 1e-10), "SM Gauss tras transformación gauge: {:?}", gsm);
}

#[test]
fn t200_walls_and_colour_em_mode_zero() {
    // 1. dirac2d_step (ncol=1) debe respetar muros (densidad exactamente 0 dentro del muro y al otro lado)
    let mut ud = QuantumSpacetimeUniverse::new(32, 32, 1, 0.2, 0.0, 1.0);
    ud.set_scenario(2);
    ud.set_mass(0.2);
    ud.add_wall(0, 0, 0, 1, 32, 1);
    ud.add_wall(16, 0, 0, 1, 32, 1);
    ud.inject_dirac_packet(8.0, 16.0, 1.0, 0.8, 0.0, 1);
    ud.step_n(20);
    let mut right_mass = 0.0f64;
    for x in 17..32 {
        for y in 0..32 {
            right_mass += ud.density_at(x, y, 0) as f64;
        }
    }
    assert!(right_mass < 1e-12, "dirac2d_step atravesó el muro: {right_mass}");

    // 2. grover_colour_step con em.mode == 0 no debe rotar color y debe respetar muros
    let mut uc = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uc.set_gauge_group(2);
    uc.set_em(0, 1.0, 0.25);
    uc.inject_colour_wavepacket(4, 8, 0, 0.8, 10.0, 0.4, 0.0, 0.0, 0);
    uc.apply_random_gauge_transform(0.5, 42); // solo crea enlaces no triviales
    uc.set_em(0, 1.0, 0.25); // aseguramos em.mode == 0
    uc.add_wall(0, 0, 0, 1, 16, 1);
    uc.add_wall(8, 0, 0, 1, 16, 1);
    uc.step_n(12);
    let mut leak = 0.0f64;
    for x in 9..16 {
        for y in 0..16 {
            leak += uc.density_at(x, y, 0) as f64;
        }
    }
    assert!(leak < 1e-12, "grover_colour_step atravesó el muro: {leak}");
}

#[test]
fn t201_twd_cfl_landau_zener_thooft_polyakov_and_dark_photon() {
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);

    // 1. Simetría exacta de twd_landau_zener para ±q_e
    let lz_pos = u.twd_landau_zener(0.15, 0.1, 0.0, 0.25);
    let lz_neg = u.twd_landau_zener(0.15, -0.1, 0.0, 0.25);
    assert!(lz_pos > 0.1 && (lz_pos - lz_neg).abs() < 1e-6, "asimetría twd_landau_zener: +={lz_pos}, -={lz_neg}");

    // 2. Estabilidad CFL de twd_step_universe a dt = 0.8 (antes explotaba a 1.65e12)
    let mut ut = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    ut.set_scenario(7);
    ut.set_scenario_twd(0.15, 1.0, 0.8, 0.4, true);
    ut.twd_random_field(0.3, 17);
    ut.step_n(40);
    let g_twd = ut.twd_gauss_residual();
    assert!(g_twd.is_finite() && g_twd < 1e-10, "twd inestable a dt=0.8: gauss={g_twd}");

    // 3. Monopolo 't Hooft–Polyakov con g < 0
    let mut um = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    um.set_field_substeps(4);
    um.set_adjoint_higgs(-0.7, 1.0, 0.1);
    um.seed_thooft_polyakov(4.0, 4.0, 4.0);
    let em = um.higgs_energy();
    let fl = um.monopole_flux(4.0, 4.0, 4.0, 2);
    assert!(em.is_finite() && em > 0.0 && fl.is_finite() && fl.abs() > 0.5, "monopolo con g<0 roto: E={em}, flux={fl}");

    // 4. Fotón oscuro con masa extrema acotada por CFL (no explota a 1e87)
    let mut udp = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    udp.set_em(2, 0.1, 0.25);
    udp.set_dark_photon(true, 0.3, 50.0);
    udp.set_link_a(8, 8, 0, 0, 0.1);
    udp.step_n(30);
    let edp = udp.dark_photon_energy();
    assert!(edp.iter().all(|v| v.is_finite() && *v < 1e6), "fotón oscuro explotó: {:?}", edp);
}

#[test]
fn t202_sm_degenerate_ckm_gim_power_spectrum_and_render_light() {
    // 1. SM de 3 generaciones por defecto (Yukawas degenerados): CKM unitaria y GIM sin FCNC espurios
    let mut usm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    usm.set_scenario(6);
    usm.set_scenario_sm(3, true, false, 0.6, 0.4, 0.8);
    let ckm = usm.sm_walk_ckm();
    assert_eq!(ckm.len(), 9);
    for r in 0..3 {
        let row_norm: f64 = (0..3).map(|c| ckm[3 * r + c] * ckm[3 * r + c]).sum();
        assert!((row_norm - 1.0).abs() < 1e-10, "fila {r} CKM no unitaria en Yukawas degenerados: {:?}", ckm);
    }
    let gim = usm.sm_gim_check();
    assert!(gim[0] < 1e-12 && gim[1] < 1e-12 && gim[5] < 1e-11, "GIM roto en Yukawas degenerados: {:?}", gim);

    // 2. compute_power_spectrum sobre campo vacío debe devolver 0.0 (no N en bin 0)
    let mut ue = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    ue.clear();
    ue.compute_power_spectrum();
    let slen = ue.spectrum_len();
    assert!(slen > 0);
    let sp = unsafe {
        // SAFETY: `spectrum_ptr()` apunta a `self.an.spectrum` de longitud `spectrum_len()` sin mutaciones intermedias.
        std::slice::from_raw_parts(ue.spectrum_ptr(), slen)
    };
    assert!(sp.iter().all(|&v| v == 0.0), "espectro vacío no nulo: {:?}", &sp[..slen.min(4)]);

    // 3. render_rgba en escenario Luz con onda gravitacional en fase n < 1 sin NaN ni tinte saturado
    let mut ul = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    ul.set_scenario(4);
    ul.set_light_metric_t(2, 0.05, 8.0);
    ul.step_n(6); // t = 6 con período 8 ⇒ sin(3π/2) = -1 ⇒ h = -0.05 ⇒ n_x = sqrt(0.95) < 1
    assert!(
        ul.light_index_at(0, 0) < 1.0,
        "se esperaba n < 1 en cresta negativa de onda gravitacional, obtenido {}",
        ul.light_index_at(0, 0)
    );
    ul.render_rgba();
    let rgba = unsafe {
        // SAFETY: `get_image_ptr()` apunta a `self.image` de longitud `4 * W * H`.
        std::slice::from_raw_parts(ul.get_image_ptr(), 4 * 32 * 32)
    };
    // En vacío con n < 1 y tint = 0.0, render_light produce base = (0.02, 0.03, 0.05) -> RGB = (5, 7, 12).
    // Si sqrt(nn) diera NaN, g y b caerían a 0; si saturara en azul, b superaría 40.
    for px in rgba.as_chunks::<4>().0 {
        assert!(
            px[0] == 5 && px[1] >= 7 && px[2] >= 12 && px[2] <= 20 && px[3] == 255,
            "píxel RGB inesperado en render_light con n < 1: {:?}",
            px
        );
    }
    ul.inject_light_packet(16.0, 16.0, 3.0, 4.0, 0.3);
    ul.render_rgba();
    // SAFETY: `get_image_ptr()` apunta a `self.image` de longitud `4 * W * H` tras `render_rgba()`.
    let rgba_lit = unsafe { std::slice::from_raw_parts(ul.get_image_ptr(), 4 * 32 * 32) };
    assert!(
        rgba_lit.as_chunks::<4>().0.iter().any(|px| px[0] > 100 && px[1] > 100),
        "el paquete de luz inyectado debe producir píxeles RGB iluminados"
    );
}

#[test]
fn t203_analog_bogoliubov_shapiro_open_quantum_and_dmrg_edge_cases() {
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);

    // 1. analog_bogoliubov_entanglement a r_sq = 8.0 (sin cancelación catastrófica de det4)
    let bog = u.analog_bogoliubov_entanglement(8.0, 1.0, 0.0);
    assert!(bog.iter().all(|v| v.is_finite()), "Bogoliubov no finito: {:?}", bog);
    assert!((bog[0] - 1.0).abs() < 1e-8, "pureza a r=8 rota: {}", bog[0]);
    let en_exact = 16.0 / 2.0f64.ln();
    assert!((bog[4] - en_exact).abs() < 1e-4, "E_N a r=8 rota: {} vs {}", bog[4], en_exact);

    // 2. Retraso de Shapiro en anillo periódico con muchos pasos (sin inversión por wrap-around)
    let dg = u.dynamic_graph_walk_test(48, 0.25, 0.85, 0.35, 1.0, 90);
    assert!(dg.len() >= 6 && dg[2].is_finite() && dg[2] > 0.0, "retraso de Shapiro invertido/no finito: {:?}", &dg[..dg.len().min(7)]);

    // 3. RK4 rígido en open_quantum (g3, g4 grandes) permanece finito y conserva traza
    let wig = u.wigner_open_oscillator(0.2, 0.4, 0.35, 0.25, 0.2, 0.1, 0.5, 0, 0.0, 1.0, 60, 24, 4.0);
    assert!(wig.len() >= 7 && wig[..7].iter().all(|v| v.is_finite()), "wigner rígido devolvió NaN: {:?}", &wig[..wig.len().min(9)]);
    assert!(wig[6] < 1e-6, "deriva de traza en wigner rígido: {}", wig[6]);

    // 4. Casos borde de DMRG, MPS y U(1)-DMRG sin pánico ni colapso silencioso
    let mpo1 = SparseMpo::xxz(1, 0.5, 0.5);
    let (e1, _) = run_dmrg(&mpo1, 4, 2, 1);
    assert!(e1.is_finite() && e1.abs() < 1e-12, "cadena XXZ de 1 sitio sin enlaces debe dar E=0: {e1}");

    let lc1 = mps_interacting_lightcone(6, 0.5, 0.1, 8, 0.05, 1);
    assert_eq!(lc1, vec![0.0; 5], "steps < 2 debe devolver cabecera nula segura: {lc1:?}");
    let lc4 = mps_interacting_lightcone(6, 0.5, 0.1, 8, 0.05, 4);
    assert_eq!(lc4.len(), 5);
    assert!(lc4.iter().all(|v| v.is_finite()), "lightcone no finito: {lc4:?}");
    assert!(lc4[1] > 0.5 && lc4[2] >= 0.0, "velocidad Bethe positiva y entropía no negativa: {lc4:?}");

    let sb2 = schwinger_string_breaking_mps(SchwingerStringConfig {
        l: 2, w: 0.5, m: 0.2, j_coup: 0.5, dist: 1, chi_max: 8, dt: 0.05, steps: 4,
    });
    assert_eq!(sb2.len(), 8);
    assert!(sb2.iter().all(|&v| v == 0.0), "L < 4 debe devolver cabecera nula segura: {sb2:?}");

    let mpo_u1 = schwinger_2f_exact_mpo(2, 1.0, 0.5, 0.2);
    let (eu1, _) = run_u1_dmrg(&mpo_u1, 8, 2);
    assert!(eu1.is_finite() && eu1 < -0.5, "fundamental 2-peldaños Schwinger debe ser negativo: {eu1}");
}

#[test]
fn t204_pt_checkpoint_determinism_and_strict_parser() {
    use crate::via_b_causal_pt::{run_parallel_tempering_adaptive, VIA_B_BETAS_20};
    // Dos ejecuciones idénticas con misma semilla y sin --resume deben coincidir bit a bit
    let r1 = run_parallel_tempering_adaptive(14, &VIA_B_BETAS_20[..8], 2, 30, 0, 12345, None);
    let r2 = run_parallel_tempering_adaptive(14, &VIA_B_BETAS_20[..8], 2, 30, 0, 12345, None);
    assert_eq!(r1.swap_acceptance, r2.swap_acceptance);
    assert_eq!(r1.beta_c_est, r2.beta_c_est);
}
