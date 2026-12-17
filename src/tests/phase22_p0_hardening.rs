//! Tests de la Fase 22 (`t205`–`t212`) — Suite de regresión de endurecimiento P0:
//! - Rechazo temprano en `set_scenario(6)` sin desincronizar `nc`/`scenario` y guarda de `matter_color(1)` (`P0-2`).
//! - Cero tunelación a través de muros duros de 1 celda con tope de energía `e_cap` activo en U(1) y sin EM (`P0-4`).
//! - Bloqueo de mutadores bosónicos y acoplamientos electrodébiles con el Modelo Estándar activo (`P0-6`, `P0-7`).
//! - Invariante `em.mode` / `higgs.gp = 2*em.q` y limpieza completa en `set_higgs(0)` y `set_adjoint_higgs` (`P0-5`, `P0-6`).
//! - Limpieza de `fl.active` al activar color Dirac o Yukawa y guarda de `flavour_mirror` (`P0-6`).
//! - Sanitización NaN/Inf en FFI de `higgs.rs`, wrap sin pánico en `monopole_flux` y `higgs_min_abs_near` vacío (`P0-7`).
//! - Tope de `sw.parts` (16), ahorro de buffers EM en `sw_alloc` y presupuesto `MAX_MODE_BYTES` (`P0-5`).
//! - Acotamiento seguro de `weyl_adiabatic_branch` y limpieza de `set_uniform_colour_b` (`P0-6`, `P0-8`).

use crate::QuantumSpacetimeUniverse;

#[test]
fn t258_scenario6_early_rejection_and_render_mode_guard() {
    // 1. Malla 3D > 64³ (80³ = 512_000 celdas) debe rechazar escenario 6 ANTES de mutar scenario/nc.
    let mut u = QuantumSpacetimeUniverse::new(80, 80, 80, 0.5, 0.0, 1.0);
    assert_eq!(u.scenario(), 0);
    assert_eq!(u.channels(), 6);
    u.set_scenario(6);
    let msg = u.take_message();
    assert!(!msg.is_empty(), "set_scenario(6) en 80³ debe emitir aviso de rechazo");
    assert_eq!(u.scenario(), 0, "scenario no debe mutar al rechazarse el escenario 6");
    assert_eq!(u.channels(), 6, "nc no debe cambiar a 1 al rechazarse el escenario 6");
    assert!(!u.sm.active, "sm.active debe seguir en false tras rechazo");
    // render_mode(1) (flujo) no debe entrar en pánico tras el rechazo.
    u.set_render_mode(1);
    u.render_rgba();

    // 2. Render modo 1 en escenario con nc < 4 (Weyl, nc = 2) tampoco debe entrar en pánico.
    let mut uw = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uw.set_scenario(3);
    assert_eq!(uw.channels(), 2);
    uw.set_render_mode(1);
    uw.render_rgba();
}

#[test]
fn t206_hard_wall_no_tunneling_under_energy_cap() {
    for em_mode in [0u32, 2u32] {
        let mut u = QuantumSpacetimeUniverse::new(32, 16, 1, 0.5, 0.0, 1.0);
        if em_mode == 2 {
            u.set_em(2, 0.4, 0.25);
        }
        u.set_capacity(0.5);
        // Dos muros verticales de 1 celda en x = 0 y x = 16 dividen el toro en [1..15] y [17..31].
        u.add_wall(0, 0, 0, 1, 16, 1);
        u.add_wall(16, 0, 0, 1, 16, 1);
        // Paquete muy por encima del tope e_cap = 0.5 pegado al muro x = 16 (en x = 14).
        u.inject_energy_blob(14, 8, 0, 1.5, 60.0);
        u.step_n(30);

        let mut right_energy = 0.0f64;
        for y in 0..16 {
            for x in 17..32 {
                right_energy += u.density(y * 32 + x) as f64;
            }
        }
        assert!(
            right_energy == 0.0,
            "em_mode={em_mode}: energía tuneló a través de muro duro de 1 celda bajo e_cap: {right_energy}"
        );
        assert!(u.total_norm().is_finite() && u.total_norm() > 0.0);
    }
}

#[test]
fn t207_sm_guards_against_boson_and_ew_coupling_corruption() {
    let mut u = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u.set_scenario(6);
    u.set_scenario_sm(1, true, true, 0.65, 0.35, 0.5);
    assert!(u.sm.active);
    u.seed_sm_random(0.2, 42);
    u.step_n(3);
    let g_before = u.sm_gauss_residuals();
    assert!(g_before.iter().all(|v| v.is_finite() && *v < 1e-10), "Gauss SM inicial: {g_before:?}");

    // Mutadores de bosons.rs y set_electroweak_couplings deben rechazarse limpiamente con SM activo.
    u.set_higgs_oscillation(0.2, 0.01, 7);
    assert!(!u.take_message().is_empty(), "set_higgs_oscillation debe rechazarse en SM");
    u.seed_gauge_mode(0, 1, 0.3);
    assert!(!u.take_message().is_empty(), "seed_gauge_mode debe rechazarse en SM");
    u.set_w_condensate(0.3, 1, 0.05);
    assert!(!u.take_message().is_empty(), "set_w_condensate debe rechazarse en SM");
    u.set_uniform_em_b(1, 0.05);
    assert!(!u.take_message().is_empty(), "set_uniform_em_b debe rechazarse en SM");
    u.set_electroweak_couplings(0.9, 0.6);
    assert!(!u.take_message().is_empty(), "set_electroweak_couplings debe rechazarse en SM");

    // El estado SM y su ley de Gauss deben permanecer intactos tras las llamadas rechazadas.
    u.step_n(3);
    let g_after = u.sm_gauss_residuals();
    assert!(g_after.iter().all(|v| v.is_finite() && *v < 1e-10), "Gauss SM corrompida: {g_after:?}");
}

#[test]
fn t208_higgs_em_invariants_and_full_teardown() {
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u.set_capacity(0.5);
    u.set_higgs(2, 1.0, 0.2);
    assert_eq!(u.higgs.mode, 2);
    assert_eq!(u.ncol, 2);
    assert_eq!(u.em.mode, 2);
    assert_eq!(u.e_cap, 0.0, "Higgs modo 2 debe poner e_cap = 0");

    // Apagar EM (modo != 2) con Higgs modo >= 2 debe rechazarse.
    u.set_em(0, 0.1, 0.25);
    assert!(!u.take_message().is_empty(), "set_em(0) debe rechazarse con Higgs modo 2");
    assert_eq!(u.em.mode, 2);

    // Cambiar q en modo 2 sincroniza higgs.gp = 2 * em.q.
    u.set_em(2, 0.3, 0.25);
    assert!((u.higgs.gp - 2.0 * u.em.q).abs() < 1e-12);

    // Apagar Higgs (modo 0) debe liberar buffers, volver a ncol = 1 y apagar em.mode.
    u.set_higgs(0, 0.0, 0.0);
    assert_eq!(u.higgs.mode, 0);
    assert!(u.higgs.phi.is_empty() && u.higgs.pi.is_empty());
    assert_eq!(u.ncol, 1);
    assert_eq!(u.em.mode, 0);
    assert!(!u.bos.record);

    // Higgs adjunto también debe anular e_cap.
    let mut u3 = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u3.set_capacity(0.4);
    u3.set_adjoint_higgs(0.7, 1.0, 0.1);
    assert_eq!(u3.higgs.mode, 3);
    assert_eq!(u3.e_cap, 0.0, "Higgs adjunto debe poner e_cap = 0");
}

#[test]
fn t209_flavour_state_guards_on_colour_and_yukawa() {
    // 1. Activar color Dirac tras mezcla de sabores desactiva fl.active sin corromper stride.
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u.set_scenario(2);
    u.set_flavour_mixing(&[0.1, 0.25], &[0.4], 0.0);
    assert!(u.fl.active);
    u.inject_flavour_packet(8.0, 2.0, 0.5, 0);
    u.set_dirac_colour(2);
    assert!(!u.fl.active, "set_dirac_colour(2) debe desactivar fl.active");
    u.step_n(4);
    assert!(u.total_norm().is_finite());

    // 2. Activar Yukawa tras mezcla de sabores desactiva fl.active; inject_wall_packet con fl.active se ignora.
    let mut u2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u2.set_scenario(2);
    u2.set_flavour_mixing(&[0.1, 0.25], &[0.4], 0.0);
    assert!(u2.fl.active);
    u2.inject_wall_packet(8, 8.0, 2.0, 0.3);
    assert_eq!(u2.total_norm(), 0.0, "inject_wall_packet no debe inyectar cuando fl.active está activo");
    u2.set_yukawa(1, 0.5, 1.0, 0.3);
    assert!(!u2.fl.active, "set_yukawa debe desactivar fl.active");
    u2.step_n(2);
    assert!(u2.total_norm().is_finite());
}

#[test]
fn t210_higgs_ffi_nan_inf_and_monopole_flux_hardening() {
    let mut u = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u.set_adjoint_higgs(0.7, 1.0, 0.1);
    u.seed_higgs_random(0.5, 0.1, 123);
    let e0 = u.higgs_energy();
    let g0 = u.higgs_gauss_residuals();
    assert!(e0.is_finite() && g0[0] < 1e-10);

    // Invocar los métodos FFI de higgs.rs con NaN/Inf no debe contaminar el estado ni entrar en pánico.
    assert_eq!(u.higgs_energy_in_sphere(f32::NAN, 3.0, 3.0, 2.0), 0.0);
    assert_eq!(u.higgs_energy_in_sphere(3.0, 3.0, 3.0, -1.0), 0.0);
    u.seed_higgs_random(f32::NAN, 0.1, 1);
    u.add_higgs_noise(f32::INFINITY, 2);
    u.seed_higgs_wave(0, 1, f32::NAN);
    u.imprint_higgs_vortex(f32::NAN, 3.0, 1, 1.0);
    u.pin_higgs_cells(f32::NAN, 3.0, 3.0, 1.0);
    u.pin_higgs_phase(f32::INFINITY, 3.0, 1.0);
    assert!(u.higgs_radial_profile(f32::NAN, 3.0, 3.0).is_empty());
    u.set_higgs_abs(3, 3, 3, f32::NAN);
    u.boost_higgs_region(1, 1, 4, 4, f32::NAN, 0.0);
    u.seed_thooft_polyakov(f32::NAN, 3.0, 3.0);
    u.seed_monopole_pair(f32::INFINITY, 3.0, 3.0, 2.0);
    assert_eq!(u.higgs_bogomolny_ratio(f32::NAN, 3.0, 3.0, 1.0, 2.0), 0.0);
    u.seed_vacuum_bubble(f32::NAN, 3.0, 3.0, 1.0, 0.5);

    let e1 = u.higgs_energy();
    let g1 = u.higgs_gauss_residuals();
    assert!(e1.is_finite() && (e1 - e0).abs() < 1e-12, "FFI con NaN mutó la energía: {e0} -> {e1}");
    assert!(g1[0].is_finite() && g1[0] < 1e-10, "FFI con NaN rompió ley de Gauss: {g1:?}");

    // monopole_flux con coordenadas extremas ±1e20 no debe sufrir overflow ni pánico.
    let flux = u.monopole_flux(1e20, -1e20, 1e20, 2);
    assert!(flux.is_finite(), "monopole_flux devolvió valor no finito: {flux}");
    assert_eq!(u.monopole_flux(f32::NAN, 0.0, 0.0, 2), 0.0);

    // higgs_min_abs_near con bola vacía (radio 0 fuera de sitio entero) devuelve NaN en el mínimo.
    let empty_min = u.higgs_min_abs_near(0.5, 0.5, 0.5, 0.0);
    assert_eq!(empty_min.len(), 4);
    assert!(empty_min[3].is_nan(), "bola vacía en higgs_min_abs_near debe devolver NaN: {empty_min:?}");
    let nan_min = u.higgs_min_abs_near(f32::NAN, 0.0, 0.0, 2.0);
    assert!(nan_min[3].is_nan());
}

#[test]
fn t211_spinor_parts_cap_em_lazy_alloc_and_memory_budget() {
    // 1. sw_alloc no asigna buffers EM si em.mode == 0, y sw.parts se acota a 16.
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u.set_scenario(2);
    assert!(u.sw.active);
    assert!(u.em.a.is_empty(), "sw_alloc no debe asignar buffers EM cuando em.mode == 0");
    u.set_packet_parts(true);
    for k in 0..20 {
        u.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.1 * (k as f32), 0.0, 0.0, 1, 0);
    }
    assert_eq!(u.part_count(), 16, "sw.parts debe estar acotado a un máximo de 16 paquetes");

    // 2. Presupuesto MAX_MODE_BYTES: SU(3) en 128³ (~2.9 GiB > 2 GiB nativo) debe rechazarse sin mutar ncol.
    let mut big = QuantumSpacetimeUniverse::new(128, 128, 128, 0.5, 0.0, 1.0);
    assert_eq!(big.gauge_group(), 1);
    big.set_gauge_group(3);
    assert_eq!(big.gauge_group(), 1, "set_gauge_group(3) en 128³ debe rechazarse por presupuesto de memoria");
    assert!(!big.take_message().is_empty(), "El rechazo por presupuesto de memoria debe informar al usuario");
}

#[test]
fn t212_weyl_adiabatic_branch_bounds_and_colour_b_cleanup() {
    // 1. weyl_adiabatic_branch con rango enorme en malla pequeña termina rápido y finito;
    //    con NaN o malla grande (2N > 1024) devuelve vacío sin OOM.
    let mut u = QuantumSpacetimeUniverse::new(4, 4, 1, 0.0, 0.0, 1.0);
    u.set_scenario(3);
    let br = u.weyl_adiabatic_branch(-1e6, 1e6, 0.5, 0.0);
    assert!(!br.is_empty() && br.iter().all(|v| v.is_finite()));
    let br_nan = u.weyl_adiabatic_branch(f32::NAN, 1.0, 0.1, 0.0);
    assert!(br_nan.is_empty());

    let mut u_big = QuantumSpacetimeUniverse::new(32, 32, 1, 0.0, 0.0, 1.0);
    u_big.set_scenario(3);
    assert!(u_big.weyl_adiabatic_branch(0.0, 1.0, 0.2, 0.0).is_empty());

    // 2. set_uniform_colour_b libera buffers de Higgs previos y anula e_cap.
    let mut u3 = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u3.set_higgs(2, 1.0, 0.1);
    u3.set_capacity(0.5);
    u3.set_uniform_colour_b(1, 0.05);
    assert!(u3.higgs.phi.is_empty() && u3.higgs.mode == 0);
    assert_eq!(u3.e_cap, 0.0);
    assert!(u3.charged_gluon_energy().is_finite());
}

#[test]
fn t230_p0_kaplan_bare_and_twd_unitary_eigen_alignment() {
    use rustfft::num_complex::Complex;

    // 1. set_scenario_bare(5) debe dejar Kaplan inicializado sin panic en step() ni kaplan_spectrum()
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u.set_scenario_bare(5);
    u.step();
    let spec = u.kaplan_spectrum(1.0);
    assert!(!spec.is_empty() && spec.iter().all(|v| v.is_finite()), "kaplan_spectrum tras set_scenario_bare(5) inválido");

    // 2. twd::unitary_eigen mantiene emparejamiento exacto autovalor-autovector en espectros degenerados
    //    y devuelve vectores vacíos limpios ante entradas malformadas o no finitas.
    let d = 4usize;
    let e_m = Complex::from_polar(1.0, 0.5); // -arg = -0.5
    let e_p = Complex::from_polar(1.0, -0.5); // -arg = +0.5
    let mut u_mat = vec![Complex::new(0.0, 0.0); d * d];
    u_mat[0] = e_m;
    u_mat[5] = e_m;
    u_mat[10] = e_p;
    u_mat[15] = e_p;
    let (eps, vecs) = crate::twd::unitary_eigen(u_mat.clone(), d);
    assert_eq!(eps.len(), d);
    assert_eq!(vecs.len(), d);
    for k in 0..d {
        let lam = Complex::from_polar(1.0, -eps[k]);
        let mut err = 0.0f64;
        for r in 0..d {
            let mut uv = Complex::new(0.0, 0.0);
            for c in 0..d {
                uv += u_mat[r * d + c] * vecs[k][c];
            }
            err += (uv - lam * vecs[k][r]).norm_sqr();
        }
        assert!(err.sqrt() < 1e-12, "autovector desalineado en k={k}: err={}", err.sqrt());
        for j in 0..d {
            let dot: Complex<f64> = vecs[k].iter().zip(&vecs[j]).map(|(a, b)| a.conj() * b).sum();
            let want = if k == j { 1.0 } else { 0.0 };
            assert!((dot - Complex::new(want, 0.0)).norm() < 1e-12, "base no ortonormal ({k},{j}): {dot}");
        }
    }
    let (bad_e, bad_v) = crate::twd::unitary_eigen(vec![Complex::new(f64::NAN, 0.0); 4], 2);
    assert!(bad_e.is_empty() && bad_v.is_empty());
}

#[test]
fn t231_p0_dmrg_u1mpo_validation_par_map_and_parallel_io() {
    use rustfft::num_complex::Complex;
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step, U1Cmps, U1Mpo, U1MpoSite, U1MpoTerm,
    };

    // 1. schwinger_2f_exact_mpo protege contra overflow de 2*n_rungs y parámetros no finitos
    assert!(schwinger_2f_exact_mpo(usize::MAX, 1.0, 0.5, 0.2).sites.is_empty());
    assert!(schwinger_2f_exact_mpo(4, f64::NAN, 0.5, 0.2).sites.is_empty());

    // 2. run_u1_dmrg y tdvp_2site_step rechazan U1Mpo malformado sin panic
    let bad_mpo = U1Mpo {
        sites: vec![
            U1MpoSite {
                dl: 1,
                dr: 2,
                terms: vec![U1MpoTerm { l: 0, r: 99, op: [[1.0, 0.0], [0.0, 1.0]], c: 1.0 }],
            },
            U1MpoSite { dl: 2, dr: 1, terms: vec![] },
        ],
    };
    let (e_bad, _) = run_u1_dmrg(&bad_mpo, 8, 2);
    assert!(e_bad.is_nan(), "run_u1_dmrg debe devolver NaN ante U1Mpo malformado, obtuvo {e_bad}");

    let mut cmps = U1Cmps {
        l: 2,
        q_bonds: vec![vec![0], vec![1], vec![0]],
        tensors: vec![vec![Complex::new(1.0, 0.0); 2]; 2],
        center_s: vec![1.0],
        bond_s: vec![vec![1.0]; 3],
    };
    let mut le = vec![vec![Complex::new(1.0, 0.0)]; 3];
    let mut re = vec![vec![Complex::new(1.0, 0.0)]; 3];
    assert!(
        !tdvp_2site_step(&mut cmps, &bad_mpo, &mut le, &mut re, 0.1, 8),
        "tdvp_2site_step debe devolver false ante U1Mpo malformado",
    );

    // 3. par_map_indexed propaga panics de hilos trabajadores en vez de descartar resultados
    let caught = std::panic::catch_unwind(|| {
        let items = [0usize, 1, 2, 3, 4, 5, 6, 7];
        crate::util::par_map_indexed(&items, |i, _| {
            if i == 3 {
                panic!("synthetic worker panic for P0 test");
            }
            i * 2
        })
    });
    assert!(caught.is_err(), "par_map_indexed debe propagar panics en vez de truncar la salida");

    // 4. write_research_file_in_dir soporta creación paralela de subdirectorios en temp_dir sin carrera AlreadyExists
    let base_tmp = std::env::temp_dir().join(format!("qca_p0_par_io_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base_tmp);
    let _guard = crate::tests::common::TempPathGuard(base_tmp.clone());
    let jobs: Vec<usize> = (0..8).collect();
    let errs: Vec<bool> = crate::util::par_map_indexed(&jobs, |i, _| {
        let rel = format!("sub/f_{i}.txt");
        crate::research_io::write_research_file_in_dir(&base_tmp, &rel, "ok\n").is_err()
    });
    assert!(errs.iter().all(|&e| !e), "write_research_file_in_dir falló en carrera paralela: {errs:?}");
}

#[test]
fn t215_p0_audit_parser_wasm_cap_monopole_sm_cfl_and_nan() {
    use crate::linalg::lanczos_real_ground;
    use crate::research_io::{integrated_autocorr_time, lin_fit_r2, susceptibility_cv_binder};
    use crate::via_b_causal_pt::parse_pt_checkpoint_json;
    use crate::via_c_schwinger2f::run_via_c_continuum_and_scaling_ex;

    // 1. H-01: Parser JSON RFC 8259 estricto y O(N) en `parse_pt_checkpoint_json`
    let valid_min = r#"{"n_elem":2,"matter_mode":0,"note":"ok \uD83D\uDE00","betas":[-0.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
    assert!(
        parse_pt_checkpoint_json(valid_min, 2, 0, 2).is_some(),
        "JSON válido con par subrogado UTF-16 debe aceptarse"
    );
    // Clave duplicada ofuscada mediante \u005f ('_')
    let dup_escaped = r#"{"n_elem":2,"n\u005felem":99,"matter_mode":0,"betas":[-0.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
    assert!(parse_pt_checkpoint_json(dup_escaped, 2, 0, 2).is_none());
    // Escape ilegal (\x), surrogate desapareado (\uD800), carácter de control sin escapar (\x01)
    let bad_esc = r#"{"n_elem":2,"matter_mode":0,"x":"\x41","betas":[-0.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
    assert!(parse_pt_checkpoint_json(bad_esc, 2, 0, 2).is_none());
    let lone_surr = r#"{"n_elem":2,"matter_mode":0,"x":"\uD800","betas":[-0.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
    assert!(parse_pt_checkpoint_json(lone_surr, 2, 0, 2).is_none());
    let ctrl_char = "{\"n_elem\":2,\"matter_mode\":0,\"x\":\"a\x01b\",\"betas\":[-0.1,0.2],\"perms\":[[0,1],[1,0]],\"spins\":[[1,-1],[-1,1]]}";
    assert!(parse_pt_checkpoint_json(ctrl_char, 2, 0, 2).is_none());
    // Números no-RFC-8259 (002, .5, 1.), falta de coma, NBSP (U+00A0) y 1i64 << 32 en perms
    for bad in [
        r#"{"n_elem":002,"matter_mode":0,"betas":[-0.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#,
        r#"{"n_elem":2,"matter_mode":0,"betas":[-.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#,
        r#"{"n_elem":2,"matter_mode":0,"betas":[-0.1,1.],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#,
        r#"{"n_elem":2 "matter_mode":0,"betas":[-0.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#,
        "{\"n_elem\":\u{00A0}2,\"matter_mode\":0,\"betas\":[-0.1,0.2],\"perms\":[[0,1],[1,0]],\"spins\":[[1,-1],[-1,1]]}",
        r#"{"n_elem":2,"matter_mode":0,"betas":[-0.1,0.2],"perms":[[4294967296,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#,
    ] {
        assert!(parse_pt_checkpoint_json(bad, 2, 0, 2).is_none(), "debe rechazar JSON inválido: {bad}");
    }
    // Resistencia a DoS O(K^2): 5 000 claves deben rechazarse casi instantáneamente (cuota MAX_JSON_KEYS)
    let mut dos = String::from("{");
    for k in 0..5000 {
        if k > 0 {
            dos.push(',');
        }
        dos.push_str(&format!("\"k{k}\":0"));
    }
    dos.push('}');
    let t_dos = std::time::Instant::now();
    assert!(parse_pt_checkpoint_json(&dos, 2, 0, 2).is_none());
    assert!(t_dos.elapsed().as_millis() < 200, "parser JSON demasiado lento ante 5k claves");
    // Compatibilidad con checkpoint real del repositorio (sin omisión silenciosa)
    let real_ckpt = std::fs::read_to_string("datos_investigacion/checkpoints/via_b_N20_m0.json")
        .expect("checkpoint real datos_investigacion/checkpoints/via_b_N20_m0.json debe existir");
    assert!(
        parse_pt_checkpoint_json(&real_ckpt, 20, 0, 20).is_some(),
        "checkpoint real via_b_N20_m0.json debe parsear correctamente"
    );

    // 2. H-02 & H-03: Presupuesto `wasm_step_n_cap` acotado por motor y liberación previa en `set_scenario_core`
    let mut u2d = QuantumSpacetimeUniverse::new(256, 256, 1, 0.5, 0.1, 1.0);
    assert!(u2d.wasm_step_n_cap(u32::MAX) <= 1024);
    assert_eq!(u2d.wasm_step_n_cap(64), 64);
    u2d.set_scenario(4); // Light: libera búferes Grover antes de asignar Light
    assert!(u2d.buffer_read.is_empty() && u2d.buffer_write.is_empty() && u2d.e_eff.is_empty());
    u2d.set_scenario(5); // Kaplan
    assert!(u2d.buffer_read.is_empty() && u2d.buffer_write.is_empty() && u2d.e_eff.is_empty());

    let mut u3d = QuantumSpacetimeUniverse::new(32, 32, 32, 0.5, 0.1, 1.0);
    u3d.set_scenario(2); // Spinor 3D
    assert!(u3d.buffer_write.is_empty() && u3d.e_eff.is_empty());
    assert_eq!(u3d.wasm_step_n_cap(256), 256);
    assert!(u3d.wasm_step_n_cap(u32::MAX) <= 1024);
    u3d.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8);
    assert!(u3d.wasm_step_n_cap(u32::MAX) <= 300);

    // 3. H-05: `monopole_flux` en Higgs abeliano NO multiplica dos veces por q
    for &q in &[0.1f32, 0.25f32] {
        let mut uh = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.1, 1.0);
        uh.set_em(2, q, 0.25);
        uh.set_higgs(1, 1.0, 0.002);
        uh.add_monopole_pair(8, 8, 5, 6);
        let f_pos = uh.monopole_flux(8.0, 8.0, 5.0, 2);
        let f_neg = uh.monopole_flux(8.0, 8.0, 11.0, 2);
        assert!(
            (f_pos.abs() - 1.0).abs() < 1e-6 && (f_neg.abs() - 1.0).abs() < 1e-6 && f_pos * f_neg < 0.0,
            "monopole_flux abeliano con q={q} debe valer ±1.0 (no ±q): f_pos={f_pos}, f_neg={f_neg}"
        );
    }

    // 4. H-06: `set_scenario_sm` refuerza CFL ante acoplamientos extremos (g = g' = 10.0)
    let mut usm = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.1, 1.0);
    usm.set_scenario_sm(1, false, false, 10.0, 10.0, 0.8);
    assert!(usm.field_substeps() >= 3, "g=g'=10 requiere substeps >= 3 para CFL");
    usm.perturb_sm_higgs(0.05, 42);
    usm.sm_store_gauss_reference();
    usm.step_n(20);
    let h_en = usm.higgs_energy();
    let gs = usm.sm_gauss_residuals();
    assert!(
        h_en.is_finite()
            && h_en < 1.0e6
            && gs.len() == 3
            && gs[1].is_finite()
            && gs[1] < 1e-9
            && gs[2].is_finite()
            && gs[2] < 1e-9,
        "SM con g=g'=10 debe mantenerse estable y conservar Gauss SU(2)/U(1): h_en={h_en}, gs={gs:?}"
    );

    // 5. H-13: Propagación de NaN y resistencia a overflow en Lanczos y research_io/util
    let v0 = vec![1.0, 0.0, 0.0, 0.0];
    let (e_nan0, vec_nan0) = lanczos_real_ground(4, &v0, 6, |_, y| y.fill(f64::NAN));
    assert!(e_nan0.is_nan() && vec_nan0.iter().all(|v| v.is_nan()), "lanczos j=0 NaN no debe devolver 0.0");
    let mut call_idx = 0usize;
    let (e_nan1, _) = lanczos_real_ground(4, &v0, 6, |x, y| {
        call_idx += 1;
        if call_idx == 1 {
            y[0] = x[0];
            y[1] = 0.5 * x[0];
        } else {
            y.fill(f64::INFINITY);
        }
    });
    assert!(e_nan1.is_nan(), "lanczos con overflow en j>0 debe devolver NaN");

    // Serie AR(1) escalada por 1e200 (n >= 256 -> ruta FFT): invariante de escala, nunca 0.5 por overflow
    let mut rng = crate::rng::SplitMix64::new(12345);
    let mut ar = Vec::with_capacity(512);
    let mut x = 0.0f64;
    for _ in 0..512 {
        x = 0.92 * x + rng.gauss();
        ar.push(x);
    }
    let ar_huge: Vec<f64> = ar.iter().map(|&v| v * 1.0e200).collect();
    let tau_base = integrated_autocorr_time(&ar);
    let tau_huge = integrated_autocorr_time(&ar_huge);
    assert!(
        tau_base > 3.0 && (tau_huge - tau_base).abs() < 1e-6,
        "integrated_autocorr_time FFT debe ser invariante de escala: base={tau_base}, huge={tau_huge}"
    );
    // Binder en serie bimodal escalada por 1e100 no debe desbordar d^4
    let bimodal: Vec<f64> = (0..64).map(|i| if i % 2 == 0 { -1.0e100 } else { 1.0e100 }).collect();
    let (_, _, binder_huge) = susceptibility_cv_binder(&bimodal, 1.0, 20);
    assert!(
        (binder_huge - 2.0 / 3.0).abs() < 1e-12,
        "Binder debe permanecer exacto (2/3) con escala 1e100: {binder_huge}"
    );
    let (a_of, b_of, r2_of) = lin_fit_r2(&[1.0e307, 2.0e307, 3.0e307], &[2.0e307, 4.0e307, 6.0e307]);
    assert!(a_of.is_finite() && (b_of - 2.0).abs() < 1e-9 && (r2_of - 1.0).abs() < 1e-9, "lin_fit_r2 escalado: {a_of}, {b_of}, {r2_of}");
    let (ua, ub) = crate::util::fit_linear(&[1.0e307, 2.0e307, 3.0e307], &[2.0e307, 4.0e307, 6.0e307]);
    assert!(ua.is_finite() && (ub - 2.0).abs() < 1e-9, "util::fit_linear escalado: {ua}, {ub}");

    // 6. H-04: Ruta acotada wasm32 (`include_nr10 = false`) usa N_r = [4, 6, 8] manteniendo contrato y física
    let out_w = run_via_c_continuum_and_scaling_ex(false, false, 32);
    assert_eq!(out_w.len(), 14 + 15 + 4 * 5);
    assert_eq!(out_w[14] as usize, 4);
    assert_eq!(out_w[19] as usize, 6);
    assert_eq!(out_w[24] as usize, 8);
    let v4 = 0.5 * (out_w[16] + out_w[17]);
    let v6 = 0.5 * (out_w[21] + out_w[22]);
    let v8 = 0.5 * (out_w[26] + out_w[27]);
    assert!(
        v8 > v6 && v6 > v4 && out_w[18] < 1e-2 && out_w[23] < 1e-2 && out_w[28] < 1e-3,
        "trayectoria wasm32 N_r=[4,6,8] debe ser monótona y confinante: v=({v4},{v6},{v8}), mis=({},{},{})",
        out_w[18], out_w[23], out_w[28]
    );
    assert!(
        (out_w[1] - out_w[0]).abs() < 0.06,
        "v_inf_lin en N_r=[4,6,8] debe converger cerca de sqrt(vA*vB)={}: v_inf={}",
        out_w[0], out_w[1]
    );
}

#[test]
fn t246_p0_krylov_invariant_and_spinor_gravity_step_n() {
    use crate::via_c_schwinger2f::krylov_expm_complex;
    use rustfft::num_complex::Complex;

    // 1. P0-3: Subespacio invariante exacto (b < 1e-12 o m == n) NO debe disparar subdivisión recursiva 127x
    let v_eig = vec![
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 0.0),
        Complex::new(0.0, 0.0),
        Complex::new(0.0, 0.0),
        Complex::new(0.0, 0.0),
        Complex::new(0.0, 0.0),
    ];
    let mut mv_eig = 0usize;
    let tau = 0.75f64;
    let out_eig = krylov_expm_complex(&v_eig, tau, 10, |x, y| {
        mv_eig += 1;
        for (k, (xi, yi)) in x.iter().zip(y.iter_mut()).enumerate() {
            *yi = *xi * (k as f64 + 1.5);
        }
    });
    assert_eq!(
        mv_eig, 1,
        "Un autoestado exacto (b=0) debe requerir exactamente 1 matvec, no 127: mv_eig={mv_eig}"
    );
    let expected0 = Complex::new((-1.5 * tau).cos(), (-1.5 * tau).sin());
    assert!(
        (out_eig[0] - expected0).norm() < 1e-13,
        "exp(-i*1.5*tau) inexacto: got={:?}, expected={:?}",
        out_eig[0],
        expected0
    );

    // Subespacio completo m == n = 4 (Hamiltoniano hermítico tridiagonal acoplado)
    let v4 = vec![
        Complex::new(0.5, 0.25),
        Complex::new(-0.3, 0.4),
        Complex::new(0.1, -0.6),
        Complex::new(0.2, 0.1),
    ];
    let mut mv_fwd = 0usize;
    let h4 = |x: &[Complex<f64>], y: &mut [Complex<f64>]| {
        let diag = [0.4, -0.7, 1.1, 0.2];
        let off = [Complex::new(0.3, 0.2), Complex::new(-0.25, 0.15), Complex::new(0.5, -0.1)];
        for i in 0..4 {
            let mut acc = x[i] * diag[i];
            if i > 0 {
                acc += x[i - 1] * off[i - 1].conj();
            }
            if i + 1 < 4 {
                acc += x[i + 1] * off[i];
            }
            y[i] = acc;
        }
    };
    let fwd = krylov_expm_complex(&v4, 1.3, 10, |x, y| {
        mv_fwd += 1;
        h4(x, y);
    });
    assert!(
        mv_fwd <= 4,
        "Dimensión n=4 (m==n) debe resolver en <= 4 matvecs, no 127*4: mv_fwd={mv_fwd}"
    );
    let mut mv_bwd = 0usize;
    let back = krylov_expm_complex(&fwd, -1.3, 10, |x, y| {
        mv_bwd += 1;
        h4(x, y);
    });
    assert!(mv_bwd <= 4, "Paso inverso n=4 debe resolver en <= 4 matvecs: mv_bwd={mv_bwd}");
    let rev_err = v4.iter().zip(&back).map(|(a, b)| (*a - *b).norm()).fold(0.0f64, f64::max);
    assert!(rev_err < 1e-12, "Reversibilidad unitaria Krylov n=4 rota: err={rev_err}");

    // 2. P0-4 (invariante defensivo): `set_gravity` rechaza `scenario >= 2`, y si `grav.mode != 0`
    //    se activa internamente con `sw.active`, `step_n(k)` coincide con k × `step()` y usa `sw_density`.
    let mut u_guard = QuantumSpacetimeUniverse::new(12, 12, 12, 0.2, 0.0, 1.0);
    u_guard.set_scenario(2);
    u_guard.set_gravity(1, 0.05);
    assert_eq!(u_guard.gravity_mode(), 0, "set_gravity debe rechazar scenario >= 2 en API pública");
    assert!(!u_guard.take_message().is_empty());

    for &grav_mode in &[1u32, 2u32] {
        let mut u_step = QuantumSpacetimeUniverse::new(16, 16, 16, 0.2, 0.0, 1.0);
        let mut u_batch = QuantumSpacetimeUniverse::new(16, 16, 16, 0.2, 0.0, 1.0);
        for u in [&mut u_step, &mut u_batch] {
            u.set_scenario(2);
            u.set_mass(0.2);
            u.inject_dirac_packet_3d(6.0, 8.0, 8.0, 2.0, 0.45, 0.0, 0.0, 1, 0);
            u.grav.mode = grav_mode;
            u.grav.gamma = 0.05;
            u.grav.gamma0 = 0.05;
            u.poisson_solve(crate::gravity::PoissonSource::Matter, false);
            if grav_mode == 2 {
                u.grav.phi_prev.copy_from_slice(&u.grav.phi);
            }
        }
        let phi_t0 = u_batch.grav.phi.clone();
        for _ in 0..8 {
            u_step.step();
        }
        u_batch.step_n(8);
        assert_eq!(u_step.grav.phi.len(), u_batch.grav.phi.len());
        let max_phi_diff = u_step
            .grav
            .phi
            .iter()
            .zip(&u_batch.grav.phi)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_phi_diff < 1e-6,
            "step_n(8) difiere de 8×step() en Espinor 3D con grav_mode={grav_mode}: max_phi_diff={max_phi_diff}"
        );
        let phi_moved = u_batch
            .grav
            .phi
            .iter()
            .zip(&phi_t0)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            phi_moved > 1e-4,
            "Φ gravitatorio debe evolucionar durante step_n(8) con grav_mode={grav_mode}: phi_moved={phi_moved}"
        );
    }

    // También en modo partículas distinguibles (`set_packet_parts(true)`): `gravity_after_step` usa `sw_density`
    let mut ud_step = QuantumSpacetimeUniverse::new(12, 12, 12, 0.2, 0.0, 1.0);
    let mut ud_batch = QuantumSpacetimeUniverse::new(12, 12, 12, 0.2, 0.0, 1.0);
    for u in [&mut ud_step, &mut ud_batch] {
        u.set_scenario(2);
        u.set_mass(0.2);
        u.set_packet_parts(true);
        u.inject_dirac_packet_3d(4.0, 6.0, 6.0, 1.8, 0.4, 0.0, 0.0, 1, 0);
        u.inject_dirac_packet_3d(8.0, 6.0, 6.0, 1.8, -0.4, 0.0, 0.0, 1, 0);
        u.grav.mode = 1;
        u.grav.gamma = 0.05;
        u.poisson_solve(crate::gravity::PoissonSource::Matter, false);
    }
    let phi_d0 = ud_batch.grav.phi.clone();
    for _ in 0..6 {
        ud_step.step();
    }
    ud_batch.step_n(6);
    let max_dist_diff = ud_step
        .grav
        .phi
        .iter()
        .zip(&ud_batch.grav.phi)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let dist_moved = ud_batch
        .grav
        .phi
        .iter()
        .zip(&phi_d0)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_dist_diff < 1e-6 && dist_moved > 1e-4,
        "step_n(6) con sw.distinct debe coincidir con 6×step() y evolucionar Φ: diff={max_dist_diff}, moved={dist_moved}"
    );
}

#[test]
fn t270_p0_audit_round4_via_b_via_c_and_step_n() {
    use rustfft::num_complex::Complex;
    use crate::via_b_causal_pt::{
        pack_via_b_adaptive_fss, pt_nan_result, run_via_b_multichain_rhat,
    };
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step, U1Cmps,
    };

    // 1. pack_via_b_adaptive_fss no hace panic OOB si una corrida PT falló (replicas vacío, beta_zero_idx = 4)
    let failed_run = pt_nan_result(28, 1, 4, 0);
    let packed = pack_via_b_adaptive_fss(&[failed_run], &[]);
    assert_eq!(packed.len(), 2 + 8);
    assert_eq!(packed[0], 0.0);
    assert_eq!(packed[1], 1.0);
    assert_eq!(packed[2], 28.0);
    assert_eq!(packed[3], 1.0);
    assert!(packed[8].is_nan() && packed[9].is_nan(), "dmm_b0 y dmm_b0_err deben ser NaN sin panic OOB");

    // 2. run_via_b_multichain_rhat propaga NaN explícitamente si m_scalar no es finito
    let rhat_nan = run_via_b_multichain_rhat(16, 1, f64::NAN, 120, 2, 0x2606_B001);
    assert_eq!(rhat_nan.len(), 10);
    assert!(
        rhat_nan[3..].iter().all(|v| v.is_nan()),
        "run_via_b_multichain_rhat con m_scalar=NaN debe propagar NaN: {rhat_nan:?}"
    );

    // 3. tdvp_2site_step devuelve true en un estado válido y false ante tensor no finito o sector U(1) vacío
    let mpo = schwinger_2f_exact_mpo(2, 1.0, 0.5, 0.5);
    let (_, gs) = run_u1_dmrg(&mpo, 8, 3);
    let mut gs_ok = U1Cmps::from_real(&gs);
    let l = gs_ok.l;
    let build_envs = |mps: &U1Cmps| {
        let mut l_env = vec![Vec::new(); l + 1];
        let mut r_env = vec![Vec::new(); l + 1];
        l_env[0] = vec![Complex::new(1.0, 0.0)];
        r_env[l] = vec![Complex::new(1.0, 0.0)];
        for i in (0..l).rev() {
            let dli = mps.q_bonds[i].len();
            let dri = mps.q_bonds[i + 1].len();
            let w = &mpo.sites[i];
            let mut rn = vec![Complex::new(0.0, 0.0); dli * w.dl * dli];
            let rnext = &r_env[i + 1];
            let a = &mps.tensors[i];
            for t in &w.terms {
                for s2 in 0..2 {
                    for s1 in 0..2 {
                        let c = t.c * t.op[s2][s1];
                        if c == 0.0 {
                            continue;
                        }
                        for al in 0..dli {
                            for bl in 0..dli {
                                let mut sum = Complex::new(0.0, 0.0);
                                for ar in 0..dri {
                                    let av = a[(s2 * dli + al) * dri + ar].conj();
                                    for br in 0..dri {
                                        sum += av * rnext[(ar * w.dr + t.r) * dri + br] * a[(s1 * dli + bl) * dri + br];
                                    }
                                }
                                rn[(al * w.dl + t.l) * dli + bl] += sum * c;
                            }
                        }
                    }
                }
            }
            r_env[i] = rn;
        }
        (l_env, r_env)
    };
    let (mut le_ok, mut re_ok) = build_envs(&gs_ok);
    assert!(
        tdvp_2site_step(&mut gs_ok, &mpo, &mut le_ok, &mut re_ok, 0.1, 8),
        "tdvp_2site_step debe devolver true en estado válido"
    );

    let mut gs_nan = U1Cmps::from_real(&gs);
    gs_nan.tensors[0][0] = Complex::new(f64::NAN, 0.0);
    let (mut le_nan, mut re_nan) = build_envs(&gs_ok);
    assert!(
        !tdvp_2site_step(&mut gs_nan, &mpo, &mut le_nan, &mut re_nan, 0.1, 8),
        "tdvp_2site_step debe devolver false si Krylov recibe o genera NaN"
    );

    let mut gs_empty_sector = U1Cmps::from_real(&gs);
    gs_empty_sector.q_bonds[2] = vec![999];
    let (mut le_es, mut re_es) = build_envs(&gs_ok);
    assert!(
        !tdvp_2site_step(&mut gs_empty_sector, &mpo, &mut le_es, &mut re_es, 0.1, 8),
        "tdvp_2site_step debe devolver false si el sector de carga U(1) es vacío (n_val == 0)"
    );

    // 4. step_n devuelve el número real de pasos ejecutados
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    assert_eq!(u.step_n(0), 0);
    assert_eq!(u.step_n(7), 7);
    assert_eq!(u.time_step(), 7);
}

#[test]
fn t252_p0_copy_em_from_after_scenario_switch_no_panic() {
    // 1. EM estático (mode = 1) -> cambio a Dirac 2D -> copy_em_from no debe entrar en pánico
    let mut a = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    let mut b = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    a.set_em(1, 0.2, 0.25);
    a.set_uniform_magnetic_field(1);
    a.set_scenario(2);
    assert!(a.em.rho_ext.is_empty(), "EM estático no debe reservar búferes dinámicos");
    b.copy_em_from(&a);
    assert_eq!(b.em.a, a.em.a);

    // 2. EM dinámico (mode = 2) -> cambio a Dirac 3D (escenario 2) -> reset_scenario_subsystems preserva longitudes y copy_em_from no hace pánico
    let mut c = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    let mut d = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    c.set_em(2, 0.2, 0.25);
    c.set_scenario(2);
    assert_eq!(c.em.rho_ext.len(), c.n);
    assert_eq!(c.em.j_ext.len(), c.dim * c.n);
    assert_eq!(c.em.absorb.len(), c.n);
    d.copy_em_from(&c);
    assert_eq!(d.em.a.len(), c.dim * c.n);

    // 3. Defensa explícita en copy_em_from ante búferes auxiliares recortados en EM dinámico
    c.em.rho_ext.clear();
    c.em.j_ext.clear();
    c.em.absorb.clear();
    d.copy_em_from(&c);
    assert_eq!(d.em.rho_ext.len(), d.n);
    assert!(d.em.rho_ext.iter().all(|&v| v == 0.0));
}

#[test]
fn t253_p0_subnormal_scale_invariance_linalg_stats_and_mps() {
    use crate::linalg::{
        hermitian_eig, jacobi_symmetric, lanczos_real_ground_into, orthonormalize_columns, qr_complex_thin,
        qr_real_thin, LanczosWorkspace,
    };
    use crate::research_io::{gelman_rubin_rhat, integrated_autocorr_time, susceptibility_cv_binder};
    use crate::util::fit_linear_r2;
    use crate::via_c_schwinger2f::{
        krylov_expm_complex, run_u1_dmrg, schwinger_2f_exact_mpo, U1Cmps,
    };
    use rustfft::num_complex::Complex;

    let sub = 1e-315_f64;
    assert!(sub > 0.0 && sub.is_subnormal(), "1e-315 debe ser subnormal en f64");

    // 1. Lanczos real en autovector casi exacto con componente subnormal
    let mut ws = LanczosWorkspace::new();
    let mut out = Vec::new();
    let e0 = lanczos_real_ground_into(2, &[1.0, sub], 4, &mut ws, &mut out, |v, w| {
        w[0] = v[0];
        w[1] = 2.0 * v[1];
    });
    assert!(e0.is_finite() && (e0 - 1.0).abs() < 1e-12, "e0={e0}");
    assert!(out.iter().all(|v| v.is_finite()) && (out[0].abs() - 1.0).abs() < 1e-12);

    // 2. Krylov complejo en vector con entrada subnormal y vector puramente subnormal
    let v_sub = [Complex::new(1.0, 0.0), Complex::new(sub, 0.0)];
    let ev1 = krylov_expm_complex(&v_sub, 0.25, 4, |v, w| {
        w[0] = v[0];
        w[1] = v[1] * 2.0;
    });
    assert!(ev1.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!((ev1[0] - Complex::from_polar(1.0, -0.25)).norm() < 1e-10);

    let v_pure_sub = [Complex::new(0.0, 0.0), Complex::new(sub, 0.0)];
    let ev2 = krylov_expm_complex(&v_pure_sub, 0.25, 4, |v, w| {
        w[0] = v[0];
        w[1] = v[1] * 2.0;
    });
    assert!(ev2.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!((ev2[1].norm() - sub).abs() <= 1e-320);

    // 3. jacobi_symmetric y hermitian_eig con acoplamiento subnormal en matriz de escala O(1)
    let a_sym = vec![1.0, 0.0, 0.0, 0.0, 1.0, sub, 0.0, sub, 1.0];
    let (ev_s, vecs_s) = jacobi_symmetric(&a_sym, 3);
    assert!(ev_s.iter().all(|v| v.is_finite() && (*v - 1.0).abs() < 1e-12), "ev_s={ev_s:?}");
    assert!(vecs_s.iter().flatten().all(|v| v.is_finite()));

    let a_herm = vec![
        Complex::new(1.0, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0),
        Complex::new(0.0, 0.0), Complex::new(1.0, 0.0), Complex::new(sub, 0.0),
        Complex::new(0.0, 0.0), Complex::new(sub, 0.0), Complex::new(1.0, 0.0),
    ];
    let (ev_h, _) = hermitian_eig(a_herm, 3);
    assert!(ev_h.iter().all(|v| v.is_finite() && (*v - 1.0).abs() < 1e-12), "ev_h={ev_h:?}");

    // 4. QR Householder real y complejo con columna mixta (1.0, subnormal, 1e-150) y subnormal puro
    let a_qr = vec![1.0, 0.0, 0.0, sub, 0.0, 1e-150];
    let (qr_q, qr_r) = qr_real_thin(&a_qr, 3, 2);
    assert!(qr_q.iter().all(|v| v.is_finite()) && qr_r.iter().all(|v| v.is_finite()));
    let q0_norm = (qr_q[0] * qr_q[0] + qr_q[2] * qr_q[2] + qr_q[4] * qr_q[4]).sqrt();
    let q1_norm = (qr_q[1] * qr_q[1] + qr_q[3] * qr_q[3] + qr_q[5] * qr_q[5]).sqrt();
    assert!((q0_norm - 1.0).abs() < 1e-12 && (q1_norm - 1.0).abs() < 1e-12);

    let a_qrc = vec![
        Complex::new(1.0, 0.0), Complex::new(0.0, 0.0),
        Complex::new(0.0, 0.0), Complex::new(sub, sub),
        Complex::new(0.0, 0.0), Complex::new(0.0, 1e-150),
    ];
    let (qc, rc) = qr_complex_thin(&a_qrc, 3, 2);
    assert!(qc.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!(rc.iter().all(|z| z.re.is_finite() && z.im.is_finite()));

    let ortho = orthonormalize_columns(&[vec![Complex::new(0.0, 0.0), Complex::new(sub, 0.0)]], 0.0);
    assert_eq!(ortho.len(), 1);
    assert!((ortho[0][1].norm() - 1.0).abs() < 1e-12);

    // 5. fit_linear_r2 y estadística de research_io con entradas subnormales y dispersión subnormal
    let (ia, ib, ir2) = fit_linear_r2(&[sub, 2.0 * sub, 3.0 * sub], &[2.0 * sub, 4.0 * sub, 6.0 * sub]);
    assert!(ia.is_finite() && (ib - 2.0).abs() < 1e-10 && (ir2 - 1.0).abs() < 1e-10, "({ia}, {ib}, {ir2})");

    let xs_sub: Vec<f64> = (0..32).map(|i| if i % 2 == 0 { sub } else { 3.0 * sub }).collect();
    let tau_sub = integrated_autocorr_time(&xs_sub);
    assert!(tau_sub.is_finite() && tau_sub >= 0.5, "tau_sub={tau_sub}");
    let (chi_sub, cv_sub, b4_sub) = susceptibility_cv_binder(&xs_sub, 1.0, 16);
    assert!(chi_sub.is_finite() && cv_sub.is_finite() && b4_sub.is_finite());
    let c1: Vec<f64> = (0..20).map(|i| (1 + (i % 3)) as f64 * sub).collect();
    let c2: Vec<f64> = (0..20).map(|i| (1 + ((i + 1) % 3)) as f64 * sub).collect();
    let rhat_sub = gelman_rubin_rhat(&[&c1, &c2]);
    assert!(rhat_sub.is_finite() && rhat_sub >= 1.0, "rhat_sub={rhat_sub}");

    // 6. U1MpsGen::right_canonicalize en tensor subnormal y en tensor todo-NaN
    let mpo = schwinger_2f_exact_mpo(2, 1.0, 0.5, 0.5);
    let (_, gs_base) = run_u1_dmrg(&mpo, 8, 3);
    let mut mps_sub = U1Cmps::from_real(&gs_base);
    mps_sub.right_canonicalize();
    for z in &mut mps_sub.tensors[0] {
        *z *= sub;
    }
    let n_sub = mps_sub.right_canonicalize();
    assert!(n_sub.is_finite() && n_sub > 0.0 && (n_sub - sub).abs() <= 1e-320, "n_sub={n_sub:e}");
    // En 1e-315 un subnormal f64 conserva ~29 bits de mantisa (precisión relativa ~5e-9)
    let n_after: f64 = mps_sub.tensors[0].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    assert!((n_after - 1.0).abs() < 1e-7, "n_after={n_after}");

    let mut mps_nan = U1Cmps::from_real(&gs_base);
    for z in &mut mps_nan.tensors[0] {
        *z = Complex::new(f64::NAN, f64::NAN);
    }
    assert!(mps_nan.right_canonicalize().is_nan(), "tensor todo-NaN debe devolver NaN, no 0.0");

    // 7. Equivalencia de parametric_rate_grid optimizado (k0 = 0 y k0 != 0)
    let u_an = QuantumSpacetimeUniverse::new(16, 1, 1, 0.5, 0.0, 1.0);
    let pr1 = u_an.parametric_resonance(0.5, -0.01, 0.5, 1, 512, 0.0);
    let pr2 = u_an.parametric_resonance(0.5, -0.01, 0.5, 1, 512, 0.12);
    assert!(pr1.iter().all(|v| v.is_finite()) && pr1[4] > 0.25 && pr1[4] < 0.32, "pr1={pr1:?}");
    assert!(pr2.iter().all(|v| v.is_finite()) && pr2[0] > 0.0, "pr2={pr2:?}");
}

#[test]
fn t278_ola1_p0_io_abi_oom_guards_cap_and_asserts() {
    use crate::research_io::escape_csv_field;
    use crate::via_b_causal_pt::eval_2order_bd_only;

    // 1. C-1: Constantes POSIX O_NOFOLLOW | O_NONBLOCK exactas por ABI (Linux ARM64 = 0x8000 | 0x0800, no O_DIRECT 0x10000)
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::research_io::{unix_open_nofollow_nonblock_flags_for, windows_is_name_surrogate_reparse_tag};
        assert_eq!(unix_open_nofollow_nonblock_flags_for("linux", "aarch64"), 0x8000 | 0x0800);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("linux", "arm"), 0x8000 | 0x0800);
        assert_ne!(unix_open_nofollow_nonblock_flags_for("linux", "aarch64") & 0x10000, 0x10000);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("linux", "x86_64"), 0x20000 | 0x0800);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("linux", "riscv64"), 0x20000 | 0x0800);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("macos", "aarch64"), 0x0100 | 0x0004);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("freebsd", "x86_64"), 0x0100 | 0x0004);

        // 2. A-1: Clasificación de etiquetas de reparse point de Windows (symlinks/junctions bloqueados, OneDrive permitido)
        assert!(windows_is_name_surrogate_reparse_tag(0xA000_000C), "IO_REPARSE_TAG_SYMLINK debe bloquearse");
        assert!(windows_is_name_surrogate_reparse_tag(0xA000_0003), "IO_REPARSE_TAG_MOUNT_POINT (junction) debe bloquearse");
        assert!(!windows_is_name_surrogate_reparse_tag(0x9000_001A), "IO_REPARSE_TAG_CLOUD_* (OneDrive) debe permitirse");
        assert!(!windows_is_name_surrogate_reparse_tag(0x9000_101A), "IO_REPARSE_TAG_CLOUD_1 debe permitirse");
        assert!(!windows_is_name_surrogate_reparse_tag(0x8000_0017), "IO_REPARSE_TAG_WOF debe permitirse");

        // Lectura real sobre datos_investigacion/ (incluye OneDrive ReparsePoint en Windows)
        let yee_res = crate::research_io::read_research_file_result("via_a_coupled_yee4.json");
        assert!(yee_res.is_ok(), "read_research_file_result falló en datos_investigacion/: {yee_res:?}");
        let ck_res = crate::research_io::read_research_file_result("checkpoints/via_b_N20_m0.json");
        assert!(ck_res.is_ok(), "read_research_file_result falló en checkpoints/: {ck_res:?}");

        // En Windows, verificar bloqueo efectivo de junction NTFS en base_dir
        #[cfg(windows)]
        {
            use crate::research_io::{read_research_file_in_dir, write_research_file_in_dir};
            let uniq = format!("qca_junction_test_{}", std::process::id());
            let root = std::env::temp_dir().join(uniq);
            let target = root.join("external_target");
            let junction = root.join("junction_base");
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(&target).expect("crear directorio destino temporal");
            std::fs::write(target.join("secret.txt"), "top-secret").expect("escribir archivo destino");
            let mk = std::process::Command::new("cmd")
                .args(["/C", "mklink", "/J"])
                .arg(&junction)
                .arg(&target)
                .output();
            if mk.as_ref().is_ok_and(|o| o.status.success()) {
                let r_err = read_research_file_in_dir(&junction, "secret.txt");
                assert!(r_err.is_err(), "read_research_file_in_dir debe rechazar junction NTFS en base_dir");
                let w_err = write_research_file_in_dir(&junction, "escape.json", "{}");
                assert!(w_err.is_err(), "write_research_file_in_dir debe rechazar junction NTFS en base_dir");
                let _ = std::fs::remove_dir(&junction);
            }
            let _ = std::fs::remove_dir_all(&root);
        }
    }

    // 3. M-1: escape_csv_field neutraliza \t y \r iniciales antes de trim_start()
    assert_eq!(escape_csv_field("\tfoo"), "'\tfoo");
    assert_eq!(escape_csv_field("\t123"), "'\t123");
    assert_eq!(escape_csv_field("\rfoo"), "\"'\rfoo\"");
    assert_eq!(escape_csv_field("-1.25"), "-1.25");
    assert_eq!(escape_csv_field("+3.5"), "+3.5");
    assert_eq!(escape_csv_field("=SUM(A1:A2)"), "'=SUM(A1:A2)");

    // 4. A-2: Fallback OOM (image/potential/wall vacíos con n > 0) no entra en pánico en render_rgba ni seed.rs
    let mut u_oom = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_oom.image = Vec::new();
    u_oom.potential = Vec::new();
    u_oom.wall = Vec::new();
    u_oom.buffer_read = Vec::new();
    u_oom.buffer_write = Vec::new();
    u_oom.e_eff = Vec::new();
    u_oom.has_potential = true;
    u_oom.has_walls = true;
    u_oom.render_rgba();
    u_oom.add_barrier(0, 0, 0, 2, 2, 1, 0.5);
    u_oom.add_wall(0, 0, 0, 2, 2, 1);
    u_oom.add_gaussian_potential(4.0, 4.0, 0.0, 1.5, 0.3);
    u_oom.set_harmonic_potential(0.01, 4.0, 4.0, 0.0);
    u_oom.boost_field(0.1, 0.0, 0.0);
    u_oom.translate_field(1, 1, 0);

    // 5. A-3: Búferes vacíos en Higgs / SM / Spinor no provocan pánico OOB
    let mut u_h = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_h.set_higgs(1, 1.0, 0.1);
    u_h.higgs.g_ref.clear();
    assert_eq!(u_h.higgs_gauss_residual_parts(), [0.0, 0.0]);
    u_h.em.a.clear();
    u_h.seed_higgs_wave(0, 1, 0.05);

    let mut u_sp = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_sp.set_scenario(2);
    u_sp.em.mode = 1;
    u_sp.em.a.clear();
    u_sp.sw.ph.clear();
    u_sp.sw.ph_valid = false;
    u_sp.inject_dirac_packet_3d(3.0, 3.0, 3.0, 1.5, 0.1, 0.0, 0.0, 1, 0);
    assert!(u_sp.spinor_matter_energy().is_finite());

    let mut u_sm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u_sm.set_scenario(6);
    u_sm.sm.psi.clear();
    u_sm.render_rgba();

    // 6. A-4: cap_last_iters se limpia en reset_capacity_stats, clear, set_capacity(0), release_cap_buffers y step
    let mut u_cap = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_cap.cap_last_iters = 12_345;
    u_cap.reset_capacity_stats();
    assert_eq!(u_cap.capacity_last_iterations(), 0);

    u_cap.cap_last_iters = 12_345;
    u_cap.clear();
    assert_eq!(u_cap.capacity_last_iterations(), 0);

    u_cap.cap_last_iters = 12_345;
    u_cap.set_capacity(0.0);
    assert_eq!(u_cap.capacity_last_iterations(), 0);

    u_cap.cap_last_iters = 12_345;
    u_cap.set_scenario(2);
    assert_eq!(u_cap.step_n(5), 5);
    assert_eq!(u_cap.capacity_last_iterations(), 0);

    // 7. M-5: eval_2order_bd_only no entra en pánico con N == 0 ni N > 128
    assert_eq!(eval_2order_bd_only(&[]), (0.0, 0, 0));
    let (s_big, nrel_big, n1_big) = eval_2order_bd_only(&vec![0usize; 129]);
    assert!(s_big.is_nan() && nrel_big == 0 && n1_big == 0);
}

#[test]
fn t282_wave1_p0_null_ptrs_self_alias_oob_and_fsm_atomicity() {
    // 1. CRIT-03: YmField::try_new_minimal rechaza desbordamiento sin pánico y set_scenario_sm
    //    conserva el escenario y ActiveEngine sincronizados ante rechazos o límites.
    assert!(crate::yangmills::YmField::try_new_minimal(3, 3, usize::MAX).is_none());
    let ym_ok = crate::yangmills::YmField::try_new_minimal(2, 3, 8).expect("small try_new_minimal");
    assert_eq!(ym_ok.u.len(), 3 * 8 * 8);
    assert_eq!(ym_ok.e.len(), 3 * 8 * 3);

    let mut u_sm = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.1, 1.0);
    u_sm.seed_random_soup(0.3, 19);
    let n0 = u_sm.total_norm();
    // 2D rejection preserves previous state
    let mut u2d = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    u2d.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8);
    assert_eq!(u2d.scenario(), 0);
    assert_eq!(u2d.engine, u2d.compute_engine());
    // Valid SM init initializes higgs.phi[4*i+2] == 1.0 and ActiveEngine::StandardModel
    u_sm.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8);
    assert!(n0 > 0.0);
    assert!(u_sm.sm.active && u_sm.scenario() == 6);
    assert_eq!(u_sm.engine, crate::ActiveEngine::StandardModel);
    assert_eq!(u_sm.higgs_phi_len() as usize, 4 * u_sm.n);
    assert!((u_sm.higgs_phi_at(0, 0, 0, 2) - 1.0).abs() < 1e-12);

    // 2. HIGH-01: todos los getters *_ptr() devuelven NULL (nunca NonNull::dangling 0x1/0x4/0x8)
    //    cuando el búfer subyacente está vacío.
    let mut u_empty = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_empty.image.clear();
    u_empty.e_eff.clear();
    u_empty.spectrum.clear();
    u_empty.radial.clear();
    assert_eq!(u_empty.get_image_len(), 0);
    assert!(u_empty.get_image_ptr().is_null(), "get_image_ptr() vacío debe ser NULL");
    assert_eq!(u_empty.e_eff_len(), 0);
    assert!(u_empty.e_eff_ptr().is_null(), "e_eff_ptr() vacío debe ser NULL");
    assert!(u_empty.spectrum_ptr().is_null());
    assert!(u_empty.radial_profile_ptr().is_null());
    assert!(u_empty.vortex_data_ptr().is_null());
    assert!(u_empty.higgs_vortices_ptr().is_null());
    assert!(u_empty.field_energy_density_ptr().is_null());
    assert!(u_empty.soliton_stats_ptr().is_null());
    assert!(u_empty.autocorrelation_spectrum_ptr().is_null());
    assert!(u_empty.hawking_map_ptr().is_null());

    // 3. HIGH-02: add_self_shifted coincide bit a bit con add_field_from(&clon) en 2D/3D con y sin muros.
    let mut u_self = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_self.inject_wavepacket(5, 6, 0, 2.5, 30.0, 0.2, -0.1, 0.0, 0.3);
    u_self.add_wall(10, 8, 0, 2, 2, 1);
    let mut u_ref = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_ref.add_wall(10, 8, 0, 2, 2, 1);
    u_ref.copy_field_from(&u_self);
    let mut u_snap = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_snap.copy_field_from(&u_self);
    u_self.add_self_shifted(4, -3, 0, 0.75);
    u_ref.add_field_from(&u_snap, 4, -3, 0, 0.75);
    assert_eq!(u_self.buffer_read, u_ref.buffer_read, "add_self_shifted debe coincidir exactamente con add_field_from");
    // Fase no finita es no-op
    let before_nan = u_self.buffer_read.clone();
    u_self.add_self_shifted(2, 2, 0, f32::NAN);
    assert_eq!(u_self.buffer_read, before_nan);

    // 4. HIGH-04: sw_add_buffer ignora vectores vacíos o mal dimensionados incluso con parts_mode = true
    let mut u_w = QuantumSpacetimeUniverse::new(8, 8, 8, 0.0, 0.0, 1.0);
    u_w.set_scenario(3);
    u_w.set_packet_parts(true);
    u_w.sw_add_buffer(Vec::new(), [4.0, 4.0, 4.0]);
    assert!(u_w.sw.parts.is_empty(), "sw_add_buffer nunca debe insertar búferes vacíos en sw.parts");
    assert_eq!(u_w.sw_buffer_centroid(&[], [4.0, 4.0, 4.0]), [0.0; 4]);
    u_w.step_n(2);

    // 5. HIGH-05: add_disk_wall no entra en pánico si self.wall está vacío tras OOM en el constructor
    let mut u_disk = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, -0.03, 1.0);
    u_disk.wall.clear();
    u_disk.has_walls = false;
    u_disk.add_disk_wall(8.0, 8.0, 5.0);
    assert!(!u_disk.has_walls, "add_disk_wall con wall vacío no debe marcar has_walls");

    // 6. HIGH-06: skyrme_init conserva invariante de ActiveEngine y funciona con reservas falibles
    let mut u_sky = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.1, 1.0);
    u_sky.skyrme_init(1, 0.5, 2.5);
    assert_eq!(u_sky.scenario(), 8);
    assert_eq!(u_sky.engine, crate::ActiveEngine::Skyrme);
    assert_eq!(u_sky.engine, u_sky.compute_engine());
    assert!(u_sky.skyrme_charge().is_finite());
}

#[test]
fn t284_ola1_audit_p0_regressions() {
    use crate::linalg::{lanczos_complex_tridiag, svd_real_tall, C};
    use crate::mps::Mps;
    use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo, U1Cmps, U1Mps};

    // 1. H-01: right_canonicalize() reconstruye el espectro de Schmidt exacto (comparado con SVD denso del vector de estado)
    //    y maneja escalas extremas (1e200 / 1e-200) sin corrupción ni espectro plano ln χ
    let mpo = schwinger_2f_exact_mpo(4, 1.0, 0.5, 1.0); // L = 8 sitios (2^8 = 256 amplitudes)
    let (e_dmrg, mut gs_r) = run_u1_dmrg(&mpo, 16, 4);
    assert!(e_dmrg.is_finite());
    let l = gs_r.l;
    let mid = l / 2;
    let dim_half = 1usize << mid;
    // Contraer gs_r al vector denso 2^(L/2) × 2^(L/2) y calcular la entropía de Schmidt exacta
    let mut psi_mat = vec![0.0f64; dim_half * dim_half];
    for cfg in 0..(1usize << l) {
        let mut v = vec![1.0f64];
        for site in 0..l {
            let s = (cfg >> site) & 1;
            let dl = gs_r.q_bonds[site].len();
            let dr = gs_r.q_bonds[site + 1].len();
            let mut next = vec![0.0f64; dr];
            let a = &gs_r.tensors[site];
            for (al, &va) in v.iter().enumerate().take(dl) {
                if va == 0.0 {
                    continue;
                }
                let base = s * dl * dr + al * dr;
                for (br, slot) in next.iter_mut().enumerate().take(dr) {
                    *slot += va * a[base + br];
                }
            }
            v = next;
        }
        let left_bits = cfg & (dim_half - 1);
        let right_bits = cfg >> mid;
        psi_mat[left_bits * dim_half + right_bits] = v[0];
    }
    let (_, sv_dense, _) = svd_real_tall(&psi_mat, dim_half, dim_half);
    let s_exact = crate::util::von_neumann_entropy_from_sv(&sv_dense, true);
    let chi_mid = gs_r.q_bonds[mid].len();
    assert!(chi_mid >= 2 && s_exact < (chi_mid as f64).ln() - 0.05);

    let mut gs_c = U1Cmps::from_real(&gs_r);
    gs_c.bond_s.iter_mut().for_each(|v| v.fill(0.0));
    gs_c.center_s.fill(0.0);
    let norm_c = gs_c.right_canonicalize();
    assert!((norm_c - 1.0).abs() < 1e-12, "H-01: norma compleja inesperada: {norm_c}");
    assert!(
        (gs_c.entanglement_at(mid) - s_exact).abs() < 1e-12,
        "H-01: right_canonicalize(U1Cmps) difiere del SVD denso exacto: exact={s_exact}, rc={}",
        gs_c.entanglement_at(mid)
    );
    // Segunda invocación en estado ya canónico derecho: estrictamente idempotente
    gs_c.bond_s.iter_mut().for_each(|v| v.fill(0.0));
    gs_c.center_s.fill(0.0);
    let norm_c2 = gs_c.right_canonicalize();
    assert!((norm_c2 - 1.0).abs() < 1e-12);
    assert!((gs_c.entanglement_at(mid) - s_exact).abs() < 1e-12);

    // Escala extrema en U1Mps real (1e200 en sitio 0 y 1e-200 en último sitio): norma total sigue siendo 1 y S exacto
    for v in &mut gs_r.tensors[0] {
        *v *= 1e200;
    }
    for v in &mut gs_r.tensors[l - 1] {
        *v *= 1e-200;
    }
    let norm_r = gs_r.right_canonicalize();
    assert!((norm_r - 1.0).abs() < 1e-12, "H-01: preescalado real falló: {norm_r}");
    assert!(
        (gs_r.entanglement_at(mid) - s_exact).abs() < 1e-12,
        "H-01: right_canonicalize(U1Mps) difiere del SVD denso exacto: exact={s_exact}, rc={}",
        gs_r.entanglement_at(mid)
    );

    // 2. H-02: weyl_filtered_packet no entra en pánico si sw_build_packet devuelve búfer vacío o corto
    let mut u_weyl = QuantumSpacetimeUniverse::new(8, 8, 8, 0.0, 0.0, 1.0);
    u_weyl.set_scenario(3);
    let saved_ns = u_weyl.sw.ns;
    u_weyl.sw.ns = 0; // fuerza sw_build_packet -> raw vacío (simula fallo de presupuesto/OOM)
    let (w_empty, w_w) = u_weyl.weyl_filtered_packet([4.0, 4.0, 4.0], 1.5, [0.2, 0.0, 0.0], 1, 0.25, 2);
    assert!(w_empty.is_empty() && w_w == 0.0, "H-02: sw_build_packet vacío debe abortar sin pánico");
    u_weyl.sw.ns = saved_ns;
    let (w_ok, w_ok_frac) = u_weyl.weyl_filtered_packet([4.0, 4.0, 4.0], 1.5, [0.2, 0.0, 0.0], 1, 0.25, 2);
    assert_eq!(w_ok.len(), 4 * u_weyl.n, "H-02: camino válido de weyl_filtered_packet debe funcionar");
    assert!(w_ok_frac.is_finite());

    // 3. H-03: aritmética segura frente a i32::MAX / i32::MIN en MPS y U1Mps
    let mut mps2 = Mps::from_product(&[0, 1]);
    mps2.apply_schwinger_electric_mpo_theta(C::new(0.0, 0.1), &[i32::MAX, 0], 0.0, 4, 4, 1e-12);
    mps2.apply_schwinger_electric_mpo_theta(C::new(0.0, 0.1), &[i32::MIN, 0], 0.0, 4, 4, 1e-12);
    assert!(mps2.a.iter().flatten().all(|c| c.re.is_finite() && c.im.is_finite()));
    let mut u1_min = U1Mps {
        l: 2,
        tensors: vec![vec![0.0; 2], vec![0.0; 2]],
        q_bonds: vec![vec![i32::MIN], vec![i32::MIN], vec![i32::MIN]],
        bond_s: vec![vec![0.0]],
        center_s: vec![0.0],
    };
    assert_eq!(u1_min.right_canonicalize(), 0.0);

    // 4. H-04: set_dirac_slice(true) con potencial conforme activo limpia conf/dmass y mantiene invariantes
    let mut u_sl = QuantumSpacetimeUniverse::new(16, 16, 1, 0.3, 0.0, 1.0);
    u_sl.set_scenario(2);
    u_sl.set_conformal_potential(1, 0.2, 8.0, 8.0, 3.0);
    assert_eq!(u_sl.conf.kind, 1);
    u_sl.set_dirac_slice(true);
    assert_eq!(u_sl.conf.kind, 0, "H-04: conf.kind debe limpiarse al activar corte Dirac");
    assert!(!u_sl.dmass.active, "H-04: dmass.active debe limpiarse al activar corte Dirac");
    assert!(u_sl.sw.active);
    u_sl.step_n(2);

    // 5. H-05: wall_distance detecta paredes con masa exactamente 0 (seed_higgs_kinks) y guarda dmass.m.len() != n
    let mut u_kink = QuantumSpacetimeUniverse::new(128, 8, 1, 0.3, 0.0, 1.0);
    u_kink.set_scenario(2);
    u_kink.set_yukawa(1, 0.3, 1.0, 0.8);
    u_kink.seed_higgs_kinks(32, 96, 0.0);
    assert_eq!(u_kink.dmass.m[32], 0.0, "seed_higgs_kinks debe producir masa exactamente cero en x1");
    u_kink.clear();
    u_kink.inject_dirac_packet(32.0, 4.0, 2.0, 0.0, 0.0, 1);
    let near = u_kink.near_wall_fraction(1);
    assert!(near > 0.3, "H-05: near_wall_fraction debe detectar el nodo exacto m==0: near={near}");
    u_kink.mask_near_dirac_wall(1);
    assert!(u_kink.total_norm() > 0.3, "H-05: mask_near_dirac_wall no debe borrar el paquete sobre la pared");
    u_kink.dmass.m.clear();
    assert_eq!(u_kink.near_wall_fraction(2), 0.0, "H-05: dmass.m desalineado no debe entrar en pánico");

    // 6. H-06: grover_speed sigue la rama simétrica sin saltar a la banda plana ω = 0 cuando dk ≳ m
    let v2_axis = crate::planck::grover_speed(2, 1e-6, 1e4, [1.0, 0.0, 0.0]);
    let v3_axis = crate::planck::grover_speed(3, 1e-6, 1e4, [1.0, 0.0, 0.0]);
    let v2_diag = crate::planck::grover_speed(2, 1e-6, 1e4, [1.0, 1.0, 0.0]);
    assert!((v2_axis - 1.0).abs() < 0.02, "H-06: grover_speed 2D axial debe ser ≈ 1: {v2_axis}");
    assert!((v3_axis - 1.0).abs() < 0.02, "H-06: grover_speed 3D axial debe ser ≈ 1: {v3_axis}");
    assert!(
        (v2_diag - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.03,
        "H-06: grover_speed 2D diagonal debe ser ≈ 1/√2: {v2_diag}"
    );

    // 7. H-08: copy_em_from y copy_gauge_from respetan invariantes SM/Higgs/CFL y asignan búferes completos
    let mut u_sm = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_sm.set_scenario(6);
    assert!(u_sm.sm.active, "escenario 6 en 3D debe activar SM");
    let mut u_src_em3d = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_src_em3d.set_em(1, 0.7, 0.1);
    let sm_em_mode_before = u_sm.em.mode;
    u_sm.copy_em_from(&u_src_em3d);
    assert_eq!(u_sm.em.mode, sm_em_mode_before, "H-08: copy_em_from no debe mutar un universo SM activo");
    let mut u_src_em = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_src_em.set_em(1, 0.7, 0.1);

    let mut u_h1 = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_h1.set_higgs(1, 1.0, 0.05);
    u_h1.copy_em_from(&u_src_em);
    assert_eq!(u_h1.em.mode, 2, "H-08: copy_em_from no debe copiar EM estático sobre Higgs");

    let mut u_ew = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_ew.set_higgs(2, 1.0, 0.05);
    let expected_q = 0.5 * u_ew.higgs.gp;
    let mut u_dyn = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_dyn.set_em(2, 2.0, 0.1);
    u_ew.copy_em_from(&u_dyn);
    assert!((u_ew.em.q - expected_q).abs() < 1e-12, "H-08: copy_em_from debe preservar q = g'/2 en Higgs modo 2");
    let hg_parts = u_ew.higgs_gauss_residual_parts();
    assert!(hg_parts[0] < 1e-10 && hg_parts[1] < 1e-10, "H-08: copy_em_from debe resincronizar Gauss en Higgs: {hg_parts:?}");

    let mut u_cb = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_cb.set_uniform_colour_b(1, 0.0);
    assert_eq!(u_cb.em.mode, 2);
    assert!(u_cb.em.a.is_empty());
    let mut u_dst = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_dst.copy_em_from(&u_cb);
    assert_eq!(u_dst.em.mode, 2);
    assert_eq!(u_dst.em.e.len(), u_dst.dim * u_dst.n, "H-08: copy_em_from debe asignar búferes completos aunque other.em.a esté vacío");
    u_dst.step_n(1);

    let mut u_dirac = QuantumSpacetimeUniverse::new(8, 8, 1, 0.3, 0.0, 1.0);
    u_dirac.set_scenario(2);
    u_dirac.inject_dirac_packet(4.0, 4.0, 1.5, 0.1, 0.0, 1);
    let norm_dirac_before = u_dirac.total_norm();
    let u_grover = QuantumSpacetimeUniverse::new(8, 8, 1, 0.3, 0.0, 1.0);
    u_dirac.copy_gauge_from(&u_grover);
    assert!(
        (u_dirac.total_norm() - norm_dirac_before).abs() < 1e-12,
        "H-08: copy_gauge_from debe rechazar motores distintos"
    );

    // 8. M-08: set_higgs(0, ...) es no-op si Higgs ya está apagado (no corrompe Dirac SU(2))
    let mut u_d2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.3, 0.0, 1.0);
    u_d2.set_scenario(2);
    u_d2.set_dirac_colour(2);
    u_d2.inject_dirac_packet(8.0, 8.0, 2.0, 0.1, 0.0, 1);
    let n_d2 = u_d2.total_norm();
    u_d2.set_higgs(0, 1.0, 0.0);
    assert_eq!(u_d2.ncol, 2, "M-08: set_higgs(0) no debe borrar color SU(2) en Dirac");
    assert!((u_d2.total_norm() - n_d2).abs() < 1e-12, "M-08: set_higgs(0) no debe limpiar el campo en otros escenarios");

    // 9. M-12: lanczos_complex_tridiag no produce NaN en vectores complejos subnormales
    let v_sub = [C::new(1e-310, 0.0), C::new(0.0, 0.0)];
    let (alphas, betas, _) = lanczos_complex_tridiag(
        &v_sub,
        2,
        |x, y| {
            y[0] = x[0] * 2.0 + x[1];
            y[1] = x[0] + x[1] * 3.0;
        },
    );
    assert!(!alphas.is_empty() && alphas.iter().all(|a| a.is_finite()) && betas.iter().all(|b| b.is_finite()));

    // 10. M-15.1..8: métrica, Dirac 2D, SU(N) g_ref, vórtices/ergo, Floquet khat2, horizontes análogos
    assert_eq!(crate::metric::schwarzschild_omega(1.0, 1e-310), 1.0, "M-15.1: u=+Inf debe dar Ω=1");

    let mut u_yk = QuantumSpacetimeUniverse::new(16, 16, 1, 0.3, 0.0, 1.0);
    u_yk.set_scenario(2);
    u_yk.set_yukawa(2, 0.5, 0.2, 0.1);
    assert_eq!(u_yk.dmass.yukawa, 2);
    u_yk.set_conformal_potential(0, 0.0, 0.0, 0.0, 1.0);
    assert_eq!(u_yk.dmass.yukawa, 0, "M-15.2: set_conformal_potential(0) debe desactivar Yukawa");
    assert!(!u_yk.dmass.active && u_yk.dmass.phi.is_empty());

    let mut u_ym = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_ym.set_gauge_group(2);
    u_ym.set_em(2, 0.5, 0.1);
    u_ym.seed_gluon_bath(0.2, 7);
    u_ym.set_uniform_colour_links(0.1, 0, 0.2, 1);
    assert!(u_ym.gauss_residual() < 1e-12, "M-15.3: set_uniform_colour_links debe actualizar g_ref");
    u_ym.set_colour_link(2, 3, 0, 0, 2, 0.4);
    assert!(u_ym.gauss_residual() < 1e-12, "M-15.3: set_colour_link debe actualizar g_ref");
    u_ym.set_colour_flux_tube(4, 4, 0.5, 0);
    assert!(u_ym.gauss_residual() < 1e-12, "M-15.3: set_colour_flux_tube debe actualizar g_ref");
    u_ew.inject_gluon_pulse(4, 0, 0.2, 1.5);
    let hg_parts2 = u_ew.higgs_gauss_residual_parts();
    assert!(hg_parts2[0] < 1e-12 && hg_parts2[1] < 1e-12, "M-15.3: inject_gluon_pulse debe actualizar higgs.g_ref en modo 2: {hg_parts2:?}");

    let mut u_pg = QuantumSpacetimeUniverse::new(8, 8, 1, 0.3, 0.0, 1.0);
    u_pg.set_scenario(2);
    u_pg.set_dirac_colour(2);
    u_pg.em.mode = 1;
    u_pg.em.q = 1.0;
    u_pg.em.a = vec![1.0; 2 * u_pg.n];
    assert_eq!(u_pg.packet_gauge_phase(4.0, 4.0), (0.0, 0.0), "M-15.4: packet_gauge_phase debe ignorar U(1) si ncol > 1");

    let mut u_bg = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, -0.05, 1.0);
    u_bg.set_em(2, 0.5, 0.1);
    u_bg.inject_wavepacket(8, 8, 0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0);
    u_bg.step_n(2);
    u_bg.seed_uniform_background(0.5, 0.01, 9);
    assert_eq!(u_bg.t, 0);
    assert!(u_bg.em_gauss_residual() < 1e-12, "M-15.5: seed_uniform_background debe resincronizar Gauss");

    let mut u_sw = QuantumSpacetimeUniverse::new(8, 8, 8, 0.0, 0.0, 1.0);
    u_sw.set_scenario(3);
    u_sw.inject_wavepacket(4, 4, 4, 1.5, 1.0, 0.1, 0.0, 0.0, 0.0);
    let sw_buf_before = u_sw.buffer_read.clone();
    u_sw.seed_uniform_background(0.5, 0.0, 1);
    u_sw.imprint_vortex(4.0, 4.0, 1);
    u_sw.seed_disk_multipole(2, 0.5);
    assert_eq!(u_sw.buffer_read, sw_buf_before, "M-15.5: mutadores de materia no deben corromper buffer_read en Spinor");
    u_sw.add_disk_wall(4.0, 4.0, 2.0);
    let corner = u_sw.idx(0, 0, 0);
    let sw_st = 2 * u_sw.sw_namp();
    assert!(
        u_sw.sw.psi[corner * sw_st..(corner + 1) * sw_st].iter().all(|&v| v == 0.0),
        "M-15.5: add_disk_wall debe poner a cero sw.psi en celdas de muro"
    );

    let (_, prof_half) = crate::ergo::free_vortex_profile(1, 0.5, 1.0);
    let (_, prof_two) = crate::ergo::free_vortex_profile(1, 2.0, 1.0);
    let max_diff = prof_half
        .iter()
        .zip(&prof_two)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff > 1e-3, "M-15.6: free_vortex_profile debe depender de rho_bg en régimen saturable: diff={max_diff}");

    let mut u_fl = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_fl.set_higgs(2, 1.0, 0.05);
    u_fl.set_higgs_oscillation(0.3, 1e-4, 42);
    assert!(u_fl.floquet_exponent(-0.5, 0).is_nan(), "M-15.7: khat2 < 0 debe devolver NaN");
    assert!(u_fl.floquet_exponent(100.0, 0).is_nan(), "M-15.7: khat2 > 4*dim debe devolver NaN");
    assert!(u_fl.floquet_exponent(f32::NAN, 0).is_nan(), "M-15.7: khat2 NaN debe devolver NaN");

    let st_pos = crate::analog::Strip::new(128, 4, -0.02, -0.0025, 32.0, 1.4, 1.0);
    let st_neg = crate::analog::Strip::new(128, 124, -0.02, -0.0025, 32.0, 1.4, 1.0);
    assert!(st_pos.vg > 0.0 && st_neg.vg < 0.0 && (st_pos.vg + st_neg.vg).abs() < 1e-12);
    let (xb_p, xw_p) = st_pos.horizons(1.0);
    let (xb_n, xw_n) = st_neg.horizons(1.0);
    assert!(xb_p < xw_p && xb_n > xw_n, "M-15.8: horizontes deben invertirse cuando v_g < 0");
    assert!((xb_n - xw_p).abs() < 1e-9 && (xw_n - xb_p).abs() < 1e-9);

    // 11. fit_schive (t123_bose_star): conjunto fijo de puntos evita el sobreajuste a 3 puntos (rc = 0.98)
    let synth: Vec<(f64, f64)> = (0..20)
        .map(|b| {
            let r = b as f64;
            let v = 38.0 / (1.0 + 0.091 * (r / 2.6).powi(2)).powi(8) + 0.5;
            (r, v)
        })
        .collect();
    let (r0_fit, rc_fit) = super::phase2::fit_schive(&synth);
    assert!((r0_fit - 38.0).abs() < 0.05 && (rc_fit - 2.6).abs() < 0.03, "fit_schive sintético: r0={r0_fit}, rc={rc_fit}");
    let mut halo_prof = vec![
        (0.0, 40.496), (1.0, 33.240), (2.0, 22.818), (3.0, 13.952),
        (4.0, 8.051), (5.0, 4.494), (6.0, 2.827), (7.0, 1.983),
        (8.0, 1.413), (9.0, 0.960), (10.0, 0.692), (11.0, 0.556),
        (12.0, 0.507), (13.0, 0.482),
    ];
    for r in 14..24 {
        halo_prof.push((r as f64, 0.49));
    }
    let (r0_h, rc_h) = super::phase2::fit_schive(&halo_prof);
    let m_star3 = 3.0 * (0.5f64).tan();
    let rc_h_pred = (0.385 / (r0_h * 7.2e-5 * m_star3 * m_star3)).powf(0.25);
    assert!(
        rc_h > 2.35 && (rc_h / rc_h_pred - 1.0).abs() < 0.12,
        "fit_schive no debe colapsar por ventana móvil: r0={r0_h}, rc={rc_h}, pred={rc_h_pred}"
    );
}

#[test]
fn t285_ola1_p0_mps_svd_lanczos_io_fsm_higgs_em_regressions() {
    use crate::linalg::{
        lanczos_complex_tridiag, lanczos_real_ground_into, lanczos_real_tridiag, svd_complex_tall,
        svd_real_tall, LanczosWorkspace, C,
    };
    use crate::mps::Mps;
    use crate::research_io::{escape_csv_field, read_research_file_in_dir, write_research_file_in_dir};
    use crate::ActiveEngine;

    // 1. BUG-01: poison_mps a mitad de barrido restaura invariantes dl/dr y evita pánico OOB posterior
    let mut mps = Mps::neel_vacuum(4);
    let u_ent: [C; 16] = {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let mut u = [C::new(0.0, 0.0); 16];
        u[0] = C::new(1.0, 0.0);
        u[5] = C::new(s, 0.0);
        u[6] = C::new(s, 0.0);
        u[9] = C::new(s, 0.0);
        u[10] = C::new(-s, 0.0);
        u[15] = C::new(1.0, 0.0);
        u
    };
    mps.apply_two_site_dir(0, &u_ent, 8, 1e-12, true, false);
    assert!(mps.dr[0] >= 2 && mps.dl[1] == mps.dr[0], "se requiere enlace 0 entrelazado");
    // Inyectar NaN en el sitio 2 para disparar poison_mps después de que el sitio 0 haya mutado dr[0]
    mps.a[2][0] = C::new(f64::NAN, 0.0);
    mps.apply_schwinger_electric_mpo_theta(C::new(0.0, 0.2), &[0, 0, 0, 0], 0.0, 4, 8, 1e-12);
    assert!(mps.dl.iter().all(|&d| d == 1) && mps.dr.iter().all(|&d| d == 1));
    assert!(mps.a.iter().all(|t| t.len() == 2 && t.iter().all(|z| z.re.is_nan() && z.im.is_nan())));
    // Llamadas subsecuentes no deben entrar en pánico OOB
    let nrm_after = mps.canonicalize_and_normalize();
    assert!(!nrm_after.is_finite() || nrm_after == 0.0);

    // 2. BUG-02: SVD propaga NaN/Inf y conserva columnas muy pequeñas sin subdesbordar a 0.0
    let (u_n, s_n, vt_n) = svd_real_tall(&[1.0, f64::INFINITY, 0.0, 2.0], 2, 2);
    assert!(u_n.iter().all(|v| v.is_nan()) && s_n.iter().all(|v| v.is_nan()) && vt_n.iter().all(|v| v.is_nan()));
    let (uw, sw, vtw) = svd_real_tall(&[1.0, 0.0, f64::NAN, 0.0, 2.0, 0.0], 2, 3);
    assert_eq!((uw.len(), sw.len(), vtw.len()), (4, 2, 6));
    assert!(sw.iter().all(|v| v.is_nan()));
    let tiny = 1e-200_f64;
    let (_, s_tiny_r, _) = svd_real_tall(&[1.0, 0.0, 0.0, tiny], 2, 2);
    assert!(
        (s_tiny_r[0] - 1.0).abs() < 1e-14 && (s_tiny_r[1] / tiny - 1.0).abs() < 1e-12,
        "BUG-02: svd_real_tall subdesbordó columna 1e-200: {s_tiny_r:?}"
    );
    let (_, s_tiny_c, _) = svd_complex_tall(
        &[C::new(1.0, 0.0), C::new(0.0, 0.0), C::new(0.0, 0.0), C::new(0.0, tiny)],
        2,
        2,
    );
    assert!(
        (s_tiny_c[0] - 1.0).abs() < 1e-14 && (s_tiny_c[1] / tiny - 1.0).abs() < 1e-12,
        "BUG-02: svd_complex_tall subdesbordó columna 1e-200: {s_tiny_c:?}"
    );

    // Lanczos tridiag no debe truncar silenciosamente si matvec produce NaN en j >= 1
    let mut step_r = 0usize;
    let (al_fail_r, be_fail_r, vs_fail_r) = lanczos_real_tridiag(&[1.0, 0.0, 0.0], 3, |x, y| {
        step_r += 1;
        if step_r == 1 {
            y[0] = x[0];
            y[1] = x[0];
            y[2] = 0.0;
        } else {
            y.fill(f64::NAN);
        }
    });
    assert!(al_fail_r.is_empty() && be_fail_r.is_empty() && vs_fail_r.is_empty());
    let mut step_c = 0usize;
    let (al_fail_c, be_fail_c, vs_fail_c) =
        lanczos_complex_tridiag(&[C::new(1.0, 0.0), C::new(0.0, 0.0), C::new(0.0, 0.0)], 3, |x, y| {
            step_c += 1;
            if step_c == 1 {
                y[0] = x[0];
                y[1] = x[0];
                y[2] = C::new(0.0, 0.0);
            } else {
                y.fill(C::new(f64::NAN, 0.0));
            }
        });
    assert!(al_fail_c.is_empty() && be_fail_c.is_empty() && vs_fail_c.is_empty());
    let mut ws = LanczosWorkspace::new();
    let mut out_l = Vec::new();
    let e_nan_init = lanczos_real_ground_into(2, &[f64::NAN, 1.0], 4, &mut ws, &mut out_l, |x, y| {
        y.copy_from_slice(x);
    });
    assert!(e_nan_init.is_nan() && out_l.is_empty());

    // 3. SEC-01 & SEC-02: BOM/control CSV neutralization, Windows superscript reserved names & safe read
    assert_eq!(escape_csv_field("\u{FEFF}=SUM(A1:A2)"), "'\u{FEFF}=SUM(A1:A2)");
    assert_eq!(escape_csv_field(" \u{FEFF}=1+1"), "' \u{FEFF}=1+1");
    assert_eq!(escape_csv_field("\x00=1+1"), "'\x00=1+1");
    assert_eq!(escape_csv_field(" \x01=cmd|x"), "' \x01=cmd|x");
    assert_eq!(escape_csv_field("-1.25"), "-1.25");

    let tmp_root = std::env::temp_dir().join(format!("qca_ola1_sec02_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(&tmp_root).expect("create temp test dir");
    assert!(write_research_file_in_dir(&tmp_root, "COM\u{00B9}.csv", "x").is_err());
    assert!(write_research_file_in_dir(&tmp_root, "LPT\u{00B2}.json", "{}").is_err());
    assert!(write_research_file_in_dir(&tmp_root, "ok/data.csv", "a,b\n1,2\n").is_ok());
    assert_eq!(
        read_research_file_in_dir(&tmp_root, "ok/data.csv").expect("read back"),
        "a,b\n1,2\n"
    );
    let _ = std::fs::remove_dir_all(&tmp_root);

    // 4. BUG-03: Dirac2d fallback desde sw_alloc restaura nc = 2 y mantiene invariantes FSM
    let mut u_d2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.3, 0.0, 1.0);
    u_d2.set_scenario(2);
    u_d2.set_dirac_slice(true);
    assert_eq!(u_d2.nc, 4);
    assert!(u_d2.sw.active);
    u_d2.sw.ns = usize::MAX / 4; // fuerza fallo de presupuesto en sw_alloc
    assert!(!u_d2.sw_alloc());
    assert!(!u_d2.sw.active);
    assert_eq!(u_d2.nc, 2, "BUG-03: sw_alloc fallido en Dirac 2D debe restaurar nc = 2");
    assert_eq!(u_d2.engine, ActiveEngine::Dirac2d);
    assert!(u_d2.check_engine_invariants());
    assert_eq!(u_d2.step_n(2), 2);
    u_d2.render_rgba();

    // 5. BUG-04: copy_gauge_from copia todos los campos y parámetros de Higgs (modos 1 y 2)
    let mut u_h1_src = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_h1_src.set_higgs(1, 1.2, 0.04);
    u_h1_src.seed_higgs_random(0.25, 0.1, 11);
    u_h1_src.step_n(3);
    let mut u_h1_dst = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_h1_dst.set_higgs(1, 0.8, 0.02);
    u_h1_dst.copy_gauge_from(&u_h1_src);
    assert_eq!(u_h1_dst.higgs.phi, u_h1_src.higgs.phi);
    assert_eq!(u_h1_dst.higgs.pi, u_h1_src.higgs.pi);
    assert!((u_h1_dst.higgs.v - u_h1_src.higgs.v).abs() < 1e-12);
    assert!(u_h1_dst.higgs_gauss_residual_parts()[0] < 1e-11);
    u_h1_dst.step_n(2);
    assert!(u_h1_dst.higgs_gauss_residual_parts()[0] < 1e-11);

    let mut u_h2_src = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_h2_src.set_higgs(2, 1.1, 0.05);
    u_h2_src.higgs.gp = 0.24;
    u_h2_src.em.q = 0.5 * u_h2_src.higgs.gp;
    u_h2_src.seed_higgs_random(0.2, 0.08, 19);
    u_h2_src.step_n(2);
    let mut u_h2_dst = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_h2_dst.set_higgs(2, 0.9, 0.03);
    u_h2_dst.copy_gauge_from(&u_h2_src);
    assert_eq!(u_h2_dst.higgs.phi, u_h2_src.higgs.phi);
    assert!((u_h2_dst.higgs.gp - 0.24).abs() < 1e-12 && (u_h2_dst.em.q - 0.12).abs() < 1e-12);
    let g2 = u_h2_dst.higgs_gauss_residual_parts();
    assert!(g2[0] < 1e-11 && g2[1] < 1e-11, "BUG-04: residual Gauss modo 2 tras copia: {g2:?}");

    // 6. BUG-05: higgs_abelian_substep y higgs_doublet_substep no mutan pi antes de validar búferes
    let pi_before_1 = u_h1_dst.higgs.pi.clone();
    let saved_e1 = std::mem::take(&mut u_h1_dst.em.e);
    u_h1_dst.higgs_step();
    assert_eq!(u_h1_dst.higgs.pi, pi_before_1, "BUG-05: higgs_abelian_substep no debe mutar pi si falta em.e");
    u_h1_dst.em.e = saved_e1;

    let pi_before_2 = u_h2_dst.higgs.pi.clone();
    let saved_e2 = std::mem::take(&mut u_h2_dst.em.e);
    u_h2_dst.higgs_step();
    assert_eq!(u_h2_dst.higgs.pi, pi_before_2, "BUG-05: higgs_doublet_substep no debe mutar pi si falta em.e");
    u_h2_dst.em.e = saved_e2;

    // 7. BUG-06: set_dark_photon rechaza modos incompatibles y enforce_dark_photon_cfl no reduce substeps
    let mut u_sm = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_sm.set_scenario(6);
    u_sm.em.substeps = 8;
    u_sm.set_dark_photon(true, 0.3, 1.5);
    assert!(!u_sm.em.dp_active, "BUG-06: set_dark_photon debe rechazarse con SM activo");
    assert_eq!(u_sm.em.substeps, 8, "BUG-06: set_dark_photon no debe degradar em.substeps");
    assert!(!u_sm.take_message().is_empty());

    let mut u_dp = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_dp.set_em(2, 0.5, 0.25);
    u_dp.em.substeps = 8;
    u_dp.set_dark_photon(true, 0.5, 2.0);
    assert!(u_dp.em.dp_active);
    assert_eq!(u_dp.em.substeps, 8, "BUG-06: enforce_dark_photon_cfl no debe recortar substeps de 8 a 4");

    // copy_em_from no copia dark photon sobre Higgs
    u_h1_dst.copy_em_from(&u_dp);
    assert!(!u_h1_dst.em.dp_active, "BUG-06: copy_em_from no debe copiar dark photon sobre Higgs");

    // 8. Exportaciones libres sin estado para sondas en Web Worker coinciden con métodos de instancia
    let u_ref = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let pr_m = u_ref.parametric_resonance(1.4, -0.01, 0.5, 1, 256, 0.0);
    let pr_b = crate::batch::batch_parametric_resonance(1.4, -0.01, 0.5, 1, 256, 0.0);
    assert_eq!(pr_m, pr_b);
    let mut u_ref_m = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let _ = u_ref_m.vortex_radial_bdg(2, 9.5, 2);
    let vb_b = crate::batch::batch_vortex_radial_bdg(2, 9.5, 2);
    assert_eq!(u_ref_m.batch.vortex_bdg, vb_b);
}

#[test]
fn phase22_audit_2026_12_wave1_p0_hardening() {
    use crate::via_c_schwinger2f::{
        estimate_u1_dmrg_bytes, estimate_u1_tdvp_bytes, run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step,
        U1Cmps, U1Mpo, U1MpoSite, U1Mps,
    };

    // 1. P0-1: higgs_adjoint_substep no panica ni muta pi si ym.u/ym.e están vacíos tras OOM
    let mut u_adj = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_adj.set_adjoint_higgs(0.5, 1.0, 0.01);
    assert_eq!(u_adj.higgs.mode, 3);
    u_adj.add_higgs_noise(0.05, 7);
    let pi_before = u_adj.higgs.pi.clone();
    let phi_before = u_adj.higgs.phi.clone();
    let saved_ym_u = std::mem::take(&mut u_adj.ym.u);
    u_adj.higgs_adjoint_substep(0.25);
    assert_eq!(u_adj.higgs.pi, pi_before, "P0-1: higgs_adjoint_substep no debe mutar pi sin ym.u");
    assert_eq!(u_adj.higgs.phi, phi_before, "P0-1: higgs_adjoint_substep no debe mutar phi sin ym.u");
    u_adj.ym.u = saved_ym_u;

    // 2. P0-2: recuperación tras OOM inicial con potential/wall vacíos: imaginary_time_relax no panica
    // aunque potential/wall estén vacíos, y `set_scenario(0)` (ensure_matter_buffers) los recupera.
    let mut u_oom = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_oom.potential = Vec::new();
    u_oom.wall = Vec::new();
    u_oom.has_potential = false;
    u_oom.has_walls = false;
    u_oom.inject_energy_blob(8, 8, 0, 3.0, 4.0);
    u_oom.imaginary_time_relax(2, 0.05);
    assert!(u_oom.total_norm().is_finite() && u_oom.total_norm() > 0.0, "P0-2: imaginary_time_relax sin panic con potential vacío");
    u_oom.step();
    assert!(u_oom.total_norm().is_finite(), "P0-2: step() seguro con potential/wall vacíos");

    u_oom.set_scenario(0);
    assert_eq!(u_oom.potential.len(), u_oom.n, "P0-2: set_scenario(0) debe recuperar potential tras OOM inicial");
    assert_eq!(u_oom.wall.len(), u_oom.n, "P0-2: set_scenario(0) debe recuperar wall tras OOM inicial");
    u_oom.add_barrier(2, 2, 0, 3, 3, 1, 0.4);
    assert!(u_oom.has_potential);
    u_oom.add_wall(10, 10, 0, 2, 2, 1);
    assert!(u_oom.has_walls);

    // 3. P0-3: validación previa a chi_max==0 en run_u1_dmrg, cota en seed_u1 y presupuestos totales
    let oversized_mpo = U1Mpo {
        sites: (0..1025)
            .map(|_| U1MpoSite { dl: 1, dr: 1, terms: Vec::new() })
            .collect(),
    };
    let (e_over, mps_over) = run_u1_dmrg(&oversized_mpo, 0, 1);
    assert!(e_over.is_nan(), "P0-3: run_u1_dmrg debe rechazar l>1024 incluso con chi_max==0");
    assert_eq!(mps_over.l, 0, "P0-3: run_u1_dmrg con MPO inválido debe devolver MPS vacío");
    assert_eq!(U1Mps::seed_u1(2048, 1).l, 0, "P0-3: seed_u1 debe rechazar l>1024");

    // Presupuestos realistas vs casos patológicos (wasm32 = 128 MiB)
    let wasm_cap = 128 * 1024 * 1024;
    let real_dmrg = estimate_u1_dmrg_bytes(64, 7, 64).expect("real dmrg fits usize");
    assert!(real_dmrg < wasm_cap, "P0-3: DMRG realista L=64,chi=64 debe caber en 128 MiB ({real_dmrg})");
    let over_dmrg = estimate_u1_dmrg_bytes(2, 64, 256).expect("over dmrg fits usize");
    assert!(over_dmrg > wasm_cap, "P0-3: DMRG L=2,Dw=64,chi=256 debe exceder 128 MiB ({over_dmrg})");

    let real_tdvp = estimate_u1_tdvp_bytes(32, 7, 48).expect("real tdvp fits usize");
    assert!(real_tdvp < wasm_cap, "P0-3: TDVP realista L=32,chi=48 debe caber en 128 MiB ({real_tdvp})");
    let over_tdvp = estimate_u1_tdvp_bytes(2, 16, 256).expect("over tdvp fits usize");
    assert!(over_tdvp > wasm_cap, "P0-3: TDVP L=2,Dw=16,chi=256 debe exceder 128 MiB ({over_tdvp})");

    // Bypass por dimensión de enlace de entrada enorme con chi_max pequeño en tdvp_2site_step
    let mpo4 = schwinger_2f_exact_mpo(2, 1.0, 1.0, 0.5); // L = 4, max_dw = 7
    let big_d = 1200usize;
    let mut big_mps = U1Cmps {
        l: 4,
        q_bonds: vec![vec![0], vec![1; big_d], vec![0], vec![1], vec![0]],
        tensors: vec![
            vec![crate::util::cx(0.0, 0.0); 2 * big_d],
            vec![crate::util::cx(0.0, 0.0); 2 * big_d],
            vec![crate::util::cx(0.0, 0.0); 2],
            vec![crate::util::cx(0.0, 0.0); 2],
        ],
        center_s: vec![1.0],
        bond_s: vec![vec![1.0]; 5],
    };
    let mut l_env = vec![vec![crate::util::cx(1.0, 0.0)], Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut r_env = vec![
        vec![crate::util::cx(0.0, 0.0); 7],
        vec![crate::util::cx(0.0, 0.0); big_d * 7 * big_d],
        vec![crate::util::cx(0.0, 0.0); 7],
        vec![crate::util::cx(0.0, 0.0); 7],
        vec![crate::util::cx(1.0, 0.0)],
    ];
    assert!(
        !tdvp_2site_step(&mut big_mps, &mpo4, &mut l_env, &mut r_env, 0.1, 8),
        "P0-3: tdvp_2site_step debe rechazar enlaces de entrada enormes aunque chi_max sea pequeño"
    );

    // 4. P0-4: cascada de capacidad conserva norma exacta y tolera has_walls con wall vacío sin panic
    let mut u_cap = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_cap.set_capacity(2.0);
    u_cap.inject_energy_blob(8, 8, 0, 2.0, 40.0);
    let n0 = u_cap.total_norm();
    u_cap.step();
    let n1 = u_cap.total_norm();
    assert!(((n1 - n0) / n0).abs() < 1e-4, "P0-4: capacity_pass debe conservar norma: n0={n0}, n1={n1}");

    // 5. Regresión Lanczos workspace reuse: lanczos_restart_flat debe truncar `cand` al encoger `dim`
    {
        use crate::linalg::{lanczos_real_ground_into, LanczosWorkspace};
        let mut ws = LanczosWorkspace::new();
        let mut out = Vec::new();
        // Primera llamada con dim = 16 iniciando en autovector exacto e_0 (fuerza reinicio y llena cand con len = 16)
        let mut init16 = vec![0.0; 16];
        init16[0] = 1.0;
        let diag16: Vec<f64> = (0..16).map(|i| 5.0 - i as f64).collect();
        let e16 = lanczos_real_ground_into(16, &init16, 16, &mut ws, &mut out, |x, y| {
            for (yi, (&xi, &di)) in y.iter_mut().zip(x.iter().zip(&diag16)) {
                *yi = di * xi;
            }
        });
        assert!((e16 - (-10.0)).abs() < 1e-10, "Lanczos dim=16 con reinicio debe hallar -10.0, obtuvo {e16}");

        // Segunda llamada reutilizando `ws` con dim = 6 < 16 e inicio en autovector exacto e_0 (fuerza reinicio)
        let diag6 = [10.0, -3.5, 2.0, 1.0, 4.0, 7.0];
        let init6 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let e6 = lanczos_real_ground_into(6, &init6, 6, &mut ws, &mut out, |x, y| {
            for (yi, (&xi, &di)) in y.iter_mut().zip(x.iter().zip(&diag6)) {
                *yi = di * xi;
            }
        });
        assert!(
            (e6 - (-3.5)).abs() < 1e-10 && out.len() == 6 && (out[1].abs() - 1.0).abs() < 1e-9,
            "Lanczos reuse al encoger dim (16→6) debe truncar cand y hallar -3.5 exacto: e6={e6}, out={out:?}"
        );
    }
}
