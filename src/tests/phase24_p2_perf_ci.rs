//! Tests de la Fase 24 (`t223`–`t228`) — Suite de regresión de las mejoras P2:
//! - Inicialización perezosa de `Twd::gates`, `FftN<f32>` y `cap_shadow`.
//! - Liberación de memoria al desactivar modos (`set_capacity(0)`, `set_gravity(0)`, `set_em(0)`,
//!   `set_dark_photon(false)`, `clear_external_gravity()`, `hawking_cancel()`).
//! - Reutilización del planificador `em.fft` / `autocorr.planner`, `em_energy()` sin asignaciones y getters `*_len()`.
//! - Equivalencia exacta de `integrated_autocorr_time` vía FFT O(n log n) frente a la suma directa.
//! - Reutilización de `Yee4Scratch`, barrido reducido en `mps_interacting_lightcone`, caché de adyacencia
//!   Ising en `via_b_causal_pt` y ausencia de regresiones en `weyl`/`bosons`.

use crate::mps::mps_interacting_lightcone;
use crate::research_io::integrated_autocorr_time;
use crate::rng::SplitMix64;
use crate::via_a_qca4::run_via_a_coupled_yee4_3d;
use crate::via_b_causal_pt::{run_parallel_tempering_2d, VIA_B_BETAS};
use crate::QuantumSpacetimeUniverse;

#[test]
fn t223_lazy_twd_fft_and_cap_shadow() {
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    assert!(u.scenario_state.twd().is_none(), "Twd debe estar ausente (ScenarioState::Base) en new()");
    assert!(u.fft.is_none(), "FftN<f32> debe ser perezoso en new()");
    assert!(u.cap_shadow.is_empty(), "cap_shadow debe ser perezoso en new()");

    // Métodos de consulta TWD funcionan sin gates previamente inicializados
    let w_e = u.twd_wilson_dirac_energy(0.2, 0.1, 0.0);
    assert!(w_e.is_finite() && w_e > 0.0);
    let spec = u.twd_cell_spectrum(0.1, 0.2, 0.0, false);
    assert_eq!(spec.len(), 32);
    assert!(spec.iter().all(|v| v.is_finite()));
    assert!(u.scenario_state.twd().is_none(), "consultas &self no deben inicializar Twd");

    // Activar escenario 7 en 3D par inicializa ScenarioState::WilsonDirac3d y twd.gates
    let mut u3 = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    assert!(u3.scenario_state.twd().is_none());
    u3.set_scenario_twd(0.1, 1.0, 0.3, 0.2, true);
    assert!(u3.scenario_state.twd().and_then(|t| t.gates.as_ref()).is_some());
    u3.step_n(2);
    assert!(u3.twd_gauss_residual() < 1e-12);

    // compute_power_spectrum inicializa fft bajo demanda; set_capacity(0) libera cap_shadow
    u.inject_energy_blob(8, 8, 0, 1.5, 100.0);
    u.set_capacity(0.5);
    u.step_n(2);
    assert!(!u.cap_shadow.is_empty(), "cap_shadow debe asignarse cuando actúa capacity_pass");
    u.set_capacity(0.0);
    assert!(u.cap_shadow.is_empty() && u.cap_shadow.capacity() == 0, "set_capacity(0) debe liberar cap_shadow");
    u.compute_power_spectrum();
    assert!(u.fft.is_some(), "compute_power_spectrum debe inicializar fft");
}

#[test]
fn t224_memory_release_on_mode_disable() {
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);

    // 1. Gravedad: asignar en modo 2 y liberar en modo 0
    u.set_gravity(2, 0.05);
    assert_eq!(u.grav.phi.len(), 64);
    assert_eq!(u.grav.phi_prev.len(), 64);
    u.set_gravity(0, 0.05);
    assert!(u.grav.phi.is_empty() && u.grav.phi.capacity() == 0);
    assert!(u.grav.phi_prev.is_empty() && u.grav.phi_prev.capacity() == 0);
    assert!(u.grav.gbuf.is_empty() && u.grav.poisson_kernel.is_empty());

    // Gravedad externa se conserva hasta clear_external_gravity()
    u.add_frozen_source(4.0, 4.0, 0.0, 5.0, 1.5);
    assert!(u.grav.has_ext && u.grav.phi_ext.len() == 64);
    u.clear_external_gravity();
    assert!(!u.grav.has_ext && u.grav.phi_ext.is_empty() && u.grav.phi_ext.capacity() == 0);

    // 2. EM + fotón oscuro: liberar dp_* al apagar dp y em.* al apagar EM
    u.set_em(2, 0.5, 0.25);
    u.set_dark_photon(true, 0.2, 0.1);
    assert!(!u.em.a.is_empty() && !u.em.e.is_empty() && !u.em.dp_a.is_empty());
    u.set_dark_photon(false, 0.0, 0.0);
    assert!(u.em.dp_a.is_empty() && u.em.dp_e.is_empty() && u.em.dp_force.is_empty());
    u.set_em(0, 0.5, 0.25);
    assert!(u.em.a.is_empty() && u.em.a.capacity() == 0);
    assert!(u.em.e.is_empty() && u.em.e.capacity() == 0);
    assert!(u.em.j.is_empty() && u.em.cbuf.is_empty());

    // 3. Hawking cancel libera el trabajo parcial
    u.set_scenario(10);
    u.set_analog_setup(1);
    assert!(u.hawking_begin(0, 0, 200, 16));
    assert!(u.an.job.is_some());
    u.hawking_cancel();
    assert!(u.an.job.is_none());
}

#[test]
fn t225_cached_fft_reuse_and_zero_alloc_em_energy() {
    // 1. Verificar em_energy() sin asignaciones frente a cálculo de referencia con fuerza explícita (lineal y compacto)
    for &compact in &[false, true] {
        let mut u = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
        u.set_em(2, 0.4, 0.2);
        u.em.compact = compact;
        u.set_field_substeps(2);
        u.seed_gluon_bath(0.35, 123);
        assert!(u.fft.is_some(), "seed_gluon_bath debe dejar fft cacheado");
        u.step_n(3);
        let got = u.em_energy();

        // Referencia explícita
        let n = u.n;
        let dim = u.dim;
        let links = dim * n;
        let s = u.em.substeps as f64;
        let q = u.em.q;
        let mut force = vec![0.0f64; links];
        let mut b2 = 0.0;
        for a in 0..dim {
            for b in (a + 1)..dim {
                for i in 0..n {
                    let ia = u.nb(i, a, 1);
                    let ib = u.nb(i, b, 1);
                    let bb = u.em.a[a * n + i] + u.em.a[b * n + ia] - u.em.a[a * n + ib] - u.em.a[b * n + i];
                    b2 += if compact { 2.0 * (1.0 - (q * bb).cos()) / (q * q) } else { bb * bb };
                    let p = if compact { (q * bb).sin() / q } else { bb };
                    force[a * n + i] += p;
                    force[b * n + ia] += p;
                    force[a * n + ib] -= p;
                    force[b * n + i] -= p;
                }
            }
        }
        let ks = u.em.kappa / s;
        let e2: f64 = u.em.e.iter().zip(&force).map(|(&e, &f)| e * (e + ks * f)).sum();
        let want = 0.5 * e2 + 0.5 * u.em.kappa * b2;
        assert!((got - want).abs() < 1e-11 * want.abs().max(1.0), "em_energy(compact={compact}): got={got} vs want={want}");

        // Getters de longitud FFI seguros
        u.compute_field_energy_density();
        assert_eq!(u.field_energy_density_len(), n as u32);
    }

    // 2. Reutilización de em.fft en Dirac 2D, Spinor 3D, Light y planner en AutoCorr
    let mut ud = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    ud.set_scenario(2);
    ud.inject_dirac_packet(8.0, 8.0, 3.0, 0.4, 0.0, 1);
    let pop2 = ud.dirac_band_population();
    assert!(pop2 > 0.85 && pop2 <= 1.0001 && ud.fft.is_some(), "Dirac 2D pop2={pop2}, fft={}", ud.fft.is_some());

    let mut us = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    us.set_scenario(2);
    us.inject_dirac_packet_3d(3.0, 3.0, 3.0, 1.2, 0.3, 0.0, 0.0, 1, 0);
    let pop3 = us.spinor_band_population();
    let curv = us.spinor_mean_curvature(0);
    let fm = us.static_charge_field_mean(3.0, 3.0, 3.0, 1.0, 1.0, 0);
    assert!(pop3 > 0.8 && curv.is_finite() && fm.is_finite() && us.fft.is_some());

    let mut ua = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    ua.inject_energy_blob(4, 4, 0, 1.5, 5.0);
    ua.start_autocorrelation(1);
    ua.step_n(12);
    assert!(ua.autocorrelation_spectrum() > 0 && ua.autocorr.bins > 0);
    let sc = ua.analyze_solitons();
    assert_eq!(ua.soliton_stats_len(), 12 * sc);
}

#[test]
fn t226_fft_autocorrelation_matches_direct_sum() {
    let direct_tau = |xs: &[f64]| -> f64 {
        let n = xs.len();
        let mu = xs.iter().sum::<f64>() / n as f64;
        let c0: f64 = xs.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / n as f64;
        let mut tau = 0.5;
        for lag in 1..=(n / 3) {
            let cnt = n - lag;
            let mut num = 0.0;
            for i in 0..cnt {
                num += (xs[i] - mu) * (xs[i + lag] - mu);
            }
            let rho = (num / cnt as f64) / c0;
            if rho <= 0.0 {
                break;
            }
            tau += rho;
            if lag as f64 >= 6.0 * tau {
                break;
            }
        }
        tau.max(0.5)
    };

    let mut rng = SplitMix64::new(0xFA57_A070);
    for &n in &[256usize, 1024] {
        let mut xs = Vec::with_capacity(n);
        let mut x = 0.0f64;
        for _ in 0..n {
            x = 0.8 * x + rng.gauss();
            xs.push(x + 12.5);
        }
        let got = integrated_autocorr_time(&xs);
        let want = direct_tau(&xs);
        assert!(
            (got - want).abs() < 1e-11,
            "FFT autocorr divergió en n={n}: got={got}, want={want}"
        );
    }

    // Propagación de NaN en serie no finita
    let mut bad = vec![1.0; 300];
    bad[42] = f64::NAN;
    assert!(integrated_autocorr_time(&bad).is_nan());
}

#[test]
fn t227_mps_half_sweep_and_via_a_yee4_scratch_reuse() {
    // 1. mps_interacting_lightcone con normalize_right_and_sweep_left mantiene velocidad de Fermi y entropía
    let res = mps_interacting_lightcone(12, 1.0, 0.0, 12, 0.08, 16);
    assert_eq!(res.len(), 5);
    assert!(res.iter().all(|v| v.is_finite()), "mps_interacting_lightcone no finito: {res:?}");
    assert!((res[1] - 2.0).abs() < 1e-9 && res[0] > 1.2 && res[0] < 2.8, "v_front fuera de rango: {res:?}");

    // 2. run_via_a_coupled_yee4_3d con Yee4Scratch reutilizado mantiene Gauss exacto y baja deriva energética
    let y4 = run_via_a_coupled_yee4_3d(0.25);
    assert!(y4.len() >= 13 && y4.iter().all(|v| v.is_finite()));
    assert!(y4[1] < 1e-12, "Gauss Yee-4 roto: {}", y4[1]);
    assert!(y4[4] < 1.0 && y4[5] < 1.0, "Yee-2 debe ser sublumínico (leapfrog simétrico): {}, {}", y4[4], y4[5]);
    assert!(y4[11] < 1e-4, "deriva energía Yee-4 excesiva: {}", y4[11]);
    assert!(y4[12] > 40.0, "mejora de anisotropía Yee-4 a igual |k| insuficiente: {}", y4[12]);
}

#[test]
fn t228_ising_adj_cache_and_weyl_boson_hotloops() {
    // 1. Parallel Tempering Ising con caché de adyacencia `adj_cache`
    let pt = run_parallel_tempering_2d(12, &VIA_B_BETAS, 120, -1, 0x1514_0001);
    assert!(
        pt.swap_acceptance > 0.1 && pt.swap_acceptance < 0.98,
        "swap_acceptance Ising fuera de rango: {}",
        pt.swap_acceptance
    );
    assert!(pt.replicas.iter().all(|r| r.s_mean.is_finite() && r.dmm_mean.is_finite()));

    // 2. weyl_adiabatic_branch con vector de columna reutilizado
    let mut uw = QuantumSpacetimeUniverse::new(4, 4, 1, 0.0, 0.0, 1.0);
    uw.set_scenario(3);
    let br = uw.weyl_adiabatic_branch(0.0, 0.6, 0.3, 0.0);
    assert!(br.len() >= 6 && br.iter().all(|v| v.is_finite()));

    // 3. bos_seed_links con array en pila (sin Vec por enlace)
    let mut ub = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    ub.set_higgs(2, 1.0, 0.1);
    ub.set_uniform_em_b(1, 0.05);
    let g = ub.higgs_gauss_residuals();
    assert!(g[0].is_finite() && g[0] < 1e-10 && g[1].is_finite() && g[1] < 1e-10);
}

#[test]
fn t264_p2_render_scratch_phase_cache_and_sm_parity() {
    // 1. RenderScratch::ensure_gauge_b solo asigna gauge_b en 2D modo 4 (ahorro de ~22 MiB en 1024²)
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u.set_em(1, 0.5, 0.25);
    u.set_uniform_magnetic_field(1);
    u.set_render_mode(4);
    u.render_rgba();
    assert_eq!(u.render_scratch.gauge_b.len(), 256);
    assert!(u.render_scratch.best_e.is_empty() && u.render_scratch.best_e.capacity() == 0);
    assert!(u.render_scratch.bright.is_empty() && u.render_scratch.bright.capacity() == 0);

    // 2. reset_lab_buffers() libera fft, cbuf, em.fft, sol.labels, render_scratch y spectrum_scratch
    u.inject_energy_blob(8, 8, 0, 2.0, 8.0);
    u.compute_power_spectrum();
    u.analyze_solitons();
    assert!(u.fft.is_some() && !u.cbuf.is_empty() && !u.sol.labels.is_empty());
    u.reset_lab_buffers();
    assert!(u.fft.is_none());
    assert!(u.cbuf.is_empty() && u.cbuf.capacity() == 0);
    assert!(u.fft.is_none());
    assert!(u.sol.labels.is_empty() && u.sol.labels.capacity() == 0);
    assert!(u.render_scratch.gauge_b.is_empty() && u.render_scratch.gauge_b.capacity() == 0);

    // 3. Caché sw.ph_valid / em.phase_gen en U(1) estático e invalidación al mutar A
    let mut uw = QuantumSpacetimeUniverse::new(8, 8, 1, 0.0, 0.0, 1.0);
    uw.set_scenario(3);
    uw.set_em(1, 1.0, 0.25);
    uw.set_uniform_magnetic_field(1);
    uw.inject_dirac_packet_3d(4.0, 4.0, 0.0, 1.5, 0.2, 0.0, 0.0, 1, 0);
    uw.step();
    assert!(uw.sw.ph_valid && uw.sw.ph_gen == uw.em.phase_gen);
    let gen_before = uw.em.phase_gen;
    uw.step();
    assert_eq!(uw.em.phase_gen, gen_before, "U(1) estático sin E uniforme no debe invalidar phase_gen");
    uw.set_link_a(0, 2, 2, 0, 0.35);
    assert_ne!(uw.em.phase_gen, gen_before, "mutar em.a debe incrementar phase_gen");
    uw.step();
    assert_eq!(uw.sw.ph_gen, uw.em.phase_gen);

    // 4. Modelo Estándar 3D: sm_hop_axis contiguo (z, y, x) conserva norma y ley de Gauss;
    //    con bosons_dynamic=false y reaction=true, higgs.pi no cambia.
    let mut usm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.0, 0.0, 1.0);
    usm.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8);
    usm.seed_sm_random(0.15, 234);
    usm.sm_store_gauss_reference();
    let n0: f64 = usm.sm.psi.iter().map(|v| v * v).sum();
    usm.step_n(3);
    let n1: f64 = usm.sm.psi.iter().map(|v| v * v).sum();
    let g = usm.sm_gauss_residuals();
    assert!((n1 - n0).abs() < 1e-11 * n0.max(1.0), "norma SM 3D no conservada: {n0} vs {n1}");
    assert!(g.iter().all(|&v| v.is_finite() && v < 1e-11), "Gauss SM 3D roto: {g:?}");

    usm.set_sm_bosons_dynamic(false);
    usm.set_sm_higgs_reaction(true);
    let pi_before = usm.higgs.pi.clone();
    usm.step_n(2);
    assert_eq!(usm.higgs.pi, pi_before, "higgs.pi no debe alterarse cuando bosons_dynamic=false");

    // 5. centroid_axis envuelve center[axis] para evitar cancelación catastrófica con coordenadas f64 grandes
    let mut uc = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uc.inject_energy_blob(5, 7, 0, 1.0, 4.0);
    uc.inject_energy_blob(6, 7, 0, 1.0, 0.5);
    let c_small = uc.centroid_axis(0, 1, Some(([5.0, 7.0, 0.0], 3.0)));
    let c_huge = uc.centroid_axis(0, 1, Some(([5.0 + 16.0 * 1.0e14, 7.0, 0.0], 3.0)));
    assert!((c_small - 5.0).abs() > 0.05 && (c_small - c_huge).abs() < 1e-12, "centroid_axis perdió precisión: {c_small} vs {c_huge}");

    // 6. max_density_in_sphere propaga NaN
    let nan_off = uc.idx(5, 7, 0) * uc.stride();
    uc.buffer_read[nan_off] = f32::NAN;
    assert!(uc.max_density_in_sphere(5.0, 7.0, 0.0, 2.0).is_nan());

    // 7. FftN::new valida checked_mul(TILE) antes de planificar
    let bad_fft = crate::fftn::FftN::new(1, usize::MAX / 2, 1);
    assert_eq!(bad_fft.w, 0);
}

#[test]
fn t235_p2_bootstrap_u1_contraction_and_provenance() {
    use crate::mps::{schwinger_string_breaking_mps, SchwingerStringConfig};
    use crate::research_io::{block_bootstrap_mean_err, build_provenance_json_fields, RESEARCH_SCHEMA_VERSION};
    use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo};

    // 1. block_bootstrap_mean_err: rechaza NaN/Inf y coincide con suma directa O(n_boot*n)
    let mut bad = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    bad[3] = f64::NAN;
    let (bm, be) = block_bootstrap_mean_err(&bad, 2, 100, 7);
    assert!(bm.is_nan() && be.is_nan(), "NaN debe devolver (NaN, NaN): ({bm}, {be})");
    bad[3] = f64::INFINITY;
    let (im, ie) = block_bootstrap_mean_err(&bad, 2, 100, 7);
    assert!(im.is_nan() && ie.is_nan(), "Inf debe devolver (NaN, NaN): ({im}, {ie})");

    let mut rng = SplitMix64::new(0xB007_2026);
    let xs: Vec<f64> = (0..120).map(|_| 1.0e6 + rng.gauss()).collect();
    let (m_fast, e_fast) = block_bootstrap_mean_err(&xs, 6, 200, 42);
    // Referencia directa usando el mismo flujo PRNG
    let n = xs.len();
    let b = 6usize;
    let n_blocks = n.div_ceil(b);
    let max_start = n - b + 1;
    let mut rng_ref = SplitMix64::new(42 ^ 0xB007_574A);
    let mut samples = Vec::with_capacity(200);
    for _ in 0..200 {
        let mut acc = 0.0;
        let mut taken = 0usize;
        for _ in 0..n_blocks {
            let st = rng_ref.next_usize_bounded(max_start);
            let len = b.min(n - taken);
            for k in 0..len {
                acc += xs[st + k];
            }
            taken += len;
        }
        samples.push(acc / taken as f64);
    }
    let (_, e_ref) = crate::research_io::mean_and_std(&samples);
    assert!((m_fast - xs.iter().sum::<f64>() / n as f64).abs() < 1e-9);
    assert!((e_fast - e_ref).abs() < 1e-8, "bootstrap prefix-sum divergió: fast={e_fast} vs ref={e_ref}");

    // 2. Contracción por bloques de carga U(1) en U1Mps reproduce la energía exacta del MPO Schwinger 2f
    let mpo = schwinger_2f_exact_mpo(4, 1.0, 0.45, 0.60);
    let (e_dmrg, mps) = run_u1_dmrg(&mpo, 24, 4);
    assert!(e_dmrg.is_finite() && e_dmrg < -1.0, "U1-DMRG falló: {e_dmrg}");
    assert!(mps.entanglement_at(4).is_finite());

    // 3. schwinger_string_breaking_mps con normalize_right_and_sweep_left(true) conserva energía real
    let sb = schwinger_string_breaking_mps(SchwingerStringConfig {
        l: 8,
        w: 0.8,
        m: 0.15,
        j_coup: 0.9,
        dist: 4,
        chi_max: 16,
        dt: 0.05,
        steps: 10,
    });
    assert!(sb.len() >= 8 && sb.iter().all(|v| v.is_finite()));
    assert!((sb[6] - sb[5]).abs() < 0.05 * sb[5].abs().max(1.0), "deriva de energía MPS excesiva: {} -> {}", sb[5], sb[6]);

    // 4. Metadatos de proveniencia JSON válidos y no vacíos
    let prov = build_provenance_json_fields();
    assert!(prov.contains(&format!("\"schema_version\": \"{RESEARCH_SCHEMA_VERSION}\"")));
    assert!(prov.contains("\"crate_version\": \""));
    assert!(prov.contains("\"git_sha\": \""));
    assert!(prov.contains("\"rustc_version\": \""));
}

#[test]
fn t236_p2_audit_sm_scratch_openq_linalg_render_and_io() {
    use crate::linalg::{expm_c64, jacobi_symmetric, svd_complex_tall, svd_real_tall};
    use crate::mps::Mps;
    use crate::open_quantum::{
        run_reverse_physics_lindblad_measurement, run_wigner_open_oscillator, WignerOscConfig,
    };
    use crate::via_b_causal_pt::{eval_2order_bd_and_sj, OrderEvalScratch};
    use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo, U1Cmps};
    use rustfft::num_complex::Complex;

    let cx = |re: f64, im: f64| Complex::new(re, im);

    // 1. H-15: SmHopScratch reutiliza capacidad entre pasos y se libera al salir del escenario SM
    let mut usm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    usm.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8);
    usm.inject_sm_packet(0, 2.0, 2.0, 2.0, 1.0, 0.2, 0.0, 0.0, 0);
    usm.step();
    let cap_plane_1 = usm.sm.hop_scratch.plane.capacity();
    let cap_last_1 = usm.sm.hop_scratch.plane_last.capacity();
    let cap_row_1 = usm.sm.hop_scratch.row_a.capacity();
    assert!(cap_plane_1 >= 16 && cap_last_1 >= 16 && cap_row_1 >= 4, "H-15: scratch SM debe reservarse");
    usm.step_n(4);
    assert_eq!(usm.sm.hop_scratch.plane.capacity(), cap_plane_1, "H-15: sin realojamientos en plane");
    assert_eq!(usm.sm.hop_scratch.plane_last.capacity(), cap_last_1, "H-15: sin realojamientos en plane_last");
    assert_eq!(usm.sm.hop_scratch.row_a.capacity(), cap_row_1, "H-15: sin realojamientos en row_a");
    usm.set_scenario(0);
    assert_eq!(usm.sm.hop_scratch.plane.capacity(), 0, "H-15: scratch SM debe liberarse al cambiar escenario");

    // 2. M-10: Mps en forma canónica derecha coincide exactamente con el barrido general build_right_envs
    let mut mps_rc = Mps::neel_vacuum(8);
    let q_ext = vec![0i32; 8];
    let gate = crate::mps::xxz_gate(cx(0.0, 0.15), 1.0, 0.3);
    for site in [0usize, 2, 4, 6, 1, 3, 5] {
        let mut t = [cx(0.0, 0.0); 4];
        for k in 0..4 {
            t[k] = gate[k * 4 + k];
        }
        mps_rc.apply_one_site(site, &[t[0], cx(0.1, 0.05), cx(-0.1, 0.05), t[3]]);
    }
    mps_rc.apply_schwinger_electric_mpo(cx(0.0, 0.08), &q_ext, 12, 1e-12);
    mps_rc.canonicalize_and_normalize();
    assert!(mps_rc.right_canonical);
    let sz_fast = mps_rc.expect_sz();
    let (e_fast, ef_fast) = mps_rc.schwinger_energy(1.0, 0.2, 0.5, &q_ext);
    let mps_gen = Mps {
        l: mps_rc.l,
        a: mps_rc.a.clone(),
        dl: mps_rc.dl.clone(),
        dr: mps_rc.dr.clone(),
        bond_s: mps_rc.bond_s.clone(),
        right_canonical: false,
        scratch: Default::default(),
    };
    let sz_gen = mps_gen.expect_sz();
    let (e_gen, ef_gen) = mps_gen.schwinger_energy(1.0, 0.2, 0.5, &q_ext);
    for (a, b) in sz_fast.iter().zip(&sz_gen) {
        assert!((a - b).abs() < 1e-13, "M-10 Mps expect_sz mismatch: {a} vs {b}");
    }
    assert!((e_fast - e_gen).abs() < 1e-12, "M-10 Mps schwinger_energy mismatch: {e_fast} vs {e_gen}");
    for (a, b) in ef_fast.iter().zip(&ef_gen) {
        assert!((a - b).abs() < 1e-13, "M-10 Mps e_field mismatch: {a} vs {b}");
    }

    // 2b. M-10: U1Cmps::local_occupations_right_canonical coincide con local_occupations general
    let mpo4 = schwinger_2f_exact_mpo(4, 1.0, 0.45, 0.5);
    let (_, gs4) = run_u1_dmrg(&mpo4, 16, 3);
    let gs4_c = U1Cmps::from_real(&gs4);
    let occ_fast = gs4_c.local_occupations_right_canonical();
    let occ_gen = gs4_c.local_occupations();
    assert_eq!(occ_fast.len(), occ_gen.len());
    for (a, b) in occ_fast.iter().zip(&occ_gen) {
        assert!((a - b).abs() < 1e-13, "M-10 U1Cmps occ mismatch: {a} vs {b}");
    }

    // 2c. M-10: solución espectral analítica de medida Lindblad y vía diagonal/densa CPTP
    let lm = run_reverse_physics_lindblad_measurement(2.5, 12.0);
    assert!(lm[0] < 1e-6 && lm[1] < 1e-13 && lm[2] < 1e-13 && lm[6] < 1e-13 && lm[7] < 1e-13, "M-10 Lindblad exacto: {:?}", &lm[..9]);
    let (w_diag, _) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 1.0, xi: 0.0, g3: 0.0, g4: 0.0, gamma_phi: 0.0, gamma_th: 0.5, n_th: 1.5,
        init_kind: 2, alpha0: 1.2, t_max: 2.0, steps: 20, grid_n: 20, lim: 4.0,
    });
    let (w_diag_ref, _) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 1.0, xi: 0.0, g3: 1e-14, g4: 0.0, gamma_phi: 0.0, gamma_th: 0.5, n_th: 1.5,
        init_kind: 2, alpha0: 1.2, t_max: 2.0, steps: 20, grid_n: 20, lim: 4.0,
    });
    assert!(w_diag.iter().all(|v| v.is_finite()) && w_diag[6] < 1e-12 && w_diag[2] <= 1.0 + 1e-5, "M-10 vía diagonal: {:?}", w_diag);
    for (k, (&a, &b)) in w_diag.iter().zip(&w_diag_ref).enumerate() {
        assert!((a - b).abs() < 1e-9, "M-10 diagonal vs densa mismatch idx={k}: {a} vs {b}");
    }
    let (w_anh, _) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 1.0, xi: 0.2, g3: 0.1, g4: 0.15, gamma_phi: 0.3, gamma_th: 0.2, n_th: 0.5,
        init_kind: 1, alpha0: 0.8, t_max: 1.0, steps: 20, grid_n: 20, lim: 4.0,
    });
    assert!(w_anh.iter().all(|v| v.is_finite()) && w_anh[6] < 1e-12 && w_anh[2] <= 1.0 + 1e-5, "M-10 vía densa: {:?}", w_anh);

    // 3. M-11: Householder+QL en jacobi_symmetric, SVD con col_norm2 y Paterson-Stockmeyer en expm_c64
    let mut rng = SplitMix64::new(0x52_2026);
    let n_sym = 20usize;
    let mut sym = vec![0.0f64; n_sym * n_sym];
    for i in 0..n_sym {
        for j in i..n_sym {
            let v = rng.gauss();
            sym[i * n_sym + j] = v;
            sym[j * n_sym + i] = v;
        }
    }
    let (evals, evecs) = jacobi_symmetric(&sym, n_sym);
    assert_eq!(evals.len(), n_sym);
    for w in evals.windows(2) {
        assert!(w[0] <= w[1] + 1e-14, "M-11 autovalores no ordenados: {:?}", evals);
    }
    for (k, &lam) in evals.iter().enumerate() {
        let vk = &evecs[k];
        let mut res = 0.0f64;
        for i in 0..n_sym {
            let av: f64 = (0..n_sym).map(|j| sym[i * n_sym + j] * vk[j]).sum();
            res = res.max((av - lam * vk[i]).abs());
        }
        assert!(res < 1e-11, "M-11 jacobi_symmetric residuo alto: {res}");
    }
    let mut mat_r = vec![0.0f64; 10 * 6];
    for v in &mut mat_r {
        *v = rng.gauss();
    }
    let (ur, sr, vtr) = svd_real_tall(&mat_r, 10, 6);
    for i in 0..10 {
        for j in 0..6 {
            let rec: f64 = (0..6).map(|k| ur[i * 6 + k] * sr[k] * vtr[k * 6 + j]).sum();
            assert!((rec - mat_r[i * 6 + j]).abs() < 1e-11, "M-11 SVD real err");
        }
    }
    let mut mat_c = vec![cx(0.0, 0.0); 8 * 5];
    for z in &mut mat_c {
        *z = cx(rng.gauss(), rng.gauss());
    }
    let (uc, sc, vhc) = svd_complex_tall(&mat_c, 8, 5);
    for i in 0..8 {
        for j in 0..5 {
            let rec: Complex<f64> = (0..5).map(|k| uc[i * 5 + k] * sc[k] * vhc[k * 5 + j]).sum();
            assert!((rec - mat_c[i * 5 + j]).norm() < 1e-11, "M-11 SVD compleja err");
        }
    }
    let n_ex = 8usize;
    let mut ih = vec![cx(0.0, 0.0); n_ex * n_ex];
    let mut m_ih = vec![cx(0.0, 0.0); n_ex * n_ex];
    for i in 0..n_ex {
        let diag = rng.gauss();
        ih[i * n_ex + i] = cx(0.0, diag);
        m_ih[i * n_ex + i] = cx(0.0, -diag);
        for j in (i + 1)..n_ex {
            let z = cx(rng.gauss(), rng.gauss());
            ih[i * n_ex + j] = cx(0.0, 1.0) * z;
            ih[j * n_ex + i] = cx(0.0, 1.0) * z.conj();
            m_ih[i * n_ex + j] = -ih[i * n_ex + j];
            m_ih[j * n_ex + i] = -ih[j * n_ex + i];
        }
    }
    let ep = expm_c64(&ih, n_ex);
    let em = expm_c64(&m_ih, n_ex);
    for i in 0..n_ex {
        for j in 0..n_ex {
            let prod: Complex<f64> = (0..n_ex).map(|k| ep[i * n_ex + k] * em[k * n_ex + j]).sum();
            let target = if i == j { cx(1.0, 0.0) } else { cx(0.0, 0.0) };
            assert!((prod - target).norm() < 1e-12, "M-11 expm_c64 exp(iH)exp(-iH) != I");
        }
    }

    // 4. M-12: atajo c_mass == 0.0 en Vía B, centroide 1D en light.rs y render_rgba con gamma rápido
    let perm = [2usize, 0, 5, 1, 7, 3, 6, 4];
    let mut b_sc = OrderEvalScratch::new(perm.len(), true);
    let m0 = eval_2order_bd_and_sj(&perm, 0.0, true, &mut b_sc);
    let meps = eval_2order_bd_and_sj(&perm, 1e-12, true, &mut b_sc);
    assert!((m0.s_bd - meps.s_bd).abs() < 1e-14 && (m0.s_mat - meps.s_mat).abs() < 1e-12, "M-12 c_mass=0 mismatch: {:?} vs {:?}", m0, meps);

    let mut u_light = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_light.set_scenario(4);
    u_light.inject_light_packet(5.0, 9.0, 2.5, 2.0, 0.3);
    let cen = u_light.light_circular_centroid();
    // Verificación exacta contra suma 2D directa (sin marginalización)
    let lpsi = &u_light.scenario_state.light().expect("escenario luz activo").psi;
    let (lw, lh) = (16usize, 16usize);
    let ln = lw * lh;
    let (mut cxs, mut sxs, mut cys, mut sys) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..ln {
        let e = lpsi[i].norm_sqr() + lpsi[ln + i].norm_sqr();
        let ax = 2.0 * std::f64::consts::PI * (i % lw) as f64 / lw as f64;
        let ay = 2.0 * std::f64::consts::PI * (i / lw) as f64 / lh as f64;
        cxs += e * ax.cos();
        sxs += e * ax.sin();
        cys += e * ay.cos();
        sys += e * ay.sin();
    }
    let ref_cx = (sxs.atan2(cxs) * lw as f64 / (2.0 * std::f64::consts::PI)).rem_euclid(lw as f64);
    let ref_cy = (sys.atan2(cys) * lh as f64 / (2.0 * std::f64::consts::PI)).rem_euclid(lh as f64);
    assert!((cen[0] - ref_cx).abs() < 1e-13 && (cen[1] - ref_cy).abs() < 1e-13, "M-12 light_circular_centroid mismatch: {:?} vs [{ref_cx}, {ref_cy}]", cen);

    let mut u_ren = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_ren.inject_energy_blob(8, 8, 0, 2.0, 0.8);
    for g in [0.5f32, 1.0, 2.0, 0.7] {
        u_ren.set_brightness_gamma(g);
        u_ren.render_rgba();
        assert!(u_ren.image.iter().step_by(4).any(|&r| r > 0), "M-12 render_rgba vacío con gamma={g}");
    }

    // 5. M-03: write_research_file_in_dir rechaza escribir sobre un directorio existente en temp_dir (con guarda RAII)
    #[cfg(not(target_arch = "wasm32"))]
    {
        let base_tmp = std::env::temp_dir().join(format!("qca_p2_dir_guard_{}", std::process::id()));
        let dir_path = base_tmp.join("existing_dir");
        let _ = std::fs::create_dir_all(&dir_path);
        let _guard = crate::tests::common::TempPathGuard(base_tmp.clone());
        let res = crate::research_io::write_research_file_in_dir(&base_tmp, "existing_dir", "should_fail");
        assert!(res.is_err(), "M-03: write_research_file_in_dir debe rechazar sobrescribir un directorio");
    }
}

#[test]
fn t275_p2_audit_round3_fixes() {
    use crate::fftn::FftN;
    use crate::linalg::{lanczos_real_ground, lanczos_real_tridiag};
    use crate::mps::Mps;
    use crate::twd::{twd_layer, TwdBox, TwdGates};
    use crate::via_a_qca4::{maxwell_3d_substeps_reference, maxwell_3d_substeps_scratch};
    use rustfft::num_complex::Complex;

    // 1. P2-4: twd_layer rechaza dimensiones impares o índices fuera de rango sin pánico
    let unit_twist = [Complex::new(1.0, 0.0); 3];
    let odd_box = TwdBox { dims: [3, 4, 4], twist: unit_twist };
    let gates = TwdGates::new(0.1, 1.0, 0.2);
    let mut psi_odd = vec![Complex::new(1.0, 0.0); 4 * odd_box.n()];
    let before_odd = psi_odd.clone();
    twd_layer(&mut psi_odd, &odd_box, 0, 0, &gates.g0[0], &[], None);
    assert_eq!(psi_odd, before_odd, "P2-4: twd_layer debe ignorar cajas con lados impares sin pánico");
    let even_box = TwdBox { dims: [4, 4, 4], twist: unit_twist };
    let mut psi_even = vec![Complex::new(1.0, 0.0); 4 * even_box.n()];
    let before_even = psi_even.clone();
    twd_layer(&mut psi_even, &even_box, 3, 0, &gates.g0[0], &[], None);
    twd_layer(&mut psi_even, &even_box, 0, 2, &gates.g0[0], &[], None);
    assert_eq!(psi_even, before_even, "P2-4: twd_layer debe rechazar j>=3 y p>=2");

    // 2. P2-5: seed_thomas_fermi rechaza 2D y g>=0; en 3D con g<0 y EM dinámico sincroniza Gauss
    let mut u2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, -0.05, 1.0);
    u2.set_gravity(1, 0.05);
    assert!(u2.seed_thomas_fermi(0.5).iter().all(|v| v.is_nan()), "seed_thomas_fermi debe rechazarse en 2D");
    let mut u3_att = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.05, 1.0);
    u3_att.set_gravity(1, 0.05);
    assert!(u3_att.seed_thomas_fermi(0.5).iter().all(|v| v.is_nan()), "seed_thomas_fermi debe rechazar g >= 0");
    let mut u3_rep = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, -0.05, 1.0);
    u3_rep.set_gravity(1, 0.05);
    u3_rep.set_em(2, 0.004, 0.25);
    let tf_ok = u3_rep.seed_thomas_fermi(0.5);
    assert!(tf_ok.iter().all(|v| v.is_finite()) && tf_ok[0] > 0.0, "seed_thomas_fermi 3D repulsivo debe tener éxito: {tf_ok:?}");
    assert!(
        u3_rep.gauss_residual() < 1e-9,
        "seed_thomas_fermi debe sincronizar la ley de Gauss U(1): residual={}",
        u3_rep.gauss_residual()
    );

    // 3. P2-5: spinor_tube_stats devuelve [0, NaN] vacío y respeta modo partículas distinguibles
    let mut us = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    us.set_scenario(2);
    let empty_stats = us.spinor_tube_stats(4.0, 4.0, 2.0, 2);
    assert_eq!(empty_stats[0], 0.0);
    assert!(empty_stats[1].is_nan(), "spinor_tube_stats vacío debe devolver z=NaN");

    // 4. P2-5 & P2-8: render_rgba resiste +Inf sin oscurecer celdas finitas y cachea plaquetas SU(N)
    let mut ur = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    ur.inject_energy_blob(4, 4, 0, 1.5, 2.0);
    ur.buffer_read[0] = f32::INFINITY;
    ur.render_rgba();
    assert!(
        ur.image.iter().step_by(4).any(|&r| r > 0),
        "P2-5: un +Inf aislado no debe oscurecer todas las celdas finitas en render_rgba"
    );
    let mut uym = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.1, 1.0);
    uym.set_gauge_group(2);
    uym.set_em(2, 0.01, 0.25);
    uym.inject_gluon_pulse(4, 0, 0.05, 2.0);
    uym.step();
    uym.set_render_mode(4);
    uym.render_rgba();
    let img_first = uym.image.clone();
    uym.render_rgba();
    assert_eq!(uym.image, img_first, "P2-8: caché de plaquetas SU(N) en pausa debe producir frame idéntico");

    // 5. P2-5: Lanczos con escala 1e-18 (umbral beta relativo a la norma del operador)
    let tiny = 1.0e-18;
    let diag = [1.0 * tiny, 2.0 * tiny, 3.0 * tiny, 4.0 * tiny];
    let v0 = [0.5, 0.5, 0.5, 0.5];
    let (e0, _) = lanczos_real_ground(4, &v0, 8, |x, y| {
        for i in 0..4 {
            y[i] = diag[i] * x[i];
        }
    });
    assert!(
        (e0 - tiny).abs() < 1e-26,
        "P2-5: lanczos_real_ground debe converger en escala 1e-18, obtenido {e0:e}"
    );
    let (al, be, vs) = lanczos_real_tridiag(&v0, 6, |x, y| {
        for i in 0..4 {
            y[i] = if i == 0 { f64::NAN } else { diag[i] * x[i] };
        }
    });
    assert!(
        al.len() == vs.len() && (al.is_empty() || be.len() + 1 == al.len()),
        "P2-5: invariante Lanczos roto tras NaN: al={}, be={}, vs={}",
        al.len(),
        be.len(),
        vs.len()
    );

    // 6. P2-6: parse_pt_checkpoint_json valida schema_version si está presente
    #[cfg(not(target_arch = "wasm32"))]
    {
        let ok_sv = r#"{"schema_version":"1.1","n_elem":2,"matter_mode":0,"rng_seed":42,"betas":[0.0,0.5],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        let bad_sv = r#"{"schema_version":"9.9","n_elem":2,"matter_mode":0,"rng_seed":42,"betas":[0.0,0.5],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(crate::via_b_causal_pt::parse_pt_checkpoint_json(ok_sv, 2, 0, 2).is_some());
        assert!(
            crate::via_b_causal_pt::parse_pt_checkpoint_json(bad_sv, 2, 0, 2).is_none(),
            "P2-6: parse_pt_checkpoint_json debe rechazar schema_version incompatible"
        );
    }

    // 7. P2-8: maxwell_3d_substeps_scratch equivale exactamente a la referencia
    let bx = TwdBox { dims: [4, 6, 4], twist: unit_twist };
    let n3 = 3 * bx.n();
    let mut a_fast: Vec<f64> = (0..n3).map(|i| ((i as f64) * 0.37).sin()).collect();
    let mut e_fast: Vec<f64> = (0..n3).map(|i| ((i as f64) * 0.53).cos()).collect();
    let mut a_ref = a_fast.clone();
    let mut e_ref = e_fast.clone();
    let mut curl_sc = Vec::new();
    maxwell_3d_substeps_scratch(&bx, &mut a_fast, &mut e_fast, 0.25, 4, &mut curl_sc);
    maxwell_3d_substeps_reference(&bx, &mut a_ref, &mut e_ref, 0.25, 4);
    let max_diff = a_fast
        .iter()
        .zip(&a_ref)
        .chain(e_fast.iter().zip(&e_ref))
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-13, "P2-8: maxwell_3d_substeps_scratch difiere de referencia: {max_diff:e}");

    // 8. P2-8: FftN 1D sin tile_buf y 2D/3D con padding de stride potencia de 2 exactos
    let mut f1 = FftN::new(32, 1, 1);
    let mut d1: Vec<Complex<f64>> = (0..32).map(|i| Complex::new((i as f64 * 0.2).sin(), (i as f64 * 0.1).cos())).collect();
    let d1_ref = d1.clone();
    f1.forward(&mut d1);
    f1.inverse(&mut d1);
    let err1 = d1.iter().zip(&d1_ref).map(|(a, b)| (*a - *b).norm()).fold(0.0f64, f64::max);
    assert!(err1 < 1e-13, "P2-8: FftN 1D roundtrip err={err1:e}");
    let mut f3 = FftN::new(16, 16, 16);
    let mut d3: Vec<Complex<f64>> = (0..4096)
        .map(|i| Complex::new(((i % 19) as f64 * 0.3).sin(), ((i % 13) as f64 * 0.2).cos()))
        .collect();
    let d3_ref = d3.clone();
    f3.forward(&mut d3);
    f3.inverse(&mut d3);
    let err3 = d3.iter().zip(&d3_ref).map(|(a, b)| (*a - *b).norm()).fold(0.0f64, f64::max);
    assert!(err3 < 1e-12, "P2-8: FftN 3D padded-stride roundtrip err={err3:e}");

    // 9. P2-8: Mps con MpsScratch reutilizable preserva norma y observables exactos
    let mut mps = Mps::neel_vacuum(6);
    let q_ext = [0i32; 6];
    let u_x = [
        Complex::new(0.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(1.0, 0.0),
        Complex::new(0.0, 0.0),
    ];
    mps.apply_one_site(0, &u_x);
    mps.apply_one_site(1, &u_x);
    mps.apply_schwinger_electric_mpo(Complex::new(0.0, 0.15), &q_ext, 16, 1e-12);
    let nrm = mps.canonicalize_and_normalize();
    let sz = mps.expect_sz();
    assert!((nrm - 1.0).abs() < 1e-12 && (sz[0] - 1.0).abs() < 1e-12 && (sz[1] + 1.0).abs() < 1e-12);

    // 10. P2-5: centroides vacíos devuelven NaN en lugar de 0.0
    let mut ul = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    ul.set_scenario(4);
    ul.clear();
    assert!(ul.light_centroid(0).is_nan() && ul.light_centroid(1).is_nan());
    let mut uc = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    uc.set_gauge_group(2);
    uc.clear();
    assert!(uc.colour_centroid(0, 0).is_nan());
}

#[test]
fn t249_p2_round4_qr_lq_lindblad_and_workspaces() {
    use crate::linalg::{
        lanczos_real_ground, lanczos_real_ground_into, lq_complex_thin, lq_real_thin,
        qr_complex_thin, qr_real_thin, svd_complex_tall, svd_real_tall, LanczosWorkspace, C,
    };
    use crate::open_quantum::{run_wigner_open_oscillator, WignerOscConfig};

    // 1. QR y LQ delgadas (real y compleja): reconstrucción exacta y ortonormalidad para tall, square, wide y zero
    for &(m, n) in &[(7usize, 4usize), (5, 5), (4, 7), (1, 5), (5, 1)] {
        let k = m.min(n);
        let a_r: Vec<f64> = (0..m * n).map(|idx| ((idx * 17 + 3) % 23) as f64 * 0.25 - 2.5).collect();
        let (qr_q, qr_r) = qr_real_thin(&a_r, m, n);
        assert_eq!(qr_q.len(), m * k);
        assert_eq!(qr_r.len(), k * n);
        for i in 0..k {
            for j in 0..i {
                assert_eq!(qr_r[i * n + j], 0.0, "R real debe ser trapezoidal superior");
            }
        }
        // Q^T Q = I_k
        for i in 0..k {
            for j in 0..k {
                let dot: f64 = (0..m).map(|r| qr_q[r * k + i] * qr_q[r * k + j]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-12, "QR real Q^TQ err ({m}x{n}): {dot}");
            }
        }
        // Q R = A
        for i in 0..m {
            for j in 0..n {
                let val: f64 = (0..k).map(|c| qr_q[i * k + c] * qr_r[c * n + j]).sum();
                assert!((val - a_r[i * n + j]).abs() < 1e-12, "QR real recon err ({m}x{n})");
            }
        }

        let (lq_l, lq_q) = lq_real_thin(&a_r, m, n);
        assert_eq!(lq_l.len(), m * k);
        assert_eq!(lq_q.len(), k * n);
        for i in 0..m {
            for c in (i + 1)..k {
                assert_eq!(lq_l[i * k + c], 0.0, "L real debe ser trapezoidal inferior");
            }
        }
        for i in 0..k {
            for j in 0..k {
                let dot: f64 = (0..n).map(|c| lq_q[i * n + c] * lq_q[j * n + c]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-12, "LQ real QQ^T err ({m}x{n}): {dot}");
            }
        }
        for i in 0..m {
            for j in 0..n {
                let val: f64 = (0..k).map(|c| lq_l[i * k + c] * lq_q[c * n + j]).sum();
                assert!((val - a_r[i * n + j]).abs() < 1e-12, "LQ real recon err ({m}x{n})");
            }
        }

        let a_c: Vec<C> = (0..m * n)
            .map(|idx| {
                C::new(
                    ((idx * 13 + 5) % 19) as f64 * 0.3 - 2.1,
                    ((idx * 11 + 7) % 17) as f64 * 0.25 - 1.8,
                )
            })
            .collect();
        let (qc, rc) = qr_complex_thin(&a_c, m, n);
        for i in 0..k {
            for j in 0..k {
                let dot: C = (0..m).map(|r| qc[r * k + i].conj() * qc[r * k + j]).sum();
                let exp = if i == j { C::new(1.0, 0.0) } else { C::new(0.0, 0.0) };
                assert!((dot - exp).norm() < 1e-12, "QR complex Q†Q err ({m}x{n})");
            }
        }
        for i in 0..m {
            for j in 0..n {
                let val: C = (0..k).map(|c| qc[i * k + c] * rc[c * n + j]).sum();
                assert!((val - a_c[i * n + j]).norm() < 1e-12, "QR complex recon err ({m}x{n})");
            }
        }

        let (lc, qcl) = lq_complex_thin(&a_c, m, n);
        for i in 0..k {
            for j in 0..k {
                let dot: C = (0..n).map(|c| qcl[i * n + c] * qcl[j * n + c].conj()).sum();
                let exp = if i == j { C::new(1.0, 0.0) } else { C::new(0.0, 0.0) };
                assert!((dot - exp).norm() < 1e-12, "LQ complex QQ† err ({m}x{n})");
            }
        }
        for i in 0..m {
            for j in 0..n {
                let val: C = (0..k).map(|c| lc[i * k + c] * qcl[c * n + j]).sum();
                assert!((val - a_c[i * n + j]).norm() < 1e-12, "LQ complex recon err ({m}x{n})");
            }
        }
    }

    // 2. Matriz nula en QR/LQ y SVD fast-path O(n)
    let z_r = vec![0.0; 12];
    let (uz, sz, vz) = svd_real_tall(&z_r, 4, 3);
    assert_eq!(sz, vec![0.0; 3]);
    assert!((uz[0] - 1.0).abs() < 1e-15 && (uz[4] - 1.0).abs() < 1e-15 && (uz[8] - 1.0).abs() < 1e-15);
    assert!((vz[0] - 1.0).abs() < 1e-15 && (vz[4] - 1.0).abs() < 1e-15 && (vz[8] - 1.0).abs() < 1e-15);
    let z_c = vec![C::new(0.0, 0.0); 12];
    let (uzc, szc, _) = svd_complex_tall(&z_c, 4, 3);
    assert_eq!(szc, vec![0.0; 3]);
    assert!((uzc[0] - C::new(1.0, 0.0)).norm() < 1e-15 && (uzc[8] - C::new(1.0, 0.0)).norm() < 1e-15);

    // 3. LanczosWorkspace coincide con lanczos_real_ground y reutiliza capacidad entre llamadas
    let dim = 16usize;
    let init: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.4).sin() + 0.2).collect();
    let mv = |x: &[f64], y: &mut [f64]| {
        for i in 0..dim {
            let mut s = (2.0 + 0.1 * i as f64) * x[i];
            if i > 0 {
                s -= 0.7 * x[i - 1];
            }
            if i + 1 < dim {
                s -= 0.7 * x[i + 1];
            }
            y[i] = s;
        }
    };
    let (e_ref, v_ref) = lanczos_real_ground(dim, &init, 14, mv);
    let mut ws = LanczosWorkspace::new();
    let mut v_ws = Vec::new();
    let e_ws1 = lanczos_real_ground_into(dim, &init, 14, &mut ws, &mut v_ws, mv);
    let cap_out = v_ws.capacity();
    let e_ws2 = lanczos_real_ground_into(dim, &init, 14, &mut ws, &mut v_ws, mv);
    assert!((e_ref - e_ws1).abs() < 1e-14 && (e_ws1 - e_ws2).abs() < 1e-14);
    assert_eq!(v_ws.capacity(), cap_out, "out debe reutilizar capacidad sin realojar");
    let overlap: f64 = v_ref.iter().zip(&v_ws).map(|(a, b)| a * b).sum::<f64>().abs();
    assert!((overlap - 1.0).abs() < 1e-12, "LanczosWorkspace autovector difiere: overlap={overlap}");

    // 4. run_wigner_open_oscillator sin thrashing del caché CPTP (bucle continuo) + caché LRU de 2 slots
    let (obs, grid) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 1.0,
        xi: 0.1,
        g3: 0.05,
        g4: 0.08,
        gamma_phi: 0.25,
        gamma_th: 0.15,
        n_th: 0.2,
        init_kind: 2,
        alpha0: 1.3,
        t_max: 0.8,
        steps: 24,
        grid_n: 16,
        lim: 4.0,
    });
    assert!(obs.len() == 11 && obs.iter().all(|v| v.is_finite()), "Wigner CPTP no finito: {obs:?}");
    assert!(grid.len() == 256 && grid.iter().all(|v| v.is_finite()));
    assert!(obs[6] < 1e-12, "CPTP debe preservar traza exacta (|tr-1|): {}", obs[6]);
    assert!(obs[2] > 0.0 && obs[2] <= 1.0 + 1e-9, "Pureza física fuera de rango: {}", obs[2]);
    let recomputes = crate::open_quantum::test_cptp_two_slot_cache_recomputes();
    assert_eq!(recomputes, 2, "Caché LRU de 2 slots debe recomputar solo 2 veces al alternar h1/h2, no 40: {recomputes}");
}

#[test]
fn t250_p2_round4_hotloops_linalg_and_render() {
    use crate::linalg::{eig, eigvals, expm8, expm_c64, hermitian_eig, C};

    // 1. expm8 en stack coincide con expm_c64 (< 1e-14), preserva I para matriz nula y propaga NaN
    let mut g8 = [[C::new(0.0, 0.0); 8]; 8];
    let mut flat = vec![C::new(0.0, 0.0); 64];
    for i in 0..8 {
        for j in 0..8 {
            let re = ((i * 7 + j * 13 + 5) % 17) as f64 * 0.12 - 0.9;
            let im = ((i * 11 + j * 3 + 2) % 13) as f64 * 0.11 - 0.6;
            let z = C::new(re, im);
            g8[i][j] = z;
            flat[i * 8 + j] = z;
        }
    }
    let e8 = expm8(&g8);
    let e_ref = expm_c64(&flat, 8);
    let mut max_err = 0.0f64;
    for i in 0..8 {
        for j in 0..8 {
            max_err = max_err.max((e8[i][j] - e_ref[i * 8 + j]).norm());
        }
    }
    assert!(max_err < 1e-14, "expm8 en stack divergió de expm_c64: {max_err:e}");
    let id8 = expm8(&[[C::new(0.0, 0.0); 8]; 8]);
    assert!((id8[0][0] - C::new(1.0, 0.0)).norm() < 1e-15 && id8[0][1].norm() < 1e-15);
    let mut nan8 = [[C::new(0.0, 0.0); 8]; 8];
    nan8[3][4] = C::new(f64::NAN, 0.0);
    assert!(expm8(&nan8)[0][0].re.is_nan());

    // 2. eigvals (Givens restringido al bloque activo) coincide con eig y hermitian_eig (triángulo superior) es exacto
    let n_e = 10usize;
    let a_gen: Vec<C> = (0..n_e * n_e)
        .map(|k| C::new(((k * 19 + 3) % 29) as f64 * 0.1 - 1.3, ((k * 7 + 11) % 23) as f64 * 0.09 - 0.9))
        .collect();
    let mut ev_only = eigvals(a_gen.clone(), n_e);
    let mut ev_full = eig(a_gen, n_e).values;
    ev_only.sort_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)));
    ev_full.sort_by(|a, b| a.re.total_cmp(&b.re).then_with(|| a.im.total_cmp(&b.im)));
    for (a, b) in ev_only.iter().zip(&ev_full) {
        assert!((*a - *b).norm() < 1e-11, "eigvals difiere de eig: {a:?} vs {b:?}");
    }
    let mut h_mat = vec![C::new(0.0, 0.0); n_e * n_e];
    for i in 0..n_e {
        h_mat[i * n_e + i] = C::new((i as f64) * 0.4 - 1.5, 0.0);
        for j in (i + 1)..n_e {
            let z = C::new(((i * 5 + j * 9) % 13) as f64 * 0.15 - 0.8, ((i * 3 + j * 7) % 11) as f64 * 0.12 - 0.5);
            h_mat[i * n_e + j] = z;
            h_mat[j * n_e + i] = z.conj();
        }
    }
    let (hvals, hvecs) = hermitian_eig(h_mat.clone(), n_e);
    assert!(hvals.iter().all(|v| v.is_finite()));
    for (col, &lam) in hvals.iter().enumerate() {
        for i in 0..n_e {
            let av: C = (0..n_e).map(|j| h_mat[i * n_e + j] * hvecs[j * n_e + col]).sum();
            assert!((av - hvecs[i * n_e + col] * lam).norm() < 1e-11, "hermitian_eig residuo alto");
        }
    }

    // 3. analog.rs: strip_info cacheado idéntico entre llamadas y walk_row (hawking_begin/advance) finito sin rotate
    let mut ua = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    ua.acoustic_strip_init(32, 2, -1.2, -0.05, 8.0, 0.4);
    let info1 = ua.strip_info();
    let info2 = ua.strip_info();
    assert_eq!(info1.len(), 18);
    assert!(
        info1.iter().zip(&info2).all(|(a, b)| a.to_bits() == b.to_bits()),
        "strip_info() cacheado debe devolver resultados idénticos bit a bit"
    );
    assert!(ua.hawking_begin(0, 4, 8, 4));
    while ua.hawking_advance(4) < 1.0 {}
    let hinfo = ua.hawking_vacuum_info();
    assert!(hinfo.len() >= 3 && hinfo.iter().all(|v| v.is_finite()));

    // 4. spinor.rs: sw_shift sin gauge (bucles anidados sin coords/div) conserva norma en 3D y 2D
    let mut ud3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.25, 0.0, 1.0);
    ud3.set_scenario(2);
    ud3.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.4, 0.3, -0.2, 0.1, 1, 0);
    let n0 = ud3.spinor_norm();
    ud3.step_n(6);
    let n1 = ud3.spinor_norm();
    assert!((n1 - n0).abs() < 1e-10 && n0 > 0.5, "Dirac 3D sw_shift sin gauge debe conservar norma: {n0} -> {n1}");
    assert!(ud3.ipr() > 0.0 && ud3.ipr().is_finite(), "Dirac 3D espejado a buffer_read debe conservar IPR finito");

    // 5. analysis.rs (centroid_axis tabla 1D) y seed.rs (boost_field tabla 1D)
    let mut ub = QuantumSpacetimeUniverse::new(12, 10, 6, 0.4, 0.0, 1.0);
    ub.inject_energy_blob(5, 3, 2, 1.5, 2.0);
    let cx_before = ub.center_of_mass(0);
    let cy_before = ub.center_of_mass(1);
    let cz_before = ub.center_of_mass(2);
    assert!((cx_before - 5.0).abs() < 0.25 && (cy_before - 3.0).abs() < 0.25 && (cz_before - 2.0).abs() < 0.25);
    let ref_buf = ub.buffer_read.clone();
    let (kx, ky, kz) = (0.37f32, -0.51f32, 0.29f32);
    ub.boost_field(kx, ky, kz);
    let stride = ub.stride();
    let namp = ub.namp();
    let mut max_boost_err = 0.0f32;
    for z in 0..6usize {
        for y in 0..10usize {
            for x in 0..12usize {
                let i = (z * 10 + y) * 12 + x;
                let th = kx as f64 * x as f64 + ky as f64 * y as f64 + kz as f64 * z as f64;
                let (c, s) = (th.cos() as f32, th.sin() as f32);
                let b = i * stride;
                for k in 0..namp {
                    let (re, im) = (ref_buf[b + 2 * k], ref_buf[b + 2 * k + 1]);
                    let er = (ub.buffer_read[b + 2 * k] - (re * c - im * s)).abs();
                    let ei = (ub.buffer_read[b + 2 * k + 1] - (re * s + im * c)).abs();
                    max_boost_err = max_boost_err.max(er).max(ei);
                }
            }
        }
    }
    assert!(max_boost_err < 1e-5, "boost_field tabla 1D difiere de fase directa: {max_boost_err:e}");

    // 6. render.rs: render_skyrme, render_floquet, render_kaplan y render_higgs MIP 3D producen píxeles válidos
    let mut u_sky = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_sky.set_scenario(8);
    u_sky.skyrme_init(1, 0.5, 2.5);
    u_sky.render_rgba();
    assert!(u_sky.image.iter().step_by(4).any(|&r| r > 40), "render_skyrme debe dibujar densidad positiva");

    let mut u_flq = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_flq.set_scenario(9);
    u_flq.floquet_anomalous_init(0, 12, 0.0);
    u_flq.floquet_inject(0, 6);
    u_flq.render_rgba();
    assert!(u_flq.image.iter().step_by(4).any(|&r| r > 40), "render_floquet debe dibujar el paquete");

    let mut u_kap = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_kap.set_scenario(5);
    u_kap.inject_kaplan_packet(0, 1.5);
    u_kap.render_rgba();
    assert!(u_kap.image.iter().step_by(4).any(|&r| r > 150), "render_kaplan debe dibujar paredes y barras");

    let mut u_h3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u_h3.set_higgs(1, 1.0, 0.2);
    // En escenarios autónomos sin buffer_read (p. ej. Higgs 3D), ipr/max_density/centroid_axis retornan 0.0 en O(1).
    assert!(!u_h3.has_matter_read());
    assert_eq!(u_h3.ipr(), 0.0);
    assert_eq!(u_h3.max_density(), 0.0);
    assert_eq!(u_h3.center_of_mass(0), 0.0);
    u_h3.set_view(0, 0);
    // Anular φ en un vóxel concreto (x=3, y=4, z=5) para verificar el núcleo brillante MIP 3D sin sqrt en z
    let core_idx = (5 * 8 + 4) * 8 + 3;
    let nf = u_h3.higgs.nf;
    for c in 0..nf {
        u_h3.higgs.phi[core_idx * nf + c] = 0.0;
    }
    u_h3.render_rgba();
    let px_core = (4 * 8 + 3) * 4;
    assert!(u_h3.image[px_core] > 200 && u_h3.image[px_core + 3] == 255, "render_higgs 3D MIP debe resaltar núcleo |φ|=0");

    // 7. via_b_causal_pt sin sn_hist/m_hist y qgravity cooled reutilizable
    let pt = crate::via_b_causal_pt::run_parallel_tempering_2d(12, &[-0.1, 0.0, 0.25], 25, 0, 0xCAFE_BEEF);
    assert_eq!(pt.replicas.len(), 3);
    assert!(pt.replicas.iter().all(|r| r.s_mean.is_finite() && r.dmm_mean.is_finite()));
    let topo = crate::qgravity::run_su2_4d_topological_mc(3, 2.2, 6, 2, 0x1234);
    assert!(topo.len() >= 6 && topo.iter().all(|v| v.is_finite()));
}

#[test]
fn t257_ola3_p2_io_checkpoints_and_perf_invariants() {
    use crate::fftn::{cached_plan_contains, cached_plan_count, clear_planner_cache, plan_fft_forward_f64};
    use crate::linalg::C;
    use crate::open_quantum::{build_bounded_lattice_bath_spectrum, eval_wigner_grid};
    use crate::research_io::escape_csv_field;
    use crate::via_b_causal_pt::PtRunResult;
    use crate::via_b_checkpoint_json::{parse_pt_checkpoint_json, save_pt_checkpoint_result, PtCheckpointMeta};
    use std::f64::consts::PI;

    // 1. P2-1: escape_csv_field neutraliza fórmulas Excel/Calc y escapa RFC 4180 preservando números finitos
    assert_eq!(escape_csv_field("-1.25"), "-1.25");
    assert_eq!(escape_csv_field("+3.5e-4"), "+3.5e-4");
    assert_eq!(escape_csv_field("=CMD|' /C calc'!A0"), "'=CMD|' /C calc'!A0");
    assert_eq!(escape_csv_field("+SUM(A1:A2)"), "'+SUM(A1:A2)");
    assert_eq!(escape_csv_field("-1+1"), "'-1+1");
    assert_eq!(escape_csv_field("@HYPERLINK(\"x\")"), "\"'@HYPERLINK(\"\"x\"\")\"");
    assert_eq!(escape_csv_field("a,b"), "\"a,b\"");
    assert_eq!(escape_csv_field("\t=1+1"), "'\t=1+1");
    assert_eq!(escape_csv_field("a\nb"), "\"a\nb\"");

    // 2. P2-2: parse_pt_checkpoint_json rechaza m_rep=0, claves >4096 B y v1.1 sin rng_seed; admite legado
    assert!(parse_pt_checkpoint_json(r#"{"n_elem":4,"matter_mode":0,"betas":[],"perms":[],"spins":[]}"#, 4, 0, 0).is_none());
    let huge_key = format!(r#"{{"{}":1}}"#, "a".repeat(5000));
    assert!(parse_pt_checkpoint_json(&huge_key, 2, 0, 1).is_none(), "cadenas > 4096 B deben rechazarse");
    let v11_no_seed = r#"{"schema_version":"1.1","n_elem":2,"matter_mode":0,"betas":[0.0],"perms":[[0,1]],"spins":[[1,-1]]}"#;
    assert!(parse_pt_checkpoint_json(v11_no_seed, 2, 0, 1).is_none(), "v1.1 sin rng_seed debe rechazarse");
    let legacy_ok = r#"{"n_elem":2,"matter_mode":0,"betas":[0.0],"perms":[[0,1]],"spins":[[1,-1]]}"#;
    let ck_legacy = parse_pt_checkpoint_json(legacy_ok, 2, 0, 1).expect("checkpoint legado sin schema_version debe seguir siendo válido");
    assert_eq!(ck_legacy.rng_seed, None);
    // save_pt_checkpoint_result rechaza etiquetas y longitudes incoherentes sin entrar en pánico
    let dummy_res = PtRunResult {
        n_elem: 2,
        matter_mode: 0,
        swap_acceptance: 0.5,
        min_pair_swap: 0.4,
        beta_c_est: 0.1,
        chi_peak: 1.0,
        beta_c_main: 0.1,
        chi_peak_main: 1.0,
        binder_min_main: 0.5,
        beta_zero_idx: 0,
        replicas: Vec::new(),
        checkpoint_io_errors: 0,
    };
    let bad_tag_meta = PtCheckpointMeta { tag: "bad/tag", n_elem: 2, matter_mode: 0, sweeps: 1, rng_seed: 42 };
    assert!(save_pt_checkpoint_result(bad_tag_meta, &[0.0], &[vec![0, 1]], &[vec![1, -1]], &dummy_res).is_err());
    let bad_len_meta = PtCheckpointMeta { tag: "ok_tag", n_elem: 2, matter_mode: 0, sweeps: 1, rng_seed: 42 };
    assert!(save_pt_checkpoint_result(bad_len_meta, &[0.0, 0.1], &[vec![0, 1]], &[vec![1, -1]], &dummy_res).is_err());

    // 3. §4.5: ensure_matter_buffers y resize_colour dimensionan por self.nc (no self.nc_max)
    let mut ud2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    ud2.set_scenario(2);
    assert_eq!(ud2.nc, 2);
    assert_eq!(ud2.nc_max, 4);
    assert_eq!(ud2.buffer_read.len(), 16 * 16 * 2 * 2, "Dirac 2D debe dimensionar buffer_read con nc=2");
    assert_eq!(ud2.buffer_write.len(), 16 * 16 * 2 * 2, "Dirac 2D debe dimensionar buffer_write con nc=2");
    ud2.set_dirac_colour(3);
    assert_eq!(ud2.buffer_read.len(), 16 * 16 * 2 * 2 * 3, "Dirac 2D SU(3) debe ahorrar 50% usando nc=2");
    let mut uw3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.0, 0.0, 1.0);
    uw3.set_scenario(3);
    assert_eq!(uw3.nc, 2);
    assert_eq!(uw3.nc_max, 6);
    assert_eq!(uw3.buffer_read.len(), 8 * 8 * 8 * 2 * 2, "Weyl 3D debe ahorrar 67% usando nc=2");
    assert!(uw3.buffer_write.is_empty(), "Weyl 3D (Spinor) no debe reservar buffer_write");

    // 4. §4.6: total_momentum 1D FFT (Parseval) coincide a <1e-12 con FFT 3D completa en los 3 ejes y SU(2) sin asignar cbuf
    let mut um3 = QuantumSpacetimeUniverse::new(16, 12, 8, 0.4, 0.0, 1.0);
    um3.set_gauge_group(2);
    um3.seed_random_soup(1.5, 77);
    um3.boost_field(std::f32::consts::FRAC_PI_8, -std::f32::consts::FRAC_PI_6, std::f32::consts::FRAC_PI_4);
    let p_1d = [um3.total_momentum(0), um3.total_momentum(1), um3.total_momentum(2)];
    assert!(um3.cbuf.is_empty(), "total_momentum 1D no debe reservar self.cbuf");
    let mut fft3 = crate::fftn::FftN::new(um3.w, um3.h, um3.d);
    let mut buf3 = vec![C::new(0.0, 0.0); um3.n];
    let stride3 = um3.stride();
    let namp3 = um3.nc * um3.ncol;
    let kx_tab: Vec<f64> = (0..um3.w).map(|i| crate::fftn::wavenumber(i, um3.w)).collect();
    let ky_tab: Vec<f64> = (0..um3.h).map(|i| crate::fftn::wavenumber(i, um3.h)).collect();
    let kz_tab: Vec<f64> = (0..um3.d).map(|i| crate::fftn::wavenumber(i, um3.d)).collect();
    let mut p_3d = [0.0f64; 3];
    for ch in 0..namp3 {
        for (i, slot) in buf3.iter_mut().enumerate() {
            *slot = C::new(um3.buffer_read[i * stride3 + 2 * ch] as f64, um3.buffer_read[i * stride3 + 2 * ch + 1] as f64);
        }
        fft3.forward(&mut buf3);
        for (z, &kz) in kz_tab.iter().enumerate() {
            for (y, &ky) in ky_tab.iter().enumerate() {
                let row = (z * um3.h + y) * um3.w;
                for (x, &kx) in kx_tab.iter().enumerate() {
                    let ns = buf3[row + x].norm_sqr();
                    p_3d[0] += kx * ns;
                    p_3d[1] += ky * ns;
                    p_3d[2] += kz * ns;
                }
            }
        }
    }
    for ax in 0..3 {
        let p_ref = p_3d[ax] / um3.n as f64;
        assert!(
            (p_1d[ax] - p_ref).abs() <= 1e-12 * p_ref.abs().max(1.0),
            "eje {ax}: P_1D={} vs P_3D={p_ref}",
            p_1d[ax]
        );
    }

    // 5. §4.7: match_solitons con un filamento gigante (outlier prev_rg=200) preserva el emparejamiento de solitones pequeños
    let mut usol = QuantumSpacetimeUniverse::new(64, 64, 1, 0.5, 0.1, 1.0);
    usol.inject_energy_blob(12, 12, 0, 2.0, 6.0);
    usol.inject_energy_blob(44, 40, 0, 2.0, 6.0);
    let c0 = usol.analyze_solitons();
    assert_eq!(c0, 2);
    let id0_a = usol.sol.stats[0] as u32;
    let id0_b = usol.sol.stats[crate::SOLITON_FIELDS] as u32;
    // Simular un outlier gigante adicional en el estado previo
    usol.sol.inject_prev_outlier([32.0, 32.0, 0.0], 200.0, 9999);
    let c1 = usol.analyze_solitons();
    assert_eq!(c1, 2);
    let id1_a = usol.sol.stats[0] as u32;
    let id1_b = usol.sol.stats[crate::SOLITON_FIELDS] as u32;
    assert_eq!((id1_a, id1_b), (id0_a, id0_b), "outlier prev_rg no debe romper el emparejamiento");

    // 6. §4.8: BoundedPlannerF64 LRU conserva longitudes calientes al pasar de 64 entradas
    clear_planner_cache();
    for len in 2usize..=65 {
        let _ = plan_fft_forward_f64(len);
    }
    assert_eq!(cached_plan_count(), 64);
    let _ = plan_fft_forward_f64(2); // refresca len=2 como más reciente; len=3 pasa a ser LRU
    let _ = plan_fft_forward_f64(66); // debe expulsar len=3, NO vaciar toda la caché
    assert_eq!(cached_plan_count(), 64);
    assert!(cached_plan_contains(2), "LRU debe conservar len=2 recién usada");
    assert!(cached_plan_contains(64), "LRU debe conservar len=64 caliente");
    assert!(!cached_plan_contains(3), "LRU debe expulsar solo la entrada menos reciente (len=3)");
    clear_planner_cache();

    // 7. §4.9: planck momentos cartesianos, open_quantum Wigner D₄ + tridiag, frontier 1D, skyrme y spinor
    let mut dirs = Vec::with_capacity(64);
    let mut a1 = Vec::with_capacity(64);
    let golden = PI * (3.0 - 5.0f64.sqrt());
    for i in 0..64 {
        let y = 1.0 - (i as f64 + 0.5) * 2.0 / 64.0;
        let r = (1.0 - y * y).max(0.0).sqrt();
        let th = golden * i as f64;
        let d = [r * th.cos(), y, r * th.sin()];
        dirs.push(d);
        a1.push(-d[0] * d[1] * d[2] + 0.15 * d[0] - 0.07 * d[2] * d[2] + 0.03);
    }
    let b_err = crate::planck::verify_birefringence_moments_parity(&dirs, &a1);
    assert!(b_err < 1e-13, "YlmMoments3 divergió de proyección directa Y_lm: {b_err:e}");

    // Wigner D₄ exacto para una matriz densidad hermítica compleja asimétrica (grid par e impar)
    let nf = 5usize;
    let psi_c = [
        C::new(0.60, 0.10),
        C::new(-0.35, 0.42),
        C::new(0.28, -0.31),
        C::new(-0.19, 0.22),
        C::new(0.11, 0.17),
    ];
    let n2: f64 = psi_c.iter().map(|z| z.norm_sqr()).sum();
    let mut rho = vec![C::new(0.0, 0.0); nf * nf];
    for m in 0..nf {
        for n in 0..nf {
            rho[m * nf + n] = psi_c[m] * psi_c[n].conj() / n2;
        }
    }
    for &gn in &[11usize, 12usize] {
        let lim = 3.5;
        let (grid, neg, _, int_w, _) = eval_wigner_grid(&rho, nf, gn, lim);
        assert!((int_w - 1.0).abs() < 2e-2 && neg > 0.0, "Wigner integral/negatividad inválida: int_w={int_w}, neg={neg}");
        // Verificación puntual contra evaluación directa de Laguerre sin simetría en 4 cuadrantes y diagonal
        let dq = 2.0 * lim / (gn - 1) as f64;
        let mut log_f = vec![0.0; nf + 1];
        for k in 1..=nf {
            log_f[k] = log_f[k - 1] + (k as f64).ln();
        }
        let mut max_w_err = 0.0f64;
        for iy in 0..gn {
            let p = -lim + iy as f64 * dq;
            for ix in 0..gn {
                let q = -lim + ix as f64 * dq;
                let r2 = q * q + p * p;
                let x = 2.0 * r2;
                let u = x.sqrt();
                let th = if r2 > 1e-30 { p.atan2(q) } else { 0.0 };
                let mut ref_w = 0.0;
                for k in 0..nf {
                    let f0 = if k == 0 { (-0.5 * x).exp() } else if u < 1e-30 { 0.0 } else { (-0.5 * x + k as f64 * u.ln() - 0.5 * log_f[k]).exp() };
                    let (mut p2, mut p1) = (0.0, f0);
                    for m in 0..(nf - k) {
                        let fm = if m == 0 { f0 } else if m == 1 { (1.0 + k as f64 - x) / ((1 + k) as f64).sqrt() * f0 } else {
                            let (mf, kf) = (m as f64, k as f64);
                            ((2.0 * mf - 1.0 + kf - x) * p1 - ((mf - 1.0) * (mf - 1.0 + kf)).sqrt() * p2) / (mf * (mf + kf)).sqrt()
                        };
                        if m >= 1 { p2 = p1; p1 = fm; }
                        let sgn = if m & 1 == 0 { 1.0 } else { -1.0 };
                        let r_mn = rho[m * nf + (m + k)];
                        if k == 0 { ref_w += sgn * fm * r_mn.re; } else {
                            let eik = C::from_polar(1.0, k as f64 * th);
                            ref_w += 2.0 * sgn * fm * (r_mn * eik).re;
                        }
                    }
                }
                ref_w /= PI;
                max_w_err = max_w_err.max((grid[iy * gn + ix] - ref_w).abs());
            }
        }
        assert!(max_w_err < 1e-13, "eval_wigner_grid D₄ (gn={gn}) divergió de evaluación directa: {max_w_err:e}");
    }

    let (bevals, bweights) = build_bounded_lattice_bath_spectrum(24, 1.0, 0.25);
    assert_eq!(bevals.len(), 25);
    let w_sum: f64 = bweights.iter().sum();
    assert!((w_sum - 1.0).abs() < 1e-12, "pesos de baño tridiagonal deben sumar 1: {w_sum}");

    let f_alt = crate::frontier::scan_3d_lightlike_walk_impl(0.3, 0.2, 0.1, true, 14);
    assert!(f_alt.len() == 6 && f_alt.iter().all(|v| v.is_finite()) && f_alt[4] > 0.2);

    // Skyrme step_n agrupado + refresh_density con phi_buf y spinor_matter_energy respetando ph_valid
    let mut usky = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    usky.set_scenario(8);
    usky.skyrme_init(1, 0.5, 2.5);
    let e_before = usky.skyrme_energy();
    let ran = usky.step_n(3);
    assert_eq!(ran, 3);
    assert!(usky.skyrme_energy() <= e_before + 1e-9 && usky.skyrme_moments()[4] > 0.0);

    let mut usp = QuantumSpacetimeUniverse::new(8, 8, 8, 0.25, 0.0, 1.0);
    usp.set_scenario(2);
    usp.set_em(1, 0.3, 0.25);
    usp.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.4, 0.2, 0.0, 0.0, 1, 0);
    let em0 = usp.spinor_matter_energy();
    assert!(usp.sw.ph_valid && em0.is_finite());
    let em1 = usp.spinor_matter_energy();
    assert!((em0 - em1).abs() < 1e-13, "spinor_matter_energy con ph_valid cacheado debe coincidir: {em0} vs {em1}");
}

#[test]
fn t280_ola3_p2_tdvp_workspace_mps_memory_and_hot_loops() {
    use crate::mps::Mps;
    use crate::spinor::cx;
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step, tdvp_2site_step_ws, TdvpWorkspace, U1Cmps,
    };

    // 1. A-9: TdvpWorkspace persistente reproduce exactamente tdvp_2site_step y conserva rollback atómico
    let mpo = schwinger_2f_exact_mpo(3, 1.0, 0.45, 0.4);
    let (_, gs) = run_u1_dmrg(&mpo, 12, 4);
    let mut psi_ref = U1Cmps::from_real(&gs);
    let mut psi_ws = psi_ref.clone();
    let l = psi_ref.l;
    let init_envs = |psi: &U1Cmps| {
        let mut le = vec![Vec::new(); l + 1];
        let mut re = vec![Vec::new(); l + 1];
        le[0] = vec![cx(1.0, 0.0)];
        re[l] = vec![cx(1.0, 0.0)];
        // Inicializar r_env vía tdvp_2site_step con dt = 0 no sirve; usamos energía inicial o build directo
        for i in (0..l).rev() {
            let dr = psi.q_bonds[i + 1].len();
            let dl = psi.q_bonds[i].len();
            let dw_r = mpo.sites[i].dr;
            let dw_l = mpo.sites[i].dl;
            let mut nxt = vec![cx(0.0, 0.0); dl * dw_l * dl];
            let a = &psi.tensors[i];
            for term in &mpo.sites[i].terms {
                for s2 in 0..2 {
                    for s1 in 0..2 {
                        let op = term.c * term.op[s2][s1];
                        if op == 0.0 {
                            continue;
                        }
                        for al in 0..dl {
                            for bl in 0..dl {
                                let mut acc = cx(0.0, 0.0);
                                for ar in 0..dr {
                                    let va = a[(s2 * dl + al) * dr + ar].conj();
                                    if va.re == 0.0 && va.im == 0.0 {
                                        continue;
                                    }
                                    for br in 0..dr {
                                        let vb = a[(s1 * dl + bl) * dr + br];
                                        let rv = re[i + 1][(ar * dw_r + term.r) * dr + br];
                                        acc += va * rv * vb;
                                    }
                                }
                                nxt[(al * dw_l + term.l) * dl + bl] += acc * op;
                            }
                        }
                    }
                }
            }
            re[i] = nxt;
        }
        (le, re)
    };
    let (mut le_ref, mut re_ref) = init_envs(&psi_ref);
    let (mut le_ws, mut re_ws) = (le_ref.clone(), re_ref.clone());
    let mut ws = TdvpWorkspace::new();
    for _ in 0..3 {
        assert!(tdvp_2site_step(&mut psi_ref, &mpo, &mut le_ref, &mut re_ref, 0.08, 12));
        assert!(tdvp_2site_step_ws(&mut psi_ws, &mpo, &mut le_ws, &mut re_ws, 0.08, 12, &mut ws));
    }
    let occ_ref = psi_ref.local_occupations_right_canonical();
    let occ_ws = psi_ws.local_occupations_right_canonical();
    for (a, b) in occ_ref.iter().zip(&occ_ws) {
        assert!((a - b).abs() < 1e-12, "A-9: TdvpWorkspace divergió: {a} vs {b}");
    }
    // Rollback atómico ante dt = NaN
    let snap = psi_ws.tensors.clone();
    assert!(!tdvp_2site_step_ws(&mut psi_ws, &mpo, &mut le_ws, &mut re_ws, f64::NAN, 12, &mut ws));
    assert_eq!(psi_ws.tensors, snap, "A-9: rollback atómico de TdvpWorkspace debe preservar tensores");

    // 2. M-11: estimate_higgs_bytes incluye work_buf = nf*dim*n y plaq_buf = n_planes*n; envelope 1-frame exacto
    let u3 = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.0, 1.0);
    let est4 = u3.estimate_higgs_bytes(4).expect("estimate_higgs_bytes(4)");
    let min_work_and_plaq = (4 * 3 * u3.n + 3 * u3.n) * std::mem::size_of::<f64>();
    assert!(est4 > min_work_and_plaq + 3 * 4 * u3.n * std::mem::size_of::<f64>(), "M-11: estimate_higgs_bytes subestimado: {est4}");

    let env = crate::envelope::run_discover_envelope_equation(0.5, 0.08, 0.5, 0);
    assert!(env.len() >= 14 && env.iter().all(|v| v.is_finite()), "M-11: envelope 1-frame no finito: {env:?}");
    assert!(env[11] < 0.05, "M-11: residuo relativo de envelope demasiado alto: {}", env[11]);

    // 3. M-12 (Tensor Networks): Mps::schwinger_energy fusionado coincide con expect_sz en canónica y no canónica
    let mut mps = Mps::neel_vacuum(6);
    let q_ext = vec![0i32; 6];
    mps.canonicalize_and_normalize();
    let sz_indep = mps.expect_sz();
    let (e_rc, ef_rc) = mps.schwinger_energy(0.8, 0.25, 0.6, &q_ext);
    let mut q_acc = 0.0;
    for (i, &ef) in ef_rc.iter().enumerate() {
        let stag = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
        q_acc += 0.5 * (sz_indep[i] + stag);
        assert!((ef - q_acc).abs() < 1e-12, "M-12: e_field fusionado divergió en sitio {i}: {ef} vs {q_acc}");
    }
    mps.right_canonical = false;
    let (e_nc, ef_nc) = mps.schwinger_energy(0.8, 0.25, 0.6, &q_ext);
    assert!((e_rc - e_nc).abs() < 1e-12, "M-12: energía canónica vs no canónica divergió: {e_rc} vs {e_nc}");
    for (a, b) in ef_rc.iter().zip(&ef_nc) {
        assert!((a - b).abs() < 1e-12);
    }

    // 4. M-12 (Higgs 2x2/cuaternión + boost sin clone + Skyrme charge 1-pass)
    let build_ew = |gauge: bool| {
        let mut u = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
        u.set_field_substeps(4);
        u.set_em(2, 0.2, 0.25);
        u.set_electroweak_couplings(0.6, 0.4);
        u.set_higgs(2, 1.0, 0.02);
        u.seed_higgs_wave(0, 1, 0.05);
        u.add_higgs_noise(0.02, 77);
        if gauge {
            u.apply_random_gauge_transform(1.5, 91);
        }
        u
    };
    let mut uh2_a = build_ew(false);
    let mut uh2_b = build_ew(true);
    let e0_a = uh2_a.higgs_energy();
    let e0_b = uh2_b.higgs_energy();
    assert!((e0_a - e0_b).abs() < 1e-9, "M-12: energía inicial doblete debe ser invariante gauge: {e0_a} vs {e0_b}");
    uh2_a.step_n(6);
    uh2_b.step_n(6);
    let res2_a = uh2_a.higgs_gauss_residuals();
    let res2_b = uh2_b.higgs_gauss_residuals();
    let e1_a = uh2_a.higgs_energy();
    let e1_b = uh2_b.higgs_energy();
    assert!(
        res2_a[0] < 1e-11 && res2_a[1] < 1e-11 && res2_b[0] < 1e-11 && res2_b[1] < 1e-11,
        "M-12: Higgs doblete 2x2 debe conservar ambas leyes de Gauss: a={res2_a:?}, b={res2_b:?}"
    );
    assert!(
        (e1_a - e1_b).abs() < 1e-8 && e1_a.is_finite() && e1_a > 0.0,
        "M-12: evolución doblete 2x2 debe conservar invariancia gauge de energía: {e1_a} vs {e1_b}"
    );

    let mut uh3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    uh3.set_field_substeps(2);
    uh3.set_adjoint_higgs(0.5, 1.0, 0.02);
    uh3.seed_thooft_polyakov(4.0, 4.0, 4.0);
    let e_adj = uh3.higgs_energy();
    assert!(e_adj.is_finite() && e_adj > 0.0, "M-12: higgs_grad2 modo 3 cuaterniónico debe dar energía finita: {e_adj}");

    let mut usky = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    usky.set_scenario(8);
    usky.skyrme_init(1, 0.25, 4.0);
    let b_q = usky.skyrme_charge();
    assert!(b_q.is_finite() && (b_q + 1.0).abs() < 0.05, "M-12: Skyrme::charge 1-pass inesperada: {b_q}");

    // 5. M-12 (marginales 1D, band_population_2d con scratch y vortex_line_points_ptr/len)
    let mut ud2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    ud2.set_scenario(2);
    ud2.set_em(1, 0.5, 0.25);
    ud2.inject_dirac_packet(8.0, 8.0, 2.5, 0.2, 0.0, 1);
    let bp1 = ud2.dirac_band_population();
    let ptr_cbuf = ud2.cbuf.as_ptr();
    let ptr_em_cbuf = ud2.em.cbuf.as_ptr();
    let bp2 = ud2.dirac_band_population();
    assert!(
        bp1 > 0.7 && bp1 <= 1.0 && (bp1 - bp2).abs() < 1e-12
            && ud2.cbuf.as_ptr() == ptr_cbuf
            && ud2.em.cbuf.as_ptr() == ptr_em_cbuf,
        "A-13: band_population_2d reutilizable inconsistente: {bp1} vs {bp2}"
    );

    let mut ud3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, 0.0, 1.0);
    ud3.set_scenario(2);
    ud3.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.2, 0.0, 0.0, 1, 0);
    let w_x = ud3.spinor_width(0);
    assert!(w_x.is_finite() && w_x > 0.5 && w_x < 3.0, "M-12: spinor_width marginal 1D inválido: {w_x}");
    let tube = ud3.spinor_tube_stats(4.0, 4.0, 3.0, 2);
    assert!(tube.len() == 2 && tube[0] > 0.5 && (tube[1] - 4.0).abs() < 0.5, "M-12: spinor_tube_stats inválido: {tube:?}");

    let mut uan = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, -0.03, 1.0);
    uan.set_scenario(10);
    uan.set_analog_setup(3);
    let _ = uan.vortex_line_distance();
    let pts_vec = uan.vortex_line_points();
    let pts_len = uan.vortex_line_points_len();
    let pts_ptr = uan.vortex_line_points_ptr();
    assert_eq!(pts_vec.len(), pts_len, "M-12: vortex_line_points_len debe coincidir con Vec");
    if pts_len > 0 {
        let slice = unsafe {
            // SAFETY: `vortex_line_points_ptr` apunta a `self.an.line_pts` de longitud `pts_len`.
            std::slice::from_raw_parts(pts_ptr, pts_len)
        };
        assert_eq!(slice, pts_vec.as_slice(), "M-12: vista ptr/len debe coincidir bit a bit con Vec");
    }
}

#[test]
fn t284_wave3_p2_security_linalg_numerics_and_perf() {
    use crate::dmrg::{run_dmrg, SparseMpo};
    use crate::gaussian_open::run_gaussian_same_purity_comparison;
    use crate::linalg::{
        eig, lanczos_real_ground_into, svd_complex_tall, svd_real_tall, LanczosWorkspace,
    };
    use crate::mps::Mps;
    use crate::noncubic_pheno::FlrwModel;
    use crate::util::{circular_mean_trig, von_neumann_entropy_from_sv};
    use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo};
    use rustfft::num_complex::Complex;

    let cx = |re: f64, im: f64| Complex::new(re, im);

    // 1. MED-03: ABI POSIX flags para powerpc/mips/sparc/dragonfly/ios + round-trip E/S seguro en tempdir
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::research_io::{
            read_research_file_in_dir, unix_open_nofollow_nonblock_flags_for,
            write_research_file_in_dir,
        };
        assert_eq!(unix_open_nofollow_nonblock_flags_for("linux", "powerpc64"), 0x8000 | 0x0800);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("linux", "mips64"), 0x20000 | 0x0080);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("linux", "sparc64"), 0x20000 | 0x4000);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("dragonfly", "x86_64"), 0x0100 | 0x0004);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("ios", "aarch64"), 0x0100 | 0x0004);

        let dir = std::env::temp_dir().join(format!(
            "qca_wave3_io_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("create temp research dir");
        write_research_file_in_dir(&dir, "sub/med03.txt", "wave3_ok").expect("write_research_file_in_dir");
        let got = read_research_file_in_dir(&dir, "sub/med03.txt").expect("read_research_file_in_dir");
        assert_eq!(got, "wave3_ok");
        let _ = std::fs::remove_dir_all(&dir);
    }

    // 2. MED-04: cotas tempranas y betas estrictamente crecientes en parse_pt_checkpoint_json
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::via_b_checkpoint_json::parse_pt_checkpoint_json;
        let ok_json = r#"{"n_elem":2,"matter_mode":0,"betas":[0.1,0.2],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(parse_pt_checkpoint_json(ok_json, 2, 0, 2).is_some(), "MED-04: checkpoint válido debe parsear");
        let dup_betas = r#"{"n_elem":2,"matter_mode":0,"betas":[0.1,0.1],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(parse_pt_checkpoint_json(dup_betas, 2, 0, 2).is_none(), "MED-04: betas duplicados deben rechazarse");
        let near_dup = r#"{"n_elem":2,"matter_mode":0,"betas":[0.1,0.10000000000005],"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]}"#;
        assert!(parse_pt_checkpoint_json(near_dup, 2, 0, 2).is_none(), "MED-04: betas casi iguales deben rechazarse");
        assert!(parse_pt_checkpoint_json(ok_json, 129, 0, 2).is_none(), "MED-04: n_elem > 128 debe rechazarse");
        assert!(parse_pt_checkpoint_json(ok_json, 2, 0, 65).is_none(), "MED-04: m_rep > 64 debe rechazarse");
    }

    // 3. MED-06: Schur eig back-substitution en matriz casi defectuosa [[1, 5e-12], [0, 1 + 1e-14]]
    let near_def = vec![cx(1.0, 0.0), cx(5e-12, 0.0), cx(0.0, 0.0), cx(1.0 + 1e-14, 0.0)];
    let ev = eig(near_def, 2);
    assert_eq!(ev.values.len(), 2);
    assert_eq!(ev.vectors.len(), 2);
    let idx_hi = if ev.values[0].re >= ev.values[1].re { 0 } else { 1 };
    let v_hi = &ev.vectors[idx_hi];
    // Autovector exacto para λ = 1 + 1e-14 es proporcional a (500, 1): |v0/v1 - 500| pequeño
    assert!(v_hi[1].norm() > 1e-5, "MED-06: componente v[1] colapsó erróneamente: {:?}", v_hi);
    let ratio = (v_hi[0] / v_hi[1]).re;
    assert!((ratio - 500.0).abs() < 25.0, "MED-06: autovector casi defectuoso erróneo, ratio={ratio}");

    // 4. MED-07: Lanczos invariante a escala (1e-45 y 1e160) y limpieza de `out` ante overflow
    {
        let mut ws = LanczosWorkspace::new();
        let mut out = vec![1.0, 2.0, 3.0];
        let e_tiny = lanczos_real_ground_into(3, &[1.0, 1.0, 1.0], 6, &mut ws, &mut out, |x, y| {
            y[0] = -2e-45 * x[0];
            y[1] = 1e-45 * x[1];
            y[2] = 3e-45 * x[2];
        });
        assert!(
            e_tiny.is_finite() && ((e_tiny + 2e-45) / 2e-45).abs() < 1e-10,
            "MED-07: Lanczos falló en escala 1e-45: {e_tiny:e}"
        );
        let e_huge_init = lanczos_real_ground_into(3, &[1e160, -2e160, 1e160], 6, &mut ws, &mut out, |x, y| {
            y[0] = -3.0 * x[0];
            y[1] = 2.0 * x[1];
            y[2] = 5.0 * x[2];
        });
        assert!(
            e_huge_init.is_finite() && (e_huge_init + 3.0).abs() < 1e-11,
            "MED-07: Lanczos hizo overflow con init 1e160: {e_huge_init}"
        );
        let e_ovf = lanczos_real_ground_into(usize::MAX / 2, &[], 4, &mut ws, &mut out, |_, _| {});
        assert!(e_ovf.is_nan() && out.is_empty(), "MED-07: overflow de kmax*dim debe retornar NaN y vaciar out");
    }

    // 5. MED-08: gaussian_open con n_th = 1e6, t = 20 permanece finito y preciso (semejanza diagonal)
    let gp = run_gaussian_same_purity_comparison(0.5, 0.2, 1.0, 1e6, 20.0);
    assert_eq!(gp.len(), 9);
    assert!(gp.iter().all(|v| v.is_finite()), "MED-08: gaussian_same_purity_comparison produjo NaN/Inf: {gp:?}");
    assert!(gp[0] > 0.0 && gp[0] <= 1.0 && (gp[0] - gp[4]).abs() < 1e-9 * gp[0].max(1e-15));

    // 6. MED-09: FlrwModel::Lcdm no tiene cruce fantasma (NaN), CPL sí tiene cruce finito
    assert!(FlrwModel::planck_lcdm().find_phantom_crossing_z().is_nan(), "MED-09: ΛCDM no debe cruzar w=-1");
    assert!(FlrwModel::desi_lcdm().find_phantom_crossing_z().is_nan(), "MED-09: DESI ΛCDM no debe cruzar w=-1");
    let z_cpl = FlrwModel::desi_w0wa().find_phantom_crossing_z();
    assert!(z_cpl.is_finite() && (z_cpl - 0.35).abs() < 0.1, "MED-09: CPL debe cruzar w=-1 cerca de z~0.35, got {z_cpl}");

    // 7. MED-11: propagación explícita de NaN en Mps, U1Mps, DMRG y renormalización de cadena larga en U1Mps
    let mut mps_nan = Mps::neel_vacuum(4);
    mps_nan.a[0][0] = cx(f64::NAN, 0.0);
    let sz_nan = mps_nan.expect_sz();
    assert!(sz_nan.iter().all(|v| v.is_nan()), "MED-11: Mps::expect_sz debe propagar NaN: {sz_nan:?}");
    let (e_nan_mps, ef_nan_mps) = mps_nan.schwinger_energy(1.0, 0.2, 0.5, &[0; 4]);
    assert!(e_nan_mps.is_nan() && ef_nan_mps.iter().all(|v| v.is_nan()), "MED-11: schwinger_energy debe propagar NaN");

    let mpo4 = schwinger_2f_exact_mpo(4, 1.0, 0.45, 0.5);
    let (_, mut u1_scaled) = run_u1_dmrg(&mpo4, 12, 2);
    for t in &mut u1_scaled.tensors {
        for v in t {
            *v *= 1e40; // (1e40)^8 = 1e320 > f64::MAX sin renormalización por enlace
        }
    }
    u1_scaled.right_canonicalize();
    let occ_sc = u1_scaled.local_occupations_right_canonical();
    assert!(occ_sc.iter().all(|v| v.is_finite() && (-1e-9..=1.0 + 1e-9).contains(v)), "MED-11: right_canonicalize debe evitar overflow: {occ_sc:?}");
    u1_scaled.tensors[0][0] = f64::NAN;
    let occ_nan = u1_scaled.local_occupations_right_canonical();
    assert!(occ_nan.iter().all(|v| v.is_nan()), "MED-11: U1Mps debe propagar NaN: {occ_nan:?}");

    let mut bad_mpo = SparseMpo::xxz(4, 1.0, 1.0);
    bad_mpo.entries[1].push((0, 0, 0, 0, f64::NAN));
    let (e_dmrg_nan, _) = run_dmrg(&bad_mpo, 8, 2, 7);
    assert!(e_dmrg_nan.is_nan(), "MED-11: run_dmrg debe propagar NaN y no devolver e_best obsoleto: {e_dmrg_nan}");

    // 8. MED-12: fotón oscuro compacto conserva energía + seed_thomas_fermi rechazado en Dirac 3D
    let mut udp = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    udp.set_em(2, 0.6, 0.25);
    udp.em.compact = true;
    udp.set_field_substeps(4);
    udp.set_dark_photon(true, 0.15, 0.2);
    udp.em.a[0] = 2.0; // q*B = 1.2 rad (régimen compacto no lineal)
    udp.em.e[0] = 0.5;
    let e_dp0 = udp.dark_photon_energy()[0];
    udp.step_n(20);
    let e_dp1 = udp.dark_photon_energy()[0];
    assert!(
        e_dp0.is_finite() && e_dp1.is_finite() && (e_dp1 - e_dp0).abs() < 0.05 * e_dp0.abs().max(1.0),
        "MED-12: fotón oscuro compacto debe conservar energía simpléctica: {e_dp0} -> {e_dp1}"
    );

    let mut u_dir3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, -0.1, 1.0);
    u_dir3.set_scenario(2);
    u_dir3.set_gravity(1, 0.05);
    u_dir3.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.1, 0.0, 0.0, 1, 0);
    let n_dir_before = u_dir3.spinor_norm();
    let tf_bad = u_dir3.seed_thomas_fermi(0.5);
    assert!(tf_bad.iter().all(|v| v.is_nan()), "MED-12: seed_thomas_fermi debe rechazarse en Dirac 3D");
    assert!((u_dir3.spinor_norm() - n_dir_before).abs() < 1e-12, "MED-12: seed_thomas_fermi no debe alterar Dirac 3D");

    // 9. MED-13: circular_mean_trig en [0, period) y entropía von Neumann invariante a escala 1e-100
    let cm = circular_mean_trig(-1e-17, 1.0, 16.0);
    assert!((0.0..16.0).contains(&cm), "MED-13: circular_mean_trig debe quedar en [0, 16), got {cm}");
    let s_tiny = von_neumann_entropy_from_sv(&[1e-100, 1e-100], true);
    assert!((s_tiny - std::f64::consts::LN_2).abs() < 1e-12, "MED-13: entropía 1e-100 debe ser ln(2), got {s_tiny}");

    // 10. MED-15: MIP 3D de render_spinor en modo gauge YM (modo 4) muestra energía YM en z=5 aunque ψ=0
    let mut u_ym_mip = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, 0.0, 1.0);
    u_ym_mip.set_scenario(2);
    u_ym_mip.set_dirac_colour(2);
    u_ym_mip.set_em(2, 0.5, 0.25);
    assert!(!u_ym_mip.ym.e.is_empty(), "MED-15: SU(2) en Dirac 3D debe asignar ym.e");
    let cell_z5 = u_ym_mip.idx(2, 1, 5);
    let ng = u_ym_mip.ym.ng;
    u_ym_mip.ym.e[cell_z5 * ng] = 1.5;
    u_ym_mip.ym.rev = u_ym_mip.ym.rev.wrapping_add(1);
    u_ym_mip.set_render_mode(4);
    u_ym_mip.set_view(0, 0); // MIP
    u_ym_mip.render_rgba();
    let px = 8 + 2; // (x=2, y=1)
    assert!(
        u_ym_mip.image[4 * px] > 0 || u_ym_mip.image[4 * px + 1] > 0 || u_ym_mip.image[4 * px + 2] > 0,
        "MED-15: render_spinor MIP modo 4 debe proyectar energía Yang–Mills en z=5 aunque ψ=0"
    );

    // 11. MED-16: escenario 5 limpia e_cap y escenario 6 (bare) desactiva EM
    let mut u_sc = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_sc.set_capacity(2.0);
    u_sc.set_scenario(5);
    assert_eq!(u_sc.capacity(), 0.0, "MED-16: escenario 5 debe limpiar e_cap");
    let mut u_sc6 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u_sc6.set_em(2, 0.5, 0.25);
    u_sc6.set_scenario_bare(6);
    assert_eq!(u_sc6.em_mode(), 0, "MED-16: set_scenario_bare(6) debe desactivar EM");

    // 12. MED-21: QR pre-reduction en svd_real_tall / svd_complex_tall (m=48, n=8) y total_momentum 3D SU(2)
    let mut rng = SplitMix64::new(0x57_4156_4533);
    let (m_tall, n_tall) = (48usize, 8usize);
    let mut ar = vec![0.0f64; m_tall * n_tall];
    for v in &mut ar {
        *v = rng.gauss();
    }
    let (ur, sr, vtr) = svd_real_tall(&ar, m_tall, n_tall);
    for i in 0..m_tall {
        for j in 0..n_tall {
            let rec: f64 = (0..n_tall).map(|k| ur[i * n_tall + k] * sr[k] * vtr[k * n_tall + j]).sum();
            assert!((rec - ar[i * n_tall + j]).abs() < 1e-11, "MED-21: QR+SVD real mismatch");
        }
    }
    for j1 in 0..n_tall {
        for j2 in 0..n_tall {
            let dot: f64 = (0..m_tall).map(|i| ur[i * n_tall + j1] * ur[i * n_tall + j2]).sum();
            let exp = if j1 == j2 { 1.0 } else { 0.0 };
            assert!((dot - exp).abs() < 1e-11, "MED-21: U real no ortonormal");
        }
    }
    let mut ac = vec![cx(0.0, 0.0); m_tall * n_tall];
    for z in &mut ac {
        *z = cx(rng.gauss(), rng.gauss());
    }
    let (uc, sc, vhc) = svd_complex_tall(&ac, m_tall, n_tall);
    for i in 0..m_tall {
        for j in 0..n_tall {
            let rec: Complex<f64> = (0..n_tall).map(|k| uc[i * n_tall + k] * sc[k] * vhc[k * n_tall + j]).sum();
            assert!((rec - ac[i * n_tall + j]).norm() < 1e-11, "MED-21: QR+SVD compleja mismatch");
        }
    }

    let mut u_mom = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u_mom.set_gauge_group(2);
    u_mom.inject_wavepacket(4, 4, 4, 1.5, 10.0, 0.35, -0.25, 0.15, 0.0);
    let norm = u_mom.total_norm();
    let px = u_mom.total_momentum(0);
    let py = u_mom.total_momentum(1);
    let pz = u_mom.total_momentum(2);
    assert!(norm > 0.0 && px > 0.0 && py < 0.0 && pz > 0.0, "MED-21: total_momentum 3D SU(2) signo erróneo: ({px}, {py}, {pz})");
    assert!((px / norm - 0.35).abs() < 0.05, "MED-21: px/N inesperado: {}", px / norm);
    assert!((py / norm + 0.25).abs() < 0.05, "MED-21: py/N inesperado: {}", py / norm);
    assert!((pz / norm - 0.15).abs() < 0.05, "MED-21: pz/N inesperado: {}", pz / norm);
}

#[test]
fn t286_ola3_audit_p2_regressions() {
    use crate::dmrg::run_two_species_lorentz_rg;
    use crate::fftn::{wavenumber, FftN};
    use crate::linalg::C;
    use crate::mps::Mps;
    use crate::studies::extract_lanczos_ir_pole;
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step_ws, TdvpWorkspace, U1Cmps,
    };

    // 1. M-09: step_n guarda precondiciones exactas (Grover/Dirac2d) y detiene Skyrme al converger L-BFGS
    let mut u_gr = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_gr.buffer_read.clear();
    assert_eq!(u_gr.step_n(5), 0, "M-09: Grover sin buffer_read no debe avanzar step_n");
    assert_eq!(u_gr.t, 0, "M-09: Grover sin buffer_read no debe incrementar t");

    let mut u_d2 = QuantumSpacetimeUniverse::new(8, 8, 1, 0.2, 0.0, 1.0);
    u_d2.set_scenario(2);
    u_d2.buffer_write.clear();
    assert_eq!(u_d2.step_n(4), 0, "M-09: Dirac2d sin buffer_write no debe avanzar step_n");
    assert_eq!(u_d2.t, 0, "M-09: Dirac2d sin buffer_write no debe incrementar t");

    let mut u_sky = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_sky.set_scenario(8);
    u_sky.skyrme_init(1, 1.0, 2.0);
    let sky_done = u_sky.step_n(10_000);
    assert!(
        sky_done > 0 && sky_done < 10_000,
        "M-09: step_n en Skyrme debe detenerse al converger L-BFGS en lugar de consumir los 10000 pasos (ran={sky_done})"
    );
    assert_eq!(u_sky.t, sky_done, "M-09: t debe registrar solo las iteraciones ejecutadas por Skyrme");

    // 2. M-13: extract_lanczos_ir_pole propaga NaN en e0/evals/vecs y coincide en caso finito
    assert!(extract_lanczos_ir_pole(f64::NAN, &[1.0], &[vec![1.0]], 1e-4, 1e-3, 1e-6).is_nan());
    assert!(extract_lanczos_ir_pole(0.0, &[f64::NAN], &[vec![1.0]], 1e-4, 1e-3, 1e-6).is_nan());
    assert!(extract_lanczos_ir_pole(0.0, &[1.0], &[vec![f64::NAN]], 1e-4, 1e-3, 1e-6).is_nan());
    let pole_ok = extract_lanczos_ir_pole(1.0, &[1.5, 2.5], &[vec![0.8], vec![0.6]], 1e-4, 1e-3, 1e-6);
    assert!((pole_ok - 0.5).abs() < 1e-12, "M-13: polo IR esperado 0.5, obtenido {pole_ok}");

    // 3. M-14: apply_schwinger_electric_mpo_theta acota chi_max y propaga NaN sin pánico
    let mut mps = Mps::neel_vacuum(4);
    let q_ext = [0i32; 4];
    let clipped = mps.apply_schwinger_electric_mpo_theta(C::new(0.0, 0.1), &q_ext, 0.25, 2, usize::MAX, 1e-12);
    assert_eq!(clipped, 0, "M-14: apply_schwinger_electric_mpo_theta sin recorte de flujo esperado (clipped={clipped})");
    let max_chi = mps.dr.iter().copied().max().unwrap_or(0);
    assert!(max_chi > 0 && max_chi <= 512, "M-14: chi_max debe acotarse sin overflow (max_chi={max_chi})");
    let sz_ok = mps.expect_sz();
    assert!(sz_ok.iter().all(|v| v.is_finite()), "M-14: expect_sz finito esperado: {sz_ok:?}");
    mps.apply_schwinger_electric_mpo_theta(C::new(f64::NAN, 0.0), &q_ext, 0.0, 2, 16, 1e-12);
    assert!(mps.expect_sz().iter().all(|v| v.is_nan()), "M-14: alpha=NaN debe envenenar MPS con NaN");

    // 4. M-16 (U(1)-MPS, TDVP, DMRG): rung_neel_correlator_right_canonical coincide con rung_neel_correlator y TDVP conserva norma/energía
    let mpo4 = schwinger_2f_exact_mpo(4, 1.0, 0.35, 0.4);
    let (_, mut gs4) = run_u1_dmrg(&mpo4, 16, 4);
    let corr_ref = gs4.rung_neel_correlator(0, 2);
    gs4.right_canonicalize();
    let corr_fast = gs4.rung_neel_correlator_right_canonical(0, 2);
    assert!(
        (corr_fast - corr_ref).abs() < 1e-12,
        "M-16: rung_neel_correlator_right_canonical difiere: {corr_fast} vs {corr_ref}"
    );
    let mut tdvp_psi = U1Cmps::from_real(&gs4);
    let mut tdvp_ws = TdvpWorkspace::new();
    let l_tdvp = tdvp_psi.l;
    let mut l_env = vec![Vec::new(); l_tdvp + 1];
    let mut r_env = vec![Vec::new(); l_tdvp + 1];
    l_env[0] = vec![C::new(1.0, 0.0)];
    r_env[l_tdvp] = vec![C::new(1.0, 0.0)];
    for i in (0..l_tdvp).rev() {
        let dr = tdvp_psi.q_bonds[i + 1].len();
        let dl = tdvp_psi.q_bonds[i].len();
        let dw_r = mpo4.sites[i].dr;
        let dw_l = mpo4.sites[i].dl;
        let mut nxt = vec![C::new(0.0, 0.0); dl * dw_l * dl];
        let a = &tdvp_psi.tensors[i];
        for term in &mpo4.sites[i].terms {
            for s2 in 0..2 {
                for s1 in 0..2 {
                    let op = term.c * term.op[s2][s1];
                    if op == 0.0 {
                        continue;
                    }
                    for al in 0..dl {
                        for bl in 0..dl {
                            let mut acc = C::new(0.0, 0.0);
                            for ar in 0..dr {
                                let aa = a[(al * 2 + s1) * dr + ar];
                                if aa == C::new(0.0, 0.0) {
                                    continue;
                                }
                                for br in 0..dr {
                                    let bb = a[(bl * 2 + s2) * dr + br].conj();
                                    let rv = r_env[i + 1][(ar * dw_r + term.r) * dr + br];
                                    acc += aa * bb * rv;
                                }
                            }
                            nxt[(al * dw_l + term.l) * dl + bl] += acc * op;
                        }
                    }
                }
            }
        }
        r_env[i] = nxt;
    }
    let ok1 = tdvp_2site_step_ws(&mut tdvp_psi, &mpo4, &mut l_env, &mut r_env, 0.05, 16, &mut tdvp_ws);
    let ok2 = tdvp_2site_step_ws(&mut tdvp_psi, &mpo4, &mut l_env, &mut r_env, 0.05, 16, &mut tdvp_ws);
    assert!(ok1 && ok2, "M-16: tdvp_2site_step_ws debe completar 2 pasos sin error");
    assert!(
        tdvp_psi.tensors.iter().all(|t| t.iter().all(|z| z.re.is_finite() && z.im.is_finite())),
        "M-16: tensores TDVP deben permanecer finitos"
    );
    let rg_out = run_two_species_lorentz_rg(4, 1.0, 1.0, 0.2, 8);
    assert!(!rg_out.is_empty() && rg_out.iter().all(|v| v.is_finite()), "M-16: DMRG ladder debe mantenerse finito");

    // 5. M-16 (analysis.rs): total_momentum 3D con tiling (w=20 > 16) coincide con FFT 3D completa a <1e-12
    let mut u_t3 = QuantumSpacetimeUniverse::new(20, 10, 8, 0.4, 0.0, 1.0);
    u_t3.seed_random_soup(1.2, 314);
    u_t3.boost_field(0.31, -0.43, 0.27);
    let p_tiled = [u_t3.total_momentum(0), u_t3.total_momentum(1), u_t3.total_momentum(2)];
    let mut fft3 = FftN::new(u_t3.w, u_t3.h, u_t3.d);
    let mut buf3 = vec![C::new(0.0, 0.0); u_t3.n];
    let stride3 = u_t3.stride();
    let namp3 = u_t3.nc * u_t3.ncol;
    let kx_t: Vec<f64> = (0..u_t3.w).map(|i| wavenumber(i, u_t3.w)).collect();
    let ky_t: Vec<f64> = (0..u_t3.h).map(|i| wavenumber(i, u_t3.h)).collect();
    let kz_t: Vec<f64> = (0..u_t3.d).map(|i| wavenumber(i, u_t3.d)).collect();
    let mut p_ref = [0.0f64; 3];
    for ch in 0..namp3 {
        for (i, slot) in buf3.iter_mut().enumerate() {
            *slot = C::new(u_t3.buffer_read[i * stride3 + 2 * ch] as f64, u_t3.buffer_read[i * stride3 + 2 * ch + 1] as f64);
        }
        fft3.forward(&mut buf3);
        for (z, &kz) in kz_t.iter().enumerate() {
            for (y, &ky) in ky_t.iter().enumerate() {
                let row = (z * u_t3.h + y) * u_t3.w;
                for (x, &kx) in kx_t.iter().enumerate() {
                    let ns = buf3[row + x].norm_sqr();
                    p_ref[0] += kx * ns;
                    p_ref[1] += ky * ns;
                    p_ref[2] += kz * ns;
                }
            }
        }
    }
    for ax in 0..3 {
        let pr = p_ref[ax] / u_t3.n as f64;
        assert!(
            (p_tiled[ax] - pr).abs() <= 1e-12 * pr.abs().max(1.0),
            "M-16: total_momentum 3D tiled eje {ax} difiere: {} vs {pr}",
            p_tiled[ax]
        );
    }

    // 6. M-16 (light.rs, unruh.rs, analog.rs, yangmills.rs, weyl.rs, sm.rs)
    let mut u_l = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    u_l.set_scenario(4);
    u_l.inject_light_packet(16.0, 16.0, 3.0, 3.0, 0.35);
    let uw = u_l.light_upper_weight();
    assert!(uw > 0.99 && uw <= 1.0 + 1e-9, "M-16: light_upper_weight con tabla 1D debe superar 0.99 (got {uw})");

    let mut u_un = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let occ_ptr = u_un.unruh_occupations(10, 0.3);
    let occ_len = u_un.unruh_occupations_len() as usize;
    assert!(occ_len >= 20 && !occ_ptr.is_null(), "M-16: unruh_occupations con Jacobi 4x4 vacío");
    // SAFETY: occ_ptr apunta al vector interno del propio universo con al menos occ_len elementos f64.
    let occ_slice = unsafe { std::slice::from_raw_parts(occ_ptr, occ_len) };
    assert!(occ_slice.iter().all(|v| v.is_finite()), "M-16: unruh_occupations debe ser completamente finito");

    let mut u_an = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    u_an.acoustic_strip_init(32, 2, -1.2, -0.05, 8.0, 0.4);
    let sinfo = u_an.strip_info();
    assert!(sinfo.len() == 18 && sinfo.iter().all(|v| v.is_finite()) && sinfo[0] > 0.0, "M-16: Strip simétrica debe dar strip_info finito");

    let mut u_ym = QuantumSpacetimeUniverse::new(6, 6, 6, 0.4, 0.0, 1.0);
    u_ym.set_gauge_group(2);
    u_ym.set_em(1, 0.25, 0.35);
    u_ym.seed_gluon_bath(0.3, 42);
    u_ym.ym.e.fill(0.0);
    let e_fast = u_ym.ym_energy();
    let mut w_ref = 0.0;
    for i in 0..u_ym.n {
        for a in 0..u_ym.dim {
            for b in (a + 1)..u_ym.dim {
                w_ref += 2.0 - u_ym.ym_plaq_p(i, a, b).trace().re;
            }
        }
    }
    let e_ref = 2.0 * u_ym.em.kappa * w_ref;
    assert!((e_fast - e_ref).abs() < 1e-11, "M-16: ym_energy cuaterniónico SU(2) difiere: {e_fast} vs {e_ref}");

    let u_w = QuantumSpacetimeUniverse::new(8, 8, 8, 0.0, 0.0, 1.0);
    let w_branch = u_w.weyl_adiabatic_branch_2d(8, 8, 0, 1, -0.4, 0.4, 0.1, 0.1);
    assert!(!w_branch.is_empty() && w_branch.iter().all(|v| v.is_finite()), "M-16: weyl_adiabatic_branch debe ser finito");

    let mut u_sm = QuantumSpacetimeUniverse::new(6, 6, 6, 0.2, 0.0, 1.0);
    u_sm.set_scenario_sm(1, false, false, 0.6, 0.35, 0.0);
    u_sm.inject_sm_packet(0, 3.0, 3.0, 3.0, 1.2, 0.2, 0.0, 0.0, 0);
    let n_sm0 = u_sm.species_norm(0) + u_sm.species_norm(1);
    let g_before = u_sm.sm_gauss_residuals();
    u_sm.sm_random_gauge(0.2, 99);
    let g_after = u_sm.sm_gauss_residuals();
    let n_sm1 = u_sm.species_norm(0) + u_sm.species_norm(1);
    assert!(
        g_after[0].is_nan()
            && g_after[1].is_finite()
            && g_after[2].is_finite()
            && (g_after[1] - g_before[1]).abs() < 1e-12
            && (g_after[2] - g_before[2]).abs() < 1e-12
            && (n_sm1 - n_sm0).abs() < 1e-12,
        "M-16: sm_random_gauge sin quarks debe conservar invariancia gauge SU(2)xU(1) y norma del doblete: {g_before:?} -> {g_after:?}, norm {n_sm0} -> {n_sm1}"
    );

    // 7. M-20: expansion_active() refleja exactamente set_expansion(true/false)
    let mut u_ex = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_ex.set_gravity(1, 1e-4);
    assert!(!u_ex.expansion_active(), "M-20: expansion_active debe iniciar en false");
    u_ex.set_expansion(true, 4.0);
    assert!(u_ex.expansion_active(), "M-20: expansion_active debe ser true tras set_expansion(true)");
    u_ex.set_expansion(false, 4.0);
    assert!(!u_ex.expansion_active(), "M-20: expansion_active debe volver a false tras set_expansion(false)");
}

#[test]
fn t288_ola3_p2_perf_eigen_sm_openq_seed_analysis_and_analog_batch() {
    use crate::dmrg::run_two_species_lorentz_rg;
    use crate::linalg::{eig, hermitian_eig};
    use crate::open_quantum::{run_false_vacuum_lockdown, DoubleWellConfig};
    use crate::sun::{quat_apply_dag_doublet, quat_apply_doublet, quat_exp_minus_i, quat_store, Mat};
    use crate::via_a_qca4::run_via_a_chiral_kaplan_sen_n4;
    use rustfft::num_complex::Complex;

    let cx = |re: f64, im: f64| Complex::new(re, im);

    // 1. PERF-03: ActiveEngine::AnalogBatch no avanza el reloj en step_n() ni hace pasos vacíos
    let mut u_batch = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_batch.set_scenario(10);
    u_batch.an.setup = 1;
    u_batch.engine = u_batch.compute_engine();
    assert_eq!(u_batch.compute_engine(), crate::ActiveEngine::AnalogBatch);
    let done = u_batch.step_n(10);
    assert_eq!(done, 0, "PERF-03: AnalogBatch step_n debe devolver 0");
    assert_eq!(u_batch.time_step(), 0, "PERF-03: AnalogBatch no debe incrementar time_step");

    // 2. PERF-05: eigen.rs (schur_eig por filas, hermitian_eig real plano y complejo hermítico por filas)
    let mut rng = SplitMix64::new(0x01A3_E16E);
    // 2a. No simétrica 8x8 -> schur_eig + autovectores complejos
    let n_ns = 8usize;
    let a_ns: Vec<Complex<f64>> = (0..n_ns * n_ns).map(|_| cx(rng.gauss(), rng.gauss() * 0.5)).collect();
    let res_ns = eig(a_ns.clone(), n_ns);
    assert_eq!(res_ns.values.len(), n_ns);
    assert_eq!(res_ns.vectors.len(), n_ns);
    let mut max_res_ns = 0.0f64;
    for k in 0..n_ns {
        let lam = res_ns.values[k];
        let v = &res_ns.vectors[k];
        let v_norm: f64 = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        assert!(v_norm > 0.5 && v_norm.is_finite());
        for i in 0..n_ns {
            let mut av = cx(0.0, 0.0);
            for j in 0..n_ns {
                av += a_ns[i * n_ns + j] * v[j];
            }
            max_res_ns = max_res_ns.max((av - lam * v[i]).norm());
        }
    }
    assert!(max_res_ns < 1e-11, "PERF-05: residuo eig(8x8) excesivo: {max_res_ns:.3e}");

    // 2b. Real simétrica 14x14 -> ruta plana symmetric_eig_flat en hermitian_eig
    let n_rs = 14usize;
    let mut a_rs = vec![cx(0.0, 0.0); n_rs * n_rs];
    for i in 0..n_rs {
        a_rs[i * n_rs + i] = cx(rng.gauss(), 0.0);
        for j in (i + 1)..n_rs {
            let val = rng.gauss();
            a_rs[i * n_rs + j] = cx(val, 0.0);
            a_rs[j * n_rs + i] = cx(val, 0.0);
        }
    }
    let (ev_rs, vec_rs) = hermitian_eig(a_rs.clone(), n_rs);
    assert_eq!(ev_rs.len(), n_rs);
    for k in 1..n_rs {
        assert!(ev_rs[k] >= ev_rs[k - 1] - 1e-12, "PERF-05: autovalores reales no ordenados");
    }
    let mut max_res_rs = 0.0f64;
    let mut max_orth_rs = 0.0f64;
    for k in 0..n_rs {
        for i in 0..n_rs {
            let mut av = cx(0.0, 0.0);
            for j in 0..n_rs {
                av += a_rs[i * n_rs + j] * vec_rs[j * n_rs + k];
            }
            max_res_rs = max_res_rs.max((av - cx(ev_rs[k], 0.0) * vec_rs[i * n_rs + k]).norm());
        }
        for l in 0..n_rs {
            let mut dot = cx(0.0, 0.0);
            for i in 0..n_rs {
                dot += vec_rs[i * n_rs + k].conj() * vec_rs[i * n_rs + l];
            }
            let target = if k == l { cx(1.0, 0.0) } else { cx(0.0, 0.0) };
            max_orth_rs = max_orth_rs.max((dot - target).norm());
        }
    }
    assert!(max_res_rs < 1e-11 && max_orth_rs < 1e-11, "PERF-05: real flat hermitian_eig res={max_res_rs:.3e} orth={max_orth_rs:.3e}");

    // 2c. Compleja hermítica 12x12 -> hermitian_tridiag_core por filas con phis precalculadas
    let n_ch = 12usize;
    let mut a_ch = vec![cx(0.0, 0.0); n_ch * n_ch];
    for i in 0..n_ch {
        a_ch[i * n_ch + i] = cx(rng.gauss(), 0.0);
        for j in (i + 1)..n_ch {
            let z = cx(rng.gauss(), rng.gauss());
            a_ch[i * n_ch + j] = z;
            a_ch[j * n_ch + i] = z.conj();
        }
    }
    let (ev_ch, vec_ch) = hermitian_eig(a_ch.clone(), n_ch);
    let mut max_res_ch = 0.0f64;
    let mut max_orth_ch = 0.0f64;
    for k in 0..n_ch {
        for i in 0..n_ch {
            let mut av = cx(0.0, 0.0);
            for j in 0..n_ch {
                av += a_ch[i * n_ch + j] * vec_ch[j * n_ch + k];
            }
            max_res_ch = max_res_ch.max((av - cx(ev_ch[k], 0.0) * vec_ch[i * n_ch + k]).norm());
        }
        for l in 0..n_ch {
            let mut dot = cx(0.0, 0.0);
            for i in 0..n_ch {
                dot += vec_ch[i * n_ch + k].conj() * vec_ch[i * n_ch + l];
            }
            let target = if k == l { cx(1.0, 0.0) } else { cx(0.0, 0.0) };
            max_orth_ch = max_orth_ch.max((dot - target).norm());
        }
    }
    assert!(max_res_ch < 1e-11 && max_orth_ch < 1e-11, "PERF-05: complex hermitian_eig res={max_res_ch:.3e} orth={max_orth_ch:.3e}");

    // 3. PERF-06: HopLink compacto con Quat SU(2), quat_apply_doublet y SM 1G/3G Gauss + norma
    assert!(
        std::mem::size_of::<crate::sm::HopLink>() <= 280,
        "PERF-06: HopLink debe usar Quat compacto (<=280 B), actual={}",
        std::mem::size_of::<crate::sm::HopLink>()
    );
    let q = quat_exp_minus_i(&[0.37, -0.81, 0.54]);
    let mut raw_u2 = [0.0f64; 8];
    quat_store(&q, &mut raw_u2);
    let mat_u2 = Mat::load(2, &raw_u2);
    let dbl = [cx(0.7, -0.3), cx(-0.2, 0.9)];
    let q_fwd = quat_apply_doublet(&q, dbl);
    let m_fwd = mat_u2.apply(&[dbl[0], dbl[1], cx(0.0, 0.0)]);
    let q_dag = quat_apply_dag_doublet(&q, dbl);
    let m_dag = mat_u2.apply_dag(&[dbl[0], dbl[1], cx(0.0, 0.0)]);
    for idx in 0..2 {
        assert!((q_fwd[idx] - m_fwd[idx]).norm() < 1e-14);
        assert!((q_dag[idx] - m_dag[idx]).norm() < 1e-14);
    }
    for gens in [1u32, 3u32] {
        let mut usm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.0, 0.0, 1.0);
        usm.set_scenario_sm(gens, true, true, 0.6, 0.4, 0.8);
        usm.seed_sm_random(0.12, 300 + gens);
        usm.sm_store_gauss_reference();
        let n0: f64 = usm.sm.psi.iter().map(|v| v * v).sum();
        usm.step_n(4);
        let n1: f64 = usm.sm.psi.iter().map(|v| v * v).sum();
        let g = usm.sm_gauss_residuals();
        assert!((n1 - n0).abs() < 1e-11 * n0.max(1.0), "PERF-06 SM {gens}G norma: {n0} vs {n1}");
        assert!(g.iter().all(|&v| v.is_finite() && v < 1e-11), "PERF-06 SM {gens}G Gauss: {g:?}");
    }

    // 4. PERF-06: run_false_vacuum_lockdown real×complejo y modo unitario fusionado
    let fv_unitary = run_false_vacuum_lockdown(DoubleWellConfig {
        lambda: 0.5,
        v: 1.1,
        eps: 0.15,
        hbar: 0.5,
        gamma_dec: 0.0,
        monitor_kind: 0,
        t_max: 6.0,
        steps: 120,
    });
    assert!(fv_unitary.len() >= 10 && fv_unitary.iter().all(|v| v.is_finite()));
    assert!(fv_unitary[4] < 1e-11, "PERF-06 FV unitario trace_err={}", fv_unitary[4]);
    assert!((fv_unitary[3] - 1.0).abs() < 1e-10, "PERF-06 FV unitario purity={}", fv_unitary[3]);

    let fv_open = run_false_vacuum_lockdown(DoubleWellConfig {
        lambda: 0.5,
        v: 1.1,
        eps: 0.15,
        hbar: 0.5,
        gamma_dec: 0.3,
        monitor_kind: 0,
        t_max: 6.0,
        steps: 120,
    });
    assert!(fv_open.len() >= 10 && fv_open.iter().all(|v| v.is_finite()));
    assert!(fv_open[4] < 1e-11, "PERF-06 FV abierto trace_err={}", fv_open[4]);
    assert!(fv_open[3] > 0.0 && fv_open[3] < 0.9999, "PERF-06 FV abierto purity={}", fv_open[3]);

    // 5. PERF-06: yukawa_step puebla tablas de vecinos O(1) aunque em.mode == 0, y FftN::try_new acota tile_buf a TILE.min(w)
    let mut uy = QuantumSpacetimeUniverse::new(12, 12, 1, 0.25, 0.0, 1.0);
    uy.set_scenario(2);
    uy.set_em(0, 0.0, 0.25);
    uy.set_yukawa(2, 0.4, 1.0, 0.35);
    uy.inject_energy_blob(6, 6, 0, 1.8, 4.0);
    uy.step_n(3);
    assert_eq!(uy.em.nbp.len(), 2 * uy.n, "PERF-06: yukawa_step debe construir tablas de vecinos nbp");
    assert!(uy.dmass.phi.iter().all(|v| v.is_finite()));
    let fft_narrow = crate::fftn::FftN::try_new(4, 32, 1).expect("FftN::try_new(4, 32, 1)");
    assert_eq!(fft_narrow.tile_buf_len(), 33 * 4, "PERF-06: tile_buf debe acotarse a TILE.min(w) cuando w < TILE");

    // 6. PERF-06: run_soliton_analysis (tablas trig 1D 2D/3D) y box_blur_axis (sin rem_euclid)
    let mut us2 = QuantumSpacetimeUniverse::new(24, 24, 1, 0.4, 0.0, 1.0);
    us2.inject_energy_blob(7, 15, 0, 1.8, 8.0);
    assert!(us2.analyze_solitons() >= 1);
    let st2 = &us2.sol.stats;
    assert!((st2[2] - 7.0).abs() < 0.15 && (st2[3] - 15.0).abs() < 0.15, "PERF-06 2D centroid={:?}", &st2[2..4]);

    let mut us3 = QuantumSpacetimeUniverse::new(12, 12, 12, 0.4, 0.0, 1.0);
    us3.inject_energy_blob(4, 7, 9, 1.6, 8.0);
    assert!(us3.analyze_solitons() >= 1);
    let st3 = &us3.sol.stats;
    assert!(
        (st3[2] - 4.0).abs() < 0.2 && (st3[3] - 7.0).abs() < 0.2 && (st3[4] - 9.0).abs() < 0.2,
        "PERF-06 3D centroid={:?}",
        &st3[2..5]
    );

    let mut usoup = QuantumSpacetimeUniverse::new(6, 6, 1, 0.3, 0.0, 1.0);
    usoup.seed_random_soup(9.0, 42);
    let snorm = usoup.total_norm();
    assert!(snorm.is_finite() && snorm > 0.0, "PERF-06 box_blur_axis con r>len falló: {snorm}");

    // 7. PERF-04: determinismo exacto bajo par_map en DMRG dos especies y Kaplan-Sen N=4
    let rg1 = run_two_species_lorentz_rg(6, 1.0, 0.35, 0.25, 16);
    let rg2 = run_two_species_lorentz_rg(6, 1.0, 0.35, 0.25, 16);
    assert_eq!(rg1, rg2, "PERF-04: run_two_species_lorentz_rg debe ser determinista bajo par_map");
    assert!(!rg1.is_empty() && rg1.iter().all(|v| v.is_finite()));

    let ks1 = run_via_a_chiral_kaplan_sen_n4(6, 0.55);
    let ks2 = run_via_a_chiral_kaplan_sen_n4(6, 0.55);
    assert_eq!(ks1, ks2, "PERF-04: run_via_a_chiral_kaplan_sen_n4 debe ser determinista bajo par_map");
    assert!(!ks1.is_empty() && ks1.iter().all(|v| v.is_finite()));
}

#[test]
fn t284_wave3_p2_flrw_tdvp_autocorr_wall_and_perf() {
    use crate::flrw::FlrwModel;
    use crate::linalg::{svd_complex_tall_into, svd_real_tall_into, SvdWorkspace, C};
    use crate::research_io::integrated_autocorr_time;
    use crate::rng::SplitMix64;
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step_ws, TdvpWorkspace, U1Cmps,
    };

    // 1. P2-1 / P2-12: FlrwModel con h0 <= 0 o no finito devuelve NaN (sin división por cero)
    for bad_h0 in [0.0, -0.5, f64::NAN, f64::INFINITY] {
        let m = FlrwModel::Lcdm { h0: bad_h0, omega_m: 0.3, omega_r: 0.0 };
        assert!(m.hubble_km_s_mpc(1.0).is_nan(), "hubble_km_s_mpc con h0={bad_h0} debe ser NaN");
        assert!(m.e_of_z(1.0).is_nan(), "e_of_z con h0={bad_h0} debe ser NaN");
        assert!(m.h_dot_km_s_mpc2(1.0).is_nan(), "h_dot_km_s_mpc2 con h0={bad_h0} debe ser NaN");
        assert!(m.h_bar_km_s_mpc().is_nan(), "h_bar_km_s_mpc con h0={bad_h0} debe ser NaN");
    }

    // 2. P2-4: tdvp_2site_step_ws con dt == 0.0 es no-op exacto y preserva center_s / bond_s / entrelazamiento
    let mpo = schwinger_2f_exact_mpo(3, 1.0, 0.7, 0.4);
    let (_, gs) = run_u1_dmrg(&mpo, 12, 3);
    let mut cmps = U1Cmps::from_real(&gs);
    let l_sites = cmps.l;
    let mut l_env = vec![Vec::new(); l_sites + 1];
    let mut r_env = vec![Vec::new(); l_sites + 1];
    l_env[0] = vec![C::new(1.0, 0.0)];
    r_env[l_sites] = vec![C::new(1.0, 0.0)];
    for i in (0..l_sites).rev() {
        let dli = cmps.q_bonds[i].len();
        let dri = cmps.q_bonds[i + 1].len();
        let w = &mpo.sites[i];
        let mut nxt = vec![C::new(0.0, 0.0); dli * w.dl * dli];
        for t in &w.terms {
            for s1 in 0..2 {
                for s2 in 0..2 {
                    let v = t.c * t.op[s2][s1];
                    if v == 0.0 {
                        continue;
                    }
                    for al in 0..dli {
                        for ar in 0..dri {
                            let a1 = cmps.tensors[i][s1 * dli * dri + al * dri + ar];
                            for bl in 0..dli {
                                for br in 0..dri {
                                    let a2 = cmps.tensors[i][s2 * dli * dri + bl * dri + br].conj();
                                    nxt[(al * w.dl + t.l) * dli + bl] +=
                                        a1 * a2 * r_env[i + 1][(ar * w.dr + t.r) * dri + br] * v;
                                }
                            }
                        }
                    }
                }
            }
        }
        r_env[i] = nxt;
    }
    let s_mid_before = cmps.entanglement_at(3);
    let center_before = cmps.center_s.clone();
    let bond_before = cmps.bond_s.clone();
    let mut tws = TdvpWorkspace::new();
    assert!(tdvp_2site_step_ws(&mut cmps, &mpo, &mut l_env, &mut r_env, 0.0, 12, &mut tws));
    assert_eq!(cmps.center_s, center_before, "P2-4: dt==0.0 debe preservar center_s");
    assert_eq!(cmps.bond_s, bond_before, "P2-4: dt==0.0 debe preservar bond_s");
    assert_eq!(cmps.entanglement_at(3), s_mid_before, "P2-4: dt==0.0 debe preservar entrelazamiento");

    // 3. P2-5: integrated_autocorr_time para n > MAX_FFT_AXIS/2 cae limpiamente al bucle directo (finito, no NaN)
    let n_big = 524_290usize;
    let series: Vec<f64> = (0..n_big).map(|i| if (i & 1) == 0 { 1.0 } else { -1.0 }).collect();
    let tau_big = integrated_autocorr_time(&series);
    assert!(tau_big.is_finite() && tau_big >= 0.5, "P2-5: autocorr con n={n_big} debe ser finita, obtenido {tau_big}");

    // 4. P2-6: add_wall limpia fl.psi; reset_derived_state conserva phi_min/phi_max; reset_after_field_replace reinicia expansión
    let mut uf = QuantumSpacetimeUniverse::new(16, 16, 1, 0.2, 0.0, 1.0);
    uf.set_scenario(2);
    uf.set_flavour_mixing(&[0.15, 0.35], &[0.6], 0.0);
    uf.inject_flavour_packet(8.0, 2.0, 0.3, 0);
    uf.add_wall(6, 6, 0, 4, 4, 1);
    let fl_st = 2 * uf.fl.nf;
    let wall_cell = 7 * 16 + 7;
    assert!(
        uf.fl.psi[wall_cell * fl_st..(wall_cell + 1) * fl_st].iter().all(|z| z.norm_sqr() == 0.0),
        "P2-6: add_wall debe anular self.fl.psi dentro del muro"
    );

    let mut ug = QuantumSpacetimeUniverse::new(16, 16, 1, 0.3, 0.0, 1.0);
    ug.add_frozen_source(8.0, 8.0, 0.0, 2.5, 1.5);
    ug.set_expansion(true, 5.0);
    ug.grav.exp_tau = 4.2;
    ug.grav.exp_a = 1.75;
    ug.grav.exp_stopped = true;
    ug.seed_random_soup(1.0, 99);
    assert!(
        ug.grav.phi_min < ug.grav.phi_max,
        "P2-6: reset_derived_state debe refrescar phi_min/phi_max con phi_ext activo ({}..{})",
        ug.grav.phi_min,
        ug.grav.phi_max
    );
    assert_eq!(ug.grav.exp_tau, 0.0, "P2-6: reset_after_field_replace debe reiniciar exp_tau");
    assert_eq!(ug.grav.exp_a, 1.0, "P2-6: reset_after_field_replace debe reiniciar exp_a");
    assert!(!ug.grav.exp_stopped, "P2-6: reset_after_field_replace debe limpiar exp_stopped");

    // 5. P2-10: Householder bidiag + Golub-Kahan QR SVD (n >= 24) real y complejo (rango completo, mal condicionado, rango deficiente, escala extrema)
    let mut rng = SplitMix64::new(0x5BD1_E995);
    let mut ws_r = SvdWorkspace::<f64>::new();
    let (mut u_r, mut s_r, mut vt_r) = (Vec::new(), Vec::new(), Vec::new());
    for &(m, n, scale, rank_cap) in &[
        (28usize, 28usize, 1.0f64, 28usize),
        (32, 26, 1e150, 26),
        (26, 30, 1e-150, 26),
        (28, 28, 1.0, 10),
    ] {
        let mut a = vec![0.0f64; m * n];
        if rank_cap < m.min(n) {
            let mut l = vec![0.0; m * rank_cap];
            let mut r = vec![0.0; rank_cap * n];
            for v in &mut l { *v = rng.gauss(); }
            for v in &mut r { *v = rng.gauss(); }
            for i in 0..m {
                for k in 0..rank_cap {
                    let s_k = 10.0f64.powf(-(k as f64));
                    for j in 0..n {
                        a[i * n + j] += l[i * rank_cap + k] * s_k * r[k * n + j] * scale;
                    }
                }
            }
        } else {
            for v in &mut a {
                *v = rng.gauss() * scale;
            }
        }
        svd_real_tall_into(&a, m, n, &mut ws_r, &mut u_r, &mut s_r, &mut vt_r);
        let k = m.min(n);
        assert_eq!(s_r.len(), k);
        assert!(s_r.windows(2).all(|w| w[0] >= w[1] && w[0].is_finite() && w[1] >= 0.0));
        let a_norm = crate::util::scaled_norm_f64(&a).max(1e-300);
        let mut err2 = 0.0f64;
        for i in 0..m {
            for j in 0..n {
                let mut rec = 0.0;
                for c in 0..k {
                    rec += u_r[i * k + c] * s_r[c] * vt_r[c * n + j];
                }
                let d = (rec - a[i * n + j]) / a_norm;
                err2 += d * d;
            }
        }
        assert!(err2.sqrt() < 1e-11, "P2-10 real SVD ({m}x{n}, scale={scale:e}, r={rank_cap}) err={:e}", err2.sqrt());
        // Ortonormalidad de U^T U = I_k y V V^T = I_k
        let mut u_orth = 0.0f64;
        for p in 0..k {
            for q in 0..k {
                let dot: f64 = (0..m).map(|i| u_r[i * k + p] * u_r[i * k + q]).sum();
                let tgt = if p == q { 1.0 } else { 0.0 };
                u_orth = u_orth.max((dot - tgt).abs());
            }
        }
        assert!(u_orth < 1e-11, "P2-10 real SVD U orth err={u_orth:e}");
    }

    let mut ws_c = SvdWorkspace::<C>::new();
    let (mut u_c, mut s_c, mut vh_c) = (Vec::new(), Vec::new(), Vec::new());
    for &(m, n, rank_cap) in &[(28usize, 28usize, 28usize), (30, 26, 12)] {
        let mut a = vec![C::new(0.0, 0.0); m * n];
        if rank_cap < m.min(n) {
            let mut l = vec![C::new(0.0, 0.0); m * rank_cap];
            let mut r = vec![C::new(0.0, 0.0); rank_cap * n];
            for v in &mut l { *v = C::new(rng.gauss(), rng.gauss()); }
            for v in &mut r { *v = C::new(rng.gauss(), rng.gauss()); }
            for i in 0..m {
                for k in 0..rank_cap {
                    let s_k = 10.0f64.powf(-(k as f64) * 0.5);
                    for j in 0..n {
                        a[i * n + j] += l[i * rank_cap + k] * s_k * r[k * n + j];
                    }
                }
            }
        } else {
            for v in &mut a {
                *v = C::new(rng.gauss(), rng.gauss());
            }
        }
        svd_complex_tall_into(&a, m, n, &mut ws_c, &mut u_c, &mut s_c, &mut vh_c);
        let k = m.min(n);
        assert_eq!(s_c.len(), k);
        let a_norm = crate::util::scaled_norm_c64(&a).max(1e-300);
        let mut err2 = 0.0f64;
        for i in 0..m {
            for j in 0..n {
                let mut rec = C::new(0.0, 0.0);
                for c in 0..k {
                    rec += u_c[i * k + c] * s_c[c] * vh_c[c * n + j];
                }
                let d = (rec - a[i * n + j]) / a_norm;
                err2 += d.norm_sqr();
            }
        }
        assert!(err2.sqrt() < 1e-11, "P2-10 complex SVD ({m}x{n}, r={rank_cap}) err={:e}", err2.sqrt());
        let mut u_orth = 0.0f64;
        for p in 0..k {
            for q in 0..k {
                let dot: C = (0..m).map(|i| u_c[i * k + p].conj() * u_c[i * k + q]).sum();
                let tgt = if p == q { C::new(1.0, 0.0) } else { C::new(0.0, 0.0) };
                u_orth = u_orth.max((dot - tgt).norm());
            }
        }
        assert!(u_orth < 1e-11, "P2-10 complex SVD U orth err={u_orth:e}");
    }

    // 6. P2-10 / P2-12: set_view libera e_eff en motor autónomo, render 3D Grover view==2 SIMD, vortex 3D tabla 2D,
    //    seed_higgs_wave modo 3 no asigna em.a, ym_soliton_colours limpia cola cuando count==0
    let mut uh = QuantumSpacetimeUniverse::new(8, 8, 8, 0.4, 0.0, 1.0);
    uh.set_higgs(1, 1.0, 0.2);
    uh.imprint_higgs_vortex(3.5, 4.5, 1, 1.2);
    let wh = 64;
    for z in 1..8 {
        for xy in 0..wh {
            let i0 = 2 * xy;
            let iz = 2 * (z * wh + xy);
            assert!((uh.higgs.phi[iz] - uh.higgs.phi[i0]).abs() < 1e-14);
            assert!((uh.higgs.phi[iz + 1] - uh.higgs.phi[i0 + 1]).abs() < 1e-14);
        }
    }
    uh.set_view(2, 0);
    uh.render_rgba();
    assert_eq!(uh.e_eff_len(), 512);
    uh.set_view(0, 0);
    assert_eq!(uh.e_eff_len(), 0, "P2-10: set_view(0) debe liberar e_eff en motor autónomo Higgs");

    let mut uh3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.4, 0.0, 1.0);
    uh3.set_higgs(3, 1.0, 0.2);
    let prev_em_a = uh3.em.a.len();
    uh3.seed_higgs_wave(0, 1, 0.1);
    assert_eq!(uh3.em.a.len(), prev_em_a, "P2-12: seed_higgs_wave en modo 3 no debe asignar búferes U(1)");

    let mut ug3 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.4, 0.0, 1.0);
    ug3.inject_energy_blob(4, 4, 4, 1.5, 5.0);
    ug3.set_view(2, 0);
    ug3.render_rgba();
    for i in 0..ug3.n {
        let exp = crate::util::e_eff_sat(ug3.density(i), ug3.e_max);
        assert!((ug3.e_eff[i] - exp).abs() < 1e-6, "P2-10 3D Grover view==2 SIMD mismatch en {i}");
    }

    let mut uym = QuantumSpacetimeUniverse::new(16, 16, 1, 0.4, 0.0, 1.0);
    uym.set_gauge_group(2);
    uym.inject_energy_blob(8, 8, 0, 1.5, 8.0);
    assert!(uym.analyze_solitons() >= 1);
    assert!(uym.ym.sol_colour.iter().any(|&v| v != 0.0));
    uym.clear();
    assert_eq!(uym.analyze_solitons(), 0);
    assert!(uym.ym.sol_colour.iter().all(|&v| v == 0.0), "P2-12: ym_soliton_colours debe limpiar cola cuando count==0");
}
