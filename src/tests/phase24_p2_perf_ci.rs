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
        assert!(u.em.fft.is_some(), "seed_gluon_bath debe dejar em.fft cacheado");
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
    assert!(pop2 > 0.85 && pop2 <= 1.0001 && ud.em.fft.is_some(), "Dirac 2D pop2={pop2}, fft={}", ud.em.fft.is_some());

    let mut us = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    us.set_scenario(2);
    us.inject_dirac_packet_3d(3.0, 3.0, 3.0, 1.2, 0.3, 0.0, 0.0, 1, 0);
    let pop3 = us.spinor_band_population();
    let curv = us.spinor_mean_curvature(0);
    let fm = us.static_charge_field_mean(3.0, 3.0, 3.0, 1.0, 1.0, 0);
    assert!(pop3 > 0.8 && curv.is_finite() && fm.is_finite() && us.em.fft.is_some());

    let mut ua = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    ua.inject_energy_blob(4, 4, 0, 1.5, 5.0);
    ua.start_autocorrelation(1);
    ua.step_n(12);
    assert!(ua.autocorrelation_spectrum() > 0 && ua.autocorr.planner.is_some());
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
    assert!(y4[11] < 1e-4, "deriva energía Yee-4 excesiva: {}", y4[11]);
    assert!(y4[12] > 1000.0, "mejora de anisotropía Yee-4 insuficiente: {}", y4[12]);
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
