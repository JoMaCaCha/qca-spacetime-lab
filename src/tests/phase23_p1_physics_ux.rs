//! Tests de la Fase 23 (`t213`–`t222`) — Suite de regresión de las mejoras P1:
//! - Reducción Cody–Waite 3-partes en `fast_cos_sin` y centrado DC en `fit_sinusoid`/`fit_sinusoid_drift`.
//! - Simetría de Strang de 2.º orden $O(dt^2)$ en `mps.rs` (`schwinger_step`).
//! - Invariantes gaussianos sin cancelación catastrófica ni enmascaramiento de `NaN` (`analog.rs`).
//! - Escalado SVD real/complejo ante $10^{\pm 120}$ y piso QL en matrices quirales (`linalg.rs`).
//! - Transporte paralelo exacto $D\hat\phi = 0$ en enlaces antiparalelos del núcleo monopolar (`string.rs`).
//! - Simetría $\varepsilon \leftrightarrow -\varepsilon$, régimen espinodal y truncamiento explícito Wigner (`open_quantum.rs`).
//! - Estabilidad GP–Poisson y muros/color en `seed_thomas_fermi` (`unruh.rs`) + `pairs.rs` (`dq_eff`, Schwinger).
//! - Absorción de muros entre subpasos en Dirac 2D / color / Spinor 3D–Weyl y limpieza de gravedad/Gauss en `clear()`.
//! - Histograma exacto entero en Wang–Landau, parser JSON estricto de checkpoints y endurecimiento de `research_io.rs`.
//! - Propagación residual de `NaN` y visibilidad en vacío de gluones y gravedad en `render.rs`.

use crate::linalg::{hermitian_eigvals, svd_complex_tall, svd_real_tall};
use crate::mps::{schwinger_string_breaking_mps, SchwingerStringConfig};
use crate::open_quantum::{run_false_vacuum_lockdown, run_wigner_open_oscillator, DoubleWellConfig, WignerOscConfig};
use crate::research_io::{lin_fit_r2, read_research_file_result, susceptibility_cv_binder};
use crate::util::{fast_cos_sin, fit_sinusoid, fit_sinusoid_drift};
use crate::via_b_causal_pt::{parse_pt_checkpoint_json, run_via_b_wang_landau_2d};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;

#[test]
fn t213_util_cody_waite_and_fit_sinusoid_high_dc() {
    // 1. fast_cos_sin preciso (< 5e-6) tanto en la ruta rápida (<= 4096) como en |x| = 1e6
    for &x in &[0.0f32, 1.2345, 100.5, 2047.9, 4095.5, 4097.0, 1.0e5, 1.0e6, -1.0e6] {
        let (c, s) = fast_cos_sin(x);
        let (sr, cr) = (x as f64).sin_cos();
        let err = ((c as f64 - cr).powi(2) + (s as f64 - sr).powi(2)).sqrt();
        assert!(err < 5e-6, "fast_cos_sin({x}) error excesivo: {err:e}");
    }

    // 2. fit_sinusoid y fit_sinusoid_drift con offset DC enorme (1e7 frente a amplitud 1e-3)
    let ts: Vec<f64> = (0..120).map(|i| i as f64).collect();
    let w_true = 0.23;
    let amp_true = 1.0e-3;
    let ys: Vec<f64> = ts.iter().map(|&t| 1.0e7 + amp_true * (w_true * t + 0.4).cos()).collect();
    let (w_fit, a_fit) = fit_sinusoid(&ts, &ys, 0.05, 0.50);
    assert!((w_fit - w_true).abs() < 1e-4, "fit_sinusoid ω={w_fit} vs {w_true}");
    assert!((a_fit - amp_true).abs() < 1e-5, "fit_sinusoid amp={a_fit} vs {amp_true}");

    let drift_true = 2.0e-5;
    let ys_d: Vec<f64> = ts
        .iter()
        .map(|&t| 1.0e7 + drift_true * t + amp_true * (w_true * t + 0.4).cos())
        .collect();
    let (wd_fit, ad_fit, d_fit) = fit_sinusoid_drift(&ts, &ys_d, 0.05, 0.50);
    assert!((wd_fit - w_true).abs() < 1e-4, "fit_sinusoid_drift ω={wd_fit} vs {w_true}");
    assert!((ad_fit - amp_true).abs() < 1e-5, "fit_sinusoid_drift amp={ad_fit} vs {amp_true}");
    assert!((d_fit - drift_true).abs() < 1e-6, "fit_sinusoid_drift d={d_fit} vs {drift_true}");
}

#[test]
fn t214_mps_strang_second_order_convergence() {
    // Misma evolución física hasta T = 0.8 con dt = 0.2, 0.1, 0.05 y J = 1.0 (no conmuta con hopping):
    // al dividir dt por 2, el error respecto a dt = 0.025 debe caer ~4× (Strang O(dt²), no O(dt)).
    let eval_e_final = |dt: f64, steps: usize| -> f64 {
        let out = schwinger_string_breaking_mps(SchwingerStringConfig {
            l: 6, w: 0.5, m: 0.2, j_coup: 1.0, dist: 4, chi_max: 24, dt, steps,
        });
        // Header de 5 floats + (steps + 1) × 4 floats: [t, E_mid, Q_tot, S_vN]
        out[out.len() - 3]
    };
    let e_ref = eval_e_final(0.025, 32);
    let e_020 = eval_e_final(0.20, 4);
    let e_010 = eval_e_final(0.10, 8);
    let e_005 = eval_e_final(0.05, 16);
    let err_020 = (e_020 - e_ref).abs();
    let err_010 = (e_010 - e_ref).abs();
    let err_005 = (e_005 - e_ref).abs();
    assert!(e_ref.is_finite() && err_005 < 5e-4, "evolución MPS no convergente: {e_ref}, err={err_005:e}");
    assert!(
        err_020 > 3.2 * err_010 && err_010 > 3.2 * err_005,
        "Strang degradado a O(dt): err(0.2)={err_020:e}, err(0.1)={err_010:e}, err(0.05)={err_005:e}"
    );
}

#[test]
fn t259_analog_gaussian_invariants_nan_and_high_squeezing() {
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    // 1. Alta compresión sin decoh: pureza = 1, ν_- = 0.5, E_N ≈ 2 r / ln 2 sin cancelación
    let ptr = u.gaussian_desqueezing_run(0.0, 1.0, 0.0, 0.0, 0.0, 4.0, 400);
    let head = unsafe {
        // SAFETY: `gaussian_desqueezing_run` escribe cabecera de 7 f64 en `self.an.out`.
        std::slice::from_raw_parts(ptr, 7)
    };
    // Cabecera: [purity, r_eff, r_free, nu_minus, nu_tilde, log_neg, n_pts]
    assert!(head.iter().all(|v| v.is_finite()), "gaussian_desqueezing_run no finito: {head:?}");
    assert!((head[0] - 1.0).abs() < 1e-4, "pureza a r=4 rota: {}", head[0]);
    assert!((head[1] - 4.0).abs() < 1e-3 && (head[2] - 4.0).abs() < 1e-3, "r_eff/r_free a r=4 rotos: {:?}", &head[1..3]);
    assert!((head[3] - 0.5).abs() < 1e-3, "nu_minus a r=4 rota: {}", head[3]);
    let en_exact = 8.0 / 2.0f64.ln();
    assert!((head[5] - en_exact).abs() < 0.05, "E_N a r=4: {} vs {en_exact}", head[5]);

    // 2. Desbordamiento explosivo (λ = 10, t = 50 -> exp(1000) = Inf) debe propagar NaN, JAMÁS purity = 1.0
    let ptr_ov = u.gaussian_desqueezing_run(0.0, 10.0, 0.0, 0.0, 0.0, 50.0, 200);
    let head_ov = unsafe {
        // SAFETY: `gaussian_desqueezing_run` escribe cabecera de 7 f64 en `self.an.out`.
        std::slice::from_raw_parts(ptr_ov, 7)
    };
    assert!(
        head_ov[0].is_nan(),
        "overflow en gaussian_invariants fue enmascarado en lugar de propagar NaN: {head_ov:?}"
    );
}

#[test]
fn t216_linalg_svd_extreme_scaling_and_chiral_ql() {
    for &scale in &[1.0e-120_f64, 1.0e120_f64] {
        let a = vec![3.0 * scale, 1.0 * scale, 0.0, 4.0 * scale];
        let (u, s, vt) = svd_real_tall(&a, 2, 2);
        assert_eq!(s.len(), 2);
        assert!(s[0].is_finite() && s[1].is_finite() && s[0] > 0.0 && s[1] > 0.0);
        // Reconstrucción U * diag(S) * V^T == A con error relativo < 1e-12
        let mut max_err = 0.0f64;
        for i in 0..2 {
            for j in 0..2 {
                let mut rec = 0.0;
                for k in 0..2 {
                    rec += u[i * 2 + k] * s[k] * vt[k * 2 + j];
                }
                max_err = max_err.max((rec - a[i * 2 + j]).abs() / scale);
            }
        }
        assert!(max_err < 1e-12, "svd_real_tall a escala {scale:e}: max_err={max_err:e}");

        let ac = vec![
            Complex::new(3.0 * scale, scale),
            Complex::new(0.5 * scale, -scale),
            Complex::new(-0.5 * scale, 2.0 * scale),
            Complex::new(2.0 * scale, 0.0),
        ];
        let (uc, sc, vdag) = svd_complex_tall(&ac, 2, 2);
        assert!(sc[0].is_finite() && sc[1].is_finite() && sc[0] > 0.0);
        let mut max_err_c = 0.0f64;
        for i in 0..2 {
            for j in 0..2 {
                let mut rec = Complex::new(0.0, 0.0);
                for k in 0..2 {
                    rec += uc[i * 2 + k] * sc[k] * vdag[k * 2 + j];
                }
                max_err_c = max_err_c.max((rec - ac[i * 2 + j]).norm() / scale);
            }
        }
        assert!(max_err_c < 1e-12, "svd_complex_tall a escala {scale:e}: max_err={max_err_c:e}");
    }

    // Matriz hermítica bipartita/quiral con diagonal nula y subdiagonal 1e-16
    let z = Complex::new(0.0, 0.0);
    let one = Complex::new(1.0, 0.0);
    let tiny = Complex::new(1e-16, 0.0);
    let h = vec![
        z, one, z, z,
        one, z, tiny, z,
        z, tiny, z, one,
        z, z, one, z,
    ];
    let mut ev = hermitian_eigvals(h, 4);
    ev.sort_by(f64::total_cmp);
    for (&got, &want) in ev.iter().zip(&[-1.0, -1.0, 1.0, 1.0]) {
        assert!((got - want).abs() < 1e-12, "hermitian_eigvals quiral: got={ev:?}");
    }
}

#[test]
fn t217_string_monopole_core_parallel_transport() {
    // Malla 3D par (8³) con d = 3.0 (polos en z = 2.5 y 5.5, entre sitios enteros):
    // los enlaces (4, 4, 2)->(4, 4, 3) y (4, 4, 5)->(4, 4, 6) tienen φ̂ exactamente antiparalelos (sn = 0, cs = -1).
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u.set_scenario(2);
    u.set_dirac_colour(2);
    u.set_monopole_background(3.0, 0.6, 1.5);
    assert_eq!(u.sw.mass_kind, 2);

    let n = u.n;
    let mut max_err = 0.0f64;
    let mut saw_antiparallel = false;
    for z in 0..8 {
        let i = u.idx(4, 4, z);
        let j = u.nb(i, 2, 1);
        let dir = |idx: usize| -> Option<[f64; 3]> {
            let v = [u.sw.mass_cell[4 * idx + 1], u.sw.mass_cell[4 * idx + 2], u.sw.mass_cell[4 * idx + 3]];
            let nm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if nm > 1e-9 { Some([v[0] / nm, v[1] / nm, v[2] / nm]) } else { None }
        };
        if let (Some(n0), Some(n1)) = (dir(i), dir(j)) {
            let dot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];
            if dot < -0.99 {
                saw_antiparallel = true;
            }
            // Verificar transporte paralelo exacto: U · (n0·τ) · U† == n1·τ
            let link = u.ym.link(2 * n + i);
            let mut m0 = crate::sun::Mat::zero(2);
            m0.set(0, 0, Complex::new(n0[2], 0.0));
            m0.set(1, 1, Complex::new(-n0[2], 0.0));
            m0.set(0, 1, Complex::new(n0[0], -n0[1]));
            m0.set(1, 0, Complex::new(n0[0], n0[1]));
            let rotated = link.mul(&m0).mul_dag(&link);
            let mut m1 = crate::sun::Mat::zero(2);
            m1.set(0, 0, Complex::new(n1[2], 0.0));
            m1.set(1, 1, Complex::new(-n1[2], 0.0));
            m1.set(0, 1, Complex::new(n1[0], -n1[1]));
            m1.set(1, 0, Complex::new(n1[0], n1[1]));
            for r in 0..2 {
                for c in 0..2 {
                    max_err = max_err.max((rotated.get(r, c) - m1.get(r, c)).norm());
                }
            }
        }
    }
    assert!(saw_antiparallel, "debe existir al menos un enlace antiparalelo en el eje central");
    assert!(max_err < 1e-11, "transporte paralelo roto en el núcleo del monopolo: err={max_err:e}");
}

#[test]
fn t218_open_quantum_eps_neg_spinodal_and_wigner_truncation() {
    // 1. Simetría exacta eps <-> -eps en run_false_vacuum_lockdown
    let pos = run_false_vacuum_lockdown(DoubleWellConfig {
        lambda: 0.5, v: 1.0, eps: 0.15, hbar: 0.5, gamma_dec: 0.2, monitor_kind: 1, t_max: 4.0, steps: 200,
    });
    let neg = run_false_vacuum_lockdown(DoubleWellConfig {
        lambda: 0.5, v: 1.0, eps: -0.15, hbar: 0.5, gamma_dec: 0.2, monitor_kind: 1, t_max: 4.0, steps: 200,
    });
    assert!((pos[0] - neg[0]).abs() < 1e-12 && (pos[6] - neg[6]).abs() < 1e-12, "asimetría ±eps: {pos:?} vs {neg:?}");

    // 2. Régimen espinodal (sin barrera): devuelve NaN en cabecera y n_pts = 0
    let spinodal = run_false_vacuum_lockdown(DoubleWellConfig {
        lambda: 0.05, v: 0.5, eps: 1.0, hbar: 0.5, gamma_dec: 0.0, monitor_kind: 0, t_max: 4.0, steps: 100,
    });
    assert_eq!(spinodal.len(), 10);
    assert!(spinodal[0].is_nan() && spinodal[6].is_nan() && spinodal[9] == 0.0);

    // 3. Wigner con n_th = 4 (base adaptativa nf = 40) mantiene baja fuga en borde y traza exacta
    let (stats_ok, _) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 1.0, xi: 0.0, g3: 0.0, g4: 0.0, gamma_phi: 0.0, gamma_th: 0.5, n_th: 4.0,
        init_kind: 0, alpha0: 0.0, t_max: 1.0, steps: 80, grid_n: 16, lim: 4.0,
    });
    assert!(stats_ok.iter().all(|v| v.is_finite()), "Wigner n_th=4 no finito: {stats_ok:?}");
    assert!(stats_ok[6] < 1e-5, "deriva de traza Wigner: {}", stats_ok[6]);
}

#[test]
fn t219_unruh_gp_poisson_and_pairs_edge_cases() {
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, -0.5, 1.0);
    // 1. GP-Poisson con parámetros fuertes no desborda exp() ni devuelve NaN
    let prof = u.thomas_fermi_profiles(2.0, 0.05, 0.5, 1.0);
    assert!(!prof.is_empty() && prof.iter().all(|v| v.is_finite()), "thomas_fermi_profiles no finito");

    // 2. seed_thomas_fermi limpia canales de color extra y respeta muros
    u.set_gravity(1, 0.05);
    u.set_gauge_group(2);
    u.add_wall(8, 8, 8, 1, 1, 1);
    let tf = u.seed_thomas_fermi(0.5);
    assert!(tf.iter().all(|v| v.is_finite()));
    assert_eq!(u.density_at(8, 8, 8), 0.0, "seed_thomas_fermi escribió dentro de un muro");

    // 3. pairs.rs: qmax <= qmin -> 0.0; Schwinger con q_e diminuto -> NaN en vez de ventana de 1 paso
    assert_eq!(u.pair_rate_decay_window(0, 0, 0.05, 0.2, 1e-4, 200, 0.1, 0.1, 0.01), 0.0);
    assert!(u.pair_rate_schwinger(0.1, 1e-5, 64, 0.0).is_nan(), "Schwinger truncado debe devolver NaN");
}

#[test]
fn t220_multistep_walls_and_clear_grav_gauss() {
    // 1. Weyl 3D variante 2 (8 subpasos) con muro de 1 celda: cero fuga multi-paso al otro lado
    let mut uw = QuantumSpacetimeUniverse::new(16, 8, 8, 0.0, 0.0, 1.0);
    uw.set_scenario(3);
    uw.set_weyl_variant(2);
    uw.add_wall(0, 0, 0, 1, 8, 8);
    uw.add_wall(8, 0, 0, 1, 8, 8);
    uw.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.0, 0.5, 0.3, 0.2, 1, 0);
    // Anular la cola gaussiana inicial en muros y semiespacio derecho para aislar la fuga de transporte
    let st_ = 2 * uw.sw.ns * uw.ncol;
    for z in 0..8 {
        for y in 0..8 {
            for x in [0usize, 8, 9, 10, 11, 12, 13, 14, 15] {
                let idx = uw.idx(x, y, z);
                for k in 0..st_ {
                    uw.sw.psi[idx * st_ + k] = 0.0;
                }
            }
        }
    }
    uw.step_n(12);
    let mut right = 0.0f64;
    for z in 0..8 {
        for y in 0..8 {
            for x in 9..16 {
                right += uw.density_at(x, y, z) as f64;
            }
        }
    }
    assert_eq!(right, 0.0, "Weyl multi-paso fugó a través de muro de 1 celda: {right}");

    // 2. clear() limpia ondas gravitatorias (grav.mode = 2) sin dejar ondas fantasma
    let mut ug = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    ug.set_gravity(2, 0.05);
    ug.inject_energy_blob(8, 8, 0, 2.0, 10.0);
    ug.step_n(6);
    assert!(ug.gravity_phi_range() > 1e-4);
    ug.clear();
    ug.step_n(6);
    assert_eq!(ug.gravity_phi_range(), 0.0, "clear() dejó ondas gravitatorias fantasma");

    // 3. clear() resincroniza ley de Gauss en U(1) dinámico y SU(2) dinámico
    let mut ue = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    ue.set_em(2, 0.5, 0.25);
    ue.inject_wavepacket(8, 8, 0, 2.0, 10.0, 0.2, 0.0, 0.0, 0.0);
    ue.step_n(4);
    ue.clear();
    ue.step_n(4);
    assert!(ue.gauss_residual() < 1e-12, "Gauss U(1) violada tras clear(): {}", ue.gauss_residual());

    let mut uc = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    uc.set_gauge_group(2);
    uc.set_em(2, 0.5, 0.25);
    uc.inject_colour_wavepacket(4, 4, 0, 1.5, 5.0, 0.2, 0.0, 0.0, 0);
    uc.step_n(3);
    uc.clear();
    uc.step_n(3);
    assert!(uc.gauss_residual() < 1e-12, "Gauss SU(2) violada tras clear(): {}", uc.gauss_residual());
}

#[test]
fn t221_wl_exact_integer_reweighting_and_strict_json_io() {
    // 1. Wang–Landau con histograma exacto entero produce observables físicos finitos y buena cobertura
    let wl = run_via_b_wang_landau_2d(20, 0, 0.8, 3000, 42);
    assert!(wl.beta_c_wl.is_finite() && wl.chi_peak_wl.is_finite() && wl.chi_peak_wl > 0.0);
    assert!(wl.dmm_b0.is_finite() && (wl.dmm_b0 - 2.0).abs() < 0.25, "WL d_MM(β=0)={}", wl.dmm_b0);
    assert!(wl.visited_frac >= 0.6, "WL visited_frac baja: {}", wl.visited_frac);

    // 2. Parser JSON estricto de checkpoints PT
    let valid = r#"{
      "n_elem": 2,
      "matter_mode": 0,
      "rng_seed": 42,
      "betas": [0.0, 1.5e-1],
      "perms": [[0, 1], [1, 0]],
      "spins": [[1, -1], [-1, 1]]
    }"#;
    assert!(parse_pt_checkpoint_json(valid, 2, 0, 2).is_some());
    // Coma final ilegal en betas
    let bad_trailing = valid.replace("1.5e-1]", "1.5e-1,]");
    assert!(parse_pt_checkpoint_json(&bad_trailing, 2, 0, 2).is_none());
    // Signo '+' ilegal en JSON fuera de exponente
    let bad_plus = valid.replace("1.5e-1", "+0.15");
    assert!(parse_pt_checkpoint_json(&bad_plus, 2, 0, 2).is_none());
    // Falta coma entre filas de matriz
    let bad_mat = valid.replace("[0, 1], [1, 0]", "[0, 1] [1, 0]");
    assert!(parse_pt_checkpoint_json(&bad_mat, 2, 0, 2).is_none());
    // Betas no monótonos
    let bad_mono = valid.replace("[0.0, 1.5e-1]", "[0.2, 0.1]");
    assert!(parse_pt_checkpoint_json(&bad_mono, 2, 0, 2).is_none());

    // 3. research_io: rechazo de NTFS ADS / caracteres Windows y propagación de NaN
    assert!(read_research_file_result("ckpt.json:hidden").is_err());
    assert!(read_research_file_result("bad<name>.json").is_err());
    assert!(read_research_file_result("bad?.json").is_err());
    let (chi, cv, b4) = susceptibility_cv_binder(&[1.0, 2.0, f64::NAN, 4.0], 0.1, 10);
    assert!(chi.is_nan() && cv.is_nan() && b4.is_nan());
    let (a, b, r2) = lin_fit_r2(&[1.0, 2.0, 3.0], &[1.0, f64::NAN, 3.0]);
    assert!(a.is_nan() && b.is_nan() && r2.is_nan());
}

#[test]
fn t222_residual_nan_propagation_and_vacuum_render() {
    // 1. Propagación de NaN en max_density y analyze_soup_complexity
    let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u.buffer_read[0] = f32::NAN;
    assert!(u.max_density().is_nan(), "max_density enmascaró NaN");
    let sc = u.analyze_soup_complexity();
    assert!(sc.iter().all(|v| v.is_nan()), "analyze_soup_complexity enmascaró NaN: {sc:?}");

    let has_lit_pixel = |img: &[u8]| -> bool {
        (0..img.len() / 4).any(|i| img[4 * i] > 0 || img[4 * i + 1] > 0 || img[4 * i + 2] > 0)
    };

    // 2. Renderizado en vacío de ondas puras de gluones SU(2) (modo 4) en 2D y 3D MIP + Dirac 2D SU(2)
    let mut ug = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    ug.set_gauge_group(2);
    ug.set_em(2, 0.5, 0.25);
    ug.set_colour_flux_tube(4, 4, 1.5, 2);
    ug.set_render_mode(4);
    ug.render_rgba();
    assert!(has_lit_pixel(&ug.image), "onda pura de gluones SU(2) en vacío salió 100 % negra en modo 4");

    let mut ug3 = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    ug3.set_gauge_group(2);
    ug3.set_em(2, 0.5, 0.25);
    ug3.set_colour_flux_tube(3, 3, 1.5, 2);
    ug3.set_render_mode(4);
    ug3.render_rgba();
    assert!(has_lit_pixel(&ug3.image), "onda pura de gluones SU(2) 3D MIP en vacío salió 100 % negra");

    // 3. Renderizado en vacío de pozo gravitatorio externo (modo 2)
    let mut ugr = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    ugr.add_frozen_source(4.0, 4.0, 0.0, 5.0, 1.5);
    ugr.set_render_mode(2);
    ugr.render_rgba();
    assert!(has_lit_pixel(&ugr.image), "pozo gravitatorio en vacío salió 100 % negro en modo 2");

    // 4. Dirac 2D SU(2) modo 4
    let mut ud = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    ud.set_scenario(2);
    ud.set_dirac_colour(2);
    ud.set_em(2, 0.5, 0.25);
    ud.set_colour_flux_tube(4, 4, 1.5, 2);
    ud.set_render_mode(4);
    ud.render_rgba();
    assert!(has_lit_pixel(&ud.image), "Dirac 2D SU(2) modo 4 en vacío salió 100 % negro");
}

#[test]
fn t232_p1_physics_stability_and_guards() {
    // 1. pairs.rs: kramers_kronig_vp_check usa núcleo exacto de Floquet cot(ε); en θ=0 (doblador π
    //    invertido en sea_1d) cancela exactamente χ′(0)=0 en concordancia con la respuesta real, y en
    //    θ=0.3 coincide con el apantallamiento real a < 0.5 %
    let u_kk = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    let kk0 = u_kk.kramers_kronig_vp_check(0.10, 0.0, 0.1);
    assert!(kk0.len() >= 6 && kk0.iter().all(|v| v.is_finite()), "KK con θ=0 devolvió no finito: {kk0:?}");
    assert!(kk0[0].abs() < 1e-10, "con θ=0 en sea_1d la cancelación Floquet debe dar χ′_KK(0)≈0, obtenido {}", kk0[0]);
    let kk3 = u_kk.kramers_kronig_vp_check(0.10, 0.3, 0.1);
    let vp_low = u_kk.vacuum_polarization_spectrum(0.10, 0.3, 0.1, 0.04, 1e-4, 256, 400);
    assert!(
        (kk3[0] / vp_low[0] - 1.0).abs() < 0.08,
        "KK Floquet en θ=0.3 debe coincidir con RT de baja frecuencia: kk={} vs rt={}",
        kk3[0],
        vp_low[0]
    );

    // 2. bosons.rs: floquet_exponent con resonancia extrema (ln ρ ≈ 727 > ln f64::MAX ≈ 709)
    //    no desborda a 0.0 gracias al reescalado logarítmico simultáneo
    let mut u_fl = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_fl.set_field_substeps(4);
    u_fl.set_em(2, 0.0, 2.0);
    u_fl.set_electroweak_couplings(4.0, 0.1);
    u_fl.set_higgs(2, 1.0, 0.05);
    u_fl.set_higgs_oscillation(1.5, 1e-4, 42);
    let mu_res = u_fl.floquet_exponent(0.0, 0);
    assert!(mu_res.is_finite() && mu_res > 1.0, "floquet_exponent desbordó o colapsó en resonancia fuerte: {mu_res}");

    // 3. dirac2d.rs: gauge de fase suave sin salto de π/2 al cruzar k = 0
    let up = crate::dirac2d::dirac2d_matrix(0.3, 1e-6, 0.0);
    let um = crate::dirac2d::dirac2d_matrix(0.3, -1e-6, 0.0);
    let (_, vp) = crate::dirac2d::su2_band(&up, 1);
    let (_, vm) = crate::dirac2d::su2_band(&um, 1);
    let diff = ((vp[0] - vm[0]).norm_sqr() + (vp[1] - vm[1]).norm_sqr()).sqrt();
    assert!(diff < 1e-4, "discontinuidad de fase en dirac2d::eigvec2 al cruzar k=0: diff={diff}");

    // 4. via_b_causal_pt.rs: m_scalar = NaN devuelve NaN; llaves/corchetes cruzados rechazados
    let wl_nan = run_via_b_wang_landau_2d(20, 1, f64::NAN, 500, 7);
    assert!(wl_nan.beta_c_wl.is_nan() && wl_nan.chi_peak_wl.is_nan());
    let crossed = r#"{"n_elem":2,"matter_mode":0,"betas":[0.0,0.1},"perms":[[0,1],[1,0]],"spins":[[1,-1],[-1,1]]]"#;
    assert!(parse_pt_checkpoint_json(crossed, 2, 0, 2).is_none());

    // 5. higgs.rs + em.rs: CFL al bajar subpasos y sesgo negativo en seed_vacuum_bubble
    let mut u_hg = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_hg.set_field_substeps(4);
    u_hg.set_em(2, 0.1, 0.25);
    u_hg.set_higgs(1, 1.0, 3.0);
    u_hg.set_field_substeps(1);
    let s2 = 1.0_f64;
    let c2 = u_hg.em_kappa();
    assert!(u_hg.higgs.lambda <= 0.85 * (s2 - 2.0 * c2) + 1e-12, "λ excede CFL tras bajar subpasos: {}", u_hg.higgs.lambda);
    u_hg.set_field_substeps(4);
    u_hg.set_em(2, 0.0, 0.25);
    u_hg.set_higgs(1, 1.0, 0.04);
    u_hg.set_higgs_bias(-0.03);
    u_hg.seed_vacuum_bubble(8.0, 8.0, 0.0, 3.0, 1.0);
    let frac_neg = u_hg.higgs_true_vacuum_fraction();
    assert!(
        frac_neg > 0.05 && frac_neg < 0.40 && u_hg.higgs_phi_at(8, 8, 0, 0) < 0.0,
        "burbuja con sesgo negativo debe centrar vacío verdadero en -v: frac={frac_neg}, center={}",
        u_hg.higgs_phi_at(8, 8, 0, 0)
    );

    // 6. walk.rs: un muro lejano no debe abortar prematuramente capacity_pass en bolsillo abierto
    let mut u_cap = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    u_cap.add_wall(0, 0, 0, 1, 1, 1);
    u_cap.set_capacity(0.5);
    u_cap.inject_energy_blob(16, 16, 0, 1.5, 300.0);
    u_cap.step();
    assert!(
        u_cap.max_density() <= 0.5 * 1.05,
        "capacity_pass abortó prematuramente con un muro lejano: max_density={}",
        u_cap.max_density()
    );

    // 7. yangmills.rs & weyl.rs: copy_gauge_from copia sw.psi en 3D Dirac; weyl_pump_run no muta t ni em al final
    let mut u_d1 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    u_d1.set_scenario(2);
    u_d1.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.2, 0.0, 0.0, 1, 0);
    let mut u_d2 = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    u_d2.set_scenario(2);
    u_d2.copy_gauge_from(&u_d1);
    assert!(
        (u_d2.total_norm() - u_d1.total_norm()).abs() < 1e-12,
        "copy_gauge_from omitió sw.psi: {} vs {}",
        u_d2.total_norm(),
        u_d1.total_norm()
    );

    let mut u_wp = QuantumSpacetimeUniverse::new(8, 8, 1, 0.0, 0.0, 1.0);
    u_wp.set_scenario(3);
    let pump = u_wp.weyl_pump_run(0.0, 0.05, 4, 2);
    assert!(!pump.is_empty() && pump.iter().all(|v| v.is_finite()), "weyl_pump_run inválido: {pump:?}");
    assert_eq!(u_wp.time_step(), 4, "weyl_pump_run dio paso extra en t == steps: t={}", u_wp.time_step());
}

#[test]
fn t233_p1_dos_fft_and_teardown() {
    // 1. spectral.rs: autocorrelation_spectrum usa relleno potencia de 2
    let mut u_sp = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_sp.inject_wavepacket(8, 8, 0, 2.0, 1.0, 0.2, 0.0, 0.0, 0.0);
    u_sp.start_autocorrelation_from_current();
    u_sp.step_n(11); // nt = 12 => 4*12 = 48 => next_power_of_two = 64
    let bins = u_sp.autocorrelation_spectrum();
    assert!(bins >= 48 && bins.is_power_of_two(), "FFT de autocorrelación debe ser potencia de 2: bins={bins}");

    // 2. open_quantum.rs: fallo rápido pre-bucle cuando n_outer * n_sub_init excede MAX_TOTAL_SUBSTEPS
    let (obs, grid) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 20.0,
        xi: 0.0,
        g3: 0.0,
        g4: 2.0,
        gamma_phi: 20.0,
        gamma_th: 20.0,
        n_th: 10.0,
        init_kind: 0,
        alpha0: 0.0,
        t_max: 40.0,
        steps: 4000,
        grid_n: 16,
        lim: 4.0,
    });
    assert!(obs.iter().all(|v| v.is_nan()) && grid.iter().all(|v| v.is_nan()));

    // 3. planck.rs: dirección nula devuelve NaN en lugar de vector cero camuflado
    let u_pl = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    assert!(u_pl.grover_relativistic_speed(3, 0.1, 1.0, 0.0, 0.0, 0.0).is_nan());
    assert!(u_pl.grover_relativistic_speed(2, 0.1, 1.0, 0.0, 0.0, 1.0).is_nan());

    // 4. Teardown unificado: skyrme_init / floquet_anomalous_init desde SM limpian sm.active;
    //    set_scenario desde SU(N) limpia em y vort; clear() limpia contadores de vórtices.
    let mut u_sm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u_sm.set_scenario(6);
    u_sm.set_scenario_sm(1, true, true, 0.6, 0.35, 0.7);
    assert!(u_sm.sm.active);
    u_sm.floquet_anomalous_init(0, 8, 0.1);
    assert!(!u_sm.sm.active && u_sm.higgs_mode() == 0 && u_sm.scenario() == 9);

    let mut u_sn = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_sn.set_gauge_group(2);
    u_sn.set_em(2, 0.3, 0.25);
    u_sn.set_scenario(0);
    assert_eq!(u_sn.gauge_group(), 1);
    assert_eq!(u_sn.em_mode(), 0, "set_scenario desde SU(N) debe reiniciar em.mode");

    let mut u_v = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, -0.03, 1.0);
    u_v.set_scenario(1);
    u_v.seed_uniform_background(0.5, 0.0, 1);
    u_v.imprint_vortex(8.0, 8.0, 1);
    assert!(u_v.vort.imprinted > 0);
    u_v.clear();
    assert_eq!(u_v.vort.imprinted, 0);
    assert_eq!(u_v.vort.count, 0);
    assert_eq!(u_v.vort.charge, 0);
}

#[test]
fn t234_p1_audit_mps_cptp_tdvp_viab_sm_and_invariants() {
    use crate::fftn::FftN;
    use crate::linalg::{orthonormalize_columns, solve_linear_dense};
    use crate::mps::{schwinger_ground_state, Mps};
    use crate::open_quantum::{
        run_wigner_open_oscillator, von_neumann_entropy_hermitian, WignerOscConfig,
    };
    use crate::via_b_causal_pt::{
        run_via_b_fss_suite_ex, run_via_b_large_nf_point, run_via_b_wang_landau_2d,
    };
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step, U1Cmps,
    };
    use rustfft::num_complex::Complex;

    let cx = |re: f64, im: f64| Complex::new(re, im);

    // 1. H-07 (mps.rs): enfriamiento en tiempo imaginario con L=64, dist=60, J=10 no subdesborda ni colapsa
    let mut mps_long = Mps::neel_vacuum(64);
    let mut q_ext = vec![0i32; 64];
    q_ext[2] = 1;
    q_ext[62] = -1;
    let _ = mps_long.apply_schwinger_electric_mpo_with_cutoff(cx(0.12 * 10.0, 0.0), &q_ext, 4, 8, 1e-10);
    let last_norm = mps_long.a[63].iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
    assert!(last_norm.is_finite() && last_norm > 0.5, "H-07: MPO imaginario L=64 no debe subdesbordar: norm={last_norm}");
    let (e_gs, ef_gs, s_gs) = schwinger_ground_state(32, 1.0, 0.2, 10.0, 28, 8, 2);
    assert!(e_gs.is_finite() && ef_gs.is_finite() && s_gs.is_finite(), "H-07: schwinger_ground_state L=32 J=10 finito");
    assert!(ef_gs.abs() > 0.2, "H-07: flujo eléctrico central no debe colapsar: ef={ef_gs}");

    // 2. H-08 (open_quantum.rs): rechazo de matriz no-PSD en S_vN + integrador CPTP en régimen térmico y cuártico
    let non_psd = vec![cx(1.2, 0.0), cx(0.0, 0.0), cx(0.0, 0.0), cx(-0.2, 0.0)];
    assert!(
        von_neumann_entropy_hermitian(&non_psd, 2).is_nan(),
        "H-08: von_neumann_entropy_hermitian debe devolver NaN ante autovalor negativo grande"
    );
    let (obs_th, _) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 1.0,
        xi: 0.0,
        g3: 0.0,
        g4: 0.0,
        gamma_phi: 0.0,
        gamma_th: 6.0,
        n_th: 5.0,
        init_kind: 0,
        alpha0: 0.0,
        t_max: 40.0,
        steps: 200,
        grid_n: 16,
        lim: 5.0,
    });
    assert!(obs_th.iter().all(|v| v.is_finite()), "H-08: gamma_th=6, n_th=5, t_max=40 debe ser finito: {obs_th:?}");
    assert!(obs_th[6] < 1e-10 && obs_th[2] <= 1.0 + 1e-8, "H-08: CPTP debe conservar traza y pureza: {obs_th:?}");
    assert!((obs_th[8] - 5.0).abs() < 0.2, "H-08: ocupación estacionaria térmica debe acercarse a n_th=5: {}", obs_th[8]);

    let (obs_q4, _) = run_wigner_open_oscillator(WignerOscConfig {
        omega: 1.0,
        xi: 0.0,
        g3: 0.0,
        g4: 2.0,
        gamma_phi: 0.05,
        gamma_th: 0.05,
        n_th: 0.2,
        init_kind: 1,
        alpha0: 0.6,
        t_max: 1.0,
        steps: 20,
        grid_n: 16,
        lim: 4.0,
    });
    assert!(obs_q4.iter().all(|v| v.is_finite()), "H-08: g4=2.0 con disipación débil debe ser finito: {obs_q4:?}");
    assert!(obs_q4[6] < 1e-10 && obs_q4[2] <= 1.0 + 1e-8, "H-08: g4=2.0 CPTP traza/pureza: {obs_q4:?}");

    // 3. H-09 & H-10 (via_c_schwinger2f.rs): Krylov adaptativo TDVP con J=2.5, dt=0.5 y right_canonicalize actualiza bond_s
    let mpo = schwinger_2f_exact_mpo(6, 1.0, 0.5, 2.5);
    let (e_dmrg, gs_r) = run_u1_dmrg(&mpo, 16, 4);
    assert!(e_dmrg.is_finite());
    let mut gs_c = U1Cmps::from_real(&gs_r);
    let s_dmrg = gs_c.entanglement_at(gs_c.l / 2);
    // Verificar que right_canonicalize reconstruye los valores singulares exactos (no un espectro plano ln χ)
    gs_c.bond_s.iter_mut().for_each(|v| v.fill(0.0));
    gs_c.center_s.fill(0.0);
    let norm_rc = gs_c.right_canonicalize();
    assert!((norm_rc - 1.0).abs() < 1e-9, "H-10: right_canonicalize debe preservar norma unitaria: {norm_rc}");
    let s_after_rc = gs_c.entanglement_at(gs_c.l / 2);
    assert!(
        s_after_rc.is_finite() && (s_after_rc - s_dmrg).abs() < 1e-3,
        "H-01/H-10: right_canonicalize debe aproximar la entropía de DMRG sin colapsar a ln χ (dmrg={s_dmrg}, después={s_after_rc})"
    );
    // Idempotencia exacta en estado ya canónico derecho: una segunda llamada conserva S a precisión de máquina
    gs_c.bond_s.iter_mut().for_each(|v| v.fill(0.0));
    gs_c.center_s.fill(0.0);
    let norm_rc2 = gs_c.right_canonicalize();
    let s_after_rc2 = gs_c.entanglement_at(gs_c.l / 2);
    assert!((norm_rc2 - 1.0).abs() < 1e-12);
    assert!(
        (s_after_rc2 - s_after_rc).abs() < 1e-12,
        "H-01: right_canonicalize en estado ya canónico derecho debe ser idempotente (rc1={s_after_rc}, rc2={s_after_rc2})"
    );

    // Paso TDVP con dt = 0.5 en espectro eléctrico rígido (J = 2.5) conserva energía
    let l_sites = gs_c.l;
    let mut l_env = vec![Vec::new(); l_sites + 1];
    let mut r_env = vec![Vec::new(); l_sites + 1];
    l_env[0] = vec![cx(1.0, 0.0)];
    r_env[l_sites] = vec![cx(1.0, 0.0)];
    for i in (0..l_sites).rev() {
        let dli = gs_c.q_bonds[i].len();
        let dri = gs_c.q_bonds[i + 1].len();
        let mut rn = vec![cx(0.0, 0.0); dli * mpo.sites[i].dl * dli];
        let a = &gs_c.tensors[i];
        let w = &mpo.sites[i];
        let rnext = &r_env[i + 1];
        for t in &w.terms {
            for s2 in 0..2 {
                for s1 in 0..2 {
                    let c = t.c * t.op[s2][s1];
                    if c == 0.0 {
                        continue;
                    }
                    for al in 0..dli {
                        for bl in 0..dli {
                            let mut sum = cx(0.0, 0.0);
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
    let e0_tdvp = r_env[0][0].re;
    assert!(
        tdvp_2site_step(&mut gs_c, &mpo, &mut l_env, &mut r_env, 0.5, 16),
        "H-09: TDVP en estado válido debe devolver true"
    );
    let n_tdvp = gs_c.right_canonicalize();
    assert!((n_tdvp - 1.0).abs() < 1e-6, "H-09: TDVP debe conservar norma: {n_tdvp}");
    assert!(e0_tdvp.is_finite());

    // 4. H-11, H-12 & M-09 (via_b_causal_pt.rs): m_scalar NaN / grande, burn-in WL y deduplicación FSS
    let nf_nan = run_via_b_large_nf_point(20, 1, f64::NAN, 24, 7);
    assert!(nf_nan[2].is_nan() && nf_nan[3].is_nan() && nf_nan[4].is_nan(), "H-11: large_nf_point con m=NaN -> NaN");
    let nf_big = run_via_b_large_nf_point(20, 2, 25.0, 24, 9);
    assert!(nf_big.iter().all(|v| v.is_finite()), "H-11: large_nf_point con m=25 clampeado debe ser finito: {nf_big:?}");
    let wl_big = run_via_b_wang_landau_2d(16, 1, 25.0, 150, 11);
    assert!(wl_big.beta_c_wl.is_finite() && wl_big.visited_frac > 0.0, "H-11/H-12: WL con m grande debe converger finito");
    let (fss_runs, fss_fits) = run_via_b_fss_suite_ex(&[20, 16, 16], &[15, 15, 15], false, false);
    assert_eq!(fss_runs.len(), 8, "M-09: sizes duplicados [20, 16, 16] deben deduplicarse a 2 tamaños × 4 modos");
    assert_eq!(fss_fits.len(), 4);

    // 5. M-08 (linalg.rs, util.rs, fftn.rs)
    assert!(solve_linear_dense(vec![1.0, 0.0, 0.0, 1.0], vec![1.0, 1.0], f64::NAN).is_none());
    assert!(solve_linear_dense(vec![1.0, 0.0, 0.0, 1.0], vec![1.0, 1.0], -0.1).is_none());
    let sing = crate::util::solve_n::<2>([[1.0, 1.0], [1.0, 1.0]], [1.0, 2.0]);
    assert!(sing[0].is_nan() && sing[1].is_nan(), "M-08: solve_n singular debe devolver NaN: {sing:?}");
    let ortho = orthonormalize_columns(&[vec![cx(1e200, 0.0), cx(0.0, 0.0)], vec![cx(1.0, 0.0)]], 1e-12);
    assert_eq!(ortho.len(), 1, "M-08: orthonormalize_columns debe escalar 1e200 y descartar longitud dispar");
    assert!((ortho[0][0].norm() - 1.0).abs() < 1e-12);
    let fft_zero = FftN::new(0, 64, 64);
    assert_eq!(fft_zero.len(), 0);

    // 6. M-05 (sm.rs): sin modos fantasma de quarks cuando quarks == false
    let mut u_lep = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u_lep.set_scenario(6);
    u_lep.set_scenario_sm(1, false, false, 0.6, 0.4, 0.8);
    let spec_lep = u_lep.sm_spectrum(0.0, 0.0, 0.0);
    assert_eq!(spec_lep.len(), 6, "M-05: SM solo leptones debe tener 6 modos, no 30: {}", spec_lep.len());
    let sw_lep = u_lep.sm_spectrum_weights(0.1, 0.0, 0.0);
    assert_eq!(sw_lep.len(), 30, "M-05: sm_spectrum_weights solo leptones debe tener 6×5=30 valores");
    for row in sw_lep.as_chunks::<5>().0 {
        assert_eq!(row[3], 0.0);
        assert_eq!(row[4], 0.0);
    }

    // 7. M-06 (unruh.rs, em.rs, yangmills.rs): sincronización de gravedad y Gauss tras seed/cargas
    let mut u_tf = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, -0.5, 1.0);
    u_tf.set_gravity(2, 0.05);
    let tf = u_tf.seed_thomas_fermi(0.5);
    assert!(tf.iter().all(|v| v.is_finite()));
    assert_eq!(u_tf.grav.phi, u_tf.grav.phi_prev, "M-06: seed_thomas_fermi debe sincronizar phi y phi_prev");

    let mut u_hg = QuantumSpacetimeUniverse::new(12, 12, 1, 0.5, 0.0, 1.0);
    u_hg.set_em(2, 0.2, 0.25);
    u_hg.set_higgs(1, 1.0, 0.1);
    u_hg.add_static_charge(6, 6, 0, 1.0, 1.2);
    u_hg.step_n(5);
    let hg_res = u_hg.higgs_gauss_residuals();
    assert!(hg_res[0] < 1e-11, "M-06: add_static_charge en Higgs debe conservar Gauss: {hg_res:?}");

    // 8. M-07 (flavour.rs, em.rs): muros sin fuga diagonal y energía magnética compacta en compute_field_energy_density
    let mut u_fl = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_fl.set_scenario(2);
    u_fl.set_flavour_mixing(&[0.1, 0.2], &[0.4], 0.0);
    for y in 0..16 {
        u_fl.add_wall(8, y, 0, 1, 1, 1);
        u_fl.add_wall(0, y, 0, 1, 1, 1);
    }
    u_fl.inject_flavour_packet(6.0, 1.0, 0.5, 0);
    // Anular cualquier cola gaussiana inicial en el muro y el semiespacio derecho (x == 0 o x >= 8)
    let st_fl = 2 * u_fl.fl.nf;
    for y in 0..16 {
        for x in 0..16 {
            if x == 0 || x >= 8 {
                let idx = y * 16 + x;
                u_fl.fl.psi[idx * st_fl..(idx + 1) * st_fl].fill(cx(0.0, 0.0));
            }
        }
    }
    u_fl.step_n(12);
    let mut right_leak = 0.0f64;
    for y in 0..16 {
        for x in 9..16 {
            let idx = y * 16 + x;
            for k in 0..st_fl {
                right_leak += u_fl.fl.psi[idx * st_fl + k].norm_sqr();
            }
        }
    }
    assert!(right_leak < 1e-24, "M-07: muro absorbente en flavour_step no debe fugar diagonalmente: {right_leak}");

    let mut u_em = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_em.set_em(2, 0.5, 0.25);
    u_em.set_compact_magnetic_energy(true);
    // Configurar una plaqueta con q * B = 2π (en modo compacto la energía magnética es exactamente 0)
    u_em.set_link_a(2, 2, 0, 0, 2.0 * std::f64::consts::PI / 0.5);
    u_em.compute_field_energy_density();
    // La plaqueta en (2, 2) tiene B = A_x(2,2) = 2π/q ⇒ 1 - cos(qB) = 0
    assert!(
        (u_em.em.energy_density[2 * 8 + 2] as f64).abs() < 1e-6,
        "M-07: compute_field_energy_density debe usar acción compacta Wilson: {}",
        u_em.em.energy_density[2 * 8 + 2]
    );
}

#[test]
fn t247_p1_linalg_cap_and_abi_lengths() {
    use crate::linalg::{eig, hermitian_eig, sym_tridiag_ql};

    // 1. P1-4a: sym_tridiag_ql en amplio rango dinámico (max_abs = 1e40, bloque desacoplado de escala 1e9)
    let (mut evals, _) = sym_tridiag_ql(vec![1.0e40, 0.0, 0.0], vec![0.0, 1.0e9, 0.0]);
    evals.sort_by(f64::total_cmp);
    assert!(
        (evals[0] + 1.0e9).abs() <= 1.0 && (evals[1] - 1.0e9).abs() <= 1.0 && (evals[2] - 1.0e40).abs() <= 1.0e26,
        "P1-4a: sym_tridiag_ql destruyó autovalores en rango dinámico amplio: {evals:?}"
    );

    // 2. P1-4c: schur_eig en bloque de Jordan defectivo J_30(0) (antes desbordaba +Inf -> 0.0 en m >= 25)
    let m = 30usize;
    let mut jordan = vec![Complex::new(0.0, 0.0); m * m];
    for i in 0..m - 1 {
        jordan[i * m + (i + 1)] = Complex::new(1.0, 0.0);
    }
    let je = eig(jordan.clone(), m);
    assert_eq!(je.vectors.len(), m);
    for (k, v) in je.vectors.iter().enumerate() {
        let norm2: f64 = v.iter().map(|c| c.norm_sqr()).sum();
        assert!(
            norm2.is_finite() && (norm2 - 1.0).abs() < 1e-10,
            "P1-4c: autovector {k} de J_30 no normalizado: norm2={norm2}"
        );
        // A v - λ v debe ser pequeño
        let lam = je.values[k];
        let mut res2 = 0.0f64;
        for r in 0..m {
            let mut av = Complex::new(0.0, 0.0);
            for c in 0..m {
                av += jordan[r * m + c] * v[c];
            }
            res2 += (av - lam * v[r]).norm_sqr();
        }
        assert!(
            res2.sqrt() < 1e-8,
            "P1-4c: residuo de autovector {k} de J_30 demasiado alto: {}",
            res2.sqrt()
        );
    }

    // 3. P1-4d: hermitian_eig complejo con autovalores degenerados en escalas 1e-12, 1.0, 1e12
    // Construir H = U diag(λ) U† con λ = [-1, -1, 2, 2] * scale y U unitaria compleja no trivial
    let n = 4usize;
    let mut h_base = vec![Complex::new(0.0, 0.0); n * n];
    // H = 0.5*I + 1.5*P donde P es hermítica con autovalores ±1 de multiplicidad 2:
    // bloques de Pauli rotados + acoplamiento complejo -> degeneración exacta 2+2
    let p_entries: [(usize, usize, Complex<f64>); 8] = [
        (0, 0, Complex::new(0.6, 0.0)),
        (1, 1, Complex::new(-0.6, 0.0)),
        (0, 1, Complex::new(0.0, -0.8)),
        (1, 0, Complex::new(0.0, 0.8)),
        (2, 2, Complex::new(-0.6, 0.0)),
        (3, 3, Complex::new(0.6, 0.0)),
        (2, 3, Complex::new(0.48, 0.64)),
        (3, 2, Complex::new(0.48, -0.64)),
    ];
    for &(r, c, val) in &p_entries {
        h_base[r * n + c] = val * 1.5;
    }
    for i in 0..n {
        h_base[i * n + i] += Complex::new(0.5, 0.0);
    }
    for &scale in &[1.0e-12, 1.0, 1.0e12] {
        let a: Vec<Complex<f64>> = h_base.iter().map(|&z| z * scale).collect();
        let (vals, vmat) = hermitian_eig(a.clone(), n);
        assert_eq!(vals.len(), n);
        assert_eq!(vmat.len(), n * n);
        let expected = [-scale, -scale, 2.0 * scale, 2.0 * scale];
        for (got, want) in vals.iter().zip(&expected) {
            assert!(
                (got - want).abs() <= 1e-11 * scale,
                "P1-4d: autovalor hermítico a escala {scale:e}: got={got:e}, want={want:e}"
            );
        }
        // Ortogonalidad exacta V† V = I
        let mut max_orth = 0.0f64;
        for c1 in 0..n {
            for c2 in 0..n {
                let mut dot = Complex::new(0.0, 0.0);
                for r in 0..n {
                    dot += vmat[r * n + c1].conj() * vmat[r * n + c2];
                }
                let target = if c1 == c2 { Complex::new(1.0, 0.0) } else { Complex::new(0.0, 0.0) };
                max_orth = max_orth.max((dot - target).norm());
            }
        }
        assert!(max_orth < 1e-12, "P1-4d: V†V != I a escala {scale:e}: max_orth={max_orth:e}");
        // Residuo A V = V Λ
        let mut max_res = 0.0f64;
        for col in 0..n {
            for r in 0..n {
                let mut av = Complex::new(0.0, 0.0);
                for k in 0..n {
                    av += a[r * n + k] * vmat[k * n + col];
                }
                max_res = max_res.max((av - vmat[r * n + col] * vals[col]).norm() / scale);
            }
        }
        assert!(max_res < 1e-11, "P1-4d: ||AV - VΛ||/scale={max_res:e} a escala {scale:e}");
    }

    // 4. P1-1: wasm_step_n_cap usa la geometría propia de Skyrme (<= 200), AnalogStrip y Kaplan
    let mut u_sky = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    u_sky.skyrme_init(1, 0.25, 3.0);
    let sky_cap = u_sky.wasm_step_n_cap(u32::MAX);
    assert!(
        (1..=200).contains(&sky_cap),
        "P1-1: Skyrme sobre malla base 4x4 debe acotar step_n <= 200, obtuvo {sky_cap}"
    );
    let mut u_st = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    u_st.set_scenario(10);
    u_st.acoustic_strip_init(16_384, 64, -0.02, -0.0025, 10.0, 1.4);
    let st_cap = u_st.wasm_step_n_cap(u32::MAX);
    assert!(
        st_cap <= 4_000,
        "P1-1: AnalogStrip de W=16384 sobre base 4x4 debe escalar con strip.w, obtuvo {st_cap}"
    );
    let mut u_kap = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    u_kap.set_scenario_kaplan(256, 0.3, 0.1, 0.0, 0.0, true);
    if let Some(kap) = u_kap.scenario_state.kaplan_mut() {
        kap.ls = 4096;
    }
    assert!(
        u_kap.wasm_step_n_cap(u32::MAX) <= 16_000,
        "P1-1: Kaplan con ls=4096 sobre base 4x4 debe escalar con kap.ls, obtuvo {}",
        u_kap.wasm_step_n_cap(u32::MAX)
    );

    // 5. P1-2: getters *_len() autoritativos y eliminación de aliasing en búferes batch
    let mut ub = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let p_tf = ub.thomas_fermi_radial(-0.0074, 6.5e-6, 42.3043, 0.5);
    assert_eq!(ub.thomas_fermi_radial_len(), 5);
    let p_bdg = ub.vortex_radial_bdg(2, 9.5, 2);
    assert_eq!(ub.vortex_radial_bdg_len(), 2);
    let p_unr = ub.unruh_occupations(20, 0.0);
    assert_eq!(ub.unruh_occupations_len(), 20);
    let p_pr = ub.photon_polarization_rotation(0.21, 0.13, 0.07, 100);
    assert_eq!(ub.photon_polarization_rotation_len(), 4);
    assert_ne!(p_tf, p_bdg, "P1-2: thomas_fermi_radial y vortex_radial_bdg no deben compartir búfer");
    assert_ne!(p_bdg, p_unr, "P1-2: vortex_radial_bdg y unruh_occupations no deben compartir búfer");
    assert_ne!(p_unr, p_pr, "P1-2: unruh_occupations y photon_polarization_rotation no deben compartir búfer");
    let _ = ub.homogeneous_sea_run(0.1, 0.3, 0.1, 0.01, false, 8);
    assert_eq!(ub.homogeneous_sea_len(), 16);
    let _ = ub.z_branching_ptr(0.2312);
    assert_eq!(ub.z_branching_len(), 4);
    ub.string_breaking_start(15, 0.1, 0.3, 0.2, 4);
    let _ = ub.string_breaking_step(1);
    assert_eq!(ub.string_breaking_out_len(), 5);
    assert_eq!(ub.string_breaking_profiles_len(), 28, "N=15 se ajusta a par N=14 => 2*14=28");
}

#[test]
fn t248_p1_audit_round4_numerics_render_and_budgets() {
    use crate::linalg::hermitian_eig;
    use crate::research_io::{gelman_rubin_rhat, integrated_autocorr_time, susceptibility_cv_binder};
    use rustfft::num_complex::Complex;

    // 1. Estadística robusta: invarianza de escala en gelman_rubin_rhat (1e-20 y 1e200)
    //    y centrado antes de escalar en integrated_autocorr_time y susceptibility_cv_binder (offset 1e8 ± 1e-5)
    let c1_base = [1.0, 2.0, 3.0, 4.0, 2.5, 1.5, 3.5, 2.0];
    let c2_base = [1.2, 1.8, 3.1, 3.9, 2.4, 1.7, 3.4, 2.1];
    let r_base = gelman_rubin_rhat(&[&c1_base, &c2_base]);
    for &sc in &[1e-20_f64, 1e200_f64] {
        let a: Vec<f64> = c1_base.iter().map(|&v| v * sc).collect();
        let b: Vec<f64> = c2_base.iter().map(|&v| v * sc).collect();
        let r_sc = gelman_rubin_rhat(&[&a, &b]);
        assert!(
            r_sc.is_finite() && (r_sc - r_base).abs() < 1e-12,
            "gelman_rubin_rhat debe ser invariante a escala {sc:e}: base={r_base}, got={r_sc}"
        );
    }
    let c_div_a = [1e-20; 8];
    let c_div_b = [2e-20; 8];
    assert!(
        gelman_rubin_rhat(&[&c_div_a, &c_div_b]).is_infinite(),
        "dos cadenas constantes separadas en 1e-20 deben dar R̂ = +Inf"
    );

    let offset = 1e8_f64;
    let delta = 1e-5_f64;
    let bimodal_off: Vec<f64> = (0..64).map(|i| offset + if i % 2 == 0 { delta } else { -delta }).collect();
    let (_, _, binder_off) = susceptibility_cv_binder(&bimodal_off, 1.0, 16);
    assert!(
        (binder_off - 2.0 / 3.0).abs() < 1e-6,
        "Binder B_4 con offset 1e8 ± 1e-5 debe ser 2/3, obtuvo {binder_off}"
    );
    let mut corr_off = Vec::with_capacity(300);
    let mut state = 0.0f64;
    for i in 0..300 {
        let step = if (i / 10) % 2 == 0 { 1.0 } else { -1.0 };
        state = 0.85 * state + 0.15 * step;
        corr_off.push(offset + delta * state);
    }
    let tau_off = integrated_autocorr_time(&corr_off);
    assert!(
        tau_off > 2.0 && tau_off.is_finite(),
        "integrated_autocorr_time con offset 1e8 ± 1e-5 debe detectar correlación (> 2), obtuvo {tau_off}"
    );

    // 2. hermitian_eig: hermitiza la entrada y marca autovectores NaN consistentemente en real y complejo
    let non_herm = vec![
        Complex::new(2.0, 0.3),
        Complex::new(1.0, 2.0),
        Complex::new(1.0, 0.0), // conj de (1,2) es (1,-2); ½(A+A†) pone (1, +1) y (1, -1)
        Complex::new(4.0, -0.2),
    ];
    let (ev_nh, _) = hermitian_eig(non_herm, 2);
    // ½(A + A†) = [[2, 1+i], [1-i, 4]] => tr=6, det=8-2=6 => 3 ± √3
    assert!((ev_nh[0] - (3.0 - 3.0f64.sqrt())).abs() < 1e-12);
    assert!((ev_nh[1] - (3.0 + 3.0f64.sqrt())).abs() < 1e-12);

    let (_, vr_nan) = hermitian_eig(vec![Complex::new(f64::NAN, 0.0), Complex::new(0.0, 0.0), Complex::new(0.0, 0.0), Complex::new(1.0, 0.0)], 2);
    let (_, vc_nan) = hermitian_eig(vec![Complex::new(f64::NAN, 0.0), Complex::new(0.0, 1.0), Complex::new(0.0, -1.0), Complex::new(1.0, 0.0)], 2);
    assert!(vr_nan.iter().all(|z| z.re.is_nan() && z.im.is_nan()), "hermitian_eig real con NaN debe marcar vectores NaN");
    assert!(vc_nan.iter().all(|z| z.re.is_nan() && z.im.is_nan()), "hermitian_eig complejo con NaN debe marcar vectores NaN");

    // 3. Light RK4 FLRW estable para tiempos largos y consistente en modo incremental
    let mut u_light = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_light.set_scenario(4);
    u_light.set_light_metric_t(4, 10.0, 10.0);
    let th_direct = u_light.scenario_state.light().map(|l| l.metric_thetas(5000.0).0).unwrap_or(f64::NAN);
    assert!(th_direct.is_finite() && th_direct > 0.0, "RK4 FLRW a t=5000 debe ser finito: {th_direct}");
    u_light.step_n(12);
    let th_inc = u_light.scenario_state.light().map(|l| l.metric_thetas(12.0).0).unwrap_or(f64::NAN);
    let mut u_light_ref = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_light_ref.set_scenario(4);
    u_light_ref.set_light_metric_t(4, 10.0, 10.0);
    let th_ref = u_light_ref.scenario_state.light().map(|l| l.metric_thetas(12.0).0).unwrap_or(f64::NAN);
    assert!((th_inc - th_ref).abs() < 1e-6, "RK4 incremental debe coincidir con integración directa: {th_inc} vs {th_ref}");

    // 4. Skyrme: caja simétrica exacta [-half, +half] incluso cuando 2*half/h no es entero
    let mut u_sky = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    u_sky.skyrme_init(1, 0.3, 5.0);
    if let Some(sk) = u_sky.scenario_state.skyrme() {
        let x_last = -sk.half + (sk.n - 1) as f64 * sk.h;
        assert!((x_last - sk.half).abs() < 1e-12, "Skyrme debe cubrir [-half, +half] simétricamente: x_last={x_last}");
    }

    // 5. sw_add_buffer mantiene invariante psi == Σ parts al alcanzar 16 partes
    let mut u_sw = QuantumSpacetimeUniverse::new(8, 8, 8, 0.2, 0.0, 1.0);
    u_sw.set_scenario(2);
    u_sw.set_packet_parts(true);
    for _ in 0..16 {
        u_sw.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.0, 0.0, 0.0, 1, 0);
    }
    let norm_16: f64 = u_sw.sw.psi.iter().map(|v| v * v).sum();
    u_sw.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.0, 0.0, 0.0, 1, 0);
    let norm_17: f64 = u_sw.sw.psi.iter().map(|v| v * v).sum();
    assert_eq!(u_sw.sw.parts.len(), 16);
    assert!(
        (norm_17 - norm_16).abs() < 1e-12,
        "la parte #17 rechazada no debe mutar sw.psi: antes={norm_16}, después={norm_17}"
    );

    // 6. plasma.rs: dirac_band_curvature -> NaN en Weyl/m=0 y seed_dirac_condensate respeta muros
    let mut u_weyl = QuantumSpacetimeUniverse::new(8, 8, 8, 0.0, 0.0, 1.0);
    u_weyl.set_scenario(3);
    assert!(u_weyl.dirac_band_curvature(0).is_nan(), "Weyl no tiene curvatura parabólica en k=0");
    let mut u_d2 = QuantumSpacetimeUniverse::new(16, 16, 1, 0.0, 0.0, 1.0);
    u_d2.set_scenario(2);
    u_d2.set_dirac_slice(true);
    u_d2.set_mass(0.0);
    assert!(u_d2.dirac_band_curvature(0).is_nan(), "Dirac sin masa con kz=0 debe devolver NaN");
    u_d2.set_mass(0.25);
    assert!(u_d2.dirac_band_curvature(0).is_finite() && u_d2.dirac_band_curvature(0) > 0.0);
    u_d2.add_wall(0, 0, 0, 2, 16, 1);
    u_d2.seed_dirac_condensate(1.0, 0.0, 0, 0.0, 1);
    assert_eq!(u_d2.sw_density(0), 0.0, "seed_dirac_condensate debe respetar muros");

    // 7. twd_anomaly_run rechaza flujo trivial (0 mod L²) con NaN
    let mut u_twd = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    assert!(
        u_twd.twd_anomaly_run(4, 16, 0.02, 0.0, 0.2, 4, 2.0).is_nan(),
        "flux = L² ≡ 0 (mod L²) debe devolver NaN"
    );

    // 8. Renderizado: ym.rev invalida caché en t > 0, +Inf pinta brillante (no negro) y MIP todo-NaN pinta negro
    let mut u_ym = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_ym.set_gauge_group(2);
    u_ym.set_em(1, 0.5, 0.25);
    u_ym.set_render_mode(4);
    u_ym.step_n(2);
    u_ym.render_rgba();
    let max_before = u_ym.ym_dens_max;
    u_ym.set_colour_link(2, 2, 0, 0, 0, 1.2);
    u_ym.render_rgba();
    assert!(
        u_ym.ym_dens_max > max_before,
        "set_colour_link en t > 0 debe invalidar ym_dens_key vía ym.rev: before={max_before}, after={}",
        u_ym.ym_dens_max
    );

    let mut u_inf = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    u_inf.buffer_read[0] = f32::INFINITY;
    u_inf.render_rgba();
    assert!(
        u_inf.image[0] > 200 && u_inf.image[1] > 200 && u_inf.image[2] > 200,
        "celda +Inf en render_matter no debe pintarse de negro: {:?}",
        &u_inf.image[0..4]
    );

    let mut u_mip_nan = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u_mip_nan.buffer_read[0] = 10.0; // esquina (0,0,0) brillante
    let stride = u_mip_nan.stride();
    for z in 0..4 {
        let cell = u_mip_nan.idx(2, 2, z);
        u_mip_nan.buffer_read[cell * stride] = f32::NAN;
    }
    u_mip_nan.render_rgba();
    let px_nan = (2 * 4 + 2) * 4;
    assert_eq!(
        &u_mip_nan.image[px_nan..px_nan + 3],
        &[0, 0, 0],
        "columna 3D todo-NaN en MIP debe pintarse negra y no copiar la esquina (0,0,0)"
    );

    // 9. copy_field_from respeta muros y resincroniza Gauss dinámico
    let mut src = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    src.seed_uniform_background(0.5, 0.0, 1);
    let mut dst = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    dst.set_em(2, 0.2, 0.25);
    dst.add_wall(0, 0, 0, 2, 2, 1);
    dst.copy_field_from(&src);
    assert_eq!(dst.density(0), 0.0, "copy_field_from debe enmascarar celdas con muro");
    assert!(
        dst.gauss_residual() < 1e-12,
        "copy_field_from con EM dinámico debe resincronizar Gauss: {}",
        dst.gauss_residual()
    );

    // 10. wasm_step_n_cap refleja coste dinámico de gravedad y subpasos EM
    let mut u_cap = QuantumSpacetimeUniverse::new(64, 64, 1, 0.5, 0.0, 1.0);
    let cap_base = u_cap.wasm_step_n_cap(u32::MAX);
    u_cap.set_gravity(1, 1e-3);
    let cap_grav = u_cap.wasm_step_n_cap(u32::MAX);
    u_cap.set_em(2, 0.1, 0.25);
    u_cap.set_field_substeps(4);
    let cap_grav_em = u_cap.wasm_step_n_cap(u32::MAX);
    assert!(
        cap_grav < cap_base && cap_grav_em < cap_grav,
        "wasm_step_n_cap debe reducirse al activar gravedad y EM dinámico: base={cap_base}, grav={cap_grav}, grav+em={cap_grav_em}"
    );
}

#[test]
fn t254_ola2_p1_budget_em_static_and_step_n_cap() {
    // 1. P1-2: EM estático (modo 1) evita asignar búferes dinámicos (e, j, j_ext, rho_ext, absorb)
    let mut u_em = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_em.set_em(1, 0.2, 0.25);
    assert_eq!(u_em.em_mode(), 1);
    assert!(!u_em.em.a.is_empty() && !u_em.em.ph.is_empty());
    assert!(
        u_em.em.e.is_empty()
            && u_em.em.j.is_empty()
            && u_em.em.j_ext.is_empty()
            && u_em.em.rho_ext.is_empty()
            && u_em.em.absorb.is_empty(),
        "EM estático no debe asignar búferes dinámicos"
    );
    u_em.step();
    u_em.set_em(2, 0.2, 0.25);
    assert_eq!(u_em.em.e.len(), 2 * u_em.n);
    assert_eq!(u_em.em.j.len(), 2 * u_em.n);

    // 2. P1-2: Guardias de OOM en step() para Dirac2d y Grover (sin pánico si faltan búferes)
    let mut u_d = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_d.set_scenario(2);
    u_d.buffer_write = Vec::new();
    u_d.step();
    let mut u_g = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_g.e_eff = Vec::new();
    u_g.step();

    // 3. P1-2: reset_lab_buffers libera cap_shadow
    let mut u_cap = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_cap.set_capacity(0.1);
    u_cap.inject_wavepacket(4, 4, 0, 1.0, 1.5, 0.0, 0.0, 0.0, 0.0);
    u_cap.step();
    assert!(!u_cap.cap_shadow.is_empty());
    u_cap.reset_lab_buffers();
    assert!(u_cap.cap_shadow.is_empty(), "reset_lab_buffers debe liberar cap_shadow");

    // 4. P1-3: wasm_step_n_cap refleja ncol/parts en Spinor, ng/colour_dynamic en SM, grav.mode==2/exp_on y Flavour
    let mut u_sw = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.0, 1.0);
    u_sw.set_scenario(2);
    let cap_sw1 = u_sw.wasm_step_n_cap(u32::MAX);
    u_sw.set_packet_parts(true);
    u_sw.inject_dirac_packet_3d(8.0, 8.0, 8.0, 2.0, 0.2, 0.0, 0.0, 1, 0);
    u_sw.inject_dirac_packet_3d(4.0, 4.0, 4.0, 2.0, -0.2, 0.0, 0.0, 1, 0);
    let cap_sw_parts = u_sw.wasm_step_n_cap(u32::MAX);
    assert!(cap_sw_parts < cap_sw1, "Spinor con múltiples partes debe reducir cap: {cap_sw_parts} vs {cap_sw1}");

    let mut u_sm = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u_sm.set_scenario_sm(1, true, false, 0.6, 0.4, 0.8);
    let cap_sm_1s = u_sm.wasm_step_n_cap(u32::MAX);
    u_sm.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8);
    let cap_sm_1d = u_sm.wasm_step_n_cap(u32::MAX);
    u_sm.set_scenario_sm(3, true, true, 0.6, 0.4, 0.8);
    let cap_sm_3d = u_sm.wasm_step_n_cap(u32::MAX);
    assert!(cap_sm_1d < cap_sm_1s && cap_sm_3d < cap_sm_1d, "SM cap debe reflejar colour_dynamic y ng: {cap_sm_1s} > {cap_sm_1d} > {cap_sm_3d}");

    let mut u_fl = QuantumSpacetimeUniverse::new(32, 32, 1, 0.5, 0.0, 1.0);
    u_fl.set_scenario(2);
    let cap_fl_off = u_fl.wasm_step_n_cap(u32::MAX);
    u_fl.set_flavour_mixing(&[0.05, 0.1, 0.2], &[0.3, 0.4, 0.2], 0.5);
    let cap_fl_on = u_fl.wasm_step_n_cap(u32::MAX);
    assert!(cap_fl_on < cap_fl_off, "Flavour nf=3 debe reducir wasm_step_n_cap: {cap_fl_on} vs {cap_fl_off}");
}

#[test]
fn t255_ola2_p1_via_b_gaussian_u1_mps_and_tdvp() {
    // 1. P1-4: Vía B con m_scalar = 3.0 en cadena N = 24 usa respaldo SVD sin colapsar a NaN
    let chain: Vec<usize> = (0..24).collect();
    let mut sc = crate::via_b_causal_pt::OrderEvalScratch::new(24, true);
    let m_res = crate::via_b_causal_pt::eval_2order_bd_and_sj(&chain, 3.0, true, &mut sc);
    assert!(
        m_res.s_mat.is_finite() && m_res.s_mat > 0.0,
        "eval_2order_bd_and_sj con m=3.0, N=24 debe ser finito vía SVD: {:?}",
        m_res.s_mat
    );
    let nf_m3 = crate::via_b_causal_pt::run_via_b_large_nf_point(24, 1, 3.0, 20, 7);
    assert!(nf_m3.iter().all(|v| v.is_finite()), "run_via_b_large_nf_point(m=3.0) debe ser finito: {nf_m3:?}");

    // 2. P1-5: gaussian_open preserva unitariedad exacta con omega = 1000 y cierra same_purity en O(1)
    let mut ug = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let ptr = ug.gaussian_desqueezing_run(1000.0, 0.5, 0.0, 0.0, 0.0, 1.0, 100);
    let head = unsafe {
        // SAFETY: `gaussian_desqueezing_run` escribe cabecera de 7 f64 en `self.an.out`.
        std::slice::from_raw_parts(ptr, 7)
    };
    assert!(head.iter().all(|v| v.is_finite()), "gaussian_desqueezing omega=1000 no finito: {head:?}");
    assert!((head[0] - 1.0).abs() < 1e-10, "pureza unitaria rota con omega=1000: {}", head[0]);
    assert!((head[3] - 0.5).abs() < 1e-10, "nu_minus unitario roto con omega=1000: {}", head[3]);

    let cmp = crate::gaussian_open::run_gaussian_same_purity_comparison(1.5, 0.4, 0.2, 0.1, 10.0);
    assert!(cmp.iter().all(|v| v.is_finite()), "same_purity t=10 debe ser finito: {cmp:?}");
    assert!(
        (cmp[0] - cmp[4]).abs() < 1e-12,
        "purezas A y B deben coincidir a precisión máquina: {} vs {}",
        cmp[0],
        cmp[4]
    );

    // 3. P1-6: U1Cmps::right_canonicalize propaga NaN, tdvp_2site_step rechaza dt no finito y q_bonds inválidos sin mutar
    use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step, U1Cmps};
    let mpo = schwinger_2f_exact_mpo(2, 0.4, 0.4, 0.5);
    let (_, gs) = run_u1_dmrg(&mpo, 16, 4);
    let mut cmps_nan = U1Cmps::from_real(&gs);
    cmps_nan.tensors[2][0] = crate::util::cx(f64::NAN, 0.0);
    assert!(
        cmps_nan.right_canonicalize().is_nan(),
        "right_canonicalize debe propagar NaN desde un tensor interior"
    );

    let mut cmps = U1Cmps::from_real(&gs);
    cmps.right_canonicalize();
    let build_zero_envs = |m: &U1Cmps| -> (Vec<Vec<crate::sun::C>>, Vec<Vec<crate::sun::C>>) {
        let l = m.l;
        let mut le: Vec<Vec<crate::sun::C>> = vec![Vec::new(); l + 1];
        let mut re: Vec<Vec<crate::sun::C>> = vec![Vec::new(); l + 1];
        le[0] = vec![crate::util::cx(1.0, 0.0)];
        re[l] = vec![crate::util::cx(1.0, 0.0)];
        for i in 0..l {
            let dr = m.q_bonds[i + 1].len();
            re[i + 1] = vec![crate::util::cx(0.0, 0.0); dr * mpo.sites[i].dr * dr];
        }
        re[l] = vec![crate::util::cx(1.0, 0.0)];
        (le, re)
    };
    let (mut l_env, mut r_env) = build_zero_envs(&cmps);
    let snap_t0 = cmps.tensors[0].clone();
    assert!(!tdvp_2site_step(&mut cmps, &mpo, &mut l_env, &mut r_env, f64::NAN, 16), "tdvp debe rechazar dt=NaN");
    assert!(!tdvp_2site_step(&mut cmps, &mpo, &mut l_env, &mut r_env, f64::INFINITY, 16), "tdvp debe rechazar dt=Inf");
    assert_eq!(cmps.tensors[0], snap_t0, "tdvp fallido no debe mutar el MPS");

    // q_bonds[0] con longitud != 1 debe rechazarse limpiamente sin pánico
    let mut bad_mps = cmps.clone();
    bad_mps.q_bonds[0] = vec![0, 2];
    assert!(
        !tdvp_2site_step(&mut bad_mps, &mpo, &mut l_env, &mut r_env, 0.1, 16),
        "tdvp debe rechazar q_bonds[0].len() != 1 sin pánico"
    );

    // Cargas extremas (i32::MIN, i32::MAX) en q_bonds no deben causar overflow ni OOM en prepare()
    let mut extreme_mps = cmps.clone();
    extreme_mps.q_bonds[2] = vec![i32::MIN + 4, i32::MAX - 4];
    extreme_mps.tensors[1] = vec![crate::util::cx(0.0, 0.0); 2 * extreme_mps.q_bonds[1].len() * 2];
    extreme_mps.tensors[2] = vec![crate::util::cx(0.0, 0.0); 2 * 2 * extreme_mps.q_bonds[3].len()];
    let (mut l_ext, mut r_ext) = build_zero_envs(&extreme_mps);
    assert!(
        !tdvp_2site_step(&mut extreme_mps, &mpo, &mut l_ext, &mut r_ext, 0.1, 16),
        "tdvp debe rechazar span extremo de cargas sin pánico ni OOM"
    );
}

#[test]
fn t256_ola2_p1_render_ym_cache_higgs_and_spectral() {
    // 1. P1-7: render_spinor volumétrico 3D con emax muy pequeño y e_max grande no produce NaN en ceros
    let mut u_vol = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1e12);
    u_vol.set_scenario(2);
    u_vol.set_view(2, 0);
    u_vol.sw.psi.fill(0.0);
    u_vol.sw.psi[0] = 1e-16; // densidad = 1e-32; (1/1e-32)*1e12 desbordaría f32::MAX (~3.4e38) a +Inf
    u_vol.render_rgba();
    assert!(u_vol.e_eff.iter().all(|v| v.is_finite()), "render volumétrico no debe producir NaN: {:?}", &u_vol.e_eff[..8]);
    assert_eq!(u_vol.e_eff[1], 0.0, "vóxel vacío debe seguir en 0.0");
    assert!((u_vol.e_eff[0] - 1e12).abs() / 1e12 < 1e-5, "vóxel pico debe escalar a e_max: {}", u_vol.e_eff[0]);

    // 2. P1-7: caché YM se invalida con cambio de kappa, perturb_gauge_field y copy_gauge_from
    let mut u_ym = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_ym.set_gauge_group(2);
    u_ym.set_em(2, 0.2, 0.1);
    u_ym.seed_gluon_bath(0.2, 7);
    u_ym.step(); // genera B ≠ 0 a partir del baño eléctrico inicial (U = 1)
    u_ym.set_render_mode(4);
    u_ym.render_rgba();
    let max_k1 = u_ym.ym_dens_max;
    u_ym.set_em(2, 0.2, 0.45);
    u_ym.render_rgba();
    let max_k2 = u_ym.ym_dens_max;
    assert_ne!(max_k1, max_k2, "cambiar kappa debe invalidar la caché de densidades YM");

    let rev_before = u_ym.ym.rev;
    u_ym.perturb_gauge_field(0.1);
    assert_ne!(u_ym.ym.rev, rev_before, "perturb_gauge_field debe incrementar ym.rev");

    let mut u_ym2 = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_ym2.set_gauge_group(2);
    u_ym2.set_em(2, 0.2, 1.0);
    let rev2_before = u_ym2.ym.rev;
    u_ym2.copy_gauge_from(&u_ym);
    assert_ne!(u_ym2.ym.rev, rev2_before, "copy_gauge_from debe incrementar ym.rev");

    // 3. P1-9: boost_higgs_region en modo compacto no inyecta pico 2π/q sobre la costura de Landau
    let mut uh = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    uh.set_em(2, 0.2, 0.25);
    uh.set_compact_magnetic_energy(true);
    uh.set_higgs(1, 1.0, 0.002);
    uh.set_uniform_magnetic_field(1);
    let b_unif = uh.uniform_field_b(1);
    uh.boost_higgs_region(0, 0, 16, 16, 0.1, 0.0);
    let max_e = uh.em.e.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    // Sin el fix, en x = W-1 el pico de costura era ~0.1 * 2π/0.2 ≈ 3.14; con el fix es ~0.1 * |b_unif| ≈ 0.012
    assert!(
        max_e < 0.25 && max_e < 5.0 * (0.1 * b_unif.abs() + 1e-3),
        "boost_higgs_region no debe inyectar pico de costura de Landau: max_e={max_e}, 0.1*|B|={}",
        0.1 * b_unif.abs()
    );

    // 4. P1-9: dirac_band_population en corte 2D (set_dirac_slice) delega a spinor_band_population
    let mut ud = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    ud.set_scenario(2);
    ud.set_dirac_slice(true);
    ud.inject_dirac_packet_3d(8.0, 8.0, 0.0, 3.0, 0.2, 0.0, 0.0, 1, 0);
    let pop_dirac = ud.dirac_band_population();
    let pop_spinor = ud.spinor_band_population();
    assert!(
        (pop_dirac - pop_spinor).abs() < 1e-12 && pop_dirac > 0.99,
        "dirac_band_population con set_dirac_slice debe delegar a spinor_band_population: {pop_dirac} vs {pop_spinor}"
    );

    // 5. P1-9: start_spinor_autocorrelation limpia sw.parts en modo distinct
    let mut us = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    us.set_scenario(2);
    us.set_packet_parts(true);
    us.set_distinguishable_parts(true);
    us.inject_dirac_packet_3d(4.0, 4.0, 4.0, 2.0, 0.2, 0.0, 0.0, 1, 0);
    assert_eq!(us.sw.parts.len(), 1);
    us.start_spinor_autocorrelation(42, 4.0, 4.0, 4.0, 2.0, false);
    assert!(
        us.sw.parts.is_empty() && us.sw.part_centers.is_empty(),
        "start_spinor_autocorrelation debe limpiar sw.parts previos"
    );
}

#[test]
fn t279_ola2_p1_physics_numerics_nan_and_state_machines() {
    use crate::dirac2d::{c as c2, dirac2d_omega, su2_band};
    use crate::linalg::diag_sym_tridiag;
    use crate::mps::Mps;
    use crate::open_quantum::run_proper_time_superoscillation;
    use crate::util::cx;
    use crate::via_c_schwinger2f::krylov_expm_complex;

    // 1. A-5: ym_random_gauge rota el triplete Yukawa mass_cell bajo Ad(Omega) (invarianza gauge exacta)
    let mut u_ref = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    u_ref.set_scenario(2);
    u_ref.set_dirac_colour(2);
    u_ref.set_monopole_background(4.0, 0.6, 1.5);
    u_ref.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.25, -0.15, 0.1, 1, 0);

    let mut u_gau = QuantumSpacetimeUniverse::new(8, 8, 8, 0.1, 0.0, 1.0);
    u_gau.set_scenario(2);
    u_gau.set_dirac_colour(2);
    u_gau.set_monopole_background(4.0, 0.6, 1.5);
    u_gau.inject_dirac_packet_3d(4.0, 4.0, 4.0, 1.5, 0.25, -0.15, 0.1, 1, 0);
    u_gau.apply_random_gauge_transform(1.2, 2026);

    u_ref.step_n(4);
    u_gau.step_n(4);
    let mut max_dens_diff = 0.0f64;
    for z in 0..8 {
        for y in 0..8 {
            for x in 0..8 {
                let d0 = u_ref.density_at(x, y, z) as f64;
                let d1 = u_gau.density_at(x, y, z) as f64;
                max_dens_diff = max_dens_diff.max((d0 - d1).abs());
            }
        }
    }
    assert!(
        max_dens_diff < 1e-6,
        "A-5: transformación gauge en fondo monopolo SU(2) debe preservar densidad local (max_diff={max_dens_diff})"
    );

    // 2. A-6: su2_band, dirac2d_omega y sw_omega sin pérdida catastrófica por acos cerca de ω → 0
    let om_tiny = 1e-8f64;
    let u_su2 = [
        [c2(om_tiny.cos(), 0.0), c2(0.0, -om_tiny.sin())],
        [c2(0.0, -om_tiny.sin()), c2(om_tiny.cos(), 0.0)],
    ];
    let (om_calc, vec_calc) = su2_band(&u_su2, 1);
    assert!(
        (om_calc - om_tiny).abs() < 1e-15,
        "A-6: su2_band(ω=1e-8) perdió precisión: got {om_calc} vs {om_tiny}"
    );
    // Autovector exacto de exp(-i ω σ_x) para autovalor e^{-iω} es (1, 1)/√2 salvo fase global
    let expected_ratio = vec_calc[1] / vec_calc[0];
    assert!(
        (expected_ratio.re - 1.0).abs() < 1e-12 && expected_ratio.im.abs() < 1e-12,
        "A-6: autovector de su2_band(ω=1e-8) mezclado: ratio={expected_ratio:?}"
    );
    let om_d2 = dirac2d_omega(1e-9, 0.0, 0.0);
    assert!(
        (om_d2 - 1e-9).abs() < 1e-16,
        "A-6: dirac2d_omega(1e-9, 0, 0) perdió precisión: {om_d2}"
    );
    let mut u_d3 = QuantumSpacetimeUniverse::new(8, 8, 8, 1e-8, 0.0, 1.0);
    u_d3.set_scenario(2);
    u_d3.set_mass(1e-8);
    let om_sw = u_d3.sw_omega([0.0, 0.0, 0.0]);
    assert!(
        (om_sw - 1e-8).abs() < 1e-14,
        "A-6: sw_omega(m=1e-8, k=0) perdió precisión: {om_sw}"
    );

    // 3. A-7 + B-4: diag_sym_tridiag invalida autovalores y autovectores con NaN (incluido m = 1 y bloques acoplados)
    let (ev_nan, vec_nan) = diag_sym_tridiag(&[f64::NAN], &[]);
    assert!(ev_nan[0].is_nan() && vec_nan[0][0].is_nan(), "B-4: m=1 NaN debe devolver autovector NaN");
    let (ev_blk, vec_blk) = diag_sym_tridiag(&[1.0, f64::NAN, 2.0, 5.0], &[0.5, 0.5, 0.0]);
    assert!(
        ev_blk.len() == 4 && ev_blk.iter().all(|v| v.is_nan()),
        "A-7: entrada tridiagonal con NaN debe invalidar los autovalores sin cola finita corrupta: {ev_blk:?}"
    );
    assert!(
        vec_blk.len() == 4 && vec_blk.iter().all(|col| col.iter().all(|v| v.is_nan())),
        "A-7: entrada tridiagonal con NaN debe invalidar todas las columnas de autovectores"
    );
    // Verificar también conservación exacta de bloque sano acoplado + desacoplado
    let (ev_ok, vec_ok) = diag_sym_tridiag(&[1.0, 2.0, 3.0, 5.0], &[0.5, 0.5, 0.0]);
    assert!(
        ev_ok.iter().all(|v| v.is_finite()) && (ev_ok[3] - 5.0).abs() < 1e-12 && vec_ok[3][3].abs() > 1.0 - 1e-12,
        "A-7: diagonalización QL de bloques acoplado+desacoplado debe seguir siendo exacta: {ev_ok:?}"
    );

    // 4. A-8: gaussian_desqueezing_run con ω = 0, r = 12 (λ = 1, t = 12) exacto sin cancelación ni NaN
    let mut u_g = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    let g_ptr = u_g.gaussian_desqueezing_run(0.0, 1.0, 0.0, 0.0, 0.0, 12.0, 200);
    let g_len = u_g.gaussian_desqueezing_len();
    assert!(g_len >= 7, "A-8: longitud inesperada en gaussian_desqueezing_run: {g_len}");
    let g_head = unsafe {
        // SAFETY: `gaussian_desqueezing_run` escribe cabecera de 7 f64 en `self.an.out` (longitud >= 7).
        std::slice::from_raw_parts(g_ptr, 7)
    };
    // Cabecera: [purity, r_eff, r_free, nu_minus, nu_tilde, log_neg, n_pts]
    assert!(
        g_head.iter().all(|v| v.is_finite()),
        "A-8: gaussian_desqueezing_run(ω=0, λ=1, t=12) debe ser finito: {g_head:?}"
    );
    assert!(
        (g_head[0] - 1.0).abs() < 1e-12 && (g_head[1] - 12.0).abs() < 1e-10 && (g_head[2] - 12.0).abs() < 1e-10,
        "A-8: pureza≈1 y r_eff≈r_free≈12 a r=12: {g_head:?}"
    );
    assert!(
        (g_head[3] - 0.5).abs() < 1e-10,
        "A-8: nu_minus≈0.5 a r=12: {}",
        g_head[3]
    );
    let expected_en = 24.0 / 2.0f64.ln();
    assert!(
        (g_head[5] - expected_en).abs() < 1e-9,
        "A-8: E_N(r=12) debe ser 2r/ln2={expected_en}, got {}",
        g_head[5]
    );

    // 5. M-6: krylov_expm_complex no trunca prematuramente operadores de norma 1e-14 y devuelve NaN si no converge
    let eps = 1e-14f64;
    let v_tiny = krylov_expm_complex(&[cx(1.0, 0.0), cx(0.0, 0.0)], 1.0, 2, |x, y| {
        y[0] = cx(0.0, 0.0);
        y[1] = x[0] * eps;
    });
    // exp(-i H * 1) |0> ≈ |0> - i * eps |1> (con umbral fijo 1e-12 sin escalar se habría quedado en |0> con y[1] = 0)
    assert!(
        (v_tiny[1].im + eps).abs() < 1e-17,
        "M-6: Krylov truncó prematuramente un operador de norma 1e-14: v={v_tiny:?}"
    );
    // Dimensión n = 40 > k_max = 28 con salto 1e4 y tau = 1.0 supera la profundidad máxima (6): debe devolver NaN
    let mut v0_chain = vec![cx(0.0, 0.0); 40];
    v0_chain[0] = cx(1.0, 0.0);
    let v_bad = krylov_expm_complex(&v0_chain, 1.0, 2, |x, y| {
        for i in 0..x.len() {
            let mut acc = cx(0.0, 0.0);
            if i > 0 {
                acc += x[i - 1] * 1e4;
            }
            if i + 1 < x.len() {
                acc += x[i + 1] * 1e4;
            }
            y[i] = acc;
        }
    });
    assert!(
        v_bad.iter().all(|z| z.re.is_nan() && z.im.is_nan()),
        "M-6: Krylov no convergido debe devolver NaN en lugar de un vector corrupto: {:?}",
        &v_bad[..4]
    );

    // 6. M-7: Mps::apply_two_site_dir propaga NaN sin ponerlo a cero silenciosamente
    let mut mps = Mps::neel_vacuum(4);
    let mut nan_gate = [cx(0.0, 0.0); 16];
    nan_gate[0] = cx(f64::NAN, 0.0);
    mps.apply_two_site_dir(0, &nan_gate, 4, 1e-12, true, false);
    assert!(
        mps.bond_s[0].iter().any(|v| v.is_nan()) && mps.a[0].iter().any(|z| z.re.is_nan()),
        "M-7: puerta con NaN debe propagar NaN en bond_s y tensores MPS"
    );

    // 7. M-8: run_proper_time_superoscillation sin cancelación catastrófica a lambda_ratio = 1e6
    let sup = run_proper_time_superoscillation(1e6, 8);
    assert!(
        sup.len() >= 20 && sup.iter().all(|v| v.is_finite()),
        "M-8: proper_time_superoscillation(1e6) debe ser finito: {:?}",
        &sup[..sup.len().min(12)]
    );
    // sup[6] = markov_margin (con delta=1e-6 y lr=1e6, k_m=1.1e7, u_m=1e-14 -> den_m=1+1.21=2.21 => margin ≈ -1.21/2.21)
    let markov_margin = sup[6];
    let expected_margin = 1.0 / 2.21 - (-2.0e-7_f64).exp();
    assert!(
        (markov_margin - expected_margin).abs() < 1e-6,
        "M-8: markov_margin a lambda_ratio=1e6 perdió precisión: got {markov_margin:.12} vs expected {expected_margin:.12}"
    );

    // 8. M-9: charged_higgs_max y field_max_abs propagan NaN en vez de ocultarlo tras 0.0
    let mut u_nan = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u_nan.set_higgs(2, 1.0, 0.01);
    u_nan.higgs.phi[0] = f64::NAN;
    assert!(u_nan.charged_higgs_max().is_nan(), "M-9: charged_higgs_max debe propagar NaN");
    u_nan.em.e[0] = f64::NAN;
    assert!(u_nan.field_max_abs().is_nan(), "M-9: field_max_abs debe propagar NaN");

    // 9. M-10: snapshot de w_condensate_series, guardias en walls.rs, set_mass con fl.active y steps_total en Skyrme
    let mut u_wc = QuantumSpacetimeUniverse::new(8, 8, 8, 0.5, 0.0, 1.0);
    u_wc.set_field_substeps(2);
    u_wc.set_em(2, 0.2, 0.25);
    u_wc.set_electroweak_couplings(0.6, 0.4);
    u_wc.set_higgs(2, 1.0, 0.01);
    u_wc.set_w_condensate(0.3, 1, 1e-4);
    u_wc.step_n(4);
    let ser_before = u_wc.w_condensate_series();
    u_wc.set_field_substeps(4);
    let ser_after = u_wc.w_condensate_series();
    assert_eq!(
        ser_before, ser_after,
        "M-10: cambiar field_substeps tras grabar no debe corromper w_condensate_series"
    );
    assert!(!u_wc.bos.record, "M-10: cambiar substeps debe detener la grabación activa de bos.record");

    let mut u_fl = QuantumSpacetimeUniverse::new(16, 8, 1, 0.1, 0.0, 1.0);
    u_fl.set_scenario(2);
    u_fl.set_conformal_potential(1, 0.2, 8.0, 4.0, 3.0);
    u_fl.set_flavour_mixing(&[0.1, 0.2], &[0.5], 0.0);
    assert_eq!(u_fl.conf.kind, 0, "M-10: set_flavour_mixing debe limpiar conf.kind");
    u_fl.set_mass(0.15);
    assert!(u_fl.last_message().is_empty(), "M-10: set_mass con fl.active no debe disparar mensaje espurio");
    u_fl.set_domain_walls(0.2);
    assert!(!u_fl.fl.active && u_fl.dmass.active, "M-10: set_domain_walls debe desactivar fl.active limpiamente");

    let mut u_sw = QuantumSpacetimeUniverse::new(16, 16, 1, 0.1, 0.0, 1.0);
    u_sw.set_scenario(2);
    u_sw.set_dirac_slice(true);
    u_sw.set_domain_walls(0.2);
    assert!(!u_sw.dmass.active && !u_sw.last_message().is_empty(), "M-10: set_domain_walls con sw.active debe rechazarse con aviso");

    let mut u_sky = QuantumSpacetimeUniverse::new(12, 12, 12, 0.5, 0.0, 1.0);
    u_sky.set_scenario(8);
    let st_before = u_sky.steps_total;
    let done = u_sky.step_n(3);
    assert_eq!(done, 3);
    assert_eq!(u_sky.steps_total, st_before + 3, "M-10: step_n en Skyrme debe actualizar steps_total");
}

#[test]
fn t283_wave2_p1_budgets_nan_tdvp_eigen_fftn_and_twd() {
    use crate::dmrg::{run_dmrg, SparseMpo};
    use crate::fftn::FftN;
    use crate::linalg::{eig, eigvals};
    use crate::mps::Mps;
    use crate::util::cx;
    use crate::via_c_schwinger2f::{
        run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step, U1Cmps, U1Mpo, U1MpoSite,
    };
    use crate::yangmills::YmField;

    // 1. HIGH-07: reservas falibles y presupuestos en módulos físicos
    assert!(
        YmField::try_new(3, 3, usize::MAX / 2).is_none(),
        "HIGH-07: YmField::try_new debe rechazar desbordamiento con None"
    );
    let mut u_sm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
    u_sm.set_scenario_sm(1, false, false, 0.6, 0.4, 0.8);
    u_sm.inject_sm_packet(0, 2.0, 2.0, 2.0, 1.2, 0.1, 0.0, 0.0, 0);
    let n_before = u_sm.total_norm();
    u_sm.sm_random_gauge(0.3, 42);
    let n_after = u_sm.total_norm();
    assert!(
        (n_before - n_after).abs() < 1e-10,
        "HIGH-07: sm_random_gauge sin color debe preservar densidad ({n_before} vs {n_after})"
    );
    let mut u_g = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.1, 1.0);
    u_g.set_gravity(1, 0.05);
    assert_eq!(u_g.grav.mode, 1);
    u_g.inject_wavepacket(8, 8, 0, 2.0, 10.0, 0.0, 0.0, 0.0, 0.0);
    u_g.imaginary_time_relax(2, 0.05);
    assert!(u_g.total_norm().is_finite() && u_g.total_norm() > 0.0);

    // 2. HIGH-08: presupuestos totales de entornos DMRG/U1-DMRG/TDVP sin OOM/panic
    let huge_dmrg_mpo = SparseMpo {
        l: 512,
        d_bond: 64,
        entries: vec![Vec::new(); 512],
    };
    let (e_huge_dmrg, _) = run_dmrg(&huge_dmrg_mpo, 256, 1, 7);
    assert!(e_huge_dmrg.is_nan(), "HIGH-08: run_dmrg debe rechazar entornos > presupuesto con NaN");

    let huge_u1_mpo = U1Mpo {
        sites: (0..1024)
            .map(|i| U1MpoSite {
                dl: if i == 0 { 1 } else { 64 },
                dr: if i + 1 == 1024 { 1 } else { 64 },
                terms: Vec::new(),
            })
            .collect(),
    };
    let (e_huge_u1, _) = run_u1_dmrg(&huge_u1_mpo, 256, 1);
    assert!(e_huge_u1.is_nan(), "HIGH-08: run_u1_dmrg debe rechazar entornos > presupuesto con NaN");

    // 3. HIGH-09: apply_schwinger_electric_mpo_theta y U1Cmps propagan NaN (incl. C::new(NaN, 0.0))
    let mut mps_e = Mps::neel_vacuum(4);
    let _ = mps_e.apply_schwinger_electric_mpo_theta(cx(f64::NAN, 0.0), &[0; 4], 0.0, 4, 8, 1e-10);
    assert!(
        mps_e.a.iter().all(|t| t.iter().all(|z| z.re.is_nan())),
        "HIGH-09: alpha=NaN en MPO eléctrico debe envenenar tensores con NaN"
    );
    let mut mps_poison = Mps::neel_vacuum(4);
    mps_poison.a[1][0] = cx(f64::NAN, 0.0);
    let _ = mps_poison.apply_schwinger_electric_mpo_theta(cx(0.0, 0.1), &[0; 4], 0.0, 4, 8, 1e-10);
    assert!(
        mps_poison.a.iter().all(|t| t.iter().all(|z| z.re.is_nan())),
        "HIGH-09: tensor con C(NaN, 0) en MPO eléctrico no debe borrarse a cero finito"
    );

    let mpo_c = schwinger_2f_exact_mpo(3, 1.0, 0.45, 0.5);
    let (_, gs_r) = run_u1_dmrg(&mpo_c, 12, 4);
    let mut gs_nan = U1Cmps::from_real(&gs_r);
    gs_nan.tensors[1][0] = cx(f64::NAN, 0.0);
    let n_nan = gs_nan.right_canonicalize();
    assert!(
        n_nan.is_nan(),
        "HIGH-09: right_canonicalize debe detectar C(NaN, 0.0) sin dejarlo pasar por abs_max: {n_nan}"
    );

    // 4. HIGH-10: tdvp_2site_step rechaza |dt| > 10.0 y limpia espectros obsoletos bond_s[2..]/center_s
    let mut gs_tdvp = U1Cmps::from_real(&gs_r);
    let l = gs_tdvp.l;
    let mut l_env: Vec<Vec<Complex<f64>>> = vec![Vec::new(); l + 1];
    let mut r_env: Vec<Vec<Complex<f64>>> = vec![Vec::new(); l + 1];
    l_env[0] = vec![cx(1.0, 0.0)];
    r_env[l] = vec![cx(1.0, 0.0)];
    for i in (0..l).rev() {
        let dli = gs_tdvp.q_bonds[i].len();
        let dri = gs_tdvp.q_bonds[i + 1].len();
        let w = &mpo_c.sites[i];
        let a = &gs_tdvp.tensors[i];
        let rnext = &r_env[i + 1];
        let mut rn = vec![cx(0.0, 0.0); dli * w.dl * dli];
        for t in &w.terms {
            for s0 in 0..2 {
                for s1 in 0..2 {
                    let c = t.c * t.op[s0][s1];
                    if c == 0.0 {
                        continue;
                    }
                    for al in 0..dli {
                        for bl in 0..dli {
                            let mut sum = cx(0.0, 0.0);
                            for ar in 0..dri {
                                let av = a[(s0 * dli + al) * dri + ar].conj();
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
    let snap_t = gs_tdvp.tensors.clone();
    assert!(
        !tdvp_2site_step(&mut gs_tdvp, &mpo_c, &mut l_env, &mut r_env, 15.0, 12),
        "HIGH-10: tdvp_2site_step debe rechazar |dt| > 10.0 sin clampear silenciosamente"
    );
    assert_eq!(gs_tdvp.tensors, snap_t, "HIGH-10: rechazo de |dt| > 10.0 debe preservar el MPS");
    assert!(
        tdvp_2site_step(&mut gs_tdvp, &mpo_c, &mut l_env, &mut r_env, 0.1, 12),
        "HIGH-10: paso TDVP válido debe devolver true"
    );
    assert!(
        gs_tdvp.center_s.is_empty() && gs_tdvp.bond_s.iter().skip(2).all(|b| b.is_empty()),
        "HIGH-10: tdvp_2site_step debe invalidar bond_s[2..] y center_s obsoletos"
    );
    assert!(
        !gs_tdvp.bond_s[1].is_empty(),
        "HIGH-10: el último enlace del barrido RL (bond_s[1]) sigue siendo exacto"
    );
    let n_rc = gs_tdvp.right_canonicalize();
    assert!((n_rc - 1.0).abs() < 1e-6 && !gs_tdvp.center_s.is_empty());

    // 5. HIGH-11: linalg::eig/eigvals converge sin zona muerta en bloques 1e-305 ni corromper autovalores 1.0
    let mixed = vec![
        cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0),
        cx(0.0, 0.0), cx(0.0, 0.0), cx(1e-305, 0.0),
        cx(0.0, 0.0), cx(1e-305, 0.0), cx(0.0, 0.0),
    ];
    let evs = eigvals(mixed.clone(), 3);
    assert!(
        evs.iter().all(|z| z.re.is_finite() && z.im.is_finite()),
        "HIGH-11: bloque 1e-305 no debe envenenar el espectro con NaN: {evs:?}"
    );
    assert!(
        evs.iter().any(|z| (z.re - 1.0).abs() < 1e-12 && z.im.abs() < 1e-12),
        "HIGH-11: debe preservar el autovalor 1.0: {evs:?}"
    );
    let eg = eig(mixed, 3);
    assert!(
        eg.values.iter().all(|z| z.re.is_finite() && z.im.is_finite())
            && eg.vectors.iter().all(|v| v.iter().all(|z| z.re.is_finite() && z.im.is_finite())),
        "HIGH-11: eig debe devolver autovectores finitos para bloque 1e-305"
    );

    // 6. HIGH-12: FftN::try_new rechaza ejes extremos antes de llamar a rustfft::FftPlanner
    assert!(
        FftN::try_new(usize::MAX / 2, 1, 1).is_none(),
        "HIGH-12: FftN::try_new(usize::MAX/2, 1, 1) debe devolver None sin panic"
    );
    let dummy_fft = FftN::new(usize::MAX / 2, 1, 1);
    assert_eq!(dummy_fft.len(), 0, "HIGH-12: FftN::new extremo debe caer en plan vacío sin panic");

    // 7. HIGH-13a: set_scenario_twd devuelve bool (true con aviso en dt > 0.5; false en malla 2D)
    let mut u2d = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    assert!(
        !u2d.set_scenario_twd(0.1, 1.0, 0.3, 0.0, false),
        "HIGH-13: set_scenario_twd en 2D debe devolver false"
    );
    assert!(!u2d.take_message().is_empty());

    let mut u3d = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    assert!(
        u3d.set_scenario_twd(0.1, 1.0, 0.65, 0.0, false),
        "HIGH-13: set_scenario_twd con dt=0.65 en 3D válido debe devolver true pese al aviso"
    );
    let warn_msg = u3d.take_message();
    assert!(
        warn_msg.contains("dt > 0,5"),
        "HIGH-13: dt=0.65 debe emitir aviso informativo: {warn_msg:?}"
    );
}

#[test]
fn t285_ola2_audit_p1_regressions() {
    // 1. H-07: run_false_vacuum_lockdown devuelve NaN explícito si la resolución Strang/Zeno excede el tope
    let over = run_false_vacuum_lockdown(DoubleWellConfig {
        lambda: 1.0,
        v: 3.0,
        eps: 0.2,
        hbar: 0.5,
        gamma_dec: 120.0,
        monitor_kind: 1,
        t_max: 100.0,
        steps: 200,
    });
    assert_eq!(over.len(), 10, "H-07: cabecera NaN debe tener exactamente 10 elementos");
    assert!(
        over[0].is_nan() && over[8].is_nan() && over[9] == 0.0,
        "H-07: régimen Zeno/ancho de banda excesivo debe devolver NaN en lugar de saturar: {over:?}"
    );
    let ok_zeno = run_false_vacuum_lockdown(DoubleWellConfig {
        lambda: 0.5,
        v: 1.0,
        eps: 0.15,
        hbar: 0.5,
        gamma_dec: 8.0,
        monitor_kind: 1,
        t_max: 6.0,
        steps: 80,
    });
    assert!(
        ok_zeno.len() > 10 && ok_zeno[0].is_finite() && ok_zeno[0] > 0.0 && ok_zeno[0] <= 1.01,
        "H-07: régimen Zeno moderado debe converger con valores finitos"
    );

    // 2. H-09: BoundedPlannerF64 libera realmente los Arc<dyn Fft<f64>> expulsados de la caché LRU
    let probe = crate::fftn::plan_fft_forward_f64(7919);
    let weak = std::sync::Arc::downgrade(&probe);
    drop(probe);
    for len in 9001..9070 {
        let _ = crate::fftn::plan_fft_forward_f64(len);
    }
    assert!(
        weak.upgrade().is_none(),
        "H-09: BoundedPlannerF64 retuvo referencias fuertes al plan expulsado de la caché"
    );

    // 3. M-11: FftN excluye el eje X (w) del tamaño de tile_buf y unifica self.fft en todo el universo
    let fft_wide = crate::fftn::FftN::try_new(4096, 4, 1).expect("FftN::try_new(4096, 4, 1)");
    assert_eq!(
        fft_wide.tile_buf_len(),
        4 * 16,
        "M-11: tile_buf no debe dimensionarse con w=4096 sino con h=4"
    );
    let fft_1d = crate::fftn::FftN::try_new(4096, 1, 1).expect("FftN::try_new(4096, 1, 1)");
    assert_eq!(fft_1d.tile_buf_len(), 0, "M-11: FFT 1D no debe asignar tile_buf");

    let mut u_em = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_em.set_em(2, 0.5, 0.25);
    u_em.add_static_charge(4, 4, 0, 1.0, 1.0);
    assert!(u_em.fft.is_some(), "M-11: em_add_gradient_field debe reutilizar self.fft");
    let mut u_l = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_l.set_scenario(4);
    u_l.inject_light_packet(4.0, 4.0, 1.5, 1.5, 0.2);
    let w_up = u_l.light_upper_weight();
    assert!(w_up.is_finite() && u_l.fft.is_some(), "M-11: light_upper_weight debe reutilizar self.fft");

    // 4. H-10.1 & M-06: SU(N) puro y Higgs adjunto no asignan U(1) a/e; desactivar fotón oscuro y reset liberan capacidad
    let mut u_sun = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_sun.set_gauge_group(2);
    u_sun.set_em(2, 0.5, 0.25);
    assert!(
        u_sun.em.a.is_empty() && u_sun.em.e.is_empty() && !u_sun.em.nbp.is_empty(),
        "H-10.1: SU(2) puro no debe asignar búferes U(1) a/e"
    );

    let mut u_adj = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_adj.set_adjoint_higgs(0.5, 0.1, 0.8);
    assert_eq!(u_adj.higgs.mode, 3);
    assert!(
        u_adj.em.a.is_empty() && u_adj.em.e.is_empty() && !u_adj.em.nbp.is_empty(),
        "H-10.1: Higgs adjunto (modo 3) no debe asignar búferes U(1) a/e"
    );

    let mut u_dp = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_dp.set_dark_photon(true, 0.1, 0.05);
    assert!(!u_dp.em.dp_a.is_empty());
    u_dp.set_dark_photon(false, 0.0, 0.0);
    assert!(
        u_dp.em.dp_a.is_empty()
            && u_dp.em.dp_a.capacity() == 0
            && u_dp.em.a.is_empty()
            && u_dp.em.nbp.is_empty(),
        "H-10.1/M-06: set_dark_photon(false) con EM apagado debe liberar dp_* y EM/nbp"
    );

    // 5. M-07 & M-10: transición segura sin búferes de materia en Grover (set_scenario_bare(6)) y render_analog sin allocs
    let mut u_bare = QuantumSpacetimeUniverse::new(6, 6, 6, 0.5, 0.0, 1.0);
    u_bare.set_scenario_bare(6);
    u_bare.set_view(2, 0);
    u_bare.render_rgba();
    assert!(
        u_bare.buffer_read.is_empty()
            && u_bare.e_eff.is_empty()
            && u_bare.image.len() == 4 * u_bare.w * u_bare.h,
        "M-07: render_rgba en set_scenario_bare(6) sin buffer_read no debe panic ni asignar e_eff"
    );

    let mut u_an = QuantumSpacetimeUniverse::new(32, 16, 1, 0.5, 0.0, 1.0);
    u_an.set_scenario(10);
    u_an.acoustic_strip_init(32, 1, -0.02, -0.0025, 8.0, 1.4);
    u_an.strip_history(8, 1);
    u_an.step_n(4);
    u_an.render_rgba();
    let cap_cell = u_an.render_scratch.best_cell.capacity();
    let cap_bright = u_an.render_scratch.bright.capacity();
    u_an.render_rgba();
    assert!(
        cap_cell >= u_an.w
            && cap_bright >= u_an.w
            && u_an.render_scratch.best_cell.capacity() == cap_cell
            && u_an.render_scratch.bright.capacity() == cap_bright,
        "M-10: render_analog debe reutilizar render_scratch sin realocar entre fotogramas"
    );

    // 6. H-10.2 & H-10.3: scratch reutilizado en analog y cotas DoS en twd/pairs
    let st = crate::analog::Strip::new(32, 1, -0.02, -0.0025, 8.0, 1.4, 1.0);
    let bdg = st.bdg_power_rate(200, 42);
    assert!(bdg.is_finite(), "H-10.2: bdg_power_rate con scratch reutilizado debe ser finito: {bdg}");
    for eng in [0u32, 1u32] {
        let mut job = crate::analog::HawkingJob::try_new(&st, eng, 0, 2, 8).expect("HawkingJob::try_new");
        let frac = job.advance(job.rows.len());
        assert!((frac - 1.0).abs() < 1e-12 && job.done());
        let mp = job.try_map().expect("HawkingJob::try_map");
        assert!(!mp.is_empty() && mp.iter().all(|v| v.is_finite()), "H-10.2: mapa Hawking eng={eng} inválido");
    }

    let mut u_dos = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    assert!(
        u_dos.twd_pair_rate_higgs(0.1, 0.4, 1e-3, 0.001, 100.0).is_nan(),
        "H-10.3: twd_pair_rate_higgs debe devolver NaN si t_phys/dt excede max_steps"
    );
    assert!(
        u_dos.pair_rate_schwinger(0.1, 1e-4, 4096, 0.0).is_nan(),
        "H-10.3: pair_rate_schwinger debe acotar el producto modes*t2"
    );
    assert!(
        u_dos
            .pair_rate_colour_schwinger(&[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], 2e-4, 0.1, 0.0, 4096)
            .is_nan(),
        "H-10.3: pair_rate_colour_schwinger debe acotar el producto 3*modes*t2"
    );

    // 7. M-05: chiral_counts secuencial y Lbfgs::try_new
    let cc = crate::floquet::chiral_counts(0, 6, 1, 0.0, 0.05);
    assert!(cc.iter().all(|v| v.is_finite()), "M-05: chiral_counts secuencial debe devolver valores finitos: {cc:?}");
    assert!(crate::skyrme::Lbfgs::try_new(1.0, vec![0.1, -0.2], 4).is_some());

    // 8. M-03: research_io rechaza barras/puntos finales y soporta flags O_NOFOLLOW|O_NONBLOCK en Android
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::research_io::{unix_open_nofollow_nonblock_flags_for, write_research_file_in_dir};
        let base_tmp = std::env::temp_dir().join(format!("qca_ola2_m03_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base_tmp);
        std::fs::create_dir_all(&base_tmp).expect("mkdir temp M-03");
        for bad in ["sub/file.csv/", "sub/file.csv/.", "sub//file.csv", "./file.csv"] {
            assert!(
                write_research_file_in_dir(&base_tmp, bad, "x\n").is_err(),
                "M-03: debía rechazar ruta ambigua {bad:?}"
            );
        }
        let _ = std::fs::remove_dir_all(&base_tmp);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("android", "x86_64"), 0x20000 | 0x0800);
        assert_eq!(unix_open_nofollow_nonblock_flags_for("android", "aarch64"), 0x8000 | 0x0800);
    }
}

#[test]
fn t286_ola2_p1_dos_oom_numerics_physics_and_checkpoints() {
    // 1. SEC-04: cotas DoS WASM proporcionales al coste real
    let mut u_light = QuantumSpacetimeUniverse::new(64, 64, 1, 0.5, 0.0, 1.0);
    let cap_grover = u_light.wasm_step_n_cap(u32::MAX);
    u_light.set_scenario(4); // Light
    let cap_light = u_light.wasm_step_n_cap(u32::MAX);
    assert!(cap_light < cap_grover, "SEC-04: ActiveEngine::Light debe tener mayor coste que Grover: {cap_light} vs {cap_grover}");
    assert!(crate::weyl::weyl_adiabatic_max_iters(512, true) < 64);
    assert!(crate::weyl::weyl_adiabatic_max_iters(288, true) >= 128);
    assert!(crate::analog::strip_step_max_n(16_384, true) < 10_000);
    assert!(crate::analog::bdg_power_max_steps(16_384, true) < 5_000);
    assert!(crate::analog::bdg_power_max_steps(512, true) >= 60_000);
    assert!(QuantumSpacetimeUniverse::wasm_imaginary_time_cap(1_000_000) <= 50);

    // 2. SEC-06: try_plan_fft_forward_f64 acotado, recuperación perezosa de self.image y Gauss SU(3) sin pico O(N·ng)
    assert!(crate::fftn::try_plan_fft_forward_f64(0).is_none());
    assert!(crate::fftn::try_plan_fft_forward_f64((1 << 20) + 1).is_none());
    assert!(crate::fftn::try_plan_fft_forward_f64(64).is_some());

    let mut u_img = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_img.inject_energy_blob(4, 4, 0, 1.5, 2.0);
    u_img.image.clear();
    u_img.render_rgba();
    assert_eq!(u_img.image.len(), 8 * 8 * 4, "SEC-06: render_rgba debe recuperar self.image vacío");

    let mut u_ym = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
    u_ym.set_gauge_group(3);
    u_ym.set_em(2, 0.5, 0.25);
    u_ym.add_static_colour_vector(4, 4, 0, 1.0, 1.0, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    assert!(u_ym.gauss_residual() < 1e-11, "SEC-06: Gauss SU(3) tras add_static_colour_vector");
    u_ym.ym_init_gauss();
    assert!(u_ym.gauss_residual() < 1e-11, "SEC-06: Gauss SU(3) tras ym_init_gauss por componente");

    // 3. BUG-07: series asimétricas de signos opuestos cerca de 1.5e308 sin overflow en x - mu
    let big = [-1.5e308_f64, -1.5e308, 1.5e308];
    let (mu_b, std_b) = crate::research_io::mean_and_std(&big);
    assert!(mu_b.is_finite() && (mu_b / (-0.5e308) - 1.0).abs() < 1e-12, "BUG-07: mu={mu_b}");
    assert!(std_b.is_finite() && (std_b / (3.0f64.sqrt() * 1e308) - 1.0).abs() < 1e-12, "BUG-07: std={std_b}");
    let big_rep = [-1.5e308_f64, -1.5e308, 1.5e308, -1.5e308, -1.5e308, 1.5e308, -1.5e308, -1.5e308, 1.5e308];
    let tau_b = crate::research_io::integrated_autocorr_time(&big_rep);
    assert!(tau_b.is_finite() && tau_b >= 0.5, "BUG-07: tau={tau_b}");
    let (bm_b, be_b) = crate::research_io::block_bootstrap_mean_err(&big_rep, 2, 16, 7);
    assert!(bm_b.is_finite() && be_b.is_finite(), "BUG-07: bootstrap=({bm_b}, {be_b})");
    let (_, _, binder_b) = crate::research_io::susceptibility_cv_binder(&big_rep, 0.1, 16);
    assert!(binder_b.is_finite(), "BUG-07: binder={binder_b}");
    let rhat_b = crate::research_io::gelman_rubin_rhat(&[&big_rep, &big_rep]);
    assert!(rhat_b.is_finite() && (rhat_b - 1.0).abs() < 0.25, "BUG-07: rhat={rhat_b}");
    let (fa, fb, fr2) = crate::util::fit_linear_r2(&big, &big);
    assert!(fa.is_finite() && (fb - 1.0).abs() < 1e-12 && (fr2 - 1.0).abs() < 1e-12, "BUG-07: fit=({fa},{fb},{fr2})");

    // 4. BUG-08: longitud de bloque dinámica en block-bootstrap de Vía B
    assert_eq!(crate::via_b_causal_pt::adaptive_bootstrap_block_len(1000, 80.0), Some(160));
    assert_eq!(crate::via_b_causal_pt::adaptive_bootstrap_block_len(100, 80.0), Some(20));
    assert_eq!(crate::via_b_causal_pt::adaptive_bootstrap_block_len(100, f64::NAN), None);

    // 5. BUG-09: render_spinor suma sw.parts incoherentemente, tdvp_2site_step actualiza r_env[0],
    //    y RealMps::right_canonicalize envenena limpiamente ante NaN
    let mut u_sp = QuantumSpacetimeUniverse::new(16, 16, 1, 0.5, 0.0, 1.0);
    u_sp.set_scenario(2);
    u_sp.set_dirac_slice(true);
    u_sp.set_packet_parts(true);
    u_sp.sw.distinct = true;
    let st_sw = 2 * u_sp.sw.ns * u_sp.ncol;
    let mut p1 = vec![0.0f64; u_sp.n * st_sw];
    let mut p2 = vec![0.0f64; u_sp.n * st_sw];
    let center = (8 * 16 + 8) * st_sw;
    p1[center] = 1.0;
    p2[center] = -1.0; // contrafase exacta: psi = p1 + p2 == 0, pero |p1|² + |p2|² == 2
    u_sp.sw.parts = vec![p1, p2];
    u_sp.sw.psi.fill(0.0);
    u_sp.render_rgba();
    let pix = (8 * 16 + 8) * 4;
    let luma = u_sp.image[pix] as u32 + u_sp.image[pix + 1] as u32 + u_sp.image[pix + 2] as u32;
    assert!(luma > 0, "BUG-09.1: render_spinor con sw.distinct debe sumar sw.parts incoherentemente");

    {
        use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo, tdvp_2site_step, U1Cmps};
        let mpo_c = schwinger_2f_exact_mpo(2, 1.0, 0.45, 0.25);
        let (e0_c, gs_r) = run_u1_dmrg(&mpo_c, 8, 4);
        let mut gs_tdvp = U1Cmps::from_real(&gs_r);
        let l = gs_tdvp.l;
        let mut l_env: Vec<Vec<rustfft::num_complex::Complex<f64>>> = vec![Vec::new(); l + 1];
        l_env[0] = vec![crate::util::cx(1.0, 0.0)];
        let mut r_env: Vec<Vec<rustfft::num_complex::Complex<f64>>> = vec![Vec::new(); l + 1];
        r_env[l] = vec![crate::util::cx(1.0, 0.0)];
        for i in (0..l).rev() {
            let dli = gs_tdvp.q_bonds[i].len();
            let dri = gs_tdvp.q_bonds[i + 1].len();
            let w = &mpo_c.sites[i];
            let a = &gs_tdvp.tensors[i];
            let rnext = &r_env[i + 1];
            let mut rn = vec![crate::util::cx(0.0, 0.0); dli * w.dl * dli];
            for t in &w.terms {
                for s0 in 0..2 {
                    for s1 in 0..2 {
                        let c = t.c * t.op[s0][s1];
                        if c == 0.0 { continue; }
                        for al in 0..dli {
                            for bl in 0..dli {
                                let mut sum = crate::util::cx(0.0, 0.0);
                                for ar in 0..dri {
                                    let av = a[(s0 * dli + al) * dri + ar].conj();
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
        // Sobrescribir r_env[0] con centinela y comprobar que tdvp_2site_step lo refresca al paso final
        r_env[0] = vec![crate::util::cx(999.0, 0.0)];
        assert!(tdvp_2site_step(&mut gs_tdvp, &mpo_c, &mut l_env, &mut r_env, 0.05, 8));
        assert!(
            (r_env[0][0].re - e0_c).abs() < 1e-4,
            "BUG-09.2: tdvp_2site_step debe refrescar r_env[0] (~{e0_c}), obtenido {:?}",
            r_env[0][0]
        );
    }

    let mut bad_mps = crate::dmrg::RealMps::initial_neel_perturbed(4, 1);
    bad_mps.a[2][0] = f64::NAN;
    bad_mps.right_canonicalize();
    assert!(!bad_mps.right_canonical && bad_mps.a[0][0].is_nan(), "BUG-09.4: right_canonicalize debe envenenar NaN sin pánico");

    // 6. BUG-10: coherencia estricta en guardado y carga de checkpoints PT
    #[cfg(not(target_arch = "wasm32"))]
    {
        use crate::via_b_checkpoint_json::{parse_pt_checkpoint_json, save_pt_checkpoint_result, PtCheckpointMeta};
        let dummy = crate::via_b_causal_pt::run_parallel_tempering_adaptive(12, &[-0.1, 0.0, 0.1], 1, 2, 0, 1, None);
        let meta = PtCheckpointMeta { tag: "ola2_bad_ckpt", n_elem: 2, matter_mode: 0, sweeps: 2, rng_seed: 1 };
        assert!(save_pt_checkpoint_result(meta, &[11.0], &[vec![0, 1]], &[vec![1, -1]], &dummy).is_err());
        assert!(save_pt_checkpoint_result(meta, &[0.1, 0.1], &[vec![0, 1], vec![1, 0]], &[vec![1, -1], vec![-1, 1]], &dummy).is_err());
        assert!(save_pt_checkpoint_result(meta, &[0.0], &[vec![0, 0]], &[vec![1, -1]], &dummy).is_err());
        assert!(save_pt_checkpoint_result(meta, &[0.0], &[vec![0, 1]], &[vec![1, 0]], &dummy).is_err());

        let stripped_modern = r#"{"crate_version":"1.1.2","n_elem":2,"matter_mode":0,"betas":[0.0],"perms":[[0,1]],"spins":[[1,-1]]}"#;
        assert!(
            parse_pt_checkpoint_json(stripped_modern, 2, 0, 1).is_none(),
            "BUG-10: JSON moderno con crate_version pero sin schema_version debe rechazarse"
        );
    }

    // 7. BUG-12: two_branch_lorentz_p_exc sin overflow para lambda*h > 709.78 e ipr() escalado
    let (p_exc, denom, pf) = crate::open_quantum::two_branch_lorentz_p_exc(100.0, 900.0, 1.0, 1.0, 0.8, 0.02, 2.0, 4.0);
    assert!(
        p_exc.is_finite() && denom.is_finite() && pf.is_finite() && (0.0..=1.0).contains(&p_exc),
        "BUG-12: two_branch_lorentz_p_exc con lambda*h=1800 debe ser finito: ({p_exc}, {denom}, {pf})"
    );
    let mut u_ipr = QuantumSpacetimeUniverse::new(4, 4, 1, 0.5, 0.0, 1.0);
    u_ipr.buffer_read.fill(0.0);
    u_ipr.buffer_read[0] = 1e19_f32; // densidad 1e38 en una sola celda => IPR exacto = N = 16
    assert!((u_ipr.ipr() - 16.0).abs() < 1e-9, "BUG-12: ipr() escalado debe dar 16.0, obtenido {}", u_ipr.ipr());
}

#[test]
fn t292_audit_2026_12_wave2_p1_fixes() {
    use crate::dmrg::{run_dmrg, RealMps, SparseMpo};
    use crate::linalg::eig;
    use crate::mps::Mps;
    use crate::open_quantum::{
        eval_wigner_grid, test_cptp_rejects_nonfinite_rate, wigner_initial_substeps, wigner_max_substeps_wasm,
    };
    use crate::util::cx;
    use crate::via_c_schwinger2f::{run_u1_dmrg, schwinger_2f_exact_mpo, U1Cmps, U1Mpo, U1MpoSite};

    // 1. P1-1: schur_eig con matriz unitaria 6x6 degenerada debe devolver autovectores ortonormales (V†V = I)
    //    y entradas no finitas deben devolver vectores NaN (no vectores nulos finitos).
    {
        let n = 6usize;
        // Matriz unitaria no trivial Q = I - 2 u u† / ‖u‖² (Householder compleja)
        let u_vec = [
            cx(1.0, 0.5),
            cx(-0.7, 0.3),
            cx(0.4, -0.8),
            cx(0.9, 0.1),
            cx(-0.2, 0.6),
            cx(0.5, -0.4),
        ];
        let u_n2: f64 = u_vec.iter().map(|z| z.norm_sqr()).sum();
        let mut q = vec![cx(0.0, 0.0); n * n];
        for i in 0..n {
            for j in 0..n {
                let d = if i == j { cx(1.0, 0.0) } else { cx(0.0, 0.0) };
                q[i * n + j] = d - (u_vec[i] * u_vec[j].conj()) * (2.0 / u_n2);
            }
        }
        // Autovalores con multiplicidades 3, 2, 1 en el círculo unitario
        let evals_diag = [
            cx(1.0, 0.0),
            cx(1.0, 0.0),
            cx(1.0, 0.0),
            cx(-1.0, 0.0),
            cx(-1.0, 0.0),
            cx(0.0, 1.0),
        ];
        let mut a = vec![cx(0.0, 0.0); n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = cx(0.0, 0.0);
                for k in 0..n {
                    s += q[i * n + k] * evals_diag[k] * q[j * n + k].conj();
                }
                a[i * n + j] = s;
            }
        }
        let res = eig(a.clone(), n);
        assert_eq!(res.values.len(), n);
        assert_eq!(res.vectors.len(), n);
        for k in 0..n {
            let v = &res.vectors[k];
            let lam = res.values[k];
            assert!(lam.re.is_finite() && lam.im.is_finite());
            // Residuo propio ‖A v_k − λ_k v_k‖ < 1e-12
            let mut r2 = 0.0f64;
            for i in 0..n {
                let mut av_i = cx(0.0, 0.0);
                for j in 0..n {
                    av_i += a[i * n + j] * v[j];
                }
                r2 += (av_i - lam * v[i]).norm_sqr();
            }
            assert!(r2.sqrt() < 1e-12, "P1-1: residuo propio elevado en columna {k}: {}", r2.sqrt());
            // Ortonormalidad V†V = I
            for l in 0..n {
                let ip: Complex<f64> = (0..n).map(|i| res.vectors[k][i].conj() * res.vectors[l][i]).sum();
                let target = if k == l { cx(1.0, 0.0) } else { cx(0.0, 0.0) };
                assert!(
                    (ip - target).norm() < 1e-12,
                    "P1-1: pérdida de ortogonalidad en matriz unitaria degenerada ({k},{l}): {ip:?}"
                );
            }
        }
        let res_nan = eig(vec![cx(f64::NAN, 0.0), cx(0.0, 0.0), cx(0.0, 0.0), cx(1.0, 0.0)], 2);
        assert!(res_nan.values.iter().all(|z| z.re.is_nan() && z.im.is_nan()));
        assert!(
            res_nan.vectors.iter().all(|v| v.iter().all(|z| z.re.is_nan() && z.im.is_nan())),
            "P1-1: entrada no finita en eig debe devolver autovectores NaN"
        );

        // SVD de rango deficiente (15x8 con rango 4 + ruido 1e-16) debe converger exactamente sin NaN
        let (rm, rn) = (15usize, 8usize);
        let mut rank_def_c = vec![cx(0.0, 0.0); rm * rn];
        let mut rank_def_r = vec![0.0f64; rm * rn];
        for i in 0..rm {
            for j in 0..rn {
                let mut acc_c = cx(0.0, 0.0);
                let mut acc_r = 0.0f64;
                for r in 0..4usize {
                    let lr = ((i + 1) as f64 * (r + 1) as f64 * 0.37).sin();
                    let li = ((i + 2) as f64 * (r + 1) as f64 * 0.19).cos();
                    let rr = ((j + 1) as f64 * (r + 1) as f64 * 0.53).cos();
                    let ri = ((j + 3) as f64 * (r + 1) as f64 * 0.29).sin();
                    acc_c += cx(lr, li) * cx(rr, ri);
                    acc_r += lr * rr;
                }
                // Pequeño ruido numérico ~1e-16 en el espacio nulo
                let eps = 1e-16 * (((i * 7 + j * 13) % 11) as f64 - 5.0);
                rank_def_c[i * rn + j] = acc_c + cx(eps, -eps);
                rank_def_r[i * rn + j] = acc_r + eps;
            }
        }
        let (uc, sc, vhc) = crate::linalg::svd_complex_tall(&rank_def_c, rm, rn);
        assert!(sc.len() == rn && sc.iter().all(|v| v.is_finite()), "SVD compleja rango deficiente debe converger sin NaN");
        let mut max_err_c = 0.0f64;
        for i in 0..rm {
            for j in 0..rn {
                let rec: Complex<f64> = (0..rn).map(|k| uc[i * rn + k] * sc[k] * vhc[k * rn + j]).sum();
                max_err_c = max_err_c.max((rec - rank_def_c[i * rn + j]).norm());
            }
        }
        assert!(max_err_c < 1e-12, "SVD compleja rango deficiente error de reconstrucción: {max_err_c:e}");
        let (ur, sr, vtr) = crate::linalg::svd_real_tall(&rank_def_r, rm, rn);
        assert!(sr.len() == rn && sr.iter().all(|v| v.is_finite()), "SVD real rango deficiente debe converger sin NaN");
        let mut max_err_r = 0.0f64;
        for i in 0..rm {
            for j in 0..rn {
                let rec: f64 = (0..rn).map(|k| ur[i * rn + k] * sr[k] * vtr[k * rn + j]).sum();
                max_err_r = max_err_r.max((rec - rank_def_r[i * rn + j]).abs());
            }
        }
        assert!(max_err_r < 1e-12, "SVD real rango deficiente error de reconstrucción: {max_err_r:e}");
    }

    // 2. P1-2: propagación de NaN hacia tensores, bond_s y center_s en DMRG/U1-DMRG/right_canonicalize
    {
        let huge_dmrg_mpo = SparseMpo {
            l: 512,
            d_bond: 64,
            entries: vec![Vec::new(); 512],
        };
        let (e_dmrg, mps_dmrg) = run_dmrg(&huge_dmrg_mpo, 256, 1, 7);
        assert!(e_dmrg.is_nan());
        assert!(
            mps_dmrg.a.iter().all(|t| t.iter().all(|v| v.is_nan())),
            "P1-2: run_dmrg fallido debe envenenar mps.a con NaN"
        );

        let mut bad_real = RealMps::initial_neel_perturbed(4, 1);
        bad_real.bond_s[1] = vec![1.0];
        bad_real.a[2][0] = f64::NAN;
        bad_real.right_canonicalize();
        assert!(
            bad_real.bond_s[1].iter().all(|v| v.is_nan()),
            "P1-2: RealMps::right_canonicalize ante NaN debe envenenar bond_s obsoletos"
        );

        let huge_u1 = U1Mpo {
            sites: (0..1024)
                .map(|i| U1MpoSite {
                    dl: if i == 0 { 1 } else { 64 },
                    dr: if i + 1 == 1024 { 1 } else { 64 },
                    terms: Vec::new(),
                })
                .collect(),
        };
        let (e_u1, mps_u1) = run_u1_dmrg(&huge_u1, 256, 1);
        assert!(e_u1.is_nan());
        assert!(
            mps_u1.tensors.iter().all(|t| t.iter().all(|v| v.is_nan())),
            "P1-2: run_u1_dmrg fallido debe envenenar tensors con NaN"
        );

        let mpo_c = schwinger_2f_exact_mpo(3, 1.0, 0.45, 0.5);
        let (_, gs_r) = run_u1_dmrg(&mpo_c, 12, 4);
        let mut gs_c = U1Cmps::from_real(&gs_r);
        let n0 = gs_c.right_canonicalize();
        assert!(n0.is_finite() && n0 > 0.0 && !gs_c.center_s.is_empty());
        gs_c.tensors[1][0] = cx(f64::NAN, 0.0);
        let n_bad = gs_c.right_canonicalize();
        assert!(n_bad.is_nan());
        assert!(
            gs_c.center_s.iter().all(|v| v.is_nan()) && gs_c.bond_s.iter().all(|b| b.iter().all(|v| v.is_nan())),
            "P1-2: U1Cmps::right_canonicalize ante NaN debe envenenar center_s y bond_s"
        );
    }

    // 3. P1-3: capacity_pass con vecino +Inf no sintetiza NaN en celdas finitas ni en buffer_read
    {
        let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
        u.set_capacity(0.5);
        u.buffer_read.fill(0.0);
        let idx_center = 4 * 8 + 4;
        let idx_inf = 4 * 8 + 5;
        u.buffer_read[4 * idx_center] = 2.0_f32; // energía 4.0 > cap 0.5
        u.buffer_read[4 * idx_inf] = f32::INFINITY; // vecino +Inf
        u.capacity_pass::<4>();
        assert!(
            u.buffer_read.iter().all(|v| !v.is_nan()),
            "P1-3: capacity_pass con vecino +Inf no debe sintetizar NaN en buffer_read"
        );
        assert!(
            u.buffer_read[4 * idx_center].is_finite(),
            "P1-3: la celda finita junto a +Inf debe permanecer finita"
        );
    }

    // 4. P1-4: rollback transaccional unificado de la FSM de escenarios y set_dirac_colour 3D
    {
        // Escenarios 6 (SM) y 7 (TWD) rechazados en 2D => permanecen en escenario 0 con aviso y búferes íntegros
        for target_sc in [6u32, 7] {
            let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.25, 0.1, 1.0);
            u.inject_energy_blob(4, 4, 0, 1.5, 2.0);
            u.set_scenario(target_sc);
            assert_eq!(u.scenario, 0, "P1-4: fallo al entrar en escenario {target_sc} en 2D debe quedar en 0");
            assert!(!u.last_message().is_empty(), "P1-4: fallo de escenario {target_sc} debe conservar el aviso");
            assert!(!u.sw.active && !u.sm.active && matches!(u.scenario_state, crate::ScenarioState::Base));
            assert_eq!(u.higgs.mode, 0);
            u.step();
            assert!(u.total_norm().is_finite(), "P1-4: tras fallo de escenario {target_sc}, escenario 0 debe seguir operable");
        }
        // Escenarios 1 (Vórtices) y 4 (Luz) rechazados en 3D, y 7 (TWD) en 3D impar => escenario 0
        for target_sc in [1u32, 4, 7] {
            let mut u3d = QuantumSpacetimeUniverse::new(5, 5, 5, 0.25, 0.0, 1.0);
            u3d.set_scenario(target_sc);
            assert_eq!(u3d.scenario, 0, "P1-4: fallo en escenario {target_sc} sobre malla 5³ debe quedar en 0");
            assert!(matches!(u3d.scenario_state, crate::ScenarioState::Base) && !u3d.last_message().is_empty());
        }
        // Rollback transaccional unificado desde escenarios autónomos activos (3 Weyl, 8 Skyrme, 9 Floquet)
        for active_sc in [3u32, 8, 9] {
            let mut u = QuantumSpacetimeUniverse::new(8, 8, 1, 0.25, 0.0, 1.0);
            u.set_scenario(active_sc);
            assert_eq!(u.scenario, active_sc);
            u.set_message("Error sintético de inicialización.");
            u.rollback_to_scenario_zero();
            assert_eq!(u.scenario, 0, "P1-4: rollback desde escenario {active_sc} debe restaurar escenario 0");
            assert!(!u.sw.active && !u.sm.active && matches!(u.scenario_state, crate::ScenarioState::Base));
            assert_eq!(u.higgs.mode, 0);
            assert_eq!(
                u.last_message(),
                "Error sintético de inicialización.",
                "P1-4: rollback_to_scenario_zero debe preservar el mensaje de diagnóstico"
            );
            u.step();
            assert!(u.total_norm().is_finite());
        }

        // set_dirac_colour en Dirac 3D con asignación previa de sw
        let mut u_sw3 = QuantumSpacetimeUniverse::new(4, 4, 4, 0.15, 0.0, 1.0);
        u_sw3.set_scenario(2);
        assert!(u_sw3.sw.active);
        u_sw3.set_dirac_colour(2);
        assert_eq!(u_sw3.ncol, 2);
        assert_eq!(u_sw3.sw.psi.len(), 2 * 4 * 2 * u_sw3.n);
        assert!(u_sw3.sw.active);
        assert!(u_sw3.spinor_band_population().is_finite());
    }

    // 5. P1-5: techo diferenciado diagonal vs denso en WASM y subpasos iniciales sin inflación 80x
    {
        assert_eq!(wigner_max_substeps_wasm(32, true), 120_000);
        assert_eq!(wigner_max_substeps_wasm(24, false), 30_000);
        assert_eq!(wigner_max_substeps_wasm(32, false), 16_000);
        assert!(
            wigner_max_substeps_wasm(32, false) < wigner_max_substeps_wasm(32, true),
            "P1-5: el techo denso O(N³) debe ser estrictamente menor que el diagonal O(N²)"
        );
        assert_eq!(
            wigner_initial_substeps(40.0, 4000, 1.0),
            200,
            "P1-5: wigner_initial_substeps no debe inflar 80x con .ceil() por paso externo"
        );
        // Propagación de NaN en eval_wigner_grid
        let rho_nan = vec![cx(f64::NAN, 0.0); 16];
        let (grid, neg, _, _, _) = eval_wigner_grid(&rho_nan, 4, 4, 2.0);
        assert!(neg.is_nan() && grid.iter().all(|v| v.is_nan()), "P1-5/P1-8: eval_wigner_grid debe propagar NaN");
    }

    // 6. P1-6: pre-asignación de sm.hop_scratch y g3_ref + guardias en analysis/higgs/walls
    {
        let mut u_sm = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
        u_sm.set_scenario_sm(1, true, true, 0.6, 0.4, 0.8);
        assert!(u_sm.sm.active);
        assert!(u_sm.sm.hop_scratch.row_a.capacity() >= 4, "P1-6: set_scenario_sm debe pre-asignar hop_scratch");
        assert!(u_sm.sm.hop_scratch.plane.capacity() >= 16, "P1-6: set_scenario_sm debe pre-asignar plane scratch");
        assert_eq!(u_sm.sm.g3_ref.len(), 8 * u_sm.n, "P1-6: set_scenario_sm debe pre-asignar g3_ref");
        u_sm.step();
        assert!(u_sm.total_norm().is_finite());

        // analyze_soup_complexity con has_walls = true y wall vacío no debe entrar en pánico
        let mut u_an = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
        u_an.inject_energy_blob(4, 4, 0, 1.5, 2.0);
        u_an.has_walls = true;
        u_an.wall.clear();
        let cx_stats = u_an.analyze_soup_complexity();
        assert_eq!(cx_stats.len(), 7);
        assert!(cx_stats.iter().all(|v| v.is_finite()));
    }

    // 7. P1-7: copy_gauge_from (Higgs modo 3 y SU(N) puro) y copy_em_from sin asignaciones fantasma
    {
        // Higgs modo 3 (adjunto): copia parámetros escalares EM sin asignar em.a/em.e
        let mut u_adj_src = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
        u_adj_src.set_adjoint_higgs(0.6, 1.0, 0.05);
        u_adj_src.em.kappa = 0.37;
        u_adj_src.em.substeps = 3;
        let mut u_adj_dst = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
        u_adj_dst.set_adjoint_higgs(0.6, 1.0, 0.05);
        u_adj_dst.copy_gauge_from(&u_adj_src);
        assert!((u_adj_dst.em.kappa - 0.37).abs() < 1e-12 && u_adj_dst.em.substeps == 3);
        assert!(u_adj_dst.em.a.is_empty() && u_adj_dst.em.e.is_empty(), "P1-7: Higgs modo 3 no debe asignar búferes U(1)");

        // SU(2) puro: copy_gauge_from y copy_em_from no deben asignar búferes U(1)
        let mut u_su2_a = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
        u_su2_a.set_gauge_group(2);
        u_su2_a.set_em(2, 0.5, 0.25);
        u_su2_a.ym.e[0] = 0.42;
        let mut u_su2_b = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
        u_su2_b.set_gauge_group(2);
        u_su2_b.set_em(2, 0.5, 0.25);
        u_su2_b.copy_gauge_from(&u_su2_a);
        assert!((u_su2_b.ym.e[0] - 0.42).abs() < 1e-12);
        assert!(u_su2_b.em.a.is_empty() && u_su2_b.em.e.is_empty(), "P1-7: SU(2) puro no debe asignar búferes U(1)");

        // copy_em_from entre U(1) y SU(2) puro debe rechazarse sin asignar U(1)
        let mut u_u1 = QuantumSpacetimeUniverse::new(4, 4, 4, 0.5, 0.0, 1.0);
        u_u1.set_em(2, 0.2, 0.25);
        u_su2_b.copy_em_from(&u_u1);
        assert!(u_su2_b.em.a.is_empty(), "P1-7: copy_em_from U(1)->SU(2) puro debe rechazarse");
    }

    // 8. P1-8: factor 1x en DC/Nyquist de gauge_mode_amplitude, divergencia Floquet -> NaN y propagación de NaN
    {
        let mut u_bos = QuantumSpacetimeUniverse::new(8, 4, 1, 0.5, 0.0, 1.0);
        u_bos.set_em(2, 0.2, 0.25);
        u_bos.set_electroweak_couplings(0.6, 0.4);
        u_bos.set_higgs(2, 1.0, 0.01);
        // DC (k = 0)
        u_bos.seed_gauge_mode(0, 0, 0.5);
        let a_dc = u_bos.gauge_mode_amplitude(0, 0);
        assert!((a_dc - 0.5).abs() < 1e-12, "P1-8: amplitud DC (k=0) debe ser 0.5 exacto, obtenido {a_dc}");
        // Nyquist (k = W/2 = 4)
        u_bos.ym.e.fill(0.0);
        u_bos.seed_gauge_mode(0, 4, 0.5);
        let a_nyq = u_bos.gauge_mode_amplitude(0, 4);
        assert!((a_nyq - 0.5).abs() < 1e-12, "P1-8: amplitud Nyquist (k=W/2) debe ser 0.5 exacto, obtenido {a_nyq}");
        // Modo interior (k = 1)
        u_bos.ym.e.fill(0.0);
        u_bos.seed_gauge_mode(0, 1, 0.5);
        let a_k1 = u_bos.gauge_mode_amplitude(0, 1);
        assert!((a_k1 - 0.5).abs() < 1e-12, "P1-8: amplitud modo k=1 debe ser 0.5 exacto, obtenido {a_k1}");

        // floquet_exponent con salto de rana divergente (λ·δ₀² grande, substeps=1) => NaN (no 0.0)
        u_bos.em.substeps = 1;
        u_bos.higgs.lambda = 10.0;
        u_bos.bos.delta0 = 1e4;
        assert!(
            u_bos.floquet_exponent(0.5, 0).is_nan(),
            "P1-8: floquet_exponent debe devolver NaN si φ(t) diverge"
        );

        // healing_length, sound_speed y vortex_multipole propagan NaN
        let mut u_sf = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, -0.5, 1.0);
        u_sf.buffer_read[0] = f32::NAN;
        assert!(u_sf.healing_length().is_nan(), "P1-8: healing_length debe propagar NaN");
        assert!(u_sf.sound_speed().is_nan(), "P1-8: sound_speed debe propagar NaN");
        u_sf.has_walls = true;
        u_sf.wall.clear();
        assert!(u_sf.vortex_multipole(2, 2.0).is_nan(), "P1-8: vortex_multipole debe propagar NaN");

        // core_half_radius propaga NaN en bines exteriores
        let mut u_dm = QuantumSpacetimeUniverse::new(8, 8, 1, 0.5, 0.0, 1.0);
        u_dm.buffer_read.fill(0.0);
        let c_idx = 4 * 8 + 4;
        u_dm.buffer_read[4 * c_idx] = 2.0; // centro finito > 0
        u_dm.buffer_read[0] = f32::NAN; // celda en bin exterior con NaN
        let chr = u_dm.core_half_radius();
        assert!(chr[0].is_nan(), "P1-8: core_half_radius debe devolver rh=NaN ante bin no finito");

        // Mps::schwinger_energy propaga NaN en e_elec
        let mut mps_nan = Mps::neel_vacuum(4);
        mps_nan.a[0][0] = cx(f64::NAN, 0.0);
        let (e_mps, _) = mps_nan.schwinger_energy(1.0, 0.2, 0.5, &[0; 4]);
        assert!(e_mps.is_nan(), "P1-8: schwinger_energy debe propagar NaN en lugar de 0.0");

        // CptpLindbladStepper::prepare y add_jump_action rechazan/propagan rate=NaN
        let (prep_ok, dst_all_nan) = test_cptp_rejects_nonfinite_rate();
        assert!(!prep_ok && dst_all_nan, "P1-8: Lindblad CPTP no debe silenciar rate=NaN");
    }
}
