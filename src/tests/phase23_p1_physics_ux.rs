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
fn t215_analog_gaussian_invariants_nan_and_high_squeezing() {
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
    let mut u = QuantumSpacetimeUniverse::new(16, 16, 16, 0.5, 0.5, 1.0);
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
