//! Fase 18 — Infraestructura común de investigación reproducible:
//! - Estadística rigurosa de series temporales de Monte Carlo: tiempo de autocorrelación integrado
//!   (ventana automática de Madras–Sokal), *block bootstrap* móvil, susceptibilidad / calor específico
//!   y cumulante de Binder.
//! - Exportación reproducible y atómica (solo destino nativo) a CSV y JSON en `datos_investigacion/`
//!   con protección contra *path traversal*, enlaces simbólicos y nombres reservados de Windows.

use crate::rng::SplitMix64;

/// Versión del esquema de exportación JSON/CSV en `datos_investigacion/`.
#[cfg(not(target_arch = "wasm32"))]
pub const RESEARCH_SCHEMA_VERSION: &str = "1.1";

/// Commit Git corto capturado en tiempo de compilación (`build.rs`), o `"unknown"`.
#[cfg(not(target_arch = "wasm32"))]
pub fn build_git_sha() -> &'static str {
    option_env!("QCA_GIT_SHA").unwrap_or("unknown")
}

/// Versión del compilador `rustc` capturada en tiempo de compilación (`build.rs`), o `"unknown"`.
#[cfg(not(target_arch = "wasm32"))]
pub fn build_rustc_version() -> &'static str {
    option_env!("QCA_RUSTC_VERSION").unwrap_or("unknown")
}

/// Campos JSON de proveniencia (con sangría de 2 espacios y coma final) para insertar al inicio de cada resumen/checkpoint.
#[cfg(not(target_arch = "wasm32"))]
pub fn build_provenance_json_fields() -> String {
    format!(
        "  \"schema_version\": {},\n  \"crate_version\": {},\n  \"git_sha\": {},\n  \"rustc_version\": {},\n",
        escape_json_str(RESEARCH_SCHEMA_VERSION),
        escape_json_str(env!("CARGO_PKG_VERSION")),
        escape_json_str(build_git_sha()),
        escape_json_str(build_rustc_version()),
    )
}

/// Devuelve una potencia exacta de 2 cercana a `abs_max` (o `2^-1022` para subnormales) de modo que
/// dividir `x / scale` desplaza únicamente el exponente IEEE-754 sin error de redondeo en mantisa
/// y garantiza `u_i = x_i / scale ∈ [-2, 2]` (inmune a overflow en `x - mu` cerca de `±1.7e308`).
#[inline]
fn exact_pow2_scale(abs_max: f64) -> f64 {
    let bits = abs_max.to_bits() & 0x7ff0_0000_0000_0000;
    if bits == 0 {
        f64::MIN_POSITIVE
    } else {
        f64::from_bits(bits)
    }
}

/// Resultado del centrado compensado en dos pasadas invariante a escala, expresado en coordenadas
/// normalizadas `u_i = x_i / scale` (`scale` potencia exacta de 2) para eliminar overflow en `x - μ`.
enum ScaledCenter {
    NonFinite,
    Constant(f64),
    Valid {
        scale: f64,
        mu_s: f64,
        dev_s: f64,
        mu: f64,
    },
}

/// Calcula media compensada en dos pasadas y desviación máxima `dev_s = max |x/scale − mu_s|` sin
/// overflow en `~1.7e308` (incluso en series asimétricas de signo opuesto) ni pérdida en subnormales.
fn compensated_mean_and_scale(xs: &[f64], treat_eps_as_const: bool) -> ScaledCenter {
    let n = xs.len();
    if n == 0 {
        return ScaledCenter::Constant(0.0);
    }
    if xs.iter().any(|x| !x.is_finite()) {
        return ScaledCenter::NonFinite;
    }
    if n == 1 || xs.iter().all(|&x| x == xs[0]) {
        return ScaledCenter::Constant(xs[0]);
    }
    let abs_max = xs.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
    if !abs_max.is_finite() {
        return ScaledCenter::NonFinite;
    }
    if abs_max == 0.0 {
        return ScaledCenter::Constant(0.0);
    }
    let scale = exact_pow2_scale(abs_max);
    let nf = n as f64;
    let mu0_s = xs.iter().map(|&x| x / scale).sum::<f64>() / nf;
    if !mu0_s.is_finite() {
        return ScaledCenter::NonFinite;
    }
    let mu_s = mu0_s + xs.iter().map(|&x| (x / scale) - mu0_s).sum::<f64>() / nf;
    if !mu_s.is_finite() {
        return ScaledCenter::NonFinite;
    }
    let dev_s = xs.iter().fold(0.0f64, |acc, &x| acc.max(((x / scale) - mu_s).abs()));
    if !dev_s.is_finite() {
        return ScaledCenter::NonFinite;
    }
    let mu = mu_s * scale;
    if !mu.is_finite() {
        return ScaledCenter::NonFinite;
    }
    if dev_s == 0.0 || (treat_eps_as_const && dev_s <= 4.0 * f64::EPSILON * (abs_max / scale)) {
        return ScaledCenter::Constant(mu);
    }
    ScaledCenter::Valid { scale, mu_s, dev_s, mu }
}

/// Media y desviación estándar muestral (con denominador `n - 1`), resistente a overflow en `~1e308`.
///
/// ```
/// let (mu, std) = qca_spacetime_lab::research_io::mean_and_std(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
/// assert!((mu - 5.0).abs() < 1e-12);
/// assert!((std - (32.0_f64 / 7.0).sqrt()).abs() < 1e-12);
/// ```
pub fn mean_and_std(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let (scale, mu_s, dev_s, mu) = match compensated_mean_and_scale(xs, false) {
        ScaledCenter::NonFinite => return (f64::NAN, f64::NAN),
        ScaledCenter::Constant(m) => return (m, 0.0),
        ScaledCenter::Valid { scale, mu_s, dev_s, mu } => (scale, mu_s, dev_s, mu),
    };
    if xs.len() <= 1 {
        return (mu, 0.0);
    }
    let denom = (xs.len() as f64 - 1.0).max(1.0);
    let var_s = xs
        .iter()
        .map(|&x| {
            let d = ((x / scale) - mu_s) / dev_s;
            d * d
        })
        .sum::<f64>()
        / denom;
    (mu, (var_s.max(0.0).sqrt() * dev_s) * scale)
}

/// Media y error estándar de la media (`std / √n`).
pub fn mean_and_sem(xs: &[f64]) -> (f64, f64) {
    if xs.is_empty() {
        return (0.0, 0.0);
    }
    let (mu, std) = mean_and_std(xs);
    (mu, std / (xs.len() as f64).sqrt())
}

/// Tiempo de autocorrelación integrado τ_int = ½ + Σ_{t=1}^W ρ(t) mediante ventana automática
/// de Madras–Sokal (corta cuando t ≥ 6·τ_int o ρ(t) ≤ 0, hasta `n / 3`).
/// Usa FFT con relleno de ceros O(n log n) para series largas (`n >= 256`) y suma directa para series cortas.
pub fn integrated_autocorr_time(xs: &[f64]) -> f64 {
    let n = xs.len();
    if n < 8 {
        return 0.5;
    }
    let (scale, mu_s, dev_s) = match compensated_mean_and_scale(xs, true) {
        ScaledCenter::NonFinite => return f64::NAN,
        ScaledCenter::Constant(_) => return 0.5,
        ScaledCenter::Valid { scale, mu_s, dev_s, .. } => (scale, mu_s, dev_s),
    };
    let c0: f64 = xs
        .iter()
        .map(|&x| {
            let d = ((x / scale) - mu_s) / dev_s;
            d * d
        })
        .sum::<f64>()
        / n as f64;
    if !c0.is_finite() {
        return f64::NAN;
    }
    if c0 <= 1e-28 {
        return 0.5;
    }
    let max_lag = n / 3;
    let mut tau = 0.5;
    let mut used_fft = false;
    if n >= 256 {
        if let Some(n_fft) = n.checked_mul(2).and_then(usize::checked_next_power_of_two) {
            if let (Some(fwd), Some(inv)) = (
                crate::fftn::try_plan_fft_forward_f64(n_fft),
                crate::fftn::try_plan_fft_inverse_f64(n_fft),
            ) {
                let sc_len = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
                if let (Some(mut buf), Some(mut scratch)) = (
                    crate::util::try_alloc_vec(n_fft, rustfft::num_complex::Complex::new(0.0f64, 0.0)),
                    crate::util::try_alloc_vec(sc_len, rustfft::num_complex::Complex::new(0.0f64, 0.0)),
                ) {
                    for (i, &x) in xs.iter().enumerate() {
                        buf[i].re = ((x / scale) - mu_s) / dev_s;
                    }
                    fwd.process_with_scratch(&mut buf, &mut scratch);
                    for v in &mut buf {
                        *v = rustfft::num_complex::Complex::new(v.norm_sqr(), 0.0);
                    }
                    inv.process_with_scratch(&mut buf, &mut scratch);
                    let inv_nfft = 1.0 / n_fft as f64;
                    for (lag, bin) in buf.iter().enumerate().take(max_lag + 1).skip(1) {
                        let cnt = n - lag;
                        let num = bin.re * inv_nfft;
                        let rho = (num / cnt as f64) / c0;
                        if !rho.is_finite() {
                            return f64::NAN;
                        }
                        if rho <= 0.0 {
                            break;
                        }
                        tau += rho;
                        if (lag as f64) >= 6.0 * tau {
                            break;
                        }
                    }
                    used_fft = true;
                }
            }
        }
    }
    if !used_fft {
        for lag in 1..=max_lag {
            let mut num = 0.0;
            let cnt = n - lag;
            for i in 0..cnt {
                num += (((xs[i] / scale) - mu_s) / dev_s) * (((xs[i + lag] / scale) - mu_s) / dev_s);
            }
            let rho = (num / cnt as f64) / c0;
            if !rho.is_finite() {
                return f64::NAN;
            }
            if rho <= 0.0 {
                break;
            }
            tau += rho;
            if (lag as f64) >= 6.0 * tau {
                break;
            }
        }
    }
    tau.max(0.5)
}

/// *Moving-block bootstrap* para media e incertidumbre robusta ante autocorrelación temporal.
/// Rechaza series no finitas devolviendo `(NaN, NaN)` y usa sumas prefijas centradas en O(n + n_boot·n/b).
pub fn block_bootstrap_mean_err(xs: &[f64], block_len: usize, n_boot: usize, seed: u64) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    if !xs.iter().all(|v| v.is_finite()) {
        return (f64::NAN, f64::NAN);
    }
    let (scale, mu_s, dev_s, mu) = match compensated_mean_and_scale(xs, false) {
        ScaledCenter::NonFinite => return (f64::NAN, f64::NAN),
        ScaledCenter::Constant(m) => return (m, 0.0),
        ScaledCenter::Valid { scale, mu_s, dev_s, mu } => (scale, mu_s, dev_s, mu),
    };
    if n < 4 || n_boot < 2 {
        let (_, s) = mean_and_std(xs);
        return (mu, s / (n.max(1) as f64).sqrt());
    }
    let b = block_len.clamp(1, (n / 2).max(1));
    let n_blocks = n.div_ceil(b);
    let max_start = n - b + 1;
    // Sumas prefijas centradas en `mu_s` y normalizadas por `dev_s`: eliminan cancelación y overflow en ~1.7e308.
    let Some(mut prefix) = crate::util::try_alloc_vec(n + 1, 0.0f64) else {
        return (mu, f64::NAN);
    };
    let mut run = 0.0f64;
    for (i, &x) in xs.iter().enumerate() {
        run += ((x / scale) - mu_s) / dev_s;
        prefix[i + 1] = run;
    }
    let mut rng = SplitMix64::new(seed ^ 0xB007_574A);
    // Varianza en línea de Welford en memoria O(1) sobre desplazamientos adimensionales respecto a μ.
    let mut w_mean = 0.0f64;
    let mut w_m2 = 0.0f64;
    let inv_n = 1.0 / n as f64;
    for b_idx in 0..n_boot {
        let mut acc = 0.0f64;
        let mut taken = 0usize;
        for _ in 0..n_blocks {
            let st = rng.next_usize_bounded(max_start);
            let len = b.min(n - taken);
            acc += prefix[st + len] - prefix[st];
            taken += len;
        }
        let sample = acc * inv_n;
        let delta = sample - w_mean;
        w_mean += delta / (b_idx + 1) as f64;
        let delta2 = sample - w_mean;
        w_m2 += delta * delta2;
    }
    if !w_m2.is_finite() {
        return (mu, f64::NAN);
    }
    let err = ((w_m2 / (n_boot - 1) as f64).max(0.0).sqrt() * dev_s) * scale;
    (mu, err)
}

/// Susceptibilidad χ_S = Var(S)/N, calor específico C_v = β²·χ_S y cumulante de Binder
/// B_4 = 1 − ⟨(S − S̄)⁴⟩ / (3 ⟨(S − S̄)²⟩²) (cero para gaussiana pura, → 2/3 en coexistencia bimodal).
pub fn susceptibility_cv_binder(s_total: &[f64], beta: f64, n_elem: usize) -> (f64, f64, f64) {
    let n = s_total.len();
    if !beta.is_finite() || !s_total.iter().all(|v| v.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    if n < 4 {
        return (0.0, 0.0, 0.0);
    }
    let (scale, mu_s, dev_s) = match compensated_mean_and_scale(s_total, true) {
        ScaledCenter::NonFinite => return (f64::NAN, f64::NAN, f64::NAN),
        ScaledCenter::Constant(_) => return (0.0, 0.0, 0.0),
        ScaledCenter::Valid { scale, mu_s, dev_s, .. } => (scale, mu_s, dev_s),
    };
    let mut m2_s = 0.0;
    let mut m4_s = 0.0;
    for &x in s_total {
        let d = ((x / scale) - mu_s) / dev_s;
        let d2 = d * d;
        m2_s += d2;
        m4_s += d2 * d2;
    }
    m2_s /= n as f64;
    m4_s /= n as f64;
    let inv_sqrt_n = 1.0 / (n_elem.max(1) as f64).sqrt();
    let root_chi = (m2_s.max(0.0).sqrt() * dev_s) * (scale * inv_sqrt_n);
    let chi = root_chi * root_chi;
    let root_cv = beta.abs() * root_chi;
    let cv = root_cv * root_cv;
    let binder = if !m2_s.is_finite() || !m4_s.is_finite() {
        f64::NAN
    } else if m2_s > 1e-24 {
        1.0 - m4_s / (3.0 * m2_s * m2_s)
    } else {
        0.0
    };
    (chi, cv, binder)
}

/// Regresión lineal ordinaria y = a + b·x devolviendo (intercepto a, pendiente b, R²).
/// Delegada a `crate::util::fit_linear_r2` para evitar duplicación.
#[inline]
pub fn lin_fit_r2(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    crate::util::fit_linear_r2(xs, ys)
}

/// Estadístico de convergencia multi-cadena de Gelman–Rubin R̂ (Gelman y Rubin 1992; usado con
/// R̂ − 1 < 0,01 en Lee et al., ApJ 2026 / arXiv:2606.20036).
/// Requiere al menos 2 cadenas con ≥ 4 muestras finitas; si sus longitudes difieren, usa las
/// últimas `n = min_len` muestras de cada cadena. Devuelve `NaN` ante entradas inválidas.
pub fn gelman_rubin_rhat(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    if m < 2 {
        return f64::NAN;
    }
    let Some(n) = chains.iter().map(|c| c.len()).min() else {
        return f64::NAN;
    };
    if n < 4 {
        return f64::NAN;
    }
    let mut abs_max = 0.0f64;
    let first_val = chains[0][chains[0].len() - n];
    let mut all_equal = true;
    for &c in chains {
        let tail = &c[c.len() - n..];
        for &v in tail {
            if !v.is_finite() {
                return f64::NAN;
            }
            if v != first_val {
                all_equal = false;
            }
            abs_max = abs_max.max(v.abs());
        }
    }
    if all_equal || abs_max == 0.0 {
        return 1.0;
    }
    if !abs_max.is_finite() {
        return f64::NAN;
    }
    let nf = n as f64;
    let nf_m1 = (n - 1) as f64;
    let mf = m as f64;
    // Media global compensada en coordenadas normalizadas `u_i = x_i / scale` (`scale` potencia exacta
    // de 2) para invarianza exacta de escala y cero overflow en `x - grand` cerca de `±1.7e308`.
    let scale = exact_pow2_scale(abs_max);
    let mut grand0_s = 0.0f64;
    for &c in chains {
        let tail = &c[c.len() - n..];
        grand0_s += tail.iter().map(|&x| x / scale).sum::<f64>() / nf;
    }
    grand0_s /= mf;
    if !grand0_s.is_finite() {
        return f64::NAN;
    }
    let mut corr_s = 0.0f64;
    for &c in chains {
        let tail = &c[c.len() - n..];
        corr_s += tail.iter().map(|&x| (x / scale) - grand0_s).sum::<f64>() / nf;
    }
    let grand_s = grand0_s + corr_s / mf;
    if !grand_s.is_finite() {
        return f64::NAN;
    }
    let mut dev_s = 0.0f64;
    for &c in chains {
        let tail = &c[c.len() - n..];
        for &x in tail {
            dev_s = dev_s.max(((x / scale) - grand_s).abs());
        }
    }
    if !dev_s.is_finite() {
        return f64::NAN;
    }
    if dev_s <= 4.0 * f64::EPSILON * (abs_max / scale) {
        return 1.0;
    }
    let mut means = Vec::with_capacity(m);
    let mut vars = Vec::with_capacity(m);
    for &c in chains {
        let tail = &c[c.len() - n..];
        let mu = tail.iter().map(|&x| ((x / scale) - grand_s) / dev_s).sum::<f64>() / nf;
        let v = tail
            .iter()
            .map(|&x| {
                let d = ((x / scale) - grand_s) / dev_s - mu;
                d * d
            })
            .sum::<f64>()
            / nf_m1;
        if !(mu.is_finite() && v.is_finite()) {
            return f64::NAN;
        }
        means.push(mu);
        vars.push(v);
    }
    let grand_z = means.iter().sum::<f64>() / mf;
    let w = vars.iter().sum::<f64>() / mf;
    let b = nf * means.iter().map(|&mu| (mu - grand_z) * (mu - grand_z)).sum::<f64>() / (mf - 1.0);
    if !(w.is_finite() && b.is_finite()) {
        return f64::NAN;
    }
    if w <= 1e-30 {
        return if b <= 1e-30 { 1.0 } else { f64::INFINITY };
    }
    let var_hat = ((nf - 1.0) / nf) * w + b / nf;
    (var_hat / w).max(1.0).sqrt()
}

/// Gelman–Rubin dividido (*split-R̂*, Gelman et al. 2013): divide cada cadena en primera y segunda
/// mitad para detectar tanto desacuerdo entre cadenas como deriva no estacionaria interna.
pub fn split_gelman_rubin_rhat(chains: &[&[f64]]) -> f64 {
    if chains.is_empty() {
        return f64::NAN;
    }
    let Some(min_len) = chains.iter().map(|c| c.len()).min() else {
        return f64::NAN;
    };
    let half = min_len / 2;
    if half < 4 {
        return f64::NAN;
    }
    let mut halves: Vec<&[f64]> = Vec::with_capacity(chains.len() * 2);
    for &c in chains {
        let start = c.len() - 2 * half;
        halves.push(&c[start..start + half]);
        halves.push(&c[start + half..start + 2 * half]);
    }
    gelman_rubin_rhat(&halves)
}

/// Suma log-exponencial numéricamente estable: ln(Σ_i exp(vals[i])).
pub fn log_sum_exp(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut mx = f64::NEG_INFINITY;
    for &v in vals {
        if v.is_nan() {
            return f64::NAN;
        }
        if v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return mx;
    }
    let sum: f64 = vals.iter().map(|&v| (v - mx).exp()).sum();
    mx + sum.ln()
}

/// Criterio de información de Akaike: AIC = χ²_ML + 2k (Akaike 1974; Ec. 24 de arXiv:2606.20036).
#[inline]
pub fn aic(chi2_ml: f64, k_params: usize) -> f64 {
    if !chi2_ml.is_finite() {
        return f64::NAN;
    }
    chi2_ml + 2.0 * k_params as f64
}

/// Criterio de información bayesiano: BIC = χ²_ML + k·ln(N).
#[inline]
pub fn bic(chi2_ml: f64, k_params: usize, n_data: usize) -> f64 {
    if !chi2_ml.is_finite() || n_data == 0 {
        return f64::NAN;
    }
    chi2_ml + (k_params as f64) * (n_data as f64).ln()
}

/// Criterio de información de desviación (Spiegelhalter et al. 2002; Gelman et al. 2013; Ec. 26 de
/// arXiv:2606.20036): `DIC = mean(χ²) + p_D` con complejidad bayesiana `p_D = ½ Var(χ²)` sobre las
/// muestras del posterior. Devuelve `(dic, mean_chi2, p_d)`.
pub fn dic_from_chi2_samples(chi2_samples: &[f64]) -> (f64, f64, f64) {
    let n = chi2_samples.len();
    if n < 2 || chi2_samples.iter().any(|v| !v.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let (mean_c, std_c) = mean_and_std(chi2_samples);
    let p_d = 0.5 * std_c * std_c;
    (mean_c + p_d, mean_c, p_d)
}

/// Clasificación en la escala de Jeffreys (Trotta 2008; Fig. 7 de arXiv:2606.20036) para `|ln B|`.
pub fn jeffreys_evidence_tier(abs_ln_b: f64) -> &'static str {
    if !abs_ln_b.is_finite() {
        return "invalid";
    }
    let x = abs_ln_b.abs();
    if x < 1.0 {
        "inconclusive"
    } else if x < 2.5 {
        "weak"
    } else if x < 5.0 {
        "moderate"
    } else {
        "strong"
    }
}

/// Resumen completo de comparación entre un modelo alternativo y un modelo de referencia (incluso no anidados).
#[derive(Clone, Copy, Debug)]
pub struct ModelComparisonSummary {
    pub delta_chi2: f64,
    pub delta_aic: f64,
    pub delta_dic: f64,
    pub p_d_alt: f64,
    pub ln_bayes_factor: f64,
    pub jeffreys_tier: &'static str,
}

/// Datos de entrada resumidos de un modelo para comparación estadística no anidada.
#[derive(Clone, Copy, Debug)]
pub struct ModelFitInput<'a> {
    pub chi2_ml: f64,
    pub k_params: usize,
    pub chi2_samples: &'a [f64],
    pub ln_evidence: f64,
}

/// Compara un modelo alternativo frente a una referencia usando Δχ², ΔAIC, ΔDIC y ln B = ln Z_alt − ln Z_ref.
pub fn compare_non_nested_models(
    alt: ModelFitInput<'_>,
    reference: ModelFitInput<'_>,
) -> ModelComparisonSummary {
    let delta_chi2 = alt.chi2_ml - reference.chi2_ml;
    let delta_aic = aic(alt.chi2_ml, alt.k_params) - aic(reference.chi2_ml, reference.k_params);
    let (dic_alt, _, p_d_alt) = dic_from_chi2_samples(alt.chi2_samples);
    let (dic_ref, _, _) = dic_from_chi2_samples(reference.chi2_samples);
    let delta_dic = dic_alt - dic_ref;
    let ln_b = alt.ln_evidence - reference.ln_evidence;
    ModelComparisonSummary {
        delta_chi2,
        delta_aic,
        delta_dic,
        p_d_alt,
        ln_bayes_factor: ln_b,
        jeffreys_tier: jeffreys_evidence_tier(ln_b),
    }
}

/// Formatea un `f64` en punto fijo para JSON válido según RFC 8259 (`null` si no es finito).
#[cfg(not(target_arch = "wasm32"))]
pub fn format_json_f64(v: f64, decimals: usize) -> String {
    if v.is_finite() {
        format!("{v:.decimals$}")
    } else {
        "null".to_string()
    }
}

/// Formatea un `f64` en notación científica para JSON válido según RFC 8259 (`null` si no es finito).
#[cfg(not(target_arch = "wasm32"))]
pub fn format_json_exp(v: f64, decimals: usize) -> String {
    if v.is_finite() {
        format!("{v:.decimals$e}")
    } else {
        "null".to_string()
    }
}

/// Escapa una cadena como literal JSON seguro según RFC 8259.
#[cfg(not(target_arch = "wasm32"))]
pub fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(not(target_arch = "wasm32"))]
fn is_windows_reserved_name(seg: &str) -> bool {
    let stem = seg.split('.').next().unwrap_or(seg).trim_end_matches(' ');
    let upper = stem.to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "CON" | "CONIN$" | "CONOUT$" | "PRN" | "AUX" | "NUL"
            | "COM1" | "COM2" | "COM3" | "COM4" | "COM5" | "COM6" | "COM7" | "COM8" | "COM9"
            | "COM\u{00B9}" | "COM\u{00B2}" | "COM\u{00B3}"
            | "LPT1" | "LPT2" | "LPT3" | "LPT4" | "LPT5" | "LPT6" | "LPT7" | "LPT8" | "LPT9"
            | "LPT\u{00B9}" | "LPT\u{00B2}" | "LPT\u{00B3}"
    )
}

#[cfg(any(windows, test))]
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn windows_is_name_surrogate_reparse_tag(tag: u32) -> bool {
    // WinNT `IsReparseTagNameSurrogate(tag)` (`(tag & 0x2000_0000) != 0`), incluyendo
    // `IO_REPARSE_TAG_SYMLINK` (0xA000_000C) y `IO_REPARSE_TAG_MOUNT_POINT` (0xA000_0003, junctions NTFS).
    // Permite puntos de reanálisis de filtro no sustitutos como OneDrive / Cloud Files (`0x9000xxxx`).
    const IO_REPARSE_TAG_SYMLINK: u32 = 0xA000_000C;
    const IO_REPARSE_TAG_MOUNT_POINT: u32 = 0xA000_0003;
    const REPARSE_TAG_NAME_SURROGATE_BIT: u32 = 0x2000_0000;
    (tag & REPARSE_TAG_NAME_SURROGATE_BIT) != 0
        || tag == IO_REPARSE_TAG_SYMLINK
        || tag == IO_REPARSE_TAG_MOUNT_POINT
}

#[cfg(windows)]
fn windows_handle_is_name_surrogate(file: &std::fs::File) -> std::io::Result<bool> {
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct FileAttributeTagInfo {
        file_attributes: u32,
        reparse_tag: u32,
    }
    const FILE_ATTRIBUTE_TAG_INFO_CLASS: i32 = 9; // Win32 FILE_INFO_BY_HANDLE_CLASS::FileAttributeTagInfo
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandleEx(
            h_file: *mut core::ffi::c_void,
            file_information_class: i32,
            lp_file_information: *mut core::ffi::c_void,
            dw_buffer_size: u32,
        ) -> i32;
    }

    let mut info = FileAttributeTagInfo {
        file_attributes: 0,
        reparse_tag: 0,
    };
    // SAFETY: `file.as_raw_handle()` es un HANDLE Win32 válido durante toda la llamada;
    // `info` tiene layout `#[repr(C)]` de 8 bytes coincidente con `FILE_ATTRIBUTE_TAG_INFO`
    // para `FileAttributeTagInfo` (clase 9) y no se conserva ningún puntero tras el retorno.
    let ok = unsafe {
        GetFileInformationByHandleEx(
            file.as_raw_handle(),
            FILE_ATTRIBUTE_TAG_INFO_CLASS,
            (&mut info as *mut FileAttributeTagInfo).cast(),
            core::mem::size_of::<FileAttributeTagInfo>() as u32,
        )
    };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((info.file_attributes & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        && windows_is_name_surrogate_reparse_tag(info.reparse_tag))
}

#[cfg(windows)]
fn windows_handle_final_path(file: &std::fs::File) -> std::io::Result<std::path::PathBuf> {
    use std::os::windows::ffi::OsStringExt;
    use std::os::windows::io::AsRawHandle;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFinalPathNameByHandleW(
            h_file: *mut core::ffi::c_void,
            lpsz_file_path: *mut u16,
            cch_file_path: u32,
            dw_flags: u32,
        ) -> u32;
    }

    let mut buf = vec![0u16; 512];
    loop {
        // SAFETY: `file.as_raw_handle()` es un HANDLE Win32 válido; `buf.as_mut_ptr()` apunta a
        // `buf.len()` elementos `u16` escribibles y la longitud pasada nunca excede `buf.len()`.
        let written = unsafe {
            GetFinalPathNameByHandleW(file.as_raw_handle(), buf.as_mut_ptr(), buf.len() as u32, 0)
        };
        if written == 0 {
            return Err(std::io::Error::last_os_error());
        }
        let n = written as usize;
        if n < buf.len() {
            return Ok(std::path::PathBuf::from(std::ffi::OsString::from_wide(&buf[..n])));
        }
        if n > 65_536 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Windows final path exceeds 65536 UTF-16 code units",
            ));
        }
        buf.resize(n + 1, 0);
    }
}

#[cfg(windows)]
fn windows_handle_file_id(file: &std::fs::File) -> std::io::Result<(u32, u32, u32)> {
    use std::os::windows::io::AsRawHandle;

    #[repr(C)]
    struct ByHandleFileInformation {
        file_attributes: u32,
        creation_time_low: u32,
        creation_time_high: u32,
        last_access_time_low: u32,
        last_access_time_high: u32,
        last_write_time_low: u32,
        last_write_time_high: u32,
        volume_serial_number: u32,
        file_size_high: u32,
        file_size_low: u32,
        number_of_links: u32,
        file_index_high: u32,
        file_index_low: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetFileInformationByHandle(
            h_file: *mut core::ffi::c_void,
            lp_file_information: *mut ByHandleFileInformation,
        ) -> i32;
    }

    let mut info = ByHandleFileInformation {
        file_attributes: 0,
        creation_time_low: 0,
        creation_time_high: 0,
        last_access_time_low: 0,
        last_access_time_high: 0,
        last_write_time_low: 0,
        last_write_time_high: 0,
        volume_serial_number: 0,
        file_size_high: 0,
        file_size_low: 0,
        number_of_links: 0,
        file_index_high: 0,
        file_index_low: 0,
    };
    // SAFETY: `file.as_raw_handle()` es un HANDLE Win32 válido; `info` tiene layout `#[repr(C)]`
    // de 52 bytes coincidente con `BY_HANDLE_FILE_INFORMATION` y vive durante toda la llamada.
    let ok = unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) };
    if ok == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((info.volume_serial_number, info.file_index_high, info.file_index_low))
}

#[cfg(windows)]
fn windows_path_is_name_surrogate(path: &std::path::Path) -> std::io::Result<bool> {
    use std::os::windows::fs::OpenOptionsExt;

    // `access_mode(0)` + `FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT` abre metadatos
    // de archivos y directorios sin seguir symlinks/junctions ni hidratar archivos en la nube.
    const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let handle = std::fs::OpenOptions::new()
        .access_mode(0)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    windows_handle_is_name_surrogate(&handle)
}

#[cfg(not(target_arch = "wasm32"))]
fn reject_if_symlink(path: &std::path::Path) -> std::io::Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("refusing symlink in research path '{}'", path.display()),
        )),
        Ok(meta) => {
            #[cfg(windows)]
            {
                use std::os::windows::fs::MetadataExt;
                const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
                if (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
                    match windows_path_is_name_surrogate(path) {
                        Ok(true) => {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidInput,
                                format!("refusing junction or surrogate reparse point in research path '{}'", path.display()),
                            ));
                        }
                        Ok(false) => {}
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                        Err(e) => return Err(e),
                    }
                }
            }
            #[cfg(not(windows))]
            let _ = meta;
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Resuelve y valida una ruta relativa estrictamente contenida en `datos_investigacion/`
/// (rechaza rutas absolutas, `..`, `"."` sin nombre de archivo, enlaces simbólicos y nombres reservados de Windows).
#[cfg(not(target_arch = "wasm32"))]
fn safe_research_path_in_dir(base_dir: &std::path::Path, rel_path: &str) -> std::io::Result<std::path::PathBuf> {
    use std::path::{Component, Path};
    let rel = Path::new(rel_path);
    if rel_path.is_empty()
        || rel_path.contains('\\')
        || rel_path.ends_with('/')
        || rel_path.chars().any(|c| c.is_control())
        || rel.is_absolute()
        || rel_path.split('/').any(|seg| seg.is_empty() || seg == "." || seg == "..")
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "research path must be a non-empty relative path with clean '/' segments",
        ));
    }
    let mut clean = base_dir.to_path_buf();
    reject_if_symlink(&clean)?;
    let mut normal_count = 0usize;
    for comp in rel.components() {
        match comp {
            Component::Normal(seg) => {
                let s = seg.to_str().ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidInput, "non-UTF-8 research path component")
                })?;
                if s.is_empty()
                    || s.len() > 200
                    || s.ends_with(' ')
                    || s.ends_with('.')
                    || s.chars().any(|c| c.is_control() || matches!(c, '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*'))
                    || is_windows_reserved_name(s)
                {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        format!("unsafe research filename segment '{s}'"),
                    ));
                }
                clean.push(seg);
                reject_if_symlink(&clean)?;
                normal_count += 1;
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("unsafe research path component in '{rel_path}'"),
                ));
            }
        }
    }
    if normal_count == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("research path '{rel_path}' must target a file inside {}", base_dir.display()),
        ));
    }
    Ok(clean)
}

#[cfg(not(target_arch = "wasm32"))]
#[cfg(test)]
fn safe_research_path(rel_path: &str) -> std::io::Result<std::path::PathBuf> {
    safe_research_path_in_dir(std::path::Path::new("datos_investigacion"), rel_path)
}

#[cfg(not(target_arch = "wasm32"))]
fn next_tmp_seq() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::OnceLock;
    static TMP_SEQ: OnceLock<AtomicU64> = OnceLock::new();
    let counter = TMP_SEQ.get_or_init(|| {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| (d.as_nanos() as u64) ^ ((d.as_nanos() >> 64) as u64))
            .unwrap_or(0);
        let mut rng = SplitMix64::new(
            nanos ^ ((std::process::id() as u64).rotate_left(32)) ^ 0x544D_5053_4551_0001,
        );
        AtomicU64::new(rng.next_u64() & 0xFFFF_FFFF)
    });
    counter.fetch_add(1, Ordering::Relaxed)
}

#[cfg(not(target_arch = "wasm32"))]
fn ensure_safe_dir(path: &std::path::Path) -> std::io::Result<()> {
    reject_if_symlink(path)?;
    match std::fs::create_dir(path) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e),
    }
    reject_if_symlink(path)?;
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            format!("research path component '{}' is not a directory", path.display()),
        ));
    }
    Ok(())
}

/// Exportación reproducible, duradera (`sync_all`) y atómica dentro de `base_dir` (solo nativo).
///
/// Modelo de amenaza: protege frente a *path traversal*, nombres reservados de Windows, enlaces
/// simbólicos/junctions preexistentes y carreras benignas de creación de directorios usando solo
/// `std::fs` portable. Sin primitivas `openat`/`renameat2` sobre un descriptor de directorio anclado,
/// un atacante local con permiso de escritura simultáneo sobre `base_dir` podría intercambiar un
/// directorio padre entre la canonicalización y el `rename`; ese modelo multiusuario hostil queda
/// fuera del alcance del laboratorio local monousuario.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn write_research_file_in_dir(
    base_dir: &std::path::Path,
    rel_path: &str,
    content: &str,
) -> std::io::Result<()> {
    use std::fs::OpenOptions;
    use std::io::Write;

    let p = safe_research_path_in_dir(base_dir, rel_path)?;
    let parent = p.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "research path missing parent directory")
    })?;
    ensure_safe_dir(base_dir)?;
    let canon_base = std::fs::canonicalize(base_dir)?;
    // Crear subdirectorios paso a paso tolerando AlreadyExists (carrera paralela benigna)
    // y verificando en cada nivel ausencia de symlinks y contención estricta.
    let mut cur = base_dir.to_path_buf();
    if let Ok(sub_parent) = parent.strip_prefix(base_dir) {
        for comp in sub_parent.components() {
            cur.push(comp);
            ensure_safe_dir(&cur)?;
            let canon_cur = std::fs::canonicalize(&cur)?;
            if !canon_cur.starts_with(&canon_base) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "resolved research directory escapes base directory",
                ));
            }
        }
    }
    let canon_parent = std::fs::canonicalize(parent)?;
    if !canon_parent.starts_with(&canon_base) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "resolved research directory escapes base directory",
        ));
    }
    let fname = p
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid research file name"))?;
    let dst = canon_parent.join(fname);
    reject_if_symlink(&dst)?;
    if std::fs::symlink_metadata(&dst).is_ok_and(|meta| meta.is_dir()) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "research destination path is an existing directory",
        ));
    }
    let (tmp, mut file) = {
        let mut opened = None;
        let mut last_open_err = None;
        for _ in 0..32 {
            let seq = next_tmp_seq();
            let cand = canon_parent.join(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
            match OpenOptions::new().write(true).create_new(true).open(&cand) {
                Ok(f) => {
                    opened = Some((cand, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    last_open_err = Some(e);
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        match opened {
            Some(pair) => pair,
            None => {
                return Err(last_open_err.unwrap_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::AlreadyExists,
                        "exhausted unique temporary file names in datos_investigacion/",
                    )
                }));
            }
        }
    };
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(content.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    let mut last_err = None;
    for attempt in 0..5 {
        match std::fs::rename(&tmp, &dst) {
            Ok(()) => {
                #[cfg(unix)]
                if let Ok(dir) = std::fs::File::open(&canon_parent) {
                    let _ = dir.sync_all();
                }
                return Ok(());
            }
            Err(err) => {
                last_err = Some(err);
                if attempt < 4 {
                    std::thread::sleep(std::time::Duration::from_millis(10 * (attempt + 1)));
                }
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Err(last_err.unwrap_or_else(|| std::io::Error::other("atomic rename failed")))
}

/// Exportación reproducible, duradera (`sync_all`) y atómica en `datos_investigacion/` (solo nativo).
#[cfg(not(target_arch = "wasm32"))]
pub fn write_research_file(rel_path: &str, content: &str) -> std::io::Result<()> {
    write_research_file_in_dir(std::path::Path::new("datos_investigacion"), rel_path, content)
}

/// Escapa un campo de texto CSV conforme a RFC 4180 y neutraliza la inyección de fórmulas
/// en hojas de cálculo (`=`, `+`, `-`, `@`, `\t`, `\r` al inicio) preservando literales numéricos finitos.
///
/// ```
/// use qca_spacetime_lab::research_io::escape_csv_field;
/// assert_eq!(escape_csv_field("-1.25"), "-1.25");
/// assert_eq!(escape_csv_field("=SUM(A1:A2)"), "'=SUM(A1:A2)");
/// assert_eq!(escape_csv_field("a,b"), "\"a,b\"");
/// ```
pub fn escape_csv_field(field: &str) -> String {
    let starts_raw_ctrl = field
        .chars()
        .next()
        .is_some_and(|c| c.is_control() || c == '\u{FEFF}');
    let trimmed = field.trim_start_matches(|c: char| c.is_whitespace() || c.is_control() || c == '\u{FEFF}');
    let starts_formula_trimmed = trimmed
        .bytes()
        .next()
        .is_some_and(|b| matches!(b, b'=' | b'+' | b'-' | b'@'));
    let is_numeric = !trimmed.is_empty() && field.trim().parse::<f64>().is_ok_and(f64::is_finite);
    let safe_cow: std::borrow::Cow<'_, str> = if starts_raw_ctrl || (starts_formula_trimmed && !is_numeric) {
        std::borrow::Cow::Owned(format!("'{field}"))
    } else {
        std::borrow::Cow::Borrowed(field)
    };
    if safe_cow.bytes().any(|b| matches!(b, b',' | b'"' | b'\n' | b'\r')) {
        let mut out = String::with_capacity(safe_cow.len() + 2);
        out.push('"');
        for ch in safe_cow.chars() {
            if ch == '"' {
                out.push('"');
            }
            out.push(ch);
        }
        out.push('"');
        out
    } else {
        safe_cow.into_owned()
    }
}

/// Límite máximo de lectura segura (16 MiB) para checkpoints y artefactos en `datos_investigacion/`.
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_RESEARCH_READ_BYTES: u64 = 16 * 1024 * 1024;

/// Banderas POSIX `O_NOFOLLOW | O_NONBLOCK` para impedir TOCTOU de enlaces simbólicos y bloqueo en FIFOs.
/// Verifica valores exactos por ABI de kernel: en Linux `aarch64`/`arm`, `O_NOFOLLOW` es `0100000` octal
/// (`0x8000`, `1 << 15`), mientras `0x10000` es `O_DIRECT`.
#[cfg(any(unix, test))]
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const fn unix_open_nofollow_nonblock_flags_for(os: &str, arch: &str) -> i32 {
    match (os.as_bytes(), arch.as_bytes()) {
        (b"linux" | b"android", b"x86_64" | b"x86" | b"riscv64" | b"s390x" | b"loongarch64") => 0x20000 | 0x0800,
        (b"linux" | b"android", b"aarch64" | b"arm" | b"powerpc" | b"powerpc64" | b"m68k") => 0x8000 | 0x0800,
        (b"linux" | b"android", b"mips" | b"mips64") => 0x20000 | 0x0080,
        (b"linux" | b"android", b"sparc" | b"sparc64") => 0x20000 | 0x4000,
        (b"macos" | b"ios" | b"freebsd" | b"openbsd" | b"netbsd" | b"dragonfly", _) => 0x0100 | 0x0004,
        _ => 0,
    }
}

#[cfg(unix)]
fn unix_open_nofollow_nonblock_flags() -> i32 {
    unix_open_nofollow_nonblock_flags_for(std::env::consts::OS, std::env::consts::ARCH)
}

/// Lectura segura y acotada en tamaño de un archivo dentro de `base_dir` (solo nativo).
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn read_research_file_in_dir(base_dir: &std::path::Path, rel_path: &str) -> std::io::Result<String> {
    use std::io::Read;

    // `safe_research_path_in_dir` ya validó `reject_if_symlink` en `base_dir` y cada componente relativo.
    let p = safe_research_path_in_dir(base_dir, rel_path)?;
    let parent = p.parent().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "research path missing parent directory")
    })?;
    let fname = p.file_name().ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "research path missing file name")
    })?;
    let canon_base = std::fs::canonicalize(base_dir)?;
    let canon_parent = std::fs::canonicalize(parent)?;
    if !canon_parent.starts_with(&canon_base) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "resolved research file escapes base directory",
        ));
    }
    // Canonicalizar solo `parent` y anexar `fname` sin resolver el segmento hoja, para que
    // `symlink_metadata` y `O_NOFOLLOW` rechacen un symlink hoja incluso si apunta dentro de `base_dir`.
    let target = canon_parent.join(fname);
    reject_if_symlink(&target)?;
    let pre_meta = std::fs::symlink_metadata(&target)?;
    if !pre_meta.file_type().is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "research path must be a regular file",
        ));
    }
    #[cfg(windows)]
    let (pre_file_id, pre_is_reparse) = {
        use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        let pre_handle = std::fs::OpenOptions::new()
            .access_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(&target)?;
        if windows_handle_is_name_surrogate(&pre_handle)? {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "refusing surrogate reparse point before open",
            ));
        }
        (
            windows_handle_file_id(&pre_handle)?,
            (pre_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0,
        )
    };
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let flags = unix_open_nofollow_nonblock_flags();
        if flags != 0 {
            opts.custom_flags(flags);
        }
    }
    #[cfg(windows)]
    {
        // Para archivos locales normales (no placeholder cloud OneDrive), abrir con
        // `FILE_FLAG_OPEN_REPARSE_POINT` evita atravesar un symlink TOCTOU hacia SMB o named pipes.
        if !pre_is_reparse {
            use std::os::windows::fs::OpenOptionsExt;
            const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
            opts.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        }
    }
    let file = opts.open(&target)?;
    let meta = file.metadata()?;
    if !meta.is_file() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "research path must be a regular file",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.dev() != pre_meta.dev() || meta.ino() != pre_meta.ino() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "research file changed concurrently during open",
            ));
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        let final_path = windows_handle_final_path(&file)?;
        let opened_file_id = windows_handle_file_id(&file)?;
        let post_link_meta = std::fs::symlink_metadata(&target)?;
        let post_is_surrogate = post_link_meta.file_type().is_symlink()
            || ((post_link_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
                && windows_path_is_name_surrogate(&target)?);
        let handle_is_surrogate = (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
            && windows_handle_is_name_surrogate(&file)?;
        if !final_path.starts_with(&canon_base)
            || opened_file_id != pre_file_id
            || post_is_surrogate
            || handle_is_surrogate
            || meta.len() != pre_meta.len()
            || meta.creation_time() != pre_meta.creation_time()
            || meta.last_write_time() != pre_meta.last_write_time()
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "research file changed concurrently or is a surrogate reparse point during open",
            ));
        }
    }
    if meta.len() > MAX_RESEARCH_READ_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("research file exceeds {} bytes limit", MAX_RESEARCH_READ_BYTES),
        ));
    }
    let mut buf = Vec::with_capacity((meta.len() as usize).min(64 * 1024));
    file.take(MAX_RESEARCH_READ_BYTES + 1).read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_RESEARCH_READ_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("research file exceeds {} bytes limit", MAX_RESEARCH_READ_BYTES),
        ));
    }
    String::from_utf8(buf).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
}

/// Lectura segura y acotada en tamaño de un archivo o checkpoint en `datos_investigacion/` (solo nativo),
/// distinguiendo `NotFound` de errores de permisos, desbordamiento de tamaño o UTF-8 inválido.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_research_file_result(rel_path: &str) -> std::io::Result<String> {
    read_research_file_in_dir(std::path::Path::new("datos_investigacion"), rel_path)
}

/// Lectura de archivo o checkpoint en `datos_investigacion/` (solo nativo).
#[cfg(not(target_arch = "wasm32"))]
pub fn read_research_file(rel_path: &str) -> Option<String> {
    read_research_file_result(rel_path).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_path_rejects_traversal_curdir_and_reserved() {
        assert!(safe_research_path("").is_err());
        assert!(safe_research_path(".").is_err());
        assert!(safe_research_path("./.").is_err());
        assert!(safe_research_path("../Cargo.toml").is_err());
        assert!(safe_research_path("sub/../../Cargo.toml").is_err());
        assert!(safe_research_path("/etc/passwd").is_err());
        assert!(safe_research_path("CON").is_err());
        assert!(safe_research_path("sub/nul.json").is_err());
        assert!(safe_research_path("sub/ok_file.csv").is_ok());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn json_format_handles_non_finite_and_escapes() {
        assert_eq!(format_json_f64(f64::NAN, 4), "null");
        assert_eq!(format_json_f64(f64::INFINITY, 4), "null");
        assert_eq!(format_json_exp(f64::NEG_INFINITY, 3), "null");
        assert_eq!(format_json_f64(1.25, 2), "1.25");
        assert_eq!(escape_json_str("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
    }

    #[test]
    fn autocorr_not_capped_at_200_and_stats_consistent() {
        // Proceso AR(1) con phi = 0.992 -> tau_int teorico = 0.5 + phi / (1 - phi) ~= 124.5 (ventana 6*tau ~= 747 > 200)
        let mut rng = SplitMix64::new(42);
        let phi = 0.992f64;
        let mut xs = Vec::with_capacity(6000);
        let mut x = 0.0;
        for _ in 0..6000 {
            x = phi * x + rng.gauss();
            xs.push(x);
        }
        let tau = integrated_autocorr_time(&xs);
        assert!(tau > 60.0 && tau < 220.0, "tau_int inesperado: {tau}");

        let (mu, err) = block_bootstrap_mean_err(&xs, 50, 100, 7);
        assert!(mu.is_finite() && err > 0.0);

        let (a, b, r2) = lin_fit_r2(&[0.0, 1.0, 2.0, 3.0], &[1.0, 3.0, 5.0, 7.0]);
        assert!((a - 1.0).abs() < 1e-12 && (b - 2.0).abs() < 1e-12 && (r2 - 1.0).abs() < 1e-12);
    }
}
