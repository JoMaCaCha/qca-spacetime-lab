//! Utilidades numéricas compartidas: seno/coseno rápidos renormalizados, color HSV,
//! envolturas toroidales, saturación segura, paralelismo acotado y ajustes usados por el laboratorio y los tests.

#![cfg_attr(not(feature = "research-batch"), allow(dead_code))]

use rustfft::num_complex::Complex;
use std::f32::consts::{FRAC_2_PI, PI as PI32};
use std::f64::consts::PI;

/// Constructor canónico de `Complex<f64>` compartido por todos los módulos del laboratorio.
#[inline(always)]
pub const fn cx(re: f64, im: f64) -> Complex<f64> {
    Complex::new(re, im)
}

/// Devuelve `std::ptr::null()` si el corte está vacío (en lugar de `NonNull::dangling()` = `0x1`/`0x4`/`0x8`),
/// impidiendo lecturas fuera de límites sobre memoria lineal WASM ante OOM o búferes no inicializados.
#[inline(always)]
pub(crate) fn slice_ptr_or_null<T>(s: &[T]) -> *const T {
    if s.is_empty() {
        std::ptr::null()
    } else {
        s.as_ptr()
    }
}

/// Reserva falible de un `Vec<T>` inicializado a `value`, evitando abortos OOM bajo `panic = "abort"`.
pub(crate) fn try_alloc_vec<T: Clone>(count: usize, value: T) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(count).ok()?;
    v.resize(count, value);
    Some(v)
}

/// Asegura al menos `min_len` elementos en `v` de forma falible con `try_reserve_exact`.
pub(crate) fn try_resize_vec<T: Clone>(v: &mut Vec<T>, min_len: usize, value: T) -> bool {
    if v.len() < min_len {
        let extra = min_len - v.len();
        if v.try_reserve_exact(extra).is_err() {
            return false;
        }
        v.resize(min_len, value);
    }
    true
}

/// Clona un slice de forma falible con `try_reserve_exact`.
pub(crate) fn try_clone_slice<T: Clone>(src: &[T]) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(src.len()).ok()?;
    v.extend_from_slice(src);
    Some(v)
}

/// Norma euclídea escalada `‖xs‖₂` segura frente a overflow/underflow y con propagación de `NaN`.
/// En rango normal `[1e-100, 1e100]` evita divisiones por elemento; fuera de ese rango divide
/// directamente por `scale` (sin `1.0 / scale`) para evitar `+Inf` y `0.0 * Inf = NaN` en subnormales.
#[inline]
pub(crate) fn scaled_norm_f64(xs: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    for &x in xs {
        if !x.is_finite() {
            return f64::NAN;
        }
        let a = x.abs();
        if a > scale {
            scale = a;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    if (1e-100..=1e100).contains(&scale) {
        xs.iter().map(|&x| x * x).sum::<f64>().sqrt()
    } else {
        let s2: f64 = xs.iter().map(|&x| (x / scale).powi(2)).sum();
        scale * s2.sqrt()
    }
}

/// Norma euclídea compleja escalada `‖xs‖₂` segura frente a overflow/underflow/subnormales
/// y con propagación explícita de `NaN` (fuente única compartida por `linalg`, `mps`, `u1_mps` y `tdvp`).
#[inline]
pub(crate) fn scaled_norm_c64(xs: &[Complex<f64>]) -> f64 {
    let mut scale = 0.0f64;
    for &z in xs {
        if !(z.re.is_finite() && z.im.is_finite()) {
            return f64::NAN;
        }
        let a = z.re.abs().max(z.im.abs());
        if a > scale {
            scale = a;
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    if (1e-100..=1e100).contains(&scale) {
        xs.iter().map(|z| z.re * z.re + z.im * z.im).sum::<f64>().sqrt()
    } else {
        let s2: f64 = xs
            .iter()
            .map(|z| {
                let re = z.re / scale;
                let im = z.im / scale;
                re * re + im * im
            })
            .sum();
        scale * s2.sqrt()
    }
}

/// Entropía de entrelazamiento de von Neumann `S_vN = −Σ p_i ln p_i` a partir de valores singulares
/// de Schmidt `svs`. Si `normalize` es `true`, normaliza `p_i = (s_i / ‖s‖₂)²` de forma invariante
/// a escala; propaga `NaN` ante entradas no finitas.
pub(crate) fn von_neumann_entropy_from_sv(svs: &[f64], normalize: bool) -> f64 {
    if svs.is_empty() {
        return 0.0;
    }
    if svs.iter().any(|s| !s.is_finite()) {
        return f64::NAN;
    }
    let norm = if normalize {
        let n = scaled_norm_f64(svs);
        if !n.is_finite() {
            return f64::NAN;
        }
        if n == 0.0 {
            return 0.0;
        }
        n
    } else {
        1.0
    };
    let mut ent = 0.0;
    for &sv in svs {
        let r = sv / norm;
        let p = r * r;
        if p > 1e-15 {
            ent -= p * p.ln();
        }
    }
    if ent.is_finite() { ent.max(0.0) } else { f64::NAN }
}

/// Factor unitario `(cos θ, sin θ)` de la fase periódica de un vórtice en el toro `w × h` sobre
/// la cuadrícula de imágenes `[-half_images..=half_images]²`, evaluado por producto complejo
/// normalizado por filas (sin llamadas a `atan2` ni riesgo de desbordamiento).
pub(crate) fn periodic_vortex_phase_unit(dx: f64, dy: f64, w: f64, h: f64, half_images: i32) -> (f64, f64) {
    let (mut pr, mut pi) = (1.0f64, 0.0f64);
    for jy in -half_images..=half_images {
        let yj = dy - jy as f64 * h;
        let (mut rr, mut ri) = (1.0f64, 0.0f64);
        for ix in -half_images..=half_images {
            let xj = dx - ix as f64 * w;
            if xj != 0.0 || yj != 0.0 {
                let nr = rr * xj - ri * yj;
                ri = rr * yj + ri * xj;
                rr = nr;
                if rr.abs().max(ri.abs()) > 1e100 {
                    let s = rr.hypot(ri);
                    if s > 0.0 && s.is_finite() {
                        rr /= s;
                        ri /= s;
                    }
                }
            }
        }
        let inv = rr.hypot(ri);
        if inv > 0.0 && inv.is_finite() {
            let (ur, ui) = (rr / inv, ri / inv);
            let nr = pr * ur - pi * ui;
            pi = pr * ui + pi * ur;
            pr = nr;
        }
    }
    let pnorm = pr.hypot(pi);
    if pnorm > 0.0 && pnorm.is_finite() {
        (pr / pnorm, pi / pnorm)
    } else {
        (1.0, 0.0)
    }
}

/// Exponenciación entera exacta `(re + i·im)^q` de un fasor unitario (evita `atan2` y `sin_cos`).
#[inline]
pub(crate) fn complex_powi_unit(re: f64, im: f64, q: i32) -> (f64, f64) {
    let (mut cs, mut sn) = (1.0f64, 0.0f64);
    let (mut br, mut bi) = if q >= 0 { (re, im) } else { (re, -im) };
    let mut exp = q.unsigned_abs();
    while exp > 0 {
        if (exp & 1) != 0 {
            let nr = cs * br - sn * bi;
            sn = cs * bi + sn * br;
            cs = nr;
        }
        exp >>= 1;
        if exp > 0 {
            let nr = br * br - bi * bi;
            bi *= 2.0 * br;
            br = nr;
        }
    }
    (cs, sn)
}

/// Centroide circular en `[0, period)` a partir de sumas trigonométricas `(Σ w·sin θ, Σ w·cos θ)`.
/// Devuelve `f64::NAN` si los acumuladores o el período no son finitos o si el vector medio es nulo.
#[inline]
pub fn circular_mean_trig(sn: f64, cs: f64, period: f64) -> f64 {
    if !sn.is_finite() || !cs.is_finite() || !period.is_finite() || period <= 0.0 || (sn == 0.0 && cs == 0.0) {
        return f64::NAN;
    }
    let r = (sn.atan2(cs) * (period / (2.0 * PI))).rem_euclid(period);
    if r >= period { 0.0 } else { r }
}

/// Centroide circular en `[0, marg.len())` a partir de un perfil marginal 1D `marg[k]`.
/// Ejecuta solo `O(L)` llamadas trigonométricas y propaga `NaN` ante pesos no finitos o masa nula.
#[inline]
pub fn circular_mean_marginal(marg: &[f64]) -> f64 {
    let l_len = marg.len();
    if l_len == 0 {
        return f64::NAN;
    }
    let l = l_len as f64;
    let step = 2.0 * PI / l;
    let (mut cs, mut sn) = (0.0f64, 0.0f64);
    for (k, &mk) in marg.iter().enumerate() {
        if mk == 0.0 {
            continue;
        }
        if !mk.is_finite() {
            return f64::NAN;
        }
        let (s_th, c_th) = (step * k as f64).sin_cos();
        cs += mk * c_th;
        sn += mk * s_th;
    }
    circular_mean_trig(sn, cs, l)
}

/// Máximo de dos `f64` que propaga `NaN`/`±Inf` en lugar de ocultarlos (a diferencia de `0.0_f64.max(NaN) == 0.0`).
///
/// ```
/// use qca_spacetime_lab::max_propagating_nan;
/// assert_eq!(max_propagating_nan(1.5, 3.0), 3.0);
/// assert!(max_propagating_nan(1.5, f64::NAN).is_nan());
/// assert!(max_propagating_nan(f64::INFINITY, 0.0).is_nan());
/// ```
#[inline(always)]
pub fn max_propagating_nan(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

/// Mínimo de dos `f64` que propaga `NaN` en lugar de ocultarlo (a diferencia de `f64::min`).
#[inline(always)]
pub fn min_propagating_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b < a {
        b
    } else {
        a
    }
}

/// Máximo de dos `f64` que propaga `NaN` permitiendo acumuladores inicializados a `-∞`.
#[inline(always)]
pub fn max_propagating_nan_ord(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

/// Máximo de dos `f32` que propaga `NaN`/`±Inf` en lugar de ocultarlos.
#[inline(always)]
pub fn max_propagating_nan_f32(a: f32, b: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() {
        f32::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

/// Saturación Kerr segura contra overflow `f32`: devuelve `e / (1 + e / e_max)` evitando `Inf / Inf = NaN`
/// y el colapso a `0.0` cuando `e * (1 / e_max)` desborda `f32::MAX`.
#[inline(always)]
pub fn e_eff_sat(e: f32, e_max: f32) -> f32 {
    if !e_max.is_finite() || e_max <= 0.0 || e.is_nan() || e <= 0.0 {
        return 0.0;
    }
    if e.is_infinite() || e > 1.0e12 * e_max {
        return e_max;
    }
    let ratio = e / e_max;
    if !ratio.is_finite() {
        e_max
    } else {
        e / (1.0 + ratio)
    }
}

/// Energía de Planck en GeV (constante física compartida entre módulos de fenomenología LV).
pub const E_PLANCK_GEV: f64 = 1.22089e19;
/// Masa del electrón en GeV (CODATA 2022 / PDG).
pub const M_ELECTRON_GEV: f64 = 0.510_998_95e-3;
/// Coeficiente RMS de asimetría CPT-impar para la caminata Weyl 3D de orden fijo (`2 / √105`).
pub const WEYL_FIXED_A1_RMS: f64 = 0.195_180_014_589_706_64;
/// Energía del evento de resonancia de Glashow de IceCube (6,05 PeV en GeV, Nature 591, 220, 2021).
pub const E_ICECUBE_GLASHOW_GEV: f64 = 6.05e6;
/// Energía nominal de KM3-230213A (220 PeV en GeV, Nature 638, 376, 2025).
pub const E_KM3NET_NOMINAL_GEV: f64 = 2.2e8;
/// Extremo inferior conservador al 90 % CL de KM3-230213A (110 PeV en GeV).
pub const E_KM3NET_LO90_GEV: f64 = 1.1e8;

/// Cota de Cohen–Glashow (PRL 107, 181803, 2011) sobre `Δx / ℓ_P` para un neutrino observado
/// con energía `e_obs_gev` (GeV) sin pérdida por emisión de pares `ν → ν e⁺ e⁻`.
#[inline]
pub fn cohen_glashow_dx_bound(e_obs_gev: f64) -> f64 {
    if !e_obs_gev.is_finite() || e_obs_gev <= 0.0 {
        return f64::NAN;
    }
    4.0 * M_ELECTRON_GEV * M_ELECTRON_GEV * E_PLANCK_GEV / (WEYL_FIXED_A1_RMS * e_obs_gev.powi(3))
}

/// (cos x, sin x) con reducción de rango a [−π/4, π/4] y polinomios de Taylor de grado 8/9.
/// El par se renormaliza para que |e^{ix}| = 1 a precisión de f32: así la fase no lineal
/// conserva la norma exactamente (§4.2). Protegido ante entradas no finitas o `|x| > 4096`.
#[inline]
pub fn fast_cos_sin(x: f32) -> (f32, f32) {
    if !x.is_finite() {
        return (1.0, 0.0);
    }
    if x.abs() > 4096.0 {
        let (s, c) = (x as f64).sin_cos();
        return (c as f32, s as f32);
    }
    // Reducción Cody–Waite en 3 partes exactas en f32 para |q| <= 8191:
    // PI_2_1 = 201/128 (8 bits), PI_2_2 = 2029/2^22 (11 bits), PI_2_3 = resto exacto a ~1e-15.
    const PI_2_1: f32 = 1.570_312_5;
    const PI_2_2: f32 = 4.837_513e-4;
    const PI_2_3: f32 = 7.549_79e-8;
    let q = (x * FRAC_2_PI).round();
    let r = ((x - q * PI_2_1) - q * PI_2_2) - q * PI_2_3;
    let r2 = r * r;
    // sin r ≈ r − r³/6 + r⁵/120 − r⁷/5040 + r⁹/362880
    let s = r * (1.0 + r2 * (-1.666_666_7e-1 + r2 * (8.333_333e-3 + r2 * (-1.984_127e-4 + r2 * 2.755_731_9e-6))));
    // cos r ≈ 1 − r²/2 + r⁴/24 − r⁶/720 + r⁸/40320
    let c = 1.0 + r2 * (-0.5 + r2 * (4.166_666_8e-2 + r2 * (-1.388_888_9e-3 + r2 * 2.480_158_8e-5)));
    let (c, s) = match (q as i32) & 3 {
        0 => (c, s),
        1 => (-s, c),
        2 => (-c, -s),
        _ => (s, -c),
    };
    let inv = 1.0 / (c * c + s * s).sqrt();
    (c * inv, s * inv)
}

/// Versión SIMD 4-ancho (f32x4, sin ramas en la ruta rápida) de `fast_cos_sin` para wasm32 +simd128.
/// Calcula 4 pares (cos x_i, sin x_i) renormalizados en paralelo, con respaldo escalar seguro ante
/// valores no finitos o `|x| > 4096`. Solo usa operaciones puras sobre registros `v128`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
pub(crate) fn fast_cos_sin_x4(x: core::arch::wasm32::v128) -> (core::arch::wasm32::v128, core::arch::wasm32::v128) {
    use core::arch::wasm32::*;
    // Comprobar si los 4 carriles son finitos y |x| <= 4096 (NaN produce falso en f32x4_le).
    let in_range = f32x4_le(f32x4_abs(x), f32x4_splat(4096.0));
    if !i32x4_all_true(in_range) {
        let (c0, s0) = fast_cos_sin(f32x4_extract_lane::<0>(x));
        let (c1, s1) = fast_cos_sin(f32x4_extract_lane::<1>(x));
        let (c2, s2) = fast_cos_sin(f32x4_extract_lane::<2>(x));
        let (c3, s3) = fast_cos_sin(f32x4_extract_lane::<3>(x));
        return (f32x4(c0, c1, c2, c3), f32x4(s0, s1, s2, s3));
    }
    let frac_2_pi = f32x4_splat(FRAC_2_PI);
    let pi_2_1 = f32x4_splat(1.570_312_5);
    let pi_2_2 = f32x4_splat(4.837_513e-4);
    let pi_2_3 = f32x4_splat(7.549_79e-8);
    let q = f32x4_nearest(f32x4_mul(x, frac_2_pi));
    let r = f32x4_sub(
        f32x4_sub(f32x4_sub(x, f32x4_mul(q, pi_2_1)), f32x4_mul(q, pi_2_2)),
        f32x4_mul(q, pi_2_3),
    );
    let r2 = f32x4_mul(r, r);
    // Polinomios de Taylor grado 9 (sin) y grado 8 (cos)
    let mut s = f32x4_splat(2.755_731_9e-6);
    s = f32x4_add(f32x4_mul(s, r2), f32x4_splat(-1.984_127e-4));
    s = f32x4_add(f32x4_mul(s, r2), f32x4_splat(8.333_333e-3));
    s = f32x4_add(f32x4_mul(s, r2), f32x4_splat(-1.666_666_7e-1));
    s = f32x4_mul(r, f32x4_add(f32x4_mul(s, r2), f32x4_splat(1.0)));

    let mut c = f32x4_splat(2.480_158_8e-5);
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(-1.388_888_9e-3));
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(4.166_666_8e-2));
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(-0.5));
    c = f32x4_add(f32x4_mul(c, r2), f32x4_splat(1.0));

    // Reducción de cuadrante sin ramas:
    // q&3: 0→(c,s), 1→(−s,c), 2→(−c,−s), 3→(s,−c)
    let qi = i32x4_trunc_sat_f32x4(q);
    let swap_mask = i32x4_ne(v128_and(qi, i32x4_splat(1)), i32x4_splat(0));
    let c1 = v128_bitselect(s, c, swap_mask);
    let s1 = v128_bitselect(c, s, swap_mask);
    let sign_c = i32x4_shl(v128_and(i32x4_add(qi, i32x4_splat(1)), i32x4_splat(2)), 30);
    let sign_s = i32x4_shl(v128_and(qi, i32x4_splat(2)), 30);
    let c2 = v128_xor(c1, sign_c);
    let s2 = v128_xor(s1, sign_s);

    let inv = f32x4_div(f32x4_splat(1.0), f32x4_sqrt(f32x4_add(f32x4_mul(c2, c2), f32x4_mul(s2, s2))));
    (f32x4_mul(c2, inv), f32x4_mul(s2, inv))
}

/// Envuelve un ángulo a (−π, π].
#[inline]
pub fn wrap_angle(a: f64) -> f64 {
    if !a.is_finite() {
        return 0.0;
    }
    let mut x = a % (2.0 * PI);
    if x <= -PI {
        x += 2.0 * PI;
    } else if x > PI {
        x -= 2.0 * PI;
    }
    x
}

/// Desplazamiento de imagen mínima en un anillo de longitud `l`.
#[inline]
pub fn min_image(dx: f64, l: f64) -> f64 {
    if !dx.is_finite() || !l.is_finite() || l <= 0.0 {
        return 0.0;
    }
    let mut d = dx % l;
    if d > 0.5 * l {
        d -= l;
    } else if d < -0.5 * l {
        d += l;
    }
    d
}

/// Limita un `f64` al intervalo `[lo, hi]`, devolviendo `default` si no es finito (`NaN`/`±Inf`).
/// Tolera defensivamente cotas invertidas (`lo > hi`) o no finitas sin entrar nunca en pánico.
#[inline]
pub fn clamp_finite(x: f64, lo: f64, hi: f64, default: f64) -> f64 {
    if !(lo.is_finite() && hi.is_finite()) {
        return if default.is_finite() { default } else { 0.0 };
    }
    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if x.is_finite() {
        x.clamp(a, b)
    } else if default.is_finite() {
        default.clamp(a, b)
    } else {
        a
    }
}

/// Limita un `f32` al intervalo `[lo, hi]`, devolviendo `default` si no es finito (`NaN`/`±Inf`).
/// Tolera defensivamente cotas invertidas (`lo > hi`) o no finitas sin entrar nunca en pánico.
#[inline]
pub fn clamp_finite32(x: f32, lo: f32, hi: f32, default: f32) -> f32 {
    if !(lo.is_finite() && hi.is_finite()) {
        return if default.is_finite() { default } else { 0.0 };
    }
    let (a, b) = if lo <= hi { (lo, hi) } else { (hi, lo) };
    if x.is_finite() {
        x.clamp(a, b)
    } else if default.is_finite() {
        default.clamp(a, b)
    } else {
        a
    }
}

/// Puntos casi uniformes sobre la esfera unidad S² mediante espiral de Fibonacci.
pub fn fibonacci_sphere(n: usize) -> Vec<[f64; 3]> {
    if n == 0 {
        return Vec::new();
    }
    let golden = PI * (3.0 - 5.0_f64.sqrt());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let phi = golden * i as f64;
        let (s, c) = phi.sin_cos();
        out.push([r * c, r * s, z]);
    }
    out
}

/// Aproximación de Lanczos para `ln Γ(x)` (`x > 0`), con fórmula de reflexión de Euler en `(0, 0.5)`.
pub fn lgamma_approx(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return f64::NAN;
    }
    if x < 0.5 {
        return PI.ln() - (PI * x).sin().abs().ln() - lgamma_approx(1.0 - x);
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS[1..].iter().enumerate() {
        acc += c / (z + (i + 1) as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * PI).ln() + (z + 0.5) * t.ln() - t + acc.ln()
}

/// Dimensión de Myrheim–Meyer a partir de la fracción de ordenación `r = 2 R / (N (N − 1))`
/// mediante bisección de f(d) = Γ(d+1) Γ(d/2) / (2 Γ(3d/2)).
pub fn mm_dim_2d(r: f64) -> f64 {
    if !r.is_finite() {
        return f64::NAN;
    }
    if r <= 0.01 {
        return 6.0;
    }
    if r >= 0.999 {
        return 1.0;
    }
    let f = |d: f64| -> f64 {
        (lgamma_approx(d + 1.0) + lgamma_approx(0.5 * d) - lgamma_approx(1.5 * d)).exp() / 2.0
    };
    let (mut lo, mut hi) = (1.0, 6.0);
    for _ in 0..56 {
        let mid = 0.5 * (lo + hi);
        if f(mid) > r {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Coordenada entera envuelta en [0, l).
#[inline]
pub fn wrap_i(x: i32, l: usize) -> usize {
    debug_assert!(l > 0 && l <= i32::MAX as usize);
    let len = l.clamp(1, i32::MAX as usize) as i32;
    x.rem_euclid(len) as usize
}

/// HSV → RGB con h en radianes (cualquier rango), s y v en [0, 1].
#[inline]
pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    if !(h.is_finite() && s.is_finite() && v.is_finite()) {
        return (0.0, 0.0, 0.0);
    }
    let mut hh = h / (2.0 * PI32);
    hh -= hh.floor();
    let h6 = hh * 6.0;
    let i = h6.floor();
    let f = h6 - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match (i as i32).rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// Ajuste por mínimos cuadrados de y = a + b·x + c·x² (centrado en x̄ para mejor condicionamiento);
/// devuelve (a, b, c). Para `len < 3` degrada limpiamente a ajuste lineal/constante.
#[cfg(test)]
pub fn fit_quadratic(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let len = xs.len().min(ys.len());
    if len == 0 {
        return (0.0, 0.0, 0.0);
    }
    if len == 1 {
        return (if ys[0].is_finite() { ys[0] } else { 0.0 }, 0.0, 0.0);
    }
    if len == 2 {
        let (a, b) = fit_linear(&xs[..2], &ys[..2]);
        return (a, b, 0.0);
    }
    let n = len as f64;
    let mx = xs[..len].iter().sum::<f64>() / n;
    let (mut sx, mut sx2, mut sx3, mut sx4, mut sy, mut sxy, mut sx2y) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (&xr, &y) in xs[..len].iter().zip(&ys[..len]) {
        let x = xr - mx;
        let x2 = x * x;
        sx += x;
        sx2 += x2;
        sx3 += x2 * x;
        sx4 += x2 * x2;
        sy += y;
        sxy += x * y;
        sx2y += x2 * y;
    }
    let m = [[n, sx, sx2], [sx, sx2, sx3], [sx2, sx3, sx4]];
    let r = [sy, sxy, sx2y];
    let sol = solve_n::<3>(m, r);
    let a = sol[0] - sol[1] * mx + sol[2] * mx * mx;
    let b = sol[1] - 2.0 * sol[2] * mx;
    let c = sol[2];
    (a, b, c)
}

/// Regresión lineal ordinaria `y = a + b·x` escalada en `(x, y)` para evitar desbordamiento/subdesbordamiento;
/// devuelve `(intercepto a, pendiente b, R²)`.
pub fn fit_linear_r2(xs: &[f64], ys: &[f64]) -> (f64, f64, f64) {
    let n = xs.len().min(ys.len());
    if n < 2 {
        return (0.0, 0.0, 0.0);
    }
    if !xs[..n].iter().all(|v| v.is_finite()) || !ys[..n].iter().all(|v| v.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let nf = n as f64;
    let pow2 = |v: f64| -> f64 {
        let bits = v.to_bits() & 0x7ff0_0000_0000_0000;
        if bits == 0 { f64::MIN_POSITIVE } else { f64::from_bits(bits) }
    };
    let x_max = xs[..n].iter().fold(0.0f64, |acc, &x| acc.max(x.abs()));
    let y_max = ys[..n].iter().fold(0.0f64, |acc, &y| acc.max(y.abs()));
    let x_scale = if x_max > 0.0 { pow2(x_max) } else { 1.0 };
    let y_scale = if y_max > 0.0 { pow2(y_max) } else { 1.0 };
    let mx0_s = if x_max > 0.0 { xs[..n].iter().map(|&x| x / x_scale).sum::<f64>() / nf } else { 0.0 };
    let my0_s = if y_max > 0.0 { ys[..n].iter().map(|&y| y / y_scale).sum::<f64>() / nf } else { 0.0 };
    let mx_s = if x_max > 0.0 {
        mx0_s + xs[..n].iter().map(|&x| (x / x_scale) - mx0_s).sum::<f64>() / nf
    } else {
        0.0
    };
    let my_s = if y_max > 0.0 {
        my0_s + ys[..n].iter().map(|&y| (y / y_scale) - my0_s).sum::<f64>() / nf
    } else {
        0.0
    };
    let mx = mx_s * x_scale;
    let my = my_s * y_scale;
    if !(mx_s.is_finite() && my_s.is_finite() && mx.is_finite() && my.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let sx_s = xs[..n].iter().fold(0.0f64, |acc, &x| acc.max(((x / x_scale) - mx_s).abs()));
    let sy_s = ys[..n].iter().fold(0.0f64, |acc, &y| acc.max(((y / y_scale) - my_s).abs()));
    if !sx_s.is_finite() || !sy_s.is_finite() {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let x_tol = 1e-14 * if x_max > 0.0 { x_max / x_scale } else { f64::MIN_POSITIVE };
    let y_tol = 1e-14 * if y_max > 0.0 { y_max / y_scale } else { f64::MIN_POSITIVE };
    if sx_s <= x_tol {
        let r2 = if sy_s <= y_tol { 1.0 } else { 0.0 };
        return (my, 0.0, r2);
    }
    if sy_s <= y_tol {
        return (my, 0.0, 1.0);
    }
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (&x, &y) in xs[..n].iter().zip(&ys[..n]) {
        let dx = ((x / x_scale) - mx_s) / sx_s;
        let dy = ((y / y_scale) - my_s) / sy_s;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    if !(sxx.is_finite() && sxy.is_finite() && syy.is_finite()) || sxx <= 0.0 || syy <= 0.0 {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    let b_s = (sxy / sxx) * (sy_s / sx_s);
    let b = b_s * (y_scale / x_scale);
    let a = (my_s - b_s * mx_s) * y_scale;
    let r2 = (sxy * sxy) / (sxx * syy);
    if !(a.is_finite() && b.is_finite() && r2.is_finite()) {
        return (f64::NAN, f64::NAN, f64::NAN);
    }
    (a, b, r2.clamp(0.0, 1.0))
}

/// Ajuste lineal y = a + b·x escalado en x para evitar desbordamiento/subdesbordamiento en `sxx`; devuelve (a, b).
pub fn fit_linear(xs: &[f64], ys: &[f64]) -> (f64, f64) {
    let len = xs.len().min(ys.len());
    if len == 0 {
        return (0.0, 0.0);
    }
    if len == 1 {
        return if xs[0].is_finite() && ys[0].is_finite() {
            (ys[0], 0.0)
        } else {
            (f64::NAN, f64::NAN)
        };
    }
    let (a, b, _) = fit_linear_r2(xs, ys);
    (a, b)
}

/// Ángulo `arccos(q[0])` de un cuaternión unitario sin cancelación cerca de `q[0] → 1`.
#[inline]
pub fn acos_quat(q: [f64; 4]) -> f64 {
    q[1].hypot(q[2]).hypot(q[3]).atan2(q[0])
}

/// Cuaternión unitario `exp(−i angle · ax·σ) = (cos angle, −sin angle · ax)` para eje unitario `ax` (`‖ax‖ = 1`).
#[inline]
pub fn quat_axis(ax: [f64; 3], angle: f64) -> [f64; 4] {
    let (s, c) = angle.sin_cos();
    [c, -s * ax[0], -s * ax[1], -s * ax[2]]
}

/// Relación de dispersión canónica de la caminata unitaria BCC de orden fijo en `SU(2)`:
/// producto ordenado de operadores `U₄ U₃ U₂ U₁` sobre los 4 ejes `(±1, ±1, ±1)/√3` con `θ_m = ¾(k·d_m)`.
/// Unifica el orden de multiplicación entre `studies`, `noncubic_pheno` y `via_a_qca4`.
pub fn omega_bcc_fixed(k: [f64; 3]) -> f64 {
    let s3 = 1.0 / 3.0f64.sqrt();
    let axes = [
        [s3, s3, s3],
        [s3, -s3, -s3],
        [-s3, s3, -s3],
        [-s3, -s3, s3],
    ];
    let mut q = [1.0, 0.0, 0.0, 0.0];
    for ax in axes {
        let th = 0.75 * (k[0] * ax[0] + k[1] * ax[1] + k[2] * ax[2]);
        let qm = quat_axis(ax, th);
        q = crate::sun::quat_mul_hamilton(&qm, &q);
    }
    acos_quat(q)
}

/// `arccos(cos(a) · cos(b))` exacto sin cancelación `1 − cos` cerca de `a = b = 0`.
#[inline]
pub fn acos_cos_prod(a: f64, b: f64) -> f64 {
    let sa2 = (0.5 * a).sin().powi(2);
    let sb2 = (0.5 * b).sin().powi(2);
    2.0 * (sa2 + sb2 - 2.0 * sa2 * sb2).clamp(0.0, 1.0).sqrt().asin()
}

/// Dispersión del fotón de Mlodinow–Brun (2025) sin cancelación `arccos(1 − ε)` cerca de `k = 0`.
#[inline]
pub fn acos_mlodinow_brun(k: [f64; 3]) -> f64 {
    let ux = 2.0 * (0.5 * k[0]).sin().powi(2);
    let uy = 2.0 * (0.5 * k[1]).sin().powi(2);
    let uz = 2.0 * (0.5 * k[2]).sin().powi(2);
    let one_minus_x = 0.5 * (2.0 * (ux + uy + uz) - (ux * uy + ux * uz + uy * uz) - k[0].sin() * k[1].sin() * k[2].sin());
    2.0 * (0.5 * one_minus_x).clamp(0.0, 1.0).sqrt().asin()
}

/// `arccos(cos(kx)cos(ky)cos(kz) + sin(kx)sin(ky)sin(kz))` sin cancelación cerca de `k = 0`.
#[inline]
pub fn acos_sc_fixed(kx: f64, ky: f64, kz: f64) -> f64 {
    let ux = 2.0 * (0.5 * kx).sin().powi(2);
    let uy = 2.0 * (0.5 * ky).sin().powi(2);
    let uz = 2.0 * (0.5 * kz).sin().powi(2);
    let one_minus_a0 = ux + uy + uz - (ux * uy + ux * uz + uy * uz) + ux * uy * uz - kx.sin() * ky.sin() * kz.sin();
    2.0 * (0.5 * one_minus_a0).clamp(0.0, 1.0).sqrt().asin()
}

/// Resuelve un sistema 3×3 por eliminación de Gauss con pivoteo parcial.
pub fn solve3(m: [[f64; 3]; 3], r: [f64; 3]) -> [f64; 3] {
    solve_n::<3>(m, r)
}

/// Minimización por sección dorada en `[a, b]` evaluando la función una sola vez por iteración.
#[cfg(test)]
fn golden_minimize(mut a: f64, mut b: f64, iters: usize, f: impl Fn(f64) -> f64) -> f64 {
    if b <= a {
        return a;
    }
    let gr = 0.618_033_988_749_895;
    let mut c = b - gr * (b - a);
    let mut d = a + gr * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..iters {
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - gr * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + gr * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

/// Ajuste de una sinusoide y ≈ c + a·cos(Ωt) + b·sin(Ωt): barrido de Ω en [w_lo, w_hi]
/// y refinamiento por sección dorada del residuo (acotado en [w_lo, w_hi]). Devuelve (Ω, amplitud).
#[cfg(test)]
pub fn fit_sinusoid(ts: &[f64], ys: &[f64], w_lo: f64, w_hi: f64) -> (f64, f64) {
    let len = ts.len().min(ys.len());
    if len < 3 || !w_lo.is_finite() || !w_hi.is_finite() || w_hi <= w_lo {
        return (w_lo, 0.0);
    }
    let my = ys[..len].iter().sum::<f64>() / len as f64;
    let sy2: f64 = ys[..len]
        .iter()
        .map(|&y| {
            let yc = y - my;
            yc * yc
        })
        .sum();
    let resid = |w: f64| -> (f64, f64) {
        let mut m = [[0.0; 3]; 3];
        let mut r = [0.0; 3];
        for (&t, &y) in ts[..len].iter().zip(&ys[..len]) {
            let yc = y - my;
            let (sn, cs) = (w * t).sin_cos();
            let f = [1.0, cs, sn];
            for i in 0..3 {
                for j in i..3 {
                    m[i][j] += f[i] * f[j];
                }
                r[i] += f[i] * yc;
            }
        }
        for i in 1..3 {
            let (top, bot) = m.split_at_mut(i);
            for (j, top_row) in top.iter().enumerate() {
                bot[0][j] = top_row[i];
            }
        }
        let p = solve3(m, r);
        // Residuo algebraico sin re-evaluar sin/cos: ||y - X p||^2 = y^T y - 2 p^T r + p^T M p
        let mut mp = 0.0;
        let mut pr = 0.0;
        for i in 0..3 {
            pr += p[i] * r[i];
            let mut row = 0.0;
            for j in 0..3 {
                row += m[i][j] * p[j];
            }
            mp += p[i] * row;
        }
        let s = (sy2 - 2.0 * pr + mp).max(0.0);
        (s, p[1].hypot(p[2]))
    };
    let n_scan = 400;
    let mut best = (f64::INFINITY, w_lo);
    for i in 0..=n_scan {
        let w = w_lo + (w_hi - w_lo) * i as f64 / n_scan as f64;
        let (s, _) = resid(w);
        if s < best.0 {
            best = (s, w);
        }
    }
    let dw = (w_hi - w_lo) / n_scan as f64;
    let lo = (best.1 - dw).max(w_lo);
    let hi = (best.1 + dw).min(w_hi);
    let w = golden_minimize(lo, hi, 60, |x| resid(x).0);
    (w, resid(w).1)
}

/// Ajuste y ≈ c + d·t + a·cos(Ωt) + b·sin(Ωt) (sinusoide con deriva lineal, centrado en t̄).
/// Devuelve (Ω, amplitud, deriva d).
#[cfg(test)]
pub fn fit_sinusoid_drift(ts: &[f64], ys: &[f64], w_lo: f64, w_hi: f64) -> (f64, f64, f64) {
    let len = ts.len().min(ys.len());
    if len < 4 || !w_lo.is_finite() || !w_hi.is_finite() || w_hi <= w_lo {
        return (w_lo, 0.0, 0.0);
    }
    let mt = ts[..len].iter().sum::<f64>() / len as f64;
    let my = ys[..len].iter().sum::<f64>() / len as f64;
    let sy2: f64 = ys[..len]
        .iter()
        .map(|&y| {
            let yc = y - my;
            yc * yc
        })
        .sum();
    let fit = |w: f64| -> (f64, [f64; 4]) {
        let mut m = [[0.0f64; 4]; 4];
        let mut r = [0.0f64; 4];
        for (&t, &y) in ts[..len].iter().zip(&ys[..len]) {
            let tc = t - mt;
            let yc = y - my;
            let (sn, cs) = (w * tc).sin_cos();
            let f = [1.0, tc, cs, sn];
            for i in 0..4 {
                for j in i..4 {
                    m[i][j] += f[i] * f[j];
                }
                r[i] += f[i] * yc;
            }
        }
        for i in 1..4 {
            let (top, bot) = m.split_at_mut(i);
            for (j, top_row) in top.iter().enumerate() {
                bot[0][j] = top_row[i];
            }
        }
        let p = solve_n::<4>(m, r);
        let mut mp = 0.0;
        let mut pr = 0.0;
        for i in 0..4 {
            pr += p[i] * r[i];
            let mut row = 0.0;
            for j in 0..4 {
                row += m[i][j] * p[j];
            }
            mp += p[i] * row;
        }
        let s = (sy2 - 2.0 * pr + mp).max(0.0);
        (s, p)
    };
    let n_scan = 400;
    let mut best = (f64::INFINITY, w_lo);
    for i in 0..=n_scan {
        let w = w_lo + (w_hi - w_lo) * i as f64 / n_scan as f64;
        let (s, _) = fit(w);
        if s < best.0 {
            best = (s, w);
        }
    }
    let dw = (w_hi - w_lo) / n_scan as f64;
    let lo = (best.1 - dw).max(w_lo);
    let hi = (best.1 + dw).min(w_hi);
    let w = golden_minimize(lo, hi, 60, |x| fit(x).0);
    let p = fit(w).1;
    (w, p[2].hypot(p[3]), p[1])
}

/// Par `(inv_scale, scale_back)` con potencia exacta de 2 (0 ULP) cuando `max_abs` está en escala
/// extrema (`< 1e-50` o `> 1e50`) para evitar *overflow*/*underflow* sin error de redondeo.
#[inline]
pub(crate) fn pow2_scale(max_abs: f64) -> (f64, f64) {
    if max_abs > 0.0 && max_abs.is_finite() && !(1e-50..=1e50).contains(&max_abs) {
        let exp = (((max_abs.to_bits() >> 52) & 0x7ff) as i32 - 1023).clamp(-900, 900);
        (2.0f64.powi(-exp), 2.0f64.powi(exp))
    } else {
        (1.0, 1.0)
    }
}

/// Eliminación de Gauss con pivoteo parcial para un sistema N×N con escalado exacto potencia-de-2,
/// comprobación de finitud y pivote relativo. Devuelve `[f64::NAN; N]` si la matriz es singular o no finita.
pub fn solve_n<const N: usize>(mut m: [[f64; N]; N], mut r: [f64; N]) -> [f64; N] {
    let mut scale = 0.0f64;
    for row in &m {
        for &v in row {
            if !v.is_finite() {
                return [f64::NAN; N];
            }
            scale = scale.max(v.abs());
        }
    }
    if !r.iter().all(|v| v.is_finite()) || scale <= 0.0 {
        return [f64::NAN; N];
    }
    let (inv_s, _) = pow2_scale(scale);
    if inv_s != 1.0 {
        for row in &mut m {
            for v in row {
                *v *= inv_s;
            }
        }
        for v in &mut r {
            *v *= inv_s;
        }
        if !r.iter().all(|v| v.is_finite()) {
            return [f64::NAN; N];
        }
        scale *= inv_s;
    }
    let piv_tol = scale * 1e-13;
    for col in 0..N {
        let mut piv = col;
        let mut piv_abs = m[col][col].abs();
        for (row, r_slice) in m.iter().enumerate().skip(col + 1) {
            let v = r_slice[col].abs();
            if v > piv_abs {
                piv_abs = v;
                piv = row;
            }
        }
        m.swap(col, piv);
        r.swap(col, piv);
        let d = m[col][col];
        if !d.is_finite() || d.abs() <= piv_tol {
            return [f64::NAN; N];
        }
        let (top, bot) = m.split_at_mut(col + 1);
        let piv_row = &top[col];
        for (off, row_slice) in bot.iter_mut().enumerate() {
            let row = col + 1 + off;
            let f = row_slice[col] / d;
            for (dst, &pk) in row_slice[col..].iter_mut().zip(&piv_row[col..]) {
                *dst -= f * pk;
            }
            r[row] -= f * r[col];
        }
    }
    let mut x = [0.0; N];
    for i in (0..N).rev() {
        let mut s = r[i];
        for k in i + 1..N {
            s -= m[i][k] * x[k];
        }
        let d = m[i][i];
        if !d.is_finite() || d.abs() <= piv_tol {
            return [f64::NAN; N];
        }
        let xi = s / d;
        if !xi.is_finite() {
            return [f64::NAN; N];
        }
        x[i] = xi;
    }
    x
}

/// Ejecuta `work(idx, item)` sobre `items` en un pool de hilos acotado por `available_parallelism()`
/// en destino nativo (y secuencialmente en `wasm32`), preservando el orden de salida sin `.unwrap()`.
#[cfg(not(target_arch = "wasm32"))]
pub fn par_map_indexed<T: Sync, R: Send, F: Fn(usize, &T) -> R + Sync>(items: &[T], work: F) -> Vec<R> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let total = items.len();
    if total == 0 {
        return Vec::new();
    }
    let n_threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(total)
        .max(1);
    if n_threads <= 1 {
        return items.iter().enumerate().map(|(idx, item)| work(idx, item)).collect();
    }
    let next = AtomicUsize::new(0);
    let work_ref = &work;
    let mut slots: Vec<Option<R>> = (0..total).map(|_| None).collect();
    let per_thread_est = total.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let next_ref = &next;
            handles.push(s.spawn(move || {
                let mut local: Vec<(usize, R)> = Vec::with_capacity(per_thread_est);
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    local.push((idx, work_ref(idx, &items[idx])));
                }
                local
            }));
        }
        let mut first_panic: Option<Box<dyn std::any::Any + Send>> = None;
        for handle in handles {
            match handle.join() {
                Ok(local) => {
                    for (idx, val) in local {
                        slots[idx] = Some(val);
                    }
                }
                Err(payload) => {
                    if first_panic.is_none() {
                        first_panic = Some(payload);
                    }
                }
            }
        }
        if let Some(payload) = first_panic {
            std::panic::resume_unwind(payload);
        }
    });
    slots.into_iter().flatten().collect()
}

/// Versión secuencial de `par_map_indexed` para `wasm32`.
#[cfg(target_arch = "wasm32")]
pub fn par_map_indexed<T: Sync, R: Send, F: Fn(usize, &T) -> R + Sync>(items: &[T], work: F) -> Vec<R> {
    items.iter().enumerate().map(|(idx, item)| work(idx, item)).collect()
}

/// Ejecuta `work` sobre `items` en un pool de hilos acotado preservando el orden de salida.
pub fn par_map<T: Sync, R: Send, F: Fn(&T) -> R + Sync>(items: &[T], work: F) -> Vec<R> {
    par_map_indexed(items, |_, item| work(item))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_trig_matches_std() {
        let mut x = -12.0f32;
        while x < 12.0 {
            let (c, s) = fast_cos_sin(x);
            assert!((c as f64 - (x as f64).cos()).abs() < 5e-7, "cos {x}");
            assert!((s as f64 - (x as f64).sin()).abs() < 5e-7, "sin {x}");
            assert!(((c as f64 * c as f64 + s as f64 * s as f64) - 1.0).abs() < 3e-7);
            x += 0.0137;
        }
        // Protecciones ante valores extremos y NaN/Inf
        for &bad in &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0e12, -1.0e12] {
            let (c, s) = fast_cos_sin(bad);
            assert!(c.is_finite() && s.is_finite());
            assert!(((c * c + s * s) - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn helpers_edge_cases() {
        assert!(max_propagating_nan(0.0, f64::NAN).is_nan());
        assert!(max_propagating_nan(f64::NAN, 1.0).is_nan());
        assert_eq!(e_eff_sat(f32::INFINITY, 1.0), 1.0);
        assert_eq!(e_eff_sat(1.0e33, 1.0e-6), 1.0e-6);
        assert!((lgamma_approx(0.25).exp() - 3.625_609_908_221_908).abs() < 1e-11);
        assert!(lgamma_approx(0.0).is_nan());
        let (a, b, c) = fit_quadratic(&[1.0, 2.0], &[3.0, 5.0]);
        assert!((a - 1.0).abs() < 1e-12 && (b - 2.0).abs() < 1e-12 && c == 0.0);
    }
}
