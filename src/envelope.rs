//! La ecuación efectiva, aprendida de los datos (§2.29): regresión dispersa (SINDy/PDE-FIND con
//! STRidge) de la envolvente de la banda focalizante en una tira W × 1 de la caminata.
//!
//! - Campo inicial: ruido gaussiano complejo filtrado en k (∝ e^{−(k/k_c)²}), proyectado en el espinor
//!   u(k) de la banda en cada k, con ⟨|φ|²⟩ = ρ̄.
//! - La caminata de la tira con g, E_max y α (el promedio de los 4 vecinos de una tira de altura 1 es
//!   E + ∂²E/4), sin tope.
//! - Envolvente φ(x, t) = Σ_k u(k)†ψ_k e^{ikx}, demodulada con e^{imt}; ∂_tφ por diferencias centradas
//!   de 5 puntos y derivadas espaciales en Fourier.
//! - Biblioteca {φ, −i∂φ, ∂²φ, i∂³φ, ∂⁴φ, ρφ, ρ²φ, ρ³φ, (∂²ρ)φ, iρφ, i∂²φ} con coeficientes reales (se
//!   ajustan a la vez la parte real y la imaginaria), por ecuaciones normales con las columnas
//!   normalizadas, y STRidge con un umbral de 10⁻³·‖i∂_tφ‖.

use crate::analog::track_band;
use crate::fftn::{plan_fft_forward_f64, plan_fft_inverse_f64};
use crate::linalg::{solve_linear_dense, C};
use crate::rng::SplitMix64;
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

pub const N_TERMS: usize = 11;
const W: usize = 2048;
const RHO: f64 = 0.02;
const K_C: f64 = 0.2;
const T0: usize = 40;
const NT: usize = 60;

#[inline(always)]
fn cz() -> C {
    C::new(0.0, 0.0)
}

/// Mínimos cuadrados restringidos a `active` sobre las ecuaciones normales (g, h) con regularización Ridge.
fn lstsq_subset(g: &[f64], h: &[f64], active: &[bool]) -> [f64; N_TERMS] {
    let idx: Vec<usize> = (0..N_TERMS).filter(|&i| active[i]).collect();
    let n = idx.len();
    let mut x = [0.0; N_TERMS];
    if n == 0 {
        return x;
    }
    let gs: Vec<f64> = idx.iter().flat_map(|&i| idx.iter().map(move |&j| g[i * N_TERMS + j])).collect();
    let hs: Vec<f64> = idx.iter().map(|&i| h[i]).collect();
    if let Some(sol) = solve_linear_dense(gs, hs, 1e-12) {
        for (k, &i) in idx.iter().enumerate() {
            x[i] = sol[k];
        }
    }
    x
}

/// Coeficientes de la biblioteca, residuo relativo, m* y E_max (14 valores).
pub(crate) fn discover(m: f64, g: f64, emax: f64, alpha: f64, seed: u64) -> Vec<f64> {
    discover_cfg(m, g, emax, alpha, RHO, K_C, seed)
}

/// Versión parametrizada de `discover` con densidad media `rho_bar` y ancho espectral `k_c`
/// configurables (Fase 14: diagnóstico de complejidad efectiva EFT).
pub(crate) fn discover_cfg(m: f64, g: f64, emax: f64, alpha: f64, rho_bar: f64, k_c: f64, seed: u64) -> Vec<f64> {
    // espinores de la banda focalizante en la rejilla de la tira
    let half = W / 2;
    let pos: Vec<f64> = (0..=half).map(|j| 2.0 * PI * j as f64 / W as f64).collect();
    let neg: Vec<f64> = (1..(W - half)).map(|j| -2.0 * PI * j as f64 / W as f64).collect();
    let mut us = vec![[cz(); 4]; W];
    for (j, (u, _)) in track_band(m, 1, &pos).into_iter().enumerate() {
        us[j] = [u[0], u[1], u[2], u[3]];
    }
    for (j, (u, _)) in track_band(m, 1, &neg).into_iter().enumerate() {
        us[W - 1 - j] = [u[0], u[1], u[2], u[3]];
    }
    let kv: Vec<f64> = (0..W).map(|j| 2.0 * PI * (if j < half { j as f64 } else { j as f64 - W as f64 }) / W as f64).collect();
    let fwd = plan_fft_forward_f64(W);
    let inv = plan_fft_inverse_f64(W);
    let scratch_len = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len()).max(1);
    let mut scratch = vec![cz(); scratch_len];
    let inv_w = 1.0 / W as f64;
    // campo inicial de la banda
    let mut rng = SplitMix64::new(seed ^ 0x5EED_E17E);
    let mut ak: Vec<C> = (0..W).map(|j| C::new(rng.gauss(), rng.gauss()) * (-(kv[j] / k_c).powi(2)).exp()).collect();
    let mut phi0 = ak.clone();
    inv.process_with_scratch(&mut phi0, &mut scratch);
    let mean: f64 = phi0.iter().map(|z| (z * inv_w).norm_sqr()).sum::<f64>() * inv_w;
    let scale = (rho_bar / mean.max(1e-30)).sqrt();
    for z in ak.iter_mut() {
        *z *= scale; // amplitudes en k del φ normalizado (la ifft lleva 1/W)
    }
    let mut psi = vec![[cz(); 4]; W];
    let mut chan = vec![cz(); W];
    for c in 0..4 {
        for (j, dst) in chan.iter_mut().enumerate() {
            *dst = ak[j] * us[j][c];
        }
        inv.process_with_scratch(&mut chan, &mut scratch);
        for (dst, &val) in psi.iter_mut().zip(&chan) {
            dst[c] = val * inv_w;
        }
    }
    // evolución y envolventes demoduladas en t = T0 − 2 … T0 + NT + 1
    let (cm, sm) = (m.cos(), m.sin());
    let isn = C::new(0.0, sm);
    let mut frames: Vec<Vec<C>> = Vec::with_capacity(NT + 4);
    let mut ee = vec![0.0; W];
    let mut tmp = vec![[cz(); 4]; W];
    let mut chans = [vec![cz(); W], vec![cz(); W], vec![cz(); W], vec![cz(); W]];
    for t in 0..T0 + NT + 2 {
        if t + 2 >= T0 {
            for (c, ch) in chans.iter_mut().enumerate() {
                for (dst, p) in ch.iter_mut().zip(&psi) {
                    *dst = p[c];
                }
                fwd.process_with_scratch(ch, &mut scratch);
            }
            let mut ph: Vec<C> = (0..W).map(|j| (0..4).map(|c| us[j][c].conj() * chans[c][j]).sum::<C>()).collect();
            inv.process_with_scratch(&mut ph, &mut scratch);
            let dm = C::new((m * t as f64).cos(), (m * t as f64).sin()) * inv_w;
            for z in &mut ph {
                *z *= dm;
            }
            frames.push(ph);
        }
        for (e_out, p) in ee.iter_mut().zip(&psi) {
            let e: f64 = p.iter().map(|z| z.norm_sqr()).sum();
            *e_out = e / (1.0 + e / emax);
        }
        for x in 0..W {
            let xp = if x + 1 == W { 0 } else { x + 1 };
            let xm = if x == 0 { W - 1 } else { x - 1 };
            let wnl = if alpha != 0.0 { (1.0 - alpha) * ee[x] + alpha * (ee[xm] + ee[xp] + 2.0 * ee[x]) / 4.0 } else { ee[x] };
            let rot = C::new((g * wnl).cos(), (g * wnl).sin()); // e^{−iθ}, θ = −g·w
            let p = psi[x];
            let s = (p[0] + p[1] + p[2] + p[3]) * 0.5;
            for c in 0..4 {
                tmp[x][c] = (p[c] * cm - isn * (s - p[c])) * rot;
            }
        }
        for (x, dst) in psi.iter_mut().enumerate() {
            let xp = if x + 1 == W { 0 } else { x + 1 };
            let xm = if x == 0 { W - 1 } else { x - 1 };
            *dst = [tmp[x][0], tmp[x][1], tmp[xp][2], tmp[xm][3]];
        }
    }
    // ecuaciones normales de la regresión (FFT directa de f una sola vez por frame y Nyquist nulo en derivadas impares)
    let mut gm = [0.0f64; N_TERMS * N_TERMS];
    let mut hv = [0.0f64; N_TERMS];
    let mut bb = 0.0f64;
    let deriv_from_hat = |fhat: &[C], n: u32, out: &mut [C], scratch_buf: &mut [C]| {
        let odd = !n.is_multiple_of(2);
        for (j, (dst, &fh)) in out.iter_mut().zip(fhat).enumerate() {
            if odd && j == half {
                *dst = cz();
            } else {
                let k = kv[j];
                let fac = match n {
                    1 => C::new(0.0, k),
                    2 => C::new(-k * k, 0.0),
                    3 => C::new(0.0, -k * k * k),
                    4 => C::new(k * k * k * k, 0.0),
                    _ => C::new(0.0, k).powi(n as i32),
                };
                *dst = fh * fac * inv_w;
            }
        }
        inv.process_with_scratch(out, scratch_buf);
    };
    let mut fhat = vec![cz(); W];
    let mut rhat = vec![cz(); W];
    // Reutilizar 5 búferes de un solo frame (~72 KiB en vez de ~8.85 MiB para todos los NT frames, M-11).
    let mut d1 = vec![cz(); W];
    let mut d2 = vec![cz(); W];
    let mut d3 = vec![cz(); W];
    let mut d4 = vec![cz(); W];
    let mut r2_re = vec![0.0f64; W];
    let mut r = vec![cz(); W];
    let mut r2 = vec![cz(); W];
    let i1 = C::new(0.0, 1.0);
    for i in 2..2 + NT {
        let f = &frames[i];
        fhat.copy_from_slice(f);
        fwd.process_with_scratch(&mut fhat, &mut scratch);
        deriv_from_hat(&fhat, 1, &mut d1, &mut scratch);
        deriv_from_hat(&fhat, 2, &mut d2, &mut scratch);
        deriv_from_hat(&fhat, 3, &mut d3, &mut scratch);
        deriv_from_hat(&fhat, 4, &mut d4, &mut scratch);
        for (dst, &z) in r.iter_mut().zip(f) {
            *dst = C::new(z.norm_sqr(), 0.0);
        }
        rhat.copy_from_slice(&r);
        fwd.process_with_scratch(&mut rhat, &mut scratch);
        deriv_from_hat(&rhat, 2, &mut r2, &mut scratch);
        for (dst, &z) in r2_re.iter_mut().zip(&r2) {
            *dst = z.re;
        }
        for x in 0..W {
            let dt = (-frames[i + 2][x] + frames[i + 1][x] * 8.0 - frames[i - 1][x] * 8.0 + frames[i - 2][x]) / 12.0;
            let b = i1 * dt;
            let rx = r[x].re;
            let lib = [
                f[x],
                -i1 * d1[x],
                d2[x],
                i1 * d3[x],
                d4[x],
                f[x] * rx,
                f[x] * (rx * rx),
                f[x] * (rx * rx * rx),
                f[x] * r2_re[x],
                i1 * f[x] * rx,
                i1 * d2[x],
            ];
            for part in 0..2 {
                let col = |z: C| if part == 0 { z.re } else { z.im };
                let row: [f64; N_TERMS] = std::array::from_fn(|k| col(lib[k]));
                let bv = col(b);
                for a in 0..N_TERMS {
                    hv[a] += row[a] * bv;
                    for c in a..N_TERMS {
                        gm[a * N_TERMS + c] += row[a] * row[c];
                    }
                }
                bb += bv * bv;
            }
        }
    }
    for a in 0..N_TERMS {
        for c in (a + 1)..N_TERMS {
            gm[c * N_TERMS + a] = gm[a * N_TERMS + c];
        }
    }
    // STRidge con las columnas normalizadas
    let nrm: [f64; N_TERMS] = std::array::from_fn(|i| gm[i * N_TERMS + i].sqrt().max(1e-300));
    let gn: [f64; N_TERMS * N_TERMS] = std::array::from_fn(|k| gm[k] / (nrm[k / N_TERMS] * nrm[k % N_TERMS]));
    let hn: [f64; N_TERMS] = std::array::from_fn(|i| hv[i] / nrm[i]);
    let lam = 1e-3 * bb.sqrt();
    let mut active = [true; N_TERMS];
    let mut xn = lstsq_subset(&gn, &hn, &active);
    for _ in 0..10 {
        let mut changed = false;
        for k in 0..N_TERMS {
            if active[k] && xn[k].abs() < lam {
                active[k] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        xn = lstsq_subset(&gn, &hn, &active);
    }
    let x: [f64; N_TERMS] = std::array::from_fn(|k| if active[k] { xn[k] / nrm[k] } else { 0.0 });
    // Residuo relativo directo ||Ax − b||₂ / ||b||₂ recalculando solo los términos activos tras STRidge
    let need_d1 = x[1] != 0.0;
    let need_d2 = x[2] != 0.0 || x[10] != 0.0;
    let need_d3 = x[3] != 0.0;
    let need_d4 = x[4] != 0.0;
    let need_r2 = x[8] != 0.0;
    let need_fhat = need_d1 || need_d2 || need_d3 || need_d4;
    let res = if bb > 1e-30 {
        let mut res_sq = 0.0f64;
        for i in 2..2 + NT {
            let f = &frames[i];
            if need_fhat {
                fhat.copy_from_slice(f);
                fwd.process_with_scratch(&mut fhat, &mut scratch);
                if need_d1 {
                    deriv_from_hat(&fhat, 1, &mut d1, &mut scratch);
                }
                if need_d2 {
                    deriv_from_hat(&fhat, 2, &mut d2, &mut scratch);
                }
                if need_d3 {
                    deriv_from_hat(&fhat, 3, &mut d3, &mut scratch);
                }
                if need_d4 {
                    deriv_from_hat(&fhat, 4, &mut d4, &mut scratch);
                }
            }
            if need_r2 {
                for (dst, &z) in rhat.iter_mut().zip(f) {
                    *dst = C::new(z.norm_sqr(), 0.0);
                }
                fwd.process_with_scratch(&mut rhat, &mut scratch);
                deriv_from_hat(&rhat, 2, &mut r2, &mut scratch);
                for (dst, &z) in r2_re.iter_mut().zip(&r2) {
                    *dst = z.re;
                }
            }
            for xi in 0..W {
                let dt = (-frames[i + 2][xi] + frames[i + 1][xi] * 8.0 - frames[i - 1][xi] * 8.0 + frames[i - 2][xi]) / 12.0;
                let b = i1 * dt;
                let fx = f[xi];
                let rx = fx.norm_sqr();
                let mut pred = fx * x[0];
                if need_d1 {
                    pred += (-i1 * d1[xi]) * x[1];
                }
                if x[2] != 0.0 {
                    pred += d2[xi] * x[2];
                }
                if need_d3 {
                    pred += (i1 * d3[xi]) * x[3];
                }
                if need_d4 {
                    pred += d4[xi] * x[4];
                }
                pred += fx * (rx * x[5] + rx * rx * x[6] + rx * rx * rx * x[7]);
                if need_r2 {
                    pred += fx * (r2_re[xi] * x[8]);
                }
                if x[9] != 0.0 {
                    pred += (i1 * fx * rx) * x[9];
                }
                if x[10] != 0.0 {
                    pred += (i1 * d2[xi]) * x[10];
                }
                res_sq += (pred - b).norm_sqr();
            }
        }
        (res_sq / bb).sqrt()
    } else {
        0.0
    };
    let mstar = if x[2] != 0.0 { -1.0 / (2.0 * x[2]) } else { f64::NAN };
    let emax_fit = if x[6] != 0.0 { -x[5] / x[6] } else { f64::NAN };
    let mut out = Vec::with_capacity(N_TERMS + 3);
    out.extend_from_slice(&x);
    out.extend_from_slice(&[res, mstar, emax_fit]);
    out
}

/// Regresión dispersa sin estado de la ecuación efectiva de la envolvente (Fase 12).
pub fn run_discover_envelope_equation(m: f32, g: f32, alpha: f32, seed: u32) -> Vec<f64> {
    let m = if m.is_finite() { (m as f64).clamp(0.05, 1.5) } else { 0.5 };
    let g = if g.is_finite() { (g as f64).clamp(-1.0, 1.0) } else { 0.1 };
    let alpha = if alpha.is_finite() { (alpha as f64).clamp(0.0, 1.0) } else { 0.0 };
    discover(m, g, 1.0, alpha, seed as u64)
}

/// Diagnóstico sin estado de complejidad efectiva / compresión EFT (Fase 14).
pub fn run_envelope_eft_complexity(m: f32, g: f32, alpha: f32, rho_bar: f32, k_c: f32, seed: u32) -> Vec<f64> {
    let mf = if m.is_finite() { (m as f64).clamp(0.05, 1.5) } else { 0.5 };
    let gf = if g.is_finite() { (g as f64).clamp(-1.0, 1.0) } else { 0.1 };
    let af = if alpha.is_finite() { (alpha as f64).clamp(0.0, 1.0) } else { 0.0 };
    let rh = if rho_bar.is_finite() { (rho_bar as f64).clamp(1e-4, 2.0) } else { RHO };
    let kc = if k_c.is_finite() { (k_c as f64).clamp(0.03, 1.5) } else { K_C };
    let res = discover_cfg(mf, gf, 1.0, af, rh, kc, seed as u64);
    let active = res[..N_TERMS].iter().filter(|&&v| v != 0.0).count() as f64;
    let rel = res[11];
    let n_obs = (2 * NT * W) as f64;
    let bic = n_obs * (rel * rel + 1e-30).ln() + active * n_obs.ln();
    let compression = -(rel + 1e-15).log10() / active.max(1.0);
    let m_pred = 2.0 * mf.tan();
    let err_m = if res[12].is_finite() { (res[12] / m_pred - 1.0).abs() } else { f64::NAN };
    let err_g = if gf.abs() > 1e-12 { (-res[5] / gf - 1.0).abs() } else { res[5].abs() };
    let floquet = crate::analog::parametric_rate_impl(mf, gf, rh, 1.0, 1, 256, 0.0).0;
    vec![active, rel, bic, compression, err_m, err_g, floquet]
}

/// Exportación WASM libre (sin estado) de `discover_envelope_equation`.
#[wasm_bindgen]
pub fn batch_discover_envelope_equation(m: f32, g: f32, alpha: f32, seed: u32) -> Vec<f64> {
    run_discover_envelope_equation(m, g, alpha, seed)
}

/// Exportación WASM libre (sin estado) de `envelope_eft_complexity`.
#[wasm_bindgen]
pub fn batch_envelope_eft_complexity(m: f32, g: f32, alpha: f32, rho_bar: f32, k_c: f32, seed: u32) -> Vec<f64> {
    run_envelope_eft_complexity(m, g, alpha, rho_bar, k_c, seed)
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.29: regresión dispersa en la tira de 2048 celdas (ρ̄ = 0,02, k_c = 0,2, pasos 40–99): los 11
    /// coeficientes de {φ, −i∂φ, ∂²φ, i∂³φ, ∂⁴φ, ρφ, ρ²φ, ρ³φ, (∂²ρ)φ, iρφ, i∂²φ} (0 = descartado por
    /// STRidge), el residuo relativo, m* = −1/(2·c_∂²) y E_max = −c_ρφ/c_ρ²φ (E_max = 1 en la caminata).
    pub fn discover_envelope_equation(&self, m: f32, g: f32, alpha: f32, seed: u32) -> Vec<f64> {
        run_discover_envelope_equation(m, g, alpha, seed)
    }

    /// Fase 14: diagnóstico de complejidad efectiva (compresión EFT frente a la microdinámica)
    /// variando densidad `rho_bar` y corte espectral `k_c`.
    /// Devuelve `[terminos_activos, residuo_rel, bic, compresion_eft, err_m_estrella, err_g, tasa_floquet]`.
    pub fn envelope_eft_complexity(&self, m: f32, g: f32, alpha: f32, rho_bar: f32, k_c: f32, seed: u32) -> Vec<f64> {
        run_envelope_eft_complexity(m, g, alpha, rho_bar, k_c, seed)
    }
}
