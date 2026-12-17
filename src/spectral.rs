//! Espectro por autocorrelación (§2.10) y población de la banda +1 de la caminata de Dirac.
//! c(t) = ⟨ψ₀|ψ(t)⟩ se acumula en cada paso (hasta 8192) y S(ω) = |FFT(c·Hann)|² con relleno ×4:
//! los picos son las cuasi-energías del paso (niveles de Landau sin diagonalizar ninguna matriz).

use crate::dirac2d::{dirac2d_matrix, su2_band};
use crate::fftn::{fft_1d_with_scratch, try_plan_fft_inverse_f64};
use crate::rng::SplitMix64;
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

pub const AUTOCORR_MAX: usize = 8192;

pub struct AutoCorr {
    pub active: bool,
    pub psi0: Vec<f32>,
    pub c: Vec<Complex<f64>>,
    pub count: usize,
    pub spec: Vec<f32>,
    pub spec_f64: Vec<f64>,
    pub spec_count: usize,
    pub bins: usize,
}

impl AutoCorr {
    pub fn new() -> Self {
        AutoCorr {
            active: false,
            psi0: Vec::new(),
            c: Vec::new(),
            count: 0,
            spec: Vec::new(),
            spec_f64: Vec::new(),
            spec_count: 0,
            bins: 0,
        }
    }

    pub fn ensure_buf(&mut self) {
        if self.c.len() != AUTOCORR_MAX {
            self.c.resize(AUTOCORR_MAX, Complex::new(0.0, 0.0));
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// ⟨ψ₀|ψ⟩ con el estado guardado.
    pub(crate) fn overlap_with_psi0(&self) -> Complex<f64> {
        let p0 = &self.autocorr.psi0;
        let p = &self.buffer_read;
        let len = p0.len().min(p.len());
        let (mut re, mut im) = (0.0f64, 0.0f64);
        let mut k = 0;
        while k + 1 < len {
            let (a, b) = (p0[k] as f64, p0[k + 1] as f64);
            let (c, d) = (p[k] as f64, p[k + 1] as f64);
            // conj(a + ib)·(c + id)
            re += a * c + b * d;
            im += a * d - b * c;
            k += 2;
        }
        Complex::new(re, im)
    }

    /// Acumula c(t) tras cada paso (si está activo).
    pub(crate) fn autocorr_record(&mut self) {
        if self.autocorr.active && self.autocorr.count < AUTOCORR_MAX {
            self.autocorr.ensure_buf();
            let v = self.overlap_with_psi0();
            let k = self.autocorr.count;
            self.autocorr.c[k] = v;
            self.autocorr.count += 1;
        }
    }

    /// Fracción de la norma en la banda +1 del Dirac 2D con A uniforme (U(k − qA)); −1 si A no es uniforme.
    pub(crate) fn band_population_2d(&mut self) -> f64 {
        let n = self.n;
        let (w, h) = (self.w, self.h);
        let (mut ax, mut ay) = (0.0, 0.0);
        if self.em.mode != 0 && self.em.a.len() >= 2 * n {
            ax = self.em.a[0];
            ay = self.em.a[n];
            for i in 0..n {
                if (self.em.a[i] - ax).abs() > 1e-9 || (self.em.a[n + i] - ay).abs() > 1e-9 {
                    return -1.0;
                }
            }
        }
        let q = if self.em.mode != 0 { self.em.q } else { 0.0 };
        let nco = self.ncol.max(1);
        let stride = self.stride();
        if self.nc < 2 || self.buffer_read.len() < n * stride {
            return 0.0;
        }
        let mut up = std::mem::take(&mut self.cbuf);
        let mut dn = std::mem::take(&mut self.em.cbuf);
        if !crate::util::try_resize_vec(&mut up, n, Complex::new(0.0, 0.0))
            || !crate::util::try_resize_vec(&mut dn, n, Complex::new(0.0, 0.0))
        {
            self.cbuf = up;
            self.em.cbuf = dn;
            return 0.0;
        }
        let Some(mut fft) = self.take_fft() else {
            self.cbuf = up;
            self.em.cbuf = dn;
            return 0.0;
        };
        let m = self.mass as f64;
        let (mut tot, mut plus) = (0.0, 0.0);
        for col in 0..nco {
            for i in 0..n {
                let o_u = i * stride + 2 * col;
                let o_d = i * stride + 2 * (nco + col);
                up[i] = Complex::new(self.buffer_read[o_u] as f64, self.buffer_read[o_u + 1] as f64);
                dn[i] = Complex::new(self.buffer_read[o_d] as f64, self.buffer_read[o_d + 1] as f64);
            }
            fft.forward(&mut up);
            fft.forward(&mut dn);
            for i in 0..n {
                let (x, y, _) = self.coords(i);
                let kx = crate::fftn::wavenumber(x, w);
                let ky = crate::fftn::wavenumber(y, h);
                let (_, v) = su2_band(&dirac2d_matrix(m, kx - q * ax, ky - q * ay), 1);
                let ov = v[0].conj() * up[i] + v[1].conj() * dn[i];
                plus += ov.norm_sqr();
                tot += up[i].norm_sqr() + dn[i].norm_sqr();
            }
        }
        self.fft = Some(fft);
        self.cbuf = up;
        self.em.cbuf = dn;
        if tot > 0.0 {
            plus / tot
        } else {
            0.0
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.10: guarda ψ₀ normalizado (Dirac: ruido blanco; materia: ruido suavizado con el box-blur
    /// de la sopa de radio 4, la banda focalizante) y empieza a acumular c(t) = ⟨ψ₀|ψ(t)⟩.
    /// Reemplaza el campo por ψ₀.
    pub fn start_autocorrelation(&mut self, seed: u32) {
        if self.sw.active {
            self.start_spinor_autocorrelation(seed, 0.0, 0.0, 0.0, 0.0, false);
            return;
        }
        if !self.has_matter_read() {
            return;
        }
        let n = self.n;
        let namp = self.namp();
        let stride = self.stride();
        let Some(total_len) = n.checked_mul(stride) else {
            return;
        };
        if !self.check_mode_budget(total_len.checked_mul(std::mem::size_of::<f32>()), "la autocorrelación") {
            return;
        }
        let Some(mut psi0_buf) = crate::util::try_alloc_vec(total_len, 0.0f32) else {
            self.set_message("Memoria insuficiente para iniciar la autocorrelación.");
            return;
        };
        self.autocorr.ensure_buf();
        let mut rng = SplitMix64::new(seed as u64 ^ 0xAC0F);
        let dirac = self.scenario != 0 && self.scenario != 1;
        if dirac {
            for v in self.buffer_read.iter_mut().take(total_len) {
                *v = rng.gauss() as f32;
            }
        } else {
            let had_write = self.buffer_write.len() >= 2 * n;
            let mut field = if had_write {
                std::mem::take(&mut self.buffer_write)
            } else {
                let Some(f) = crate::util::try_alloc_vec(2 * n, 0.0f32) else {
                    self.set_message("Memoria insuficiente para iniciar la autocorrelación.");
                    return;
                };
                f
            };
            for v in field.iter_mut().take(2 * n) {
                *v = rng.gauss() as f32;
            }
            let mut line = vec![0.0f32; 2 * self.w.max(self.h).max(self.d)];
            for axis in 0..self.dim {
                for _ in 0..3 {
                    self.box_blur_axis(&mut field, &mut line, axis, 4);
                }
            }
            let inv = 1.0 / (namp.max(1) as f32).sqrt();
            for i in 0..n {
                let re = field[2 * i] * inv;
                let im = field[2 * i + 1] * inv;
                let b = i * stride;
                for k in 0..namp {
                    self.buffer_read[b + 2 * k] = re;
                    self.buffer_read[b + 2 * k + 1] = im;
                }
            }
            if had_write {
                field[..2 * n].fill(0.0);
                self.buffer_write = field;
            }
        }
        for i in 0..n {
            if self.has_walls && self.wall[i] != 0 {
                let b = i * stride;
                self.buffer_read[b..b + stride].fill(0.0);
            }
        }
        let norm: f64 = self.buffer_read[..total_len].iter().map(|v| (*v as f64).powi(2)).sum();
        if norm.is_finite() && norm > 0.0 {
            let s = (1.0 / norm).sqrt() as f32;
            for v in self.buffer_read[..total_len].iter_mut() {
                *v *= s;
            }
        } else if !norm.is_finite() {
            // Normalización reescalada cuando `norm` desborda a +Inf (evita Inf * 0.0 = NaN, P2-12).
            let max_abs = self.buffer_read[..total_len]
                .iter()
                .map(|&v| if v.is_finite() { (v as f64).abs() } else { 0.0 })
                .fold(0.0f64, f64::max);
            if max_abs > 0.0 {
                let inv_m = 1.0 / max_abs;
                let scaled_norm: f64 = self.buffer_read[..total_len]
                    .iter()
                    .map(|&v| if v.is_finite() { (v as f64 * inv_m).powi(2) } else { 0.0 })
                    .sum();
                let s = if scaled_norm.is_finite() && scaled_norm > 0.0 {
                    inv_m / scaled_norm.sqrt()
                } else {
                    0.0
                };
                for v in self.buffer_read[..total_len].iter_mut() {
                    *v = if v.is_finite() { (*v as f64 * s) as f32 } else { 0.0 };
                }
            } else {
                self.buffer_read[..total_len].fill(0.0);
            }
        } else {
            self.buffer_read[..total_len].fill(0.0);
        }
        psi0_buf.copy_from_slice(&self.buffer_read[..total_len]);
        self.autocorr.psi0 = psi0_buf;
        self.autocorr.count = 0;
        self.autocorr.spec_count = 0;
        self.autocorr.bins = 0;
        self.autocorr.active = true;
        self.autocorr_record();
    }

    /// Sigue acumulando c(t) con el estado actual como ψ₀ (sin reemplazar el campo).
    pub fn start_autocorrelation_from_current(&mut self) {
        if self.sw.active {
            self.sw_mirror();
        }
        if !self.has_matter_read() {
            return;
        }
        let Some(n) = self.n.checked_mul(self.stride()) else {
            return;
        };
        if !self.check_mode_budget(n.checked_mul(std::mem::size_of::<f32>()), "la autocorrelación") {
            return;
        }
        let Some(mut psi0_buf) = crate::util::try_alloc_vec(n, 0.0f32) else {
            self.set_message("Memoria insuficiente para iniciar la autocorrelación.");
            return;
        };
        self.autocorr.ensure_buf();
        let norm: f64 = self.buffer_read[..n].iter().map(|v| (*v as f64).powi(2)).sum();
        let s = if norm > 0.0 { (1.0 / norm).sqrt() as f32 } else { 0.0 };
        for (dst, &src) in psi0_buf.iter_mut().zip(&self.buffer_read[..n]) {
            *dst = src * s;
        }
        self.autocorr.psi0 = psi0_buf;
        self.autocorr.count = 0;
        self.autocorr.spec_count = 0;
        self.autocorr.bins = 0;
        self.autocorr.active = true;
        self.autocorr_record();
    }

    /// Dirac 3D y Weyl: ψ₀ = ruido blanco (f64) normalizado, solo en las celdas a menos de `radius`
    /// de (x₀, y₀, z₀) si radius > 0 (en 3D con `uniform_z`, a menos de radius del eje paralelo a z),
    /// y uniforme en z si `uniform_z` (k_z = 0). Reemplaza el campo por ψ₀ y empieza a acumular c(t).
    pub fn start_spinor_autocorrelation(&mut self, seed: u32, x0: f32, y0: f32, z0: f32, radius: f32, uniform_z: bool) {
        if !(x0.is_finite() && y0.is_finite() && z0.is_finite() && radius.is_finite()) {
            return;
        }
        if !self.sw.active {
            self.start_autocorrelation(seed);
            return;
        }
        let n = self.n;
        let st = 2 * self.sw_namp();
        let Some(need) = n.checked_mul(st) else {
            return;
        };
        if st == 0 || self.sw.psi.len() < need || self.buffer_read.len() < need {
            return;
        }
        if !self.check_mode_budget(need.checked_mul(std::mem::size_of::<f32>()), "la autocorrelación de espinores") {
            return;
        }
        let Some(mut psi0_buf) = crate::util::try_alloc_vec(need, 0.0f32) else {
            self.set_message("Memoria insuficiente para iniciar la autocorrelación.");
            return;
        };
        self.autocorr.ensure_buf();
        // Limpiar partículas previas (modo multiparticula `distinct`) para que `c(t)` mida `sw.psi`
        self.sw.parts.clear();
        self.sw.part_centers.clear();
        self.sw.part_flux.clear();
        self.sw.flux = [0.0; 3];
        let mut rng = SplitMix64::new(seed as u64 ^ 0xAC0F);
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        let plane = self.w * self.h;
        for v in self.sw.psi.iter_mut() {
            *v = 0.0;
        }
        for i in 0..n {
            let (x, y, z) = self.coords(i);
            if radius > 0.0 {
                let dx = crate::util::min_image(x as f64 - x0 as f64, w);
                let dy = crate::util::min_image(y as f64 - y0 as f64, h);
                let dz = if self.dim == 3 && !uniform_z { crate::util::min_image(z as f64 - z0 as f64, d) } else { 0.0 };
                if dx * dx + dy * dy + dz * dz > (radius as f64).powi(2) {
                    continue;
                }
            }
            if uniform_z && z > 0 {
                let src = (i % plane) * st;
                for k in 0..st {
                    self.sw.psi[i * st + k] = self.sw.psi[src + k];
                }
                continue;
            }
            for k in 0..st {
                self.sw.psi[i * st + k] = rng.gauss();
            }
        }
        if self.has_walls && self.wall.len() >= n {
            for i in 0..n {
                if self.wall[i] != 0 {
                    for k in 0..st {
                        self.sw.psi[i * st + k] = 0.0;
                    }
                }
            }
        }
        let norm: f64 = self.sw.psi.iter().map(|v| v * v).sum();
        let s = if norm > 0.0 { 1.0 / norm.sqrt() } else { 0.0 };
        for v in self.sw.psi.iter_mut() {
            *v *= s;
        }
        self.sw_mirror();
        psi0_buf.copy_from_slice(&self.buffer_read[..need]);
        self.autocorr.psi0 = psi0_buf;
        self.autocorr.count = 0;
        self.autocorr.spec_count = 0;
        self.autocorr.bins = 0;
        self.autocorr.active = true;
        self.autocorr_record();
    }

    pub fn stop_autocorrelation(&mut self) {
        self.autocorr.active = false;
        self.autocorr.psi0.clear();
        self.autocorr.psi0.shrink_to_fit();
    }

    pub fn autocorrelation_length(&self) -> u32 {
        self.autocorr.count as u32
    }

    /// S(ω) = |Σ_t c(t)·Hann(t)·e^{iωt}|² con relleno de ceros a la siguiente potencia de 2 ≥ 4·nt;
    /// devuelve el número de bins. Los pares [ω, S(ω)] quedan en `autocorrelation_spectrum_ptr`,
    /// con ω ∈ [−π, π) creciente. El resultado se cachea por `spec_count` y el relleno potencia de 2
    /// garantiza FFT Cooley–Tukey O(N log N) y acota la caché interna de planes de `FftPlanner`.
    pub fn autocorrelation_spectrum(&mut self) -> u32 {
        let nt = self.autocorr.count;
        if nt < 4 {
            return 0;
        }
        let l = (4 * nt).next_power_of_two();
        if self.autocorr.spec_count == nt && self.autocorr.bins == l && self.autocorr.spec_f64.len() == l {
            return l as u32;
        }
        let mut buf = vec![Complex::new(0.0f64, 0.0); l];
        for (t, dst) in buf.iter_mut().enumerate().take(nt) {
            let wv = 0.5 * (1.0 - (2.0 * PI * t as f64 / (nt - 1) as f64).cos());
            *dst = self.autocorr.c[t] * wv;
        }
        // e^{+iωt}: la transformada inversa sin normalizar reutilizando la caché TLS acotada de `fftn`
        let Some(inv) = try_plan_fft_inverse_f64(l) else {
            return 0;
        };
        let mut scratch = Vec::new();
        if !fft_1d_with_scratch(&inv, &mut buf, &mut scratch) {
            return 0;
        }
        self.autocorr.spec_f64.resize(l, 0.0);
        let mut smax = 0.0f64;
        for (j, dst) in self.autocorr.spec_f64.iter_mut().enumerate().take(l) {
            let src = (j + l / 2) % l;
            let p = buf[src].norm_sqr();
            *dst = p;
            if p.is_finite() {
                smax = smax.max(p);
            }
        }
        // Evitar desbordamiento a +Inf en f32 cuando S(ω) es muy grande
        let scale_f32 = if smax > 1.0e30 { 1.0e30 / smax } else { 1.0 };
        self.autocorr.spec.resize(2 * l, 0.0);
        for (j, &p) in self.autocorr.spec_f64.iter().enumerate().take(l) {
            // orden creciente en ω ∈ [−π, π)
            let src = (j + l / 2) % l;
            let mut om = 2.0 * PI * src as f64 / l as f64;
            if om >= PI {
                om -= 2.0 * PI;
            }
            self.autocorr.spec[2 * j] = om as f32;
            self.autocorr.spec[2 * j + 1] = (p * scale_f32) as f32;
        }
        self.autocorr.bins = l;
        self.autocorr.spec_count = nt;
        l as u32
    }

    /// Peso espectral en [lo, hi]: A(ω) = Σ_{|t|≤T} w(t)·c(t)·e^{iωt} con c(−t) = c(t)* y una ventana
    /// de Hann simétrica (w(0) = 1), integrado analíticamente en [lo, hi] en O(nt) y dividido entre
    /// ∫A dω (= 2π·c(0)): la fracción de ⟨ψ₀|ψ₀⟩ en los estados con cuasi-energía en el intervalo.
    pub fn autocorrelation_weight(&self, lo: f32, hi: f32) -> f64 {
        let nt = self.autocorr.count;
        if nt < 4 || nt > self.autocorr.c.len() || !(lo.is_finite() && hi.is_finite()) {
            return 0.0;
        }
        let lo = (lo as f64).clamp(-PI, PI);
        let hi = (hi as f64).clamp(-PI, PI);
        if hi <= lo {
            return 0.0;
        }
        let c = &self.autocorr.c[..nt];
        let tmax = (nt - 1) as f64;
        // ∫_{lo}^{hi} 2·w(t)·Re[c(t)·e^{iωt}] dω = 2·(w(t)/t)·Im[c(t)·(e^{i·hi·t} − e^{i·lo·t})]
        let mut acc = c[0].re * (hi - lo);
        for (t, &ct) in c.iter().enumerate().skip(1) {
            let tf = t as f64;
            let wt = 0.5 * (1.0 + (PI * tf / (tmax + 1.0)).cos());
            let d_e = Complex::from_polar(1.0, hi * tf) - Complex::from_polar(1.0, lo * tf);
            acc += 2.0 * (wt / tf) * (ct * d_e).im;
        }
        acc / (2.0 * PI * c[0].re.max(1e-300))
    }

    /// Fracción de ∫S(ω) (el espectro de §2.10, |FFT(c·Hann)|²) en ω ∈ [lo, hi]: el "peso
    /// espectral" que se ve en la gráfica. Pesa más los estados con mucho solapamiento (picos
    /// aislados) que la fracción de la norma de `autocorrelation_weight`.
    pub fn autocorrelation_spectrum_fraction(&mut self, lo: f32, hi: f32) -> f64 {
        if !(lo.is_finite() && hi.is_finite()) || hi < lo {
            return 0.0;
        }
        let nb = self.autocorrelation_spectrum() as usize;
        if nb == 0 || self.autocorr.spec_f64.len() < nb {
            return 0.0;
        }
        let (lo64, hi64) = (lo as f64, hi as f64);
        let (mut a, mut t) = (0.0f64, 0.0f64);
        for (j, &s) in self.autocorr.spec_f64.iter().enumerate().take(nb) {
            let src = (j + nb / 2) % nb;
            let mut om = 2.0 * PI * src as f64 / nb as f64;
            if om >= PI {
                om -= 2.0 * PI;
            }
            t += s;
            if om >= lo64 && om <= hi64 {
                a += s;
            }
        }
        if t > 0.0 && t.is_finite() {
            a / t
        } else {
            0.0
        }
    }

    /// Pendiente de −arg c(t) con los valores acumulados (la frecuencia media del estado inicial
    /// mientras |c(t)| no ha decaído; sirve para los relojes de §3.12).
    pub fn autocorrelation_rate(&self) -> f64 {
        let nt = self.autocorr.count;
        if nt < 3 || nt > self.autocorr.c.len() {
            return f64::NAN;
        }
        let c = &self.autocorr.c[..nt];
        let n = nt as f64;
        let mx = 0.5 * (n - 1.0);
        let sxx = n * (n * n - 1.0) / 12.0;
        let mut acc = 0.0f64;
        let mut sxy = 0.0f64;
        if !(c[0].re.is_finite() && c[0].im.is_finite()) {
            return f64::NAN;
        }
        for t in 1..nt {
            if !(c[t].re.is_finite() && c[t].im.is_finite()) {
                return f64::NAN;
            }
            acc += crate::util::wrap_angle(c[t].arg() - c[t - 1].arg());
            sxy += (t as f64 - mx) * acc;
        }
        -(sxy / sxx)
    }

    pub fn autocorrelation_spectrum_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.autocorr.spec)
    }

    /// Número de f32 en `autocorrelation_spectrum_ptr` (2·bins pares [ω, S(ω)]).
    pub fn autocorrelation_spectrum_len(&self) -> u32 {
        self.autocorr.spec.len() as u32
    }

    /// §2.10: fracción de la norma en la banda +1 (escenario Dirac 2D); −1 si A no es uniforme.
    pub fn dirac_band_population(&mut self) -> f64 {
        if self.scenario != 2 || self.dim != 2 {
            return -1.0;
        }
        if self.sw.active {
            return self.spinor_band_population();
        }
        self.band_population_2d()
    }
}
