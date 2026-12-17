//! Por qué el condensado cargado de la caminata no sirve como Higgs (§2.12 y §3.16): un análisis
//! del modo que crece. Se guardan instantáneas de E durante el crecimiento, se busca el (k, ω) con
//! más potencia (FFT espacio-temporal) y se compara con la resonancia ε₀ − ε_b(−k) = ω_fotón(k)
//! (módulo 2π), con las bandas exactas de la caminata lineal y la dispersión del fotón de red.

use crate::fftn::{fft_1d_with_scratch, try_plan_fft_inverse_f64};
use crate::linalg::{eigvals, C};
use crate::util::wrap_angle;
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::collections::VecDeque;
use wasm_bindgen::prelude::*;

/// Límite de memoria total aproximado (~128 MiB en f64) para `ModeCapture::frames`.
const MAX_CAPTURE_FLOATS: usize = 16 * 1024 * 1024;

pub struct ModeCapture {
    pub frames: VecDeque<Vec<f64>>,
    pub max_frames: usize,
}

impl ModeCapture {
    pub fn new() -> Self {
        ModeCapture { frames: VecDeque::new(), max_frames: 256 }
    }
}

impl QuantumSpacetimeUniverse {
    /// Matriz del paso lineal de Grover en el momento k: U(k) = D(k)·C(m), con D la recogida de
    /// cada canal (N ← y+1, S ← y−1, W ← x+1, E ← x−1, F ← z+1, B ← z−1).
    fn grover_matrix(&self, k: [f64; 3]) -> Vec<C> {
        let nc = self.nc_max;
        let (cm, sm) = ((self.mass as f64).cos(), (self.mass as f64).sin());
        let f = 2.0 / nc as f64;
        let src: [[f64; 3]; 6] = [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        let mut u = vec![Complex::new(0.0, 0.0); nc * nc];
        for (r, s_r) in src.iter().enumerate().take(nc) {
            let ph = Complex::from_polar(1.0, k[0] * s_r[0] + k[1] * s_r[1] + k[2] * s_r[2]);
            for c in 0..nc {
                // C(m) = cos m·I − i·sin m·G con G = (2/n_c)·J − I
                let g = f - if r == c { 1.0 } else { 0.0 };
                let coin = Complex::new(if r == c { cm } else { 0.0 }, -sm * g);
                u[r * nc + c] = ph * coin;
            }
        }
        u
    }
}

impl QuantumSpacetimeUniverse {
    /// Cuasi-energías ε_b(k) (ordenadas) de la caminata de Grover lineal en k: U(k)·v = e^{−iε}·v.
    pub fn grover_bands(&self, kx: f32, ky: f32, kz: f32) -> Vec<f64> {
        if !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return Vec::new();
        }
        let nc = self.nc_max;
        let vals = eigvals(self.grover_matrix([kx as f64, ky as f64, kz as f64]), nc);
        let mut w: Vec<f64> = vals.iter().map(|l| -l.arg()).collect();
        w.sort_by(f64::total_cmp);
        w
    }

    pub fn clear_field_snapshots(&mut self) {
        self.modes.frames.clear();
    }
    /// Frecuencia del fotón de red en `f64` (sin cuantización `f32`) para bisección interna.
    pub(crate) fn lattice_photon_omega_f64(&self, kx: f64, ky: f64, kz: f64) -> f64 {
        if !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return f64::NAN;
        }
        let s = self.em.substeps.max(1) as f64;
        let k2 = (kx / 2.0).sin().powi(2)
            + (ky / 2.0).sin().powi(2)
            + if self.dim == 3 { (kz / 2.0).sin().powi(2) } else { 0.0 };
        2.0 * s * ((self.em.kappa.max(0.0).sqrt() / s) * k2.sqrt()).min(1.0).asin()
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Frecuencia del fotón de red en k: 2s·arcsin((√κ/s)·√(Σ_a sin²(k_a/2))).
    pub fn lattice_photon_omega(&self, kx: f32, ky: f32, kz: f32) -> f64 {
        self.lattice_photon_omega_f64(kx as f64, ky as f64, kz as f64)
    }

    /// Guarda una instantánea de E (todos los enlaces) para el análisis del modo que crece.
    pub fn capture_field_snapshot(&mut self) {
        let links = (self.dim * self.n).max(1);
        if links > MAX_CAPTURE_FLOATS / 8 {
            self.set_message("Malla demasiado grande para capturar instantáneas del campo dentro del presupuesto de memoria.");
            return;
        }
        let cap = self.modes.max_frames.min(MAX_CAPTURE_FLOATS / links);
        let projected_frames = self.modes.frames.len().min(cap.saturating_sub(1)) + 1;
        let est = projected_frames
            .checked_mul(links)
            .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()));
        if !self.check_mode_budget(est, "las instantáneas del campo") {
            return;
        }
        while self.modes.frames.len() >= cap {
            self.modes.frames.pop_front();
        }
        let frame = if self.em.e.len() == self.dim * self.n {
            let Some(v) = crate::util::try_clone_slice(&self.em.e) else {
                self.set_message("Memoria insuficiente para capturar una instantánea del campo.");
                return;
            };
            v
        } else {
            let Some(v) = crate::util::try_alloc_vec(self.dim * self.n, 0.0f64) else {
                self.set_message("Memoria insuficiente para capturar una instantánea del campo.");
                return;
            };
            v
        };
        self.modes.frames.push_back(frame);
    }

    /// Modo que crece (2D): [k_x, k_y, ω, fracción longitudinal, ω_fotón(k), desajuste mínimo de
    /// la resonancia ε₀ − ε_b(±k) − ω (módulo 2π), banda]. ε₀ es la cuasi-energía del condensado,
    /// que se pasa medida (`eps0`).
    pub fn analyze_growing_mode(&self, eps0: f32) -> Vec<f64> {
        let nt = self.modes.frames.len();
        if nt < 8 || self.dim != 2 || !eps0.is_finite() {
            return vec![f64::NAN; 7];
        }
        let (w, h, n) = (self.w, self.h, self.n);
        if self.modes.frames.iter().any(|f| f.len() < 2 * n) {
            return vec![f64::NAN; 7];
        }
        // Solo una FFT espacial 2D sobre Z = Ex + i·Ey (ambos reales): por simetría hermítica,
        // |Êx(k)|² + |Êy(k)|² = ½(|Ẑ(k)|² + |Ẑ(−k)|²), reduciendo memoria y CPU a la mitad.
        let last_f = &self.modes.frames[nt - 1];
        let Some(mut fft) = crate::fftn::FftN::try_new(w, h, 1) else {
            return vec![f64::NAN; 7];
        };
        let Some(mut bz) = crate::util::try_alloc_vec(n, Complex::new(0.0f64, 0.0)) else {
            return vec![f64::NAN; 7];
        };
        for (i, slot) in bz.iter_mut().enumerate() {
            *slot = Complex::new(last_f[i], last_f[n + i]);
        }
        fft.forward(&mut bz);
        let mut best = (0.0f64, 1usize, true);
        for i in 1..n {
            let (ix, iy) = (i % w, i / w);
            let mx = if ix == 0 { 0 } else { w - ix };
            let my = if iy == 0 { 0 } else { h - iy };
            let neg_i = my * w + mx;
            let a = bz[i];
            let b = bz[neg_i].conj();
            let px = 0.25 * (a + b).norm_sqr();
            let py = 0.25 * (a - b).norm_sqr();
            let p = px + py;
            if p > best.0 {
                best = (p, i, px > py);
            }
        }
        if !best.0.is_finite() || best.0 <= 0.0 {
            return vec![f64::NAN; 7];
        }
        let i = best.1;
        let use_x = best.2;
        let (ix, iy) = (i % w, i / w);
        let kx = crate::fftn::wavenumber(ix, w);
        let ky = crate::fftn::wavenumber(iy, h);
        // Proyección DFT directa de un único modo (k_x, k_y) sobre 0..nt con tablas de fase 1D (memoria O(1))
        let px: Vec<Complex<f64>> = (0..w).map(|x| Complex::from_polar(1.0, -kx * x as f64)).collect();
        let py: Vec<Complex<f64>> = (0..h).map(|y| Complex::from_polar(1.0, -ky * y as f64)).collect();
        // fracción longitudinal: proyección de Ê sobre d = (1 − e^{−ik_x}, 1 − e^{−ik_y})
        let d = [Complex::new(1.0, 0.0) - Complex::from_polar(1.0, -kx), Complex::new(1.0, 0.0) - Complex::from_polar(1.0, -ky)];
        let dn = d[0].norm_sqr() + d[1].norm_sqr();
        let n_fft = 4096usize.max(nt.next_power_of_two());
        let mut tbuf = vec![Complex::new(0.0f64, 0.0); n_fft];
        let (mut lon, mut tot) = (0.0, 0.0);
        for (t, f) in self.modes.frames.iter().enumerate() {
            let (mut ex_m, mut ey_m) = (Complex::new(0.0, 0.0), Complex::new(0.0, 0.0));
            for (y, &wy) in py.iter().enumerate() {
                let row = y * w;
                let (mut rx, mut ry) = (Complex::new(0.0, 0.0), Complex::new(0.0, 0.0));
                for (x, &wx) in px.iter().enumerate() {
                    let idx = row + x;
                    rx += wx * f[idx];
                    ry += wx * f[n + idx];
                }
                ex_m += wy * rx;
                ey_m += wy * ry;
            }
            // Con Ê(k) = Σ_r e^{-ik·r} E(r) y d_a = 1 − e^{-ik_a}, un campo longitudinal cumple
            // Ê_a ∝ d_a* y su proyección hermítica (d*)† · Ê es d_0·Ê_x + d_1·Ê_y (divergencia).
            let dot = d[0] * ex_m + d[1] * ey_m;
            lon += dot.norm_sqr() / dn.max(1e-300);
            tot += ex_m.norm_sqr() + ey_m.norm_sqr();
            tbuf[t] = if use_x { ex_m } else { ey_m };
        }
        // E real: el modo k y el −k son conjugados; la fase de Ê(k) gira a −ω o +ω según el sentido.
        // Pico de |Σ_t Ê_k(t)·e^{iωt}| en ω ∈ (−π, π] mediante una única FFT 1D de 4096 puntos.
        let Some(inv) = try_plan_fft_inverse_f64(n_fft) else {
            return Vec::new();
        };
        let mut scratch = Vec::new();
        if !fft_1d_with_scratch(&inv, &mut tbuf, &mut scratch) {
            return Vec::new();
        }
        let mut bw = (0.0f64, 0usize);
        for (k, z) in tbuf.iter().enumerate() {
            let p = z.norm_sqr();
            if p > bw.0 {
                bw = (p, k);
            }
        }
        let omega = crate::fftn::wavenumber(bw.1, n_fft).abs();
        let wph = self.lattice_photon_omega(kx as f32, ky as f32, 0.0);
        // resonancia: min_b,± |ε₀ − ε_b(±k) − ω| (módulo 2π)
        let mut mis = (f64::INFINITY, 0usize);
        for sgn in [-1.0f64, 1.0] {
            let bands = self.grover_bands((sgn * kx) as f32, (sgn * ky) as f32, 0.0);
            for (b, eb) in bands.iter().enumerate() {
                let r = wrap_angle(eps0 as f64 - eb - omega).abs();
                if r < mis.0 {
                    mis = (r, b);
                }
            }
        }
        vec![kx, ky, omega, lon / tot.max(1e-300), wph, mis.0, mis.1 as f64]
    }
}
