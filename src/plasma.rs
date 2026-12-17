//! El condensado de Dirac cargado (§2.12, §3.13 y §3.16): un estado uniforme de la banda +1 en
//! reposo, con la carga media neutralizada (la ley de Gauss usa ρ − ⟨ρ⟩), sobre el U(1) dinámico.
//! Oscila a la frecuencia de plasma (Langmuir), se desestabiliza por la resonancia
//! ε₀ − ε_b(−k) = ω_fotón(k) cuando el fotón de red llega a la banda negativa, y con fotones
//! lentos (κ = 0,1) es estable: el fotón adquiere masa y el campo se expulsa (Meissner).
//! Es una onda clásica de una partícula con mucha norma, no un mar de Dirac.

use crate::rng::SplitMix64;
use crate::spinor::{cx, m4_apply};
use crate::util::clamp_finite;
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Norma de los paquetes que se inyecten después (por defecto 1).
    pub fn set_packet_norm(&mut self, amount: f32) {
        if amount.is_finite() && amount > 0.0 {
            self.packet_norm = amount as f64;
        }
    }

    /// ∂²ω/∂k_a² de la banda +1 en k = 0: 1/m\* del fondo de la banda (Dirac 3D).
    /// Devuelve `NaN` en modos sin brecha (Weyl o Dirac sin masa con `ω(0) == 0`, donde hay cúspide lineal).
    pub fn dirac_band_curvature(&self, axis: u32) -> f64 {
        if !self.sw.active || self.sw.weyl {
            return f64::NAN;
        }
        let kz0 = if self.dim == 3 { 0.0 } else { self.sw.kz };
        let w0 = self.sw_omega([0.0, 0.0, kz0]);
        if !w0.is_finite() || w0 < 1e-9 {
            return f64::NAN;
        }
        let h = (1e-3 * w0).clamp(1e-6, 1e-3);
        let mut kp = [0.0, 0.0, kz0];
        let ax = (axis as usize).min(2);
        kp[ax] += h;
        let mut km = [0.0, 0.0, kz0];
        km[ax] -= h;
        (self.sw_omega(kp) - 2.0 * w0 + self.sw_omega(km)) / (h * h)
    }

    /// Condensado de Dirac (§3.13): estado uniforme de la banda +1 en k = 0 con el espín de
    /// `set_packet_spin`, densidad ρ̄ por celda y una modulación δ·cos(2π·mode·x/W) proyectada sobre
    /// la banda +1; después, ruido blanco de amplitud relativa `noise` (sin proyectar, para que la
    /// banda −1 tenga una semilla). Reemplaza el estado.
    pub fn seed_dirac_condensate(&mut self, rho: f32, modulation: f32, mode: u32, noise: f32, seed: u32) {
        if !self.sw.active || self.sw.weyl {
            self.set_message("seed_dirac_condensate necesita el escenario Dirac 3D.");
            return;
        }
        let ns = self.sw.ns;
        let nco = self.ncol.max(1);
        let namp = ns * nco;
        let n = self.n;
        let w = self.w;
        if n == 0 || w == 0 {
            return;
        }
        let rho = clamp_finite(rho as f64, 0.0, 1e6, 0.0);
        let modulation = clamp_finite(modulation as f64, -10.0, 10.0, 0.0);
        let noise = clamp_finite(noise as f64, 0.0, 10.0, 0.0);
        let amp0 = rho.sqrt();
        let kz0 = if self.dim == 3 { 0.0 } else { self.sw.kz };
        let u0 = self.sw_band_spinor([0.0, 0.0, kz0], 1);
        // Proyección analítica exacta de los 3 únicos modos de Fourier no nulos (0, +k, −k)
        // sin asignar ninguna malla FFT 3D.
        let mut row_psi = vec![[cx(0.0, 0.0); 4]; w];
        if modulation == 0.0 {
            let mut v0 = [cx(0.0, 0.0); 4];
            for s in 0..ns {
                v0[s] = u0[s] * amp0;
            }
            row_psi.fill(v0);
        } else {
            let start = (self.t & 1) as usize;
            let proj_at = |kx: f64| -> [Complex<f64>; 4] {
                let p = self.sw_projector(start, [kx, 0.0, kz0], 1);
                let mut v = [cx(0.0, 0.0); 4];
                v[..ns].copy_from_slice(&u0[..ns]);
                m4_apply(&p, &v)
            };
            let m_pos = (mode as usize) % w;
            let m_neg = (w - m_pos) % w;
            let p0 = proj_at(0.0);
            if m_pos == 0 {
                // mode ≡ 0 (mod W): cos(kx) ≡ 1
                let scale = amp0 * (1.0 + modulation);
                let mut v0 = [cx(0.0, 0.0); 4];
                for s in 0..ns {
                    v0[s] = p0[s] * scale;
                }
                row_psi.fill(v0);
            } else if m_pos == m_neg {
                // Modo de Nyquist (k = π): +k y −k coinciden en el mismo bin W/2
                let p_nyq = proj_at(crate::fftn::wavenumber(m_pos, w));
                for (x, slot) in row_psi.iter_mut().enumerate() {
                    let sgn = if x.is_multiple_of(2) { 1.0 } else { -1.0 };
                    for s in 0..ns {
                        slot[s] = p0[s] * amp0 + p_nyq[s] * (amp0 * modulation * sgn);
                    }
                }
            } else {
                let pp = proj_at(crate::fftn::wavenumber(m_pos, w));
                let pn = proj_at(crate::fftn::wavenumber(m_neg, w));
                let k = 2.0 * PI * m_pos as f64 / w as f64;
                let half_mod = 0.5 * amp0 * modulation;
                for (x, slot) in row_psi.iter_mut().enumerate() {
                    let ep = Complex::from_polar(half_mod, k * x as f64);
                    let en = ep.conj();
                    for s in 0..ns {
                        slot[s] = p0[s] * amp0 + pp[s] * ep + pn[s] * en;
                    }
                }
            }
        }
        let mut rng = SplitMix64::new(seed as u64 ^ 0xC0DE);
        let sn = noise * amp0;
        let has_walls = self.wall.len() == n;
        for i in 0..n {
            if has_walls && self.wall[i] != 0 {
                self.sw.psi[i * 2 * namp..(i + 1) * 2 * namp].fill(0.0);
                continue;
            }
            let x = i % w;
            for kk in 0..namp {
                let v = if kk.is_multiple_of(nco) { row_psi[x][kk / nco] } else { cx(0.0, 0.0) };
                let (nr, ni) = if sn > 0.0 { (sn * rng.gauss(), sn * rng.gauss()) } else { (0.0, 0.0) };
                self.sw.psi[i * 2 * namp + 2 * kk] = v.re + nr;
                self.sw.psi[i * 2 * namp + 2 * kk + 1] = v.im + ni;
            }
        }
        self.sw.parts.clear();
        self.sw.part_centers.clear();
        self.sw.part_flux.clear();
        self.sw.flux = [0.0; 3];
        self.sw.center = [0.5 * self.w as f64, 0.5 * self.h as f64, 0.5 * self.d as f64];
        self.sw_mirror();
    }

    /// Amplitud del modo de densidad Σ_r ρ(r)·cos(2π·mode·x/W)/Σ_r ρ (oscilación de Langmuir).
    pub fn density_mode_x(&self, mode: u32) -> f64 {
        let w = self.w;
        if w == 0 || self.n == 0 {
            return 0.0;
        }
        let k = 2.0 * PI * mode as f64 / w as f64;
        let (mut a, mut t) = (0.0, 0.0);
        let rows = self.n / w;
        const CHUNK: usize = 512;
        let mut cos_x = [0.0f64; CHUNK];
        let mut x0 = 0usize;
        while x0 < w {
            let len = (w - x0).min(CHUNK);
            for (dx, slot) in cos_x[..len].iter_mut().enumerate() {
                *slot = (k * (x0 + dx) as f64).cos();
            }
            for row in 0..rows {
                let base = row * w + x0;
                for (dx, &cx_v) in cos_x[..len].iter().enumerate() {
                    let r = self.matter_density_f64(base + dx);
                    a += r * cx_v;
                    t += r;
                }
            }
            x0 += len;
        }
        if t > 0.0 {
            a / t
        } else {
            0.0
        }
    }

    /// Onda transversal: E_axis += amp·cos(2π·mode·x/W) en todos los enlaces de ese eje (axis ≠ 0:
    /// no tiene divergencia, así que la ley de Gauss no cambia).
    pub fn add_transverse_wave(&mut self, axis: u32, mode: u32, amp: f32) {
        if !amp.is_finite() || self.w == 0 {
            return;
        }
        if !self.ensure_em_full_buffers() {
            return;
        }
        let a = (axis as usize).clamp(1, self.dim - 1);
        let n = self.n;
        let w = self.w;
        let k = 2.0 * PI * mode as f64 / w as f64;
        let wave_x: Vec<f64> = (0..w).map(|x| amp as f64 * (k * x as f64).cos()).collect();
        let e_slice = &mut self.em.e[a * n..(a + 1) * n];
        for row in e_slice.chunks_exact_mut(w) {
            for (slot, &dv) in row.iter_mut().zip(&wave_x) {
                *slot += dv;
            }
        }
    }

    /// Componente de Fourier Σ E_axis·cos(2π·mode·x/W)/N del campo (el modo de una onda transversal).
    pub fn field_mode_x(&self, axis: u32, mode: u32) -> f64 {
        if self.em.e.is_empty() || self.w == 0 || self.n == 0 {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        let n = self.n;
        let w = self.w;
        let k = 2.0 * PI * mode as f64 / w as f64;
        let cos_x: Vec<f64> = (0..w).map(|x| (k * x as f64).cos()).collect();
        let mut s = 0.0;
        for row in self.em.e[a * n..(a + 1) * n].chunks_exact(w) {
            for (&ev, &cx_v) in row.iter().zip(&cos_x) {
                s += ev * cx_v;
            }
        }
        s / n as f64
    }

    /// ⟨E_a⟩ sobre todos los enlaces del eje (el modo uniforme k = 0).
    pub fn field_mean(&self, axis: u32) -> f64 {
        if self.em.e.is_empty() {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        let n = self.n;
        self.em.e[a * n..(a + 1) * n].iter().sum::<f64>() / n as f64
    }
}

impl QuantumSpacetimeUniverse {
    /// El modo de E_a que crece a lo largo de x (Dirac 3D, §3.16), con las instantáneas guardadas:
    /// [k_x, ω, ω_fotón(k_x)]. Toma el k con más potencia en la última instantánea y la frecuencia
    /// de la rotación de fase de Ê_a(k, t).
    pub fn analyze_growing_mode_x(&self, axis: u32) -> Vec<f64> {
        let nt = self.modes.frames.len();
        if nt < 8 {
            return vec![f64::NAN; 3];
        }
        let (w, n) = (self.w, self.n);
        let a = (axis as usize).min(self.dim - 1);
        let need = (a + 1).saturating_mul(n);
        if w < 2 || self.modes.frames.iter().any(|f| f.len() < need) {
            return vec![f64::NAN; 3];
        }
        let Some(fft) = crate::fftn::try_plan_fft_forward_f64(w) else {
            return vec![f64::NAN; 3];
        };
        let mut scratch = Vec::new();
        let mut lines: Vec<Vec<Complex<f64>>> = Vec::with_capacity(nt);
        for f in &self.modes.frames {
            let mut line = vec![cx(0.0, 0.0); w];
            for i in 0..n {
                line[i % w] += cx(f[a * n + i], 0.0);
            }
            if !crate::fftn::fft_1d_with_scratch(&fft, &mut line, &mut scratch) {
                return vec![f64::NAN; 3];
            }
            lines.push(line);
        }
        let last = nt - 1;
        let mut best = (0.0f64, 1usize);
        for (j, z) in lines[last].iter().enumerate().take(w).skip(1) {
            let p = z.norm_sqr();
            if !p.is_finite() {
                return vec![f64::NAN; 3];
            }
            if p > best.0 {
                best = (p, j);
            }
        }
        if !best.0.is_finite() || best.0 <= 1e-30 {
            return vec![f64::NAN; 3];
        }
        let j = best.1;
        let kx = crate::fftn::wavenumber(j, w);
        let n_fft = nt.next_power_of_two().max(8192);
        let Some(inv_t) = crate::fftn::try_plan_fft_inverse_f64(n_fft) else {
            return vec![f64::NAN; 3];
        };
        let Some(mut tbuf) = crate::util::try_alloc_vec(n_fft, cx(0.0, 0.0)) else {
            return vec![f64::NAN; 3];
        };
        for (t, l) in lines.iter().enumerate() {
            tbuf[t] = l[j];
        }
        if !crate::fftn::fft_1d_with_scratch(&inv_t, &mut tbuf, &mut scratch) {
            return vec![f64::NAN; 3];
        }
        let mut bw = (0.0f64, 0.0f64);
        for (s, z) in tbuf.iter().enumerate() {
            let mag2 = z.norm_sqr();
            if !mag2.is_finite() {
                return vec![f64::NAN; 3];
            }
            if mag2 > bw.0 {
                bw = (mag2, crate::fftn::wavenumber(s, n_fft));
            }
        }
        vec![kx.abs(), bw.1.abs(), self.lattice_photon_omega_f64(kx, 0.0, 0.0)]
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Raíz de m + E(k) = ω_fotón(k) a lo largo de x (la resonancia de §3.16), por bisección en
    /// (0, π]; NaN si no hay cruce.
    pub fn dirac_photon_resonance_x(&self) -> f64 {
        if !self.sw.active {
            return f64::NAN;
        }
        let kz0 = if self.dim == 3 { 0.0 } else { self.sw.kz };
        let m = self.sw_omega([0.0, 0.0, kz0]);
        if !m.is_finite() {
            return f64::NAN;
        }
        let f = |k: f64| m + self.sw_omega([k, 0.0, kz0]) - self.lattice_photon_omega_f64(k, 0.0, 0.0);
        let mut prev = (1e-3, f(1e-3));
        if prev.1.is_finite() && prev.1 == 0.0 {
            return prev.0;
        }
        let steps = 2000;
        for s in 1..=steps {
            let k = PI * s as f64 / steps as f64;
            let v = f(k);
            if v.is_finite() {
                if v == 0.0 {
                    return k;
                }
                if prev.1.is_finite() && (v > 0.0) != (prev.1 > 0.0) {
                    let (mut lo, mut hi) = (prev.0, k);
                    let mut flo = prev.1;
                    for _ in 0..60 {
                        let mid = 0.5 * (lo + hi);
                        let fmid = f(mid);
                        if !fmid.is_finite() {
                            break;
                        }
                        if fmid == 0.0 {
                            return mid;
                        }
                        if (fmid > 0.0) == (flo > 0.0) {
                            lo = mid;
                            flo = fmid;
                        } else {
                            hi = mid;
                        }
                    }
                    return 0.5 * (lo + hi);
                }
            }
            prev = (k, v);
        }
        f64::NAN
    }
}
