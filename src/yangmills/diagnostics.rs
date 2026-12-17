//! Diagnósticos de densidad cromática, transformaciones gauge aleatorias y punteros de salida.

use super::cz;
use crate::sun::{Mat, C};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use wasm_bindgen::prelude::*;

impl QuantumSpacetimeUniverse {
    /// n × (N² − 1) floats: carga de color de cada solitón por unidad de norma (depende del gauge).
    pub fn soliton_colour_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.ym.sol_colour)
    }

    /// Número de f32 en `soliton_colour_ptr`.
    pub fn soliton_colour_len(&self) -> u32 {
        self.ym.sol_colour.len() as u32
    }

    /// Energía eléctrica ½|Ẽ|² y magnética 2κ(N − Re Tr P) por celda (modo 4 y laboratorio).
    pub fn compute_colour_field_densities(&mut self) {
        if self.ncol <= 1 {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        if !crate::util::try_resize_vec(&mut self.ym.elec_density, n, 0.0)
            || !crate::util::try_resize_vec(&mut self.ym.mag_density, n, 0.0)
            || !crate::util::try_resize_vec(&mut self.ym.energy_density, n, 0.0)
        {
            self.ym.elec_density.clear();
            self.ym.mag_density.clear();
            self.ym.energy_density.clear();
            return;
        }
        for i in 0..n {
            let mut el = 0.0;
            let mut mg = 0.0;
            for a in 0..self.dim {
                for c in 0..ng {
                    el += 0.5 * self.ym.e[(a * n + i) * ng + c].powi(2);
                }
                for b in (a + 1)..self.dim {
                    mg += 2.0 * self.em.kappa * (self.ym.n as f64 - self.ym_plaq_p(i, a, b).trace().re);
                }
            }
            self.ym.elec_density[i] = el as f32;
            self.ym.mag_density[i] = mg as f32;
            self.ym.energy_density[i] = (el + mg) as f32;
        }
    }

    pub fn colour_electric_density_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.ym.elec_density)
    }

    /// Número de f32 en `colour_electric_density_ptr`.
    pub fn colour_electric_density_len(&self) -> u32 {
        self.ym.elec_density.len() as u32
    }

    /// Norma del vector de color proyectada sobre un color de la base (fracción de la norma).
    pub fn colour_fraction(&self, colour: u32) -> f64 {
        if self.ncol <= 1 {
            return 1.0;
        }
        if !self.has_matter_read() {
            return 0.0;
        }
        let nco = self.ncol;
        let c = (colour as usize).min(nco - 1);
        let stride = 2 * self.nc * nco;
        let (mut s, mut tot) = (0.0f64, 0.0f64);
        for i in 0..self.n {
            for k in 0..self.nc {
                for a in 0..nco {
                    let o = i * stride + 2 * (k * nco + a);
                    let e = (self.buffer_read[o] as f64).powi(2) + (self.buffer_read[o + 1] as f64).powi(2);
                    tot += e;
                    if a == c {
                        s += e;
                    }
                }
            }
        }
        if tot > 0.0 {
            s / tot
        } else {
            0.0
        }
    }

    /// Centroide (eje 0 o 1) de la densidad del color `colour` con media circular (Wong).
    pub fn colour_centroid(&self, axis: u32, colour: u32) -> f64 {
        if !self.has_matter_read() {
            return f64::NAN;
        }
        let nco = self.ncol.max(1);
        let c = (colour as usize).min(nco - 1);
        let stride = 2 * self.nc * nco;
        let a = (axis as usize).min(self.dim - 1);
        let l_len = [self.w, self.h, self.d][a];
        if l_len == 0 {
            return f64::NAN;
        }
        let mut marg = vec![0.0f64; l_len];
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let mut e = 0.0;
            for k in 0..self.nc {
                let o = i * stride + 2 * (k * nco + c);
                e += (self.buffer_read[o] as f64).powi(2) + (self.buffer_read[o + 1] as f64).powi(2);
            }
            marg[[x, y, z][a]] += e;
        }
        crate::util::circular_mean_marginal(&marg)
    }

    /// Ω(r) = exp(i·amplitude·ξ^c·T^c): ψ → Ω·ψ, U_a → Ω(r+â)·U_a·Ω(r)†, Ẽ_a → Ad(Ω(r))·Ẽ_a y
    /// G_ref → Ad(Ω)·G_ref. Las densidades, |Ẽ|², Re Tr P y el residuo de Gauss no cambian.
    pub(crate) fn ym_random_gauge(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() || self.ncol <= 1 {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        let nco = self.ncol;
        let est_bytes = n.checked_mul(std::mem::size_of::<Mat>());
        if !self.check_mode_budget(est_bytes, "la transformación gauge SU(N)") {
            return;
        }
        let Some(mut omegas) = crate::util::try_alloc_vec(n, Mat::identity(nco)) else {
            self.set_message("Memoria insuficiente para la transformación gauge SU(N).");
            return;
        };
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x5u64 << 40);
        for slot in &mut omegas {
            let mut th = [0.0f64; 8];
            for v in th.iter_mut().take(ng) {
                *v = -(amplitude as f64) * rng.gauss();
            }
            *slot = self.ym.alg.exp_minus_i(&th[..ng]);
        }
        // materia (con el motor de espinores, su estado en f64 y sus partes)
        if self.sw.active {
            let ns = self.sw.ns;
            let st = 2 * ns * nco;
            let mut bufs = vec![std::mem::take(&mut self.sw.psi)];
            bufs.extend(std::mem::take(&mut self.sw.parts));
            for b in bufs.iter_mut() {
                for (i, omega) in omegas.iter().enumerate() {
                    for k in 0..ns {
                        let o = i * st + 2 * k * nco;
                        let mut v = [cz(); 3];
                        for (a, slot) in v.iter_mut().enumerate().take(nco) {
                            *slot = Complex::new(b[o + 2 * a], b[o + 2 * a + 1]);
                        }
                        let r = omega.apply(&v);
                        for (a, &ra) in r.iter().enumerate().take(nco) {
                            b[o + 2 * a] = ra.re;
                            b[o + 2 * a + 1] = ra.im;
                        }
                    }
                }
            }
            self.sw.psi = bufs.remove(0);
            self.sw.parts = bufs;
            self.sw_mirror();
        } else if self.has_matter_read() {
            let stride = self.stride();
            for (i, omega) in omegas.iter().enumerate() {
                for k in 0..self.nc {
                    let v = self.colour_vec(i, k);
                    let r = omega.apply(&v);
                    let b = i * stride + 2 * k * nco;
                    for (a, &ra) in r.iter().enumerate().take(nco) {
                        self.buffer_read[b + 2 * a] = ra.re as f32;
                        self.buffer_read[b + 2 * a + 1] = ra.im as f32;
                    }
                }
            }
        }
        let mut tmp = [0.0f64; 8];
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                let l = a * n + i;
                let u = omegas[ip].mul(&self.ym.link(l)).mul_dag(&omegas[i]);
                self.ym.set_link(l, &u);
                let x = self.ym.alg.combine(&self.ym.e[l * ng..(l + 1) * ng]);
                let ad = omegas[i].mul(&x).mul_dag(&omegas[i]);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.e[l * ng..(l + 1) * ng].copy_from_slice(&tmp[..ng]);
            }
        }
        let has_gref = self.ym.g_ref.len() >= n * ng;
        let has_rext = self.ym.rho_ext.len() >= n * ng;
        let rot_mass = self.sw.active
            && self.sw.mass_kind == 2
            && nco == 2
            && ng == 3
            && self.sw.mass_cell.len() >= 4 * n;
        for (i, om) in omegas.iter().enumerate() {
            if has_gref {
                let x = self.ym.alg.combine(&self.ym.g_ref[i * ng..(i + 1) * ng]);
                let ad = om.mul(&x).mul_dag(om);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.g_ref[i * ng..(i + 1) * ng].copy_from_slice(&tmp[..ng]);
            }
            if has_rext {
                let x = self.ym.alg.combine(&self.ym.rho_ext[i * ng..(i + 1) * ng]);
                let ad = om.mul(&x).mul_dag(om);
                self.ym.alg.components(&ad, &mut tmp);
                self.ym.rho_ext[i * ng..(i + 1) * ng].copy_from_slice(&tmp[..ng]);
            }
            if rot_mass {
                // Covarianza de M = cos μ − i·sin μ·β⊗(n·τ): n(r) → Ad(Ω(r))·n(r)
                let x = self.ym.alg.combine(&self.sw.mass_cell[4 * i + 1..4 * i + 4]);
                let ad = om.mul(&x).mul_dag(om);
                self.ym.alg.components(&ad, &mut tmp);
                self.sw.mass_cell[4 * i + 1..4 * i + 4].copy_from_slice(&tmp[..3]);
            }
        }
    }

    pub(crate) fn add_dirac_colour_packet(&mut self, x0: f64, y0: f64, sigma: f64, kx: f64, ky: f64, col: [C; 3]) {
        if !matches!(self.engine, crate::ActiveEngine::Dirac2d)
            || !(x0.is_finite()
                && y0.is_finite()
                && sigma.is_finite()
                && kx.is_finite()
                && ky.is_finite()
                && col.iter().all(|c| c.re.is_finite() && c.im.is_finite()))
            || sigma <= 0.0
        {
            return;
        }
        let nco = self.ncol.max(1);
        let stride = 4 * nco;
        if self.buffer_read.len() < self.n * stride {
            return;
        }
        let spinor = crate::dirac2d::su2_band(&crate::dirac2d::dirac2d_matrix(self.mass as f64, kx, ky), 1).1;
        let cn: f64 = col.iter().take(nco).map(|v| v.norm_sqr()).sum::<f64>().sqrt().max(1e-300);
        let (w, h) = (self.w as f64, self.h as f64);
        let rc = 4.0 * sigma;
        let mut norm = 0.0;
        for i in 0..self.n {
            if self.has_walls && self.wall[i] != 0 {
                continue;
            }
            let (x, y, _) = self.coords(i);
            let dx = crate::util::min_image(x as f64 - x0, w);
            let dy = crate::util::min_image(y as f64 - y0, h);
            if dx.abs() > rc || dy.abs() > rc {
                continue;
            }
            norm += (-(dx * dx + dy * dy) / (sigma * sigma)).exp();
        }
        if norm <= 0.0 {
            return;
        }
        let amp = 1.0 / norm.sqrt();
        for i in 0..self.n {
            if self.has_walls && self.wall[i] != 0 {
                continue;
            }
            let (x, y, _) = self.coords(i);
            let dx = crate::util::min_image(x as f64 - x0, w);
            let dy = crate::util::min_image(y as f64 - y0, h);
            if dx.abs() > rc || dy.abs() > rc {
                continue;
            }
            let e = amp * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
            let ph = C::from_polar(e, kx * dx + ky * dy);
            for (comp, &sp) in spinor.iter().enumerate() {
                for (a, &ca) in col.iter().enumerate().take(nco) {
                    let v = ph * sp * ca / cn;
                    let o = i * stride + 2 * (comp * nco + a);
                    self.buffer_read[o] += v.re as f32;
                    self.buffer_read[o + 1] += v.im as f32;
                }
            }
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Puntero al campo eléctrico de los enlaces (f64): Ẽ de SU(N) (dim·N_celdas·(N² − 1)) o E de U(1).
    pub fn gauge_e_ptr(&self) -> *const f64 {
        if self.ncol > 1 {
            crate::util::slice_ptr_or_null(&self.ym.e)
        } else {
            crate::util::slice_ptr_or_null(&self.em.e)
        }
    }

    /// Número de f64 en `gauge_e_ptr`.
    pub fn gauge_e_len(&self) -> u32 {
        if self.ncol > 1 {
            self.ym.e.len() as u32
        } else {
            self.em.e.len() as u32
        }
    }

    /// Flujo de T^c por plaqueta (a, b) en una celda: 2·Im Tr(T^c·P_ab) (SU(N)).
    pub fn colour_plaquette_flux(&self, x: i32, y: i32, z: i32, component: u32) -> f64 {
        if self.ncol <= 1 {
            return self.plaquette_field(x, y, z, 0, 1);
        }
        let i = self.wrap_cell(x, y, z);
        let p = self.ym_plaq_p(i, 0, 1);
        let c = (component as usize).min(self.ym.ng - 1);
        2.0 * self.ym.alg.t[c].mul(&p).trace().im
    }
}
