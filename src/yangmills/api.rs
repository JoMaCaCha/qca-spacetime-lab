//! Interfaz `#[wasm_bindgen]` de configuración gauge SU(N), inyección de color y copia de campos.

use crate::sun::{basis_colour, C};
use crate::QuantumSpacetimeUniverse;
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.11: 1 = U(1), 2 = SU(2), 3 = SU(3). Solo en el escenario materia; reasigna búferes y
    /// limpia el campo. Con SU(N) el tope se desactiva (§2.5).
    pub fn set_gauge_group(&mut self, n: u32) {
        self.message.clear();
        if self.scenario != 0 {
            self.set_message("El grupo gauge solo se elige en el escenario materia (en Dirac, con set_dirac_colour).");
            return;
        }
        let n = n.clamp(1, 3) as usize;
        if n > 1 && !self.check_mode_budget(self.estimate_colour_bytes(n), &format!("SU({n})")) {
            return;
        }
        self.higgs = crate::higgs::HiggsField::new();
        if !self.resize_colour(n) {
            self.sync_engine();
            return;
        }
        self.em.substeps = if n > 1 { 2 } else { 1 };
        if n > 1 {
            self.em.q = 7e-3;
            self.em.invalidate_phases();
            self.e_cap = 0.0;
        }
        self.sync_engine();
        self.clear();
    }

    pub fn gauge_group(&self) -> u32 {
        self.ncol as u32
    }

    /// §2.14 (2D): 1 = sin color (U(1)), 2 = SU(2), 3 = SU(3) en el escenario Dirac.
    pub fn set_dirac_colour(&mut self, n: u32) {
        self.message.clear();
        if self.scenario != 2 {
            self.set_message("set_dirac_colour solo actúa en el escenario Dirac.");
            return;
        }
        let n = n.clamp(1, 3) as usize;
        if !self.resize_colour(n) {
            return;
        }
        self.fl = crate::flavour::Flavour::new();
        self.em.substeps = 2;
        self.em.q = if n > 1 { 0.5 } else { 1.0 };
        self.em.invalidate_phases();
        self.em.kappa = 1.0;
        self.sync_engine();
        self.clear();
    }

    /// `inject_wavepacket` con el vector de color de la base (SU(2): 0 = ↑, 1 = ↓; SU(3): 0 = rojo,
    /// 1 = verde, 2 = azul). Con U(1) ignora `colour`.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_colour_wavepacket(&mut self, x: i32, y: i32, z: i32, radius: f32, amount: f32, kx: f32, ky: f32, kz: f32, colour: u32) {
        if ![radius, amount, kx, ky, kz].iter().all(|v| v.is_finite()) || radius <= 0.0 || amount <= 0.0 {
            return;
        }
        if self.ncol <= 1 {
            self.inject_wavepacket(x, y, z, radius, amount, kx, ky, kz, 0.0);
            return;
        }
        let c = self.wrap_cell(x, y, z);
        let (cx, cy, czz) = self.coords(c);
        let kz = if self.dim == 3 { kz as f64 } else { 0.0 };
        self.add_colour_packet([cx as f64, cy as f64, czz as f64], radius as f64 / 2.0, amount as f64, [kx as f64, ky as f64, kz], basis_colour(self.ncol, colour as usize));
    }
}

impl QuantumSpacetimeUniverse {
    /// Paquete de color con un vector de color arbitrario (re/im de hasta 3 componentes).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_colour_vector_packet(&mut self, x: f32, y: f32, z: f32, sigma: f32, amount: f32, kx: f32, ky: f32, c0r: f32, c0i: f32, c1r: f32, c1i: f32, c2r: f32, c2i: f32) {
        if ![x, y, z, sigma, amount, kx, ky, c0r, c0i, c1r, c1i, c2r, c2i].iter().all(|v| v.is_finite()) || sigma <= 0.0 || amount <= 0.0 {
            return;
        }
        let col = [Complex::new(c0r as f64, c0i as f64), Complex::new(c1r as f64, c1i as f64), Complex::new(c2r as f64, c2i as f64)];
        self.add_colour_packet([x as f64, y as f64, z as f64], sigma as f64, amount as f64, [kx as f64, ky as f64, 0.0], col);
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Paquete de quark de Dirac 2D (norma 1): espinor de la banda +1 en k ⊗ color de la base.
    pub fn inject_dirac_colour_packet(&mut self, x: f32, y: f32, sigma: f32, kx: f32, ky: f32, colour: u32) {
        if ![x, y, sigma, kx, ky].iter().all(|v| v.is_finite()) || sigma <= 0.0 {
            return;
        }
        let col = basis_colour(self.ncol.max(1), colour as usize);
        self.add_dirac_colour_packet(x as f64, y as f64, sigma as f64, kx as f64, ky as f64, col);
    }

    /// Paquete de quark con un vector de color arbitrario (re/im de hasta 3 componentes).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_dirac_colour_vector_packet(&mut self, x: f32, y: f32, sigma: f32, kx: f32, ky: f32, c0r: f32, c0i: f32, c1r: f32, c1i: f32, c2r: f32, c2i: f32) {
        if ![x, y, sigma, kx, ky, c0r, c0i, c1r, c1i, c2r, c2i].iter().all(|v| v.is_finite()) || sigma <= 0.0 {
            return;
        }
        let col = [Complex::new(c0r as f64, c0i as f64), Complex::new(c1r as f64, c1i as f64), Complex::new(c2r as f64, c2i as f64)];
        self.add_dirac_colour_packet(x as f64, y as f64, sigma as f64, kx as f64, ky as f64, col);
    }

    /// Quark estático (§2.11): ρ_ext = amount·w_colour con perfil gaussiano de σ = 2.
    pub fn add_static_colour_charge(&mut self, x: i32, y: i32, z: i32, amount: f32, colour: u32) {
        self.add_static_colour_charge_sigma(x, y, z, amount, colour, 2.0);
    }

    /// Igual que `add_static_colour_charge`, con la anchura σ elegida.
    #[allow(clippy::too_many_arguments)]
    pub fn add_static_colour_charge_sigma(&mut self, x: i32, y: i32, z: i32, amount: f32, colour: u32, sigma: f32) {
        if !(amount.is_finite() && sigma.is_finite()) {
            return;
        }
        if self.ncol <= 1 {
            self.add_static_charge(x, y, z, amount, sigma);
            return;
        }
        let ng = self.ym.ng;
        let v = basis_colour(self.ncol, colour as usize);
        let mut w = [0.0f64; 8];
        self.ym.alg.charge(&v, &mut w);
        let mut dir = [0.0f64; 8];
        dir[..ng].copy_from_slice(&w[..ng]);
        self.add_static_colour_vector(x, y, z, amount, sigma, &dir[..ng]);
    }
}

impl QuantumSpacetimeUniverse {
    /// Carga de color externa en una dirección arbitraria del álgebra (componentes sobre T^c).
    #[allow(clippy::too_many_arguments)]
    pub fn add_static_colour_vector(&mut self, x: i32, y: i32, z: i32, amount: f32, sigma: f32, dir: &[f64]) {
        if self.ncol <= 1 || !(amount.is_finite() && sigma.is_finite()) || !dir.iter().all(|v| v.is_finite()) {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        if ng == 0 || self.ym.rho_ext.len() < n * ng {
            return;
        }
        let c0 = self.wrap_cell(x, y, z);
        let (cx, cy, cz_) = self.coords(c0);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let sg = (sigma as f64).max(0.3);
        let Some(mut prof) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
            return;
        };
        let mut tot = 0.0;
        for (i, p) in prof.iter_mut().enumerate() {
            let (px, py, pz) = self.coords(i);
            let dx = crate::util::min_image(px as f64 - cx as f64, dims[0]);
            let dy = crate::util::min_image(py as f64 - cy as f64, dims[1]);
            let dz = if self.dim == 3 { crate::util::min_image(pz as f64 - cz_ as f64, dims[2]) } else { 0.0 };
            *p = (-(dx * dx + dy * dy + dz * dz) / (2.0 * sg * sg)).exp();
            tot += *p;
        }
        if tot <= 0.0 {
            return;
        }
        let q2 = self.em.q * self.em.q;
        let n_dir = ng.min(dir.len());
        let mut coeffs = [0.0f64; 8];
        for (c, &dc) in dir.iter().enumerate().take(n_dir) {
            coeffs[c] = amount as f64 / tot * dc;
        }
        if self.em.mode != 0 {
            // Resolver el Poisson de `prof` una sola vez y escalar el gradiente por `q2 * coeffs[c]`
            // evita reservar `n * ng` y ahorra hasta 8× FFTs en SU(3).
            let Some(mut fft) = self.take_fft() else {
                return;
            };
            if self.em.cbuf.len() != n {
                let Some(v) = crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)) else {
                    self.fft = Some(fft);
                    self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
                    return;
                };
                self.em.cbuf = v;
            }
            let mut buf = std::mem::take(&mut self.em.cbuf);
            for (i, bi) in buf.iter_mut().enumerate().take(n) {
                *bi = Complex::new(prof[i], 0.0);
            }
            self.poisson_solve_torus_inplace(&mut buf, &mut fft);
            for (i, &p) in prof.iter().enumerate().take(n) {
                for (c, &kc) in coeffs.iter().enumerate().take(n_dir) {
                    self.ym.rho_ext[i * ng + c] += p * kc;
                }
            }
            for a in 0..self.dim {
                for i in 0..n {
                    let ip = self.nb(i, a, 1);
                    let grad = buf[ip].re - buf[i].re;
                    let base = (a * n + i) * ng;
                    for (c, &kc) in coeffs.iter().enumerate().take(n_dir) {
                        self.ym.e[base + c] -= (q2 * kc) * grad;
                    }
                }
            }
            self.em.cbuf = buf;
            self.fft = Some(fft);
            self.ym.bump_rev();
            self.ym_store_gauss_ref();
        } else {
            for (i, &p) in prof.iter().enumerate().take(n) {
                for (c, &kc) in coeffs.iter().enumerate().take(n_dir) {
                    self.ym.rho_ext[i * ng + c] += p * kc;
                }
            }
        }
        if self.sm.active {
            self.sm_store_gauss_ref();
        } else if self.higgs.mode > 0 {
            self.higgs_store_gauss_ref();
        }
        if self.em.markers.len() + 3 <= 3 * 4096 {
            self.em.markers.push(cx as f32 + 0.5);
            self.em.markers.push(cy as f32 + 0.5);
            self.em.markers.push(3.0);
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Pulso de gluones: U_y(r) ← U_y(r)·exp(i·amplitude·g(x − x₀)·T^component), g gaussiana de
    /// anchura `width`. Polarizado en y, viaja en ±x.
    pub fn inject_gluon_pulse(&mut self, x0: i32, component: u32, amplitude: f32, width: f32) {
        if !(amplitude.is_finite() && width.is_finite()) || width <= 0.0 {
            return;
        }
        if self.ncol <= 1 {
            self.add_photon_pulse(x0 as f32, width, amplitude, 1);
            return;
        }
        if self.dim < 2 {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        let comp = (component as usize).min(ng - 1);
        let w = self.w as f64;
        let mut th = [0.0f64; 8];
        for i in 0..n {
            let x = (i % self.w) as f64;
            let dx = crate::util::min_image(x - x0 as f64, w);
            let g = (-(dx * dx) / (2.0 * (width as f64).powi(2))).exp();
            if g < 1e-14 {
                continue;
            }
            th[comp] = -(amplitude as f64) * g;
            let ex = self.ym.alg.exp_minus_i(&th[..ng]);
            let l = n + i;
            let u = self.ym.link(l).mul(&ex);
            self.ym.set_link(l, &u);
        }
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Fija enlaces uniformes U_x = exp(−i·ax·T^gx) y U_y = exp(−i·by·T^gy) (precesión de Wong).
    pub fn set_uniform_colour_links(&mut self, ax: f32, gx: u32, by: f32, gy: u32) {
        if self.ncol <= 1 || !(ax.is_finite() && by.is_finite()) {
            return;
        }
        let n = self.n;
        let ng = self.ym.ng;
        let mut t = [0.0f64; 8];
        t[(gx as usize).min(ng - 1)] = ax as f64;
        let ux = self.ym.alg.exp_minus_i(&t[..ng]);
        let mut t = [0.0f64; 8];
        t[(gy as usize).min(ng - 1)] = by as f64;
        let uy = self.ym.alg.exp_minus_i(&t[..ng]);
        for i in 0..n {
            self.ym.set_link(i, &ux);
            if self.dim >= 2 {
                self.ym.set_link(n + i, &uy);
            }
        }
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Pone un enlace: U_axis(x, y, z) = exp(−iθ·T^generator). Sirve para montar campos de color
    /// a medida en el laboratorio (por ejemplo, un campo T³ abeliano uniforme en el gauge de Landau).
    #[allow(clippy::too_many_arguments)]
    pub fn set_colour_link(&mut self, x: i32, y: i32, z: i32, axis: u32, generator: u32, theta: f32) {
        if self.ncol <= 1 || axis as usize >= self.dim || !theta.is_finite() {
            return;
        }
        let ng = self.ym.ng;
        let mut t = [0.0f64; 8];
        t[(generator as usize).min(ng - 1)] = theta as f64;
        let m = self.ym.alg.exp_minus_i(&t[..ng]);
        let i = self.wrap_cell(x, y, z);
        self.ym.set_link(axis as usize * self.n + i, &m);
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Tubo de flujo de color en la plaqueta (x, y) con holonomía h = exp(iθ·T^generator), con la
    /// cuerda de Dirac hacia y+ llevando h† en los enlaces U_x que cruza (y su compensador).
    pub fn set_colour_flux_tube(&mut self, x: i32, y: i32, theta: f32, generator: u32) {
        if !theta.is_finite() || self.h < 2 {
            return;
        }
        if self.ncol <= 1 {
            self.add_flux_tube(x, y, theta);
            return;
        }
        let ng = self.ym.ng;
        let mut t = [0.0f64; 8];
        t[(generator as usize).min(ng - 1)] = theta as f64; // exp(−iθT) = h†
        let hd = self.ym.alg.exp_minus_i(&t[..ng]);
        let x0 = crate::util::wrap_i(x, self.w);
        let y0 = crate::util::wrap_i(y, self.h);
        for z in 0..self.d {
            for dy in 1..=self.h / 2 {
                let i = self.idx(x0, (y0 + dy) % self.h, z);
                let u = self.ym.link(i).mul(&hd);
                self.ym.set_link(i, &u);
            }
        }
        if self.em.markers.len() + 3 <= 3 * 4096 {
            self.em.markers.push(x0 as f32 + 0.5);
            self.em.markers.push(y0 as f32 + 0.5);
            self.em.markers.push(1.0);
        }
        self.ym_store_gauss_ref();
        if self.higgs.mode >= 2 {
            self.higgs_store_gauss_ref();
        }
    }

    /// Baño de gluones (§2.11): U = 1, Gauss de la materia y las cargas, y un Ẽ aleatorio
    /// transverso (div Ẽ = 0 con la divergencia hacia atrás) con ⟨Σ_c (Ẽ^c)²⟩ = amplitude² por
    /// enlace. Con U(1), un baño de fotones con A = 0.
    pub fn seed_gluon_bath(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() {
            return;
        }
        let n = self.n;
        let dim = self.dim;
        let ng = if self.ncol > 1 { self.ym.ng } else { 1 };
        let Some(links) = dim.checked_mul(n) else {
            return;
        };
        let Some(noise_len) = links.checked_mul(ng) else {
            return;
        };
        let est = links
            .checked_mul(std::mem::size_of::<Complex<f64>>())
            .and_then(|b| b.checked_add(noise_len.checked_mul(std::mem::size_of::<f64>())?));
        if !self.check_mode_budget(est, "el baño de gluones") {
            return;
        }
        let mut comp: Vec<Vec<Complex<f64>>> = Vec::with_capacity(dim);
        for _ in 0..dim {
            let Some(buf) = crate::util::try_alloc_vec(n, Complex::new(0.0, 0.0)) else {
                self.set_message("Memoria insuficiente para asignar el baño de gluones.");
                return;
            };
            comp.push(buf);
        }
        let Some(mut noise) = crate::util::try_alloc_vec(noise_len, 0.0f64) else {
            self.set_message("Memoria insuficiente para asignar el baño de gluones.");
            return;
        };
        if self.ncol > 1 {
            self.ym_init_gauss();
        } else {
            if !self.ensure_em_full_buffers() {
                return;
            }
            self.em_init_gauss();
        }
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x6100_B47A);
        let Some(mut fft) = self.take_fft() else {
            return;
        };
        for c in 0..ng {
            for comp_a in &mut comp {
                for slot in comp_a.iter_mut() {
                    *slot = Complex::new(rng.gauss(), 0.0);
                }
                fft.forward(comp_a);
            }
            for (i, (x, y, z)) in (0..n).map(|i| self.coords(i)).enumerate() {
                let ks = [2.0 * PI * x as f64 / self.w as f64, 2.0 * PI * y as f64 / self.h as f64, 2.0 * PI * z as f64 / self.d as f64];
                // d_a = 1 − e^{−ik_a}; transversal: ê ← ê − d*(d·ê)/|d|²
                let mut d = [Complex::new(0.0, 0.0); 3];
                let mut dn = 0.0;
                for a in 0..dim {
                    d[a] = Complex::new(1.0, 0.0) - Complex::from_polar(1.0, -ks[a]);
                    dn += d[a].norm_sqr();
                }
                if dn < 1e-14 {
                    for comp_a in &mut comp {
                        comp_a[i] = Complex::new(0.0, 0.0);
                    }
                    continue;
                }
                let mut dot = Complex::new(0.0, 0.0);
                for a in 0..dim {
                    dot += d[a] * comp[a][i];
                }
                for a in 0..dim {
                    comp[a][i] -= d[a].conj() * dot / dn;
                }
            }
            for a in 0..dim {
                fft.inverse(&mut comp[a]);
                for i in 0..n {
                    noise[(a * n + i) * ng + c] = comp[a][i].re;
                }
            }
        }
        self.fft = Some(fft);
        let ms: f64 = noise.iter().map(|v| v * v).sum::<f64>() / (dim * n) as f64;
        let s = if ms > 0.0 { amplitude as f64 / ms.sqrt() } else { 0.0 };
        if self.ncol > 1 {
            for (ev, &nv) in self.ym.e.iter_mut().zip(&noise).take(dim * n * ng) {
                *ev += s * nv;
            }
            self.ym_store_gauss_ref();
            self.ym.bump_rev();
        } else {
            if !self.ensure_em_full_buffers() {
                return;
            }
            for (ev, &nv) in self.em.e.iter_mut().zip(&noise).take(dim * n) {
                *ev += s * nv;
            }
            self.em.invalidate_phases();
        }
    }

    /// Ẽ += ε·F(U)/max|F|: una perturbación que respeta la ley de Gauss exactamente (caos).
    pub fn perturb_gauge_field(&mut self, epsilon: f32) {
        if !epsilon.is_finite() {
            return;
        }
        if self.ncol > 1 {
            self.ym_compute_force();
            let fmax = self.ym.force.iter().fold(0.0f64, |m, v| crate::util::max_propagating_nan(m, v.abs()));
            if fmax > 0.0 && fmax.is_finite() {
                let s = epsilon as f64 / fmax;
                for (ev, &fv) in self.ym.e.iter_mut().zip(&self.ym.force) {
                    *ev += s * fv;
                }
                self.ym.bump_rev();
            }
        } else {
            if !self.ensure_em_full_buffers() {
                return;
            }
            let Some(mut f) = crate::util::try_alloc_vec(self.dim * self.n, 0.0f64) else {
                self.set_message("Memoria insuficiente para perturbar el campo gauge.");
                return;
            };
            self.accumulate_curl_b(&self.em.a, &mut f, false, 0.0);
            let fmax = f.iter().fold(0.0f64, |m, v| crate::util::max_propagating_nan(m, v.abs()));
            if fmax > 0.0 && fmax.is_finite() {
                let s = epsilon as f64 / fmax;
                for (ev, &fv) in self.em.e.iter_mut().zip(&f) {
                    *ev += s * fv;
                }
            }
        }
    }

    /// ⟨|Tr P − Tr P′|⟩/N sobre todas las plaquetas: distancia invariante gauge entre dos campos
    /// (Müller y Trayanov). Exige la misma malla y el mismo grupo. Con U(1), con e^{iB}.
    pub fn plaquette_distance(&self, other: &QuantumSpacetimeUniverse) -> f64 {
        if (other.w, other.h, other.d, other.ncol) != (self.w, self.h, self.d, self.ncol) {
            return f64::NAN;
        }
        let mut s = 0.0;
        let mut cnt = 0usize;
        for i in 0..self.n {
            for a in 0..self.dim {
                for b in (a + 1)..self.dim {
                    let d = if self.ncol > 1 {
                        (self.ym_plaq_p(i, a, b).trace() - other.ym_plaq_p(i, a, b).trace()).norm() / self.ym.n as f64
                    } else {
                        (C::from_polar(1.0, self.plaquette_b(i, a, b)) - C::from_polar(1.0, other.plaquette_b(i, a, b))).norm()
                    };
                    s += d;
                    cnt += 1;
                }
            }
        }
        s / cnt.max(1) as f64
    }

    /// Copia el campo gauge (U(1) o SU(N)) y la materia de otro universo con la misma malla.
    pub fn copy_gauge_from(&mut self, other: &QuantumSpacetimeUniverse) {
        if (other.w, other.h, other.d, other.ncol) != (self.w, self.h, self.d, self.ncol)
            || other.engine != self.engine
            || other.higgs.mode != self.higgs.mode
            || (self.higgs.mode >= 1
                && (other.higgs.nf != self.higgs.nf
                    || other.higgs.phi.len() != self.higgs.phi.len()
                    || other.higgs.pi.len() != self.higgs.pi.len()))
            || self.sm.active
            || other.sm.active
            || (other.sw.active, other.sw.ns, other.sw.weyl, other.sw.slice)
                != (self.sw.active, self.sw.ns, self.sw.weyl, self.sw.slice)
            || other.buffer_read.len() != self.buffer_read.len()
        {
            return;
        }
        let higgs_cloned = if self.higgs.mode >= 1 {
            let clone_if_diff_f64 = |dst: &[f64], src: &[f64]| -> Option<Option<Vec<f64>>> {
                if dst.len() == src.len() {
                    Some(None)
                } else {
                    crate::util::try_clone_slice(src).map(Some)
                }
            };
            let clone_if_diff_u8 = |dst: &[u8], src: &[u8]| -> Option<Option<Vec<u8>>> {
                if dst.len() == src.len() {
                    Some(None)
                } else {
                    crate::util::try_clone_slice(src).map(Some)
                }
            };
            match (
                clone_if_diff_f64(&self.higgs.g_ref, &other.higgs.g_ref),
                clone_if_diff_u8(&self.higgs.pinned, &other.higgs.pinned),
                clone_if_diff_f64(&self.higgs.pin_val, &other.higgs.pin_val),
                clone_if_diff_u8(&self.higgs.frozen_link, &other.higgs.frozen_link),
                clone_if_diff_f64(&self.higgs.string_b, &other.higgs.string_b),
            ) {
                (Some(g_ref), Some(pinned), Some(pin_val), Some(frozen_link), Some(string_b)) => {
                    Some((g_ref, pinned, pin_val, frozen_link, string_b))
                }
                _ => {
                    self.set_message("Memoria insuficiente al asignar los búferes del campo de Higgs.");
                    return;
                }
            }
        } else {
            None
        };
        let copy_ym = self.ncol > 1 && other.ym.u.len() == self.ym.u.len();
        let ym_rho_ext_cloned = if copy_ym
            && other.ym.rho_ext.len() != self.ym.rho_ext.len()
            && !other.ym.rho_ext.is_empty()
        {
            let Some(v) = crate::util::try_clone_slice(&other.ym.rho_ext) else {
                self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                return;
            };
            Some(v)
        } else {
            None
        };
        let ym_g_ref_cloned = if copy_ym
            && other.ym.g_ref.len() != self.ym.g_ref.len()
            && !other.ym.g_ref.is_empty()
        {
            let Some(v) = crate::util::try_clone_slice(&other.ym.g_ref) else {
                self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                return;
            };
            Some(v)
        } else {
            None
        };
        let copy_sw = self.sw.active && other.sw.active && self.sw.psi.len() == other.sw.psi.len();
        let sw_cloned = if copy_sw {
            let mut parts: Vec<Vec<f64>> = Vec::new();
            if parts.try_reserve_exact(other.sw.parts.len()).is_err() {
                self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
                return;
            }
            for p in &other.sw.parts {
                let Some(pc) = crate::util::try_clone_slice(p) else {
                    self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
                    return;
                };
                parts.push(pc);
            }
            let (Some(part_centers), Some(mass_cell)) = (
                crate::util::try_clone_slice(&other.sw.part_centers),
                crate::util::try_clone_slice(&other.sw.mass_cell),
            ) else {
                self.set_message("Memoria insuficiente para asignar los búferes de espinores 3D/Weyl.");
                return;
            };
            Some((parts, part_centers, mass_cell))
        } else {
            None
        };

        if self.higgs.mode == 3 || (self.ncol > 1 && self.higgs.mode == 0) {
            // En Higgs adjunto (modo 3) y SU(N) puro no se asignan búferes U(1), pero sí se copian
            // los escalares EM (mode, kappa, substeps, eta, damp_outside, etc., P1-7).
            self.copy_em_scalars(other);
        } else if !self.copy_em_from_inner(other) {
            return;
        }
        if copy_ym {
            self.ym.u.copy_from_slice(&other.ym.u);
            if other.ym.e.len() == self.ym.e.len() {
                self.ym.e.copy_from_slice(&other.ym.e);
            } else {
                self.ym.e.fill(0.0);
            }
            if other.ym.rho_ext.len() == self.ym.rho_ext.len() {
                self.ym.rho_ext.copy_from_slice(&other.ym.rho_ext);
            } else if let Some(v) = ym_rho_ext_cloned {
                self.ym.rho_ext = v;
            } else {
                self.ym.rho_ext.fill(0.0);
            }
            if other.ym.g_ref.len() == self.ym.g_ref.len() {
                self.ym.g_ref.copy_from_slice(&other.ym.g_ref);
            } else if let Some(v) = ym_g_ref_cloned {
                self.ym.g_ref = v;
            } else {
                self.ym.g_ref.fill(0.0);
            }
            self.ym.bump_rev();
        }
        self.buffer_read.copy_from_slice(&other.buffer_read);
        if let Some((parts, part_centers, mass_cell)) = sw_cloned {
            let need_rebuild =
                self.sw.fixed_order != other.sw.fixed_order || self.sw.variant != other.sw.variant;
            self.sw.psi.copy_from_slice(&other.sw.psi);
            self.sw.parts = parts;
            self.sw.part_centers = part_centers;
            self.sw.mass_kind = other.sw.mass_kind;
            self.sw.mass_cell = mass_cell;
            self.sw.fixed_order = other.sw.fixed_order;
            self.sw.variant = other.sw.variant;
            self.sw.kz = other.sw.kz;
            self.sw.distinct = other.sw.distinct;
            self.sw.parts_mode = other.sw.parts_mode;
            self.sw.spin_dir = other.sw.spin_dir;
            if need_rebuild {
                self.sw.rebuild();
            }
        }
        if let Some((g_ref_c, pinned_c, pin_val_c, frozen_c, string_b_c)) = higgs_cloned {
            self.higgs.v = other.higgs.v;
            self.higgs.lambda = other.higgs.lambda;
            self.higgs.bias = other.higgs.bias;
            self.higgs.g = other.higgs.g;
            self.higgs.gp = other.higgs.gp;
            self.higgs.has_pins = other.higgs.has_pins;
            self.higgs.has_frozen = other.higgs.has_frozen;
            self.higgs.has_string = other.higgs.has_string;
            self.higgs.phi.copy_from_slice(&other.higgs.phi);
            self.higgs.pi.copy_from_slice(&other.higgs.pi);
            if let Some(v) = g_ref_c {
                self.higgs.g_ref = v;
            } else {
                self.higgs.g_ref.copy_from_slice(&other.higgs.g_ref);
            }
            if let Some(v) = pinned_c {
                self.higgs.pinned = v;
            } else {
                self.higgs.pinned.copy_from_slice(&other.higgs.pinned);
            }
            if let Some(v) = pin_val_c {
                self.higgs.pin_val = v;
            } else {
                self.higgs.pin_val.copy_from_slice(&other.higgs.pin_val);
            }
            if let Some(v) = frozen_c {
                self.higgs.frozen_link = v;
            } else {
                self.higgs.frozen_link.copy_from_slice(&other.higgs.frozen_link);
            }
            if let Some(v) = string_b_c {
                self.higgs.string_b = v;
            } else {
                self.higgs.string_b.copy_from_slice(&other.higgs.string_b);
            }
            self.higgs.vortices.clear();
            self.higgs.energy_density.clear();
            if self.higgs.mode == 2 {
                self.em.q = 0.5 * self.higgs.gp;
            }
            self.higgs_enforce_cfl();
            if self.higgs.g_ref.is_empty() {
                self.higgs_store_gauss_ref();
            }
        }
    }

    /// Ẽ^c_a en un enlace.
    pub fn colour_link_e(&self, x: i32, y: i32, z: i32, axis: u32, component: u32) -> f64 {
        if self.ncol <= 1 {
            return self.link_e(x, y, z, axis);
        }
        let a = (axis as usize).min(self.dim - 1);
        let c = (component as usize).min(self.ym.ng - 1);
        self.ym.e[(a * self.n + self.wrap_cell(x, y, z)) * self.ym.ng + c]
    }
}
