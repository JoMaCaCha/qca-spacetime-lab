//! Interfaz `#[wasm_bindgen]` del campo electromagnético U(1), fuentes y transformaciones gauge.

use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.9: 0 = desactivado, 1 = estático (A fijo), 2 = dinámico (Maxwell). κ ≤ s²/dim (se limita).
    /// Al pasar a dinámico, E se inicializa con la ley de Gauss (FFT) y A = 0.
    pub fn set_em(&mut self, mode: u32, q: f32, kappa: f32) {
        self.message.clear();
        if self.sm.active {
            // el modelo estándar fija su U(1)_Y (q = g′/2 para el Higgs, κ = 0,25): se configura con set_scenario_sm
            return;
        }
        let mode = mode.min(2);
        if self.higgs.mode >= 1 && mode != 2 {
            self.set_message("Con el campo de Higgs activo el campo gauge debe permanecer dinámico (modo 2).");
            return;
        }
        let pure_sun = self.ncol > 1 && self.higgs.mode == 0 && !self.sm.active && !self.em.dp_active;
        if mode == 2 {
            if pure_sun {
                if !self.ensure_nb_tables() {
                    return;
                }
                self.release_em_buffers();
            } else if !self.ensure_em_full_buffers() {
                return;
            }
        } else if mode == 1 {
            if pure_sun {
                if !self.ensure_nb_tables() {
                    return;
                }
                self.release_em_buffers();
            } else {
                if !self.ensure_em_static_buffers() {
                    return;
                }
                if self.higgs.mode == 0 && !self.sm.active && !self.em.dp_active {
                    self.em.e = Vec::new();
                    self.em.j = Vec::new();
                    self.em.j_ext = Vec::new();
                    self.em.has_j_ext = false;
                    self.em.rho_ext = Vec::new();
                    self.em.has_ext = false;
                    self.em.absorb = Vec::new();
                    self.em.has_absorb = false;
                }
            }
        }
        let q_old = self.em.q;
        if q.is_finite() {
            if self.higgs.mode == 2 {
                // Mantener la invariante q = g'/2 del doblete electrodébil.
                self.higgs.gp = (2.0 * q as f64).clamp(-10.0, 10.0);
                self.em.q = 0.5 * self.higgs.gp;
            } else {
                self.em.q = (q as f64).clamp(-1e3, 1e3);
            }
        }
        // Cambiar q en modo dinámico cambia la ley de Gauss: se corrige E con el campo de Gauss
        // de Δq·(ρ − ⟨ρ⟩) (U(1)) o se toma la nueva referencia (SU(N)), sin tocar B ni la radiación.
        if self.higgs.mode == 0 && self.em.mode == 2 && mode == 2 && self.em.q != q_old {
            if self.ncol > 1 {
                self.ym_store_gauss_ref();
            } else {
                let dq = self.em.q - q_old;
                if let Some(mut src) = crate::util::try_alloc_vec(self.n, 0.0f64) {
                    for (i, slot) in src.iter_mut().enumerate().take(self.n) {
                        *slot = dq * self.matter_density_f64(i);
                    }
                    self.em_add_gradient_field(&src);
                } else {
                    self.set_message("Memoria insuficiente para resolver la ley de Gauss.");
                }
                self.em.invalidate_phases();
            }
        }
        let prev_kappa = self.em.kappa;
        let prev_lambda = self.higgs.lambda;
        if kappa.is_finite() {
            let s = self.em.substeps.max(1) as f64;
            self.em.kappa = (kappa as f64).clamp(0.0, s * s / self.dim as f64);
        }
        let was = self.em.mode;
        self.em.mode = mode;
        if self.higgs.mode > 0 {
            self.higgs_enforce_cfl();
            self.higgs_store_gauss_ref();
        } else if mode == 2 && was != 2 {
            if self.ncol > 1 {
                self.ym_init_gauss();
            } else {
                self.em_init_gauss();
            }
        }
        if self.bos.record && (self.em.mode != 2 || self.em.kappa != prev_kappa || self.higgs.lambda != prev_lambda) {
            self.bos.record = false;
        }
        if mode == 0 {
            self.em.uniform_e = [0.0; 3];
            if self.higgs.mode == 0 && !self.sm.active && !self.em.dp_active {
                self.release_em_buffers();
            }
        }
        if self.em.dp_active {
            self.enforce_dark_photon_cfl();
        }
        self.em.invalidate_phases();
    }

    pub fn em_mode(&self) -> u32 {
        self.em.mode
    }
    pub fn em_q(&self) -> f64 {
        self.em.q
    }
    pub fn em_kappa(&self) -> f64 {
        self.em.kappa
    }

    /// §2.9: subpasos del campo, s ∈ 1–4. La velocidad de los fotones sigue siendo √κ.
    pub fn set_field_substeps(&mut self, s: u32) {
        if self.sm.active {
            return;
        }
        let prev_substeps = self.em.substeps;
        let prev_kappa = self.em.kappa;
        let prev_lambda = self.higgs.lambda;
        self.em.substeps = s.clamp(1, 4);
        let sf = self.em.substeps as f64;
        self.em.kappa = self.em.kappa.min(sf * sf / self.dim as f64);
        if self.higgs.mode > 0 {
            self.higgs_enforce_cfl();
        }
        if self.bos.record
            && (self.em.substeps != prev_substeps || self.em.kappa != prev_kappa || self.higgs.lambda != prev_lambda)
        {
            self.bos.record = false;
        }
        if self.em.dp_active {
            self.enforce_dark_photon_cfl();
        }
    }

    pub fn field_substeps(&self) -> u32 {
        self.em.substeps
    }

    /// Amortiguamiento η de E (y, con el Higgs, de π) dentro de cada subpaso; 0 = conservativo.
    pub fn set_relaxation(&mut self, eta: f32) {
        if eta.is_finite() {
            self.em.eta = (eta as f64).clamp(0.0, 1.0);
        }
    }

    /// Tubo de flujo Φ en la plaqueta (x, y) con su compensador −Φ en (x, y + H/2) y la cuerda de
    /// Dirac entre ellos (A_x = −Φ en los enlaces que la cruzan). En 3D, en todos los planos z.
    pub fn add_flux_tube(&mut self, x: i32, y: i32, flux: f32) {
        if !flux.is_finite() || self.h < 2 {
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let x0 = crate::util::wrap_i(x, self.w);
        let y0 = crate::util::wrap_i(y, self.h);
        let q = if self.em.q != 0.0 { self.em.q } else { 1.0 };
        let flux = (flux as f64).clamp(-1e6, 1e6);
        let a_val = -flux / q;
        for z in 0..self.d {
            for dy in 1..=self.h / 2 {
                let yy = (y0 + dy) % self.h;
                let i = self.idx(x0, yy, z);
                self.em.a[i] += a_val;
            }
        }
        if self.em.markers.len() + 6 <= 3 * 4096 {
            self.em.markers.push(x0 as f32 + 0.5);
            self.em.markers.push(y0 as f32 + 0.5);
            self.em.markers.push(1.0);
            self.em.markers.push(x0 as f32 + 0.5);
            self.em.markers.push(((y0 + self.h / 2) % self.h) as f32 + 0.5);
            self.em.markers.push(-1.0);
        }
        self.em.invalidate_phases();
    }

    /// B uniforme con n cuantos de flujo: q·B = 2πn/(W·H) por plaqueta, gauge de Landau
    /// A_y = B·x más A_x = −B·W·y en la costura x = W − 1 → 0. En 3D, en cada plano z.
    pub fn set_uniform_magnetic_field(&mut self, n_flux: i32) {
        if !self.ensure_em_static_buffers() {
            return;
        }
        let n = self.n;
        let (w, h) = (self.w, self.h);
        let q = if self.em.q != 0.0 { self.em.q } else { 1.0 };
        let b = 2.0 * PI * n_flux as f64 / (q * (w * h) as f64);
        for z in 0..self.d {
            for y in 0..h {
                for x in 0..w {
                    let i = self.idx(x, y, z);
                    self.em.a[n + i] += b * x as f64;
                    if x == w - 1 {
                        self.em.a[i] -= b * (w as f64) * y as f64;
                    }
                }
            }
        }
        self.em.invalidate_phases();
    }

    /// B por plaqueta del campo uniforme de n cuantos (q·B = 2πn/(W·H)).
    pub fn uniform_field_b(&self, n_flux: i32) -> f64 {
        let q = if self.em.q != 0.0 { self.em.q } else { 1.0 };
        2.0 * PI * n_flux as f64 / (q * (self.w * self.h) as f64)
    }

    /// Suma un E uniforme (el modo k = 0). Dinámico: se suma a E. Estático: es un campo externo
    /// que hace crecer A como −E·t (fuerza constante sin reacción).
    pub fn set_uniform_electric_field(&mut self, ex: f32, ey: f32, ez: f32) {
        if !(ex.is_finite() && ey.is_finite() && ez.is_finite()) {
            return;
        }
        let n = self.n;
        let v = [
            (ex as f64).clamp(-1e6, 1e6),
            (ey as f64).clamp(-1e6, 1e6),
            if self.dim == 3 { (ez as f64).clamp(-1e6, 1e6) } else { 0.0 },
        ];
        if self.em.mode == 2 {
            if !self.ensure_em_full_buffers() {
                return;
            }
            for (a, &va) in v.iter().enumerate().take(self.dim) {
                for slot in &mut self.em.e[a * n..(a + 1) * n] {
                    *slot += va;
                }
            }
        } else {
            self.em.uniform_e = v;
        }
    }

    /// Carga externa fija (gaussiana de σ = radius, total `charge`): un núcleo infinitamente
    /// pesado. Se suma −∇φ_ext a E y se guarda ρ_ext para el residuo de Gauss.
    pub fn add_static_charge(&mut self, x: i32, y: i32, z: i32, charge: f32, radius: f32) {
        if !(charge.is_finite() && radius.is_finite()) {
            return;
        }
        let charge = charge.clamp(-1e6, 1e6);
        if !self.ensure_em_full_buffers() {
            return;
        }
        let n = self.n;
        let sigma = (radius as f64).max(0.3);
        let c = self.wrap_cell(x, y, z);
        let (cx, cy, cz) = self.coords(c);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let Some(mut src) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para asignar el perfil de carga externa.");
            return;
        };
        let mut tot = 0.0;
        for (i, dst) in src.iter_mut().enumerate().take(n) {
            let (px, py, pz) = self.coords(i);
            let dx = crate::util::min_image(px as f64 - cx as f64, dims[0]);
            let dy = crate::util::min_image(py as f64 - cy as f64, dims[1]);
            let dz = if self.dim == 3 { crate::util::min_image(pz as f64 - cz as f64, dims[2]) } else { 0.0 };
            let e = (-(dx * dx + dy * dy + dz * dz) / (2.0 * sigma * sigma)).exp();
            *dst = e;
            tot += e;
        }
        if tot <= 0.0 {
            return;
        }
        let s = charge as f64 / tot;
        for v in src.iter_mut() {
            *v *= s;
        }
        for (dst, &sv) in self.em.rho_ext.iter_mut().zip(&src).take(n) {
            *dst += sv;
        }
        self.em.has_ext = true;
        self.em_add_gradient_field(&src);
        if self.sm.active {
            self.sm_store_gauss_ref();
        } else if self.higgs.mode > 0 {
            self.higgs_store_gauss_ref();
        }
        if self.em.markers.len() + 3 <= 3 * 4096 {
            self.em.markers.push(cx as f32 + 0.5);
            self.em.markers.push(cy as f32 + 0.5);
            self.em.markers.push(if charge >= 0.0 { 2.0 } else { -2.0 });
        }
    }

    /// A = E = 0, sin cargas ni corrientes externas.
    pub fn clear_em(&mut self) {
        self.em.a.fill(0.0);
        self.em.e.fill(0.0);
        self.em.j.fill(0.0);
        self.em.rho_ext.fill(0.0);
        self.em.j_ext.fill(0.0);
        self.em.dp_a.fill(0.0);
        self.em.dp_e.fill(0.0);
        self.em.has_ext = false;
        self.em.has_j_ext = false;
        self.em.uniform_e = [0.0; 3];
        self.em.markers.clear();
        self.em.invalidate_phases();
        let links = self.dim * self.n;
        if self.ncol > 1 || self.sm.active || self.higgs.mode >= 2 {
            self.ym.reset_fields(links);
        }
        if self.sm.active {
            self.sm.ym3.reset_fields(links);
        }
        if self.sm.active {
            self.sm_store_gauss_ref();
        } else if self.higgs.mode > 0 {
            self.higgs_store_gauss_ref();
        } else if self.ncol > 1 {
            if self.em.mode == 2 {
                self.ym_init_gauss();
            }
        } else if self.em.mode == 2 {
            // En modo dinámico, E = 0 con materia cargada violaría la ley de Gauss: se reinicializa.
            self.em_init_gauss();
        }
    }

    /// Residuo de Gauss: max|div E − q(ρ − ⟨ρ⟩) − (ρ_ext − ⟨ρ_ext⟩)|.
    pub fn gauss_residual(&self) -> f64 {
        if self.higgs.mode != 0 {
            let r = self.higgs_gauss_residual_parts();
            return crate::util::max_propagating_nan(r[0], r[1]);
        }
        if self.em.mode == 0 {
            return 0.0;
        }
        if self.ncol > 1 {
            return self.ym_gauss_residual();
        }
        self.em_gauss_residual()
    }

    /// Energía del campo: ½Σ E(t−½)·E(t+½) + κ Σ B²/2 (o la compacta (1 − cos qB)/q²): la energía
    /// del leapfrog, con E(t+½) = E(t−½) + κ·F/s. Sin asignaciones temporales.
    pub fn em_energy(&mut self) -> f64 {
        if self.ncol > 1 {
            return self.ym_energy();
        }
        let n = self.n;
        let dim = self.dim;
        let links = dim * n;
        if self.em.a.len() < links || self.em.e.len() < links {
            return 0.0;
        }
        let s = self.em.substeps.max(1) as f64;
        let sync = self.em.mode == 2;
        let q = self.em.q;
        let compact = self.em.compact && q.abs() >= 1e-15;
        let mut b2 = 0.0;
        let mut ef = 0.0;
        for a in 0..dim {
            let a_off = a * n;
            for b in (a + 1)..dim {
                let b_off = b * n;
                for i in 0..n {
                    let ia = self.nb(i, a, 1);
                    let ib = self.nb(i, b, 1);
                    let bb = self.em.a[a_off + i] + self.em.a[b_off + ia] - self.em.a[a_off + ib] - self.em.a[b_off + i];
                    b2 += if compact { 2.0 * (1.0 - (q * bb).cos()) / (q * q) } else { bb * bb };
                    if sync {
                        let p = if compact { (q * bb).sin() / q } else { bb };
                        ef += p * (self.em.e[a_off + i] + self.em.e[b_off + ia] - self.em.e[a_off + ib] - self.em.e[b_off + i]);
                    }
                }
            }
        }
        let e2_base: f64 = self.em.e.iter().take(links).map(|&e| e * e).sum();
        let e2 = if sync { e2_base + (self.em.kappa / s) * ef } else { e2_base };
        0.5 * e2 + 0.5 * self.em.kappa * b2
    }

    /// rms de E por enlace (el HUD avisa si crece de forma exponencial).
    /// rms de E por enlace (SU(N): |Ẽ| por enlace, sumando las componentes de color).
    pub fn em_e_rms(&self) -> f64 {
        if self.ncol > 1 {
            let s: f64 = self.ym.e.iter().map(|v| v * v).sum();
            return (s / (self.dim * self.n).max(1) as f64).sqrt();
        }
        let s: f64 = self.em.e.iter().map(|v| v * v).sum();
        (s / self.em.e.len().max(1) as f64).sqrt()
    }

    /// Densidad de energía del campo por celda (½|E|² de sus enlaces + κB²/2 o acción compacta de Wilson).
    pub fn compute_field_energy_density(&mut self) {
        if self.ncol > 1 {
            self.compute_colour_field_densities();
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let n = self.n;
        let q = self.em.q;
        let compact = self.em.compact && q.abs() >= 1e-15;
        let q2 = q * q;
        let has_e = self.em.e.len() >= self.dim * n;
        for i in 0..n {
            let mut s = 0.0;
            for a in 0..self.dim {
                if has_e {
                    s += 0.5 * self.em.e[a * n + i].powi(2);
                }
                for b in (a + 1)..self.dim {
                    let bb = self.plaquette_b(i, a, b);
                    s += if compact {
                        self.em.kappa * (1.0 - (q * bb).cos()) / q2
                    } else {
                        0.5 * self.em.kappa * bb * bb
                    };
                }
            }
            self.em.energy_density[i] = s as f32;
        }
    }

    pub fn field_energy_density_ptr(&self) -> *const f32 {
        if self.ncol > 1 {
            return crate::util::slice_ptr_or_null(&self.ym.energy_density);
        }
        crate::util::slice_ptr_or_null(&self.em.energy_density)
    }

    pub fn field_energy_density_len(&self) -> u32 {
        if self.ncol > 1 {
            return self.ym.energy_density.len() as u32;
        }
        self.em.energy_density.len() as u32
    }

    /// Transformación gauge aleatoria: despacha al grupo activo (SM, TWD, Higgs no abeliano, SU(N) o U(1)).
    pub fn apply_random_gauge_transform(&mut self, amplitude: f32, seed: u32) {
        if !amplitude.is_finite() {
            return;
        }
        if self.sm.active {
            self.sm_random_gauge(amplitude, seed);
            return;
        }
        if self.scenario_state.twd().is_some_and(|t| t.active) {
            self.twd_random_gauge(amplitude, seed);
            return;
        }
        if self.higgs.mode == 2 || self.higgs.mode == 3 {
            self.apply_higgs_nonabelian_gauge(amplitude, seed);
            return;
        }
        if self.ncol > 1 {
            self.ym_random_gauge(amplitude, seed);
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let n = self.n;
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x6A06E);
        let Some(mut chi) = crate::util::try_alloc_vec(n, 0.0f64) else {
            self.set_message("Memoria insuficiente para la transformación gauge.");
            return;
        };
        for v in &mut chi {
            *v = amplitude as f64 * rng.gauss();
        }
        let q = self.em.q;
        if self.higgs.mode == 1 && self.higgs.phi.len() >= 2 * n && self.higgs.pi.len() >= 2 * n {
            // φ → e^{iqχ}φ y π → e^{iqχ}π (la ley de Gauss y |φ| no cambian)
            let rot_u1 = |buf: &mut [f64]| {
                for (i, &ch) in chi.iter().enumerate() {
                    let (s, c) = (q * ch).sin_cos();
                    let (re, im) = (buf[2 * i], buf[2 * i + 1]);
                    buf[2 * i] = re * c - im * s;
                    buf[2 * i + 1] = re * s + im * c;
                }
            };
            rot_u1(&mut self.higgs.phi);
            rot_u1(&mut self.higgs.pi);
            if self.higgs.has_pins && self.higgs.pin_val.len() >= 2 * n {
                rot_u1(&mut self.higgs.pin_val);
            }
        }
        if self.sw.active {
            let st = 2 * self.sw_namp();
            let mut bufs = vec![std::mem::take(&mut self.sw.psi)];
            bufs.extend(std::mem::take(&mut self.sw.parts));
            for b in bufs.iter_mut() {
                for (i, &ch) in chi.iter().enumerate() {
                    let (s, c) = (q * ch).sin_cos();
                    for k in 0..st / 2 {
                        let (re, im) = (b[i * st + 2 * k], b[i * st + 2 * k + 1]);
                        b[i * st + 2 * k] = re * c - im * s;
                        b[i * st + 2 * k + 1] = re * s + im * c;
                    }
                }
            }
            self.sw.psi = bufs.remove(0);
            self.sw.parts = bufs;
            self.sw_mirror();
        } else if self.has_matter_read() {
            let stride = self.stride();
            let namp = self.namp();
            for (i, &ch) in chi.iter().enumerate() {
                let (s, c) = (q * ch).sin_cos();
                for k in 0..namp {
                    let re = self.buffer_read[i * stride + 2 * k] as f64;
                    let im = self.buffer_read[i * stride + 2 * k + 1] as f64;
                    self.buffer_read[i * stride + 2 * k] = (re * c - im * s) as f32;
                    self.buffer_read[i * stride + 2 * k + 1] = (re * s + im * c) as f32;
                }
            }
        }
        for a in 0..self.dim {
            for i in 0..n {
                let ip = self.nb(i, a, 1);
                self.em.a[a * n + i] += chi[ip] - chi[i];
            }
        }
        self.em.invalidate_phases();
    }

    /// Corriente externa fija en un enlace (axis 0/1/2): se resta de E en cada paso, como q·J.
    pub fn add_static_current(&mut self, x: i32, y: i32, z: i32, axis: u32, current: f32) {
        if !current.is_finite() {
            return;
        }
        if !self.ensure_em_full_buffers() {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let i = self.wrap_cell(x, y, z);
        self.em.j_ext[a * self.n + i] += (current as f64).clamp(-1e6, 1e6);
        self.em.has_j_ext = true;
    }

    /// Las corrientes externas se encienden linealmente durante `steps` pasos desde t = 0 (0 = de golpe).
    pub fn set_current_ramp(&mut self, steps: u32) {
        self.em.j_ext_ramp = steps;
    }

    /// Hace oscilar las corrientes externas como sin(ωt) (antena dipolar); ω = 0 las deja fijas.
    pub fn set_current_oscillation(&mut self, omega: f32) {
        if omega.is_finite() {
            self.em.j_ext_omega = omega as f64;
        }
    }

    /// Capa absorbente de anchura `width` en los bordes del toro: E y A se multiplican por
    /// (1 − f) en cada subpaso, con f creciendo cuadráticamente hasta `strength`.
    pub fn set_absorbing_layer(&mut self, width: u32, strength: f32) {
        if !strength.is_finite() {
            return;
        }
        let strength = (strength as f64).clamp(0.0, 1.0);
        if width == 0 || strength == 0.0 {
            self.em.absorb.iter_mut().for_each(|v| *v = 0.0);
            self.em.has_absorb = false;
            return;
        }
        if !self.ensure_em_full_buffers() {
            return;
        }
        let wd = width as f64;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let mut d = f64::INFINITY;
            let dims = [self.w, self.h, self.d];
            for (a, c) in [x, y, z].into_iter().enumerate() {
                if a == 2 && self.dim == 2 {
                    continue;
                }
                let l = dims[a];
                if l <= 1 {
                    continue;
                }
                d = d.min(c as f64 + 0.5).min(l as f64 - c as f64 - 0.5);
            }
            self.em.absorb[i] = if d.is_finite() && d < wd { (strength * ((wd - d) / wd).powi(2)) as f32 } else { 0.0 };
        }
        self.em.has_absorb = true;
    }

    /// B_ab de la plaqueta (a, b) en una celda (a, b ∈ 0..dim).
    pub fn plaquette_field(&self, x: i32, y: i32, z: i32, a: u32, b: u32) -> f64 {
        let (a, b) = ((a as usize).min(self.dim - 1), (b as usize).min(self.dim - 1));
        if a == b {
            return 0.0;
        }
        self.plaquette_b(self.wrap_cell(x, y, z), a, b)
    }

    /// E_a en el enlace r → r + â.
    pub fn link_e(&self, x: i32, y: i32, z: i32, axis: u32) -> f64 {
        if self.em.e.len() < self.dim * self.n {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        self.em.e[a * self.n + self.wrap_cell(x, y, z)]
    }

    /// A_a en el enlace r → r + â.
    pub fn link_a(&self, x: i32, y: i32, z: i32, axis: u32) -> f64 {
        if self.em.a.len() < self.dim * self.n {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        self.em.a[a * self.n + self.wrap_cell(x, y, z)]
    }

    /// Fija A_a en un enlace (pulsos de fotones y montajes del laboratorio).
    pub fn set_link_a(&mut self, x: i32, y: i32, z: i32, axis: u32, value: f64) {
        if !value.is_finite() {
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let i = self.wrap_cell(x, y, z);
        self.em.a[a * self.n + i] = value.clamp(-1e6, 1e6);
        self.em.invalidate_phases();
    }

    /// Pulso gaussiano de A_axis(x) (σ = sigma, amplitud amp) centrado en x0, uniforme en y, z.
    pub fn add_photon_pulse(&mut self, x0: f32, sigma: f32, amp: f32, axis: u32) {
        if !(x0.is_finite() && sigma.is_finite() && amp.is_finite()) || sigma <= 0.0 {
            return;
        }
        if !self.ensure_em_static_buffers() {
            return;
        }
        let a = (axis as usize).min(self.dim - 1);
        let amp = (amp as f64).clamp(-1e6, 1e6);
        let w = self.w as f64;
        for i in 0..self.n {
            let x = (i % self.w) as f64;
            let dx = crate::util::min_image(x - x0 as f64, w);
            self.em.a[a * self.n + i] += amp * (-(dx * dx) / (2.0 * (sigma as f64).powi(2))).exp();
        }
        self.em.invalidate_phases();
    }

    /// Copia el estado del campo U(1) de otro universo con la misma malla (modo, q, κ, s, A, E,
    /// cargas/corrientes externas, capa absorbente y fotón oscuro). Sirve para comparar dos evoluciones.
    pub fn copy_em_from(&mut self, other: &QuantumSpacetimeUniverse) {
        let _ = self.copy_em_from_inner(other);
    }
}
