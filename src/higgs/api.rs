//! Interfaz `#[wasm_bindgen]` del campo de Higgs: modos abeliano y doblete, vórtices y perfiles.

use super::HiggsField;
use crate::sun::C;
use crate::util::{cx, min_image};
use crate::QuantumSpacetimeUniverse;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.12: 0 = desactivado, 1 = abeliano (U(1)), 2 = doblete SU(2)×U(1). Pone φ = v (o
    /// Φ = (0, v)), π = 0 y los campos a cero; la materia queda en pausa. Usa q, κ = c² y s del
    /// modo electromagnetismo (y g, g′ de `set_electroweak_couplings` en el doblete).
    pub fn set_higgs(&mut self, mode: u32, v: f32, lambda: f32) {
        self.message.clear();
        if mode == 3 {
            self.set_message("El Higgs adjunto se activa con set_adjoint_higgs (§2.12, 3D).");
            return;
        }
        if mode == 0 && self.sm.active {
            self.set_message("No se puede desactivar el Higgs mientras el modelo estándar esté activo.");
            return;
        }
        if mode == 0 && self.higgs.mode == 0 {
            return;
        }
        if mode != 0 && self.scenario != 0 {
            self.set_message("El campo de Higgs se usa en el escenario materia (la materia queda en pausa).");
            return;
        }
        let v_new = crate::util::clamp_finite(v as f64, 0.0, 10.0, 1.0);
        let lam_new = crate::util::clamp_finite(lambda as f64, 0.0, 10.0, 0.0);
        match mode {
            0 => {
                let was_su2 = self.higgs.mode >= 2 || self.ncol > 1;
                self.higgs = HiggsField::new();
                self.higgs.v = v_new;
                self.higgs.lambda = lam_new;
                self.bos.record = false;
                if was_su2 {
                    self.resize_colour(1);
                }
                self.em = crate::em::EmField::new(self.w, self.h, self.d);
                self.sync_engine();
                self.clear();
                return;
            }
            1 => {
                if !self.check_mode_budget(self.estimate_higgs_bytes(2), "Higgs abeliano") {
                    return;
                }
                if self.ncol > 1 {
                    self.resize_colour_gauge_only(1);
                }
                if !self.higgs_alloc(2) {
                    self.higgs = HiggsField::new();
                    self.sync_engine();
                    return;
                }
                self.higgs.v = v_new;
                self.higgs.lambda = lam_new;
                self.higgs.mode = 1;
                self.higgs.bias = 0.0;
                let n = self.n;
                for i in 0..n {
                    self.higgs.phi[2 * i] = self.higgs.v;
                }
            }
            _ => {
                let total_bytes = self
                    .estimate_colour_bytes_gauge_only(2)
                    .and_then(|c| self.estimate_higgs_bytes(4).and_then(|h| c.checked_add(h)));
                if !self.check_mode_budget(total_bytes, "Higgs doblete SU(2)×U(1)") {
                    return;
                }
                if self.ncol != 2 {
                    if !self.resize_colour_gauge_only(2) {
                        return;
                    }
                } else {
                    self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
                    let Some(ym) = crate::yangmills::YmField::try_new(2, self.dim, self.n) else {
                        self.higgs = HiggsField::new();
                        self.em.mode = 0;
                        self.ncol = 1;
                        self.sync_engine();
                        self.set_message("Memoria insuficiente para asignar el campo de Yang–Mills.");
                        return;
                    };
                    self.ym = ym;
                }
                if !self.higgs_alloc(4) {
                    self.higgs = HiggsField::new();
                    if self.ncol > 1 {
                        self.ncol = 1;
                        self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
                    }
                    self.sync_engine();
                    return;
                }
                self.e_cap = 0.0;
                self.higgs.v = v_new;
                self.higgs.lambda = lam_new;
                self.higgs.mode = 2;
                self.em.q = 0.5 * self.higgs.gp;
                let n = self.n;
                for i in 0..n {
                    self.higgs.phi[4 * i + 2] = self.higgs.v;
                }
            }
        }
        self.higgs_enforce_cfl();
        self.bos.record = false;
        self.sync_engine();
        self.clear();
        if !self.ensure_em_buffers() {
            self.higgs = HiggsField::new();
            self.em.mode = 0;
            if self.ncol > 1 {
                self.ncol = 1;
                self.ym = crate::yangmills::YmField::new(1, self.dim, 0);
            }
            self.sync_engine();
            return;
        }
        self.em.mode = 2;
        for v in self.em.a.iter_mut() {
            *v = 0.0;
        }
        for v in self.em.e.iter_mut() {
            *v = 0.0;
        }
        self.em.has_ext = false;
        self.em.has_j_ext = false;
        for v in self.em.rho_ext.iter_mut() {
            *v = 0.0;
        }
        self.em.markers.clear();
        self.higgs_store_gauss_ref();
        self.em.invalidate_phases();
    }

    pub fn higgs_mode(&self) -> u32 {
        self.higgs.mode
    }

    pub fn higgs_g(&self) -> f64 {
        self.higgs.g
    }

    pub fn higgs_gp(&self) -> f64 {
        self.higgs.gp
    }

    /// Doblete: SU(2) con g y U(1)_Y con g′ (la carga U(1) del Higgs es g′/2).
    pub fn set_electroweak_couplings(&mut self, g: f32, g_prime: f32) {
        self.message.clear();
        if self.sm.active {
            self.set_message("En el modelo estándar los acoplamientos electrodébiles se configuran con set_scenario_sm.");
            return;
        }
        if !(g.is_finite() && g_prime.is_finite()) {
            return;
        }
        let prev_kappa = self.em.kappa;
        let prev_lambda = self.higgs.lambda;
        self.higgs.g = g.clamp(-10.0, 10.0) as f64;
        self.higgs.gp = g_prime.clamp(-10.0, 10.0) as f64;
        if self.higgs.mode >= 2 {
            if self.higgs.mode == 2 {
                self.em.q = 0.5 * self.higgs.gp;
                self.em.invalidate_phases();
            }
            self.higgs_enforce_cfl();
            self.higgs_store_gauss_ref();
            if self.bos.record && (self.em.kappa != prev_kappa || self.higgs.lambda != prev_lambda) {
                self.bos.record = false;
            }
        }
    }

    /// U(1) de Wilson, (κ/q²)·Σ(1 − cos qB): necesaria para meter flujo neto en el toro.
    pub fn set_compact_magnetic_energy(&mut self, compact: bool) {
        self.em.compact = compact;
    }

    pub fn compact_magnetic_energy(&self) -> bool {
        self.em.compact
    }

    /// n cuantos 2π/q repartidos uniformemente (gauge de Landau con costura). Exige la energía
    /// compacta: con la no compacta, el flujo total de cada plano es exactamente cero.
    pub fn set_uniform_flux(&mut self, n_flux: i32) {
        if !self.em.compact {
            self.set_message("El flujo neto en el toro exige la energía magnética compacta (§2.12).");
            return;
        }
        self.set_uniform_magnetic_field(n_flux);
    }

    /// 3D: dos monopolos magnéticos externos de carga ±2π/q unidos por una cuerda de Dirac fija a
    /// lo largo de z, en la columna (x, y), entre z y z + length. El Higgs no la ve (flujo 2π/q).
    pub fn add_monopole_pair(&mut self, x: i32, y: i32, z: i32, length: u32) {
        self.message.clear();
        if self.dim != 3 || self.higgs.mode != 1 {
            self.set_message("Los monopolos externos son del Higgs abeliano en 3D.");
            return;
        }
        let q = if self.higgs_q() != 0.0 { self.higgs_q() } else { 1.0 };
        let flux = 2.0 * PI / q;
        let len = length.min((self.d as u32).saturating_mul(4).max(1)).min(4096) as i32;
        for k in 0..len {
            let i = self.wrap_cell(x, y, z.wrapping_add(k));
            self.higgs.string_b[i] += flux;
        }
        self.higgs.has_string = true;
    }

    /// Flujo total (B[A] + cuerdas) por el plano z = cte, en unidades de 2π/q.
    pub fn higgs_plane_flux(&self, z: i32) -> f64 {
        let q = if self.higgs_q() != 0.0 { self.higgs_q() } else { 1.0 };
        let zz = if self.dim == 3 { crate::util::wrap_i(z, self.d) } else { 0 };
        let mut s = 0.0;
        for y in 0..self.h {
            for x in 0..self.w {
                s += self.higgs_bt(self.idx(x, y, zz), 0, 1);
            }
        }
        s * q / (2.0 * PI)
    }

    /// Cuenta los vórtices por el número invariante de plaqueta (en 3D, en el corte z = slice).
    pub fn higgs_vortex_count(&mut self) -> u32 {
        self.higgs.vortices.clear();
        if self.higgs.mode != 1 {
            return 0;
        }
        let z = if self.dim == 3 { self.slice } else { 0 };
        for y in 0..self.h {
            for x in 0..self.w {
                let i = self.idx(x, y, z);
                let w = self.higgs_winding(i);
                if w != 0 && self.higgs.vortices.len() < 3 * 4096 {
                    self.higgs.vortices.push(x as f32 + 0.5);
                    self.higgs.vortices.push(y as f32 + 0.5);
                    self.higgs.vortices.push(w as f32);
                }
            }
        }
        (self.higgs.vortices.len() / 3) as u32
    }

    /// n × 3 floats: [x, y, devanado] del último `higgs_vortex_count`.
    pub fn higgs_vortices_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.higgs.vortices)
    }

    pub fn higgs_vortices_len(&self) -> u32 {
        self.higgs.vortices.len() as u32
    }

    /// Σ|π|² + c²Σ|Dφ|² + λΣ(|φ|² − v²)² + la energía de los campos gauge (SU(2) con 1/g²).
    /// En el adjunto: ½Σπ² + ½c²Σ|DΦ|² + λ/4·Σ(|φ|² − v²)² + la energía gauge.
    pub fn higgs_energy(&mut self) -> f64 {
        if self.higgs.mode == 0 {
            return 0.0;
        }
        self.higgs_compute_energy_density()
    }

    /// Energía dentro de la esfera (círculo en 2D) de radio r alrededor de (x, y, z).
    pub fn higgs_energy_in_sphere(&mut self, x: f32, y: f32, z: f32, radius: f32) -> f64 {
        if self.higgs.mode == 0 || !(x.is_finite() && y.is_finite() && z.is_finite() && radius.is_finite()) || radius <= 0.0 {
            return 0.0;
        }
        self.higgs_compute_energy_density();
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let r2 = (radius as f64).powi(2);
        let mut s = 0.0;
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - x as f64, dims[0]);
            let dy = min_image(py as f64 - y as f64, dims[1]);
            let dz = if self.dim == 3 { min_image(pz as f64 - z as f64, dims[2]) } else { 0.0 };
            if dx * dx + dy * dy + dz * dz < r2 {
                s += self.higgs.energy_density[i] as f64;
            }
        }
        s
    }
}

impl QuantumSpacetimeUniverse {
    pub fn higgs_energy_density_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.higgs.energy_density)
    }

    pub fn higgs_energy_density_len(&self) -> u32 {
        self.higgs.energy_density.len() as u32
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Residuo de Gauss del Higgs: [SU(2) o abeliano, U(1) del doblete].
    pub fn higgs_gauss_residuals(&self) -> Vec<f64> {
        if self.higgs.mode == 0 {
            return vec![0.0, 0.0];
        }
        self.higgs_gauss_residual_parts().to_vec()
    }

    /// Componente k del campo de Higgs en una celda (abeliano: Re, Im; doblete: Re Φ₁, Im Φ₁,
    /// Re Φ₂, Im Φ₂; adjunto: φ¹, φ², φ³).
    pub fn higgs_phi_at(&self, x: i32, y: i32, z: i32, k: u32) -> f64 {
        if self.higgs.mode == 0 {
            return 0.0;
        }
        let i = self.wrap_cell(x, y, z);
        let k = (k as usize).min(self.higgs.nf - 1);
        self.higgs.phi[i * self.higgs.nf + k]
    }
}

impl QuantumSpacetimeUniverse {
    /// |φ| en una celda.
    pub fn higgs_abs_at(&self, x: i32, y: i32, z: i32) -> f64 {
        if self.higgs.mode == 0 {
            return 0.0;
        }
        let i = self.wrap_cell(x, y, z);
        let nf = self.higgs.nf;
        self.higgs.phi[i * nf..(i + 1) * nf].iter().map(|v| v * v).sum::<f64>().sqrt()
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Masas del vacío: abeliano [m_γ, m_H, λ_L, ξ_H]; doblete [M_W, M_Z, cos θ_W, m_H];
    /// adjunto [m_W, m_H, 4πκv/g, 0].
    pub fn higgs_masses(&self) -> Vec<f64> {
        let c2 = self.higgs_c2();
        let v = self.higgs.v;
        let lam = self.higgs.lambda;
        match self.higgs.mode {
            1 => {
                let q = self.higgs_q();
                let mg = (2.0 * c2 * q * q * v * v).sqrt();
                let mh = (4.0 * lam * v * v).sqrt();
                let c = c2.sqrt();
                vec![mg, mh, if mg > 0.0 { c / mg } else { f64::INFINITY }, if mh > 0.0 { c / mh } else { f64::INFINITY }]
            }
            2 => {
                let (g, gp) = (self.higgs.g.abs(), self.higgs.gp.abs());
                let mw = (c2 * g * g * v * v / 2.0).sqrt();
                let mz = (c2 * (g * g + gp * gp) * v * v / 2.0).sqrt();
                let gn = (g * g + gp * gp).sqrt();
                let cw = if gn > 1e-15 { g / gn } else { 1.0 };
                vec![mw, mz, cw, (4.0 * lam * v * v).sqrt()]
            }
            3 => {
                let g = self.higgs.g.abs();
                let mono = if g > 1e-15 { 4.0 * PI * self.em.kappa * v / g } else { f64::INFINITY };
                vec![c2.sqrt() * g * v, (2.0 * lam).sqrt() * v, mono, 0.0]
            }
            _ => vec![0.0; 4],
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// Siembra φ = v + amp_phi·ruido complejo y π = amp_pi·ruido (y lo guarda como referencia de
    /// Gauss): el estado aleatorio de los tests de Gauss.
    pub fn seed_higgs_random(&mut self, amp_phi: f32, amp_pi: f32, seed: u32) {
        if self.higgs.mode == 0 || !(amp_phi.is_finite() && amp_pi.is_finite()) {
            return;
        }
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x4166_5300);
        let nf = self.higgs.nf;
        let v = self.higgs.v;
        for i in 0..self.n {
            for k in 0..nf {
                let base = match (self.higgs.mode, k) {
                    (1, 0) | (2, 2) => v,
                    (3, 2) => v,
                    _ => 0.0,
                };
                self.higgs.phi[i * nf + k] = base + amp_phi as f64 * rng.gauss();
                self.higgs.pi[i * nf + k] = amp_pi as f64 * rng.gauss();
            }
        }
        self.higgs_store_gauss_ref();
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Ruido en φ (φ += amp·ruido) sin tocar π: la semilla de las relajaciones.
    pub fn add_higgs_noise(&mut self, amp: f32, seed: u32) {
        if self.higgs.mode == 0 || !amp.is_finite() {
            return;
        }
        let mut rng = crate::rng::SplitMix64::new(seed as u64 ^ 0x4e01_5e00);
        for v in self.higgs.phi.iter_mut() {
            *v += amp as f64 * rng.gauss();
        }
        self.higgs_store_gauss_ref();
    }

    /// Onda estacionaria de amplitud `amp` con k = 2π·k_index/W a lo largo de x.
    /// Abeliano: 0 = fotón (A_y), 1 = Higgs (|φ|), 2 = fase de φ.
    /// Doblete: 0 = W¹ (U_y), 1 = W³ (U_y), 2 = B (A_y), 3 = Higgs (Φ₂).
    pub fn seed_higgs_wave(&mut self, kind: u32, k_index: u32, amp: f32) {
        if !matches!(self.higgs.mode, 1 | 2) || self.dim < 2 || !amp.is_finite() {
            return;
        }
        let n = self.n;
        if !self.ensure_em_buffers() || self.em.a.len() < 2 * n {
            return;
        }
        let phi_ok = match self.higgs.mode {
            1 => self.higgs.phi.len() >= 2 * n,
            2 => self.higgs.phi.len() >= 4 * n && self.ym.u.len() >= 8 * self.dim * n,
            _ => true,
        };
        if !phi_ok {
            return;
        }
        let k = 2.0 * PI * k_index as f64 / self.w as f64;
        let amp = amp as f64;
        for i in 0..n {
            let (x, _, _) = self.coords(i);
            let c = (k * x as f64).cos();
            match (self.higgs.mode, kind) {
                (1, 0) | (2, 2) => self.em.a[n + i] += amp * c,
                (1, 1) => self.higgs.phi[2 * i] += amp * c,
                (1, 2) => {
                    let (s, co) = (amp * c).sin_cos();
                    let (r, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
                    self.higgs.phi[2 * i] = r * co - im * s;
                    self.higgs.phi[2 * i + 1] = r * s + im * co;
                }
                (2, 0) | (2, 1) => {
                    let mut th = [0.0f64; 3];
                    th[if kind == 0 { 0 } else { 2 }] = amp * c;
                    let ex = self.ym.alg.exp_minus_i(&th);
                    let u = self.ym.link(n + i).mul(&ex);
                    self.ym.set_link(n + i, &u);
                }
                (2, 3) => self.higgs.phi[4 * i + 2] += amp * c,
                _ => {}
            }
        }
        self.em.invalidate_phases();
        self.higgs_store_gauss_ref();
    }

    /// Vórtice de devanado w en (x, y): φ ← φ·f(r)·e^{iwθ}, con θ la suma de imágenes del toro
    /// y f(r) = r/√(r² + core²). La carga total del toro debe ser 0 para que la fase sea periódica.
    pub fn imprint_higgs_vortex(&mut self, x: f32, y: f32, winding: i32, core: f32) {
        if self.higgs.mode != 1 || !(x.is_finite() && y.is_finite() && core.is_finite()) {
            return;
        }
        let (w, h) = (self.w as f64, self.h as f64);
        let xw = (x as f64).rem_euclid(w);
        let yw = (y as f64).rem_euclid(h);
        let core2 = (core as f64).powi(2).max(1e-6);
        let wh = self.w * self.h;
        if self.d > 1 {
            // En 3D las 81 imágenes periódicas (ox, oy) solo dependen de (x, y): precomputar tabla 2D `w×h` (P2-10).
            if let Some(mut table) = crate::util::try_alloc_vec(wh, (0.0f64, 0.0f64)) {
                for py in 0..self.h {
                    let dy = min_image(py as f64 - yw, h);
                    for px in 0..self.w {
                        let (pr, pi) = crate::util::periodic_vortex_phase_unit(px as f64 - xw, py as f64 - yw, w, h, 4);
                        let dx = min_image(px as f64 - xw, w);
                        let r2 = dx * dx + dy * dy;
                        let f = (r2 / (r2 + core2)).sqrt();
                        let (c, s) = crate::util::complex_powi_unit(pr, pi, winding);
                        table[py * self.w + px] = (f * c, f * s);
                    }
                }
                for z in 0..self.d {
                    let z_base = z * wh;
                    for (xy, &(fc, fs)) in table.iter().enumerate() {
                        let i = z_base + xy;
                        let (re, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
                        self.higgs.phi[2 * i] = re * fc - im * fs;
                        self.higgs.phi[2 * i + 1] = re * fs + im * fc;
                    }
                }
                self.higgs_store_gauss_ref();
                return;
            }
        }
        for i in 0..self.n {
            let (px, py, _) = self.coords(i);
            let (pr, pi) = crate::util::periodic_vortex_phase_unit(px as f64 - xw, py as f64 - yw, w, h, 4);
            let dx = min_image(px as f64 - xw, w);
            let dy = min_image(py as f64 - yw, h);
            let r2 = dx * dx + dy * dy;
            let f = (r2 / (r2 + core2)).sqrt();
            let (c, s) = crate::util::complex_powi_unit(pr, pi, winding);
            let (re, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
            self.higgs.phi[2 * i] = f * (re * c - im * s);
            self.higgs.phi[2 * i + 1] = f * (re * s + im * c);
        }
        self.higgs_store_gauss_ref();
    }

    /// Fija φ (y π = 0) en las celdas a menos de `radius` de (x, y, z), con su valor actual:
    /// los núcleos fijados de §3.9.
    pub fn pin_higgs_cells(&mut self, x: f32, y: f32, z: f32, radius: f32) {
        if self.higgs.mode == 0 || !(x.is_finite() && y.is_finite() && z.is_finite() && radius.is_finite()) || radius < 0.0 {
            return;
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let nf = self.higgs.nf;
        let r2 = (radius as f64).powi(2);
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - x as f64, dims[0]);
            let dy = min_image(py as f64 - y as f64, dims[1]);
            let dz = if self.dim == 3 { min_image(pz as f64 - z as f64, dims[2]) } else { 0.0 };
            if dx * dx + dy * dy + dz * dz <= r2 {
                self.higgs.pinned[i] = 1;
                for k in 0..nf {
                    self.higgs.pin_val[i * nf + k] = self.higgs.phi[i * nf + k];
                    self.higgs.pi[i * nf + k] = 0.0;
                }
                self.higgs.has_pins = true;
            }
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// Fija solo la fase de φ (abeliano) en las celdas a menos de `radius` de (x, y): el devanado
    /// alrededor de la plaqueta, y con él la posición del vórtice, queda fijo, pero |φ| y los
    /// campos gauge se relajan libremente (fijar el valor entero sesga la energía del núcleo).
    pub fn pin_higgs_phase(&mut self, x: f32, y: f32, radius: f32) {
        if self.higgs.mode != 1 || !(x.is_finite() && y.is_finite() && radius.is_finite()) || radius < 0.0 {
            return;
        }
        let dims = [self.w as f64, self.h as f64];
        let r2 = (radius as f64).powi(2);
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            if self.dim == 3 && pz != self.slice {
                continue;
            }
            let dx = min_image(px as f64 - x as f64, dims[0]);
            let dy = min_image(py as f64 - y as f64, dims[1]);
            if dx * dx + dy * dy <= r2 {
                let (re, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
                let a = re.hypot(im);
                if a <= 1e-12 || !a.is_finite() {
                    continue;
                }
                self.higgs.pinned[i] = 2;
                self.higgs.pin_val[2 * i] = re / a;
                self.higgs.pin_val[2 * i + 1] = im / a;
                self.higgs.has_pins = true;
            }
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Perfil radial de |φ| alrededor de (x, y) (2D, abeliano o cualquier modo): pares
    /// [r₀, |φ|₀, r₁, |φ|₁, …] en los radios discretos de las celdas, hasta rmax.
    pub fn higgs_radial_profile(&self, x: f32, y: f32, rmax: f32) -> Vec<f64> {
        if self.higgs.mode == 0 || !(x.is_finite() && y.is_finite() && rmax.is_finite()) || rmax < 0.0 {
            return Vec::new();
        }
        let (w, h) = (self.w as f64, self.h as f64);
        let z = if self.dim == 3 { self.slice } else { 0 };
        let mut pts: Vec<(f64, f64)> = Vec::new();
        for py in 0..self.h {
            for px in 0..self.w {
                let r = min_image(px as f64 - x as f64, w).hypot(min_image(py as f64 - y as f64, h));
                if r <= rmax as f64 {
                    if pts.len() == pts.capacity() && pts.try_reserve(pts.len().clamp(64, 4096)).is_err() {
                        return Vec::new();
                    }
                    pts.push((r, self.higgs_abs_at(px as i32, py as i32, z as i32)));
                }
            }
        }
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = Vec::new();
        let mut k = 0;
        while k < pts.len() {
            let r = pts[k].0;
            let (mut s, mut c) = (0.0, 0.0);
            while k < pts.len() && (pts[k].0 - r).abs() < 1e-9 {
                s += pts[k].1;
                c += 1.0;
                k += 1;
            }
            if out.try_reserve(2).is_err() {
                return Vec::new();
            }
            out.push(r);
            out.push(s / c);
        }
        out
    }

    /// Pone |φ| = a en una celda conservando su fase (abeliano).
    pub fn set_higgs_abs(&mut self, x: i32, y: i32, z: i32, a: f32) {
        if self.higgs.mode != 1 || !a.is_finite() {
            return;
        }
        let i = self.wrap_cell(x, y, z);
        let (re, im) = (self.higgs.phi[2 * i], self.higgs.phi[2 * i + 1]);
        let m = re.hypot(im);
        let (ur, ui) = if m > 1e-300 { (re / m, im / m) } else { (1.0, 0.0) };
        self.higgs.phi[2 * i] = a as f64 * ur;
        self.higgs.phi[2 * i + 1] = a as f64 * ui;
    }

    pub fn clear_higgs_pins(&mut self) {
        for v in self.higgs.pinned.iter_mut() {
            *v = 0;
        }
        self.higgs.has_pins = false;
    }

    /// §3.9: empujón covariante de lo que hay en el rectángulo [x0, x1) × [y0, y1) (2D, abeliano):
    /// π = −v·Dφ (diferencia centrada covariante), E = −v × B, y la ley de Gauss restaurada con una
    /// corrección longitudinal (FFT).
    pub fn boost_higgs_region(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, vx: f32, vy: f32) {
        if self.higgs.mode != 1 || self.dim != 2 || !(vx.is_finite() && vy.is_finite()) {
            return;
        }
        let n = self.n;
        let q = self.higgs_q();
        let (vx, vy) = (vx as f64, vy as f64);
        let inside = |x: usize, y: usize| -> bool {
            let (x, y) = (x as i32, y as i32);
            x >= x0 && x < x1 && y >= y0 && y < y1
        };
        let Some(mut src) = crate::util::try_alloc_vec(n, 0.0f64) else {
            return;
        };
        // Mover temporalmente `higgs.phi` (O(1) sin clonar 16·N bytes; solo se lee en el bucle).
        let phi = std::mem::take(&mut self.higgs.phi);
        let f = |k: usize| cx(phi[2 * k], phi[2 * k + 1]);
        for i in 0..n {
            let (x, y, _) = self.coords(i);
            if !inside(x, y) {
                continue;
            }
            // D_aφ centrada: [e^{−iqA_a(r)}φ(r+â) − e^{iqA_a(r−â)}φ(r−â)]/2
            let mut d = [cx(0.0, 0.0); 2];
            for (a, da) in d.iter_mut().enumerate() {
                let ip = self.nb(i, a, 1);
                let im = self.nb(i, a, -1);
                let fw = C::from_polar(1.0, -q * self.em.a[a * n + i]) * f(ip);
                let bw = C::from_polar(1.0, q * self.em.a[a * n + im]) * f(im);
                *da = (fw - bw) * 0.5;
            }
            let p = -(d[0] * vx + d[1] * vy);
            self.higgs.pi[2 * i] = p.re;
            self.higgs.pi[2 * i + 1] = p.im;
            // E = −v × B con B = B_xy envuelto módulo 2π/q en modo compacto (evita pico de costura de Landau)
            let wrapped_b = |cell: usize| -> f64 {
                let bb = self.plaquette_b(cell, 0, 1);
                if self.em.compact && q != 0.0 {
                    crate::util::wrap_angle(q * bb) / q
                } else {
                    bb
                }
            };
            let b_here = wrapped_b(i);
            let b_y = 0.5 * (b_here + wrapped_b(self.nb(i, 1, -1)));
            let b_x = 0.5 * (b_here + wrapped_b(self.nb(i, 0, -1)));
            self.em.e[i] = -vy * b_y;
            self.em.e[n + i] = vx * b_x;
        }
        self.higgs.phi = phi;
        // restaura G = G_ref con un campo longitudinal
        let mut tmp = [0.0f64; 8];
        for (i, s_i) in src.iter_mut().enumerate().take(n) {
            self.higgs_gauss_at(i, &mut tmp);
            *s_i = -(tmp[0] - self.higgs.g_ref[i]);
        }
        self.em_add_gradient_field(&src);
    }
}
