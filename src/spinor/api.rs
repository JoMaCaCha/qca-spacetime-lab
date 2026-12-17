//! Interfaz `#[wasm_bindgen]` y observables públicos del motor de espinores.

use super::SpinorPacketSpec;
use crate::sun::{basis_colour, C};
use crate::util::{cx, max_propagating_nan, min_image};
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.16 y §2.18: false = orden alternado (x, y, z en los pasos pares y z, y, x en los impares;
    /// por defecto), true = orden fijo x, y, z.
    pub fn set_dirac_order(&mut self, fixed: bool) {
        self.sw.fixed_order = fixed;
        self.sw.rebuild();
    }

    pub fn dirac_order_fixed(&self) -> bool {
        self.sw.fixed_order
    }

    /// §2.17: 0 = orden fijo T_z·T_y·T_x (defecto), 1 = orden alternado, 2 = bombeos selectivos de
    /// espín (Higashikawa et al.).
    pub fn set_weyl_variant(&mut self, variant: u32) {
        self.sw.variant = variant.min(2);
        self.sw.rebuild();
    }

    pub fn weyl_variant(&self) -> u32 {
        self.sw.variant
    }

    /// §2.17 (y el Dirac de 4 componentes en un corte 2D): k_z de los saltos en z, que pasan a ser
    /// las fases e^{∓ik_z}. Solo en 2D.
    pub fn set_weyl_kz(&mut self, kz: f32) {
        if kz.is_finite() {
            self.sw.kz = kz as f64;
        }
    }

    pub fn weyl_kz(&self) -> f64 {
        self.sw.kz
    }

    /// Dirección del espín de los paquetes que se inyecten después (por defecto +z).
    pub fn set_packet_spin(&mut self, sx: f32, sy: f32, sz: f32) {
        let v = [sx as f64, sy as f64, sz as f64];
        if v.iter().all(|c| c.is_finite()) && v.iter().map(|c| c * c).sum::<f64>() > 1e-12 {
            self.sw.spin_dir = v;
        }
    }

    /// Evolución por partes (§3.13): cada paquete inyectado se guarda también como parte propia,
    /// que se evoluciona con el mismo campo (las corrientes salen de la suma).
    pub fn set_packet_parts(&mut self, on: bool) {
        self.sw.parts_mode = on;
        if !on {
            self.sw.parts.clear();
            self.sw.part_centers.clear();
            self.sw.part_flux.clear();
        }
    }

    /// true (por defecto): el paquete lleva e^{iq·A(r₀)·(r − r₀)} y su momento cinético es k₀.
    /// false: el gaussiano tal cual en el gauge del campo (en el de Landau se mueve con −q·A(r₀)).
    pub fn set_packet_gauge_compensation(&mut self, on: bool) {
        self.sw.gauge_compensation = on;
    }

    /// Centroide lineal de la parte p (o de todo el estado si p ≥ número de partes) en el eje.
    pub fn part_centroid(&self, p: u32, axis: u32) -> f64 {
        if !self.sw.active {
            return f64::NAN;
        }
        let a = (axis as usize).min(2);
        let p = p as usize;
        if p < self.sw.parts.len() {
            self.sw_buffer_centroid(&self.sw.parts[p], self.sw.part_centers[p])[a]
        } else {
            self.sw_buffer_centroid(&self.sw.psi, self.sw.center)[a]
        }
    }
}

impl QuantumSpacetimeUniverse {
    /// Partes distinguibles (cada paquete, una partícula: el campo lo crean Σ_p ρ_p y Σ_p J_p,
    /// sin interferencia entre partes) o indistinguibles (una sola función de onda, por defecto).
    pub fn set_distinguishable_parts(&mut self, on: bool) {
        let was = self.sw.distinct;
        if was == on {
            return;
        }
        if self.sw.active && self.em.mode == 2 && self.ncol == 1 {
            let Some(mut old_rho) = crate::util::try_alloc_vec(self.n, 0.0f64) else {
                return;
            };
            for (i, slot) in old_rho.iter_mut().enumerate() {
                *slot = self.sw_density(i);
            }
            self.sw.distinct = on;
            let q = self.em.q;
            for (i, slot) in old_rho.iter_mut().enumerate() {
                *slot = q * (self.sw_density(i) - *slot);
            }
            self.em_add_gradient_field(&old_rho);
            self.em.invalidate_phases();
            return;
        }
        self.sw.distinct = on;
        if self.sw.active && self.ncol > 1 && self.ym.g_ref.len() == self.ym.ng * self.n {
            self.ym_store_gauss_ref();
        }
    }

    pub fn part_count(&self) -> u32 {
        self.sw.parts.len() as u32
    }

    pub fn part_norm(&self, p: u32) -> f64 {
        let p = p as usize;
        let b = if p < self.sw.parts.len() { &self.sw.parts[p] } else { &self.sw.psi };
        b.iter().map(|v| v * v).sum()
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// §2.16: paquete gaussiano proyectado sobre la banda ±1 (Dirac 3D o Weyl), con el color dado
    /// (SU(N)) y el espín de `set_packet_spin`. Inyecta antes de activar el campo: la proyección
    /// supone A = 0.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_dirac_packet_3d(&mut self, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, band: i32, colour: u32) {
        if !self.sw.active {
            self.set_message("inject_dirac_packet_3d necesita el escenario Dirac 3D o Weyl.");
            return;
        }
        if ![x, y, z, sigma, kx, ky, kz].iter().all(|v| v.is_finite()) || sigma <= 0.0 {
            return;
        }
        if self.em.mode != 0 && self.em.a.iter().any(|v| *v != 0.0) {
            self.set_message("Aviso: la proyección sobre la banda supone A = 0; con este campo es aproximada.");
        }
        let col = if self.ncol > 1 { basis_colour(self.ncol, colour as usize % self.ncol) } else { [cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)] };
        let c0 = [x as f64, y as f64, if self.dim == 3 { z as f64 } else { 0.0 }];
        let k0 = [kx as f64, ky as f64, if self.dim == 3 { kz as f64 } else { self.sw.kz }];
        let s = sigma as f64;
        let b = self.sw_build_packet(SpinorPacketSpec {
            c0,
            sigma: [s, s, s],
            k0,
            band: if band < 0 { -1 } else { 1 },
            colour: col,
            project: true,
            amount: self.packet_norm,
        });
        self.sw_add_buffer(b, c0);
    }

    /// El mismo paquete con el espinor de la banda en k₀ pero sin proyectar (para comparar).
    #[allow(clippy::too_many_arguments)]
    pub fn inject_dirac_packet_3d_unprojected(&mut self, x: f32, y: f32, z: f32, sigma: f32, kx: f32, ky: f32, kz: f32, band: i32, colour: u32) {
        if !self.sw.active {
            return;
        }
        if ![x, y, z, sigma, kx, ky, kz].iter().all(|v| v.is_finite()) || sigma <= 0.0 {
            return;
        }
        let col = if self.ncol > 1 { basis_colour(self.ncol, colour as usize % self.ncol) } else { [cx(1.0, 0.0), cx(0.0, 0.0), cx(0.0, 0.0)] };
        let c0 = [x as f64, y as f64, if self.dim == 3 { z as f64 } else { 0.0 }];
        let k0 = [kx as f64, ky as f64, if self.dim == 3 { kz as f64 } else { self.sw.kz }];
        let s = sigma as f64;
        let b = self.sw_build_packet(SpinorPacketSpec {
            c0,
            sigma: [s, s, s],
            k0,
            band: if band < 0 { -1 } else { 1 },
            colour: col,
            project: false,
            amount: self.packet_norm,
        });
        self.sw_add_buffer(b, c0);
    }

    /// Norma total del estado del motor de espinores (f64).
    pub fn spinor_norm(&self) -> f64 {
        if self.sw.distinct && !self.sw.parts.is_empty() {
            return self.sw.parts.iter().map(|p| p.iter().map(|v| v * v).sum::<f64>()).sum();
        }
        self.sw.psi.iter().map(|v| v * v).sum()
    }

    /// ⟨Σ_a⟩/norma (a = 0, 1, 2) del estado (Dirac: Σ = 1⊗σ; Weyl: σ).
    pub fn spinor_spin(&self, axis: u32) -> f64 {
        if !self.sw.active {
            return 0.0;
        }
        let s = if self.sw.distinct && !self.sw.parts.is_empty() {
            let mut tot = [0.0f64; 4];
            for p in &self.sw.parts {
                let sp = self.sw_buffer_spin(p);
                for (t, &v) in tot.iter_mut().zip(&sp) {
                    *t += v;
                }
            }
            tot
        } else {
            self.sw_buffer_spin(&self.sw.psi)
        };
        if s[3] > 0.0 {
            s[(axis as usize).min(2)] / s[3]
        } else {
            0.0
        }
    }

    /// Fracción de la norma en la banda +1 (Dirac 3D y Weyl; proyector de la FFT con A = 0).
    pub fn spinor_band_population(&mut self) -> f64 {
        if !self.sw.active {
            return -1.0;
        }
        let est_bytes = self
            .sw
            .ns
            .checked_mul(self.ncol.max(1))
            .and_then(|v| v.checked_mul(self.n))
            .and_then(|v| v.checked_mul(std::mem::size_of::<C>()));
        if !self.check_mode_budget(est_bytes, "la proyección de banda espinorial") {
            return f64::NAN;
        }
        let Some(mut fft) = self.take_fft() else {
            return f64::NAN;
        };
        let r = self.sw_band_fraction(&self.sw.psi, &mut fft);
        self.fft = Some(fft);
        r
    }

    /// Cuasi-energías por paso de la banda +1 en k (Dirac 3D: con el orden fijo, los dos niveles de
    /// espín se separan; con el alternado son iguales).
    pub fn spinor_band_levels(&self, kx: f32, ky: f32, kz: f32) -> Vec<f64> {
        if !self.sw.active || !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return Vec::new();
        }
        self.sw_band_levels([kx as f64, ky as f64, kz as f64])
    }

    /// Cuasi-energía por paso de la banda +1 en k (Dirac 3D o Weyl, con la masa y el orden actuales).
    pub fn spinor_dispersion(&self, kx: f32, ky: f32, kz: f32) -> f64 {
        if !self.sw.active || !(kx.is_finite() && ky.is_finite() && kz.is_finite()) {
            return f64::NAN;
        }
        self.sw_omega([kx as f64, ky as f64, kz as f64])
    }

    /// ⟨∂²ω/∂k_a²⟩ del estado actual (la inercia del paquete).
    pub fn spinor_mean_curvature(&mut self, axis: u32) -> f64 {
        if !self.sw.active {
            return f64::NAN;
        }
        let Some(mut fft) = self.take_fft() else {
            return f64::NAN;
        };
        let r = self.sw_mean_curvature(&self.sw.psi, (axis as usize).min(2), &mut fft);
        self.fft = Some(fft);
        r
    }

    /// ⟨E_axis⟩ de una carga externa gaussiana (como `add_static_charge`: total `charge`, σ =
    /// `sigma`) resuelta con Poisson en el toro, promediado sobre la densidad actual del estado.
    pub fn static_charge_field_mean(&mut self, x: f32, y: f32, z: f32, charge: f32, sigma: f32, axis: u32) -> f64 {
        if !self.sw.active || ![x, y, z, charge, sigma].iter().all(|v| v.is_finite()) {
            return f64::NAN;
        }
        let n = self.n;
        let c = self.wrap_cell(x.round() as i32, y.round() as i32, z.round() as i32);
        let (cxp, cyp, czp) = self.coords(c);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let s = (sigma as f64).max(0.3);
        let Some(mut src) = crate::util::try_alloc_vec(n, 0.0f64) else {
            return f64::NAN;
        };
        let mut tot = 0.0;
        for (i, dst) in src.iter_mut().enumerate() {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - cxp as f64, dims[0]);
            let dy = min_image(py as f64 - cyp as f64, dims[1]);
            let dz = if self.dim == 3 { min_image(pz as f64 - czp as f64, dims[2]) } else { 0.0 };
            let e = (-(dx * dx + dy * dy + dz * dz) / (2.0 * s * s)).exp();
            *dst = e;
            tot += e;
        }
        if tot <= 1e-300 {
            return 0.0;
        }
        for v in src.iter_mut() {
            *v *= charge as f64 / tot;
        }
        let Some(mut fft) = self.take_fft() else {
            return f64::NAN;
        };
        let phi = self.poisson_potential(&src, &mut fft);
        self.fft = Some(fft);
        if phi.len() < n {
            return f64::NAN;
        }
        let Some(mut rho) = crate::util::try_alloc_vec(n, 0.0f64) else {
            return f64::NAN;
        };
        for (i, slot) in rho.iter_mut().enumerate() {
            *slot = self.sw_density(i);
        }
        self.field_mean_over(&phi, &rho, (axis as usize).min(self.dim - 1))
    }

    /// ⟨E_axis⟩ sobre la parte `dst` del campo de una carga unidad con la forma de la parte `src`.
    pub fn part_field_mean(&mut self, src: u32, dst: u32, axis: u32) -> f64 {
        let (s, d) = (src as usize, dst as usize);
        if s >= self.sw.parts.len() || d >= self.sw.parts.len() {
            return f64::NAN;
        }
        let mut rs = self.buffer_density(&self.sw.parts[s]);
        if rs.len() < self.n {
            return f64::NAN;
        }
        let t: f64 = rs.iter().sum();
        for v in rs.iter_mut() {
            *v /= t.max(1e-300);
        }
        let Some(mut fft) = self.take_fft() else {
            return f64::NAN;
        };
        let phi = self.poisson_potential(&rs, &mut fft);
        self.fft = Some(fft);
        let rd = self.buffer_density(&self.sw.parts[d]);
        if phi.len() < self.n || rd.len() < self.n {
            return f64::NAN;
        }
        self.field_mean_over(&phi, &rd, (axis as usize).min(self.dim - 1))
    }

    /// ⟨∂²ω/∂k_a²⟩ de la parte p.
    pub fn part_mean_curvature(&mut self, p: u32, axis: u32) -> f64 {
        let p = p as usize;
        if p >= self.sw.parts.len() {
            return f64::NAN;
        }
        let Some(mut fft) = self.take_fft() else {
            return f64::NAN;
        };
        let r = self.sw_mean_curvature(&self.sw.parts[p], (axis as usize).min(2), &mut fft);
        self.fft = Some(fft);
        r
    }

    /// Energía de la materia: la cuasi-energía media −arg⟨ψ|F|ψ⟩·⟨ψ|ψ⟩, con F el paso siguiente
    /// con los enlaces congelados (§3.13). La referencia usa −Im⟨ψ|F|ψ⟩ = ⟨sin ε⟩, que la subestima
    /// con ε ≈ 0,5; con la fase, la suma con la energía del campo (en unidades de la materia:
    /// `em_energy`/q² con SU(N)) se conserva a menos del 1 %.
    pub fn spinor_matter_energy(&mut self) -> f64 {
        if !self.sw.active {
            return 0.0;
        }
        if self.em.mode != 0
            && self.ncol == 1
            && (!self.sw.ph_valid
                || self.sw.ph_gen != self.em.phase_gen
                || self.sw.ph.len() != 2 * self.dim * self.n)
            && !self.sw_refresh_phases()
        {
            return 0.0;
        }
        let len = self.sw.psi.len();
        let mut p = std::mem::take(&mut self.sw.energy_buf);
        if p.len() != len {
            if !crate::util::try_resize_vec(&mut p, len, 0.0) {
                self.sw.energy_buf = p;
                return 0.0;
            }
            p.truncate(len);
        }
        let mut tmp = std::mem::take(&mut self.sw.tmp);
        if tmp.len() != len {
            if !crate::util::try_resize_vec(&mut tmp, len, 0.0) {
                self.sw.energy_buf = p;
                self.sw.tmp = tmp;
                return 0.0;
            }
            tmp.truncate(len);
        }
        let parity = if self.sw.alternating() { (self.t & 1) as usize } else { 0 };
        let energy = if self.sw.distinct && !self.sw.parts.is_empty() {
            let parts = std::mem::take(&mut self.sw.parts);
            let mut total = 0.0;
            for part in &parts {
                if part.len() != len {
                    continue;
                }
                p.copy_from_slice(part);
                self.sw_step_buffer(&mut p, &mut tmp, parity);
                let mut ov = cx(0.0, 0.0);
                let mut nn = 0.0;
                for k in 0..len / 2 {
                    let (a, b) = (cx(part[2 * k], part[2 * k + 1]), cx(p[2 * k], p[2 * k + 1]));
                    ov += a.conj() * b;
                    nn += a.norm_sqr();
                }
                total += -ov.arg() * nn;
            }
            self.sw.parts = parts;
            total
        } else {
            p.copy_from_slice(&self.sw.psi);
            self.sw_step_buffer(&mut p, &mut tmp, parity);
            let mut ov = cx(0.0, 0.0);
            let mut nn = 0.0;
            for k in 0..len / 2 {
                let (a, b) = (cx(self.sw.psi[2 * k], self.sw.psi[2 * k + 1]), cx(p[2 * k], p[2 * k + 1]));
                ov += a.conj() * b;
                nn += a.norm_sqr();
            }
            -ov.arg() * nn
        };
        self.sw.tmp = tmp;
        self.sw.energy_buf = p;
        energy
    }

    /// max |ρ_a − ρ_b| entre el estado de este universo y el de otro con la misma malla (copia con
    /// una transformación gauge: las densidades no deben cambiar).
    pub fn spinor_density_distance(&self, other: &QuantumSpacetimeUniverse) -> f64 {
        if other.n != self.n || !self.sw.active || !other.sw.active || other.sw.psi.len() != self.sw.psi.len() {
            return f64::NAN;
        }
        (0..self.n)
            .map(|i| (self.sw_density(i) - other.sw_density(i)).abs())
            .fold(0.0, max_propagating_nan)
    }

    /// Activa el registro del flujo exacto por eje (Σ|P₊ψ|² − |P₋ψ|² de los subpasos).
    pub fn set_flux_tracking(&mut self, on: bool) {
        self.sw.track_flux = on;
    }

    /// Flujo neto de norma en el eje durante el último paso: la velocidad media exacta (no depende
    /// de las vueltas al toro).
    pub fn spinor_axis_flux(&self, axis: u32) -> f64 {
        self.sw.flux[(axis as usize).min(2)]
    }

    /// Flujo de la parte p en el eje durante el último paso (su velocidad exacta por su norma).
    pub fn part_axis_flux(&self, p: u32, axis: u32) -> f64 {
        self.sw.part_flux.get(p as usize).map(|f| f[(axis as usize).min(2)]).unwrap_or(0.0)
    }

    /// Norma y centroide (media circular en el eje) de la parte del estado a menos de `radius` del
    /// eje (x₀, y₀) paralelo a z. Devuelve [norma, centroide].
    pub fn spinor_tube_stats(&self, x0: f32, y0: f32, radius: f32, axis: u32) -> Vec<f64> {
        if !self.sw.active || !(x0.is_finite() && y0.is_finite() && radius.is_finite()) || radius < 0.0 {
            return vec![0.0, f64::NAN];
        }
        let (w, h) = (self.w as f64, self.h as f64);
        let a = (axis as usize).min(2);
        let l_len = [self.w, self.h, self.d][a];
        let r2 = (radius as f64).powi(2);
        let mut marg = vec![0.0f64; l_len];
        let mut tot = 0.0;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let dx = min_image(x as f64 - x0 as f64, w);
            let dy = min_image(y as f64 - y0 as f64, h);
            if dx * dx + dy * dy > r2 {
                continue;
            }
            let e = self.sw_density(i);
            let idx_a = [x, y, z][a];
            marg[idx_a] += e;
            tot += e;
        }
        if !tot.is_finite() || tot <= 0.0 {
            return vec![if tot.is_finite() { tot } else { f64::NAN }, f64::NAN];
        }
        let c = crate::util::circular_mean_marginal(&marg);
        vec![tot, c]
    }
}
