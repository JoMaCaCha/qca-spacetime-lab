//! Condiciones iniciales y edición de la malla: sopa primordial, gotas de energía, paquetes
//! con momento, barreras de potencial, muros y trampa armónica (§2.4, §4.3).

use crate::rng::SplitMix64;
use crate::util::{min_image, wrap_i};
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

impl QuantumSpacetimeUniverse {
    /// Box-blur toroidal separable de radio `r` a lo largo de un eje, sobre un campo complejo
    /// guardado como pares (Re, Im) en `field` (2·N floats). `line` es un búfer auxiliar.
    pub(crate) fn box_blur_axis(&self, field: &mut [f32], line: &mut [f32], axis: usize, r: usize) {
        let (w, h, d) = (self.w, self.h, self.d);
        let (len, count_a, count_b) = match axis {
            0 => (w, h, d),
            1 => (h, w, d),
            _ => (d, w, h),
        };
        if len <= 1 {
            return;
        }
        let inv_win = 1.0 / (2 * r + 1) as f64;
        let out_start = (-(r as i64)).rem_euclid(len as i64) as usize;
        let in_start = (r as i64 + 1).rem_euclid(len as i64) as usize;
        for b in 0..count_b {
            for a in 0..count_a {
                let index = |s: usize| -> usize {
                    match axis {
                        0 => (b * h + a) * w + s,
                        1 => (b * h + s) * w + a,
                        _ => (s * h + b) * w + a,
                    }
                };
                for s in 0..len {
                    let i = index(s);
                    line[2 * s] = field[2 * i];
                    line[2 * s + 1] = field[2 * i + 1];
                }
                // Suma móvil de la ventana [s − r, s + r] con envoltura mediante índices deslizantes (sin rem_euclid)
                let (mut sr, mut si) = (0.0f64, 0.0f64);
                let mut idx = out_start;
                for _ in 0..(2 * r + 1) {
                    sr += line[2 * idx] as f64;
                    si += line[2 * idx + 1] as f64;
                    idx += 1;
                    if idx == len {
                        idx = 0;
                    }
                }
                let mut out_idx = out_start;
                let mut in_idx = in_start;
                for s in 0..len {
                    let i = index(s);
                    field[2 * i] = (sr * inv_win) as f32;
                    field[2 * i + 1] = (si * inv_win) as f32;
                    sr += line[2 * in_idx] as f64 - line[2 * out_idx] as f64;
                    si += line[2 * in_idx + 1] as f64 - line[2 * out_idx + 1] as f64;
                    out_idx += 1;
                    if out_idx == len {
                        out_idx = 0;
                    }
                    in_idx += 1;
                    if in_idx == len {
                        in_idx = 0;
                    }
                }
            }
        }
    }

    /// Envolvente gaussiana normalizada: devuelve la lista implícita de celdas a menos de 3σ
    /// y su peso, llamando a `f(celda, desplazamiento, envolvente)`.
    pub(crate) fn for_gaussian_cells<F: FnMut(usize, [f64; 3], f64)>(&self, cx: f64, cy: f64, cz: f64, sigma: f64, mut f: F) {
        if !(cx.is_finite() && cy.is_finite() && cz.is_finite() && sigma.is_finite()) || sigma <= 0.0 {
            return;
        }
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        let cx_w = cx.rem_euclid(w);
        let cy_w = cy.rem_euclid(h);
        let cz_w = if self.dim == 3 { cz.rem_euclid(d) } else { 0.0 };
        let rc = (3.0 * sigma).ceil().clamp(1.0, self.w.max(self.h).max(self.d) as f64) as i32;
        let x0 = cx_w.round() as i32;
        let y0 = cy_w.round() as i32;
        let z0 = if self.dim == 3 { cz_w.round() as i32 } else { 0 };
        let zr = if self.dim == 3 { rc } else { 0 };
        let rc2 = (3.0 * sigma) * (3.0 * sigma);
        // Si 2·rc + 1 cubre la dimensión completa, recorre 0..L directamente (sin omitir la columna
        // antípoda en mallas de lado par ni visitar dos veces la misma celda).
        let (x_lo, x_hi) = if 2 * rc + 1 >= self.w as i32 {
            (0, self.w as i32 - 1)
        } else {
            (x0 - rc, x0 + rc)
        };
        let (y_lo, y_hi) = if 2 * rc + 1 >= self.h as i32 {
            (0, self.h as i32 - 1)
        } else {
            (y0 - rc, y0 + rc)
        };
        let (z_lo, z_hi) = if self.dim != 3 {
            (0, 0)
        } else if 2 * zr + 1 >= self.d as i32 {
            (0, self.d as i32 - 1)
        } else {
            (z0 - zr, z0 + zr)
        };
        for zi in z_lo..=z_hi {
            for yi in y_lo..=y_hi {
                for xi in x_lo..=x_hi {
                    let ddx = min_image(xi as f64 - cx_w, w);
                    let ddy = min_image(yi as f64 - cy_w, h);
                    let ddz = if self.dim == 3 { min_image(zi as f64 - cz_w, d) } else { 0.0 };
                    let r2 = ddx * ddx + ddy * ddy + ddz * ddz;
                    if r2 > rc2 {
                        continue;
                    }
                    let cell = self.wrap_cell(xi, yi, zi);
                    if self.has_walls && cell < self.wall.len() && self.wall[cell] != 0 {
                        continue;
                    }
                    f(cell, [ddx, ddy, ddz], (-r2 / (2.0 * sigma * sigma)).exp());
                }
            }
        }
    }

    #[inline]
    pub(crate) fn is_matter_buffer_engine(&self) -> bool {
        matches!(self.engine, crate::ActiveEngine::Grover | crate::ActiveEngine::Dirac2d) && self.has_matter_read()
    }

    /// Suma un paquete φ(r) = A·env(r)·e^{iθ(r)} con el espinor simétrico (1, …, 1)/√n_c,
    /// normalizado para que la norma añadida sobre un campo vacío sea `amount`.
    pub(crate) fn add_symmetric_packet(&mut self, c0: [f64; 3], sigma: f64, amount: f64, k: [f64; 3], phase0: f64) {
        if !amount.is_finite() || amount <= 0.0 || !self.is_matter_buffer_engine() {
            return;
        }
        let [cx, cy, cz] = c0;
        let amount = amount.min(1e12);
        if self.ncol > 1 {
            // con SU(N), el color 0 de la base (§4.3) y la fase global como factor
            let mut col = crate::sun::basis_colour(self.ncol, 0);
            col[0] = rustfft::num_complex::Complex::from_polar(1.0, phase0);
            self.add_colour_packet(c0, sigma, amount, k, col);
            self.sol.reset();
            return;
        }
        let mut sum = 0.0f64;
        self.for_gaussian_cells(cx, cy, cz, sigma, |_, _, e| sum += e * e);
        if sum <= 0.0 {
            return;
        }
        let amp = (amount / sum).sqrt();
        let nc = self.nc;
        let stride = 2 * nc;
        let inv = 1.0 / (nc as f64).sqrt();
        // Con U(1), k es el momento cinético: se suma la fase gauge local q·A(r₀)·(r − r₀).
        let ga = self.matter_gauge_phase(cx, cy, cz);
        let k = [k[0] + ga[0], k[1] + ga[1], k[2] + ga[2]];
        // Sin asignaciones: se toma prestado el búfer mientras se recorre la envolvente.
        let mut buf = std::mem::take(&mut self.buffer_read);
        self.for_gaussian_cells(cx, cy, cz, sigma, |c, r, e| {
            let th = phase0 + k[0] * r[0] + k[1] * r[1] + k[2] * r[2];
            let a = amp * e * inv;
            let (re, im) = ((a * th.cos()) as f32, (a * th.sin()) as f32);
            let b = c * stride;
            for ch in 0..nc {
                buf[b + 2 * ch] += re;
                buf[b + 2 * ch + 1] += im;
            }
        });
        self.buffer_read = buf;
        self.sol.reset();
    }

    /// q·A(r₀) promediado en los enlaces de la celda (2D o 3D).
    pub(crate) fn matter_gauge_phase(&self, cx: f64, cy: f64, cz: f64) -> [f64; 3] {
        if self.em.mode == 0 || self.em.a.len() < self.dim * self.n {
            return [0.0; 3];
        }
        if !(cx.is_finite() && cy.is_finite() && cz.is_finite()) {
            return [0.0; 3];
        }
        let x = cx.rem_euclid(self.w as f64).round() as i32;
        let y = cy.rem_euclid(self.h as f64).round() as i32;
        let z = if self.dim == 3 { cz.rem_euclid(self.d as f64).round() as i32 } else { 0 };
        let c = self.wrap_cell(x, y, z);
        let n = self.n;
        let q = self.em.q;
        let mut out = [0.0; 3];
        for (a, slot) in out.iter_mut().enumerate().take(self.dim) {
            *slot = q * 0.5 * (self.em.a[a * n + c] + self.em.a[a * n + self.nb(c, a, -1)]);
        }
        out
    }

    pub(crate) fn sum_psi_at(&self, cell: usize) -> (f32, f32) {
        let stride = self.stride();
        let b = cell * stride;
        if b + stride > self.buffer_read.len() {
            return (0.0, 0.0);
        }
        let (mut sr, mut si) = (0.0, 0.0);
        for k in 0..self.nc * self.ncol {
            sr += self.buffer_read[b + 2 * k];
            si += self.buffer_read[b + 2 * k + 1];
        }
        (sr, si)
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Sopa primordial (§4.3): ruido blanco complejo, 3 pasadas de box-blur toroidal por eje
    /// (radio 6 en 2D y 4 en 3D), normalizado a ⟨|φ|²⟩ = energy_level y ψ_k = φ/√n_c en todos
    /// los canales. Reemplaza el campo y pone t = 0.
    pub fn seed_random_soup(&mut self, energy_level: f32, seed: u32) {
        if !self.is_matter_buffer_engine() {
            return;
        }
        let n = self.n;
        let level = crate::util::clamp_finite(energy_level as f64, 0.0, 1e12, 0.0);
        let mut rng = SplitMix64::new(seed as u64);
        let had_write = self.buffer_write.len() >= 2 * n;
        let mut field = if had_write {
            std::mem::take(&mut self.buffer_write)
        } else {
            let Some(v) = crate::util::try_alloc_vec(2 * n, 0.0f32) else {
                self.set_message("Memoria insuficiente para asignar los búferes de materia.");
                return;
            };
            v
        };
        for i in 0..n {
            field[2 * i] = rng.gauss() as f32;
            field[2 * i + 1] = rng.gauss() as f32;
        }
        let r = if self.dim == 3 { 4 } else { 6 };
        let mut line = vec![0.0f32; 2 * self.w.max(self.h).max(self.d)];
        for axis in 0..self.dim {
            for _ in 0..3 {
                self.box_blur_axis(&mut field, &mut line, axis, r);
            }
        }
        let has_walls = self.has_walls && self.wall.len() >= n;
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..n {
            if has_walls && self.wall[i] != 0 {
                continue;
            }
            s += (field[2 * i] as f64).powi(2) + (field[2 * i + 1] as f64).powi(2);
            cnt += 1;
        }
        let scale = if s > 0.0 { (level * cnt as f64 / s).sqrt() } else { 0.0 };
        let nc = self.nc;
        let nco = self.ncol;
        let stride = 2 * nc * nco;
        let inv = 1.0 / (nc as f64).sqrt();
        // Con color: φ·χ(r)/√n_c sin reservar 2·n·ncol floats extra (reutiliza `field[2n..4n]`
        // si `buffer_write` está disponible y almacena χ temporalmente en el canal k=0 de `buffer_read`).
        // Reservar `owned_tmp` ANTES de limpiar `buffer_read` para preservar el campo previo ante OOM.
        let can_reuse_tail = nco > 1 && had_write && field.len() >= 4 * n;
        let mut owned_tmp = if nco > 1 && !can_reuse_tail {
            let bytes = n.checked_mul(2).and_then(|v| v.checked_mul(std::mem::size_of::<f32>()));
            if !self.check_mode_budget(bytes, "sopa SU(N)") {
                if had_write {
                    self.buffer_write = field;
                }
                return;
            }
            let Some(v) = crate::util::try_alloc_vec(2 * n, 0.0f32) else {
                if had_write {
                    self.buffer_write = field;
                }
                self.set_message("Memoria insuficiente para asignar la sopa SU(N).");
                return;
            };
            v
        } else {
            Vec::new()
        };
        self.buffer_read.iter_mut().for_each(|v| *v = 0.0);
        if nco > 1 {
            for a in 0..nco {
                let tmp: &mut [f32] = if can_reuse_tail {
                    &mut field[2 * n..4 * n]
                } else {
                    &mut owned_tmp[..2 * n]
                };
                for v in tmp.iter_mut() {
                    *v = rng.gauss() as f32;
                }
                for axis in 0..self.dim {
                    for _ in 0..3 {
                        self.box_blur_axis(tmp, &mut line, axis, r);
                    }
                }
                for i in 0..n {
                    let b = i * stride;
                    self.buffer_read[b + 2 * a] = tmp[2 * i];
                    self.buffer_read[b + 2 * a + 1] = tmp[2 * i + 1];
                }
            }
        }
        for i in 0..n {
            if has_walls && self.wall[i] != 0 {
                let b = i * stride;
                self.buffer_read[b..b + stride].fill(0.0);
                continue;
            }
            let re = field[2 * i] as f64 * scale * inv;
            let im = field[2 * i + 1] as f64 * scale * inv;
            let b = i * stride;
            if nco == 1 {
                for k in 0..nc {
                    self.buffer_read[b + 2 * k] = re as f32;
                    self.buffer_read[b + 2 * k + 1] = im as f32;
                }
            } else {
                let mut raw = [(0.0f64, 0.0f64); 3];
                let mut cn = 0.0f64;
                for (a, slot) in raw.iter_mut().enumerate().take(nco) {
                    let cr = self.buffer_read[b + 2 * a] as f64;
                    let ci = self.buffer_read[b + 2 * a + 1] as f64;
                    *slot = (cr, ci);
                    cn += cr * cr + ci * ci;
                }
                let cn = cn.sqrt().max(1e-30);
                for (a, &(cr_raw, ci_raw)) in raw.iter().enumerate().take(nco) {
                    let (cr, ci) = (cr_raw / cn, ci_raw / cn);
                    let (vr, vi) = (re * cr - im * ci, re * ci + im * cr);
                    for k in 0..nc {
                        self.buffer_read[b + 2 * (k * nco + a)] = vr as f32;
                        self.buffer_read[b + 2 * (k * nco + a) + 1] = vi as f32;
                    }
                }
            }
        }
        if had_write {
            field.iter_mut().for_each(|v| *v = 0.0);
            self.buffer_write = field;
        }
        self.reset_after_field_replace();
    }

    /// Gota de energía: envolvente gaussiana (σ = radius/2, truncada a 3σ), espinor simétrico y
    /// la fase de la celda central (inyección constructiva). Añade exactamente `amount` de norma
    /// sobre un campo vacío.
    pub fn inject_energy_blob(&mut self, x: i32, y: i32, z: i32, radius: f32, amount: f32) {
        if !(radius.is_finite() && amount.is_finite()) || radius <= 0.0 || amount <= 0.0 {
            return;
        }
        let amount = (amount as f64).min(1e12);
        let c = self.wrap_cell(x, y, z);
        let (sr, si) = self.sum_psi_at(c);
        let ph = if sr * sr + si * si > 1e-24 { (si as f64).atan2(sr as f64) } else { 0.0 };
        let (cx, cy, cz) = self.coords(c);
        self.add_symmetric_packet([cx as f64, cy as f64, cz as f64], radius as f64 / 2.0, amount, [0.0; 3], ph);
    }

    /// Como `inject_energy_blob`, con el factor de fase e^{i(k·(r − r₀)) + i·phase}. Mantén |k| ≲ 0,6.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_wavepacket(&mut self, x: i32, y: i32, z: i32, radius: f32, amount: f32, kx: f32, ky: f32, kz: f32, phase: f32) {
        if !(radius.is_finite() && amount.is_finite() && kx.is_finite() && ky.is_finite() && kz.is_finite() && phase.is_finite())
            || radius <= 0.0
            || amount <= 0.0
        {
            return;
        }
        let amount = (amount as f64).min(1e12);
        let c = self.wrap_cell(x, y, z);
        let (cx, cy, cz) = self.coords(c);
        let kz = if self.dim == 3 { kz as f64 } else { 0.0 };
        self.add_symmetric_packet([cx as f64, cy as f64, cz as f64], radius as f64 / 2.0, amount, [kx as f64, ky as f64, kz], phase as f64);
    }
}

impl QuantumSpacetimeUniverse {
    /// Variante con centro real (para el laboratorio): igual que `inject_wavepacket`.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_wavepacket_at(&mut self, x: f32, y: f32, z: f32, sigma: f32, amount: f32, kx: f32, ky: f32, kz: f32, phase: f32) {
        if ![x, y, z, sigma, amount, kx, ky, kz, phase].iter().all(|v| v.is_finite()) || sigma <= 0.0 || amount <= 0.0 {
            return;
        }
        let amount = (amount as f64).min(1e12);
        let kz = if self.dim == 3 { kz as f64 } else { 0.0 };
        let cz = if self.dim == 3 { z as f64 } else { 0.0 };
        self.add_symmetric_packet([x as f64, y as f64, cz], sigma as f64, amount, [kx as f64, ky as f64, kz], phase as f64);
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Fija V = v (limitado a [−π, π]) en el rectángulo (prisma en 3D). No acumula (§2.4).
    #[allow(clippy::too_many_arguments)]
    pub fn add_barrier(&mut self, x: i32, y: i32, z: i32, w: u32, h: u32, d: u32, v: f32) {
        if !v.is_finite() || w == 0 || h == 0 || (self.dim == 3 && d == 0) || self.potential.len() < self.n {
            return;
        }
        let v = v.clamp(-std::f32::consts::PI, std::f32::consts::PI);
        if v == 0.0 && !self.has_potential {
            return;
        }
        let dd = if self.dim == 3 { d.clamp(1, self.d as u32) } else { 1 };
        let x0 = wrap_i(x, self.w) as i32;
        let y0 = wrap_i(y, self.h) as i32;
        let z0 = if self.dim == 3 { wrap_i(z, self.d) as i32 } else { 0 };
        for dz in 0..dd as i32 {
            for dy in 0..h.min(self.h as u32) as i32 {
                for dx in 0..w.min(self.w as u32) as i32 {
                    let c = self.wrap_cell(x0 + dx, y0 + dy, z0 + dz);
                    self.potential[c] = v;
                }
            }
        }
        if v != 0.0 {
            self.has_potential = true;
        } else {
            self.has_potential = self.potential.iter().any(|&val| val != 0.0);
        }
    }

    /// Muro duro: reflexión perfecta en esas celdas; pone a cero la amplitud que haya dentro.
    #[allow(clippy::too_many_arguments)]
    pub fn add_wall(&mut self, x: i32, y: i32, z: i32, w: u32, h: u32, d: u32) {
        if w == 0 || h == 0 || (self.dim == 3 && d == 0) || self.wall.len() < self.n {
            return;
        }
        let dd = if self.dim == 3 { d.clamp(1, self.d as u32) } else { 1 };
        let stride = self.stride();
        let has_read = self.has_matter_read();
        let sw_active = self.sw.active;
        let sw_st = if sw_active { 2 * self.sw_namp() } else { 0 };
        let fl_active = self.fl.active;
        let fl_st = if fl_active { 2 * self.fl.nf } else { 0 };
        let x0 = wrap_i(x, self.w) as i32;
        let y0 = wrap_i(y, self.h) as i32;
        let z0 = if self.dim == 3 { wrap_i(z, self.d) as i32 } else { 0 };
        for dz in 0..dd as i32 {
            for dy in 0..h.min(self.h as u32) as i32 {
                for dx in 0..w.min(self.w as u32) as i32 {
                    let c = self.wrap_cell(x0 + dx, y0 + dy, z0 + dz);
                    self.wall[c] = 1;
                    if has_read {
                        for k in 0..stride {
                            self.buffer_read[c * stride + k] = 0.0;
                        }
                    }
                    if sw_active {
                        if (c + 1) * sw_st <= self.sw.psi.len() {
                            for k in 0..sw_st {
                                self.sw.psi[c * sw_st + k] = 0.0;
                            }
                        }
                        for p in self.sw.parts.iter_mut() {
                            if (c + 1) * sw_st <= p.len() {
                                for k in 0..sw_st {
                                    p[c * sw_st + k] = 0.0;
                                }
                            }
                        }
                    }
                    if fl_active && fl_st > 0 && (c + 1) * fl_st <= self.fl.psi.len() {
                        self.fl.psi[c * fl_st..(c + 1) * fl_st].fill(crate::sun::C::new(0.0, 0.0));
                    }
                }
            }
        }
        if fl_active {
            self.flavour_mirror();
        }
        self.has_walls = self.wall.iter().any(|&v| v != 0);
    }

    /// Trampa armónica V = ½·κ·|r − r₀|² (distancia mínima en el toro), limitada a π.
    /// Suma un obstáculo gaussiano de potencial V·exp(−r²/2σ²) centrado en (x, y, z).
    pub fn add_gaussian_potential(&mut self, x: f32, y: f32, z: f32, sigma: f32, v: f32) {
        if !(x.is_finite() && y.is_finite() && z.is_finite() && sigma.is_finite() && v.is_finite())
            || sigma <= 0.0
            || v == 0.0
            || self.potential.len() < self.n
        {
            return;
        }
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        let s2 = 2.0 * (sigma as f64).powi(2);
        for i in 0..self.n {
            let (px, py, pz) = self.coords(i);
            let dx = min_image(px as f64 - x as f64, w);
            let dy = min_image(py as f64 - y as f64, h);
            let dz = if self.dim == 3 { min_image(pz as f64 - z as f64, d) } else { 0.0 };
            let add = v as f64 * (-(dx * dx + dy * dy + dz * dz) / s2).exp();
            self.potential[i] = (self.potential[i] as f64 + add).clamp(-std::f64::consts::PI, std::f64::consts::PI) as f32;
        }
        self.has_potential = true;
    }

    pub fn set_harmonic_potential(&mut self, kappa: f32, cx: f32, cy: f32, cz: f32) {
        if !(kappa.is_finite() && cx.is_finite() && cy.is_finite() && cz.is_finite()) || self.potential.len() < self.n {
            return;
        }
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        self.has_potential = kappa != 0.0;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let dx = min_image(x as f64 - cx as f64, w);
            let dy = min_image(y as f64 - cy as f64, h);
            let dz = if self.dim == 3 { min_image(z as f64 - cz as f64, d) } else { 0.0 };
            let v = 0.5 * kappa as f64 * (dx * dx + dy * dy + dz * dz);
            self.potential[i] = v.clamp(-std::f64::consts::PI, std::f64::consts::PI) as f32;
        }
    }

    /// Multiplica todo el campo por e^{i(k·r)} (empujón brusco a un estado ya relajado),
    /// usando tablas 1D de fases `O(W+H+D)` sin divisiones ni trigonométricas por celda.
    pub fn boost_field(&mut self, kx: f32, ky: f32, kz: f32) {
        if !(kx.is_finite() && ky.is_finite() && kz.is_finite()) || !self.is_matter_buffer_engine() {
            return;
        }
        let (w, h, d) = (self.w, self.h, if self.dim == 3 { self.d } else { 1 });
        let (kxf, kyf, kzf) = (kx as f64, ky as f64, kz as f64);
        let ex: Vec<(f64, f64)> = (0..w)
            .map(|x| {
                let (s, c) = (kxf * x as f64).sin_cos();
                (c, s)
            })
            .collect();
        let ey: Vec<(f64, f64)> = (0..h)
            .map(|y| {
                let (s, c) = (kyf * y as f64).sin_cos();
                (c, s)
            })
            .collect();
        let ez: Vec<(f64, f64)> = (0..d)
            .map(|z| {
                let (s, c) = (kzf * z as f64).sin_cos();
                (c, s)
            })
            .collect();
        let stride = self.stride();
        let namp = self.namp();
        let mut i = 0usize;
        for &(cz_v, sz_v) in &ez {
            for &(cy_v, sy_v) in &ey {
                let cyz = cz_v * cy_v - sz_v * sy_v;
                let syz = cz_v * sy_v + sz_v * cy_v;
                for &(cx_v, sx_v) in &ex {
                    let c = (cyz * cx_v - syz * sx_v) as f32;
                    let s = (cyz * sx_v + syz * cx_v) as f32;
                    let b = i * stride;
                    for k in 0..namp {
                        let re = self.buffer_read[b + 2 * k];
                        let im = self.buffer_read[b + 2 * k + 1];
                        self.buffer_read[b + 2 * k] = re * c - im * s;
                        self.buffer_read[b + 2 * k + 1] = re * s + im * c;
                    }
                    i += 1;
                }
            }
        }
        self.sol.reset();
    }
}

impl QuantumSpacetimeUniverse {
    /// Desplaza todo el campo (dx, dy, dz) celdas en el toro (equivale a mover el resto de la escena).
    pub fn translate_field(&mut self, dx: i32, dy: i32, dz: i32) {
        if !self.is_matter_buffer_engine() {
            return;
        }
        let stride = self.stride();
        let dx_w = wrap_i(dx, self.w) as i32;
        let dy_w = wrap_i(dy, self.h) as i32;
        let dz_w = if self.dim == 3 { wrap_i(dz, self.d) as i32 } else { 0 };
        let src = std::mem::take(&mut self.buffer_read);
        let had_write = self.buffer_write.len() == src.len();
        let mut dst = if had_write {
            std::mem::take(&mut self.buffer_write)
        } else {
            let Some(v) = crate::util::try_alloc_vec(src.len(), 0.0f32) else {
                self.buffer_read = src;
                self.set_message("Memoria insuficiente para desplazar el campo.");
                return;
            };
            v
        };
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let j = self.wrap_cell(x as i32 + dx_w, y as i32 + dy_w, z as i32 + dz_w);
            if has_walls && self.wall[j] != 0 {
                dst[j * stride..(j + 1) * stride].fill(0.0);
            } else {
                dst[j * stride..(j + 1) * stride].copy_from_slice(&src[i * stride..(i + 1) * stride]);
            }
        }
        self.buffer_read = dst;
        if had_write {
            self.buffer_write = src;
        }
        self.sol.reset();
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Pone a cero la amplitud fuera de |r − r₀| < radius (recorta un solitón relajado y deja
    /// fuera la radiación que emitió al formarse).
    pub fn mask_outside(&mut self, x: f32, y: f32, z: f32, radius: f32) {
        if !(x.is_finite() && y.is_finite() && z.is_finite() && radius.is_finite()) || !self.is_matter_buffer_engine() {
            return;
        }
        let r2 = if radius < 0.0 { -1.0 } else { (radius as f64) * (radius as f64) };
        let stride = self.stride();
        let (w, h, d) = (self.w as f64, self.h as f64, self.d as f64);
        for i in 0..self.n {
            let (cx, cy, cz) = self.coords(i);
            let dx = min_image(cx as f64 - x as f64, w);
            let dy = min_image(cy as f64 - y as f64, h);
            let dz = if self.dim == 3 { min_image(cz as f64 - z as f64, d) } else { 0.0 };
            if dx * dx + dy * dy + dz * dz > r2 {
                for k in 0..stride {
                    self.buffer_read[i * stride + k] = 0.0;
                }
            }
        }
        self.sol.reset();
    }

    /// Copia el campo de otro universo con la misma malla y los mismos canales.
    /// Enmascara los muros locales (`wall != 0`), invalida cachés/análisis derivados y resincroniza
    /// la ley de Gauss si el campo electromagnético o de Yang–Mills dinámico está activo.
    pub fn copy_field_from(&mut self, other: &QuantumSpacetimeUniverse) {
        if self.is_matter_buffer_engine()
            && other.is_matter_buffer_engine()
            && (other.w, other.h, other.d, other.nc, other.ncol) == (self.w, self.h, self.d, self.nc, self.ncol)
            && other.buffer_read.len() == self.buffer_read.len()
        {
            self.buffer_read.copy_from_slice(&other.buffer_read);
            if self.has_walls && self.wall.len() == self.n {
                let stride = self.stride();
                for i in 0..self.n {
                    if self.wall[i] != 0 {
                        self.buffer_read[i * stride..(i + 1) * stride].fill(0.0);
                    }
                }
            }
            self.t = other.t;
            self.theta_ref = other.theta_ref;
            self.render_scratch.ym_dens_key = None;
            self.ym.bump_rev();
            self.reset_derived_state_after_field_change();
        }
    }

    /// Suma el campo de otro universo con la misma malla (superposición de escenas preparadas).
    pub fn add_field_from(&mut self, other: &QuantumSpacetimeUniverse, dx: i32, dy: i32, dz: i32, phase: f32) {
        if !phase.is_finite()
            || !self.is_matter_buffer_engine()
            || !other.is_matter_buffer_engine()
            || (other.w, other.h, other.d, other.nc, other.ncol) != (self.w, self.h, self.d, self.nc, self.ncol)
            || other.buffer_read.len() != self.buffer_read.len()
        {
            return;
        }
        let stride = self.stride();
        let namp = self.namp();
        let dx_w = wrap_i(dx, self.w) as i32;
        let dy_w = wrap_i(dy, self.h) as i32;
        let dz_w = if self.dim == 3 { wrap_i(dz, self.d) as i32 } else { 0 };
        let (c, s) = (phase.cos(), phase.sin());
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        for i in 0..self.n {
            let (x, y, z) = self.coords(i);
            let j = self.wrap_cell(x as i32 + dx_w, y as i32 + dy_w, z as i32 + dz_w);
            if has_walls && self.wall[j] != 0 {
                continue;
            }
            for k in 0..namp {
                let re = other.buffer_read[i * stride + 2 * k];
                let im = other.buffer_read[i * stride + 2 * k + 1];
                self.buffer_read[j * stride + 2 * k] += re * c - im * s;
                self.buffer_read[j * stride + 2 * k + 1] += re * s + im * c;
            }
        }
        self.sol.reset();
    }

    /// Superposición segura del propio campo consigo mismo desplazado `(dx, dy, dz)` y rotado `phase`.
    /// Evita el auto-aliasing `&mut self` + `&Self` en `wasm-bindgen` (que bloquea `WasmRefCell` bajo `panic = "abort"`).
    pub fn add_self_shifted(&mut self, dx: i32, dy: i32, dz: i32, phase: f32) {
        if !phase.is_finite() || !self.is_matter_buffer_engine() {
            return;
        }
        let stride = self.stride();
        let expected = self.n.saturating_mul(stride);
        if self.buffer_read.len() < expected || expected == 0 {
            return;
        }
        let namp = self.namp();
        let dx_w = wrap_i(dx, self.w) as i32;
        let dy_w = wrap_i(dy, self.h) as i32;
        let dz_w = if self.dim == 3 { wrap_i(dz, self.d) as i32 } else { 0 };
        let (c, s) = (phase.cos(), phase.sin());
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        if self.buffer_write.len() == self.buffer_read.len() {
            self.buffer_write.copy_from_slice(&self.buffer_read);
            for i in 0..self.n {
                let (x, y, z) = self.coords(i);
                let j = self.wrap_cell(x as i32 + dx_w, y as i32 + dy_w, z as i32 + dz_w);
                if has_walls && self.wall[j] != 0 {
                    continue;
                }
                for k in 0..namp {
                    let re = self.buffer_read[i * stride + 2 * k];
                    let im = self.buffer_read[i * stride + 2 * k + 1];
                    self.buffer_write[j * stride + 2 * k] += re * c - im * s;
                    self.buffer_write[j * stride + 2 * k + 1] += re * s + im * c;
                }
            }
            std::mem::swap(&mut self.buffer_read, &mut self.buffer_write);
        } else {
            let Some(snap) = crate::util::try_clone_slice(&self.buffer_read) else {
                self.set_message("Memoria insuficiente para superponer el campo sobre sí mismo.");
                return;
            };
            for i in 0..self.n {
                let (x, y, z) = self.coords(i);
                let j = self.wrap_cell(x as i32 + dx_w, y as i32 + dy_w, z as i32 + dz_w);
                if has_walls && self.wall[j] != 0 {
                    continue;
                }
                for k in 0..namp {
                    let re = snap[i * stride + 2 * k];
                    let im = snap[i * stride + 2 * k + 1];
                    self.buffer_read[j * stride + 2 * k] += re * c - im * s;
                    self.buffer_read[j * stride + 2 * k + 1] += re * s + im * c;
                }
            }
        }
        self.sol.reset();
    }
    /// Limpia diagnósticos derivados, vórtices, potencial gravitacional dinámico y registros
    /// de condensado/autocorrelación tras reemplazar o copiar el campo de materia, resincronizando Gauss.
    pub(crate) fn reset_derived_state_after_field_change(&mut self) {
        self.sol.reset();
        self.vort.count = 0;
        self.vort.charge = 0;
        self.vort.imprinted = 0;
        self.autocorr.active = false;
        self.autocorr.count = 0;
        self.autocorr.spec_count = 0;
        self.autocorr.bins = 0;
        self.autocorr.psi0.clear();
        self.modes.frames.clear();
        self.bos.rec_chalf.clear();
        self.bos.rec_phi.clear();
        self.bos.rec_amp.clear();
        if self.grav.mode != 0 {
            self.grav.phi.fill(0.0);
            self.grav.phi_prev.fill(0.0);
            self.update_phi_minmax();
        }
        if self.em.mode == 2 {
            if self.ncol > 1 {
                if self.ym.e.len() >= self.dim * self.n * self.ym.ng {
                    self.ym_init_gauss();
                }
            } else if self.em.e.len() >= self.dim * self.n {
                self.em_init_gauss();
            }
        }
    }

    /// Reinicia contadores temporales, registros de autocorrelación/modos y resincroniza Gauss
    /// cuando un sembrador reemplaza el campo de materia completo (`seed_random_soup`,
    /// `seed_gaussian_gas`, `seed_density_mode`).
    pub(crate) fn reset_after_field_replace(&mut self) {
        self.t = 0;
        self.theta_ref = 0.0;
        self.grav.exp_tau = 0.0;
        self.grav.exp_a = 1.0;
        self.grav.exp_stopped = false;
        self.reset_capacity_stats();
        self.reset_derived_state_after_field_change();
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Gas con velocidades gaussianas (Levkov, Panin y Tkachev, 2018): |ψ̂(k)|² ∝ exp(−k²/k₀²)
    /// con fases aleatorias, en el espinor simétrico y normalizado a ⟨E⟩ = `mean_density`.
    /// Con k₀ = m\*·v es la distribución de velocidades de §3.4. Reemplaza el campo y pone t = 0.
    pub fn seed_gaussian_gas(&mut self, k0: f32, mean_density: f32, seed: u32) {
        if !(k0.is_finite() && mean_density.is_finite()) || !self.is_matter_buffer_engine() {
            return;
        }
        let mean_density = (mean_density as f64).clamp(0.0, 1e12);
        let n = self.n;
        let mut rng = SplitMix64::new(seed as u64 ^ 0xB05E_57A2);
        let k0 = (k0 as f64).max(1e-6);
        if !self.ensure_fft() {
            return;
        }
        if self.cbuf.len() < n && !crate::util::try_resize_vec(&mut self.cbuf, n, rustfft::num_complex::Complex::new(0.0, 0.0)) {
            self.set_message("Memoria insuficiente para sembrar el gas gaussiano.");
            return;
        }
        let mut buf = std::mem::take(&mut self.cbuf);
        for (i, v) in buf.iter_mut().enumerate().take(n) {
            let (x, y, z) = self.coords(i);
            let kx = crate::fftn::wavenumber(x, self.w);
            let ky = crate::fftn::wavenumber(y, self.h);
            let kz = if self.dim == 3 { crate::fftn::wavenumber(z, self.d) } else { 0.0 };
            let amp = (-(kx * kx + ky * ky + kz * kz) / (2.0 * k0 * k0)).exp();
            let th = 2.0 * std::f64::consts::PI * rng.next_f64();
            *v = rustfft::num_complex::Complex::new(amp * th.cos(), amp * th.sin());
        }
        if let Some(fft) = self.fft.as_mut() {
            fft.inverse(&mut buf);
        }
        let has_walls = self.has_walls && self.wall.len() >= n;
        let mut s = 0.0f64;
        let mut cnt = 0usize;
        for (i, c) in buf.iter().enumerate().take(n) {
            if has_walls && self.wall[i] != 0 {
                continue;
            }
            s += c.norm_sqr();
            cnt += 1;
        }
        let scale = if s > 0.0 { ((mean_density * cnt as f64) / s).sqrt() } else { 0.0 };
        let namp = self.namp();
        let stride = self.stride();
        let inv = 1.0 / (namp.max(1) as f64).sqrt();
        for (i, c) in buf.iter().enumerate().take(n) {
            let b = i * stride;
            if has_walls && self.wall[i] != 0 {
                self.buffer_read[b..b + stride].fill(0.0);
                continue;
            }
            let re = (c.re * scale * inv) as f32;
            let im = (c.im * scale * inv) as f32;
            for k in 0..namp {
                self.buffer_read[b + 2 * k] = re;
                self.buffer_read[b + 2 * k + 1] = im;
            }
        }
        self.cbuf = buf;
        self.reset_after_field_replace();
    }

    /// Fondo uniforme modulado: ρ(x) = ρ̄(1 + δ₀·cos(kx)) con k = 2π·mode/W y fase
    /// S(x) = s_phase·δ₀·cos(kx) en el espinor simétrico (modo de densidad con la velocidad
    /// del modo creciente: s_phase = (m\* / k²)·(d ln δ/dt), §3.4).
    pub fn seed_density_mode(&mut self, rho: f32, delta0: f32, mode: u32, s_phase: f32) {
        if !(rho.is_finite() && delta0.is_finite() && s_phase.is_finite()) || !self.is_matter_buffer_engine() {
            return;
        }
        let rho = (rho as f64).clamp(0.0, 1e12);
        let delta0 = delta0 as f64;
        let s_phase = s_phase as f64;
        let namp = self.namp();
        let stride = self.stride();
        let inv = 1.0 / (namp.max(1) as f64).sqrt();
        let w = self.w;
        let k = 2.0 * std::f64::consts::PI * mode as f64 / w as f64;
        let cols: Vec<(f32, f32)> = (0..w)
            .map(|x| {
                let c = (k * x as f64).cos();
                let r = (rho * (1.0 + delta0 * c)).clamp(0.0, 1e12);
                let s = s_phase * delta0 * c;
                let a = r.sqrt() * inv;
                let (sn, cs) = s.sin_cos();
                ((a * cs) as f32, (a * sn) as f32)
            })
            .collect();
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        let rows = self.h * self.d;
        for row in 0..rows {
            let base_i = row * w;
            for (x, &(re, im)) in cols.iter().enumerate() {
                let i = base_i + x;
                let b = i * stride;
                if has_walls && self.wall[i] != 0 {
                    self.buffer_read[b..b + stride].fill(0.0);
                    continue;
                }
                for ch in 0..namp {
                    self.buffer_read[b + 2 * ch] = re;
                    self.buffer_read[b + 2 * ch + 1] = im;
                }
            }
        }
        self.reset_after_field_replace();
    }

    /// Componente coseno (con signo) del modo de densidad: 2·Σ E·cos(kx)/(N·⟨E⟩), k = 2π·mode/W.
    /// Una onda estacionaria oscila con su frecuencia (el módulo de `density_mode_amplitude` la duplica).
    pub fn density_mode_cos(&self, mode: u32) -> f64 {
        let w = self.w;
        if w == 0 {
            return 0.0;
        }
        let k = 2.0 * std::f64::consts::PI * mode as f64 / w as f64;
        let (mut c, mut tot) = (0.0f64, 0.0f64);
        let rows = self.h * self.d;
        // Búfer de pila por bloques de 512 para evitar asignaciones de heap por llamada (P2-10).
        const CHUNK: usize = 512;
        let mut cos_tab = [0.0f64; CHUNK];
        let mut x0 = 0usize;
        while x0 < w {
            let len = (w - x0).min(CHUNK);
            for (dx, slot) in cos_tab[..len].iter_mut().enumerate() {
                *slot = (k * (x0 + dx) as f64).cos();
            }
            for row in 0..rows {
                let base = row * w + x0;
                for (dx, &cx) in cos_tab[..len].iter().enumerate() {
                    let e = self.density(base + dx) as f64;
                    c += e * cx;
                    tot += e;
                }
            }
            x0 += len;
        }
        if !(c.is_finite() && tot.is_finite()) {
            f64::NAN
        } else if tot > 0.0 {
            2.0 * c / tot
        } else {
            0.0
        }
    }

    /// Amplitud relativa del modo cos(2π·mode·x/W) de la densidad: 2|Σ E e^{−ikx}|/(N·⟨E⟩).
    pub fn density_mode_amplitude(&self, mode: u32) -> f64 {
        let w = self.w;
        if w == 0 {
            return 0.0;
        }
        let k = 2.0 * std::f64::consts::PI * mode as f64 / w as f64;
        let (mut c, mut s, mut tot) = (0.0f64, 0.0f64, 0.0f64);
        let rows = self.h * self.d;
        const CHUNK: usize = 512;
        let mut cs_tab = [(0.0f64, 0.0f64); CHUNK];
        let mut x0 = 0usize;
        while x0 < w {
            let len = (w - x0).min(CHUNK);
            for (dx, slot) in cs_tab[..len].iter_mut().enumerate() {
                let (sn, cs) = (k * (x0 + dx) as f64).sin_cos();
                *slot = (cs, sn);
            }
            for row in 0..rows {
                let base = row * w + x0;
                for (dx, &(cx, sx)) in cs_tab[..len].iter().enumerate() {
                    let e = self.density(base + dx) as f64;
                    c += e * cx;
                    s += e * sx;
                    tot += e;
                }
            }
            x0 += len;
        }
        if !(c.is_finite() && s.is_finite() && tot.is_finite()) {
            f64::NAN
        } else if tot > 0.0 {
            2.0 * c.hypot(s) / tot
        } else {
            0.0
        }
    }
}
