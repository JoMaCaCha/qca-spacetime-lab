//! Renderizadores de campos de malla: materia Grover, Dirac 2D, espinores 3D/Weyl,
//! Modelo Estándar, Higgs y overlays gauge U(1) / Yang–Mills SU(N).

use super::{apply_gamma, norm_brightness, normalize_volumetric_e_eff, safe_hue, safe_ratio01, safe_ym_rgb};
use crate::util::{e_eff_sat, hsv_to_rgb};
use crate::QuantumSpacetimeUniverse;

impl QuantumSpacetimeUniverse {
    /// Color de una celda del escenario materia (modos 0 y 1). Devuelve (r, g, b) en [0, 1].
    #[inline]
    fn matter_color(&self, i: usize) -> (f32, f32, f32) {
        let stride = self.stride();
        let b = i.saturating_mul(stride);
        if stride == 0 || b.saturating_add(stride) > self.buffer_read.len() {
            return (0.0, 0.0, 0.0);
        }
        let p = &self.buffer_read[b..b + stride];
        let mut e = 0.0f32;
        let (mut sr, mut si) = (0.0f32, 0.0f32);
        let nco = self.ncol;
        for k in 0..self.nc * nco {
            let (re, im) = (p[2 * k], p[2 * k + 1]);
            e += re * re + im * im;
            sr += re;
            si += im;
        }
        let v = if e > 0.0 {
            let eff = e_eff_sat(e, self.e_max);
            apply_gamma(eff / self.e_max, self.brightness_gamma)
        } else {
            0.0
        };
        match self.render_mode {
            2 if self.grav.mode != 0 || self.grav.has_ext => {
                // Φ normalizado: azul (bajo) → rojo (pozos), con curvas de nivel cada 10 % (visible incluso en vacío)
                let (lo, hi) = (self.grav.phi_min, self.grav.phi_max);
                let range = if hi > lo && hi.is_finite() && lo.is_finite() { hi - lo } else { 1.0 };
                let t = ((self.phi_total(i) - lo) / range).clamp(0.0, 1.0);
                let hue = (1.0 - t) * 4.2;
                let frac = (t * 10.0).fract();
                let vv = 0.3 + 0.7 * v;
                let vv = if frac < 0.06 { vv * 0.45 } else { vv };
                hsv_to_rgb(hue, 0.85, vv)
            }
            4 if nco > 1 && self.em.mode != 0 && i < self.ym.elec_density.len() && i < self.ym.mag_density.len() => {
                safe_ym_rgb(self.ym.elec_density[i], self.ym.mag_density[i], self.ym_dens_max, 0.25 * v)
            }
            _ if e <= 0.0 || e.is_nan() => (0.0, 0.0, 0.0),
            5 if nco > 1 => self.colour_charge_rgb(i, v),
            1 if self.nc >= 4 => {
                // J = (|ψ_E|² − |ψ_W|², |ψ_S|² − |ψ_N|²)
                let pw = |k: usize| {
                    let mut s = 0.0;
                    for a in 0..nco {
                        let o = 2 * (k * nco + a);
                        s += p[o] * p[o] + p[o + 1] * p[o + 1];
                    }
                    s
                };
                let jx = pw(3) - pw(2);
                let jy = pw(1) - pw(0);
                if !(e.is_finite() && jx.is_finite() && jy.is_finite()) {
                    (v, v, v)
                } else {
                    let hue = safe_hue(jy, jx);
                    let sat = safe_ratio01((jx * jx + jy * jy).sqrt(), e);
                    hsv_to_rgb(hue, sat, v)
                }
            }
            _ => {
                if !(e.is_finite() && sr.is_finite() && si.is_finite()) {
                    (v, v, v)
                } else {
                    let hue = safe_hue(si, sr) + self.theta_ref as f32;
                    let coh = safe_ratio01(sr * sr + si * si, (self.nc * nco) as f32 * e);
                    hsv_to_rgb(hue, coh, v)
                }
            }
        }
    }

    /// Escenario Dirac 2D: brillo = |ψ↑|² + |ψ↓|² (normalizado al máximo del frame) y, en el modo 3,
    /// tono = atan2(⟨σ_x⟩, ⟨σ_z⟩) y saturación = |⟨σ⟩| proyectado. En los demás modos, la fase de ψ↑.
    pub(super) fn render_dirac2d(&mut self) {
        let n = self.w * self.h;
        let nco = self.ncol;
        let stride = self.stride();
        if self.nc != 2 || stride < 4 * nco || self.buffer_read.len() < n.saturating_mul(stride) {
            self.fill_black_rgba();
            return;
        }
        let want_gauge = self.render_mode == 4 && self.em.mode != 0 && nco == 1;
        let ym_gauge = self.render_mode == 4 && self.em.mode != 0 && nco > 1;
        if ym_gauge {
            self.refresh_ym_densities_cached();
        }
        let (gauge, bmax) = if want_gauge {
            match self.fill_gauge_b() {
                Some(b) => (true, b),
                None => (false, 0.0),
            }
        } else {
            (false, 0.0)
        };
        let has_pot = self.has_potential && self.potential.len() >= self.n;
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        let mut emax = 0.0f32;
        for i in 0..n {
            let e = self.density(i);
            if e.is_finite() {
                emax = emax.max(e);
            }
        }
        let need_spin = self.render_mode == 3;
        for i in 0..n {
            let b = i * stride;
            let (mut e, mut sx, mut sz, mut ur_sum, mut ui_sum) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
            if nco == 1 {
                let (ur, ui, dr, di) = (self.buffer_read[b], self.buffer_read[b + 1], self.buffer_read[b + 2], self.buffer_read[b + 3]);
                let nu = ur * ur + ui * ui;
                let nd = dr * dr + di * di;
                e = nu + nd;
                if need_spin {
                    sx = 2.0 * (ur * dr + ui * di);
                    sz = nu - nd;
                } else {
                    ur_sum = ur;
                    ui_sum = ui;
                }
            } else {
                // Con color (SU(N)), las amplitudes se almacenan como [↑_c0..↑_cN-1, ↓_c0..↓_cN-1]
                for a in 0..nco {
                    let ou = b + 2 * a;
                    let od = b + 2 * (nco + a);
                    let (ur, ui, dr, di) = (self.buffer_read[ou], self.buffer_read[ou + 1], self.buffer_read[od], self.buffer_read[od + 1]);
                    let nu = ur * ur + ui * ui;
                    let nd = dr * dr + di * di;
                    e += nu + nd;
                    if need_spin {
                        sx += 2.0 * (ur * dr + ui * di);
                        sz += nu - nd;
                    } else {
                        ur_sum += ur;
                        ui_sum += ui;
                    }
                }
            }
            let v = norm_brightness(e, emax, self.brightness_gamma);
            let rgb = if need_spin {
                if v <= 0.0 {
                    (0.0, 0.0, 0.0)
                } else if !(e.is_finite() && sx.is_finite() && sz.is_finite()) {
                    (v, v, v)
                } else {
                    let sat = safe_ratio01((sx * sx + sz * sz).sqrt(), e);
                    hsv_to_rgb(safe_hue(sx, sz), sat, v)
                }
            } else if ym_gauge && i < self.ym.elec_density.len() && i < self.ym.mag_density.len() {
                safe_ym_rgb(self.ym.elec_density[i], self.ym.mag_density[i], self.ym_dens_max, 0.25 * v)
            } else if self.render_mode == 5 && nco > 1 {
                self.colour_charge_rgb(i, v)
            } else if v <= 0.0 {
                (0.0, 0.0, 0.0)
            } else if !(ur_sum.is_finite() && ui_sum.is_finite()) {
                (v, v, v)
            } else {
                hsv_to_rgb(safe_hue(ui_sum, ur_sum), 0.8, v)
            };
            let rgb = if gauge { self.tint_gauge(rgb, self.render_scratch.gauge_b[i], bmax) } else { rgb };
            let rgb = if self.render_mode == 3 && self.dmass.active && self.dmass.m.len() == self.n {
                self.tint_dirac_mass(rgb, i)
            } else {
                rgb
            };
            let rgb = if has_pot || has_walls {
                let pv = if has_pot { self.potential[i] } else { 0.0 };
                self.blend_barrier(rgb, pv, has_walls && self.wall[i] != 0)
            } else {
                rgb
            };
            self.put_pixel(i, rgb);
        }
    }

    /// Solo densidad total `|ψ|²` de una celda del motor de espinores (evita calcular espín y fases en MIP).
    /// Cuando `sw.distinct` está activo, suma incoherentemente `sw.parts` en coherencia con `sw_density`.
    #[inline]
    fn spinor_density_only(&self, i: usize) -> f32 {
        let st = 2 * self.sw.ns * self.ncol;
        let off = i.saturating_mul(st);
        if st == 0 {
            return 0.0;
        }
        if self.sw.distinct && !self.sw.parts.is_empty() {
            let mut e = 0.0f64;
            for part in &self.sw.parts {
                if off.saturating_add(st) <= part.len() {
                    for &v in &part[off..off + st] {
                        e += v * v;
                    }
                }
            }
            return e as f32;
        }
        if off.saturating_add(st) > self.sw.psi.len() {
            return 0.0;
        }
        let mut e = 0.0f64;
        for &v in &self.sw.psi[off..off + st] {
            e += v * v;
        }
        e as f32
    }

    /// Densidad y espín (⟨Σ_x⟩, ⟨Σ_z⟩) de una celda del motor de espinores (Dirac 3D o Weyl).
    /// Con `sw.distinct` activo, suma incoherentemente densidad y espín sobre `sw.parts` y toma
    /// la fase de la parte dominante en la celda para evitar interferencia destructiva espuria.
    #[inline]
    fn spinor_cell(&self, i: usize) -> (f32, f32, f32, f32, f32) {
        let ns = self.sw.ns;
        let nco = self.ncol;
        let st = 2 * ns * nco;
        let off = i.saturating_mul(st);
        if st == 0 {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let eval_slice = |p: &[f64]| -> (f64, f64, f64, f64, f64) {
            let (mut e, mut sx, mut sz, mut re, mut im) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for blk in 0..ns / 2 {
                for a in 0..nco {
                    let u = (p[2 * ((2 * blk) * nco + a)], p[2 * ((2 * blk) * nco + a) + 1]);
                    let d = (p[2 * ((2 * blk + 1) * nco + a)], p[2 * ((2 * blk + 1) * nco + a) + 1]);
                    let (nu, nd) = (u.0 * u.0 + u.1 * u.1, d.0 * d.0 + d.1 * d.1);
                    e += nu + nd;
                    sx += 2.0 * (u.0 * d.0 + u.1 * d.1);
                    sz += nu - nd;
                    re += u.0 + d.0;
                    im += u.1 + d.1;
                }
            }
            (e, sx, sz, re, im)
        };
        if self.sw.distinct && !self.sw.parts.is_empty() {
            let (mut e_tot, mut sx_tot, mut sz_tot) = (0.0f64, 0.0f64, 0.0f64);
            let (mut best_e, mut best_re, mut best_im) = (-1.0f64, 0.0f64, 0.0f64);
            for part in &self.sw.parts {
                if off.saturating_add(st) <= part.len() {
                    let (ep, sxp, szp, rep, imp) = eval_slice(&part[off..off + st]);
                    e_tot += ep;
                    sx_tot += sxp;
                    sz_tot += szp;
                    if ep > best_e {
                        best_e = ep;
                        best_re = rep;
                        best_im = imp;
                    }
                }
            }
            return (e_tot as f32, sx_tot as f32, sz_tot as f32, best_re as f32, best_im as f32);
        }
        if off.saturating_add(st) > self.sw.psi.len() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let (e, sx, sz, re, im) = eval_slice(&self.sw.psi[off..off + st]);
        (e as f32, sx as f32, sz as f32, re as f32, im as f32)
    }

    /// Escenarios Dirac 3D y Weyl (§4.4): brillo = |ψ|² normalizado al máximo del frame; modo 3,
    /// tono = atan2(⟨Σ_x⟩, ⟨Σ_z⟩) y saturación = |⟨Σ⟩| proyectado; modo 4 (U(1)), B encima; modo 5
    /// (SU(N)), la carga de color; los demás, la fase de Σψ. En 3D, MIP o corte. Con la cuerda de
    /// Higgs (§2.18), los núcleos (donde la masa se anula) se tiñen de ámbar.
    pub(crate) fn render_spinor(&mut self) {
        let (w, h, d) = (self.w, self.h, self.d);
        let wh = w * h;
        let st = 2 * self.sw.ns * self.ncol;
        let need_len = self.n.saturating_mul(st);
        let has_distinct = self.sw.distinct && self.sw.parts.iter().any(|p| p.len() >= need_len);
        if st == 0 || (self.sw.psi.len() < need_len && !has_distinct) {
            if self.dim == 3 && self.view == 2 {
                if self.ensure_render_e_eff() {
                    self.e_eff[..self.n].fill(0.0);
                }
            } else {
                self.fill_black_rgba();
            }
            return;
        }
        if !(self.dim == 3 && self.view == 2) && self.image.len() < wh.saturating_mul(4) {
            return;
        }
        let use_mip = self.dim == 3 && self.view != 1;
        let mut emax = 0.0f32;
        if self.dim == 3 && self.view == 2 {
            if !self.ensure_render_e_eff() {
                return;
            }
            for i in 0..self.n {
                let e = self.spinor_density_only(i);
                self.e_eff[i] = e;
                if e.is_finite() {
                    emax = emax.max(e);
                }
            }
            normalize_volumetric_e_eff(&mut self.e_eff[..self.n], emax, self.e_max);
            return;
        }
        let ym_gauge = self.ncol > 1 && self.render_mode == 4 && self.em.mode != 0;
        if ym_gauge {
            self.refresh_ym_densities_cached();
        }
        let has_ym_e = ym_gauge && self.ym.energy_density.len() == self.n;
        if use_mip {
            if !self.render_scratch.ensure_mip_pair(wh) {
                self.set_message("Memoria insuficiente para el búfer de proyección MIP.");
                return;
            }
            self.render_scratch.best_e[..wh].fill(-1.0);
            self.render_scratch.best_cell[..wh].fill(usize::MAX);
            for z in 0..d {
                let plane = z * wh;
                for px in 0..wh {
                    let c = plane + px;
                    let e = self.spinor_density_only(c);
                    if e.is_finite() {
                        emax = emax.max(e);
                    }
                    let metric = if has_ym_e {
                        let yme = self.ym.energy_density[c];
                        if yme.is_finite() { e.max(yme) } else { e }
                    } else {
                        e
                    };
                    if metric > self.render_scratch.best_e[px] {
                        self.render_scratch.best_e[px] = metric;
                        self.render_scratch.best_cell[px] = c;
                    }
                }
            }
        } else {
            let z_fixed = if self.dim == 3 { self.slice.min(d - 1) } else { 0 };
            let plane = z_fixed * wh;
            for px in 0..wh {
                let e = self.spinor_density_only(plane + px);
                if e.is_finite() {
                    emax = emax.max(e);
                }
            }
        }
        let want_gauge = self.render_mode == 4 && self.em.mode != 0 && self.ncol == 1;
        let (gauge, bmax) = if want_gauge {
            match self.fill_gauge_b() {
                Some(b) => (true, b),
                None => (false, 0.0),
            }
        } else {
            (false, 0.0)
        };
        let has_pot = self.has_potential && self.potential.len() >= self.n;
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        let z_fixed = if self.dim == 3 { self.slice } else { 0 };
        for y in 0..h {
            for x in 0..w {
                let px = y * w + x;
                let cell = if use_mip {
                    self.render_scratch.best_cell[px]
                } else {
                    self.idx(x, y, z_fixed)
                };
                if cell == usize::MAX {
                    self.put_pixel(px, (0.0, 0.0, 0.0));
                    continue;
                }
                let (e, sx, sz, re, im) = self.spinor_cell(cell);
                let v = norm_brightness(e, emax, self.brightness_gamma);
                let mut rgb = match self.render_mode {
                    3 => {
                        if !(e.is_finite() && sx.is_finite() && sz.is_finite()) {
                            (v, v, v)
                        } else {
                            let sat = safe_ratio01((sx * sx + sz * sz).sqrt(), e);
                            hsv_to_rgb(safe_hue(sx, sz), sat, v)
                        }
                    }
                    5 if self.ncol > 1 => self.colour_charge_rgb(cell, v),
                    4 if self.ncol > 1 && self.em.mode != 0 && cell < self.ym.elec_density.len() && cell < self.ym.mag_density.len() => {
                        safe_ym_rgb(self.ym.elec_density[cell], self.ym.mag_density[cell], self.ym_dens_max, 0.4 * v)
                    }
                    _ => {
                        if !(re.is_finite() && im.is_finite()) {
                            (v, v, v)
                        } else {
                            hsv_to_rgb(safe_hue(im, re), 0.8, v)
                        }
                    }
                };
                if gauge {
                    rgb = self.tint_gauge(rgb, self.render_scratch.gauge_b[px], bmax);
                }
                if self.sw.mass_kind == 1 && !self.sw.mass_cell.is_empty() {
                    // 1 − sin μ/sin m₀ en ámbar: los núcleos de la cuerda
                    let c = self.idx(x, y, 0);
                    if 3 * c + 2 < self.sw.mass_cell.len() {
                        let smu = (self.sw.mass_cell[3 * c + 1].powi(2) + self.sw.mass_cell[3 * c + 2].powi(2)).sqrt() as f32;
                        if smu.is_finite() {
                            let core = (1.0 - smu / (self.sw.string_m0 as f32).sin().max(1e-6)).clamp(0.0, 1.0);
                            let a = 0.35 * core;
                            rgb = (rgb.0 * (1.0 - a) + a, rgb.1 * (1.0 - a) + 0.65 * a, rgb.2 * (1.0 - a) + 0.15 * a);
                        }
                    }
                }
                let rgb = if has_pot || has_walls {
                    let pv = if has_pot { self.potential[cell] } else { 0.0 };
                    self.blend_barrier(rgb, pv, has_walls && self.wall[cell] != 0)
                } else {
                    rgb
                };
                self.put_pixel(px, rgb);
            }
        }
    }

    /// Escenario 6 (§2.21): brillo = densidad total de los fermiones (MIP o corte); color = mezcla de
    /// los colores de las especies presentes (ν_L verde, e_L azul, e_R cian, u_L rojo, d_L naranja,
    /// u_R magenta, d_R amarillo). Con el modo 6, el fondo muestra |Φ|/v − 1 (ámbar si |Φ| > v,
    /// violeta si |Φ| < v).
    pub(super) fn render_sm(&mut self) {
        const COLS: [(f32, f32, f32); 7] = [(0.2, 0.9, 0.3), (0.25, 0.45, 1.0), (0.2, 0.9, 0.95), (1.0, 0.25, 0.2), (1.0, 0.6, 0.1), (0.95, 0.3, 0.9), (0.95, 0.9, 0.2)];
        let (w, h, d) = (self.w, self.h, self.d);
        let wh = w * h;
        let need_psi = self
            .n
            .checked_mul(2 * crate::sm::NGF)
            .and_then(|v| v.checked_mul(self.sm.ng));
        if self.sm.ng == 0 || need_psi.is_none_or(|len| self.sm.psi.len() < len) {
            if self.view == 2 {
                if self.ensure_render_e_eff() {
                    self.e_eff[..self.n].fill(0.0);
                }
            } else {
                self.fill_black_rgba();
            }
            return;
        }
        let mut emax = 0.0f32;
        if self.view == 2 {
            if !self.ensure_render_e_eff() {
                return;
            }
            for i in 0..self.n {
                let e: f64 = (0..5).map(|f| self.sm_field_density(i, f)).sum();
                let ef = e as f32;
                self.e_eff[i] = ef;
                if ef.is_finite() {
                    emax = emax.max(ef);
                }
            }
            normalize_volumetric_e_eff(&mut self.e_eff[..self.n], emax, self.e_max);
            return;
        }
        let higgs = self.render_mode == 6 && self.higgs.phi.len() == 4 * self.n;
        let use_mip = self.view != 1;
        let z_slice = self.slice.min(d - 1);
        if !self.render_scratch.ensure_mip_pair(wh) {
            self.set_message("Memoria insuficiente para el búfer de proyección del Modelo Estándar.");
            return;
        }
        if use_mip {
            self.render_scratch.best_e[..wh].fill(-1.0);
            self.render_scratch.best_cell[..wh].fill(usize::MAX);
            for z in 0..d {
                let plane = z * wh;
                for px in 0..wh {
                    let c = plane + px;
                    let e = (0..5).map(|f| self.sm_field_density(c, f)).sum::<f64>() as f32;
                    if e.is_finite() {
                        emax = emax.max(e);
                    }
                    if e > self.render_scratch.best_e[px] {
                        self.render_scratch.best_e[px] = e;
                        self.render_scratch.best_cell[px] = c;
                    }
                }
            }
        } else {
            let plane = z_slice * wh;
            for px in 0..wh {
                let c = plane + px;
                let e = (0..5).map(|f| self.sm_field_density(c, f)).sum::<f64>() as f32;
                self.render_scratch.best_e[px] = e;
                self.render_scratch.best_cell[px] = c;
                if e.is_finite() {
                    emax = emax.max(e);
                }
            }
        }
        for y in 0..h {
            for x in 0..w {
                let px = y * w + x;
                let cell = self.render_scratch.best_cell[px];
                if cell == usize::MAX {
                    self.put_pixel(px, (0.0, 0.0, 0.0));
                    continue;
                }
                let e = self.render_scratch.best_e[px];
                let v = norm_brightness(e, emax, self.brightness_gamma);
                let mut rgb = if e.is_infinite() && e > 0.0 {
                    (v, v, v)
                } else {
                    let (mut r, mut g, mut b) = (0.0f32, 0.0f32, 0.0f32);
                    if e > 0.0 {
                        for (s, c) in COLS.iter().enumerate() {
                            let f = safe_ratio01(self.sm_species_density(cell, s) as f32, e);
                            r += f * c.0;
                            g += f * c.1;
                            b += f * c.2;
                        }
                    }
                    (r * v, g * v, b * v)
                };
                if higgs {
                    let p = &self.higgs.phi[4 * cell..4 * cell + 4];
                    let a = ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3]).sqrt() / self.higgs.v.max(1e-12) - 1.0) as f32;
                    if a.is_finite() {
                        let t = (a.abs() * 3.0).min(1.0) * 0.6;
                        let tint = if a > 0.0 { (1.0, 0.7, 0.2) } else { (0.6, 0.3, 1.0) };
                        rgb = (rgb.0 + t * tint.0 * (1.0 - v), rgb.1 + t * tint.1 * (1.0 - v), rgb.2 + t * tint.2 * (1.0 - v));
                    }
                }
                self.put_pixel(px, rgb);
            }
        }
    }

    /// §4.4: con masa de Dirac por celda, tinte azul si m > 0 y ámbar si m < 0, y las paredes (los
    /// cambios de signo con la vecina de la derecha o de abajo) como líneas finas.
    fn tint_dirac_mass(&self, rgb: (f32, f32, f32), i: usize) -> (f32, f32, f32) {
        let m = self.dmass.m[i];
        if !m.is_finite() {
            return rgb;
        }
        let a = 0.22 * (m.abs() / 0.5).min(1.0);
        let (tr, tg, tb) = if m >= 0.0 { (0.25, 0.45, 1.0) } else { (1.0, 0.68, 0.18) };
        let mut c = (rgb.0 * (1.0 - a) + tr * a, rgb.1 * (1.0 - a) + tg * a, rgb.2 * (1.0 - a) + tb * a);
        let (x, y) = (i % self.w, i / self.w);
        let right = self.dmass.m[y * self.w + (x + 1) % self.w];
        let down = self.dmass.m[((y + 1) % self.h) * self.w + x];
        if m * right < 0.0 || m * down < 0.0 {
            c = (c.0 * 0.5 + 0.45, c.1 * 0.5 + 0.45, c.2 * 0.5 + 0.45);
        }
        c
    }

    /// |φ|² en una celda (cualquier modo del Higgs), sin `sqrt` para comparaciones MIP 3D.
    #[inline]
    fn higgs_norm2(&self, i: usize) -> f64 {
        let nf = self.higgs.nf;
        let off = i.saturating_mul(nf);
        if nf == 0 || off.saturating_add(nf) > self.higgs.phi.len() {
            return 0.0;
        }
        self.higgs.phi[off..off + nf].iter().map(|v| v * v).sum::<f64>()
    }

    /// |φ|/v en una celda (cualquier modo del Higgs).
    #[inline]
    fn higgs_rel_abs(&self, i: usize) -> f32 {
        (self.higgs_norm2(i).sqrt() / self.higgs.v.max(1e-9)) as f32
    }

    /// B de la plaqueta xy que se superpone en el modo 6: abeliano y doblete, q·B (U(1), módulo 2π
    /// con la energía compacta); adjunto, el ángulo de la proyección abeliana sobre φ̂.
    #[inline]
    fn higgs_b_display(&self, i: usize) -> f32 {
        let a = self.higgs_plaquette_angle_xy(i);
        a as f32
    }

    /// Modo 6 (§4.4): brillo 1 − |φ|/v (los núcleos de los vórtices y los tubos de flujo se ven
    /// brillantes) con B encima en rojo/azul. El color no usa la fase de φ, que depende del gauge.
    /// En 3D, la MIP toma el máximo de cada columna.
    pub(super) fn render_higgs(&mut self) {
        let (w, h, d) = (self.w, self.h, self.d);
        let need_phi = self.n.checked_mul(self.higgs.nf);
        if self.higgs.nf == 0 || need_phi.is_none_or(|len| self.higgs.phi.len() < len) {
            if self.dim == 3 && self.view == 2 {
                if self.ensure_render_e_eff() {
                    self.e_eff[..self.n].fill(0.0);
                }
            } else {
                self.fill_black_rgba();
            }
            return;
        }
        if self.dim == 3 && self.view == 2 {
            if !self.ensure_render_e_eff() {
                return;
            }
            let scale = self.e_max;
            for i in 0..self.n {
                self.e_eff[i] = crate::util::clamp_finite32(1.0 - self.higgs_rel_abs(i), 0.0, 1.0, 0.0) * scale;
            }
            return;
        }
        let wh = w * h;
        // Una única pasada sobre los vóxeles reutilizando `render_scratch` sin asignaciones por frame.
        if !self.render_scratch.ensure_higgs(wh) {
            self.set_message("Memoria insuficiente para renderizar el campo de Higgs.");
            return;
        }
        let mut bright_buf = std::mem::take(&mut self.render_scratch.bright);
        let mut b_buf = std::mem::take(&mut self.render_scratch.b);
        let mut bmax = 0.0f32;
        if self.dim == 2 || self.view == 1 {
            let z = if self.dim == 3 { self.slice } else { 0 };
            for y in 0..h {
                for x in 0..w {
                    let px = y * w + x;
                    let i = self.idx(x, y, z);
                    bright_buf[px] = (1.0 - self.higgs_rel_abs(i)).clamp(0.0, 1.0);
                    let b = self.higgs_b_display(i);
                    b_buf[px] = b;
                    if b.is_finite() {
                        bmax = bmax.max(b.abs());
                    }
                }
            }
        } else {
            // Maximizar `1 − |φ|/v` en z equivale a minimizar `r² = |φ|²/v² < 1`: evita `d` llamadas a `sqrt` por columna.
            let v_eff = self.higgs.v.max(1e-9);
            let inv_v2 = 1.0 / (v_eff * v_eff);
            bright_buf[..wh].fill(1.0);
            b_buf[..wh].fill(0.0);
            for z in 0..d {
                let plane = z * wh;
                for px in 0..wh {
                    let i = plane + px;
                    let r2 = self.higgs_norm2(i) * inv_v2;
                    if r2.is_finite() && r2 < bright_buf[px] as f64 {
                        bright_buf[px] = r2.max(0.0) as f32;
                    }
                    let v = self.higgs_b_display(i);
                    if v.is_finite() && v.abs() > b_buf[px].abs() {
                        b_buf[px] = v;
                        bmax = bmax.max(v.abs());
                    }
                }
            }
            for br in &mut bright_buf[..wh] {
                *br = (1.0 - br.sqrt()).clamp(0.0, 1.0);
            }
        }
        let gam = self.brightness_gamma.min(1.0);
        for px in 0..wh {
            let v = apply_gamma(bright_buf[px], gam);
            let base = (0.92 * v, 0.92 * v, 0.98 * v);
            let c = self.tint_gauge(base, b_buf[px], bmax);
            self.put_pixel(px, c);
        }
        self.render_scratch.bright = bright_buf;
        self.render_scratch.b = b_buf;
    }

    /// Calcula las plaquetas B en una sola pasada sobre `render_scratch.gauge_b` (recorrido z → y → x en MIP 3D)
    /// y devuelve el máximo `bmax` para normalizar el tinte del modo 4.
    fn fill_gauge_b(&mut self) -> Option<f32> {
        let (w, h, d) = (self.w, self.h, self.d);
        let wh = w * h;
        if !self.render_scratch.ensure_gauge_b(wh) {
            return None;
        }
        let mut gauge_b = std::mem::take(&mut self.render_scratch.gauge_b);
        let mut bmax = 0.0f32;
        if self.dim == 2 || self.view == 1 {
            let z = if self.dim == 3 { self.slice } else { 0 };
            for y in 0..h {
                for x in 0..w {
                    let px = y * w + x;
                    let b = self.plaquette_b(self.idx(x, y, z), 0, 1) as f32;
                    gauge_b[px] = b;
                    if b.is_finite() {
                        bmax = bmax.max(b.abs());
                    }
                }
            }
        } else {
            gauge_b[..wh].fill(0.0);
            for z in 0..d {
                let plane = z * wh;
                for (px, dst) in gauge_b[..wh].iter_mut().enumerate() {
                    let i = plane + px;
                    let b01 = self.plaquette_b(i, 0, 1);
                    let b12 = self.plaquette_b(i, 1, 2);
                    let b20 = self.plaquette_b(i, 2, 0);
                    let b2 = (b01 * b01 + b12 * b12 + b20 * b20) as f32;
                    if b2.is_finite() && b2 > *dst {
                        *dst = b2;
                    }
                }
            }
            for v in &mut gauge_b[..wh] {
                let b = v.sqrt();
                *v = b;
                if b.is_finite() {
                    bmax = bmax.max(b);
                }
            }
        }
        self.render_scratch.gauge_b = gauge_b;
        Some(bmax)
    }

    /// Modo 4: tiñe con B (rojo si B > 0, azul si B < 0), normalizado al máximo del frame.
    fn tint_gauge(&self, rgb: (f32, f32, f32), b: f32, bmax: f32) -> (f32, f32, f32) {
        if !b.is_finite() && !b.is_infinite() {
            return rgb;
        }
        let a = if b.is_infinite() {
            0.8
        } else if bmax > 0.0 && bmax.is_finite() {
            safe_ratio01(b.abs(), bmax).sqrt() * 0.8
        } else {
            return rgb;
        };
        let (tr, tg, tb) = if b > 0.0 { (1.0, 0.2, 0.15) } else { (0.2, 0.45, 1.0) };
        (rgb.0 * (1.0 - a) + tr * a, rgb.1 * (1.0 - a) + tg * a, rgb.2 * (1.0 - a) + tb * a)
    }

    /// Modo 5: color de la densidad de carga ρ^c (depende del gauge; |ρ| es invariante).
    fn colour_charge_rgb(&self, i: usize, v: f32) -> (f32, f32, f32) {
        if v <= 0.0 || v.is_nan() {
            return (0.0, 0.0, 0.0);
        }
        let e = if self.sw.active {
            self.sw_density(i)
        } else {
            self.density(i) as f64
        };
        if !e.is_finite() {
            return (v, v, v);
        }
        if e <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let mut rho = [0.0f64; 8];
        self.colour_density(i, &mut rho);
        if self.ncol == 3 {
            let s3 = 1.0 / 3f64.sqrt();
            let w = [(0.5, 0.5 * s3), (-0.5, 0.5 * s3), (0.0, -s3)];
            let mut c = [0.0f32; 3];
            for (ck, &(w0, w1)) in c.iter_mut().zip(&w) {
                let p = (rho[2] * w0 + rho[7] * w1) / e;
                *ck = (3.0 * p).clamp(0.0, 1.0) as f32;
            }
            (v * (0.25 + 0.75 * c[0]), v * (0.25 + 0.75 * c[1]), v * (0.25 + 0.75 * c[2]))
        } else {
            let r3 = (rho[2] / e) as f32;
            let tr = ((rho[0] * rho[0] + rho[1] * rho[1]).sqrt() / e) as f32;
            (v * (0.25 + 1.5 * r3.max(0.0)), v * (0.25 + 1.5 * tr), v * (0.25 + 1.5 * (-r3).max(0.0)))
        }
    }

    /// Recalcula `ym.energy_density` y `ym_dens_max` filtrando no finitos y cacheando por
    /// `(t, n, ncol, em.mode, ym.rev, em.kappa)` para evitar recomputar plaquetas 3×3 en pausa sin servir datos obsoletos.
    fn refresh_ym_densities_cached(&mut self) {
        let key = (self.t, self.n, self.ncol, self.em.mode, self.ym.rev, self.em.kappa.to_bits());
        if self.render_scratch.ym_dens_key == Some(key)
            && self.ym.energy_density.len() == self.n
        {
            return;
        }
        self.compute_colour_field_densities();
        self.ym_dens_max = self
            .ym
            .energy_density
            .iter()
            .fold(0.0f32, |m, &v| if v.is_finite() { m.max(v) } else { m });
        self.render_scratch.ym_dens_key = Some(key);
    }

    pub(super) fn render_matter(&mut self) {
        let (w, h, d) = (self.w, self.h, self.d);
        if self.ncol > 1 && self.render_mode == 4 && self.em.mode != 0 {
            self.refresh_ym_densities_cached();
        }
        let want_gauge = self.render_mode == 4 && self.em.mode != 0 && self.ncol == 1;
        let (gauge, bmax) = if want_gauge {
            match self.fill_gauge_b() {
                Some(b) => (true, b),
                None => (false, 0.0),
            }
        } else {
            (false, 0.0)
        };
        let has_pot = self.has_potential && self.potential.len() >= self.n;
        let has_walls = self.has_walls && self.wall.len() >= self.n;
        if self.dim == 2 {
            for i in 0..w * h {
                let c = self.matter_color(i);
                let c = if gauge { self.tint_gauge(c, self.render_scratch.gauge_b[i], bmax) } else { c };
                let c = if has_pot || has_walls {
                    let pv = if has_pot { self.potential[i] } else { 0.0 };
                    self.blend_barrier(c, pv, has_walls && self.wall[i] != 0)
                } else {
                    c
                };
                self.put_pixel(i, c);
            }
            return;
        }
        if self.view == 1 {
            for y in 0..h {
                for x in 0..w {
                    let px = y * w + x;
                    let cell = self.idx(x, y, self.slice);
                    let c = self.matter_color(cell);
                    let c = if gauge { self.tint_gauge(c, self.render_scratch.gauge_b[px], bmax) } else { c };
                    let c = if has_pot || has_walls {
                        let pv = if has_pot { self.potential[cell] } else { 0.0 };
                        self.blend_barrier(c, pv, has_walls && self.wall[cell] != 0)
                    } else {
                        c
                    };
                    self.put_pixel(px, c);
                }
            }
            return;
        }
        // MIP 3D con recorrido secuencial z -> y -> x (localidad de caché óptima) reutilizando `render_scratch`
        let wh = w * h;
        if !self.render_scratch.ensure_matter_mip(wh) {
            self.set_message("Memoria insuficiente para el búfer de proyección MIP 3D.");
            return;
        }
        let mut best_e = std::mem::take(&mut self.render_scratch.best_e);
        let mut best_cell = std::mem::take(&mut self.render_scratch.best_cell);
        let mut best_v = std::mem::take(&mut self.render_scratch.best_v);
        let mut any_wall = std::mem::take(&mut self.render_scratch.any_wall);
        best_e[..wh].fill(-1.0);
        best_cell[..wh].fill(usize::MAX);
        if has_pot {
            best_v[..wh].fill(0.0);
        }
        if has_walls {
            any_wall[..wh].fill(false);
        }
        let ym_mip = self.ncol > 1 && self.render_mode == 4 && self.em.mode != 0 && self.ym.energy_density.len() == self.n;
        let grav_mip = self.render_mode == 2 && (self.grav.mode != 0 || self.grav.has_ext);
        for z in 0..d {
            let plane = z * wh;
            for px in 0..wh {
                let c = plane + px;
                let e = if ym_mip {
                    self.density(c) + self.ym.energy_density[c]
                } else if grav_mip {
                    self.density(c) + 1e-3 * self.phi_total(c).abs()
                } else {
                    self.density(c)
                };
                if e > best_e[px] {
                    best_e[px] = e;
                    best_cell[px] = c;
                }
                if has_pot {
                    let v = self.potential[c];
                    if v.is_finite() && v.abs() > best_v[px].abs() {
                        best_v[px] = v;
                    }
                }
                if has_walls && self.wall[c] != 0 {
                    any_wall[px] = true;
                }
            }
        }
        for px in 0..wh {
            let cell = best_cell[px];
            let c = if cell == usize::MAX { (0.0, 0.0, 0.0) } else { self.matter_color(cell) };
            let c = if gauge { self.tint_gauge(c, self.render_scratch.gauge_b[px], bmax) } else { c };
            let c = if has_pot || has_walls {
                self.blend_barrier(c, if has_pot { best_v[px] } else { 0.0 }, has_walls && any_wall[px])
            } else {
                c
            };
            self.put_pixel(px, c);
        }
        self.render_scratch.best_e = best_e;
        self.render_scratch.best_cell = best_cell;
        self.render_scratch.best_v = best_v;
        self.render_scratch.any_wall = any_wall;
    }
}
