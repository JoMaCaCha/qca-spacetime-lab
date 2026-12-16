//! Visualización en el búfer RGBA preasignado (§4.4). Sin asignaciones por frame.
//! Brillo b = (E_eff/E_max)^0,5; modo 0 = fase (tono) y coherencia (saturación); modo 1 = flujo.
//! El potencial V y los muros se mezclan como tintes translúcidos.

use crate::util::{e_eff_sat, hsv_to_rgb};
use crate::QuantumSpacetimeUniverse;
use wasm_bindgen::prelude::*;

/// Búferes temporales reutilizados entre frames para eliminar asignaciones por frame en `render_rgba`.
pub struct RenderScratch {
    pub bright: Vec<f32>,
    pub b: Vec<f32>,
    pub best_e: Vec<f32>,
    pub best_cell: Vec<usize>,
    pub best_v: Vec<f32>,
    pub any_wall: Vec<bool>,
    pub gauge_b: Vec<f32>,
    pub kap_dens: Vec<f64>,
    pub kap_col: Vec<f32>,
    pub kap_h: Vec<usize>,
    pub kap_bg_rgba: Vec<[u8; 4]>,
    pub cell_rgba: Vec<[u8; 4]>,
    pub ym_dens_key: Option<(u32, usize, usize, u32, u64, u64)>,
}

impl RenderScratch {
    pub fn new() -> Self {
        RenderScratch {
            bright: Vec::new(),
            b: Vec::new(),
            best_e: Vec::new(),
            best_cell: Vec::new(),
            best_v: Vec::new(),
            any_wall: Vec::new(),
            gauge_b: Vec::new(),
            kap_dens: Vec::new(),
            kap_col: Vec::new(),
            kap_h: Vec::new(),
            kap_bg_rgba: Vec::new(),
            cell_rgba: Vec::new(),
            ym_dens_key: None,
        }
    }

    pub fn ensure_mip_pair(&mut self, wh: usize) {
        if self.best_e.len() < wh {
            self.best_e.resize(wh, -1.0);
        }
        if self.best_cell.len() < wh {
            self.best_cell.resize(wh, 0);
        }
    }

    pub fn ensure_matter_mip(&mut self, wh: usize) {
        self.ensure_mip_pair(wh);
        if self.best_v.len() < wh {
            self.best_v.resize(wh, 0.0);
        }
        if self.any_wall.len() < wh {
            self.any_wall.resize(wh, false);
        }
    }

    pub fn ensure_higgs(&mut self, wh: usize) {
        if self.bright.len() < wh {
            self.bright.resize(wh, 0.0);
        }
        if self.b.len() < wh {
            self.b.resize(wh, 0.0);
        }
    }

    pub fn ensure_gauge_b(&mut self, wh: usize) {
        if self.gauge_b.len() < wh {
            self.gauge_b.resize(wh, 0.0);
        }
    }

    /// Libera todos los búferes temporales de renderizado para devolver memoria al heap WASM.
    pub fn release(&mut self) {
        self.bright = Vec::new();
        self.b = Vec::new();
        self.best_e = Vec::new();
        self.best_cell = Vec::new();
        self.best_v = Vec::new();
        self.any_wall = Vec::new();
        self.gauge_b = Vec::new();
        self.kap_dens = Vec::new();
        self.kap_col = Vec::new();
        self.kap_h = Vec::new();
        self.kap_bg_rgba = Vec::new();
        self.cell_rgba = Vec::new();
        self.ym_dens_key = None;
    }
}

/// Curva de brillo `x^gamma` con atajos exactos sin `powf` para los casos predominantes
/// (`x <= 0`, `x >= 1`, `gamma = 0.5` vía `sqrt`, `gamma = 1.0`, `gamma = 2.0`).
#[inline(always)]
fn apply_gamma(x: f32, gamma: f32) -> f32 {
    if !x.is_finite() {
        return if x.is_infinite() && x > 0.0 { 1.0 } else { 0.0 };
    }
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if !gamma.is_finite() || gamma <= 0.0 {
        return x;
    }
    if (gamma - 0.5).abs() < 1e-6 {
        x.sqrt()
    } else if (gamma - 1.0).abs() < 1e-6 {
        x
    } else if (gamma - 2.0).abs() < 1e-6 {
        x * x
    } else {
        x.powf(gamma)
    }
}

/// Razón segura en `[0, 1]` que evita `Inf / Inf = NaN` (mapeando `num == +Inf` a `1.0` y `den == +Inf` con `num` finito a `0.0`).
#[inline(always)]
fn safe_ratio01(num: f32, den: f32) -> f32 {
    if num.is_finite() && den.is_finite() && den > 0.0 {
        ((num as f64) / (den as f64)).clamp(0.0, 1.0) as f32
    } else if num.is_infinite() && num > 0.0 {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
fn safe_hue(y: f32, x: f32) -> f32 {
    let h = y.atan2(x);
    if h.is_finite() { h } else { 0.0 }
}

/// Brillo normalizado en `f64` mediante división directa (`e / emax`), evitando `+Inf`/`NaN`
/// con `emax` subnormal o `e == +Inf`.
#[inline(always)]
fn norm_brightness(e: f32, emax: f32, gamma: f32) -> f32 {
    if e.is_infinite() && e > 0.0 {
        return 1.0;
    }
    if !e.is_finite() || e <= 0.0 || !emax.is_finite() || emax <= 0.0 {
        return 0.0;
    }
    let ratio = ((e as f64) / (emax as f64)).clamp(0.0, 1.0) as f32;
    apply_gamma(ratio, gamma)
}

/// Normaliza el búfer volumétrico 3D `e_eff` en `f64` con división directa acotada a `[0, 1]`
/// antes de multiplicar por `e_max`, evitando desbordamiento de `(1/emax)*e_max` en `f32` y `0*Inf = NaN`.
fn normalize_volumetric_e_eff(buf: &mut [f32], emax: f32, e_max: f32) {
    let emax_d = emax as f64;
    let scale_d = if e_max.is_finite() && e_max > 0.0 { e_max as f64 } else { 0.0 };
    for v in buf.iter_mut() {
        let vf = *v;
        if vf.is_infinite() && vf > 0.0 {
            *v = e_max;
        } else if vf.is_finite() && vf > 0.0 && emax_d > 0.0 && emax_d.is_finite() {
            let ratio = ((vf as f64) / emax_d).clamp(0.0, 1.0);
            *v = (ratio * scale_d) as f32;
        } else {
            *v = 0.0;
        }
    }
}

#[inline(always)]
fn safe_ym_rgb(el: f32, mg: f32, ym_max: f32, base: f32) -> (f32, f32, f32) {
    let el_inf = el.is_infinite() && el > 0.0;
    let mg_inf = mg.is_infinite() && mg > 0.0;
    if el_inf || mg_inf {
        return match (el_inf, mg_inf) {
            (true, true) => (base + 0.5, base + 0.5, base + 1.0),
            (true, false) => (base, base + 1.0, base + 1.0),
            (false, true) => (base + 1.0, base, base + 1.0),
            (false, false) => (base, base, base),
        };
    }
    let el_p = if el.is_finite() { el.max(0.0) } else { 0.0 };
    let mg_p = if mg.is_finite() { mg.max(0.0) } else { 0.0 };
    let tot = el_p + mg_p;
    if tot <= 0.0 || !tot.is_finite() {
        return (base, base, base);
    }
    let s = safe_ratio01(tot, ym_max.max(1e-30)).sqrt();
    (base + s * (mg_p / tot), base + s * (el_p / tot), base + s)
}

#[inline(always)]
fn rgb_to_rgba(rgb: (f32, f32, f32)) -> [u8; 4] {
    [
        (rgb.0.clamp(0.0, 1.0) * 255.0) as u8,
        (rgb.1.clamp(0.0, 1.0) * 255.0) as u8,
        (rgb.2.clamp(0.0, 1.0) * 255.0) as u8,
        255,
    ]
}

#[inline(always)]
fn put_pixel_in(img: &mut [u8], px: usize, rgb: (f32, f32, f32)) {
    let o = px * 4;
    let rgba = rgb_to_rgba(rgb);
    img[o..o + 4].copy_from_slice(&rgba);
}

impl Default for RenderScratch {
    fn default() -> Self {
        Self::new()
    }
}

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

    #[inline]
    fn blend_barrier(&self, rgb: (f32, f32, f32), v: f32, wall: bool) -> (f32, f32, f32) {
        let (mut r, mut g, mut b) = rgb;
        if v != 0.0 {
            let a = (v.abs() / std::f32::consts::PI).min(1.0) * 0.55;
            let (tr, tg, tb) = if v > 0.0 { (1.0, 0.15, 0.1) } else { (0.15, 0.35, 1.0) };
            r = r * (1.0 - a) + tr * a;
            g = g * (1.0 - a) + tg * a;
            b = b * (1.0 - a) + tb * a;
        }
        if wall {
            let a = 0.88;
            r = r * (1.0 - a) + 0.55 * a;
            g = g * (1.0 - a) + 0.55 * a;
            b = b * (1.0 - a) + 0.58 * a;
        }
        (r, g, b)
    }

    #[inline]
    fn put_pixel(&mut self, px: usize, rgb: (f32, f32, f32)) {
        let o = px * 4;
        self.image[o] = (rgb.0.clamp(0.0, 1.0) * 255.0) as u8;
        self.image[o + 1] = (rgb.1.clamp(0.0, 1.0) * 255.0) as u8;
        self.image[o + 2] = (rgb.2.clamp(0.0, 1.0) * 255.0) as u8;
        self.image[o + 3] = 255;
    }

    /// Escenario Dirac 2D: brillo = |ψ↑|² + |ψ↓|² (normalizado al máximo del frame) y, en el modo 3,
    /// tono = atan2(⟨σ_x⟩, ⟨σ_z⟩) y saturación = |⟨σ⟩| proyectado. En los demás modos, la fase de ψ↑.
    fn render_dirac2d(&mut self) {
        let n = self.w * self.h;
        let nco = self.ncol;
        let stride = self.stride();
        if stride < 4 * nco || self.buffer_read.len() < n.saturating_mul(stride) {
            return;
        }
        let gauge = self.render_mode == 4 && self.em.mode != 0 && nco == 1;
        let ym_gauge = self.render_mode == 4 && self.em.mode != 0 && nco > 1;
        if ym_gauge {
            self.refresh_ym_densities_cached();
        }
        let bmax = if gauge { self.fill_gauge_b() } else { 0.0 };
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
            let rgb = self.blend_barrier(rgb, self.potential[i], self.has_walls && self.wall[i] != 0);
            self.put_pixel(i, rgb);
        }
    }

    /// Solo densidad total `|ψ|²` de una celda del motor de espinores (evita calcular espín y fases en MIP).
    #[inline]
    fn spinor_density_only(&self, i: usize) -> f32 {
        let st = 2 * self.sw.ns * self.ncol;
        let off = i.saturating_mul(st);
        if st == 0 || off.saturating_add(st) > self.sw.psi.len() {
            return 0.0;
        }
        let mut e = 0.0f64;
        for &v in &self.sw.psi[off..off + st] {
            e += v * v;
        }
        e as f32
    }

    /// Densidad y espín (⟨Σ_x⟩, ⟨Σ_z⟩) de una celda del motor de espinores (Dirac 3D o Weyl).
    #[inline]
    fn spinor_cell(&self, i: usize) -> (f32, f32, f32, f32, f32) {
        let ns = self.sw.ns;
        let nco = self.ncol;
        let st = 2 * ns * nco;
        let off = i.saturating_mul(st);
        if st == 0 || off.saturating_add(st) > self.sw.psi.len() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let p = &self.sw.psi[off..off + st];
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
        if st == 0 || self.sw.psi.len() < self.n.saturating_mul(st) {
            return;
        }
        let use_mip = self.dim == 3 && self.view != 1;
        let mut emax = 0.0f32;
        if self.dim == 3 && self.view == 2 {
            if self.e_eff.len() != self.n {
                let Some(v) = crate::util::try_alloc_vec(self.n, 0.0f32) else {
                    self.set_message("Memoria insuficiente para el renderizado volumétrico 3D.");
                    return;
                };
                self.e_eff = v;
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
        if use_mip {
            self.render_scratch.ensure_mip_pair(wh);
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
                    if e > self.render_scratch.best_e[px] {
                        self.render_scratch.best_e[px] = e;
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
        if self.ncol > 1 && self.render_mode == 4 && self.em.mode != 0 {
            self.refresh_ym_densities_cached();
        }
        let gauge = self.render_mode == 4 && self.em.mode != 0 && self.ncol == 1;
        let bmax = if gauge { self.fill_gauge_b() } else { 0.0 };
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
                        let core = (1.0 - smu / (self.sw.string_m0 as f32).sin().max(1e-6)).clamp(0.0, 1.0);
                        let a = 0.35 * core;
                        rgb = (rgb.0 * (1.0 - a) + a, rgb.1 * (1.0 - a) + 0.65 * a, rgb.2 * (1.0 - a) + 0.15 * a);
                    }
                }
                let (pv, wall) = (self.potential[cell], self.has_walls && self.wall[cell] != 0);
                let rgb = self.blend_barrier(rgb, pv, wall);
                self.put_pixel(px, rgb);
            }
        }
    }

    /// Escenario 6 (§2.21): brillo = densidad total de los fermiones (MIP o corte); color = mezcla de
    /// los colores de las especies presentes (ν_L verde, e_L azul, e_R cian, u_L rojo, d_L naranja,
    /// u_R magenta, d_R amarillo). Con el modo 6, el fondo muestra |Φ|/v − 1 (ámbar si |Φ| > v,
    /// violeta si |Φ| < v).
    fn render_sm(&mut self) {
        const COLS: [(f32, f32, f32); 7] = [(0.2, 0.9, 0.3), (0.25, 0.45, 1.0), (0.2, 0.9, 0.95), (1.0, 0.25, 0.2), (1.0, 0.6, 0.1), (0.95, 0.3, 0.9), (0.95, 0.9, 0.2)];
        let (w, h, d) = (self.w, self.h, self.d);
        let wh = w * h;
        let mut emax = 0.0f32;
        if self.view == 2 {
            if self.e_eff.len() != self.n {
                let Some(v) = crate::util::try_alloc_vec(self.n, 0.0f32) else {
                    self.set_message("Memoria insuficiente para el renderizado volumétrico 3D.");
                    return;
                };
                self.e_eff = v;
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
        self.render_scratch.ensure_mip_pair(wh);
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
                    let t = (a.abs() * 3.0).min(1.0) * 0.6;
                    let tint = if a > 0.0 { (1.0, 0.7, 0.2) } else { (0.6, 0.3, 1.0) };
                    rgb = (rgb.0 + t * tint.0 * (1.0 - v), rgb.1 + t * tint.1 * (1.0 - v), rgb.2 + t * tint.2 * (1.0 - v));
                }
                self.put_pixel(px, rgb);
            }
        }
    }

    /// Escenario 7 (§2.25): brillo = |ψ|² (MIP o corte), tono = fase de Σψ; con el U(1) dinámico, la
    /// energía eléctrica de fondo en azul tenue.
    fn render_twd(&mut self) {
        let Some(twd) = self.scenario_state.twd() else {
            return;
        };
        let (w, h, d) = (self.w, self.h, self.d);
        let wh = w * h;
        let n = self.n;
        if twd.psi.len() < 4 * n {
            return;
        }
        let mut emax = 0.0f32;
        if self.view == 2 {
            if self.e_eff.len() != n {
                let Some(v) = crate::util::try_alloc_vec(n, 0.0f32) else {
                    self.set_message("Memoria insuficiente para el renderizado volumétrico 3D.");
                    return;
                };
                self.e_eff = v;
            }
            for i in 0..n {
                let e = (0..4).map(|a| twd.psi[4 * i + a].norm_sqr()).sum::<f64>() as f32;
                self.e_eff[i] = e;
                if e.is_finite() {
                    emax = emax.max(e);
                }
            }
            normalize_volumetric_e_eff(&mut self.e_eff[..n], emax, self.e_max);
            return;
        }
        let use_mip = self.view != 1;
        let z_slice = self.slice.min(d - 1);
        self.render_scratch.ensure_mip_pair(wh);
        if use_mip {
            self.render_scratch.best_e[..wh].fill(-1.0);
            self.render_scratch.best_cell[..wh].fill(usize::MAX);
            for z in 0..d {
                let plane = z * wh;
                for px in 0..wh {
                    let c = plane + px;
                    let e = (0..4).map(|a| twd.psi[4 * c + a].norm_sqr()).sum::<f64>() as f32;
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
                let e = (0..4).map(|a| twd.psi[4 * c + a].norm_sqr()).sum::<f64>() as f32;
                self.render_scratch.best_e[px] = e;
                self.render_scratch.best_cell[px] = c;
                if e.is_finite() {
                    emax = emax.max(e);
                }
            }
        }
        let gamma = self.brightness_gamma;
        let has_dyn_e = twd.dynamic && twd.e.len() >= 3 * n;
        let img = &mut self.image;
        for y in 0..h {
            for x in 0..w {
                let px = y * w + x;
                let cell = self.render_scratch.best_cell[px];
                if cell == usize::MAX {
                    put_pixel_in(img, px, (0.0, 0.0, 0.0));
                    continue;
                }
                let v = norm_brightness(self.render_scratch.best_e[px], emax, gamma);
                let s: rustfft::num_complex::Complex<f64> = (0..4).map(|a| twd.psi[4 * cell + a]).sum();
                let mut rgb = if !(s.re.is_finite() && s.im.is_finite()) {
                    (v, v, v)
                } else {
                    hsv_to_rgb(safe_hue(s.im as f32, s.re as f32), 0.8, v)
                };
                if has_dyn_e {
                    let e2: f64 = (0..3).map(|a| twd.e[a * n + cell].powi(2)).sum();
                    let t = ((e2.sqrt() * 4.0) as f32).min(1.0) * 0.4;
                    rgb = (rgb.0, rgb.1 + 0.3 * t * (1.0 - v), rgb.2 + t * (1.0 - v));
                }
                put_pixel_in(img, px, rgb);
            }
        }
    }

    /// Escenario 8 (§2.26): MIP de la densidad de energía de Skyrme (o corte central), escalada a la imagen.
    fn render_skyrme(&mut self) {
        let Some(sky) = self.scenario_state.skyrme() else {
            return;
        };
        let (w, h) = (self.w, self.h);
        let n = sky.n;
        if n == 0 || sky.dens.len() != n * n * n {
            return;
        }
        let dmax = sky
            .dens
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(1e-30f32, f32::max);
        let n2 = n * n;
        let mut mip = std::mem::take(&mut self.render_scratch.best_e);
        if mip.len() < n2 {
            mip.resize(n2, 0.0);
        }
        if self.view == 1 {
            let z = if self.d > 1 { (self.slice * n / self.d).min(n - 1) } else { n / 2 };
            let plane = z * n2;
            mip[..n2].copy_from_slice(&sky.dens[plane..plane + n2]);
        } else {
            mip[..n2].fill(0.0);
            for z in 0..n {
                let plane = z * n2;
                for (m, &v) in mip[..n2].iter_mut().zip(&sky.dens[plane..plane + n2]) {
                    if v > *m {
                        *m = v;
                    }
                }
            }
        }
        // Precalcular RGBA una vez por celda de la malla n×n (evita powf(0.6) por cada píxel de pantalla).
        let mut cell_rgba = std::mem::take(&mut self.render_scratch.cell_rgba);
        if cell_rgba.len() < n2 {
            cell_rgba.resize(n2, [0, 0, 0, 255]);
        }
        for (dst, &val) in cell_rgba[..n2].iter_mut().zip(&mip[..n2]) {
            let v = safe_ratio01(val, dmax).powf(0.6);
            *dst = rgb_to_rgba((0.05 + 0.95 * v, 0.05 + 0.6 * v * v, 0.12 + 0.3 * v * (1.0 - v)));
        }
        let img = &mut self.image;
        for y in 0..h {
            let sy = y * n / h;
            let srow = sy * n;
            let prow = y * w;
            for x in 0..w {
                let sx = x * n / w;
                let o = (prow + x) * 4;
                img[o..o + 4].copy_from_slice(&cell_rgba[srow + sx]);
            }
        }
        self.render_scratch.cell_rgba = cell_rgba;
        self.render_scratch.best_e = mip;
    }

    /// Escenario 9 (§2.27): |ψ|² en la red (los huecos de la alfombra en gris oscuro), escalada a la imagen.
    /// Escenario 10 sin malla: la cascada espacio-tiempo de δn/ρ̄ de la tira (láser; tiempo hacia
    /// abajo, la región supersónica teñida), el mapa ξ·G/ρ̄ del Hawking por lotes (x′ horizontal,
    /// x vertical, ±0,05) o un fondo neutro (Unruh, que se dibuja en el panel).
    fn render_analog(&mut self) {
        let (w, h) = (self.w, self.h);
        let diverging = |v: f32| -> (f32, f32, f32) {
            let v = v.clamp(-1.0, 1.0);
            if v >= 0.0 {
                (0.08 + 0.92 * v, 0.08 + 0.35 * v, 0.10 + 0.1 * v)
            } else {
                (0.08 + 0.1 * -v, 0.08 + 0.45 * -v, 0.10 + 0.9 * -v)
            }
        };
        if self.an.setup == 1 && self.an.map_n > 0 {
            let nm = self.an.map_n;
            if self.an.map.len() < nm.saturating_mul(nm) {
                return;
            }
            for y in 0..h {
                for x in 0..w {
                    let (i, j) = ((h - 1 - y) * nm / h, x * nm / w);
                    let v = (self.an.map[i * nm + j] / 0.05) as f32;
                    self.put_pixel(y * w + x, diverging(v));
                }
            }
            return;
        }
        let Some(st) = self.an.strip.as_ref() else {
            for p in 0..w * h {
                self.put_pixel(p, (0.06, 0.06, 0.08));
            }
            return;
        };
        let sw = st.w;
        if sw == 0 || !st.rho.is_finite() || st.rho <= 0.0 || st.g.len() < sw || st.psi.len() < sw {
            return;
        }
        // préstamos disjuntos (la tira y la imagen) y sin vectores temporales: nada se asigna aquí
        let img = &mut self.image;
        let rows = st.hist_rows.min(st.hist.len() / sw);
        let scale = if rows > 0 {
            st.hist.iter().fold(1e-12f32, |m, &v| if v.is_finite() { m.max(v.abs()) } else { m })
        } else {
            1.0
        };
        let gsub = st.g_sub.abs().max(1e-12);
        let dmax = if rows > 0 {
            1.0
        } else {
            (0..sw).fold(1e-12f32, |m, x| {
                let val = (st.density(x) / st.rho - 1.0).abs() as f32;
                if val.is_finite() { m.max(val) } else { m }
            })
        };
        if rows == 0 {
            // Fila única idéntica en todas las filas `y`: calcula `w` píxeles una vez y replica por `copy_within`.
            let row_bytes = 4 * w;
            if h > 0 && img.len() >= row_bytes * h {
                for x in 0..w {
                    let sx = x * sw / w;
                    let v = (st.density(sx) / st.rho - 1.0) as f32 / dmax;
                    let (r, g, b) = diverging(v);
                    let t = 0.12 * (1.0 - st.g[sx].abs() / gsub) as f32;
                    let o = 4 * x;
                    img[o] = ((r + t).clamp(0.0, 1.0) * 255.0) as u8;
                    img[o + 1] = ((g + t).clamp(0.0, 1.0) * 255.0) as u8;
                    img[o + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
                    img[o + 3] = 255;
                }
                for y in 1..h {
                    img.copy_within(0..row_bytes, y * row_bytes);
                }
            }
            return;
        }
        for y in 0..h {
            let hist_row = (y * rows / h) * sw;
            for x in 0..w {
                let sx = x * sw / w;
                let v = st.hist[hist_row + sx] / scale;
                let (r, g, b) = diverging(v);
                let t = 0.12 * (1.0 - st.g[sx].abs() / gsub) as f32;
                let o = 4 * (y * w + x);
                img[o] = ((r + t).clamp(0.0, 1.0) * 255.0) as u8;
                img[o + 1] = ((g + t).clamp(0.0, 1.0) * 255.0) as u8;
                img[o + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
                img[o + 3] = 255;
            }
        }
    }

    fn render_floquet(&mut self) {
        let Some(flq) = self.scenario_state.floquet() else {
            return;
        };
        let (w, h) = (self.w, self.h);
        let l = flq.l;
        let l2 = l.saturating_mul(l);
        if l == 0 || flq.mask.len() < l2 || flq.psi.len() < l2 {
            return;
        }
        let pmax = flq
            .psi
            .iter()
            .map(|z| z.norm_sqr())
            .filter(|v| v.is_finite())
            .fold(1e-30, f64::max);
        // Precalcular RGBA una vez por sitio de la red l×l (evita sqrt por cada píxel de pantalla).
        let mut cell_rgba = std::mem::take(&mut self.render_scratch.cell_rgba);
        if cell_rgba.len() < l2 {
            cell_rgba.resize(l2, [0, 0, 0, 255]);
        }
        let wall_rgba = rgb_to_rgba((0.12, 0.12, 0.14));
        for sy in 0..l {
            let srow = sy * l;
            for sx in 0..l {
                let i = srow + sx;
                cell_rgba[i] = if !flq.mask[i] {
                    wall_rgba
                } else {
                    let p = flq.psi[i].norm_sqr();
                    let v = if p.is_infinite() && p > 0.0 {
                        1.0
                    } else if p.is_finite() && p > 0.0 {
                        ((p / pmax).clamp(0.0, 1.0) as f32).sqrt()
                    } else {
                        0.0
                    };
                    let base = if (sx + sy).is_multiple_of(2) { 0.03 } else { 0.06 };
                    rgb_to_rgba((base + 0.95 * v, base + 0.75 * v, base + 0.25 * v))
                };
            }
        }
        let img = &mut self.image;
        for y in 0..h {
            let sy = l - 1 - y * l / h;
            let srow = sy * l;
            let prow = y * w;
            for x in 0..w {
                let sx = x * l / w;
                let o = (prow + x) * 4;
                img[o..o + 4].copy_from_slice(&cell_rgba[srow + sx]);
            }
        }
        self.render_scratch.cell_rgba = cell_rgba;
    }

    /// Escenario luz (§4.4): brillo = |ψ|² (normalizado al máximo del frame) sobre un fondo teñido
    /// con n(r) − 1 (azul más intenso cerca de la masa). La trayectoria la dibuja JS encima.
    fn render_light(&mut self) {
        let Some(light) = self.scenario_state.light() else {
            return;
        };
        let n = self.w * self.h;
        if light.psi.len() != 2 * n {
            return;
        }
        let mut emax = 0.0f64;
        for i in 0..n {
            let e = light.psi[i].norm_sqr() + light.psi[n + i].norm_sqr();
            if e.is_finite() {
                emax = emax.max(e);
            }
        }
        let c0 = light.theta0.cos();
        let uni_cs = if light.metric_kind != 0 {
            Some(light.metric_thetas(light.rounds as f64).0.cos())
        } else {
            None
        };
        let gamma = self.brightness_gamma;
        let img = &mut self.image;
        for i in 0..n {
            let raw_e = light.psi[i].norm_sqr() + light.psi[n + i].norm_sqr();
            let e = if raw_e.is_infinite() && raw_e > 0.0 {
                1.0
            } else if raw_e.is_finite() && raw_e > 0.0 && emax > 0.0 && emax.is_finite() {
                (raw_e / emax).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let v = apply_gamma(e as f32, gamma);
            let cs = uni_cs.unwrap_or_else(|| light.cs[0][i]);
            let nn = c0 / cs.max(1e-12) - 1.0;
            let tint = ((nn.max(0.0) / 0.05).sqrt().min(1.0)) as f32;
            let base = (0.02, 0.03 + 0.10 * tint, 0.05 + 0.35 * tint);
            let rgb = (base.0 + v * 0.95, base.1 + v * 0.85, base.2 + v * 0.55);
            put_pixel_in(img, i, rgb);
        }
    }

    /// Escenario Kaplan (§2.20): la tira en s ocupa el ancho de la imagen; cada columna es una
    /// barra con la altura de |ψ(s)|² (normalizada al máximo) y el color de ⟨γ⁵⟩ local (rojo +1,
    /// azul −1). El fondo se tiñe con el signo de m(s) y las dos paredes se marcan con líneas.
    fn render_kaplan(&mut self) {
        let Some(kap) = self.scenario_state.kaplan() else {
            return;
        };
        let (w, h) = (self.w, self.h);
        let ls = kap.ls;
        if ls == 0 {
            return;
        }
        let mut dens = std::mem::take(&mut self.render_scratch.kap_dens);
        let mut cols = std::mem::take(&mut self.render_scratch.kap_col);
        if dens.len() != ls {
            dens.resize(ls, 0.0);
        }
        if cols.len() != ls {
            cols.resize(ls, 0.0);
        }
        let has_psi = kap.psi.len() == 4 * ls;
        let g5 = crate::spinor::dirac_matrix(0, 3);
        let mut dmax = 1e-300f64;
        for s in 0..ls {
            let d_s: f64 = (0..4).map(|c| kap.psi.get(4 * s + c).map_or(0.0, |v| v.norm_sqr())).sum();
            dens[s] = d_s;
            if d_s.is_finite() && d_s > dmax {
                dmax = d_s;
            }
            cols[s] = if has_psi {
                let v = [kap.psi[4 * s], kap.psi[4 * s + 1], kap.psi[4 * s + 2], kap.psi[4 * s + 3]];
                let gv = crate::spinor::m4_apply(&g5, &v);
                let g: f64 = (0..4).map(|c| (v[c].conj() * gv[c]).re).sum();
                if g.is_finite() && d_s.is_finite() {
                    (g / d_s.max(1e-300)) as f32
                } else {
                    0.0
                }
            } else {
                0.0
            };
        }
        // Precalcular altura y RGBA (barra/fondo) una sola vez por sitio `s` de la tira (evita sqrt y mass_at por píxel).
        let mut bar_h = std::mem::take(&mut self.render_scratch.kap_h);
        let mut bar_rgba = std::mem::take(&mut self.render_scratch.cell_rgba);
        let mut bg_rgba = std::mem::take(&mut self.render_scratch.kap_bg_rgba);
        if bar_h.len() < ls {
            bar_h.resize(ls, 0);
        }
        if bar_rgba.len() < ls {
            bar_rgba.resize(ls, [0, 0, 0, 255]);
        }
        if bg_rgba.len() < ls {
            bg_rgba.resize(ls, [0, 0, 0, 255]);
        }
        let wall_rgba = rgb_to_rgba((0.85, 0.85, 0.85));
        let bg_pos = rgb_to_rgba((0.05, 0.07, 0.14));
        let bg_neg = rgb_to_rgba((0.14, 0.09, 0.03));
        for s in 0..ls {
            if s == ls / 4 || s == 3 * ls / 4 {
                bar_h[s] = h;
                bar_rgba[s] = wall_rgba;
                bg_rgba[s] = wall_rgba;
            } else {
                let ds = dens[s];
                let ratio = if ds.is_infinite() && ds > 0.0 {
                    1.0
                } else if ds.is_finite() && ds > 0.0 {
                    (ds / dmax).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                bar_h[s] = (ratio.sqrt() * h as f64 * 0.9) as usize;
                let col = cols[s];
                let r = 0.5 + 0.5 * col.max(0.0);
                let b = 0.5 + 0.5 * (-col).max(0.0);
                bar_rgba[s] = rgb_to_rgba((r, 0.35, b));
                bg_rgba[s] = if kap.mass_at(s) >= 0.0 { bg_pos } else { bg_neg };
            }
        }
        // Recorrido contiguo fila-mayor `(y, x)` con copia directa de 4 bytes por píxel.
        let img = &mut self.image;
        for y in 0..h {
            let from_bottom = h - 1 - y;
            let row = y * w;
            for x in 0..w {
                let s = (x * ls / w).min(ls - 1);
                let rgba = if from_bottom < bar_h[s] { bar_rgba[s] } else { bg_rgba[s] };
                let o = (row + x) * 4;
                img[o..o + 4].copy_from_slice(&rgba);
            }
        }
        self.render_scratch.kap_h = bar_h;
        self.render_scratch.cell_rgba = bar_rgba;
        self.render_scratch.kap_bg_rgba = bg_rgba;
        self.render_scratch.kap_dens = dens;
        self.render_scratch.kap_col = cols;
    }

    /// §4.4: con masa de Dirac por celda, tinte azul si m > 0 y ámbar si m < 0, y las paredes (los
    /// cambios de signo con la vecina de la derecha o de abajo) como líneas finas.
    fn tint_dirac_mass(&self, rgb: (f32, f32, f32), i: usize) -> (f32, f32, f32) {
        let m = self.dmass.m[i];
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
    fn render_higgs(&mut self) {
        let (w, h, d) = (self.w, self.h, self.d);
        if self.dim == 3 && self.view == 2 {
            if self.e_eff.len() != self.n {
                self.e_eff.resize(self.n, 0.0);
            }
            let scale = self.e_max;
            for i in 0..self.n {
                self.e_eff[i] = (1.0 - self.higgs_rel_abs(i)).clamp(0.0, 1.0) * scale;
            }
            return;
        }
        let wh = w * h;
        // Una única pasada sobre los vóxeles reutilizando `render_scratch` sin asignaciones por frame.
        self.render_scratch.ensure_higgs(wh);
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
    fn fill_gauge_b(&mut self) -> f32 {
        let (w, h, d) = (self.w, self.h, self.d);
        let wh = w * h;
        self.render_scratch.ensure_gauge_b(wh);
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
        bmax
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
        let mut rho = [0.0f64; 8];
        self.colour_density(i, &mut rho);
        let e = if self.sw.active {
            self.sw_density(i).max(1e-30)
        } else {
            self.density(i).max(1e-30) as f64
        };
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

    fn render_matter(&mut self) {
        let (w, h, d) = (self.w, self.h, self.d);
        if self.ncol > 1 && self.render_mode == 4 && self.em.mode != 0 {
            self.refresh_ym_densities_cached();
        }
        let gauge = self.render_mode == 4 && self.em.mode != 0 && self.ncol == 1;
        let bmax = if gauge { self.fill_gauge_b() } else { 0.0 };
        if self.dim == 2 {
            for i in 0..w * h {
                let c = self.matter_color(i);
                let c = if gauge { self.tint_gauge(c, self.render_scratch.gauge_b[i], bmax) } else { c };
                let c = self.blend_barrier(c, self.potential[i], self.has_walls && self.wall[i] != 0);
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
                    let c = self.blend_barrier(c, self.potential[cell], self.has_walls && self.wall[cell] != 0);
                    self.put_pixel(px, c);
                }
            }
            return;
        }
        // MIP 3D con recorrido secuencial z -> y -> x (localidad de caché óptima) reutilizando `render_scratch`
        let wh = w * h;
        self.render_scratch.ensure_matter_mip(wh);
        let mut best_e = std::mem::take(&mut self.render_scratch.best_e);
        let mut best_cell = std::mem::take(&mut self.render_scratch.best_cell);
        let mut best_v = std::mem::take(&mut self.render_scratch.best_v);
        let mut any_wall = std::mem::take(&mut self.render_scratch.any_wall);
        best_e[..wh].fill(-1.0);
        best_cell[..wh].fill(usize::MAX);
        best_v[..wh].fill(0.0);
        any_wall[..wh].fill(false);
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
                let v = self.potential[c];
                if v.is_finite() && v.abs() > best_v[px].abs() {
                    best_v[px] = v;
                }
                if self.has_walls && self.wall[c] != 0 {
                    any_wall[px] = true;
                }
            }
        }
        for px in 0..wh {
            let cell = best_cell[px];
            let c = if cell == usize::MAX { (0.0, 0.0, 0.0) } else { self.matter_color(cell) };
            let c = if gauge { self.tint_gauge(c, self.render_scratch.gauge_b[px], bmax) } else { c };
            let c = self.blend_barrier(c, best_v[px], any_wall[px]);
            self.put_pixel(px, c);
        }
        self.render_scratch.best_e = best_e;
        self.render_scratch.best_cell = best_cell;
        self.render_scratch.best_v = best_v;
        self.render_scratch.any_wall = any_wall;
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Dibuja el estado actual en el búfer RGBA (W × H; en 3D, MIP o corte).
    pub fn render_rgba(&mut self) {
        debug_assert_eq!(self.engine, self.compute_engine(), "ActiveEngine desynchronized before render_rgba()");
        match self.engine {
            crate::ActiveEngine::AnalogStrip | crate::ActiveEngine::AnalogBatch => self.render_analog(),
            crate::ActiveEngine::Skyrme => {
                if self.scenario_state.skyrme().is_some_and(|s| s.active) {
                    self.render_skyrme();
                } else {
                    for p in self.image.as_chunks_mut::<4>().0 {
                        p[0] = 0;
                        p[1] = 0;
                        p[2] = 0;
                        p[3] = 255;
                    }
                }
            }
            crate::ActiveEngine::Floquet => {
                if self.scenario_state.floquet().is_some_and(|f| f.active) {
                    self.render_floquet();
                } else {
                    for p in self.image.as_chunks_mut::<4>().0 {
                        p[0] = 0;
                        p[1] = 0;
                        p[2] = 0;
                        p[3] = 255;
                    }
                }
            }
            crate::ActiveEngine::WilsonDirac3d => self.render_twd(),
            crate::ActiveEngine::StandardModel => self.render_sm(),
            crate::ActiveEngine::Higgs => self.render_higgs(),
            crate::ActiveEngine::Kaplan => self.render_kaplan(),
            crate::ActiveEngine::Light => self.render_light(),
            crate::ActiveEngine::Spinor => self.render_spinor(),
            crate::ActiveEngine::Dirac2d | crate::ActiveEngine::Flavour => self.render_dirac2d(),
            crate::ActiveEngine::Grover => {
                // e_eff al día solo para la vista volumétrica 3D (`dim == 3 && view == 2`): no recalcular MIP 2D redundante
                if self.dim == 3 && self.view == 2 {
                    if self.e_eff.len() != self.n {
                        self.e_eff.resize(self.n, 0.0);
                    }
                    for i in 0..self.n {
                        let e = self.density(i);
                        self.e_eff[i] = e_eff_sat(e, self.e_max);
                    }
                    return;
                }
                self.render_matter();
            }
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Exponente del brillo, b = (E_eff/E_max)^γ. La especificación usa γ = 0,5 (el valor por
    /// defecto); en la vista MIP 3D el máximo de cada columna de fondo ya está cerca de E_max y
    /// γ = 0,5 lo satura todo, así que el frontend sube γ a 2 en esa vista.
    pub fn set_brightness_gamma(&mut self, gamma: f32) {
        if gamma.is_finite() {
            self.brightness_gamma = gamma.clamp(0.1, 4.0);
        }
    }
}
