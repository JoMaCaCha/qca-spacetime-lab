//! Visualización en el búfer RGBA preasignado (§4.4). Sin asignaciones por frame.
//! Brillo b = (E_eff/E_max)^0,5; modo 0 = fase (tono) y coherencia (saturación); modo 1 = flujo.
//! El potencial V y los muros se mezclan como tintes translúcidos.
//!
//! Módulo modularizado (M-13):
//! - `mod.rs`: `RenderScratch`, utilidades de color/gamma, despacho `render_rgba` y configuración.
//! - `fields.rs`: renderizadores de campos sobre la malla base (Grover, Dirac 2D, espinor 3D/Weyl, Modelo Estándar, Higgs y gauge).
//! - `scenarios.rs`: renderizadores de escenarios autónomos (Wilson–Dirac 3D, Skyrme, gravedad análoga, Floquet, luz y Kaplan).

mod fields;
mod scenarios;

use crate::util::e_eff_sat;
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

    pub fn ensure_mip_pair(&mut self, wh: usize) -> bool {
        crate::util::try_resize_vec(&mut self.best_e, wh, -1.0)
            && crate::util::try_resize_vec(&mut self.best_cell, wh, 0)
    }

    pub fn ensure_matter_mip(&mut self, wh: usize) -> bool {
        self.ensure_mip_pair(wh)
            && crate::util::try_resize_vec(&mut self.best_v, wh, 0.0)
            && crate::util::try_resize_vec(&mut self.any_wall, wh, false)
    }

    pub fn ensure_higgs(&mut self, wh: usize) -> bool {
        crate::util::try_resize_vec(&mut self.bright, wh, 0.0)
            && crate::util::try_resize_vec(&mut self.b, wh, 0.0)
    }

    pub fn ensure_gauge_b(&mut self, wh: usize) -> bool {
        crate::util::try_resize_vec(&mut self.gauge_b, wh, 0.0)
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

impl Default for RenderScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Curva de brillo `x^gamma` con atajos exactos sin `powf` para los casos predominantes
/// (`x <= 0`, `x >= 1`, `gamma = 0.5` vía `sqrt`, `gamma = 1.0`, `gamma = 2.0`).
#[inline(always)]
pub(super) fn apply_gamma(x: f32, gamma: f32) -> f32 {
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
pub(super) fn safe_ratio01(num: f32, den: f32) -> f32 {
    if num.is_finite() && den.is_finite() && den > 0.0 {
        ((num as f64) / (den as f64)).clamp(0.0, 1.0) as f32
    } else if num.is_infinite() && num > 0.0 {
        1.0
    } else {
        0.0
    }
}

#[inline(always)]
pub(super) fn safe_hue(y: f32, x: f32) -> f32 {
    let h = y.atan2(x);
    if h.is_finite() { h } else { 0.0 }
}

/// Brillo normalizado en `f64` mediante división directa (`e / emax`), evitando `+Inf`/`NaN`
/// con `emax` subnormal o `e == +Inf`.
#[inline(always)]
pub(super) fn norm_brightness(e: f32, emax: f32, gamma: f32) -> f32 {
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
pub(super) fn normalize_volumetric_e_eff(buf: &mut [f32], emax: f32, e_max: f32) {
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
pub(super) fn safe_ym_rgb(el: f32, mg: f32, ym_max: f32, base: f32) -> (f32, f32, f32) {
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
    let scale = el_p.max(mg_p);
    if scale <= 0.0 {
        return (base, base, base);
    }
    // Reescalar por `max(el_p, mg_p)` evita overflow a `+Inf` en `el_p + mg_p` cuando ambos son grandes (~2e38).
    let el_n = el_p / scale;
    let mg_n = mg_p / scale;
    let tot_n = el_n + mg_n;
    let tot_f64 = (el_p as f64) + (mg_p as f64);
    let ym_den = (ym_max.max(1e-30)) as f64;
    let s = if ym_den.is_infinite() {
        0.0
    } else if tot_f64.is_finite() && ym_den > 0.0 {
        ((tot_f64 / ym_den).clamp(0.0, 1.0) as f32).sqrt()
    } else {
        1.0
    };
    (base + s * (mg_n / tot_n), base + s * (el_n / tot_n), base + s)
}

#[inline(always)]
pub(super) fn rgb_to_rgba(rgb: (f32, f32, f32)) -> [u8; 4] {
    [
        (rgb.0.clamp(0.0, 1.0) * 255.0) as u8,
        (rgb.1.clamp(0.0, 1.0) * 255.0) as u8,
        (rgb.2.clamp(0.0, 1.0) * 255.0) as u8,
        255,
    ]
}

#[inline(always)]
pub(super) fn put_pixel_in(img: &mut [u8], px: usize, rgb: (f32, f32, f32)) {
    let o = px * 4;
    let rgba = rgb_to_rgba(rgb);
    img[o..o + 4].copy_from_slice(&rgba);
}

impl QuantumSpacetimeUniverse {
    #[inline]
    pub(super) fn blend_barrier(&self, rgb: (f32, f32, f32), v: f32, wall: bool) -> (f32, f32, f32) {
        let (mut r, mut g, mut b) = rgb;
        if v.is_finite() && v != 0.0 {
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
    pub(super) fn put_pixel(&mut self, px: usize, rgb: (f32, f32, f32)) {
        let o = px * 4;
        self.image[o] = (rgb.0.clamp(0.0, 1.0) * 255.0) as u8;
        self.image[o + 1] = (rgb.1.clamp(0.0, 1.0) * 255.0) as u8;
        self.image[o + 2] = (rgb.2.clamp(0.0, 1.0) * 255.0) as u8;
        self.image[o + 3] = 255;
    }

    #[inline]
    pub(super) fn fill_black_rgba(&mut self) {
        for p in self.image.as_chunks_mut::<4>().0 {
            *p = [0, 0, 0, 255];
        }
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// Dibuja el estado actual en el búfer RGBA (W × H; en 3D, MIP o corte).
    pub fn render_rgba(&mut self) {
        debug_assert_eq!(self.engine, self.compute_engine(), "ActiveEngine desynchronized before render_rgba()");
        let is_volumetric_3d = self.dim == 3
            && self.view == 2
            && matches!(
                self.engine,
                crate::ActiveEngine::Grover
                    | crate::ActiveEngine::Spinor
                    | crate::ActiveEngine::StandardModel
                    | crate::ActiveEngine::WilsonDirac3d
                    | crate::ActiveEngine::Higgs
            );
        let need_img = self.w.saturating_mul(self.h).saturating_mul(4);
        if !is_volumetric_3d
            && self.image.len() < need_img
            && (need_img == 0 || !crate::util::try_resize_vec(&mut self.image, need_img, 0u8))
        {
            return;
        }
        match self.engine {
            crate::ActiveEngine::AnalogStrip | crate::ActiveEngine::AnalogBatch => self.render_analog(),
            crate::ActiveEngine::Skyrme => {
                if self.scenario_state.skyrme().is_some_and(|s| s.active) {
                    self.render_skyrme();
                } else {
                    self.fill_black_rgba();
                }
            }
            crate::ActiveEngine::Floquet => {
                if self.scenario_state.floquet().is_some_and(|f| f.active) {
                    self.render_floquet();
                } else {
                    self.fill_black_rgba();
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
                if !self.has_matter_read() {
                    self.fill_black_rgba();
                    return;
                }
                // e_eff al día solo para la vista volumétrica 3D (`dim == 3 && view == 2`): no recalcular MIP 2D redundante
                if self.dim == 3 && self.view == 2 {
                    if !self.ensure_render_e_eff() {
                        return;
                    }
                    if self.ncol == 1 && self.nc == 6 {
                        self.compute_e_eff::<6>();
                    } else {
                        for i in 0..self.n {
                            let e = self.density(i);
                            self.e_eff[i] = e_eff_sat(e, self.e_max);
                        }
                    }
                    return;
                }
                self.render_matter();
            }
        }
    }

    /// Garantiza que `self.e_eff` tiene longitud `self.n` para la vista volumétrica 3D (`view == 2`).
    pub(super) fn ensure_render_e_eff(&mut self) -> bool {
        if self.e_eff.len() != self.n {
            let Some(v) = crate::util::try_alloc_vec(self.n, 0.0f32) else {
                self.set_message("Memoria insuficiente para el renderizado volumétrico 3D.");
                return false;
            };
            self.e_eff = v;
        }
        true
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

#[cfg(test)]
mod wave4_tests {
    use super::safe_ym_rgb;

    #[test]
    fn safe_ym_rgb_no_overflow_on_huge_finite_energies() {
        let (r, g, b) = safe_ym_rgb(2.0e38, 2.0e38, 1.0e38, 0.0);
        assert!((r - 0.5).abs() < 1e-5 && (g - 0.5).abs() < 1e-5 && (b - 1.0).abs() < 1e-5, "got ({r}, {g}, {b})");

        let (re, ge, be) = safe_ym_rgb(3.0e38, 0.0, 1.0e38, 0.0);
        assert!(re.abs() < 1e-5 && (ge - 1.0).abs() < 1e-5 && (be - 1.0).abs() < 1e-5, "got ({re}, {ge}, {be})");

        let (rm, gm, bm) = safe_ym_rgb(0.0, 3.0e38, 1.0e38, 0.0);
        assert!((rm - 1.0).abs() < 1e-5 && gm.abs() < 1e-5 && (bm - 1.0).abs() < 1e-5, "got ({rm}, {gm}, {bm})");

        let (rz, gz, bz) = safe_ym_rgb(0.0, 0.0, 1.0, 0.1);
        assert!((rz - 0.1).abs() < 1e-6 && (gz - 0.1).abs() < 1e-6 && (bz - 0.1).abs() < 1e-6);
    }
}
