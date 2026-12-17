//! Renderizadores de escenarios autónomos: Wilson–Dirac 3D, Skyrme, gravedad análoga,
//! Floquet anómalo, luz y Kaplan 5D.

use super::{apply_gamma, norm_brightness, normalize_volumetric_e_eff, put_pixel_in, rgb_to_rgba, safe_hue, safe_ratio01};
use crate::util::hsv_to_rgb;
use crate::QuantumSpacetimeUniverse;

impl QuantumSpacetimeUniverse {
    /// Escenario 7 (§2.25): brillo = |ψ|² (MIP o corte), tono = fase de Σψ; con el U(1) dinámico, la
    /// energía eléctrica de fondo en azul tenue.
    pub(super) fn render_twd(&mut self) {
        let (w, h, d) = (self.w, self.h, self.d);
        let wh = w * h;
        let n = self.n;
        if self.scenario_state.twd().is_none_or(|twd| twd.psi.len() < 4 * n) {
            if self.view == 2 {
                if self.ensure_render_e_eff() {
                    self.e_eff[..n].fill(0.0);
                }
            } else {
                self.fill_black_rgba();
            }
            return;
        }
        if self.view == 2 && !self.ensure_render_e_eff() {
            return;
        }
        let Some(twd) = self.scenario_state.twd() else {
            return;
        };
        let mut emax = 0.0f32;
        if self.view == 2 {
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
        if !self.render_scratch.ensure_mip_pair(wh) {
            self.set_message("Memoria insuficiente para el búfer de proyección Wilson-Dirac.");
            return;
        }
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
                    let t = if e2.is_finite() && e2 > 0.0 {
                        ((e2.sqrt() * 4.0) as f32).min(1.0) * 0.4
                    } else {
                        0.0
                    };
                    if t > 0.0 {
                        rgb = (rgb.0, rgb.1 + 0.3 * t * (1.0 - v), rgb.2 + t * (1.0 - v));
                    }
                }
                put_pixel_in(img, px, rgb);
            }
        }
    }

    /// Escenario 8 (§2.26): MIP de la densidad de energía de Skyrme (o corte central), escalada a la imagen.
    pub(super) fn render_skyrme(&mut self) {
        let Some(sky) = self.scenario_state.skyrme() else {
            self.fill_black_rgba();
            return;
        };
        let (w, h) = (self.w, self.h);
        let n = sky.n;
        if n == 0 || sky.dens.len() != n * n * n {
            self.fill_black_rgba();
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
        if !crate::util::try_resize_vec(&mut mip, n2, 0.0) {
            self.render_scratch.best_e = mip;
            self.set_message("Memoria insuficiente para renderizar el campo de Skyrme.");
            return;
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
        if !crate::util::try_resize_vec(&mut cell_rgba, n2, [0, 0, 0, 255]) {
            self.render_scratch.cell_rgba = cell_rgba;
            self.render_scratch.best_e = mip;
            self.set_message("Memoria insuficiente para renderizar el campo de Skyrme.");
            return;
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

    /// Escenario 10 sin malla: la cascada espacio-tiempo de δn/ρ̄ de la tira (láser; tiempo hacia
    /// abajo, la región supersónica teñida), el mapa ξ·G/ρ̄ del Hawking por lotes (x′ horizontal,
    /// x vertical, ±0,05) o un fondo neutro (Unruh, que se dibuja en el panel).
    pub(super) fn render_analog(&mut self) {
        let (w, h) = (self.w, self.h);
        let diverging = |v: f32| -> (f32, f32, f32) {
            if !v.is_finite() {
                return (0.08, 0.08, 0.10);
            }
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
                self.fill_black_rgba();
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
            self.fill_black_rgba();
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
        let mut sx_map = std::mem::take(&mut self.render_scratch.best_cell);
        let mut tint_row = std::mem::take(&mut self.render_scratch.bright);
        if !crate::util::try_resize_vec(&mut sx_map, w, 0) || !crate::util::try_resize_vec(&mut tint_row, w, 0.0) {
            self.render_scratch.best_cell = sx_map;
            self.render_scratch.bright = tint_row;
            return;
        }
        let Some(st) = self.an.strip.as_ref() else {
            self.render_scratch.best_cell = sx_map;
            self.render_scratch.bright = tint_row;
            return;
        };
        for x in 0..w {
            let sx = x * sw / w;
            sx_map[x] = sx;
            tint_row[x] = 0.12 * (1.0 - st.g[sx].abs() / gsub) as f32;
        }
        let img = &mut self.image;
        for y in 0..h {
            let hist_row = (y * rows / h) * sw;
            let row_off = y * w;
            for x in 0..w {
                let sx = sx_map[x];
                let v = st.hist[hist_row + sx] / scale;
                let (r, g, b) = diverging(v);
                let t = tint_row[x];
                let o = 4 * (row_off + x);
                img[o] = ((r + t).clamp(0.0, 1.0) * 255.0) as u8;
                img[o + 1] = ((g + t).clamp(0.0, 1.0) * 255.0) as u8;
                img[o + 2] = (b.clamp(0.0, 1.0) * 255.0) as u8;
                img[o + 3] = 255;
            }
        }
        self.render_scratch.best_cell = sx_map;
        self.render_scratch.bright = tint_row;
    }

    /// Escenario 9 (§2.27): |ψ|² en la red (los huecos de la alfombra en gris oscuro), escalada a la imagen.
    pub(super) fn render_floquet(&mut self) {
        let Some(flq) = self.scenario_state.floquet() else {
            self.fill_black_rgba();
            return;
        };
        let (w, h) = (self.w, self.h);
        let l = flq.l;
        let l2 = l.saturating_mul(l);
        if l == 0 || flq.mask.len() < l2 || flq.psi.len() < l2 {
            self.fill_black_rgba();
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
        if !crate::util::try_resize_vec(&mut cell_rgba, l2, [0, 0, 0, 255]) {
            self.render_scratch.cell_rgba = cell_rgba;
            self.set_message("Memoria insuficiente para renderizar el escenario Floquet.");
            return;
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
    pub(super) fn render_light(&mut self) {
        let Some(light) = self.scenario_state.light() else {
            self.fill_black_rgba();
            return;
        };
        let n = self.w * self.h;
        if light.psi.len() != 2 * n {
            self.fill_black_rgba();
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
    pub(super) fn render_kaplan(&mut self) {
        let Some(kap) = self.scenario_state.kaplan() else {
            self.fill_black_rgba();
            return;
        };
        let (w, h) = (self.w, self.h);
        let ls = kap.ls;
        if ls == 0 {
            self.fill_black_rgba();
            return;
        }
        let mut dens = std::mem::take(&mut self.render_scratch.kap_dens);
        let mut cols = std::mem::take(&mut self.render_scratch.kap_col);
        if !crate::util::try_resize_vec(&mut dens, ls, 0.0) || !crate::util::try_resize_vec(&mut cols, ls, 0.0) {
            self.render_scratch.kap_dens = dens;
            self.render_scratch.kap_col = cols;
            self.set_message("Memoria insuficiente para renderizar el escenario Kaplan.");
            return;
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
        if !crate::util::try_resize_vec(&mut bar_h, ls, 0)
            || !crate::util::try_resize_vec(&mut bar_rgba, ls, [0, 0, 0, 255])
            || !crate::util::try_resize_vec(&mut bg_rgba, ls, [0, 0, 0, 255])
        {
            self.render_scratch.kap_h = bar_h;
            self.render_scratch.cell_rgba = bar_rgba;
            self.render_scratch.kap_bg_rgba = bg_rgba;
            self.render_scratch.kap_dens = dens;
            self.render_scratch.kap_col = cols;
            self.set_message("Memoria insuficiente para renderizar el escenario Kaplan.");
            return;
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
}
