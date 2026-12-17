//! Diagnóstico: norma, IPR, centro de masas, momento total, espectro P(k), MIP y el análisis
//! de solitones al estilo de Lenia, ampliado a un inspector de partículas (§4.3).

use crate::fftn::wavenumber;
use crate::util::{min_image, wrap_angle};
use crate::{QuantumSpacetimeUniverse, MAX_SOLITONS, SOLITON_FIELDS};
use rustfft::num_complex::Complex;
use std::f64::consts::PI;
use wasm_bindgen::prelude::*;

/// Umbral de detección: E > DETECT_FACTOR·⟨E⟩ (orientativo, §4.3).
pub const DETECT_FACTOR: f32 = 8.0;
/// Tamaño mínimo de una componente para contar como solitón.
pub const MIN_CELLS: usize = 5;

/// Búferes temporales preasignados para `compute_power_spectrum` (evita 4 asignaciones/frame).
pub struct SpectrumScratch {
    kx: Vec<f64>,
    ky: Vec<f64>,
    kz: Vec<f64>,
    acc: Vec<f64>,
}

impl SpectrumScratch {
    pub fn new() -> Self {
        Self {
            kx: Vec::new(),
            ky: Vec::new(),
            kz: Vec::new(),
            acc: Vec::new(),
        }
    }

    pub fn ensure(&mut self, w: usize, h: usize, d: usize, dim: usize, spectrum_len: usize) {
        if self.kx.len() != w {
            self.kx = (0..w).map(|x| wavenumber(x, w)).collect();
        }
        if self.ky.len() != h {
            self.ky = (0..h).map(|y| wavenumber(y, h)).collect();
        }
        if self.kz.len() != d {
            self.kz = if dim == 3 {
                (0..d).map(|z| wavenumber(z, d)).collect()
            } else {
                vec![0.0; d]
            };
        }
        if self.acc.len() != spectrum_len {
            self.acc.resize(spectrum_len, 0.0);
        }
    }

    pub fn release(&mut self) {
        self.kx = Vec::new();
        self.ky = Vec::new();
        self.kz = Vec::new();
        self.acc = Vec::new();
    }
}

impl Default for SpectrumScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Búferes del análisis de solitones, todos reservados en `new`.
pub struct SolitonAnalyzer {
    pub labels: Vec<i32>,
    pub stack: Vec<u32>,
    pub stats: Vec<f32>,
    pub count: usize,
    acc: Vec<[f64; 7]>,
    peak: Vec<(f32, u32)>,
    lin: Vec<[f64; 3]>,
    rg2: Vec<f64>,
    cur_phase: Vec<f64>,
    cur_id: Vec<u32>,
    // análisis anterior
    prev_count: usize,
    prev_center: Vec<[f64; 3]>,
    prev_rg: Vec<f64>,
    prev_id: Vec<u32>,
    prev_peak: Vec<f32>,
    prev_phase: Vec<f64>,
    prev_t: u32,
    prev_valid: bool,
    used: Vec<bool>,
    taken: Vec<bool>,
    pairs: Vec<(f64, u16, u16)>,
    bucket_head: Vec<i32>,
    bucket_next: Vec<i32>,
    next_id: u32,
}

impl Default for SolitonAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl SolitonAnalyzer {
    pub fn new() -> Self {
        SolitonAnalyzer {
            labels: Vec::new(),
            stack: Vec::new(),
            stats: Vec::new(),
            count: 0,
            acc: Vec::new(),
            peak: Vec::new(),
            lin: Vec::new(),
            rg2: Vec::new(),
            cur_phase: Vec::new(),
            cur_id: Vec::new(),
            prev_count: 0,
            prev_center: Vec::new(),
            prev_rg: Vec::new(),
            prev_id: Vec::new(),
            prev_peak: Vec::new(),
            prev_phase: Vec::new(),
            prev_t: 0,
            prev_valid: false,
            used: Vec::new(),
            taken: Vec::new(),
            pairs: Vec::new(),
            bucket_head: Vec::new(),
            bucket_next: Vec::new(),
            next_id: 1,
        }
    }

    pub fn ensure_buffers(&mut self, n: usize) -> bool {
        if self.labels.len() != n {
            let Some(v) = crate::util::try_alloc_vec(n, -1i32) else {
                return false;
            };
            self.labels = v;
            self.stack.clear();
            if self.stack.capacity() > 4096 {
                self.stack.shrink_to_fit();
            }
        }
        if self.stats.is_empty() {
            self.stats = vec![0.0; MAX_SOLITONS * SOLITON_FIELDS];
            self.acc = vec![[0.0; 7]; MAX_SOLITONS];
            self.peak = vec![(0.0, 0); MAX_SOLITONS];
            self.lin = vec![[0.0; 3]; MAX_SOLITONS];
            self.rg2 = vec![0.0; MAX_SOLITONS];
            self.cur_phase = vec![0.0; MAX_SOLITONS];
            self.cur_id = vec![0; MAX_SOLITONS];
            self.prev_center = vec![[0.0; 3]; MAX_SOLITONS];
            self.prev_rg = vec![0.0; MAX_SOLITONS];
            self.prev_id = vec![0; MAX_SOLITONS];
            self.prev_peak = vec![0.0; MAX_SOLITONS];
            self.prev_phase = vec![0.0; MAX_SOLITONS];
            self.used = vec![false; MAX_SOLITONS];
            self.taken = vec![false; MAX_SOLITONS];
            self.bucket_next = vec![-1; MAX_SOLITONS];
        }
        true
    }

    pub fn reset(&mut self) {
        self.count = 0;
        self.prev_count = 0;
        self.prev_valid = false;
        self.next_id = 1;
        self.labels.iter_mut().for_each(|v| *v = -1);
        self.stack.clear();
        if self.stack.capacity() > 4096 {
            self.stack.shrink_to_fit();
        }
    }

    #[cfg(all(test, feature = "research-batch"))]
    pub(crate) fn inject_prev_outlier(&mut self, center: [f64; 3], rg: f64, id: u32) {
        let p = self.prev_count;
        if p < MAX_SOLITONS && p < self.prev_center.len() {
            self.prev_center[p] = center;
            self.prev_rg[p] = rg;
            self.prev_id[p] = id;
            self.prev_peak[p] = 1.0;
            self.prev_phase[p] = 0.0;
            self.prev_count = p + 1;
        }
    }

    /// Libera los búferes grandes de etiquetado y búsqueda para reducir retención de memoria en WASM.
    pub fn release_buffers(&mut self) {
        self.count = 0;
        self.prev_count = 0;
        self.prev_valid = false;
        self.next_id = 1;
        self.labels = Vec::new();
        self.stack = Vec::new();
        self.pairs = Vec::new();
        self.bucket_head = Vec::new();
    }
}

impl QuantumSpacetimeUniverse {
    #[inline]
    pub(crate) fn density(&self, i: usize) -> f32 {
        let stride = self.stride();
        let b = i * stride;
        if b + stride > self.buffer_read.len() {
            return 0.0;
        }
        let mut e = 0.0f32;
        for k in 0..stride {
            let v = self.buffer_read[b + k];
            e += v * v;
        }
        e
    }

    pub(crate) fn mean_density(&self) -> f64 {
        self.total_norm() / self.n as f64
    }

    #[inline]
    fn neighbors6(&self, i: usize) -> [usize; 6] {
        let (w, h, d) = (self.w, self.h, self.d);
        let (x, y, z) = self.coords(i);
        let mut nb = [usize::MAX; 6];
        nb[0] = self.idx(if x == 0 { w - 1 } else { x - 1 }, y, z);
        nb[1] = self.idx(if x + 1 == w { 0 } else { x + 1 }, y, z);
        nb[2] = self.idx(x, if y == 0 { h - 1 } else { y - 1 }, z);
        nb[3] = self.idx(x, if y + 1 == h { 0 } else { y + 1 }, z);
        if self.dim == 3 {
            nb[4] = self.idx(x, y, if z == 0 { d - 1 } else { z - 1 });
            nb[5] = self.idx(x, y, if z + 1 == d { 0 } else { z + 1 });
        }
        nb
    }

    /// Recorre las celdas dentro de la esfera toroidal de radio `radius` alrededor de `p`,
    /// restringiendo la búsqueda a la caja acotada `[-ceil(r)..=ceil(r)]` (sin duplicados si `2*rc+1 >= L`).
    fn for_sphere_cells<F: FnMut(usize, [usize; 3], [f64; 3])>(&self, p: [f64; 3], radius: f64, mut f: F) {
        if !radius.is_finite() || radius < 0.0 || !p[..self.dim].iter().all(|v| v.is_finite()) {
            return;
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let pw = [
            p[0].rem_euclid(dims[0]),
            p[1].rem_euclid(dims[1]),
            if self.dim == 3 { p[2].rem_euclid(dims[2]) } else { 0.0 },
        ];
        let rc = radius.ceil().min(self.w.max(self.h).max(self.d) as f64) as i32;
        let r2_max = radius * radius;
        let x0 = pw[0].round() as i32;
        let y0 = pw[1].round() as i32;
        let z0 = if self.dim == 3 { pw[2].round() as i32 } else { 0 };
        let (x_lo, x_hi) = if 2 * rc + 1 >= self.w as i32 { (0, self.w as i32 - 1) } else { (x0 - rc, x0 + rc) };
        let (y_lo, y_hi) = if 2 * rc + 1 >= self.h as i32 { (0, self.h as i32 - 1) } else { (y0 - rc, y0 + rc) };
        let (z_lo, z_hi) = if self.dim != 3 {
            (0, 0)
        } else if 2 * rc + 1 >= self.d as i32 {
            (0, self.d as i32 - 1)
        } else {
            (z0 - rc, z0 + rc)
        };
        for zi in z_lo..=z_hi {
            let zz = if self.dim == 3 { crate::util::wrap_i(zi, self.d) } else { 0 };
            let dz = if self.dim == 3 { min_image(zz as f64 - pw[2], dims[2]) } else { 0.0 };
            let dz2 = dz * dz;
            if dz2 > r2_max {
                continue;
            }
            for yi in y_lo..=y_hi {
                let yy = crate::util::wrap_i(yi, self.h);
                let dy = min_image(yy as f64 - pw[1], dims[1]);
                let dyz2 = dz2 + dy * dy;
                if dyz2 > r2_max {
                    continue;
                }
                let row = (zz * self.h + yy) * self.w;
                for xi in x_lo..=x_hi {
                    let xx = crate::util::wrap_i(xi, self.w);
                    let dx = min_image(xx as f64 - pw[0], dims[0]);
                    if dyz2 + dx * dx <= r2_max {
                        f(row + xx, [xx, yy, zz], [dx, dy, dz]);
                    }
                }
            }
        }
    }

    /// Centro de E^p a lo largo de un eje: la media circular hace de ancla y, sobre ella, se
    /// promedian linealmente los desplazamientos de imagen mínima (no se rompe en el borde).
    /// Con `window = Some((centro, radio))` solo cuentan las celdas a menos de ese radio (en una sola
    /// pasada sobre la caja acotada cuando `radio < 0.49·L`, normalizando `e / emax` para evitar overflow).
    pub(crate) fn centroid_axis(&self, axis: usize, weight_pow: i32, window: Option<([f64; 3], f64)>) -> f64 {
        if !self.has_matter_read() {
            return 0.0;
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let l = dims[axis];
        let p = weight_pow.clamp(1, 16);
        let pow_unit = |u: f64| -> f64 {
            match p {
                1 => u,
                2 => u * u,
                k => u.powi(k),
            }
        };
        if let Some((center, radius)) = window.filter(|&(_, r)| r < 0.49 * l) {
            let mut emax = 0.0f64;
            let mut sw = 0.0f64;
            let mut s1 = 0.0f64;
            self.for_sphere_cells(center, radius, |i, _, d| {
                let e = self.density(i) as f64;
                if !e.is_finite() || e <= 0.0 {
                    return;
                }
                let w = if e > emax {
                    if emax > 0.0 {
                        let scale = pow_unit(emax / e);
                        sw *= scale;
                        s1 *= scale;
                    }
                    emax = e;
                    1.0
                } else {
                    pow_unit(e / emax)
                };
                sw += w;
                s1 += w * d[axis];
            });
            if sw <= 0.0 {
                return 0.0;
            }
            return (center[axis].rem_euclid(l) + s1 / sw).rem_euclid(l);
        }
        let axis_len = [self.w, self.h, self.d][axis];
        let trig: Vec<(f64, f64)> = (0..axis_len)
            .map(|k| (2.0 * PI * k as f64 / l).sin_cos())
            .collect();
        let (w_len, h_len, d_len) = (self.w, self.h, if self.dim == 3 { self.d } else { 1 });
        let mut emax = 0.0f64;
        let (mut sc, mut ss, mut sw) = (0.0f64, 0.0f64, 0.0f64);
        let mut acc_circ = |i: usize, c: [usize; 3]| {
            let e = self.density(i) as f64;
            if !e.is_finite() || e <= 0.0 {
                return;
            }
            let w = if e > emax {
                if emax > 0.0 {
                    let scale = pow_unit(emax / e);
                    sc *= scale;
                    ss *= scale;
                    sw *= scale;
                }
                emax = e;
                1.0
            } else {
                pow_unit(e / emax)
            };
            let (sn, cs) = trig[c[axis]];
            sc += w * cs;
            ss += w * sn;
            sw += w;
        };
        match window {
            Some((center, radius)) => self.for_sphere_cells(center, radius, |i, c, _| acc_circ(i, c)),
            None => {
                let mut i = 0usize;
                for z in 0..d_len {
                    for y in 0..h_len {
                        for x in 0..w_len {
                            acc_circ(i, [x, y, z]);
                            i += 1;
                        }
                    }
                }
            }
        }
        if sw <= 0.0 || emax <= 0.0 {
            return 0.0;
        }
        let c0_raw = crate::util::circular_mean_trig(ss, sc, l);
        let c0 = if c0_raw.is_finite() { c0_raw } else { 0.0 };
        let mut s1 = 0.0f64;
        let mut sw2 = 0.0f64;
        let mut acc_lin = |i: usize, c: [usize; 3]| {
            let e = self.density(i) as f64;
            if !e.is_finite() || e <= 0.0 {
                return;
            }
            let w = pow_unit(e / emax);
            sw2 += w;
            s1 += w * min_image(c[axis] as f64 - c0, l);
        };
        match window {
            Some((center, radius)) => self.for_sphere_cells(center, radius, |i, c, _| acc_lin(i, c)),
            None => {
                let mut i = 0usize;
                for z in 0..d_len {
                    for y in 0..h_len {
                        for x in 0..w_len {
                            acc_lin(i, [x, y, z]);
                            i += 1;
                        }
                    }
                }
            }
        }
        if sw2 <= 0.0 {
            0.0
        } else {
            (c0 + s1 / sw2).rem_euclid(l)
        }
    }

    /// Detecta las componentes conexas toroidales con E > 8·⟨E⟩ (≥ 5 celdas), las mide y las
    /// empareja con el análisis anterior. Los búferes se reservan en el primer análisis.
    pub(crate) fn run_soliton_analysis(&mut self) -> usize {
        let n = self.n;
        if !self.sol.ensure_buffers(n) {
            self.set_message("Memoria insuficiente para el análisis de solitones.");
            self.sol.count = 0;
            return 0;
        }
        let thr = DETECT_FACTOR * self.mean_density() as f32;
        if !thr.is_finite() || thr <= 0.0 {
            self.sol.count = 0;
            self.match_solitons();
            return 0;
        }
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let mut cos_x = Vec::with_capacity(self.w);
        let mut sin_x = Vec::with_capacity(self.w);
        for x in 0..self.w {
            let (s, c) = (2.0 * PI * x as f64 / dims[0]).sin_cos();
            cos_x.push(c);
            sin_x.push(s);
        }
        let mut cos_y = Vec::with_capacity(self.h);
        let mut sin_y = Vec::with_capacity(self.h);
        for y in 0..self.h {
            let (s, c) = (2.0 * PI * y as f64 / dims[1]).sin_cos();
            cos_y.push(c);
            sin_y.push(s);
        }
        let is_3d = self.dim == 3;
        let (cos_z, sin_z) = if is_3d {
            let mut cz = Vec::with_capacity(self.d);
            let mut sz = Vec::with_capacity(self.d);
            for z in 0..self.d {
                let (s, c) = (2.0 * PI * z as f64 / dims[2]).sin_cos();
                cz.push(c);
                sz.push(s);
            }
            (cz, sz)
        } else {
            (Vec::new(), Vec::new())
        };
        let mut labels = std::mem::take(&mut self.sol.labels);
        let mut stack = std::mem::take(&mut self.sol.stack);
        labels.iter_mut().for_each(|v| *v = -1);
        let mut count = 0usize;
        let is_wall = |s: &Self, i: usize| s.has_walls && s.wall[i] != 0;
        for start in 0..n {
            if count >= MAX_SOLITONS {
                break;
            }
            let d_start = self.density(start);
            if labels[start] != -1 || !d_start.is_finite() || d_start <= thr || is_wall(self, start) {
                continue;
            }
            let label = count as i32;
            stack.clear();
            stack.push(start as u32);
            labels[start] = label;
            let mut acc = [0.0f64; 7];
            let mut peak = (0.0f32, start as u32);
            let mut ncells = 0usize;
            while let Some(ci) = stack.pop() {
                let i = ci as usize;
                ncells += 1;
                let e = self.density(i);
                if e > peak.0 {
                    peak = (e, ci);
                }
                let (x, y, z) = self.coords(i);
                let e64 = e as f64;
                acc[0] += e64;
                acc[1] += e64 * cos_x[x];
                acc[2] += e64 * sin_x[x];
                acc[3] += e64 * cos_y[y];
                acc[4] += e64 * sin_y[y];
                if is_3d {
                    acc[5] += e64 * cos_z[z];
                    acc[6] += e64 * sin_z[z];
                } else {
                    acc[5] += e64;
                }
                for j in self.neighbors6(i) {
                    if j != usize::MAX && labels[j] == -1 && !is_wall(self, j) {
                        let dj = self.density(j);
                        if dj.is_finite() && dj > thr {
                            labels[j] = label;
                            stack.push(j as u32);
                        }
                    }
                }
            }
            if ncells < MIN_CELLS || count >= MAX_SOLITONS {
                // Componente descartada: se marca −2 para no volver a visitarla.
                stack.clear();
                stack.push(start as u32);
                labels[start] = -2;
                while let Some(ci) = stack.pop() {
                    for j in self.neighbors6(ci as usize) {
                        if j != usize::MAX && labels[j] == label {
                            labels[j] = -2;
                            stack.push(j as u32);
                        }
                    }
                }
                continue;
            }
            self.sol.acc[count] = acc;
            self.sol.peak[count] = peak;
            count += 1;
        }
        // centro circular de cada componente
        for s in 0..count {
            let acc = self.sol.acc[s];
            let base = s * SOLITON_FIELDS;
            for a in 0..3 {
                let c = if a < self.dim {
                    let cm = crate::util::circular_mean_trig(acc[2 + 2 * a], acc[1 + 2 * a], dims[a]);
                    if cm.is_finite() { cm } else { 0.0 }
                } else {
                    0.0
                };
                self.sol.stats[base + 2 + a] = c as f32;
            }
            self.sol.lin[s] = [0.0; 3];
            self.sol.rg2[s] = 0.0;
        }
        // refinamiento lineal del centro y radio de giro
        for (i, &l) in labels.iter().enumerate().take(n) {
            if l < 0 {
                continue;
            }
            let s = l as usize;
            let e = self.density(i) as f64;
            let (x, y, z) = self.coords(i);
            let base = s * SOLITON_FIELDS;
            let c = [x as f64, y as f64, z as f64];
            for a in 0..self.dim {
                let dd = min_image(c[a] - self.sol.stats[base + 2 + a] as f64, dims[a]);
                self.sol.lin[s][a] += e * dd;
                self.sol.rg2[s] += e * dd * dd;
            }
        }
        for s in 0..count {
            let base = s * SOLITON_FIELDS;
            let norm = self.sol.acc[s][0];
            let mut shift2 = 0.0;
            for ((stat, &lin), &dim_a) in self.sol.stats[base + 2..base + 2 + self.dim]
                .iter_mut()
                .zip(self.sol.lin[s].iter())
                .zip(dims.iter())
            {
                let c0 = *stat as f64;
                let sh = lin / norm;
                shift2 += sh * sh;
                *stat = (c0 + sh).rem_euclid(dim_a) as f32;
            }
            self.sol.stats[base + 1] = norm as f32;
            self.sol.stats[base + 8] = ((self.sol.rg2[s] / norm - shift2).max(0.0)).sqrt() as f32;
            self.sol.stats[base + 9] = self.sol.peak[s].0;
            let (sr, si) = self.sum_psi_at(self.sol.peak[s].1 as usize);
            self.sol.cur_phase[s] = (si as f64).atan2(sr as f64) + self.theta_ref;
        }
        self.sol.labels = labels;
        self.sol.stack = stack;
        self.sol.count = count;
        self.match_solitons();
        count
    }

    /// Empareja con el análisis anterior: centro más cercano dentro de 2× el radio de giro,
    /// acelerado con cubetas espaciales en la red toroidal (sin O(M²) ni retención de memoria).
    fn match_solitons(&mut self) {
        let count = self.sol.count;
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let dt = self.t.wrapping_sub(self.sol.prev_t) as f64;
        let prev_n = if self.sol.prev_valid { self.sol.prev_count } else { 0 };
        let mut pairs = std::mem::take(&mut self.sol.pairs);
        pairs.clear();
        if count > 0 && prev_n > 0 {
            // Separa solitones previos grandes (> percentil 90 de r_g) en `large_prev` para evitar
            // que un único filamento extenso degrade las cubetas espaciales a O(M²).
            let mut rg_sorted: Vec<f64> = self.sol.prev_rg[..prev_n]
                .iter()
                .map(|&r| if r.is_finite() && r > 0.0 { r } else { 0.0 })
                .collect();
            let p90_idx = (prev_n.saturating_sub(1) * 9) / 10;
            let (_, &mut p90_rg, _) = rg_sorted.select_nth_unstable_by(p90_idx, f64::total_cmp);
            let mut max_bucket_rg = 0.0f64;
            let mut has_bucketed = false;
            let mut large_prev: Vec<usize> = Vec::new();
            for (p, &r) in self.sol.prev_rg[..prev_n].iter().enumerate() {
                if !r.is_finite() {
                    continue;
                }
                if r > p90_rg {
                    large_prev.push(p);
                } else {
                    has_bucketed = true;
                    if r > max_bucket_rg {
                        max_bucket_rg = r;
                    }
                }
            }
            let cell_size = (2.0 * max_bucket_rg + 1.0).clamp(8.0, 64.0);
            let nx = ((dims[0] / cell_size).floor() as usize).clamp(1, 64);
            let ny = ((dims[1] / cell_size).floor() as usize).clamp(1, 64);
            let nz = if self.dim == 3 { ((dims[2] / cell_size).floor() as usize).clamp(1, 16) } else { 1 };
            let nb = [nx, ny, nz];
            let bw = [dims[0] / nx as f64, dims[1] / ny as f64, dims[2] / nz as f64];
            let nb_total = nx * ny * nz;
            let mut bucket_head = std::mem::take(&mut self.sol.bucket_head);
            let mut bucket_next = std::mem::take(&mut self.sol.bucket_next);
            if has_bucketed {
                if bucket_head.len() < nb_total {
                    bucket_head.resize(nb_total, -1);
                }
                bucket_head[..nb_total].fill(-1);
                if bucket_next.len() < prev_n {
                    bucket_next.resize(prev_n, -1);
                }
            }
            let bucket_axis = |pos: f64, a: usize| -> usize {
                let f = (pos.rem_euclid(dims[a]) / bw[a]).floor() as isize;
                f.rem_euclid(nb[a] as isize) as usize
            };
            if has_bucketed {
                for (p, (&pc, next_slot)) in self.sol.prev_center.iter().zip(bucket_next.iter_mut()).enumerate().take(prev_n) {
                    let r = self.sol.prev_rg[p];
                    if !r.is_finite() || r > p90_rg {
                        continue;
                    }
                    let bx = bucket_axis(pc[0], 0);
                    let by = bucket_axis(pc[1], 1);
                    let bz = if self.dim == 3 { bucket_axis(pc[2], 2) } else { 0 };
                    let bi = (bz * ny + by) * nx + bx;
                    *next_slot = bucket_head[bi];
                    bucket_head[bi] = p as i32;
                }
            }
            for s in 0..count {
                let base = s * SOLITON_FIELDS;
                let c = [self.sol.stats[base + 2] as f64, self.sol.stats[base + 3] as f64, self.sol.stats[base + 4] as f64];
                let rg = self.sol.stats[base + 8] as f64;
                if has_bucketed {
                    let max_r = 2.0 * rg.max(max_bucket_rg) + 1.0;
                    let sb = [
                        bucket_axis(c[0], 0) as i32,
                        bucket_axis(c[1], 1) as i32,
                        if self.dim == 3 { bucket_axis(c[2], 2) as i32 } else { 0 },
                    ];
                    let range_axis = |a: usize| -> (i32, i32) {
                        if a >= self.dim || nb[a] <= 1 {
                            return (0, 0);
                        }
                        let ratio = if max_r.is_finite() && bw[a] > 0.0 {
                            (max_r / bw[a]).clamp(0.0, nb[a] as f64)
                        } else {
                            nb[a] as f64
                        };
                        let dr = ratio.floor() as i32 + 1;
                        if 2 * dr + 1 >= nb[a] as i32 {
                            (0, nb[a] as i32 - 1)
                        } else {
                            (sb[a] - dr, sb[a] + dr)
                        }
                    };
                    let (x_lo, x_hi) = range_axis(0);
                    let (y_lo, y_hi) = range_axis(1);
                    let (z_lo, z_hi) = range_axis(2);
                    for bz_i in z_lo..=z_hi {
                        let bz = if self.dim == 3 { crate::util::wrap_i(bz_i, nz) } else { 0 };
                        for by_i in y_lo..=y_hi {
                            let by = crate::util::wrap_i(by_i, ny);
                            let b_row = (bz * ny + by) * nx;
                            for bx_i in x_lo..=x_hi {
                                let bx = crate::util::wrap_i(bx_i, nx);
                                let mut pi = bucket_head[b_row + bx];
                                while pi >= 0 {
                                    let p = pi as usize;
                                    let pc = self.sol.prev_center[p];
                                    let mut r2 = 0.0;
                                    for a in 0..self.dim {
                                        let dd = min_image(c[a] - pc[a], dims[a]);
                                        r2 += dd * dd;
                                    }
                                    let lim = 2.0 * rg.max(self.sol.prev_rg[p]) + 1.0;
                                    if r2 <= lim * lim {
                                        pairs.push((r2, s as u16, p as u16));
                                    }
                                    pi = bucket_next[p];
                                }
                            }
                        }
                    }
                }
                for &p in &large_prev {
                    let pc = self.sol.prev_center[p];
                    let mut r2 = 0.0;
                    for a in 0..self.dim {
                        let dd = min_image(c[a] - pc[a], dims[a]);
                        r2 += dd * dd;
                    }
                    let lim = 2.0 * rg.max(self.sol.prev_rg[p]) + 1.0;
                    if r2 <= lim * lim {
                        pairs.push((r2, s as u16, p as u16));
                    }
                }
            }
            self.sol.bucket_head = bucket_head;
            self.sol.bucket_next = bucket_next;
        }
        pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let lim_flags = MAX_SOLITONS.min(prev_n.max(count) + 1);
        self.sol.used[..lim_flags].fill(false);
        self.sol.taken[..lim_flags].fill(false);
        for &(_, s, p) in pairs.iter() {
            let (s, p) = (s as usize, p as usize);
            if self.sol.used[p] || self.sol.taken[s] {
                continue;
            }
            self.sol.used[p] = true;
            self.sol.taken[s] = true;
            let base = s * SOLITON_FIELDS;
            let id = self.sol.prev_id[p];
            self.sol.cur_id[s] = id;
            self.sol.stats[base] = id as f32;
            let pc = self.sol.prev_center[p];
            let mut speed2 = 0.0;
            for a in 0..3 {
                let v = if a < self.dim && dt > 0.0 { min_image(self.sol.stats[base + 2 + a] as f64 - pc[a], dims[a]) / dt } else { 0.0 };
                self.sol.stats[base + 5 + a] = v as f32;
                speed2 += v * v;
            }
            // ω = m − Δ(arg Σψ + θ_ref)/Δt: se desenrolla respecto a la rotación de la banda,
            // así que vale mientras |m − ω|·Δt < π.
            let omega = if dt > 0.0 { self.mass as f64 - wrap_angle(self.sol.cur_phase[s] - self.sol.prev_phase[p]) / dt } else { f64::NAN };
            self.sol.stats[base + 10] = omega as f32;
            let pk = self.sol.stats[base + 9];
            let pp = self.sol.prev_peak[p];
            self.sol.stats[base + 11] = if speed2.sqrt() > 0.01 {
                1.0
            } else if pp > 0.0 && ((pk - pp) / pp).abs() > 0.2 {
                2.0
            } else {
                0.0
            };
        }
        pairs.clear();
        if pairs.capacity() > 4096 {
            pairs.shrink_to(4096);
        }
        self.sol.pairs = pairs;
        for s in 0..count {
            if self.sol.taken[s] {
                continue;
            }
            let base = s * SOLITON_FIELDS;
            let id = self.sol.next_id;
            self.sol.cur_id[s] = id;
            self.sol.stats[base] = id as f32;
            self.sol.next_id = self.sol.next_id.wrapping_add(1);
            for a in 0..3 {
                self.sol.stats[base + 5 + a] = 0.0;
            }
            self.sol.stats[base + 10] = f32::NAN;
            self.sol.stats[base + 11] = 0.0;
        }
        for s in 0..count {
            let base = s * SOLITON_FIELDS;
            self.sol.prev_center[s] = [self.sol.stats[base + 2] as f64, self.sol.stats[base + 3] as f64, self.sol.stats[base + 4] as f64];
            self.sol.prev_rg[s] = self.sol.stats[base + 8] as f64;
            self.sol.prev_id[s] = self.sol.cur_id[s];
            self.sol.prev_peak[s] = self.sol.stats[base + 9];
            self.sol.prev_phase[s] = self.sol.cur_phase[s];
        }
        self.sol.prev_count = count;
        self.sol.prev_t = self.t;
        self.sol.prev_valid = true;
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// 𝒩 = Σ_r E (acumulada en f64).
    pub fn total_norm(&self) -> f64 {
        if !self.has_matter_read() {
            return 0.0;
        }
        let stride = self.stride();
        let mut s = 0.0f64;
        for i in 0..self.n {
            let b = i * stride;
            let mut e = 0.0f32;
            for k in 0..stride {
                let v = self.buffer_read[b + k];
                e += v * v;
            }
            s += e as f64;
        }
        s
    }

    /// Máximo de E en la malla.
    pub fn max_density(&self) -> f32 {
        if !self.has_matter_read() {
            return 0.0;
        }
        let mut m = 0.0f32;
        for i in 0..self.n {
            m = crate::util::max_propagating_nan_f32(m, self.density(i));
        }
        m
    }

    /// IPR = N_celdas·ΣE²/(ΣE)²: ≈ 1 + 1/n_c para ruido, ≈ 2 para un campo gaussiano.
    /// Escala por `emax` para evitar overflow `Inf / Inf = NaN` con densidades > ~1e154.
    pub fn ipr(&self) -> f64 {
        if !self.has_matter_read() || self.n == 0 {
            return 0.0;
        }
        let mut emax = 0.0f64;
        for i in 0..self.n {
            emax = crate::util::max_propagating_nan(emax, self.density(i) as f64);
        }
        if !emax.is_finite() {
            return f64::NAN;
        }
        if emax <= 0.0 {
            return 0.0;
        }
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for i in 0..self.n {
            let e = (self.density(i) as f64) / emax;
            s1 += e;
            s2 += e * e;
        }
        if !s1.is_finite() || !s2.is_finite() {
            f64::NAN
        } else if s1 <= 0.0 {
            0.0
        } else {
            self.n as f64 * s2 / (s1 * s1)
        }
    }

    /// Centro lineal de E a lo largo de un eje (anclado en la media circular, §4.3).
    pub fn center_of_mass(&self, axis: u32) -> f64 {
        let a = (axis as usize).min(self.dim - 1);
        self.centroid_axis(a, 1, None)
    }

    /// Centro de E^power dentro de una esfera de radio `half` alrededor de (cx, cy, cz).
    #[allow(clippy::too_many_arguments)]
    pub fn centroid_window(&self, axis: u32, cx: f32, cy: f32, cz: f32, half: f32, power: i32) -> f64 {
        if !(cx.is_finite() && cy.is_finite() && cz.is_finite() && half.is_finite()) || half < 0.0 {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        self.centroid_axis(a, power.clamp(1, 16), Some(([cx as f64, cy as f64, cz as f64], half as f64)))
    }

    /// P = Σ_canales Σ_k k·|ψ̂(k)|² / N_celdas, con k ∈ [−π, π).
    /// Por Parseval en los ejes ortogonales, basta FFT 1D a lo largo de `axis` sin reservar `cbuf`.
    pub fn total_momentum(&mut self, axis: u32) -> f64 {
        if !self.has_matter_read() {
            return 0.0;
        }
        let a = (axis as usize).min(self.dim - 1);
        let (w, h, d) = (self.w, self.h, self.d);
        let k_len = match a {
            0 => w,
            1 => h,
            _ => d,
        };
        if k_len <= 1 {
            return 0.0;
        }
        let namp = self.nc * self.ncol;
        if namp == 0 {
            return 0.0;
        }
        let stride = self.stride();
        let Some(mut k_tab) = crate::util::try_alloc_vec(k_len, 0.0f64) else {
            return f64::NAN;
        };
        for (i, slot) in k_tab.iter_mut().enumerate() {
            *slot = wavenumber(i, k_len);
        }
        let fft = crate::fftn::plan_fft_forward_f64(k_len);
        let tile_w = if a == 0 { 1usize } else { w.clamp(1, 16) };
        let Some(tile_fibers) = tile_w.checked_mul(namp) else {
            return f64::NAN;
        };
        let Some(total_slots) = tile_fibers.checked_mul(k_len) else {
            return f64::NAN;
        };
        let Some(mut lines) = crate::util::try_alloc_vec(total_slots, Complex::new(0.0f64, 0.0)) else {
            return f64::NAN;
        };
        let Some(mut non_zero) = crate::util::try_alloc_vec(tile_fibers, false) else {
            return f64::NAN;
        };
        let Some(mut scratch) = crate::util::try_alloc_vec(fft.get_inplace_scratch_len(), Complex::new(0.0f64, 0.0)) else {
            return f64::NAN;
        };
        let buf = &self.buffer_read;
        let ch_len = 2 * namp;
        let mut total = 0.0f64;
        let mut process_fibers = |lines: &mut [Complex<f64>], non_zero: &[bool], count: usize| {
            for (f_idx, &nz) in non_zero.iter().enumerate().take(count) {
                if !nz {
                    continue;
                }
                let slot = &mut lines[f_idx * k_len..(f_idx + 1) * k_len];
                fft.process_with_scratch(slot, &mut scratch);
                for (&kk, v) in k_tab.iter().zip(slot.iter()) {
                    total += kk * v.norm_sqr();
                }
            }
        };
        match a {
            0 => {
                for z in 0..d {
                    for y in 0..h {
                        let row = (z * h + y) * w;
                        non_zero[..namp].fill(false);
                        for x in 0..w {
                            let cell_base = (row + x) * stride;
                            let cell = &buf[cell_base..cell_base + ch_len];
                            for k in 0..namp {
                                let re = cell[2 * k] as f64;
                                let im = cell[2 * k + 1] as f64;
                                lines[k * k_len + x] = Complex::new(re, im);
                                if re != 0.0 || im != 0.0 {
                                    non_zero[k] = true;
                                }
                            }
                        }
                        process_fibers(&mut lines, &non_zero, namp);
                    }
                }
            }
            1 => {
                // Bloques de hasta 16 columnas en X contiguas en memoria para evitar fallos de caché en Y.
                for z in 0..d {
                    let plane = z * h * w;
                    let mut x0 = 0usize;
                    while x0 < w {
                        let tw = (w - x0).min(tile_w);
                        let n_fib = tw * namp;
                        non_zero[..n_fib].fill(false);
                        for y in 0..h {
                            let row_base = plane + y * w + x0;
                            for tx in 0..tw {
                                let cell_base = (row_base + tx) * stride;
                                let cell = &buf[cell_base..cell_base + ch_len];
                                let f_base = tx * namp;
                                for k in 0..namp {
                                    let re = cell[2 * k] as f64;
                                    let im = cell[2 * k + 1] as f64;
                                    let f_idx = f_base + k;
                                    lines[f_idx * k_len + y] = Complex::new(re, im);
                                    if re != 0.0 || im != 0.0 {
                                        non_zero[f_idx] = true;
                                    }
                                }
                            }
                        }
                        process_fibers(&mut lines, &non_zero, n_fib);
                        x0 += tw;
                    }
                }
            }
            _ => {
                // Bloques de hasta 16 columnas en X contiguas por plano Z para eliminar saltos de 768 KB/celda.
                let plane_stride = h * w;
                for y in 0..h {
                    let row = y * w;
                    let mut x0 = 0usize;
                    while x0 < w {
                        let tw = (w - x0).min(tile_w);
                        let n_fib = tw * namp;
                        non_zero[..n_fib].fill(false);
                        for z in 0..d {
                            let base = z * plane_stride + row + x0;
                            for tx in 0..tw {
                                let cell_base = (base + tx) * stride;
                                let cell = &buf[cell_base..cell_base + ch_len];
                                let f_base = tx * namp;
                                for k in 0..namp {
                                    let re = cell[2 * k] as f64;
                                    let im = cell[2 * k + 1] as f64;
                                    let f_idx = f_base + k;
                                    lines[f_idx * k_len + z] = Complex::new(re, im);
                                    if re != 0.0 || im != 0.0 {
                                        non_zero[f_idx] = true;
                                    }
                                }
                            }
                        }
                        process_fibers(&mut lines, &non_zero, n_fib);
                        x0 += tw;
                    }
                }
            }
        }
        total / k_len as f64
    }

    /// Detecta, mide y empareja solitones; devuelve cuántos hay.
    pub fn analyze_solitons(&mut self) -> u32 {
        let n = self.run_soliton_analysis() as u32;
        if self.ncol > 1 {
            self.ym_soliton_colours();
        }
        n
    }

    /// Número de solitones del último análisis.
    pub fn soliton_count(&self) -> u32 {
        self.sol.count as u32
    }

    /// n × 12 floats: [id, N, cx, cy, cz, vx, vy, vz, radio de giro, E pico, ω, tipo].
    pub fn soliton_stats_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.sol.stats)
    }

    /// Longitud en `f32` de la porción activa de `soliton_stats_ptr` (`12 * soliton_count()`).
    pub fn soliton_stats_len(&self) -> u32 {
        (self.sol.count.saturating_mul(12)).min(self.sol.stats.len()) as u32
    }

    /// Índice del solitón que contiene la celda, o −1.
    pub fn soliton_at(&self, x: i32, y: i32, z: i32) -> i32 {
        if self.sol.labels.len() != self.n {
            return -1;
        }
        let c = self.wrap_cell(x, y, z);
        let l = self.sol.labels[c];
        if l >= 0 && (l as usize) < self.sol.count {
            l
        } else {
            -1
        }
    }

    /// P(k) radial de δ = E/⟨E⟩ − 1, en bins de ancho Δk = 2π/L (L = lado menor no degenerado) desde k = 0.
    pub fn compute_power_spectrum(&mut self) {
        self.spectrum.fill(0.0);
        self.spectrum_count.fill(0);
        let mean = self.mean_density();
        if !mean.is_finite() || mean <= 0.0 {
            return;
        }
        let inv = 1.0 / mean;
        if self.cbuf.len() != self.n {
            if !crate::util::try_resize_vec(&mut self.cbuf, self.n, Complex::new(0.0, 0.0)) {
                self.set_message("Memoria insuficiente para el espectro de potencias.");
                return;
            }
            self.cbuf.truncate(self.n);
        }
        if !self.ensure_fft() {
            return;
        }
        let mut buf = std::mem::take(&mut self.cbuf);
        for (i, slot) in buf.iter_mut().enumerate().take(self.n) {
            *slot = Complex::new(self.density(i) as f64 * inv - 1.0, 0.0);
        }
        if let Some(fft) = self.fft.as_mut() {
            fft.forward(&mut buf);
        }
        let l_min = self.spectrum_l_min();
        let dk = 2.0 * PI / l_min as f64;
        let (w, h, d) = (self.w, self.h, self.d);
        self.spectrum_scratch.ensure(w, h, d, self.dim, self.spectrum_len);
        let norm = 1.0 / self.n as f64;
        let spec_acc = &mut self.spectrum_scratch.acc;
        spec_acc.fill(0.0);
        for (z, &kz) in self.spectrum_scratch.kz.iter().enumerate() {
            let kz2 = kz * kz;
            for (y, &ky) in self.spectrum_scratch.ky.iter().enumerate() {
                let kyz2 = kz2 + ky * ky;
                let row = (z * h + y) * w;
                for (x, &kx) in self.spectrum_scratch.kx.iter().enumerate() {
                    let kk = (kyz2 + kx * kx).sqrt();
                    let bin = (kk / dk).round() as usize;
                    if bin < self.spectrum_len {
                        spec_acc[bin] += buf[row + x].norm_sqr() * norm;
                        self.spectrum_count[bin] += 1;
                    }
                }
            }
        }
        for ((sp, &acc), &cnt) in self
            .spectrum
            .iter_mut()
            .zip(spec_acc.iter())
            .zip(&self.spectrum_count)
            .take(self.spectrum_len)
        {
            *sp = if cnt > 0 { (acc / cnt as f64) as f32 } else { 0.0 };
        }
        self.cbuf = buf;
    }

    pub fn spectrum_ptr(&self) -> *const f32 {
        crate::util::slice_ptr_or_null(&self.spectrum)
    }

    pub fn spectrum_len(&self) -> usize {
        self.spectrum_len
    }

    /// Ancho de bin del espectro, Δk = 2π/L.
    pub fn spectrum_dk(&self) -> f64 {
        let l_min = self.spectrum_l_min();
        2.0 * PI / l_min as f64
    }

    /// Solo 3D: z del vóxel con E máxima en la columna (x, y); P/2 si la columna está vacía.
    pub fn mip_depth(&self, x: i32, y: i32) -> i32 {
        if self.dim == 2 {
            return 0;
        }
        let xx = crate::util::wrap_i(x, self.w);
        let yy = crate::util::wrap_i(y, self.h);
        let mut best = (0.0f32, (self.d / 2) as i32);
        for z in 0..self.d {
            let e = self.density(self.idx(xx, yy, z));
            if e > best.0 {
                best = (e, z as i32);
            }
        }
        if best.0 < 1e-6 {
            (self.d / 2) as i32
        } else {
            best.1
        }
    }

    /// arg(Σ_k ψ_k) en una celda.
    pub fn phase_at(&self, x: i32, y: i32, z: i32) -> f64 {
        let (sr, si) = self.sum_psi_at(self.wrap_cell(x, y, z));
        (si as f64).atan2(sr as f64)
    }

    /// E en una celda.
    pub fn density_at(&self, x: i32, y: i32, z: i32) -> f32 {
        self.density(self.wrap_cell(x, y, z))
    }

    /// Índice lineal de la celda con E máxima.
    pub fn peak_cell(&self) -> u32 {
        let mut best = (0.0f32, 0usize);
        for i in 0..self.n {
            let e = self.density(i);
            if e > best.0 {
                best = (e, i);
            }
        }
        best.1 as u32
    }

    /// Máximo de E dentro de una esfera de radio `radius` alrededor de (cx, cy, cz).
    pub fn max_density_in_sphere(&self, cx: f32, cy: f32, cz: f32, radius: f32) -> f32 {
        if !(cx.is_finite() && cy.is_finite() && cz.is_finite() && radius.is_finite()) || radius < 0.0 {
            return 0.0;
        }
        let mut m = 0.0f32;
        self.for_sphere_cells([cx as f64, cy as f64, cz as f64], radius as f64, |i, _, _| {
            let e = self.density(i);
            if e.is_nan() {
                m = f32::NAN;
            } else if !m.is_nan() && e > m {
                m = e;
            }
        });
        m
    }

    /// Norma dentro de una esfera de radio `radius` alrededor de (cx, cy, cz).
    pub fn norm_in_sphere(&self, cx: f32, cy: f32, cz: f32, radius: f32) -> f64 {
        if !(cx.is_finite() && cy.is_finite() && cz.is_finite() && radius.is_finite()) || radius < 0.0 {
            return 0.0;
        }
        let mut s = 0.0f64;
        self.for_sphere_cells([cx as f64, cy as f64, cz as f64], radius as f64, |i, _, _| {
            s += self.density(i) as f64;
        });
        s
    }
}

#[wasm_bindgen]
impl QuantumSpacetimeUniverse {
    /// arg Σ_{|r − c| < radius} (Σ_k ψ_k)(r)·e^{−ik·(r − c)}: la fase de un paquete en su centro,
    /// promediada sobre el núcleo (relojes que viajan con el paquete).
    #[allow(clippy::too_many_arguments)]
    pub fn local_phase(&self, cx: f32, cy: f32, cz: f32, radius: f32, kx: f32, ky: f32, kz: f32) -> f64 {
        if ![cx, cy, cz, radius, kx, ky, kz].iter().all(|v| v.is_finite()) || radius < 0.0 {
            return 0.0;
        }
        let k = [kx as f64, ky as f64, kz as f64];
        let (mut re, mut im) = (0.0f64, 0.0f64);
        self.for_sphere_cells([cx as f64, cy as f64, cz as f64], radius as f64, |i, _, d| {
            let mut th = 0.0;
            for (&ka, &da) in k.iter().zip(&d).take(self.dim) {
                th -= ka * da;
            }
            let (sr, si) = self.sum_psi_at(i);
            let (sn, cs) = th.sin_cos();
            re += sr as f64 * cs - si as f64 * sn;
            im += sr as f64 * sn + si as f64 * cs;
        });
        im.atan2(re)
    }

    /// Fase 14 (Rutter et al., PNAS 2026; Sharma et al., Nature 2023): indicador heurístico de
    /// ensamblaje y multiplicidad de copias sobre las componentes conexas por encima de 4·⟨E⟩.
    /// Distingue picos de 1–3 celdas (respiradores/artefactos con alto IPR pero a_i = 0) de
    /// solitones estructurados multicelda con copias repetidas n_c > 1.
    /// Devuelve [A_proxy, a_medio_multicelda, n_multicelda, n_picos_simples, clases_unicas, max_copias, ipr].
    pub fn analyze_soup_complexity(&self) -> Vec<f64> {
        let n = self.n;
        let mut sum_e = 0.0f64;
        let mut sum_e2 = 0.0f64;
        let mut peak_e = 0.0f32;
        for i in 0..n {
            let ef = self.density(i);
            peak_e = crate::util::max_propagating_nan_f32(peak_e, ef);
            let e = ef as f64;
            sum_e += e;
            sum_e2 += e * e;
        }
        if !peak_e.is_finite() || !sum_e.is_finite() || !sum_e2.is_finite() {
            return vec![f64::NAN; 7];
        }
        let ipr = if sum_e > 0.0 { (n as f64) * sum_e2 / (sum_e * sum_e) } else { 0.0 };
        if peak_e <= 1e-12 {
            return vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ipr];
        }
        let mean = sum_e / n.max(1) as f64;
        let thr = ((4.0 * mean) as f32).max(peak_e * 1e-4);
        let dims = [self.w as f64, self.h as f64, self.d as f64];
        let Some(mut visited) = crate::util::try_alloc_vec(n, false) else {
            return vec![f64::NAN; 7];
        };
        let mut stack: Vec<usize> = Vec::new();
        let mut comp_cells: Vec<usize> = Vec::new();
        let mut comp_radial: Vec<(f64, f64)> = Vec::new();
        let mut multi_count = 0usize;
        let mut small_count = 0usize;
        let mut sum_ai = 0.0f64;
        // Clases estructurales: (tamaño_bin, rg_bin, perfil_radial_cuantizado) -> (n_copias, suma_ai)
        let mut classes: std::collections::BTreeMap<(u8, u8, [u8; 4]), (usize, f64)> = std::collections::BTreeMap::new();
        let has_walls = self.has_walls && self.wall.len() >= n;

        for start in 0..n {
            if visited[start] || self.density(start) <= thr || (has_walls && self.wall[start] != 0) {
                continue;
            }
            visited[start] = true;
            stack.clear();
            comp_cells.clear();
            if stack.try_reserve(1).is_err() {
                return vec![f64::NAN; 7];
            }
            stack.push(start);
            let mut peak_val = 0.0f32;
            let mut peak_idx = start;
            let mut norm = 0.0f64;
            while let Some(ci) = stack.pop() {
                if comp_cells.try_reserve(1).is_err() {
                    return vec![f64::NAN; 7];
                }
                comp_cells.push(ci);
                let e = self.density(ci);
                norm += e as f64;
                if e > peak_val {
                    peak_val = e;
                    peak_idx = ci;
                }
                for nb in self.neighbors6(ci) {
                    if nb != usize::MAX && !visited[nb] && self.density(nb) > thr && !(has_walls && self.wall[nb] != 0) {
                        visited[nb] = true;
                        if stack.try_reserve(1).is_err() {
                            return vec![f64::NAN; 7];
                        }
                        stack.push(nb);
                    }
                }
            }
            let nc = comp_cells.len();
            if nc < 4 {
                small_count += 1;
                continue;
            }
            multi_count += 1;
            // Centroide energético anclado en el pico (invariante ante traslación y rotación)
            let (px, py, pz) = self.coords(peak_idx);
            let pc = [px as f64, py as f64, pz as f64];
            let (mut ox, mut oy, mut oz) = (0.0f64, 0.0f64, 0.0f64);
            for &ci in &comp_cells {
                let e = self.density(ci) as f64;
                let (cx, cy, cz) = self.coords(ci);
                ox += e * min_image(cx as f64 - pc[0], dims[0]);
                oy += e * min_image(cy as f64 - pc[1], dims[1]);
                if self.dim == 3 {
                    oz += e * min_image(cz as f64 - pc[2], dims[2]);
                }
            }
            let inv_norm = 1.0 / norm.max(1e-300);
            let cen = [
                (pc[0] + ox * inv_norm).rem_euclid(dims[0]),
                (pc[1] + oy * inv_norm).rem_euclid(dims[1]),
                if self.dim == 3 { (pc[2] + oz * inv_norm).rem_euclid(dims[2]) } else { 0.0 },
            ];
            comp_radial.clear();
            if comp_radial.try_reserve(comp_cells.len()).is_err() {
                return vec![f64::NAN; 7];
            }
            for &ci in &comp_cells {
                let e = self.density(ci) as f64;
                let (cx, cy, cz) = self.coords(ci);
                let dx = min_image(cx as f64 - cen[0], dims[0]);
                let dy = min_image(cy as f64 - cen[1], dims[1]);
                let dz = if self.dim == 3 { min_image(cz as f64 - cen[2], dims[2]) } else { 0.0 };
                let r2 = dx * dx + dy * dy + dz * dz;
                comp_radial.push((r2, e));
            }
            // Orden radial por distancia al centroide (desempate por energía descendente): LZ76 invariante
            comp_radial.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| b.1.total_cmp(&a.1)));
            let mut r2_sum = 0.0;
            // Perfil radial en 4 coronas (r² ∈ {0, 1..2, 3..5, 6..12}) relativo al centroide
            let mut ring_e = [0.0f64; 4];
            let mut ring_c = [0usize; 4];
            let mut qseq = [0u8; 64];
            let mut qlen = 0usize;
            for &(r2, e) in &comp_radial {
                r2_sum += e * r2;
                let rel = (e / (peak_val as f64).max(1e-12)).clamp(0.0, 1.0);
                let q = if rel > 0.72 { 3 } else if rel > 0.42 { 2 } else if rel > 0.18 { 1 } else { 0 };
                if qlen < 64 {
                    qseq[qlen] = q;
                    qlen += 1;
                }
                let rb = if r2 < 0.5 { 0 } else if r2 <= 2.5 { 1 } else if r2 <= 6.5 { 2 } else { 3 };
                ring_e[rb] += rel;
                ring_c[rb] += 1;
            }
            let rg = (r2_sum * inv_norm).sqrt();
            // Complejidad morfológica LZ76 aproximada (pasos mínimos de construcción no triviales
            // de la secuencia de niveles y coronas ocupadas de la estructura)
            let mut shells_used = 0usize;
            let mut profile = [0u8; 4];
            for ((&cnt, &re_sum), dst) in ring_c.iter().zip(&ring_e).zip(&mut profile) {
                if cnt > 0 {
                    shells_used += 1;
                    let avg = re_sum / cnt as f64;
                    *dst = ((avg * 3.0).round() as u8).min(3);
                }
            }
            let lz = lz76_steps(&qseq[..qlen]);
            let ai = ((shells_used.saturating_sub(1) as f64) + (lz as f64).ln_1p() + ((nc as f64) / 4.0).ln().max(0.0)).min(8.0);
            sum_ai += ai;
            let size_bin = ((nc as f64).log2().floor() as u8).min(10);
            let rg_bin = (rg.round() as u8).min(12);
            let entry = classes.entry((size_bin, rg_bin, profile)).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += ai;
        }

        let total_objects = multi_count + small_count;
        let mut a_proxy = 0.0;
        let mut max_copies = 0usize;
        for &(cnt, ai_sum) in classes.values() {
            max_copies = max_copies.max(cnt);
            if cnt > 1 {
                let a_mean = (ai_sum / cnt as f64).min(8.0);
                a_proxy += (a_mean.exp() - 1.0) * (cnt - 1) as f64;
            }
        }
        if total_objects > 0 {
            a_proxy /= total_objects as f64;
        }
        let mean_ai = if multi_count > 0 { sum_ai / multi_count as f64 } else { 0.0 };
        vec![a_proxy, mean_ai, multi_count as f64, small_count as f64, classes.len() as f64, max_copies as f64, ipr]
    }
}

/// Número de frases de Lempel–Ziv (LZ76) de una secuencia corta de símbolos cuantizados.
fn lz76_steps(s: &[u8]) -> usize {
    let n = s.len();
    if n == 0 {
        return 0;
    }
    let mut i = 0usize;
    let mut phrases = 0usize;
    while i < n {
        let mut best_len = 0usize;
        for start in 0..i {
            let mut l = 0usize;
            while i + l < n && s[start + l] == s[i + l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
            }
        }
        phrases += 1;
        i += best_len + 1;
    }
    phrases
}
