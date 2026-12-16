//! FFT en 1, 2 o 3 dimensiones sobre búferes complejos planos con el layout de la malla
//! (índice (z·H + y)·W + x). Los planes y los búferes auxiliares se crean una vez, así que
//! `forward`/`inverse` no asignan memoria (§4.2). Las pasadas Y y Z usan bloques (*tiling*)
//! a lo largo de X para reducir los fallos de caché en potencias de dos.

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};
use std::cell::RefCell;
use std::sync::Arc;

const MAX_CACHED_PLANS: usize = 64;

struct CachedPlans {
    len: usize,
    fwd: Option<Arc<dyn Fft<f64>>>,
    inv: Option<Arc<dyn Fft<f64>>>,
}

struct BoundedPlannerF64 {
    /// Orden LRU: el menos reciente está en `0` y el más reciente al final.
    entries: Vec<CachedPlans>,
}

impl BoundedPlannerF64 {
    fn new() -> Self {
        Self {
            entries: Vec::with_capacity(16),
        }
    }

    fn plan(&mut self, len: usize, inverse: bool) -> Arc<dyn Fft<f64>> {
        if let Some(pos) = self.entries.iter().position(|e| e.len == len) {
            if pos + 1 < self.entries.len() {
                self.entries[pos..].rotate_left(1);
            }
            let entry = self.entries.last_mut().expect("non-empty LRU entry");
            let slot = if inverse { &mut entry.inv } else { &mut entry.fwd };
            if let Some(existing) = slot.as_ref() {
                return Arc::clone(existing);
            }
            let mut planner = FftPlanner::<f64>::new();
            let built = if inverse {
                planner.plan_fft_inverse(len)
            } else {
                planner.plan_fft_forward(len)
            };
            *slot = Some(Arc::clone(&built));
            return built;
        }
        if self.entries.len() >= MAX_CACHED_PLANS {
            self.entries.remove(0);
        }
        let mut planner = FftPlanner::<f64>::new();
        let built = if inverse {
            planner.plan_fft_inverse(len)
        } else {
            planner.plan_fft_forward(len)
        };
        let (fwd, inv) = if inverse {
            (None, Some(Arc::clone(&built)))
        } else {
            (Some(Arc::clone(&built)), None)
        };
        self.entries.push(CachedPlans { len, fwd, inv });
        built
    }
}

thread_local! {
    static PLANNER_F64: RefCell<BoundedPlannerF64> = RefCell::new(BoundedPlannerF64::new());
}

/// Planifica y cachea en hilo local una FFT directa 1D en `f64` (LRU acotada a 64 longitudes
/// distintas para evitar tanto crecimiento indefinido como purgas masivas de caché).
pub(crate) fn plan_fft_forward_f64(len: usize) -> Arc<dyn Fft<f64>> {
    let n = len.max(1);
    PLANNER_F64.with(|p| p.borrow_mut().plan(n, false))
}

/// Planifica y cachea en hilo local una FFT inversa 1D en `f64` (LRU acotada en TLS).
pub(crate) fn plan_fft_inverse_f64(len: usize) -> Arc<dyn Fft<f64>> {
    let n = len.max(1);
    PLANNER_F64.with(|p| p.borrow_mut().plan(n, true))
}

/// Libera los planes 1D cacheados en `PLANNER_F64` del hilo actual para evitar retención indefinida.
pub(crate) fn clear_planner_cache() {
    PLANNER_F64.with(|p| {
        *p.borrow_mut() = BoundedPlannerF64::new();
    });
}

#[cfg(test)]
pub(crate) fn cached_plan_contains(len: usize) -> bool {
    PLANNER_F64.with(|p| p.borrow().entries.iter().any(|e| e.len == len))
}

#[cfg(test)]
pub(crate) fn cached_plan_count() -> usize {
    PLANNER_F64.with(|p| p.borrow().entries.len())
}

#[inline(always)]
fn padded_tile_stride(len: usize) -> usize {
    if len >= 16 && len.is_power_of_two() {
        len + 1
    } else {
        len
    }
}

const TILE: usize = 16;

pub struct FftN {
    pub w: usize,
    pub h: usize,
    pub d: usize,
    fx: Arc<dyn Fft<f64>>,
    ix: Arc<dyn Fft<f64>>,
    fy: Arc<dyn Fft<f64>>,
    iy: Arc<dyn Fft<f64>>,
    fz: Arc<dyn Fft<f64>>,
    iz: Arc<dyn Fft<f64>>,
    scratch: Vec<Complex<f64>>,
    tile_buf: Vec<Complex<f64>>,
}

impl FftN {
    pub fn new(w: usize, h: usize, d: usize) -> Self {
        let valid_total = w
            .checked_mul(h)
            .and_then(|wh| wh.checked_mul(d))
            .filter(|&t| t > 0);
        let need_tile = h > 1 || d > 1;
        let max_stride = padded_tile_stride(h).max(padded_tile_stride(d));
        let tile_len = if need_tile {
            valid_total.and_then(|_| max_stride.checked_mul(TILE))
        } else {
            valid_total.map(|_| 0usize)
        };
        let zero = Complex::new(0.0f64, 0.0f64);
        let Some(tile_len) = tile_len else {
            let f1 = plan_fft_forward_f64(1);
            let i1 = plan_fft_inverse_f64(1);
            return FftN {
                w: 0,
                h: 0,
                d: 0,
                fx: Arc::clone(&f1),
                ix: Arc::clone(&i1),
                fy: Arc::clone(&f1),
                iy: Arc::clone(&i1),
                fz: f1,
                iz: i1,
                scratch: vec![zero; 1],
                tile_buf: Vec::new(),
            };
        };
        let fx = plan_fft_forward_f64(w);
        let ix = plan_fft_inverse_f64(w);
        let fy = plan_fft_forward_f64(h);
        let iy = plan_fft_inverse_f64(h);
        let fz = plan_fft_forward_f64(d);
        let iz = plan_fft_inverse_f64(d);
        let mut s = 0;
        for f in [&fx, &ix, &fy, &iy, &fz, &iz] {
            s = s.max(f.get_inplace_scratch_len());
        }
        let Some(scratch) = crate::util::try_alloc_vec(s.max(1), zero) else {
            let f1 = plan_fft_forward_f64(1);
            let i1 = plan_fft_inverse_f64(1);
            return FftN {
                w: 0,
                h: 0,
                d: 0,
                fx: Arc::clone(&f1),
                ix: Arc::clone(&i1),
                fy: Arc::clone(&f1),
                iy: Arc::clone(&i1),
                fz: f1,
                iz: i1,
                scratch: Vec::new(),
                tile_buf: Vec::new(),
            };
        };
        let tile_buf = if tile_len > 0 {
            let Some(tb) = crate::util::try_alloc_vec(tile_len, zero) else {
                let f1 = plan_fft_forward_f64(1);
                let i1 = plan_fft_inverse_f64(1);
                return FftN {
                    w: 0,
                    h: 0,
                    d: 0,
                    fx: Arc::clone(&f1),
                    ix: Arc::clone(&i1),
                    fy: Arc::clone(&f1),
                    iy: Arc::clone(&i1),
                    fz: f1,
                    iz: i1,
                    scratch: Vec::new(),
                    tile_buf: Vec::new(),
                };
            };
            tb
        } else {
            Vec::new()
        };
        FftN {
            w,
            h,
            d,
            fx,
            ix,
            fy,
            iy,
            fz,
            iz,
            scratch,
            tile_buf,
        }
    }
    pub fn len(&self) -> usize {
        self.w
            .checked_mul(self.h)
            .and_then(|wh| wh.checked_mul(self.d))
            .unwrap_or(0)
    }

    fn axis_pass(&mut self, data: &mut [Complex<f64>], axis: usize, inverse: bool) {
        let (w, h, d) = (self.w, self.h, self.d);
        let total = self.len();
        if total == 0 || data.len() < total {
            return;
        }
        match axis {
            0 => {
                if w <= 1 {
                    return;
                }
                let f = if inverse { &self.ix } else { &self.fx };
                f.process_with_scratch(&mut data[..total], &mut self.scratch);
            }
            1 => {
                if h <= 1 {
                    return;
                }
                let f = if inverse { &*self.iy } else { &*self.fy };
                let buf = &mut self.tile_buf;
                let scratch = &mut self.scratch;
                let stride = padded_tile_stride(h);
                for z in 0..d {
                    let plane = z * h * w;
                    let mut x0 = 0;
                    while x0 < w {
                        let tw = (w - x0).min(TILE);
                        for y in 0..h {
                            let row = plane + y * w + x0;
                            for tx in 0..tw {
                                buf[tx * stride + y] = data[row + tx];
                            }
                        }
                        if stride == h {
                            f.process_with_scratch(&mut buf[..tw * h], scratch);
                        } else {
                            for tx in 0..tw {
                                let off = tx * stride;
                                f.process_with_scratch(&mut buf[off..off + h], scratch);
                            }
                        }
                        for y in 0..h {
                            let row = plane + y * w + x0;
                            for tx in 0..tw {
                                data[row + tx] = buf[tx * stride + y];
                            }
                        }
                        x0 += tw;
                    }
                }
            }
            _ => {
                if d <= 1 {
                    return;
                }
                let f = if inverse { &*self.iz } else { &*self.fz };
                let buf = &mut self.tile_buf;
                let scratch = &mut self.scratch;
                let stride = padded_tile_stride(d);
                let wh = w * h;
                for y in 0..h {
                    let yw = y * w;
                    let mut x0 = 0;
                    while x0 < w {
                        let tw = (w - x0).min(TILE);
                        let base = yw + x0;
                        for z in 0..d {
                            let row = z * wh + base;
                            for tx in 0..tw {
                                buf[tx * stride + z] = data[row + tx];
                            }
                        }
                        if stride == d {
                            f.process_with_scratch(&mut buf[..tw * d], scratch);
                        } else {
                            for tx in 0..tw {
                                let off = tx * stride;
                                f.process_with_scratch(&mut buf[off..off + d], scratch);
                            }
                        }
                        for z in 0..d {
                            let row = z * wh + base;
                            for tx in 0..tw {
                                data[row + tx] = buf[tx * stride + z];
                            }
                        }
                        x0 += tw;
                    }
                }
            }
        }
    }

    /// Transformada directa sin normalizar.
    pub fn forward(&mut self, data: &mut [Complex<f64>]) {
        let total = self.len();
        if total == 0 || data.len() < total {
            return;
        }
        for a in 0..3 {
            self.axis_pass(data, a, false);
        }
    }

    /// Transformada inversa normalizada (divide por N).
    pub fn inverse(&mut self, data: &mut [Complex<f64>]) {
        let n = self.len();
        if n == 0 || data.len() < n {
            return;
        }
        for a in 0..3 {
            self.axis_pass(data, a, true);
        }
        let inv = 1.0 / n as f64;
        for v in &mut data[..n] {
            *v *= inv;
        }
    }
}

/// Número de onda de red del índice `i` en un eje de longitud `l`, en [−π, π).
#[inline]
pub fn wavenumber(i: usize, l: usize) -> f64 {
    if l <= 1 {
        return 0.0;
    }
    let ii = if i >= l.div_ceil(2) { i as f64 - l as f64 } else { i as f64 };
    let k = 2.0 * std::f64::consts::PI * ii / l as f64;
    if k >= std::f64::consts::PI { k - 2.0 * std::f64::consts::PI } else { k }
}
