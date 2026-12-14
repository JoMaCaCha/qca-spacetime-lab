//! FFT en 1, 2 o 3 dimensiones sobre búferes complejos planos con el layout de la malla
//! (índice (z·H + y)·W + x). Los planes y los búferes auxiliares se crean una vez, así que
//! `forward`/`inverse` no asignan memoria (§4.2). Las pasadas Y y Z usan bloques (*tiling*)
//! a lo largo de X para reducir los fallos de caché en potencias de dos.

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftNum, FftPlanner};
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    static PLANNER_F64: RefCell<FftPlanner<f64>> = RefCell::new(FftPlanner::new());
}

/// Planifica y cachea en hilo local una FFT directa 1D en `f64` (evita reconstruir `FftPlanner::new()`).
pub(crate) fn plan_fft_forward_f64(len: usize) -> Arc<dyn Fft<f64>> {
    PLANNER_F64.with(|p| p.borrow_mut().plan_fft_forward(len.max(1)))
}

/// Planifica y cachea en hilo local una FFT inversa 1D en `f64`.
pub(crate) fn plan_fft_inverse_f64(len: usize) -> Arc<dyn Fft<f64>> {
    PLANNER_F64.with(|p| p.borrow_mut().plan_fft_inverse(len.max(1)))
}

/// Libera los planes 1D cacheados en `PLANNER_F64` del hilo actual para evitar retención indefinida.
pub(crate) fn clear_planner_cache() {
    PLANNER_F64.with(|p| {
        *p.borrow_mut() = FftPlanner::new();
    });
}

const TILE: usize = 16;

pub struct FftN<T: FftNum> {
    pub w: usize,
    pub h: usize,
    pub d: usize,
    fx: Arc<dyn Fft<T>>,
    ix: Arc<dyn Fft<T>>,
    fy: Arc<dyn Fft<T>>,
    iy: Arc<dyn Fft<T>>,
    fz: Arc<dyn Fft<T>>,
    iz: Arc<dyn Fft<T>>,
    scratch: Vec<Complex<T>>,
    tile_buf: Vec<Complex<T>>,
}

impl<T: FftNum> FftN<T> {
    pub fn new(w: usize, h: usize, d: usize) -> Self {
        let mut p = FftPlanner::<T>::new();
        let valid_total = w
            .checked_mul(h)
            .and_then(|wh| wh.checked_mul(d))
            .filter(|&t| t > 0);
        let tile_len = valid_total.and_then(|_| h.max(d).max(1).checked_mul(TILE));
        let zero = Complex::new(T::zero(), T::zero());
        let Some(tile_len) = tile_len else {
            let f1 = p.plan_fft_forward(1);
            let i1 = p.plan_fft_inverse(1);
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
        let fx = p.plan_fft_forward(w);
        let ix = p.plan_fft_inverse(w);
        let fy = p.plan_fft_forward(h);
        let iy = p.plan_fft_inverse(h);
        let fz = p.plan_fft_forward(d);
        let iz = p.plan_fft_inverse(d);
        let mut s = 0;
        for f in [&fx, &ix, &fy, &iy, &fz, &iz] {
            s = s.max(f.get_inplace_scratch_len());
        }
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
            scratch: vec![zero; s.max(1)],
            tile_buf: vec![zero; tile_len],
        }
    }

    pub fn len(&self) -> usize {
        self.w
            .checked_mul(self.h)
            .and_then(|wh| wh.checked_mul(self.d))
            .unwrap_or(0)
    }

    fn axis_pass(&mut self, data: &mut [Complex<T>], axis: usize, inverse: bool) {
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
                for z in 0..d {
                    let plane = z * h * w;
                    let mut x0 = 0;
                    while x0 < w {
                        let tw = (w - x0).min(TILE);
                        for y in 0..h {
                            let row = plane + y * w + x0;
                            for tx in 0..tw {
                                buf[tx * h + y] = data[row + tx];
                            }
                        }
                        f.process_with_scratch(&mut buf[..tw * h], scratch);
                        for y in 0..h {
                            let row = plane + y * w + x0;
                            for tx in 0..tw {
                                data[row + tx] = buf[tx * h + y];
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
                                buf[tx * d + z] = data[row + tx];
                            }
                        }
                        f.process_with_scratch(&mut buf[..tw * d], scratch);
                        for z in 0..d {
                            let row = z * wh + base;
                            for tx in 0..tw {
                                data[row + tx] = buf[tx * d + z];
                            }
                        }
                        x0 += tw;
                    }
                }
            }
        }
    }

    /// Transformada directa sin normalizar.
    pub fn forward(&mut self, data: &mut [Complex<T>]) {
        let total = self.len();
        if total == 0 || data.len() < total {
            return;
        }
        for a in 0..3 {
            self.axis_pass(data, a, false);
        }
    }

    /// Transformada inversa normalizada (divide por N).
    pub fn inverse(&mut self, data: &mut [Complex<T>]) {
        let n = self.len();
        if n == 0 || data.len() < n {
            return;
        }
        for a in 0..3 {
            self.axis_pass(data, a, true);
        }
        if let Some(nf) = T::from_usize(n) {
            let inv = T::one() / nf;
            for v in &mut data[..n] {
                *v = *v * inv;
            }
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
